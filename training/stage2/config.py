"""Validate a Stage 2 OACA run before reading data or model weights."""

from __future__ import annotations

import math
import random

import yaml

from hicod.oaca import OACAConfig
from hicod.schedule import JointConfig
from models.ltx import project_path
from training.input_source import check_input_sources, input_source, source_manifest_for
from training.losses.factory import resolve_loss
from training.masking import sample_mask
from training.stage2.sampling import SamplerConfig
from training.stage2.source_cache import CACHE_SCHEMAS, source_manifest_path


def _keys(value: dict, names: str, section: str) -> None:
    expected = set(names.split())
    if not isinstance(value, dict) or set(value) != expected:
        keys = set(value) if isinstance(value, dict) else set()
        raise ValueError(f"Invalid {section} settings, missing {expected - keys}, unexpected {keys - expected}")


def _number(value, low: float, high: float = math.inf) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and low <= value <= high


def _hierarchical(value: dict) -> dict:
    """Validate the clock stored with OACA checkpoints."""
    try:
        return JointConfig(**value).oaca_settings()
    except TypeError as exc:
        raise ValueError(f"Invalid hierarchical schedule: {exc}") from exc


def checked_config(raw: dict) -> dict:
    """Return the normalized OACA configuration used for training and resume."""
    raw = dict(raw)
    raw.setdefault("init_stage2_adapter", None)
    raw.setdefault("render_on_error", "stop")
    raw.setdefault("render_timeout", 600)
    saved_timeline = raw.pop("hierarchical", None)
    _keys(
        raw,
        """stage base_config inference_config device precision seed stage1_adapter init_stage2_adapter resume output_dir
          data caption_dropout spatial_mask sampling oaca loss cpu_prefetch
          cooperative_lora context_warmup_updates value_gate_learning_rate
          gradient_checkpointing gradient_accumulation_steps epochs learning_rate final_learning_rate
          weight_decay max_grad_norm batch_size save_every_samples log_every validate_every_epochs
          validation_limit short_limit long_limit render_validation render_on_error
          render_timeout validation""" + (" stop_after_draws" if "stop_after_draws" in raw else ""),
        "Stage 2",
    )
    cfg = dict(raw)
    if cfg["stage"] != "stage2" or cfg["precision"] not in ("fp32", "bf16"):
        raise ValueError("Expected stage2 with fp32 or bf16")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**63:
        raise ValueError("Expected a nonnegative 63-bit seed")
    if cfg["init_stage2_adapter"] and cfg["resume"]:
        raise ValueError("Specify either a fresh Stage 2 adapter initialization or a full resume")
    for name in (
        "base_config",
        "inference_config",
        "output_dir",
        "stage1_adapter",
        "init_stage2_adapter",
        "resume",
    ):
        if name in ("stage1_adapter", "init_stage2_adapter", "resume") and cfg[name] is None:
            continue
        if not isinstance(cfg[name], str) or not cfg[name]:
            raise ValueError(f"Expected a relative path for {name}")
        project_path(cfg[name])
    for name in (
        "epochs",
        "gradient_accumulation_steps",
        "batch_size",
        "save_every_samples",
        "log_every",
        "validate_every_epochs",
        "render_timeout",
    ):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"Expected a positive integer for {name}")
    if type(cfg["context_warmup_updates"]) is not int or cfg["context_warmup_updates"] < 0:
        raise ValueError("context_warmup_updates must be a nonnegative integer")
    if "stop_after_draws" in cfg and (type(cfg["stop_after_draws"]) is not int or cfg["stop_after_draws"] < 1):
        raise ValueError("stop_after_draws must be a positive integer")
    for name in ("validation_limit", "short_limit", "long_limit"):
        if type(cfg[name]) is not int or cfg[name] < 0:
            raise ValueError(f"Expected a nonnegative integer for {name}")
    for name in ("cpu_prefetch", "gradient_checkpointing", "render_validation"):
        if type(cfg[name]) is not bool:
            raise ValueError(f"Expected true/false for {name}")
    if cfg["render_on_error"] not in ("stop", "skip"):
        raise ValueError("render_on_error must be stop or skip")
    for name in (
        "learning_rate",
        "value_gate_learning_rate",
        "max_grad_norm",
        "weight_decay",
    ):
        if not _number(cfg[name], 0) or (name != "weight_decay" and cfg[name] == 0):
            raise ValueError(f"Invalid {name}")
    minimum = cfg["final_learning_rate"]
    if minimum is not None and (not _number(minimum, 0) or minimum == 0 or minimum > cfg["learning_rate"]):
        raise ValueError("final_learning_rate must be null or lie in (0, learning_rate]")
    if not _number(cfg["caption_dropout"], 0, 1):
        raise ValueError("caption_dropout must lie in [0,1]")

    data = cfg["data"]
    # Keep archived mappings byte-equivalent for checkpoint signatures: their
    # absent source_manifest means the original RGB-conditioning contract.
    data_names = """videos captions latents conditions expected manifest groups validation_fraction
                    validation_ids test_ids"""
    if isinstance(data, dict) and "source_manifest" in data:
        data_names += " source_manifest"
    if isinstance(data, dict) and "input_source" in data:
        data_names += " input_source"
    _keys(data, data_names, "data")
    check_input_sources(cfg)
    if data["expected"] is not None:
        _keys(data["expected"], "121f longvideos", "data.expected")
        if any(type(count) is not int or count < 0 for count in data["expected"].values()):
            raise ValueError("Expected nonnegative integer dataset sizes")
    for key in (
        "videos",
        "captions",
        "latents",
        "conditions",
        "manifest",
        "groups",
        "validation_ids",
        "test_ids",
    ):
        if data.get(key) is not None:
            project_path(data[key])

    mask = cfg["spatial_mask"]
    _keys(
        mask,
        "canvas_size probabilities generation_ratio all_directions symmetry_probability asymmetric_split",
        "spatial_mask",
    )
    _keys(mask["all_directions"], "generation_ratio min_margin_px", "all_directions")
    _keys(mask["symmetry_probability"], "opposite all", "symmetry_probability")
    if mask["canvas_size"] != 768 or not all(_number(p, 0, 1) for p in mask["symmetry_probability"].values()):
        raise ValueError("Expected 768px and valid mask probabilities")
    for bounds in (
        mask["generation_ratio"],
        mask["all_directions"]["generation_ratio"],
    ):
        if len(bounds) != 2 or not 0.25 <= bounds[0] <= bounds[1] <= 0.75:
            raise ValueError("Generated areas must lie in [0.25,0.75]")
    sample_mask(random.Random(0), mask)

    cfg["oaca"] = OACAConfig.from_dict(cfg["oaca"]).to_dict()
    cooperative = cfg["cooperative_lora"]
    _keys(cooperative, "inherit_stage1 lr_scale", "cooperative_lora")
    if cooperative["inherit_stage1"] is not True:
        raise ValueError("cooperative_lora.inherit_stage1 must be true")
    if not _number(cooperative["lr_scale"], 0, 1) or cooperative["lr_scale"] == 0:
        raise ValueError("cooperative_lora.lr_scale must lie in (0,1]")
    cfg["loss"] = resolve_loss(cfg["loss"]).to_config()

    timeline = _hierarchical(yaml.safe_load(project_path(cfg["inference_config"]).read_text())["hierarchical"])
    if saved_timeline is not None:
        saved_timeline = _hierarchical(saved_timeline)
        if (
            project_path(cfg["inference_config"]) != project_path("configs/inference.yaml")
            and saved_timeline != timeline
        ):
            raise ValueError("Saved configuration and explicit inference schedule disagree")
        timeline = saved_timeline
    cfg["hierarchical"] = timeline
    sampler = SamplerConfig.from_run(cfg)
    mode = input_source(cfg, "longvideos")
    if sampler.strategy in CACHE_SCHEMAS and not data.get("source_manifest") and "input_source" not in data:
        raise ValueError(f"{sampler.strategy} sampling requires data.source_manifest")
    if sampler.strategy not in CACHE_SCHEMAS and data.get("source_manifest") is not None:
        raise ValueError("data.source_manifest requires paired_full or disjoint_full sampling")
    if sampler.strategy == "legacy" and mode != "rgb":
        raise ValueError("The archived legacy schedule uses RGB conditioning")
    if sampler.strategy == "paired_full" and (mode != "latent" or not data.get("source_manifest")):
        raise ValueError("The archived paired_full schedule requires its schema-1 latent source manifest")
    if mode == "latent":
        source_manifest_path(source_manifest_for(cfg, "longvideos"), sampler.strategy)
    if sampler.strategy == "disjoint_full" and cfg["epochs"] != 1:
        raise ValueError("disjoint_full requires one epoch to keep Active IDs disjoint across the entire run")
    if timeline["window_size"] != 16 or timeline["window_overlap"] != 4:
        raise ValueError("OACA scheduled training uses 16-Active windows with overlap 4")
    _keys(cfg["validation"], "oaca_ablation", "validation")
    if type(cfg["validation"]["oaca_ablation"]) is not bool:
        raise ValueError("validation.oaca_ablation must be true/false")
    return cfg
