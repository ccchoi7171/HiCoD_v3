"""Fixed, paired validation for sparse joint denoising. No optimizer or training draws."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from itertools import pairwise
from statistics import fmean

import torch
from safetensors import safe_open

from hicod.denoising import step_active
from hicod.dit import predict_joint, prepare_joint_input
from models.ltx import LTXVideo, project_path
from training.index import Sample
from training.objective import joint_loss
from training.observation import STRIDE
from training.stage1.active import Example, prepare, read_draw


def validation_spec(cfg: dict, samples: list[Sample]) -> dict:
    """Persist the exact held-out keys, quartet snapshots and comparable draw policy."""
    keys = (
        "seed",
        "precision",
        "lora",
        "active_count",
        "long_min_stride",
        "schedule",
        "spatial_mask",
        "prompt_sigma",
    )
    policy = {key: cfg[key] for key in keys}
    policy["device"] = torch.device(cfg["device"]).type
    policy["version"] = 3
    digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode())
    digest.update(project_path(cfg["base_config"]).read_bytes())
    members = {}
    for sample in samples:
        data = (sample.group, sample.source, sample.frames, sample.snapshot())
        members[f"{sample.subset}/{sample.id}"] = hashlib.sha256(json.dumps(data).encode()).hexdigest()
    return {"policy": digest.hexdigest(), "members": members}


def check_validation(cfg: dict, samples: list[Sample], *, selected: bool) -> dict:
    """Check a portable adapter without loading its potentially large optimizer state."""
    current = validation_spec(cfg, samples)
    identifier = hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
    saved = None
    if cfg["resume"]:
        with safe_open(project_path(cfg["resume"]), framework="pt") as f:
            metadata = f.metadata() or {}
            if "hicod_stage2" in metadata:
                raise ValueError("Stage 1 validation requires a Stage 1 adapter")
            saved = metadata.get("hicod_validation")
    if saved:
        original = json.loads(saved)
        subset = selected or cfg["validation_limit"] > 0
        if (
            original["policy"] != current["policy"]
            or not current["members"].items() <= original["members"].items()
            or (not subset and original["members"] != current["members"])
        ):
            raise ValueError("Validation settings or held-out files differ from this Stage 1 checkpoint")
    return {"validation_signature": identifier, "checkpoint_bound": bool(saved)}


def _rollout(model: LTXVideo, example: Example, prompt: float, steps: int) -> dict:
    """Small conditional joint Euler probe. No insertion, guidance or memory."""
    state = example.noise
    schedule = model.sigmas(steps, state)
    k = len(example.ids)
    for current, following in pairwise(schedule):
        window = prepare_joint_input(model, example.bank, state, example.ids, current.expand(k), active_only=True)
        velocity = predict_joint(model, window, *example.text, prompt_sigma=prompt)
        state = step_active(model, window, velocity, following.expand(k))
    generated = window.generation_mask.reshape(k, -1)
    # Compare endpoint changes per original second. Do not decode disjoint
    # latent cells as if they represented a continuous RGB sequence.
    seconds = example.info["stride"] * STRIDE / example.bank.fps
    error = model.patchify(state - example.gt[None]).reshape(k, generated.shape[1], -1)
    return {
        "elapsed_per_pair_s": seconds,
        "generated_latent_mse": error[generated].square().mean().item(),
        "temporal_derivative_mse": (error.diff(dim=0)[generated[1:]] / seconds).square().mean().item(),
    }


def _frame_losses(window, prediction, target, active_mask: torch.Tensor) -> list[float | None]:
    """Mean velocity error per Active over its own generated tokens and all channels."""
    k = len(window.active_ranges)
    generated = window.generation_mask[:, : window.active_count].reshape(k, -1)
    mse = (prediction.float() - target.float()).square().mean(-1).reshape(k, -1)
    values = ((mse * generated).sum(1) / generated.sum(1)).tolist()
    return [value if selected else None for value, selected in zip(values, active_mask.tolist(), strict=True)]


def _sigma_bin(sigma: float) -> str:
    if sigma == 1.0:
        return "1"
    return ("[0,.2)", "[.2,.4)", "[.4,.6)", "[.6,.8)", "[.8,1)")[int(5 * sigma)]


@torch.no_grad()
def evaluate(
    model: LTXVideo,
    samples: list[Sample],
    cfg: dict,
    *,
    diagnose: bool = False,
    inference_steps: int = 0,
) -> dict:
    """Score every configured noise schedule mode on a fixed mask, grid and epsilon."""
    if not samples or any(s.split != "validation" for s in samples):
        raise ValueError("Validation requires a nonempty held-out split")
    was_training, python_rng = model.training, random.getstate()
    model.eval()
    primary: list[float] = []
    per_original = []
    bins: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    probes = []
    devices = [model.device] if model.device.type == "cuda" else []
    prompt = cfg["prompt_sigma"]
    probabilities = cfg["schedule"]["mode_probabilities"]
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(cfg["seed"])
            torch.random.default_generator.manual_seed(cfg["seed"])
            if devices:
                torch.cuda.manual_seed(cfg["seed"])
            for sample in samples:
                draw = read_draw(sample, cfg, epoch=-1, repeat=0)
                example = prepare(model, draw, empty_prompt=None)
                del draw
                weighted = 0.0
                by_mode = {}
                for mode, probability in probabilities.items():
                    window, target = example.pair(model, cfg, mode)
                    active_mask = torch.tensor(example.info["loss_frames"], dtype=torch.bool, device=model.device)
                    args = (model, window, *example.text)
                    pred = predict_joint(*args, prompt_sigma=prompt)
                    loss = joint_loss(window, pred, target, active_mask).item()
                    values = {"loss": loss}
                    by_mode[mode] = loss
                    weighted += loss * probability
                    if diagnose:
                        isolated = predict_joint(*args, prompt_sigma=prompt, isolate_actives=True)
                        blocked = joint_loss(window, isolated, target, active_mask).item()
                        change = joint_loss(window, isolated, pred, active_mask).item()
                        values.update(
                            isolated_loss=blocked,
                            prediction_change_mse=change,
                            error_reduction=blocked - loss,
                        )
                    if not all(map(math.isfinite, values.values())):
                        raise FloatingPointError(f"Non-finite validation metrics for {sample.id}/{mode}")
                    bins["mode"][mode].append(values)
                    for key in ("phase", "insertion_interval", "waiting_step"):
                        bins[key][str(example.info[key])].append(values)
                    frames = _frame_losses(window, pred, target, active_mask)
                    for sigma, fm in zip(example.info["sigmas"], frames, strict=True):
                        if fm is not None:
                            bins["sigma"][_sigma_bin(sigma)].append({"loss": fm})
                    for moving, fm in zip(example.info["moving"], frames, strict=True):
                        if fm is not None:
                            bins["motion"]["moving" if moving else "waiting"].append({"loss": fm})
                # The primary checkpoint metric follows the configured training mixture.
                primary.append(weighted)
                per_original.append(
                    {
                        "id": sample.id,
                        "subset": sample.subset,
                        "loss": weighted,
                        "mode_losses": by_mode,
                        "mask_type": example.info["mask_type"],
                        "bbox": example.info["bbox"],
                        "seed": example.seed,
                    }
                )
                for key in ("subset", "source", "stride", "mask_type"):
                    bins[key][str(example.info[key])].append({"loss": weighted})
                if inference_steps:
                    metrics = _rollout(model, example, prompt, inference_steps)
                    probes.append(
                        dict(
                            subset=sample.subset,
                            id=sample.id,
                            ids=example.ids,
                            **metrics,
                        )
                    )
    finally:
        model.train(was_training)
        random.setstate(python_rng)

    def summarize(rows: list[dict]) -> dict:
        return {
            "count": len(rows),
            **{key: fmean(row[key] for row in rows) for key in rows[0]},
        }

    return {
        "loss": fmean(primary),
        "originals": len(primary),
        "samples": per_original,
        "groups": {axis: {name: summarize(rows) for name, rows in groups.items()} for axis, groups in bins.items()},
        "inference_steps": inference_steps,
        "inference": probes,
    }
