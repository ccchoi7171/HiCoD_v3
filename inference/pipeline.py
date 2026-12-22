"""Shared input, model, and output pipeline for HiCoD inference."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import yaml
from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams
from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig
from safetensors import safe_open

from hicod.memory import MEMORY_REFERENCE_POLICIES, ObservationMemoryBank
from hicod.schedule import JointConfig
from inference.hierarchical import denoise_joint
from inference.spatial import SpatialBlendingConfig
from inference.video import read_observation, write_result
from models.ltx import (
    OACA_STAGE2_ARCHITECTURE,
    LTXVideo,
    align_frames,
    project_path,
    stage2_metadata,
)

_INFERENCE_KEYS = {
    "base_config",
    "device",
    "precision",
    "input",
    "checkpoint",
    "stage1_adapter",
    "output",
    "canvas_height",
    "canvas_width",
    "max_canvas_tokens",
    "outpaint_direction",
    "observation_position",
    "observation_size",
    "prompt",
    "negative_prompt",
    "fps",
    "frames",
    "frame_alignment",
    "guidance_scale",
    "seed",
    "composite_observation_rgb",
    "spatial_blending",
    "pipeline",
    "disable_oaca",
    "oaca_cache",
    "hierarchical",
    "oaca",
    "oaca_mode",
    "memory_reference_policy",
    "memory_query_blocks",
    "original_stage1",
    "hierarchical_overrides",
}


def resolve_joint(config: dict[str, Any], spec: dict | None) -> JointConfig:
    """Resolve the checkpoint's clock and OACA controls before loading weights."""
    if not isinstance(config, dict) or not isinstance(config.get("hierarchical"), dict):
        raise TypeError("Inference config and hierarchical settings must be mappings")
    if extra := config.keys() - _INFERENCE_KEYS:
        raise ValueError(f"Unexpected inference settings: {sorted(extra)}")
    if config.get("pipeline", "hierarchical") != "hierarchical":
        raise ValueError("pipeline must be hierarchical")
    for key in (
        "disable_oaca",
        "oaca_cache",
        "composite_observation_rgb",
        "original_stage1",
    ):
        if key in config and type(config[key]) is not bool:
            raise TypeError(f"{key} must be a YAML boolean")
    override_keys = config.get("hierarchical_overrides", ())
    if not isinstance(override_keys, (tuple, list)) or any(not isinstance(key, str) for key in override_keys):
        raise TypeError("hierarchical_overrides must be a sequence of setting names")
    override_keys = set(override_keys)
    if spec is None:
        requested = dict(config["hierarchical"])
    else:
        requested = dict(spec["hierarchical"])
        unknown = override_keys - requested.keys()
        if unknown:
            raise ValueError(f"Unknown hierarchical overrides: {sorted(unknown)}")
        requested.update({key: config["hierarchical"][key] for key in override_keys})
    try:
        joint = JointConfig(**requested)
    except TypeError as exc:
        raise ValueError(f"Invalid hierarchical settings: {exc}") from exc
    if spec is None:
        if (
            "oaca" in config
            or config.get("stage1_adapter") is not None
            or config.get("oaca_mode") is not None
            or config.get("memory_reference_policy") is not None
            or config.get("memory_query_blocks") is not None
            or config.get("original_stage1", False)
            or config.get("disable_oaca", False)
            or not config.get("oaca_cache", True)
        ):
            raise ValueError("OACA settings and Stage 1 relocation require an OACA Stage 2 checkpoint")
        return joint.for_stage1()
    if not isinstance(spec, dict) or spec.get("architecture") != OACA_STAGE2_ARCHITECTURE:
        raise ValueError("Only V3 OACA checkpoints are supported for Stage 2")
    if config.get("original_stage1") and config.get("disable_oaca"):
        raise ValueError("Original Stage 1 and adapted Cooperative diagnostics are mutually exclusive")
    saved = spec.get("oaca")
    if (
        not isinstance(saved, dict)
        or saved.get("mode") not in ("v_only", "qkv")
        or saved.get("reference_policy", "midpoint") not in MEMORY_REFERENCE_POLICIES
        or not isinstance(spec.get("hierarchical"), dict)
    ):
        raise ValueError("Invalid V3 OACA checkpoint settings")
    # Resolve the implicit policy in older checkpoints, including for nested YAML assertions.
    saved = {"reference_policy": "midpoint", **saved}
    explicit_mode = config.get("oaca_mode")
    if explicit_mode is not None and explicit_mode != saved["mode"]:
        raise ValueError(f"Requested OACA mode {explicit_mode!r} does not match checkpoint mode {saved['mode']!r}")
    explicit_policy = config.get("memory_reference_policy")
    if explicit_policy is not None and explicit_policy != saved["reference_policy"]:
        raise ValueError(
            f"Requested memory_reference_policy {explicit_policy!r} does not match checkpoint "
            f"policy {saved['reference_policy']!r}"
        )
    explicit_blocks = config.get("memory_query_blocks")
    if explicit_blocks is not None and explicit_blocks != saved.get("memory_query_blocks"):
        raise ValueError(
            "Requested memory_query_blocks "
            f"{explicit_blocks!r} does not match checkpoint value {saved.get('memory_query_blocks')!r}"
        )
    if config.get("original_stage1") and (
        explicit_mode is not None or explicit_policy is not None or explicit_blocks is not None or "oaca" in config
    ):
        raise ValueError("Original Stage 1 diagnostics do not accept OACA structure overrides")
    overrides = config.get("oaca", {})
    if not isinstance(overrides, dict):
        raise TypeError("OACA settings must be a mapping")
    for key, value in overrides.items():
        if key not in saved or value != saved[key]:
            raise ValueError(f"OACA setting {key!r} does not match the checkpoint. Use its saved architecture")
    # Only the insertion interval can vary from the checkpoint's clock.
    preset = {**spec["hierarchical"], "insertion_interval": joint.insertion_interval}
    if joint.oaca_settings() != preset:
        raise ValueError("Use the OACA checkpoint's compatible hierarchical preset")
    return joint


@torch.inference_mode()
def run(
    config: dict[str, Any],
    *,
    input_path: Path,
    checkpoint: Path | None,
    output_path: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    pipeline = config.get("pipeline", "hierarchical")
    spec = None
    if checkpoint is not None:
        with safe_open(checkpoint, framework="pt") as stream:
            spec = stage2_metadata(stream.metadata() or {})
    joint = resolve_joint(config, spec)
    blending = SpatialBlendingConfig(**config.get("spatial_blending", {}))
    device = torch.device(config.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    seed = int(config["seed"])
    model = LTXVideo(config["base_config"], device=device, precision=config.get("precision")).eval()
    scale = model.scale_factors

    source, source_fps, source_size, plan = read_observation(input_path, config, (scale.height, scale.width))
    source_frames = len(source)
    observation, frame_adjustment = align_frames(source, scale.time, config["frame_alignment"])
    del source
    processed_frames = len(observation)
    saved_frames = min(source_frames, processed_frames)
    fps = float(source_fps if config.get("fps") is None else config["fps"])
    if not fps.is_integer() or fps <= 0:
        raise ValueError("MP4 output requires an integer FPS. Set fps explicitly")
    latent_box = plan.box

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    generator = torch.Generator(device=device).manual_seed(seed)

    # The observation is encoded on its own RGB crop. No GT canvas is constructed.
    observation_rgb = observation.permute(1, 0, 2, 3).unsqueeze(0).float().div_(127.5).sub_(1)
    # Use one causal VAE timeline with LTX's overlapping temporal tiles, independent of DiT windows.
    # The pinned 2.5 diffusion decoder requires at least 40 RGB frames of temporal overlap.
    temporal = DimensionSizeConfig(tile_size=128, overlap=40)
    tiling = TileSizeConfig(frames=temporal) if processed_frames > temporal.tile_size else None
    observation_latent = model.encode_video(observation_rgb, tiling_config=tiling)[0]
    if not torch.isfinite(observation_latent).all():
        raise FloatingPointError("VAE encoder produced non-finite observation latents")
    del observation_rgb
    print(
        f"Encoded {source_frames} frames to observation {tuple(observation_latent.shape)}",
        flush=True,
    )
    guider = MultiModalGuider(MultiModalGuiderParams(cfg_scale=float(config["guidance_scale"])))
    prompts = [config["prompt"]]
    if guider.do_unconditional_generation():
        prompts.append(config.get("negative_prompt", ""))
    contexts, masks = model.encode_text(prompts)
    model.release_auxiliaries()
    print("Encoded text and released auxiliary weights", flush=True)

    root = project_path(".")
    checkpoint_value = None if checkpoint is None else checkpoint.relative_to(root)
    original_stage1 = config.get("original_stage1", False)
    if spec is not None:
        from models.checkpoint import load_adapter, load_original

        if original_stage1:
            load_original(model, spec, config.get("stage1_adapter"))
        else:
            load_adapter(
                model,
                stage1_adapter=config.get("stage1_adapter"),
                resume=checkpoint_value,
                oaca=spec["oaca"],
                hierarchical=spec["hierarchical"],
                trainable=False,
            )
    else:
        model.load_transformer(adapter_path=checkpoint_value)
    expected_spec = None if original_stage1 else spec
    if expected_spec != getattr(model, "stage2_spec", None):
        raise ValueError("Checkpoint metadata changed during inference setup")
    counts: dict[str, Any] = {}
    bank = ObservationMemoryBank(
        observation_latent,
        saved_frames,
        fps,
        plan.grid,
        latent_box,
        scale_factors=scale,
        storage_device=device,
    )
    steps = joint.denoising_steps
    generated_latent = denoise_joint(
        model,
        bank,
        contexts,
        masks,
        guider,
        generator,
        joint,
        disable_oaca=config.get("disable_oaca", False),
        use_oaca_cache=config.get("oaca_cache", True),
        stats=counts,
    )
    y1, x1, y2, x2 = latent_box
    observed_drift = (generated_latent[0, :, :, y1:y2, x1:x2] - observation_latent).abs().amax().item()
    model.release_transformer()
    decoded = model.decode_video(generated_latent, generator=generator, tiling_config=tiling)[0].float().cpu()
    if decoded.shape != (3, processed_frames, *plan.working_canvas):
        raise RuntimeError(f"Unexpected decoded video shape {tuple(decoded.shape)}")
    if not torch.isfinite(decoded).all():
        raise FloatingPointError("VAE decoder produced non-finite pixels")
    result = decoded[:, :saved_frames].permute(1, 0, 2, 3).add_(1).div_(2).clamp_(0, 1)
    write_result(
        result,
        plan,
        input_path=input_path,
        output_path=output_path,
        fps=int(fps),
        observations=observation if config.get("composite_observation_rgb", False) else None,
        spatial_blending=blending,
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    else:
        peak_gib = 0.0
    elapsed = time.perf_counter() - started
    paths = {
        "input": str(input_path.relative_to(root)),
        **({"stage2": spec} if spec else {}),
        "comparison": (
            "original_stage1"
            if original_stage1
            else "adapted_cooperative"
            if config.get("disable_oaca", False)
            else "full_oaca"
            if spec is not None
            else "stage1"
        ),
        "checkpoint": None if checkpoint is None else str(checkpoint.relative_to(root)),
        "output": str(output_path.relative_to(root)),
    }
    effective_config = {
        **config,
        "spatial_blending": asdict(blending),
        "hierarchical": asdict(joint),
        **paths,
    }
    settings = {
        **paths,
        "source_frames": source_frames,
        "source_size": list(source_size),
        "processed_frames": processed_frames,
        "saved_frames": saved_frames,
        "frame_adjustment": frame_adjustment,
        "source_fps": source_fps,
        "output_fps": fps,
        "observation_size": list(plan.observation),
        "observation_position": list(plan.position),
        "canvas_size": list(plan.canvas),
        "working_canvas_size": list(plan.working_canvas),
        "working_observation_size": list(plan.working_observation),
        "canvas_tokens": plan.grid[0] * plan.grid[1],
        "latent_box_yxyx": list(latent_box),
        "seed": seed,
        "denoising_steps": steps,
        "guidance_scale": float(config["guidance_scale"]),
        "max_observed_latent_drift": observed_drift,
        **counts,
        "pipeline": pipeline,
        "elapsed_seconds": elapsed,
        "peak_memory_gib": peak_gib,
        "effective_config": effective_config,
    }
    settings_path = output_path.with_suffix(".yaml")
    settings_path.write_text(yaml.safe_dump(settings, sort_keys=False))
    return settings
