"""Shared input, model, and output pipeline for HiCoD inference."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams
from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig
from ltx_trainer.media_utils import read_video, save_video
from safetensors import safe_open

from hicod.memory import ObservationMemoryBank
from inference.baseline import denoise_baseline
from inference.hierarchical import JointConfig, denoise_joint
from models.ltx import LTXVideo, align_frames, project_path, stage2_metadata


def resolve_position(
    value: list[int] | None,
    direction: str,
    *,
    canvas: tuple[int, int],
    observation: tuple[int, int],
) -> tuple[int, int]:
    """Return the observation's pixel-space (x, y) origin."""
    canvas_h, canvas_w = canvas
    obs_h, obs_w = observation
    if obs_h > canvas_h or obs_w > canvas_w:
        raise ValueError("Observation dimensions exceed the target canvas")
    if value is not None:
        if len(value) != 2 or not all(type(item) is int for item in value):
            raise ValueError("observation_position must be [x, y]")
        x, y = value
    elif direction == "right":
        x, y = 0, (canvas_h - obs_h) // 2
    elif direction == "left":
        x, y = canvas_w - obs_w, (canvas_h - obs_h) // 2
    elif direction == "bottom":
        x, y = (canvas_w - obs_w) // 2, 0
    elif direction == "top":
        x, y = (canvas_w - obs_w) // 2, canvas_h - obs_h
    elif direction == "center":
        x, y = (canvas_w - obs_w) // 2, (canvas_h - obs_h) // 2
    else:
        raise ValueError(f"Unsupported outpaint direction: {direction}")
    if x < 0 or y < 0 or x + obs_w > canvas_w or y + obs_h > canvas_h:
        raise ValueError("Observation position lies outside the target canvas")
    return x, y


def validate_spatial_alignment(
    *,
    canvas: tuple[int, int],
    observation: tuple[int, int],
    position: tuple[int, int],
    scale: tuple[int, int],
) -> None:
    values = (*canvas, *observation, *position)
    labels = ("canvas height", "canvas width", "observation height", "observation width", "x", "y")
    height_scale, width_scale = scale
    divisors = (height_scale, width_scale, height_scale, width_scale, width_scale, height_scale)
    invalid = [name for name, value, divisor in zip(labels, values, divisors, strict=True) if value % divisor]
    if invalid:
        raise ValueError(f"Values must align to the VAE spatial grid: {', '.join(invalid)}")


def resolve_joint(config: dict[str, Any], spec: dict | None) -> JointConfig | None:
    """Select the checkpoint-compatible hierarchical clock before loading weights."""
    obsolete = {"memory_policy", "fusion", "fusion_mode"} & config.keys()
    old_compression = "memory_compression" in config.get("hierarchical", {})
    if obsolete or old_compression:
        names = sorted(obsolete | ({"memory_compression"} if old_compression else set()))
        raise ValueError(f"Removed V2 inference setting(s): {', '.join(names)}. Use an OACA checkpoint or Stage 1.")
    oaca = isinstance(spec, dict) and spec.get("architecture") == "hicod_oaca"
    if "oaca" in config:
        requested_oaca = config["oaca"]
        if not oaca or spec is None or not isinstance(requested_oaca, dict):
            raise ValueError("An explicit OACA architecture requires an OACA checkpoint and a settings mapping")
        for key, value in requested_oaca.items():
            if key not in spec["oaca"] or value != spec["oaca"][key]:
                raise ValueError(f"OACA setting {key!r} does not match the checkpoint. Use its saved architecture")
    if not oaca and config.get("stage1_adapter") is not None:
        raise ValueError("--stage1-adapter only relocates an OACA checkpoint's recorded Stage 1 dependency")
    if not oaca and config.get("oaca_mode") is not None:
        raise ValueError("--oaca-mode requires an OACA Stage 2 checkpoint")
    if not oaca and config.get("disable_oaca", False):
        raise ValueError("--disable-oaca requires an OACA Stage 2 checkpoint")
    if not oaca and config.get("oaca_cache", True) is False:
        raise ValueError("--no-oaca-cache requires an OACA Stage 2 checkpoint")
    if config.get("pipeline", "baseline") != "hierarchical":
        if spec:
            raise ValueError("Stage 2 checkpoints require --pipeline hierarchical")
        return None
    requested = dict(config["hierarchical"])
    if config.get("waiting_override") is not None:
        requested["waiting_step"] = config["waiting_override"]
    if spec and not oaca:
        if config.get("waiting_override") is not None:
            raise ValueError("Waiting is unavailable on the V1 clock")
        preset = dict(spec["hierarchical"])
        if spec["version"] == 3:
            preset["insertion_interval"] = requested["insertion_interval"]
        elif requested["insertion_interval"] != preset["insertion_interval"]:
            raise ValueError("This legacy checkpoint requires its original insertion interval")
        if any(
            requested.get(key) != value
            for key, value in preset.items()
            if key not in {"schedule_version", "waiting_step"}
        ):
            raise ValueError("Use the V1 checkpoint's hierarchical preset")
        return JointConfig(
            **{
                **preset,
                "schedule_version": "legacy",
                "waiting_step": 30,
            }
        )
    if oaca and spec is not None:
        preset = dict(spec["hierarchical"])
        if requested.keys() != preset.keys():
            raise ValueError("OACA checkpoint requires the complete hierarchical configuration")
        for key in ("insertion_interval", "waiting_step"):
            preset[key] = requested[key]
        if requested != preset or requested.get("schedule_version") != "v2":
            raise ValueError("Use the OACA checkpoint's compatible hierarchical preset")
        explicit_mode = config.get("oaca_mode")
        if explicit_mode is not None and explicit_mode != spec["oaca"]["mode"]:
            raise ValueError(
                f"Requested OACA mode {explicit_mode!r} does not match checkpoint mode {spec['oaca']['mode']!r}"
            )
    return JointConfig(**requested)


@torch.inference_mode()
def run(config: dict[str, Any], *, input_path: Path, checkpoint: Path | None, output_path: Path) -> dict[str, Any]:
    started = time.perf_counter()
    pipeline = config.get("pipeline", "baseline")
    if pipeline not in ("baseline", "hierarchical"):
        raise ValueError("pipeline must be baseline or hierarchical")
    spec = None
    if checkpoint is not None:
        with safe_open(checkpoint, framework="pt") as stream:
            spec = stage2_metadata(stream.metadata() or {})
    joint = resolve_joint(config, spec)
    device = torch.device(config.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    seed = int(config["seed"])
    model = LTXVideo(config["base_config"], device=device, precision=config.get("precision")).eval()
    scale = model.scale_factors

    requested_frames = config.get("frames")
    if requested_frames is not None and requested_frames < 1:
        raise ValueError("frames must be positive or null")
    source, source_fps = read_video(input_path, max_frames=requested_frames)
    source_frames = source.shape[0]
    source_size = list(source.shape[-2:])
    if requested_frames is not None and source_frames < requested_frames:
        raise ValueError(f"Input has {source_frames} frames, fewer than requested {requested_frames}")
    observation, frame_adjustment = align_frames(source, scale.time, config["frame_alignment"])
    del source
    fps = float(source_fps if config.get("fps") is None else config["fps"])
    if not fps.is_integer() or fps <= 0:
        raise ValueError("The official MP4 writer requires an integer FPS; set fps explicitly")
    canvas = (int(config["canvas_height"]), int(config["canvas_width"]))

    observation_size = config.get("observation_size")
    if observation_size is not None:
        if len(observation_size) != 2:
            raise ValueError("observation_size must be [height, width]")
        # The LTX writer interprets an entire float clip as 0..255 if even
        # one interpolated pixel rounds above 1 before RGB compositing.
        observation = F.interpolate(
            observation, size=tuple(observation_size), mode="bilinear", align_corners=False
        ).clamp_(0, 1)
    obs_h, obs_w = observation.shape[-2:]
    position = resolve_position(
        config.get("observation_position"),
        config["outpaint_direction"],
        canvas=canvas,
        observation=(obs_h, obs_w),
    )
    validate_spatial_alignment(
        canvas=canvas,
        observation=(obs_h, obs_w),
        position=position,
        scale=(scale.height, scale.width),
    )
    x, y = position
    latent_box = (
        y // scale.height,
        x // scale.width,
        (y + obs_h) // scale.height,
        (x + obs_w) // scale.width,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    generator = torch.Generator(device=device).manual_seed(seed)

    # The observation is encoded on its own RGB crop. No GT canvas is constructed.
    observation_rgb = observation.permute(1, 0, 2, 3).unsqueeze(0).mul(2).sub(1)
    # Use one causal VAE timeline with LTX's overlapping temporal tiles, independent of DiT windows.
    # The pinned 2.5 diffusion decoder requires at least 40 RGB frames of temporal overlap.
    temporal = DimensionSizeConfig(tile_size=128, overlap=40)
    tiling = TileSizeConfig(frames=temporal) if joint and len(observation) > temporal.tile_size else None
    observation_latent = model.encode_video(observation_rgb, tiling_config=tiling)[0]
    if not torch.isfinite(observation_latent).all():
        raise FloatingPointError("VAE encoder produced non-finite observation latents")
    del observation_rgb
    print(f"Encoded {source_frames} frames to observation {tuple(observation_latent.shape)}", flush=True)
    guider = MultiModalGuider(MultiModalGuiderParams(cfg_scale=float(config["guidance_scale"])))
    prompts = [config["prompt"]]
    if guider.do_unconditional_generation():
        prompts.append(config.get("negative_prompt", ""))
    contexts, masks = model.encode_text(prompts)
    model.release_auxiliaries()
    print("Encoded text and released auxiliary weights", flush=True)

    canvas_size = (canvas[0] // scale.height, canvas[1] // scale.width)
    root = project_path(".")
    checkpoint_value = None if checkpoint is None else checkpoint.relative_to(root)
    if spec and spec.get("architecture") == "hicod_oaca":
        from training.stage2.long_clip import load_adapter

        requested_oaca = None
        if config.get("oaca_mode") is not None:
            requested_oaca = {**spec["oaca"], "mode": config["oaca_mode"]}
        load_adapter(
            model,
            stage1_adapter=config.get("stage1_adapter"),
            resume=checkpoint_value,
            oaca=requested_oaca,
            # K/W are legal runtime schedule ablations. Validate the saved
            # structural contract, then use the resolved runtime JointConfig.
            hierarchical=spec["hierarchical"],
            trainable=False,
        )
        if config.get("stage1_adapter") is not None:
            # The loader verified the digest. Only the dependency's location
            # may differ between the saved contract and this invocation.
            path = project_path(config["stage1_adapter"]).relative_to(root).as_posix()
            spec = {**spec, "stage1": {**spec["stage1"], "path": path}}
    else:
        if config.get("stage1_adapter") is not None:
            raise ValueError("--stage1-adapter is only used to relocate an OACA checkpoint's Stage 1 dependency")
        model.load_transformer(adapter_path=checkpoint_value)
    if spec != getattr(model, "stage2_spec", None):
        raise ValueError("Checkpoint metadata changed during inference setup")
    counts: dict[str, Any] = {}
    if joint is None:
        steps = int(config["denoising_steps"])
        generated_latent = denoise_baseline(
            model, observation_latent, latent_box, canvas_size, fps, contexts, masks, guider, generator, steps
        )
    else:
        bank = ObservationMemoryBank(
            observation_latent,
            min(source_frames, len(observation)),
            fps,
            canvas_size,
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
            disable_oaca=bool(config.get("disable_oaca", False)),
            use_oaca_cache=bool(config.get("oaca_cache", True)),
            stats=counts,
        )
    y1, x1, y2, x2 = latent_box
    observed_drift = (generated_latent[0, :, :, y1:y2, x1:x2] - observation_latent).abs().amax().item()
    model.release_transformer()
    decoded = model.decode_video(generated_latent, generator=generator, tiling_config=tiling)[0].float().cpu()
    if decoded.shape != (3, len(observation), *canvas):
        raise RuntimeError(f"Unexpected decoded video shape {tuple(decoded.shape)}")
    if not torch.isfinite(decoded).all():
        raise FloatingPointError("VAE decoder produced non-finite pixels")
    result = decoded.add(1).div(2).clamp(0, 1)
    if config.get("composite_observation_rgb", False):
        result[:, :, y : y + obs_h, x : x + obs_w] = observation.permute(1, 0, 2, 3)
    if frame_adjustment > 0:
        result = result[:, :source_frames]
    save_video(result, output_path, fps=fps, video_format="CFHW")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    else:
        peak_gib = 0.0
    elapsed = time.perf_counter() - started
    paths = {
        "input": str(input_path.relative_to(root)),
        **({"stage2": spec} if spec else {}),
        "checkpoint": None if checkpoint is None else str(checkpoint.relative_to(root)),
        "output": str(output_path.relative_to(root)),
    }
    effective_config = {
        **{k: v for k, v in config.items() if k != "waiting_override"},
        **({"hierarchical": asdict(joint)} if joint else {}),
        **paths,
    }
    settings = {
        **paths,
        "source_frames": source_frames,
        "source_size": source_size,
        "processed_frames": int(observation.shape[0]),
        "saved_frames": int(result.shape[1]),
        "frame_adjustment": frame_adjustment,
        "source_fps": source_fps,
        "output_fps": fps,
        "observation_size": [obs_h, obs_w],
        "observation_position": [x, y],
        "canvas_size": list(canvas),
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
