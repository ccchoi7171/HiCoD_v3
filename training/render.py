"""Fixed full-video reconstructions isolated from the training process."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams
from ltx_core.devices import cleanup_accelerator_memory
from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig
from ltx_trainer.media_utils import read_video, save_video

from hicod.memory import ObservationMemoryBank
from hicod.schedule import JointConfig
from inference.hierarchical import denoise_joint
from models.ltx import OACA_STAGE2_ARCHITECTURE, LTXVideo, project_path
from training.data import read_ground_truth, read_text_features
from training.index import Sample
from training.monitor import _atomic_json
from training.objective import training_context
from training.observation import encode_active_crops, read_active_crops
from training.stage1.active import prepare, read_draw
from training.stage2.active import (
    encode_full_observation,
    read_full_observation,
    rgb_mask,
)
from training.stage2.source_cache import CachedSample, load_observation


class RenderChildError(RuntimeError):
    """A decoder child failed and the selected policy requires training to stop."""


@dataclass
class _ChildFailure(Exception):
    row: dict
    critical: bool = False


@dataclass
class _RenderExample:
    bank: ObservationMemoryBank
    text: tuple[torch.Tensor, torch.Tensor]


@dataclass
class _Stage2RenderDraw:
    metadata: dict
    features: dict[str, torch.Tensor]
    info: dict[str, int]
    observed: torch.Tensor | None = None
    full_rgb: bool = False


def _render_config(cfg: dict) -> dict:
    """Supply the Stage 1 keys needed to replay the shared fixed Short draw."""
    sampling = cfg.get("sampling", {})
    return {
        **cfg,
        "active_count": cfg.get("active_count", sampling.get("active_count", 16)),
        "long_min_stride": cfg.get("long_min_stride", 2),
        "long_repeats": cfg.get("long_repeats", 1),
        "caption_dropout": 0.0,
    }


def _pixel_mask(mask: torch.Tensor, scale: tuple[int, int], expected: tuple[int, int]) -> torch.Tensor:
    if mask.dtype != torch.bool or mask.ndim != 2:
        raise ValueError("Expected a two-dimensional boolean generation mask")
    result = mask.repeat_interleave(scale[0], 0).repeat_interleave(scale[1], 1)
    if result.shape != expected:
        raise ValueError("Generation mask and decoded RGB canvas do not align")
    return result


def _failure(
    identifier: str,
    reason: str,
    *,
    returncode: int | None = None,
    timed_out: bool = False,
    exception_type: str | None = None,
    stderr: str = "",
) -> _ChildFailure:
    signum = -returncode if returncode is not None and returncode < 0 else None
    signal_name = None
    if signum is not None:
        try:
            signal_name = signal.Signals(signum).name
        except ValueError:
            signal_name = f"SIG{signum}"
    critical_signals = {signal.SIGINT, signal.SIGTERM, signal.SIGKILL}
    message = (reason + "\n" + stderr).lower()
    critical = (
        (not timed_out and signum in critical_signals)
        or exception_type
        in {
            "FloatingPointError",
            "KeyboardInterrupt",
            "SystemExit",
            "OutOfMemoryError",
            "MemoryError",
            "NameError",
            "ImportError",
            "ModuleNotFoundError",
            "AssertionError",
            "PermissionError",
            "AttributeError",
            "TypeError",
            "KeyError",
            "ChildProtocolError",
        }
        or "no space left on device" in message
        or "read-only file system" in message
        or "out of memory" in message
        or "non-finite" in message
        or re.search(r"\bnan\b", message) is not None
        or "cuda error" in message
        or "hip error" in message
        or "device-side assert" in message
        or "illegal memory access" in message
    )
    return _ChildFailure(
        {
            "id": identifier,
            "reason": reason,
            "returncode": returncode,
            "signal": signal_name,
            "timed_out": timed_out,
            "exception_type": exception_type,
            "stderr_tail": stderr[-4000:] or None,
        },
        critical,
    )


def _terminate_group(process: subprocess.Popen, timeout: float = 5.0) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait()


def _decode_in_child(job: dict, workspace: Path, timeout: int) -> dict:
    """Decode one latent in a clean process and return its validated result."""
    job_path = workspace / "job.pt"
    result_path = workspace / "result.json"
    torch.save(job, job_path)
    env = os.environ.copy()
    for name, keys in (
        ("triton", ("TRITON_CACHE_DIR",)),
        ("cuda", ("CUDA_CACHE_PATH",)),
        ("xdg", ("XDG_CACHE_HOME",)),
        ("tmp", ("TMPDIR", "TMP", "TEMP")),
    ):
        path = workspace / name
        path.mkdir(parents=True, exist_ok=True)
        env.update(dict.fromkeys(keys, str(path)))
    command = [sys.executable, "-m", "training.render", "--decode-job", str(job_path)]
    process = subprocess.Popen(
        command,
        cwd=project_path("."),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _terminate_group(process)
        raise _failure(
            job["id"],
            f"VAE decode exceeded {timeout} seconds",
            returncode=process.returncode,
            timed_out=True,
        )
    except BaseException:
        _terminate_group(process)
        raise
    if process.returncode:
        payload = None
        if result_path.is_file():
            try:
                payload = json.loads(result_path.read_text())
            except (OSError, json.JSONDecodeError):
                pass
        payload = payload if isinstance(payload, dict) else {}
        reason = str(payload.get("reason") or f"VAE child exited with {process.returncode}")
        exception_type = payload.get("exception_type")
        if process.returncode > 0 and not exception_type:
            exception_type = "ChildProtocolError"
        raise _failure(
            job["id"],
            reason,
            returncode=process.returncode,
            exception_type=exception_type,
            stderr=stderr or stdout,
        )
    if not result_path.is_file():
        raise _failure(
            job["id"],
            "VAE child exited without a result",
            exception_type="ChildProtocolError",
            returncode=process.returncode,
            stderr=stderr,
        )
    result = json.loads(result_path.read_text())
    if result.get("id") != job["id"] or result.get("status") != "ok":
        raise _failure(
            job["id"],
            "VAE child returned an invalid result",
            exception_type="ChildProtocolError",
            returncode=process.returncode,
        )
    return result


@torch.inference_mode()
def _child_main(job_path: Path) -> int:
    """Process entry point that owns VAE decoding, source RGB and MP4 writing."""
    workspace = job_path.parent
    result_path = workspace / "result.json"
    try:
        job = torch.load(job_path, map_location="cpu", weights_only=True)
        model = LTXVideo(
            job["base_config"],
            device=torch.device(job["device"]),
            precision=job["precision"],
        ).eval()
        generator = torch.Generator(device=model.device)
        generator.set_state(job["generator_state"])
        latent = job["latent"].to(model.device)
        temporal = DimensionSizeConfig(tile_size=128, overlap=40)
        tiling = TileSizeConfig(frames=temporal) if job["source_frames"] > temporal.tile_size else None
        decoded = model.decode_video(latent, generator=generator, tiling_config=tiling)[0].float().cpu()
        if not torch.isfinite(decoded).all():
            raise FloatingPointError(f"{job['id']}: non-finite decoded RGB")
        decoded.add_(1).div_(2).clamp_(0, 1)
        source, source_fps = read_video(project_path(job["source"]), max_frames=job["source_frames"])
        height, width = (
            value * scale for value, scale in zip(job["generation_mask"].shape, job["spatial_scale"], strict=True)
        )
        expected = (job["source_frames"], 3, height, width)
        if source.shape != expected or decoded.shape != (3, job["source_frames"], height, width):
            raise ValueError(f"{job['id']}: expected source and decoded RGB at {expected}")
        target = source.permute(1, 0, 2, 3)
        mask = _pixel_mask(
            job["generation_mask"],
            tuple(job["spatial_scale"]),
            tuple(decoded.shape[-2:]),
        )
        mse = (decoded[:, :, mask] - target[:, :, mask]).float().square().mean().item()
        if not math.isfinite(mse):
            raise FloatingPointError(f"{job['id']}: non-finite reconstruction")
        x, y, right, bottom = job["bbox_pixel"]
        decoded[:, :, y:bottom, x:right] = target[:, :, y:bottom, x:right]
        observed_error = (decoded[:, :, y:bottom, x:right] - target[:, :, y:bottom, x:right]).abs().amax().item()
        final_path = project_path(job["output"])
        final_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = workspace / "output.mp4"
        save_video(decoded, temporary_output, fps=float(source_fps), video_format="CFHW")
        if not temporary_output.is_file() or not temporary_output.stat().st_size:
            raise OSError("MP4 writer did not produce a nonempty file")
        temporary_output.replace(final_path)
        result = {
            "status": "ok",
            "id": job["id"],
            "output": final_path.relative_to(project_path(".")).as_posix(),
            "frames": int(decoded.size(1)),
            "fps": float(source_fps),
            "generated_pixels_per_frame": int(mask.sum()),
            "generated_rgb_mse": mse,
            "generated_rgb_psnr": None if mse == 0 else -10.0 * math.log10(mse),
            "max_observed_rgb_error": observed_error,
        }
        _atomic_json(result_path, result)
        return 0
    except Exception as error:  # noqa: BLE001 - serialize arbitrary child failures for the parent
        result = {
            "status": "error",
            "id": str(locals().get("job", {}).get("id", "unknown")),
            "reason": str(error) or type(error).__name__,
            "exception_type": type(error).__name__,
        }
        try:
            _atomic_json(result_path, result)
        except OSError:
            pass
        return 1


def _summary(
    directory: Path,
    cfg: dict,
    epoch: int,
    policy: str,
    rows: list[dict],
    skipped: list[dict],
    started: float,
    stop_error: _ChildFailure | None,
    stage2_spec: dict | None,
) -> dict:
    generated_weights = [row["generated_pixels_per_frame"] * row["frames"] for row in rows]
    generated_samples = sum(generated_weights)
    generated_mse = (
        sum(row["generated_rgb_mse"] * weight for row, weight in zip(rows, generated_weights, strict=True))
        / generated_samples
        if generated_samples
        else None
    )
    report = {
        "epoch": epoch,
        **({"validation_id": cfg["_validation_id"]} if cfg.get("_validation_id") is not None else {}),
        "policy": policy,
        "samples": rows,
        "skipped": skipped,
        "stopped": stop_error is not None,
        "stop_reason": stop_error.row if stop_error is not None else None,
        "stage2_spec": stage2_spec,
        "mean_generated_rgb_mse": (sum(row["generated_rgb_mse"] for row in rows) / len(rows) if rows else None),
        "generated_rgb_mse": generated_mse,
        "generated_rgb_psnr": (None if generated_mse in (None, 0) else -10.0 * math.log10(generated_mse)),
        "generated_rgb_values": generated_samples * 3,
        "seconds": time.perf_counter() - started,
    }
    _atomic_json(directory / "summary.json", report)
    return report


def _render_paths(directory: Path, sample: Sample, stage2: bool) -> tuple[Path, Path]:
    """Keep Stage 1 flat while namespacing Stage 2 originals by subset."""
    parent = directory / sample.subset if stage2 else directory
    video = parent / f"{sample.id}.mp4"
    metadata_name = f"{sample.id}.sample.json" if not stage2 and sample.id == "summary" else f"{sample.id}.json"
    return video, parent / metadata_name


def _render_one(
    model: LTXVideo,
    sample: Sample,
    cfg: dict,
    render_cfg: dict,
    joint: JointConfig,
    directory: Path,
    jobs: Path,
    timeout: int,
    epoch: int,
    stage2_spec: dict | None,
) -> dict:
    """Produce one latent in the parent and delegate all RGB work to a child."""
    tick = time.perf_counter()
    metadata: dict = {}
    seed: int | None = None
    try:
        stage2 = stage2_spec is not None and stage2_spec.get("architecture") == OACA_STAGE2_ARCHITECTURE
        source_video = sample.video
        if isinstance(sample, CachedSample):
            source_video = project_path(Path(cfg["data"]["videos"]) / sample.subset / f"{sample.id}.mp4")
            if not source_video.is_file():
                raise FileNotFoundError(f"Validation RGB rendering requires the original video: {source_video}")
        draw = _stage2_render_draw(sample, cfg) if stage2 else read_draw(sample, render_cfg, epoch=-1, repeat=0)
        metadata = draw.metadata
        example = (
            _prepare_stage2_render(model, sample, draw)
            if stage2
            else prepare(model, draw, empty_prompt=None, profile=True)
        )
        seed = random.Random(f"render/{cfg['seed']}/{sample.subset}/{sample.id}").getrandbits(63)
        generator = torch.Generator(device=model.device).manual_seed(seed)
        inference_stats: dict = {}
        generated = denoise_joint(
            model,
            example.bank,
            example.text[0],
            example.text[1],
            MultiModalGuider(MultiModalGuiderParams(cfg_scale=1.0)),
            generator,
            joint,
            stats=inference_stats,
        )
        if not torch.isfinite(generated).all():
            raise FloatingPointError(f"{sample.id}: non-finite generated latent")
        y1, x1, y2, x2 = example.bank.box
        latent_drift = (
            (generated[0, :, :, y1:y2, x1:x2] - example.bank.latent[:, : generated.size(2)]).abs().amax().item()
        )
        if not math.isfinite(latent_drift) or latent_drift != 0:
            raise FloatingPointError(f"{sample.id}: non-finite reconstruction or observed latent drift")
        path, metadata_path = _render_paths(directory, sample, stage2)
        path.parent.mkdir(parents=True, exist_ok=True)
        job = {
            "id": sample.id,
            "base_config": cfg["base_config"],
            "device": str(model.device),
            "precision": cfg["precision"],
            "latent": generated.detach().cpu(),
            "generator_state": generator.get_state().cpu(),
            "source": source_video.relative_to(project_path(".")).as_posix(),
            "source_frames": 1 + (example.bank.num_frames - 1) * model.scale_factors.time,
            "output": path.relative_to(project_path(".")).as_posix(),
            "generation_mask": metadata["generation_mask"].cpu(),
            "spatial_scale": (model.scale_factors.height, model.scale_factors.width),
            "bbox_pixel": metadata["bbox_pixel"],
        }
        del generated, example, draw
        cleanup_accelerator_memory(model.device)
        try:
            with tempfile.TemporaryDirectory(dir=jobs, prefix=f"{epoch:03d}-{sample.id}-") as temporary:
                child = _decode_in_child(job, Path(temporary), timeout)
        except _ChildFailure as failure:
            failure.row.update(
                subset=sample.subset,
                epoch=epoch,
                seed=seed,
                mask_type=metadata.get("mask_type"),
                generation_ratio=metadata.get("actual_generation_ratio"),
                elapsed_seconds=time.perf_counter() - tick,
            )
            raise
        row = {
            **{key: value for key, value in child.items() if key != "status"},
            "subset": sample.subset,
            "epoch": epoch,
            "seed": seed,
            "mask_type": metadata["mask_type"],
            "generation_ratio": metadata["actual_generation_ratio"],
            "bbox_pixel": metadata["bbox_pixel"],
            "max_observed_latent_drift": latent_drift,
            "stage2_spec": stage2_spec,
            "inference_stats": inference_stats,
            "elapsed_seconds": time.perf_counter() - tick,
        }
        _atomic_json(metadata_path, row)
        return row
    finally:
        cleanup_accelerator_memory(model.device)


@torch.no_grad()
def _prepare_stage2_render(model: LTXVideo, sample: Sample, draw) -> _RenderExample:
    """Build the full validation bank using the same observed crops as the FM validation draw."""
    metadata = draw.metadata
    valid = int(draw.info["valid"])
    ids = tuple(range(valid))
    observed = draw.observed
    if draw.full_rgb:
        rgb = read_full_observation(sample, metadata, draw.info["frames"])
        observed = encode_full_observation(model, rgb)
    elif observed is None:
        crops = read_active_crops(
            sample.video,
            metadata,
            ids,
            int(draw.info["cache_latent_count"]),
            fixed_length=sample.subset == "121f",
        )
        observed = encode_active_crops(model, crops, metadata)
    x1, y1, x2, y2 = metadata["bbox_latent"]
    canvas_h, canvas_w = metadata["canvas_size"]
    canvas_size = (canvas_h // model.scale_factors.height, canvas_w // model.scale_factors.width)
    bank = ObservationMemoryBank(
        observed,
        int(draw.info["frames"]),
        metadata["fps"],
        canvas_size,
        (y1, x1, y2, x2),
        model.scale_factors,
        storage_device=model.device,
        original_ids=ids,
        total_frames=valid,
    )
    text = training_context(model, draw.features, drop_caption=False, empty_prompt=None)
    return _RenderExample(bank, text)


@torch.no_grad()
def _stage2_render_draw(sample: Sample, cfg: dict) -> _Stage2RenderDraw:
    """Replay Stage 2's fixed validation crop/text without reading GT latent values."""
    from training.stage2.validation import cases_for

    plan = cases_for(sample, cfg, validation=True)[0]
    cached, frames, valid = read_ground_truth(sample)
    cache_latent_count = int(cached.shape[1])
    del cached
    if isinstance(sample, CachedSample):
        observed, metadata = load_observation(sample, plan.mask_slot, tuple(range(valid)))
    else:
        observed = None
        draw_seed = f"{cfg['seed']}/{plan.seed}/{sample.subset}/{sample.id}/1"
        metadata = rgb_mask(sample, cfg, plan, draw_seed)
    return _Stage2RenderDraw(
        metadata,
        read_text_features(sample),
        {"valid": valid, "frames": frames, "cache_latent_count": cache_latent_count},
        observed,
        full_rgb=observed is None and cfg.get("sampling", {}).get("strategy") == "disjoint_full",
    )


@torch.inference_mode()
def render_validation(
    model: LTXVideo,
    held_out: list[Sample],
    cfg: dict,
    output: Path,
    epoch: int,
) -> dict:
    """Denoise in the trainer, then isolate VAE decoding and MP4 I/O per video."""
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Validation render epoch must be a nonnegative integer")
    raw_stage2_spec = getattr(model, "stage2_spec", None)
    stage2 = cfg.get("stage") == "stage2"
    oaca = isinstance(raw_stage2_spec, dict) and raw_stage2_spec.get("architecture") == OACA_STAGE2_ARCHITECTURE
    if stage2 != oaca:
        raise ValueError("Stage 2 validation rendering requires a loaded OACA checkpoint")
    allowed = ("121f", "longvideos") if stage2 else ("121f",)
    if not held_out or any(sample.subset not in allowed or sample.split != "validation" for sample in held_out):
        label = "Short and Long" if stage2 else "fixed Short"
        raise ValueError(f"Validation rendering requires {label} validation originals")
    policy = cfg.get("render_on_error", "stop")
    timeout = cfg.get("render_timeout", 600)
    if policy not in ("stop", "skip") or type(timeout) is not int or timeout < 1:
        raise ValueError("Expected render_on_error stop/skip and a positive integer render_timeout")
    render_cfg = _render_config(cfg)
    inference_cfg = json.loads(json.dumps(cfg.get("hierarchical", {})))
    if not inference_cfg:
        import yaml

        inference_cfg = yaml.safe_load(project_path("configs/inference.yaml").read_text())["hierarchical"]
    joint = JointConfig(**inference_cfg)
    if not stage2:
        joint = joint.for_stage1()
    stage2_spec = json.loads(json.dumps(raw_stage2_spec, allow_nan=False)) if raw_stage2_spec is not None else None
    directory = output / "validation" / f"epoch_{epoch:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    jobs = output / ".render_jobs"
    jobs.mkdir(exist_ok=True)
    modes = [(module, module.training) for module in model.modules()]
    python_rng = random.getstate()
    rows: list[dict] = []
    skipped: list[dict] = []
    devices = [model.device] if model.device.type == "cuda" else []
    started = time.perf_counter()
    stop_error = None
    try:
        model.eval()
        with torch.random.fork_rng(devices=devices):
            for sample in held_out:
                sample_started = time.perf_counter()
                try:
                    row = _render_one(
                        model,
                        sample,
                        cfg,
                        render_cfg,
                        joint,
                        directory,
                        jobs,
                        timeout,
                        epoch,
                        stage2_spec,
                    )
                except _ChildFailure as child_error:
                    failure = child_error
                except (ValueError, RuntimeError, OSError, ArithmeticError) as error:
                    failure = _failure(
                        sample.id, str(error) or type(error).__name__, exception_type=type(error).__name__
                    )
                    failure.row.update(
                        subset=sample.subset, epoch=epoch, elapsed_seconds=time.perf_counter() - sample_started
                    )
                else:
                    rows.append(row)
                    continue
                skipped.append(failure.row)
                print(json.dumps({"event": "render_failed", **failure.row}, allow_nan=False), flush=True)
                if failure.critical or policy == "stop":
                    stop_error = failure
                    break
    finally:
        cleanup_accelerator_memory(model.device)
        for module, mode in modes:
            module.training = mode
        random.setstate(python_rng)
    report = _summary(directory, cfg, epoch, policy, rows, skipped, started, stop_error, stage2_spec)
    if stop_error is not None:
        raise RenderChildError(json.dumps(stop_error.row, allow_nan=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--decode-job", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(_child_main(args.decode_job))


if __name__ == "__main__":
    main()
