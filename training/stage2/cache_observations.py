"""Build three full-timeline observation caches from distinct RGB crops per original."""

from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import os
import re
import signal
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import av
import torch
import yaml
from av.video.reformatter import Interpolation
from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig

from hicod.memory import ObservationMemoryBank
from models.ltx import LTXVideo, project_path
from training.masking import SCALE, observation_slot_mask
from training.stage2.source_cache import STRIDE, _validate_cache

SCHEMA = 2
SLOTS = 3
CANVAS = 768
ENCODING = "ltx25-rgb24-observed-crop-bf16-pad8-temporal128-overlap40-valid-v1"
SHORT_ENCODING = "ltx25-stage1-rgb24-observed-crop-bf16-121f-epoch-masks-v1"


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def read_catalog(path: Path, subset: str = "longvideos") -> list[dict]:
    catalog = json.loads(path.read_text())
    if subset not in ("121f", "longvideos") or not isinstance(catalog, list) or not catalog:
        raise ValueError(f"{path}: expected a nonempty Short or Long source catalog")
    ids = set()
    for row in catalog:
        sample_id = row["sample_id"]
        if not isinstance(sample_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", sample_id) or sample_id in ids:
            raise ValueError(f"{path}: invalid or duplicate {subset} ID {sample_id!r}")
        if type(row["frames"]) is not int or row["frames"] < 1:
            raise ValueError(f"{sample_id}: missing RGB frame count")
        if subset == "121f" and row["frames"] != 121:
            raise ValueError(f"{sample_id}: Short observations require exactly 121 RGB frames")
        if row.get("subset", subset) != subset:
            raise ValueError(f"{sample_id}: catalog subset differs from {subset}")
        # Both training stages independently resolve the shared paths from these IDs.
        for role, expected in {
            "video": f"dataset/videos/{subset}/{sample_id}.mp4",
            "gt": f"cache/videos/{subset}/{sample_id}.pt",
            "condition": f"cache/captions/{subset}/{sample_id}.pt",
        }.items():
            if row["paths"][role] != expected or len(row["stamps"][role]) != 2:
                raise ValueError(f"{sample_id}: unexpected {role} path or fingerprint")
        ids.add(sample_id)
    return catalog


def make_slots(
    source: dict, mask_cfg: dict, seed: int, vae_identity: str, *, subset: str = "longvideos"
) -> list[dict]:
    sample_id = source["sample_id"]
    shard = hashlib.sha256(sample_id.encode()).hexdigest()[:2]
    slots = []
    for index in range(SLOTS):
        mask = observation_slot_mask(subset, sample_id, index, seed, mask_cfg)
        bbox = mask["bbox_latent"]
        encoding = SHORT_ENCODING if subset == "121f" else ENCODING
        shard_dir = f"shards/epoch_{index + 1:02d}" if subset == "121f" else "shards"
        slots.append(
            {
                "index": index,
                "path": f"{shard_dir}/{shard}/{sample_id}-{index}.pt",
                "identity": _digest([encoding, vae_identity, sample_id, index, source["frames"], source["stamps"], bbox]),
                **{
                    key: mask[key]
                    for key in (
                        "bbox_latent",
                        "bbox_pixel",
                        "mask_type",
                        "actual_generation_ratio",
                    )
                },
            }
        )
    return slots


def read_source_rgb(
    path: Path, count: int, bbox_pixel: tuple[int, int, int, int] | list[int] | None = None, *, subset="longvideos"
) -> torch.Tensor:
    """Decode real presentation timestamps and retain only the requested pixels in CPU memory."""
    x1, y1, x2, y2 = (0, 0, CANVAS, CANVAS) if bbox_pixel is None else bbox_pixel
    if count < 1 or not 0 <= x1 < x2 <= CANVAS or not 0 <= y1 < y2 <= CANVAS:
        raise ValueError(f"{path}: expected a nonempty timeline and observation rectangle")
    if subset not in ("121f", "longvideos") or (subset == "121f" and count != 121):
        raise ValueError(f"{path}: Short observations require exactly 121 RGB frames")
    # PyAV's default RGB24 conversion is the Stage 1 training path.
    conversion = {} if subset == "121f" else {"interpolation": Interpolation.LANCZOS}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context
        if (codec.width, codec.height, stream.average_rate, stream.frames) != (CANVAS, CANVAS, 24, count):
            raise ValueError(f"{path}: RGB dimensions, frame rate or frame count differs from the catalog")
        codec.thread_count = 4
        origin = stream.start_time or 0
        rgb = torch.empty((count, y2 - y1, x2 - x1, 3), dtype=torch.uint8)
        pixels = rgb.numpy()
        decoded = 0
        for frame in container.decode(video=0):
            if decoded >= count or frame.pts is None or (frame.pts - origin) * stream.time_base * 24 != decoded:
                raise ValueError(f"{path}: noncontiguous RGB presentation timestamp at frame {decoded}")
            pixels[decoded] = frame.to_ndarray(format="rgb24", **conversion)[y1:y2, x1:x2]
            decoded += 1
    if decoded != count:
        raise ValueError(f"{path}: expected {count} RGB frames, decoded {decoded}")
    return rgb


def decode_video(source: dict, subset: str = "longvideos") -> torch.Tensor:
    """Check the indexed inputs and decode the original once for all three masks."""
    path = project_path(source["paths"]["video"])
    for role in ("video", "gt", "condition"):
        shared = project_path(source["paths"][role])
        if _stamp(shared) != source["stamps"][role]:
            raise ValueError(f"{shared}: {role} changed after cataloging")
    rgb = read_source_rgb(path, source["frames"], subset=subset)
    if _stamp(path) != source["stamps"]["video"]:
        raise ValueError(f"{path}: video changed during decoding")
    return rgb


@torch.inference_mode()
def _encode_long(model, crop: torch.Tensor) -> torch.Tensor:
    """Use inference's RGB normalization, causal padding and LTX temporal tiles."""
    count, height, width, _ = crop.shape
    padded = count + (1 - count) % STRIDE
    # Inference normalizes RGB in FP32 then the LTX encoder casts each tile to BF16.
    # Limit temporary FP32 storage to 16 frames. Preserve inference's FCHW layout.
    normalized = torch.empty((padded, 3, height, width), dtype=torch.bfloat16)
    for start in range(0, count, 16):
        stop = min(count, start + 16)
        pixels = crop[start:stop].permute(0, 3, 1, 2)
        normalized[start:stop].copy_(pixels.float().div_(127.5).sub_(1))
    if count < padded:
        normalized[count:].copy_(normalized[count - 1 : count].expand_as(normalized[count:]))
    temporal = DimensionSizeConfig(tile_size=128, overlap=40)
    tiling = TileSizeConfig(frames=temporal) if padded > temporal.tile_size else None
    return model.encode_video(normalized.permute(1, 0, 2, 3).unsqueeze(0), tiling_config=tiling)


@torch.inference_mode()
def encode_crop(
    model,
    frames: torch.Tensor,
    bbox_pixel: list[int] | tuple[int, ...],
    *,
    subset: str = "longvideos",
    require_bf16: bool = True,
    output_device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Encode only the visible RGB as Stage 1 Short or as a full Long inference timeline."""
    if frames.device.type != "cpu" or frames.dtype != torch.uint8 or frames.ndim != 4 or frames.size(-1) != 3:
        raise ValueError("Expected decoded CPU RGB24 [F,H,W,3]")
    count, height, width, _ = frames.shape
    x1, y1, x2, y2 = bbox_pixel
    if count < 1 or not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height or any(edge % SCALE for edge in bbox_pixel):
        raise ValueError("Observation rectangle must be nonempty and aligned to the VAE grid")
    crop = frames[:, y1:y2, x1:x2]
    if subset == "121f":
        if count != 121:
            raise ValueError("Short observations require exactly 121 RGB frames")
        # Stage 1 uses the native byte normalization and a single 121-frame encoder call.
        bank = ObservationMemoryBank.from_video(
            model, crop.contiguous().permute(0, 3, 1, 2).to(model.device),
            fps=24, canvas_size=(height // SCALE, width // SCALE),
            box=(y1 // SCALE, x1 // SCALE, y2 // SCALE, x2 // SCALE),
            storage_device=output_device,
        )
        output = bank.latent.unsqueeze(0)
    elif subset == "longvideos":
        output = _encode_long(model, crop)
    else:
        raise ValueError(f"Unknown observation subset {subset}")
    valid = 1 + (count - 1) // STRIDE
    expected = (
        1,
        128,
        1 + (count - 1 + STRIDE - 1) // STRIDE,
        (y2 - y1) // SCALE,
        (x2 - x1) // SCALE,
    )
    allowed_dtypes = (torch.bfloat16,) if require_bf16 else (torch.bfloat16, torch.float32)
    if tuple(output.shape) != expected or output.dtype not in allowed_dtypes:
        raise ValueError(f"VAE output must be {allowed_dtypes} {expected}, received {output.dtype} {tuple(output.shape)}")
    # A final padded anchor has no original RGB frame ID and may never enter a training draw.
    result = output[0, :, :valid].to(
        device=output_device, dtype=torch.bfloat16, memory_format=torch.contiguous_format
    ).contiguous()
    if not torch.isfinite(result).all():
        raise FloatingPointError("VAE produced non-finite observation latents")
    return result


@contextmanager
def _atomic_file(path: Path, *, binary=False, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.writing")
    try:
        with temporary.open("wb" if binary else "w") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)  # Publish without replacing an existing immutable artifact.
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_file(path: Path, data: dict, *, exclusive=False) -> None:
    with _atomic_file(path, exclusive=exclusive) as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _save_slot(root: Path, row: dict, slot: dict, latents: torch.Tensor) -> None:
    path = root / slot["path"]
    if path.exists():
        # An NFS link request can succeed on the server even when the client sees a transient error.
        _validate_cache(
            path, SCHEMA, row["id"], slot["index"], slot["identity"], row["num_frames"], slot["bbox_latent"]
        )
        return
    payload = {
        "schema": SCHEMA,
        "sample_id": row["id"],
        "slot": slot["index"],
        "identity": slot["identity"],
        "source_frames": row["num_frames"],
        "valid_latent_frames": 1 + (row["num_frames"] - 1) // STRIDE,
        "fps": 24,
        "canvas_size": [24, 24],
        "bbox_latent": slot["bbox_latent"],
        "latents": latents,
    }
    with _atomic_file(path, binary=True, exclusive=True) as stream:
        torch.save(payload, stream)


def _write_manifest(path: Path, rows: list[dict], *, exclusive=False) -> None:
    with _atomic_file(path, exclusive=exclusive) as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def _retry_io(operation, description: str, *args):
    """Retry transient storage failures once. Corrupt input, full disks and GPU failures remain visible."""
    try:
        return operation(*args)
    except OSError as error:
        if error.errno not in {errno.ESTALE, errno.EIO, errno.ETIMEDOUT, errno.ECONNRESET}:
            raise
        print(f"{_now()} retrying {description} after {error}", flush=True)
    time.sleep(2)
    return operation(*args)


def materialize(
    root: Path,
    catalog: list[dict],
    mask_cfg: dict,
    seed: int,
    vae_identity: str,
    model,
    *,
    subset: str = "longvideos",
    max_new_slots: int | None = None,
    stop_requested=lambda: False,
) -> dict:
    """Create or resume a catalog in a dedicated directory. Only complete triplets enter manifests."""
    if mask_cfg["canvas_size"] != CANVAS or (max_new_slots is not None and max_new_slots < 1):
        raise ValueError("Expected the 768px training mask and a positive slot limit")
    if subset not in ("121f", "longvideos") or (subset == "121f" and any(row["frames"] != 121 for row in catalog)):
        raise ValueError("Expected a Long catalog or Short originals with exactly 121 RGB frames")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A cache producer already holds {root}") from error
        spec = {
            "schema": SCHEMA,
            "encoding": SHORT_ENCODING if subset == "121f" else ENCODING,
            "catalog_sha256": _digest(catalog),
            "vae_sha256": vae_identity,
            "seed": seed,
            "spatial_mask": mask_cfg,
            "slots_per_video": SLOTS,
        }
        if subset == "121f":
            spec["subset"] = subset
        config_path, partial, final = (root / name for name in ("run.json", "manifest.partial.jsonl", "manifest.jsonl"))
        if config_path.exists():
            if json.loads(config_path.read_text()) != spec:
                raise ValueError(f"{config_path}: cache inputs differ from the original run")
        else:
            if any(
                (root / name).exists()
                for name in (
                    "shards",
                    "manifest.jsonl",
                    "manifest.partial.jsonl",
                    "status.json",
                )
            ):
                raise ValueError(f"{root}: refusing to adopt an existing unrelated cache")
            _json_file(config_path, spec, exclusive=True)

        started = time.monotonic()
        status: dict = {
            "state": "indexing",
            "started_at": _now(),
            "total_videos": len(catalog),
            "total_slots": len(catalog) * SLOTS,
            "completed_videos": 0,
            "completed_slots": 0,
            "new_slots": 0,
            "current": None,
        }
        status_path = root / "status.json"

        def report(state: str, **values):
            status.update(
                values,
                state=state,
                updated_at=_now(),
                elapsed_seconds=round(time.monotonic() - started, 2),
            )
            _json_file(status_path, status)
            return status

        def event(kind: str, **values):
            line = json.dumps({"event": kind, "time": _now(), **values}, separators=(",", ":"))
            with (root / "events.jsonl").open("a") as log:
                log.write(line + "\n")
                log.flush()
            print(line, flush=True)

        def should_pause():
            return (
                stop_requested()
                or (root / "STOP").exists()
                or (max_new_slots is not None and status["new_slots"] >= max_new_slots)
            )

        event("start", pid=os.getpid(), max_new_slots=max_new_slots)
        try:
            report("indexing")
            pending = []
            ready = []
            # One deterministic processing order also makes a truncated cache run reproducible.
            for source in catalog:
                slots = make_slots(source, mask_cfg, seed, vae_identity, subset=subset)
                row = {
                    "schema": SCHEMA,
                    "subset": subset,
                    "id": source["sample_id"],
                    "num_frames": source["frames"],
                    "slots": slots,
                }
                missing = []
                for slot in slots:
                    path = root / slot["path"]
                    if path.is_file():
                        _validate_cache(
                            path,
                            SCHEMA,
                            row["id"],
                            slot["index"],
                            slot["identity"],
                            row["num_frames"],
                            slot["bbox_latent"],
                        )
                        status["completed_slots"] += 1
                    else:
                        missing.append(slot)
                if missing:
                    pending.append((source, row, missing))
                else:
                    ready.append(row)
            status["completed_videos"] = len(ready)
            if final.exists() and pending:
                raise ValueError(f"{final}: a published full manifest has missing observation caches")
            if final.exists():
                with final.open() as stream:
                    if [json.loads(line) for line in stream] != ready:
                        raise ValueError(f"{final}: published manifest does not match the cache set")
            elif pending:
                _write_manifest(partial, ready)
            for source, row, missing in pending:
                if should_pause():
                    break
                report("decoding", current={"id": row["id"], "frames": row["num_frames"]})
                start = time.monotonic()
                rgb = _retry_io(decode_video, source["sample_id"], source, subset)
                decode_seconds = round(time.monotonic() - start, 3)
                for slot in missing:
                    if should_pause():
                        break
                    report(
                        "encoding",
                        current={
                            "id": row["id"],
                            "frames": row["num_frames"],
                            "slot": slot["index"],
                            "bbox_pixel": slot["bbox_pixel"],
                        },
                    )
                    start = time.monotonic()
                    if model.device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(model.device)
                    latents = encode_crop(model, rgb, slot["bbox_pixel"], subset=subset)
                    _retry_io(_save_slot, slot["path"], root, row, slot, latents)
                    del latents
                    status["completed_slots"] += 1
                    status["new_slots"] += 1
                    seconds = round(time.monotonic() - start, 3)
                    peak = (
                        round(torch.cuda.max_memory_allocated(model.device) / 2**30, 3)
                        if model.device.type == "cuda"
                        else None
                    )
                    event(
                        "slot",
                        sample=row["id"],
                        slot=slot["index"],
                        completed=status["completed_slots"],
                        seconds=seconds,
                        decode_seconds=decode_seconds,
                        peak_vram_gib=peak,
                        bytes=(root / slot["path"]).stat().st_size,
                    )
                    report("saved", last_slot_seconds=seconds, last_peak_vram_gib=peak)
                else:
                    ready.append(row)
                    status["completed_videos"] += 1
                    with partial.open("a") as stream:
                        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                del rgb
            if status["completed_slots"] == status["total_slots"]:
                # Resume can finish videos in a different order. Canonicalize the public catalog.
                by_id = {row["id"]: row for row in ready}
                ready = [by_id[source["sample_id"]] for source in catalog]
                if not final.exists():
                    _write_manifest(final, ready, exclusive=True)
                partial.unlink(missing_ok=True)
                state = "complete"
            else:
                state = "paused"
            event(
                state,
                completed_slots=status["completed_slots"],
                completed_videos=status["completed_videos"],
            )
            return report(state, current=None)
        except BaseException as error:
            event("failed", current=status["current"], error=repr(error))
            report("failed", error=repr(error))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True, help="Existing source inventory for the chosen subset")
    parser.add_argument("--subset", choices=("121f", "longvideos"), default="longvideos")
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Dedicated external NAS cache directory",
    )
    parser.add_argument("--config", help="Default: Stage 1 mask settings for 121f and Stage 2 for Long")
    parser.add_argument("--seed", type=int, default=None, help="Default: training config seed")
    parser.add_argument(
        "--max-new-slots",
        type=int,
        help="Pause after this many newly written source tensors",
    )
    args = parser.parse_args()
    root = args.output_root.expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Use an external cache directory outside the project")
    default_config = "configs/stage1.yaml" if args.subset == "121f" else "configs/stage2.yaml"
    config = yaml.safe_load(project_path(args.config or default_config).read_text())
    catalog = read_catalog(args.catalog, args.subset)
    if len(catalog) != config["data"]["expected"][args.subset]:
        raise ValueError(f"{args.subset} catalog size differs from the expected training inventory")
    if not torch.cuda.is_available():
        raise RuntimeError("Full observation caching requires the designated CUDA GPU")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    model = LTXVideo(config["base_config"], device="cuda", precision="bf16").eval()
    if tuple(model.scale_factors) != (STRIDE, SCALE, SCALE):
        raise ValueError("Source cache requires LTX-2.5 VAE scale factors 8 x 32 x 32")
    with model.vae_path.open("rb") as weights:
        vae_identity = hashlib.file_digest(weights, "sha256").hexdigest()
    stop = False

    def request_stop(signum, _frame):
        nonlocal stop
        stop = True
        print(
            f"{_now()} received {signal.Signals(signum).name}; pausing at the next slot boundary",
            flush=True,
        )

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    materialize(
        root,
        catalog,
        config["spatial_mask"],
        config["seed"] if args.seed is None else args.seed,
        vae_identity,
        model,
        subset=args.subset,
        max_new_slots=args.max_new_slots,
        stop_requested=lambda: stop,
    )


if __name__ == "__main__":
    main()
