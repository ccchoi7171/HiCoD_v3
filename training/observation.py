"""Decode and encode the active observations used by fixed Stage 1 and OACA."""

from __future__ import annotations

from bisect import bisect_left
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple

import av
import numpy as np
import torch
from torch import Tensor

from hicod.memory import ObservationMemoryBank
from models.ltx import LTXVideo

STRIDE = 8
CLIP_LATENTS = 16  # 121 RGB frames
# LTX-2.5 encoder: 23/9/5/5 causal 3-tap convolutions at temporal strides
# 1/2/4/8, plus 7 frames from the three space-to-depth reductions.
HISTORY = (2 * (23 + 9 * 2 + 5 * 4 + 5 * 8) + 7 + STRIDE - 1) // STRIDE


def _valid_length(
    stream: av.video.stream.VideoStream, path: Path, metadata: dict[str, Any], latent_count: int, fixed_length: bool
) -> int:
    codec = stream.codec_context
    frames = stream.frames
    height, width = metadata["canvas_size"]
    if (codec.width, codec.height) != (width, height) or stream.average_rate != 24 or frames < 1:
        raise ValueError(
            f"{path.name}: expected {width}x{height} at 24 fps with a known frame count, "
            f"got {codec.width}x{codec.height} at {stream.average_rate} fps ({frames} frames)"
        )
    if fixed_length and frames != 121:
        raise ValueError(f"{path.name}: expected 121 RGB frames")
    valid = 1 + (frames - 1) // STRIDE
    padded = 1 + (frames - 1 + STRIDE - 1) // STRIDE
    if latent_count not in (valid, padded):
        raise ValueError(f"{path.name}: {frames} RGB frames do not match {latent_count} GT latents")
    codec.thread_count = 2
    return valid


def _decode_interval(
    container: av.container.InputContainer, path: Path, metadata: dict[str, Any], first: int, stop: int
) -> Tensor:
    """Decode [first, stop) at original presentation timestamps. Keep only the observed pixels."""
    stream = container.streams.video[0]
    x, y, right, bottom = metadata["bbox_pixel"]
    origin = stream.start_time or 0
    if first:
        container.seek(origin + int(first / (24 * stream.time_base)), stream=stream, backward=True)
    crop = np.empty((stop - first, bottom - y, right - x, 3), dtype=np.uint8)
    next_frame = first
    for frame in container.decode(video=0):
        metadata["decoded_frames"] = metadata.get("decoded_frames", 0) + 1
        if frame.pts is None:
            raise ValueError(f"{path.name}: missing frame timestamp")
        index = (frame.pts - origin) * stream.time_base * 24
        if index < first:
            continue
        if index != next_frame:
            raise ValueError(f"{path.name}: expected RGB frame {next_frame}, got {index}")
        crop[next_frame - first] = frame.to_ndarray(format="rgb24")[y:bottom, x:right]
        next_frame += 1
        if next_frame == stop:
            break
    if next_frame != stop:
        raise ValueError(f"{path.name}: truncated RGB interval")
    return torch.from_numpy(crop).permute(0, 3, 1, 2)


class ActiveCrop(NamedTuple):
    pixels: Tensor
    origin: int  # Original latent ID of the first RGB frame, including causal history.
    ids: tuple[int, ...]


def read_active_crops(
    path: Path, metadata: dict[str, Any], ids: tuple[int, ...], latent_count: int, *, fixed_length: bool
) -> list[ActiveCrop]:
    """Decode the union of required causal intervals without joining disjoint RGB clips."""
    crops = []
    ranges = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        valid = _valid_length(stream, path, metadata, latent_count, fixed_length)
        if (
            not ids
            or any(type(i) is not int or not 0 <= i < valid for i in ids)
            or any(a >= b for a, b in pairwise(ids))
        ):
            raise ValueError(f"{path.name}: expected increasing unique IDs in [0, {valid}), got {ids}")
        start = 0
        for end, index in enumerate(ids, 1):
            if end < len(ids) and ids[end] - HISTORY <= index:
                continue  # The next interval overlaps this one, so decode their union once.
            origin = max(0, ids[start] - HISTORY)
            first, stop = origin * STRIDE, index * STRIDE + 1
            pixels = _decode_interval(container, path, metadata, first, stop)
            crops.append(ActiveCrop(pixels, origin, ids[start:end]))
            ranges.append((first, stop))
            start = end
        metadata.update(frames=stream.frames, fps=24, rgb_ranges=ranges)
    return crops


@torch.no_grad()
def encode_active_crops(model: LTXVideo, crops: list[ActiveCrop], metadata: dict[str, Any]) -> Tensor:
    """Encode independent observed RGB and return only requested [C,K,h,w] latents."""
    t, h, w = model.scale_factors
    if t != STRIDE or not crops:
        raise ValueError(f"{metadata['sample_id']}: expected active crops for temporal stride {STRIDE}")
    height, width = metadata["canvas_size"]
    x, y, right, bottom = metadata["bbox_latent"]
    if tuple(metadata["bbox_pixel"]) != (x * w, y * h, right * w, bottom * h):
        raise ValueError(f"{metadata['sample_id']}: observed pixels and latent box do not align")
    selected: list[Tensor] = []
    vae_frames = 0
    for pixels, origin, ids in crops:
        if not ids or origin != max(0, ids[0] - HISTORY) or len(pixels) != (ids[-1] - origin) * STRIDE + 1:
            raise ValueError(f"{metadata['sample_id']}: active RGB and latent time range do not match")
        # Bound VAE activations even for dense Long selections. Each invocation
        # starts on the original 8-frame grid with the full causal receptive field.
        start = 0
        while start < len(ids):
            first = max(0, ids[start] - HISTORY)
            end = bisect_left(ids, first + HISTORY + CLIP_LATENTS, lo=start)
            span = pixels[(first - origin) * STRIDE : (ids[end - 1] - origin) * STRIDE + 1]
            vae_frames += len(span)
            bank = ObservationMemoryBank.from_video(
                model,
                span.to(model.device, non_blocking=True),
                fps=metadata["fps"],
                canvas_size=(height // h, width // w),
                box=(y, x, bottom, right),
                storage_device=model.device,
            )
            selected.extend(bank.frame(i - first) for i in ids[start:end])
            start = end
    observed = torch.stack(selected, dim=1)
    if not torch.isfinite(observed).all():
        raise ValueError(f"{metadata['sample_id']}: nonfinite active observations")
    metadata["vae_input_frames"] = vae_frames
    metadata["latent_shape"] = list(observed.shape)
    return observed
