"""Observation banks and temporal reference policies on the original latent timeline."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from typing import TYPE_CHECKING

import torch
from ltx_core.types import (
    VIDEO_SCALE_FACTORS,
    SpatioTemporalScaleFactors,
    VideoPixelShape,
)
from torch import Tensor

from models.ltx import LatentBox, LTXVideo, align_frames

if TYPE_CHECKING:
    from ltx_core.tiling import TilingConfig


MEMORY_REFERENCE_POLICIES = ("midpoint", "next_active")


def available_observation_frames(rgb_frames: int, time_stride: int) -> int:
    """Count latent anchors backed by real RGB frames, excluding a padded tail."""
    if type(rgb_frames) is not int or rgb_frames < 1 or type(time_stride) is not int or time_stride < 1:
        raise ValueError("Expected positive RGB frame count and temporal stride")
    return 1 + (rgb_frames - 1) // time_stride


def reference_radius(policy: str, active_gap: int | None) -> int:
    """Radius in original latent frames. A missing midpoint neighbor owns no interval."""
    if policy not in MEMORY_REFERENCE_POLICIES:
        raise ValueError(f"Unknown memory reference policy: {policy!r}")
    if policy == "midpoint" and active_gap is None:
        return 0
    if type(active_gap) is not int or active_gap < 1:
        raise ValueError(f"{policy} requires a positive physical Active gap")
    return active_gap if policy == "next_active" else active_gap // 2


@dataclass(frozen=True, eq=False)
class ObservationMemoryBank:
    """Store a cached [C,T,H,W] RGB-crop latent or prepare it once with from_video.

    canvas_size and box use the full latent grid. Time starts at the original
    frame zero. Same-device cache tensors and frame views share storage and
    must be treated as read-only by callers.
    """

    latent: Tensor
    rgb_frames: int
    fps: float
    canvas_size: tuple[int, int]
    box: LatentBox
    scale_factors: SpatioTemporalScaleFactors = VIDEO_SCALE_FACTORS
    storage_device: torch.device | str = "cpu"
    original_ids: tuple[int, ...] | None = None
    total_frames: int | None = None

    def __post_init__(self) -> None:
        x = self.latent
        if x.ndim != 4 or not x.is_floating_point() or not x.numel():
            raise ValueError("Expected a nonempty floating [C,T,H,W] observation latent")
        if type(self.rgb_frames) is not int or self.rgb_frames < 1:
            raise ValueError("Expected a positive number of original RGB frames")
        if isinstance(self.fps, bool) or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Expected a positive finite FPS")
        if any(type(v) is not int or v <= 0 for v in self.scale_factors):
            raise ValueError("Invalid VAE scale factors")
        stride = self.scale_factors.time
        valid = available_observation_frames(self.rgb_frames, stride)
        padded = 1 + (self.rgb_frames - 1 + stride - 1) // stride
        if self.original_ids is None:
            if self.total_frames is not None or padded > x.shape[1]:
                raise ValueError("The observation latent does not cover all original RGB frames")
        else:
            ids = tuple(self.original_ids)
            if (
                type(self.total_frames) is not int
                or self.total_frames not in (valid, padded)
                or len(ids) != x.shape[1]
                or any(type(i) is not int or not 0 <= i < self.total_frames for i in ids)
                or any(a >= b for a, b in pairwise(ids))
            ):
                raise ValueError("Expected increasing packed observation IDs inside the original timeline")
            object.__setattr__(self, "original_ids", ids)
        h, w = self.canvas_size
        y1, x1, y2, x2 = self.box
        if any(type(v) is not int for v in (*self.canvas_size, *self.box)) or not (
            0 <= y1 < y2 <= h and 0 <= x1 < x2 <= w
        ):
            raise ValueError("Expected an integer yxyx box inside the latent canvas")
        if x.shape[-2:] != (y2 - y1, x2 - x1):
            raise ValueError("Observation shape does not match the latent box")
        stored = x.detach().to(self.storage_device)
        object.__setattr__(self, "latent", stored)
        object.__setattr__(self, "storage_device", stored.device)

    @property
    def num_frames(self) -> int:
        """Length of the latent timeline, including any terminal VAE padding."""
        if self.total_frames is not None:
            return self.total_frames
        stride = self.scale_factors.time
        return 1 + (self.rgb_frames - 1 + stride - 1) // stride

    @property
    def observed_frames(self) -> int:
        """Exclusive upper bound for clean, unpadded observation IDs."""
        return available_observation_frames(self.rgb_frames, self.scale_factors.time)

    @cached_property
    def id_to_offset(self) -> dict[int, int]:
        ids = self.original_ids if self.original_ids is not None else range(self.num_frames)
        return {frame: offset for offset, frame in enumerate(ids)}

    def frame(self, index: int) -> Tensor:
        """Return a [C,H,W] view indexed by the original latent time."""
        if type(index) is not int or not 0 <= index < self.num_frames:
            raise IndexError("Observation index is outside valid latent time")
        try:
            packed = self.id_to_offset[index]
        except KeyError as error:
            raise IndexError("Observation index was not encoded into this packed bank") from error
        return self.latent[:, packed]

    @classmethod
    @torch.no_grad()
    def from_video(
        cls,
        model: LTXVideo,
        observation: Tensor,
        *,
        fps: float,
        canvas_size: tuple[int, int],
        box: LatentBox,
        storage_device: torch.device | str = "cpu",
        tiling_config: TilingConfig | None = None,
    ) -> ObservationMemoryBank:
        """Encode an observed [F,3,H,W] RGB crop, uint8 or floating in [0,1]."""
        if observation.ndim != 4 or observation.shape[1] != 3:
            raise ValueError("Expected an RGB crop [F,3,H,W]")
        if not (observation.dtype == torch.uint8 or observation.is_floating_point()):
            raise ValueError("Expected uint8 or floating RGB values")
        scale = model.scale_factors
        y1, x1, y2, x2 = box
        if observation.shape[-2:] != ((y2 - y1) * scale.height, (x2 - x1) * scale.width):
            raise ValueError("RGB crop does not match the latent box")
        aligned, _ = align_frames(observation, scale.time, "pad")
        if tiling_config is not None:
            tiling_config.validate(scale, VideoPixelShape(1, len(aligned), *aligned.shape[-2:], fps))
        # The BF16 cache was normalized from byte values with CUDA FP32
        # reciprocal multiplication. CPU read_video divides by 255 instead,
        # which rounds differently at gray level 127. Keep fractional RGB.
        pixels = aligned.float() if aligned.dtype == torch.uint8 else aligned.float().mul(255.0)
        pixels.mul_(1.0 / 255.0).sub_(0.5).div_(0.5)
        video = pixels.permute(1, 0, 2, 3).unsqueeze(0)
        latent = model.encode_video(video, tiling_config=tiling_config)[0]
        if latent.shape[1] != 1 + (len(aligned) - 1) // scale.time:
            raise ValueError("VAE temporal output does not match the aligned input")
        return cls(latent, len(observation), fps, canvas_size, box, scale, storage_device)


def _indices(values: Iterable[int], num_frames: int) -> list[int]:
    indices = values.tolist() if isinstance(values, Tensor) else list(values)
    if not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < num_frames for i in indices):
        raise ValueError("Expected a sequence of valid latent frame indices")
    if len(set(indices)) != len(indices):
        raise ValueError("Active indices must be unique")
    return sorted(indices)


def select_memory(
    global_active_indices: Iterable[int],
    window_active_indices: Iterable[int],
    *,
    num_frames: int,
    policy: str = "midpoint",
    active_gap: int | None = None,
    observed_frames: int | None = None,
) -> dict[int, tuple[int, ...]]:
    """Select surrounding observation IDs. Each eligible row adds its center when packed.

    Midpoint uses the actual global neighbors. Next-active uses the supplied
    physical depth stride on both sides, even at the edge of a sampled layout.
    """
    if type(num_frames) is not int or num_frames < 1:
        raise ValueError("Expected a positive number of valid latent frames")
    active = _indices(global_active_indices, num_frames)
    window = _indices(window_active_indices, num_frames)
    if not set(window).issubset(active):
        raise ValueError("Window actives must be a subset of global actives")
    radius = reference_radius(policy, active_gap)
    if policy == "next_active":
        stop = num_frames if observed_frames is None else observed_frames
        if type(stop) is not int or not 1 <= stop <= num_frames:
            raise ValueError("Expected the unpadded observation count inside the latent timeline")
        selected: dict[int, tuple[int, ...]] = {}
        for owner in window:
            if owner >= stop:
                selected[owner] = ()
                continue
            earlier = range(max(0, owner - radius), owner)
            later = range(owner + 1, min(owner + radius + 1, stop))
            selected[owner] = (*earlier, *later)
        return selected

    refs: dict[int, list[int]] = {i: [] for i in window}
    for left, right in pairwise(active):
        if left in refs:
            refs[left].extend(range(left + 1, (left + right) // 2 + 1))
        if right in refs:
            refs[right].extend(range((left + right + 1) // 2, right))
    return {i: tuple(frames) for i, frames in refs.items()}
