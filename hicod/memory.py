"""Observation bank, temporal ownership and legacy V1 window token packing."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from ltx_core.components.patchifiers import VideoLatentPatchifier
from ltx_core.types import (
    VIDEO_SCALE_FACTORS,
    SpatioTemporalScaleFactors,
    VideoLatentShape,
    VideoPixelShape,
)
from torch import Tensor

from models.ltx import LatentBox, LTXVideo, align_frames, positions_from_bounds

if TYPE_CHECKING:
    from ltx_core.tiling import TilingConfig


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
        valid = 1 + (self.rgb_frames - 1) // stride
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
        """Number of valid latent positions on the original timeline."""
        if self.total_frames is not None:
            return self.total_frames
        stride = self.scale_factors.time
        return 1 + (self.rgb_frames - 1 + stride - 1) // stride

    @cached_property
    def id_to_offset(self) -> dict[int, int]:
        ids = self.original_ids if self.original_ids is not None else range(self.num_frames)
        return {frame: offset for offset, frame in enumerate(ids)}

    @property
    def padding_frames(self) -> int:
        count = self.total_frames or self.latent.shape[1]
        return max(0, 1 + (count - 1) * self.scale_factors.time - self.rgb_frames)

    @property
    def canvas_pixels(self) -> tuple[int, int]:
        h, w = self.canvas_size
        return h * self.scale_factors.height, w * self.scale_factors.width

    @property
    def box_pixels(self) -> LatentBox:
        _, h, w = self.scale_factors
        y1, x1, y2, x2 = self.box
        return y1 * h, x1 * w, y2 * h, x2 * w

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
    clip_radius: int | None = None,
    sparse: bool = False,
    rng: random.Random | None = None,
) -> dict[int, tuple[int, ...]]:
    """Map each window active to its nearest inactive frames between global actives.

    Only the actual global layout defines ownership. A midpoint belongs to both
    neighbors. No interval is synthesized outside the first or last active by
    default. ``clip_radius`` explicitly enables the real flanks of a Stage 2
    training clip whose evenly spaced active indices are the complete window.
    """
    if type(num_frames) is not int or num_frames < 1:
        raise ValueError("Expected a positive number of valid latent frames")
    active = _indices(global_active_indices, num_frames)
    window = _indices(window_active_indices, num_frames)
    if not set(window).issubset(active):
        raise ValueError("Window actives must be a subset of global actives")
    if clip_radius is not None:
        if type(clip_radius) is not int or clip_radius < 1:
            raise ValueError("clip_radius must be a positive integer")
        if len(active) < 2 or active != window:
            raise ValueError("Training clip flanks require at least two global actives as the complete window")
        if any(right - left != 2 * clip_radius for left, right in pairwise(active)):
            raise ValueError("Training clip actives must be evenly spaced at twice clip_radius")
        if active[0] != 0 and active[0] <= clip_radius:
            raise ValueError("The first active does not have its requested left Memory radius")
        if active[-1] + clip_radius >= num_frames:
            raise ValueError("The last active does not have its requested right Memory radius")
    refs: dict[int, list[int]] = {i: [] for i in window}
    for left, right in pairwise(active):
        if left in refs:
            refs[left].extend(range(left + 1, (left + right) // 2 + 1))
        if right in refs:
            refs[right].extend(range((left + right + 1) // 2, right))
    if clip_radius is not None:
        if active[0] != 0:
            refs[active[0]][:0] = range(active[0] - clip_radius, active[0])
        refs[active[-1]].extend(range(active[-1] + 1, active[-1] + clip_radius + 1))
    if rng is not None and not sparse:
        raise ValueError("rng is only used for selective sparse Memory")
    if sparse:
        chooser = rng if rng is not None else random
        selected: dict[int, list[int]] = {}
        for owner, frames in refs.items():
            keep: list[int] = []
            for side in (-1, 1):
                candidates = sorted(
                    (j for j in frames if (j - owner) * side > 0),
                    key=lambda j: abs(j - owner),
                )
                if not candidates:
                    continue
                # The ownership boundary is the next insertion point. Preserve
                # the closest observation, sample one strictly intermediate
                # observation, and preserve the boundary itself. Degenerate
                # short intervals naturally collapse after deduplication.
                nearest, insertion = candidates[0], candidates[-1]
                intermediate = candidates[1:-1]
                keep.extend((nearest, insertion))
                if intermediate:
                    keep.append(chooser.choice(intermediate))
            selected[owner] = sorted(set(keep))
        refs = selected
    return {i: tuple(frames) for i, frames in refs.items()}


def spatial_kernel(distance: int, compression: str = "v1") -> int:
    """Return the legacy V1 spatial compression kernel."""
    if type(distance) is not int or distance < 1:
        raise ValueError("Memory distance must be a positive integer")
    if compression == "v1":
        return 1 << distance.bit_length()
    raise ValueError("OACA removed V2 Memory compression; only legacy v1 is supported")


def compress_spatial(frames: Tensor, kernel: int) -> Tensor:
    """Pool [F,C,H,W] in disjoint cells, including only real pixels at edges."""
    if frames.ndim != 4 or not frames.is_floating_point() or not frames.numel():
        raise ValueError("Expected nonempty floating observation frames [F,C,H,W]")
    if type(kernel) is not int or kernel < 1:
        raise ValueError("Expected a positive spatial kernel")
    # Limiting each axis to its extent has the same single-cell mean for k > size.
    size = (min(kernel, frames.shape[-2]), min(kernel, frames.shape[-1]))
    pooled = F.avg_pool2d(frames.float(), size, stride=size, ceil_mode=True, count_include_pad=False)
    return pooled.to(frames.dtype)


TokenRange = tuple[int, int]


@dataclass(frozen=True, eq=False)
class MemoryInput:
    """Ranges are half-open offsets into this memory sequence only.

    Frame indices, distances and kernels share the same chronological order.
    Positions start in original seconds and canvas pixels. The v3 joint input
    remaps their time bounds to the same local clock as its Active tokens.
    """

    tokens: Tensor  # [1,N,C]
    positions: Tensor  # [1,3,N,2]
    frame_indices: tuple[int, ...]
    frame_token_ranges: dict[int, TokenRange]
    reference_map: dict[int, tuple[TokenRange, ...]]
    distances: tuple[int, ...]
    kernel_sizes: tuple[int, ...]
    compression: str = "v1"

    @property
    def token_count(self) -> int:
        return self.tokens.shape[1]

    @property
    def spatial_bounds(self) -> Tensor:
        return self.positions[:, 1:]


def _group_bounds(bank: ObservationMemoryBank, ids: list[int], kernel: int) -> Tensor:
    """Expand the official patch grid to absolute, clipped [T,3,HW,2] bounds."""
    c, _, h, w = bank.latent.shape
    shape = VideoLatentShape(1, c, len(ids), h, w)
    # Saturate geometry when both spatial axes already pool to one cell.
    # Very distant references can otherwise exceed the integer grid type.
    grid = VideoLatentPatchifier(min(kernel, max(h, w))).get_patch_grid_bounds(shape, device=torch.device("cpu"))
    bounds = grid.view(3, len(ids), -1, 2).transpose(0, 1)
    times = torch.tensor(ids, dtype=torch.long, device="cpu")
    bounds[:, 0] = torch.stack((times, times + 1), dim=-1)[:, None]
    y1, x1, y2, x2 = bank.box
    bounds[:, 1].add_(y1).clamp_max_(y2)
    bounds[:, 2].add_(x1).clamp_max_(x2)
    return bounds


def build_observation_memory(
    memory_bank: ObservationMemoryBank,
    depth: int | None,
    global_active_indices: Iterable[int],
    window_active_indices: Iterable[int],
    device: torch.device | str,
    *,
    clip_radius: int | None = None,
    sparse: bool = False,
    references: dict[int, tuple[int, ...]] | None = None,
    compression: str = "v1",
) -> MemoryInput:
    """Compress on the bank device, then transfer only packed data to the target.

    Depth labels the layout. Its nominal stride 2**depth never overrides the
    supplied global indices, including after nonuniform active insertions.
    """
    if depth is None and clip_radius is None and references is None:
        raise ValueError("Only sampled training clips can omit depth")
    if depth is not None and (type(depth) is not int or depth < 0):
        raise ValueError("Depth must be a nonnegative integer")
    if references is None:
        refs = select_memory(
            global_active_indices,
            window_active_indices,
            num_frames=memory_bank.num_frames,
            clip_radius=clip_radius,
            sparse=sparse,
        )
    else:
        if clip_radius is not None or sparse:
            raise ValueError("Preselected references cannot be resampled")
        active = _indices(global_active_indices, memory_bank.num_frames)
        window = _indices(window_active_indices, memory_bank.num_frames)
        full = select_memory(active, window, num_frames=memory_bank.num_frames)
        if set(references) != set(window):
            raise ValueError("Preselected references must cover every window Active")
        refs = {}
        for owner in window:
            frames = tuple(references[owner])
            if (
                any(type(j) is not int for j in frames)
                or tuple(sorted(set(frames))) != frames
                or not set(frames).issubset(full[owner])
                or any(j in active or j not in memory_bank.id_to_offset for j in frames)
            ):
                raise ValueError("Preselected Memory violates ownership or packed-bank bounds")
            refs[owner] = frames
    # Each owner is globally nearest. Shared midpoints have the same distance.
    distance = {j: abs(j - i) for i, frames in refs.items() for j in frames}
    indices = tuple(sorted(distance))
    distances = tuple(distance[j] for j in indices)
    kernels = tuple(spatial_kernel(value, compression) for value in distances)
    groups: dict[int, list[int]] = defaultdict(list)
    for j, k in zip(indices, kernels, strict=True):
        groups[k].append(j)

    # Batch frames with identical pooling geometry, never pool across time.
    latent = memory_bank.latent
    patchifier = VideoLatentPatchifier(1)
    tokens: dict[int, Tensor] = {}
    bounds: dict[int, Tensor] = {}
    for kernel, ids in groups.items():
        frames = torch.stack([memory_bank.frame(i) for i in ids])
        pooled = compress_spatial(frames, kernel)
        packed = patchifier.patchify(pooled.unsqueeze(2))
        tokens.update(zip(ids, packed.unbind(), strict=True))
        bounds.update(zip(ids, _group_bounds(memory_bank, ids, kernel).unbind(), strict=True))

    ranges: dict[int, TokenRange] = {}
    offset = 0
    for j in indices:
        end = offset + tokens[j].shape[0]
        ranges[j] = (offset, end)
        offset = end
    reference_map = {i: tuple(ranges[j] for j in frames) for i, frames in refs.items()}
    if indices:
        sequence = torch.cat([tokens[j] for j in indices]).unsqueeze(0).to(device)
        grid = torch.cat([bounds[j] for j in indices], dim=1).unsqueeze(0).to(device)
        positions = positions_from_bounds(grid, memory_bank.scale_factors, memory_bank.fps)
    else:
        sequence = latent.new_empty((1, 0, latent.shape[0]), device=device)
        positions = torch.empty((1, 3, 0, 2), dtype=torch.float32, device=device)
    return MemoryInput(sequence, positions, indices, ranges, reference_map, distances, kernels, compression)
