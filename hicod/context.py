"""Global observation ownership and native per-Active memory packing."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from itertools import pairwise
from types import MappingProxyType

import torch
import torch.nn.functional as F
from torch import Tensor

from hicod.memory import ObservationMemoryBank, reference_radius, select_memory


def relative_times(
    owner: int,
    ids: tuple[int, ...],
    left_gap: int | None,
    right_gap: int | None,
    *,
    policy: str = "midpoint",
) -> tuple[float, ...]:
    """Signed offsets in units of one Active interval, independent of its memory radius."""
    left_radius = reference_radius(policy, left_gap)
    right_radius = reference_radius(policy, right_gap)
    times = []
    for frame in ids:
        delta = frame - owner
        if delta == 0:
            times.append(0.0)
            continue
        gap, limit = (left_gap, left_radius) if delta < 0 else (right_gap, right_radius)
        if gap is None or abs(delta) > limit:
            raise ValueError(f"Observation lies outside the Active's {policy} boundaries")
        times.append(delta / gap)
    return tuple(times)


@dataclass(frozen=True)
class ActiveContext:
    """Original observation IDs and relative times. A missing clean center leaves an empty row."""

    owner: int
    references: tuple[int, ...]
    left_gap: int | None
    right_gap: int | None
    policy: str = field(default="midpoint", kw_only=True)
    center_available: bool = field(default=True, kw_only=True)
    ids: tuple[int, ...] = field(init=False, compare=False)
    times: tuple[float, ...] = field(init=False)

    def __post_init__(self) -> None:
        refs = self.references
        if (
            type(self.owner) is not int
            or not isinstance(refs, tuple)
            or any(type(i) is not int or i == self.owner for i in refs)
            or any(a >= b for a, b in pairwise(refs))
        ):
            raise ValueError("Context references must be chronological, unique and exclude their center")
        if refs and not self.center_available:
            raise ValueError("Surrounding memory requires a clean center observation")
        center = bisect_left(refs, self.owner)
        ids = (*refs[:center], self.owner, *refs[center:]) if self.center_available else ()
        object.__setattr__(self, "ids", ids)
        object.__setattr__(
            self,
            "times",
            relative_times(self.owner, ids, self.left_gap, self.right_gap, policy=self.policy),
        )


@dataclass(frozen=True, eq=False)
class ContextInput:
    """Chronological Active contexts shared by overlapping windows of one layout."""

    bank: ObservationMemoryBank
    rows: tuple[ActiveContext, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.rows, tuple) or any(a.owner >= b.owner for a, b in pairwise(self.rows)):
            raise ValueError("Context owners must be unique and chronological")
        available = self.bank.id_to_offset
        if any(i not in available for row in self.rows for i in row.ids):
            raise ValueError("Context observations must be encoded into the observation bank")

    @classmethod
    def from_references(
        cls,
        bank: ObservationMemoryBank,
        global_ids: Sequence[int],
        references: Mapping[int, tuple[int, ...]],
        *,
        policy: str = "midpoint",
        active_gap: int | None = None,
    ) -> ContextInput | None:
        """Use the full layout for both packed training draws and dense inference banks."""
        radius = reference_radius(policy, active_gap)
        active = sorted(global_ids)
        gaps = tuple(b - a for a, b in pairwise(active))
        if any(gap <= 0 for gap in gaps) or tuple(a for a in active if a in references) != tuple(references):
            raise ValueError("Context owners must be a unique chronological subset of global Actives")
        if not any(references.values()):
            return None
        available = bank.id_to_offset
        observed_frames = bank.observed_frames
        rows = []
        for i, owner in enumerate(active):
            if owner not in references:
                continue
            refs = references[owner]
            left_gap: int | None
            right_gap: int | None
            if policy == "next_active":
                # Padding and holes may remove content, never contract the time coordinates.
                center_available = owner < observed_frames and owner in available
                refs = tuple(frame for frame in refs if frame < observed_frames and frame in available)
                if not center_available:
                    refs = ()
                left_gap = right_gap = radius
            else:
                center_available = True
                if bank.original_ids is not None:
                    refs = tuple(frame for frame in refs if frame in available)
                left_gap = gaps[i - 1] if i else None
                right_gap = gaps[i] if i < len(gaps) else None
            rows.append(
                ActiveContext(owner, refs, left_gap, right_gap, policy=policy, center_available=center_available)
            )
        context = cls(bank, tuple(rows))
        return context if context.valid_count else None

    def window(self, start: int, stop: int) -> ContextInput | None:
        if start == 0 and stop == len(self.rows):
            return self if self.valid_count else None
        window = ContextInput(self.bank, self.rows[start:stop])
        return window if window.valid_count else None

    @cached_property
    def references(self) -> Mapping[int, tuple[int, ...]]:
        return MappingProxyType({row.owner: row.references for row in self.rows})

    @cached_property
    def valid_count(self) -> int:
        return sum(bool(row.references) for row in self.rows)


def build_context(
    bank: ObservationMemoryBank,
    global_ids: tuple[int, ...] | list[int],
    window_ids: tuple[int, ...] | list[int],
    *,
    policy: str = "midpoint",
    active_gap: int | None = None,
) -> ContextInput | None:
    """Apply the selected reference policy to the bank's original timeline."""
    references = select_memory(
        global_ids,
        window_ids,
        num_frames=bank.num_frames,
        policy=policy,
        active_gap=active_gap,
        observed_frames=bank.observed_frames,
    )
    return ContextInput.from_references(bank, global_ids, references, policy=policy, active_gap=active_gap)


def _pool_kernel(distance: int, spatial_pool: list[dict]) -> int:
    if type(distance) is not int or distance < 0 or not isinstance(spatial_pool, list) or not spatial_pool:
        raise ValueError("Expected a nonnegative distance and a nonempty spatial pool policy")
    for rule in spatial_pool:
        if not isinstance(rule, dict) or set(rule) != {"max_distance", "kernel"}:
            raise ValueError("Each spatial pool rule needs max_distance and kernel")
        maximum, kernel = rule["max_distance"], rule["kernel"]
        if kernel == "dyadic" and maximum is None and len(spatial_pool) == 1:
            return 1 << max(0, distance.bit_length() - 1)
        if (maximum is not None and (type(maximum) is not int or maximum < 0)) or type(kernel) is not int or kernel < 1:
            raise ValueError("Invalid spatial pool rule")
        if maximum is None or distance <= maximum:
            return kernel
    raise ValueError("Spatial pool policy must end with an unbounded rule")


def _group_count(box: tuple[int, int, int, int], kernel: int) -> int:
    y1, x1, y2, x2 = box
    count_y = (y2 - 1) // kernel - y1 // kernel + 1
    count_x = (x2 - 1) // kernel - x1 // kernel + 1
    return count_y * count_x


def packed_count(
    box: tuple[int, int, int, int],
    owner: int,
    ids: tuple[int, ...],
    spatial_pool: list[dict],
) -> int:
    """Count time-preserving pooled observation tokens, including the owner's center."""
    if type(owner) is not int or not isinstance(ids, tuple) or owner not in ids:
        raise ValueError("Packed memory IDs must include their integer owner")
    if any(type(frame) is not int for frame in ids) or any(a >= b for a, b in pairwise(ids)):
        raise ValueError("Packed memory IDs must be chronological and unique")
    return sum(_group_count(box, _pool_kernel(abs(frame - owner), spatial_pool)) for frame in ids)


@dataclass(frozen=True)
class PackedMemory:
    """Raw per-owner memory in contiguous owner order for native LTX projection."""

    tokens: Tensor
    positions: Tensor
    keyframes_mask: Tensor
    lengths: tuple[int, ...]
    center_spans: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        count = sum(self.lengths)
        if (
            self.tokens.ndim != 3
            or self.tokens.shape[0] != 1
            or self.tokens.shape[1] != count
            or self.positions.shape != (1, 3, count, 2)
            or self.positions.dtype != torch.float32
            or self.keyframes_mask.shape != (1, count, 1)
            or self.keyframes_mask.dtype != torch.bool
            or any(type(length) is not int or length < 0 for length in self.lengths)
        ):
            raise ValueError("Invalid packed observation memory")


def _pool(crop: Tensor, box: tuple[int, int, int, int], kernel: int) -> Tensor:
    """Average valid cells per canvas tile, including partial tiles smaller than the kernel."""
    if kernel == 1:
        return crop
    y1, x1, y2, x2 = box
    if kernel > max(8, y2 - y1, x2 - x1):
        # At most four canvas-aligned tiles intersect this crop. Reduce only
        # their real cells instead of padding both axes to a distant dyadic kernel.
        y_cut = kernel - y1 % kernel
        x_cut = kernel - x1 % kernel
        rows = crop.float().tensor_split([y_cut] if y_cut < y2 - y1 else [], dim=-2)
        pooled = []
        for row in rows:
            tiles = row.tensor_split([x_cut] if x_cut < x2 - x1 else [], dim=-1)
            pooled.append(torch.stack([tile.mean(dim=(-2, -1)) for tile in tiles], dim=-1))
        return torch.stack(pooled, dim=-2).to(crop.dtype)
    padding = x1 % kernel, -x2 % kernel, y1 % kernel, -y2 % kernel
    if not any(padding):
        return F.avg_pool2d(crop.float(), kernel).to(crop.dtype)
    valid = torch.ones_like(crop[:1, :1], dtype=torch.float32)
    count = F.avg_pool2d(F.pad(valid, padding), kernel, divisor_override=1)
    sums = F.avg_pool2d(F.pad(crop.float(), padding), kernel, divisor_override=1)
    return (sums / count).to(crop.dtype)


def _temporal_bounds(window, cells: int, bank: ObservationMemoryBank, owner: Tensor, tau: Tensor) -> Tensor:
    """Interpolate native causal bounds, extending the adjacent step at either edge."""
    times = window.positions[0, 0, ::cells].float()
    if len(times) == 1:
        step = times.new_tensor((1.0 / bank.fps, bank.scale_factors.time / bank.fps))
        return times + tau * step
    steps = times.diff(dim=0)
    left = torch.cat((steps[:1], steps)).index_select(0, owner)
    right = torch.cat((steps, steps[-1:])).index_select(0, owner)
    return times.index_select(0, owner) + tau * torch.where(tau < 0, left, right)


def pack_memory(window, spatial_pool: list[dict]) -> PackedMemory:
    """Pool valid observation cells per time without mixing owners or time."""
    source = window.observation_context
    if source is None or not source.valid_count:
        raise ValueError("Empty observation context must bypass memory packing")
    owners = tuple(window.active_ranges)
    if owners != tuple(row.owner for row in source.rows):
        raise ValueError("Context rows must match the complete window Active order")
    bank = source.bank
    height, width = bank.canvas_size
    cells = height * width
    if window.positions.shape != (1, 3, len(owners) * cells, 2):
        raise ValueError("Window positions do not match its Active canvas layout")

    # Gather once per kernel, keeping each time in a separate batch row. The
    # layout restores owner/time order after pooling and never mixes frames.
    batches: dict[int, list[tuple[int, int, float]]] = {}
    order: list[tuple[int, int]] = []
    lengths = []
    center_spans = []
    offset = 0
    for index, row in enumerate(source.rows):
        start = offset
        if row.references:
            for frame, tau in zip(row.ids, row.times, strict=True):
                kernel = _pool_kernel(abs(frame - row.owner), spatial_pool)
                batch = batches.setdefault(kernel, [])
                order.append((kernel, len(batch)))
                batch.append((index, bank.id_to_offset[frame], tau))
                end = offset + _group_count(bank.box, kernel)
                if frame == row.owner:
                    center_spans.append((offset, end))
                offset = end
        lengths.append(offset - start)

    y1, x1, y2, x2 = bank.box
    native = window.positions[0, 1:].reshape(2, len(owners), height, width, 2)
    spatial = native.permute(1, 0, 4, 2, 3).flatten(1, 2)[:, :, y1:y2, x1:x2].float()
    packed = {}
    device = window.tokens.device
    for kernel, entries in batches.items():
        indices, offsets, times = zip(*entries, strict=True)
        offset = torch.tensor(offsets, device=bank.latent.device)
        images = bank.latent.index_select(1, offset).transpose(0, 1).to(window.tokens)
        tokens = _pool(images, bank.box, kernel).flatten(2).transpose(1, 2)
        count = tokens.size(1)
        owner = torch.tensor(indices, device=device)
        tau = torch.tensor(times, device=device, dtype=torch.float32)[:, None]
        temporal = _temporal_bounds(window, cells, bank, owner, tau)
        xy = _pool(spatial, bank.box, kernel).index_select(0, owner)
        xy = xy.reshape(len(entries), 2, 2, count).transpose(2, 3)
        positions = torch.cat((temporal[:, None, None].expand(-1, 1, count, -1), xy), dim=1)
        centers = (owner[:, None] == 0) & (tau == 0) & window.keyframes_mask[0, 0].bool()
        packed[kernel] = tokens, positions, centers[:, None].expand(-1, count, -1)

    def combine(field: int, axis: int) -> Tensor:
        return torch.cat([packed[kernel][field][i] for kernel, i in order], dim=axis).unsqueeze(0)

    return PackedMemory(combine(0, 0), combine(1, 1), combine(2, 0), tuple(lengths), tuple(center_spans))
