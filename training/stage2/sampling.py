"""Replayable Stage 2 draws sampled from the inference timeline."""

from __future__ import annotations

import hashlib
import math
import random
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, pairwise, permutations, product
from typing import NamedTuple

from hicod.context import packed_count
from hicod.memory import MEMORY_REFERENCE_POLICIES, select_memory
from hicod.schedule import (
    TRAINING_MODES,
    JointConfig,
    active_ids,
    initial_depth,
    joint_timeline_point,
    window_ranges,
)

SAMPLING_STRATEGIES = ("legacy", "paired_full", "disjoint_full")
PAIRED_SPAN_POLICIES = (
    "full",
    "middle_short",
    "middle_medium",
    "middle_long",
    "d0_early",
    "d0_late",
)


def _seed(seed: int, *parts: object) -> int:
    payload = "/".join((str(seed), *(str(part) for part in parts))).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


@dataclass(frozen=True)
class Stage2Plan:
    """One clock window and the physical Active layout used to supervise it."""

    sample_key: str
    source: str
    total: int
    global_ids: tuple[int, ...]
    ids: tuple[int, ...]
    sigmas: tuple[float, ...]
    next_sigmas: tuple[float, ...]
    new: tuple[bool, ...]
    stride: int
    seed: int
    epoch: int
    mode: str
    moving: tuple[bool, ...]
    insertion_interval: int
    phase: str
    timeline_total: int
    timeline_first_depth: int
    timeline_depth: int
    timeline_step: int
    timeline_start: int
    timeline_window_start: int
    layout_depth: int
    repeat: int
    span_policy: str
    reference_policy: str = "midpoint"
    mask_slot: int = 0
    clip_references: bool = False

    def __post_init__(self) -> None:
        size = len(self.ids)
        if not self.sample_key or self.source not in ("short", "long"):
            raise ValueError("A Stage 2 plan requires a key and short/long source")
        if type(self.total) is not int or self.total < 1 or not 1 <= size <= 16:
            raise ValueError("A Stage 2 plan must contain between 1 and 16 Actives")
        if any(len(values) != size for values in (self.sigmas, self.next_sigmas, self.new, self.moving)):
            raise ValueError("Plan IDs, sigmas, motion and insertion flags must align")
        if self.global_ids != tuple(sorted(set(self.global_ids))) or not set(self.ids) <= set(self.global_ids):
            raise ValueError("Window Actives must be a chronological subset of the global layout")
        if self.ids != tuple(sorted(set(self.ids))) or self.ids[0] < 0 or self.ids[-1] >= self.total:
            raise ValueError("Active IDs must be unique, chronological and in range")
        if type(self.stride) is not int or self.stride != 1 << self.layout_depth:
            raise ValueError("Stage 2 stride must be a positive integer")
        if any((right - left) % self.stride for left, right in pairwise(self.ids)):
            raise ValueError("Sampled Actives must lie on the physical layout grid")
        if self.mode not in TRAINING_MODES or not any(self.moving):
            raise ValueError("A Stage 2 plan needs a known mode and moving supervision")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for levels in (self.sigmas, self.next_sigmas) for v in levels):
            raise ValueError("Every Active sigma must be finite and in [0, 1]")
        if type(self.mask_slot) is not int or self.mask_slot not in (0, 1, 2):
            raise ValueError("Stage 2 mask_slot must be 0, 1 or 2")
        if type(self.clip_references) is not bool:
            raise ValueError("Stage 2 clip_references must be true or false")

    @property
    def references(self) -> dict[int, tuple[int, ...]]:
        """Resolve physical-frame reads independently of the sampled noise clock."""
        references = select_memory(
            self.global_ids, self.ids, num_frames=self.total, policy=self.reference_policy, active_gap=self.stride
        )
        if not self.clip_references:
            return references
        stop = min(self.total, self.timeline_start + self.timeline_total)
        return {
            owner: tuple(frame for frame in frames if self.timeline_start <= frame < stop)
            for owner, frames in references.items()
        }

    @property
    def has_context(self) -> bool:
        return any(self.references.values())


@dataclass(frozen=True)
class SamplerConfig:
    active_count: int
    long_repeats: int
    joint_d0_fraction: float
    mode_probabilities: dict[str, float]
    initial_step_probability: float
    depth_remap_probability: float
    hierarchy: JointConfig
    reference_policy: str = "midpoint"
    strategy: str = "legacy"

    @classmethod
    def from_run(cls, cfg: dict) -> SamplerConfig:
        return cls.from_dict(
            cfg["sampling"], cfg["hierarchical"], reference_policy=cfg["oaca"].get("reference_policy", "midpoint")
        )

    @classmethod
    def from_dict(
        cls, values: dict, hierarchical: dict | JointConfig, *, reference_policy: str = "midpoint"
    ) -> SamplerConfig:
        required = {"active_count", "long_repeats", "joint_d0_fraction", "schedule"}
        if not isinstance(values, dict) or set(values) not in (required, required | {"strategy"}):
            raise ValueError(f"Stage 2 sampling requires {sorted(required)} and optional strategy")
        if reference_policy not in MEMORY_REFERENCE_POLICIES:
            raise ValueError(f"Unknown memory reference policy: {reference_policy}")
        strategy = values.get("strategy", "legacy")
        if strategy not in SAMPLING_STRATEGIES:
            raise ValueError(f"Unknown Stage 2 sampling strategy: {strategy}")
        active, repeats, schedule = values["active_count"], values["long_repeats"], values["schedule"]
        if type(active) is not int or active != 16:
            raise ValueError("Stage 2 active_count must be exactly 16")
        if (
            type(repeats) is not int
            or (strategy == "legacy" and repeats not in (3, 4, 5))
            or (strategy != "legacy" and repeats != 6)
        ):
            expected = "3, 4 or 5" if strategy == "legacy" else "exactly 6"
            raise ValueError(f"Stage 2 long_repeats must be {expected} for {strategy}")
        if not isinstance(schedule, dict) or set(schedule) != {
            "mode_probabilities",
            "initial_step_probability",
            "depth_remap_probability",
        }:
            raise ValueError("Invalid Stage 2 sampling.schedule settings")
        probabilities = schedule["mode_probabilities"]
        if not isinstance(probabilities, dict) or set(probabilities) != set(TRAINING_MODES):
            raise ValueError(f"Expected probabilities for {TRAINING_MODES}")
        d0 = values["joint_d0_fraction"]
        initial, remap = schedule["initial_step_probability"], schedule["depth_remap_probability"]
        if any(type(v) not in (float, int) or not 0 <= v <= 1 for v in (d0, initial, remap, *probabilities.values())):
            raise ValueError("All sampling probabilities must be finite and in [0, 1]")
        if not math.isclose(math.fsum(probabilities.values()), 1.0):
            raise ValueError("Noise mode probabilities must sum to one")
        if strategy != "legacy" and (d0 != 0 or reference_policy != "next_active"):
            raise ValueError(f"{strategy} requires joint_d0_fraction=0 and reference_policy=next_active")
        if strategy != "legacy" and (initial != 0 or remap != 0):
            raise ValueError(f"{strategy} requires zero initial-step bias and depth remapping")
        hierarchy = hierarchical if isinstance(hierarchical, JointConfig) else JointConfig(**hierarchical)
        if hierarchy.max_active_frames != active or hierarchy.noise_schedule != "linear":
            raise ValueError("Stage 2 sampling requires the matching linear inference hierarchy")
        return cls(active, repeats, d0, dict(probabilities), initial, remap, hierarchy, reference_policy, strategy)


def _span(total: int, active: int, repeat: int, rng: random.Random) -> tuple[int, str]:
    """Alternate full-depth training intervals and uniformly sampled lengths."""
    depth = initial_depth(total, active)
    if not depth:
        return total, "full"
    if repeat % 2:
        return rng.randint(active + 1, total), "uniform"
    # Retain the original's coarsest depth, even just above a power of two.
    lower = max(math.ceil(0.75 * total), (active << (depth - 1)) + 1)
    return rng.randint(lower, total), "long_range"


def _paired_span(total: int, repeat: int, rng: random.Random) -> tuple[int, str]:
    """Resolve one of the six cache-paired draws without inventing padded timepoints.

    Long clips with only 17--21 latents do not have three distinct partial-length
    strata below 80% of the source. Their three middle draws therefore use the
    smallest legal 17-latent span and still vary their timeline state.
    """
    policy = PAIRED_SPAN_POLICIES[repeat]
    if policy == "full" or policy.startswith("d0_"):
        return total, policy
    upper = max(17, min(total, math.floor(0.8 * total)))
    count = upper - 16
    stratum = repeat - 1
    start = count * stratum // 3
    stop = count * (stratum + 1) // 3
    if stop <= start:
        return 17 + min(start, count - 1), policy
    return rng.randint(17 + start, 16 + stop), policy


def _paired_step(policy: str, first: int, cfg: SamplerConfig, rng: random.Random) -> int:
    """Sample a physical inference clock; sigma ablations never alter this choice."""
    schedule = cfg.hierarchy.schedule()
    last_birth = schedule.last_birth_step(first)
    if policy == "full":
        return rng.randrange(min(schedule.insertion_interval, schedule.end_step(first)))
    if policy == "d0_early":
        return last_birth
    if policy == "d0_late":
        return rng.randrange(last_birth + schedule.cycle_steps // 2, schedule.end_step(first))
    return rng.randrange(schedule.end_step(first))


def _paired_window(
    point_count: int,
    cfg: SamplerConfig,
    *,
    policy: str,
    seed: int,
    epoch: int,
    sample_key: str,
    total: int,
    rng: random.Random,
) -> tuple[int, int]:
    windows = window_ranges(point_count, cfg.active_count, cfg.hierarchy.window_overlap)
    if not policy.startswith("d0_"):
        return rng.choice(windows)
    base = _seed(seed, "paired-d0-window", epoch, sample_key, total) % len(windows)
    index = base if policy == "d0_early" or len(windows) == 1 else (base + 1) % len(windows)
    return windows[index]


def _origin(rng: random.Random, slack: int, targets: int, seen: int) -> int:
    """Minimize overlap of moving targets without changing the sampled length or clock."""
    if not seen or not slack:
        return rng.randrange(slack + 1)
    # One bit per source latent. Pick uniformly among the least-overlapping shifts.
    overlap = [((targets << shift) & seen).bit_count() for shift in range(slack + 1)]
    best = min(overlap)
    return rng.choice([i for i, value in enumerate(overlap) if value == best])


def _target_bits(ids: tuple[int, ...], moving: tuple[bool, ...]) -> int:
    return sum(1 << frame for frame, move in zip(ids, moving, strict=True) if move)


def _remap(span: int, first: int, depth: int, size: int, cfg: SamplerConfig, rng: random.Random):
    """Only transfer a complete noise window to another legal, equal-size context window."""
    alternatives = []
    for other in range(1, first + 1):
        if other == depth:
            continue
        ids = active_ids(span, other)
        starts = [
            a for a, b in window_ranges(len(ids), cfg.active_count, cfg.hierarchy.window_overlap) if b - a == size
        ]
        if starts:
            alternatives.append((other, ids, starts))
    if not alternatives:
        return None
    other, ids, starts = rng.choice(alternatives)
    return other, ids, rng.choice(starts)


def _sample(
    sample_key: str,
    total: int,
    source: str,
    cfg: SamplerConfig,
    *,
    seed: int,
    epoch: int,
    repeat: int = 0,
    native: bool = False,
    seen: int = 0,
    placement: _Window | None = None,
) -> Stage2Plan:
    """Choose time first. Only an explicit training augmentation may change the physical depth."""
    if type(sample_key) is not str or not sample_key or source not in ("short", "long"):
        raise ValueError("Invalid Stage 2 sample descriptor")
    if type(total) is not int or total < 1 or type(seed) is not int or type(epoch) is not int or epoch < -1:
        raise ValueError("total, seed and epoch must be valid integers")
    if type(repeat) is not int or not 0 <= repeat < cfg.long_repeats:
        raise ValueError("Invalid Long repeat index")
    schedule = cfg.hierarchy.schedule()
    diagnostic = epoch == -1 or source == "short"
    plan_seed = _seed(seed, "stage2", epoch, source, sample_key, total, repeat)
    rng = random.Random(plan_seed)
    if diagnostic:
        span = total if source == "short" else rng.randint(min(total, cfg.active_count), total)
        policy = "validation" if epoch == -1 else "full"
    elif placement is not None:
        span, policy = placement.span, PAIRED_SPAN_POLICIES[repeat]
    elif cfg.strategy != "legacy":
        span, policy = _paired_span(total, repeat, rng)
    else:
        span, policy = _span(total, cfg.active_count, repeat, rng)
    first = initial_depth(span, cfg.active_count)
    # A noise-mode ablation must not advance the layout RNG.
    noise_rng = random.Random(_seed(plan_seed, "noise"))
    mode = noise_rng.choices(TRAINING_MODES, weights=[cfg.mode_probabilities[m] for m in TRAINING_MODES])[0]
    last_birth = schedule.last_birth_step(first)
    if diagnostic:
        step = rng.randrange(schedule.end_step(first))
    elif placement is not None:
        step = placement.step
    elif cfg.strategy != "legacy":
        step = _paired_step(policy, first, cfg, rng)
    elif native:
        step = rng.randrange(last_birth, schedule.end_step(first))
    elif not last_birth:
        raise ValueError("Context sampling requires a Long span over 16 latents and a positive insertion interval")
    elif last_birth == 1 or (mode == "scheduled" and noise_rng.random() < cfg.initial_step_probability):
        step = 0
    else:
        step = rng.randrange(1, last_birth)
    point = joint_timeline_point(span, step, max_active=cfg.active_count, schedule=schedule)
    windows = window_ranges(len(point.ids), cfg.active_count, cfg.hierarchy.window_overlap)
    if placement is not None:
        start = placement.window
        stop = min(start + cfg.active_count, len(point.ids))
        if (start, stop) not in windows:
            raise ValueError("Disjoint plan selected an invalid inference window")
    elif cfg.strategy != "legacy" and not diagnostic:
        start, stop = _paired_window(
            len(point.ids), cfg, policy=policy, seed=seed, epoch=epoch, sample_key=sample_key, total=total, rng=rng
        )
    else:
        start, stop = rng.choice(windows)
    sigmas = point.sigmas[start:stop]
    next_sigmas = point.next_sigmas[start:stop]
    moving = point.moving[start:stop]
    new = tuple(birth == step for birth in point.birth_steps[start:stop])
    depth, layout, offset = point.depth, point.ids, start
    if (
        not diagnostic
        and cfg.strategy == "legacy"
        and mode == "scheduled"
        and step > 0
        and depth > 0
        and noise_rng.random() < cfg.depth_remap_probability
    ):
        remapped = _remap(span, first, depth, stop - start, cfg, rng)
        if remapped is not None:
            depth, layout, offset = remapped
    local_ids = layout[offset : offset + len(sigmas)]
    origin = placement.origin if placement else _origin(rng, total - span, _target_bits(local_ids, moving), seen)
    global_ids = tuple(origin + frame for frame in layout)
    ids = global_ids[offset : offset + len(sigmas)]
    steps = cfg.hierarchy.denoising_steps
    if mode != "scheduled":
        shared = noise_rng.randrange(1, steps + 1) if mode == "uniform" else None
        levels = tuple((shared or noise_rng.randrange(1, steps + 1)) if move else 0 for move in moving)
        sigmas = tuple(level / steps for level in levels)
        next_sigmas = tuple(max(0, level - 1) / steps for level in levels)
    mask_slot = 0
    if cfg.strategy == "paired_full" and not diagnostic:
        mask_slot = (repeat + ((_seed(seed, "mask-slots", sample_key) & 1) ^ (epoch & 1))) % 2
    elif cfg.strategy == "disjoint_full" and not diagnostic:
        mask_slot = (repeat + _mask_shift(seed, sample_key, epoch)) % 3
    return Stage2Plan(
        sample_key=sample_key,
        source=source,
        total=total,
        global_ids=global_ids,
        ids=ids,
        sigmas=sigmas,
        next_sigmas=next_sigmas,
        new=new,
        stride=1 << depth,
        seed=plan_seed,
        epoch=epoch,
        mode=mode,
        moving=moving,
        insertion_interval=cfg.hierarchy.insertion_interval,
        phase="insertion" if point.entry else "joint",
        timeline_total=span,
        timeline_first_depth=first,
        timeline_depth=point.depth,
        timeline_step=point.step,
        timeline_start=origin,
        timeline_window_start=start,
        layout_depth=depth,
        repeat=repeat,
        span_policy=policy,
        reference_policy=cfg.reference_policy,
        mask_slot=mask_slot,
        clip_references=cfg.strategy != "legacy",
    )


class _Window(NamedTuple):
    """Complete inference window positioned on the original latent clock (inclusive endpoints)."""

    first: int
    last: int
    span: int
    origin: int
    window: int
    step: int
    count: int


class _Choices:
    def __init__(self, windows: list[_Window], total: int):
        self.windows = windows
        # latest[upper] is the latest possible first ID subject to last < upper.
        self.latest = [-1] * (total + 1)
        for w in windows:
            self.latest[w.last + 1] = max(self.latest[w.last + 1], w.first)
        for i in range(1, total + 1):
            self.latest[i] = max(self.latest[i], self.latest[i - 1])

    @cached_property
    def by_count(self) -> dict[int, _Choices]:
        sized: dict[int, list[_Window]] = {}
        for w in self.windows:
            sized.setdefault(w.count, []).append(w)
        return {n: _Choices(ws, len(self.latest) - 1) for n, ws in sized.items()}


def _middle_windows(
    total: int, span: int, step: int, full: int, cfg: SamplerConfig, rng: random.Random
) -> list[_Window]:
    schedule = cfg.hierarchy.schedule()
    depth = schedule.active_depth(step, initial_depth(span, cfg.active_count))
    stride = 1 << depth
    count = len(range(0, span, stride))
    offsets: dict[int, list[int]] = {}
    for start, stop in window_ranges(count, cfg.active_count, cfg.hierarchy.window_overlap):
        offsets.setdefault(stop - start, []).append(start * stride)

    result = []
    slack = total - span
    for width, starts in offsets.items():
        extent = (width - 1) * stride
        bits = sum(1 << d for d in range(0, extent + 1, stride))
        # Different local windows can yield identical physical Active IDs.
        for first in range(starts[0], starts[-1] + slack + 1):
            if (bits << first) & full:
                continue
            lo, hi = bisect_left(starts, first - slack), bisect_right(starts, first)
            if lo < hi:
                offset = starts[rng.randrange(lo, hi)]
                result.append(_Window(first, first + extent, span, first - offset, offset // stride, step, width))
    return result


def _d0_windows(total: int, full: int, gap: int, cfg: SamplerConfig) -> tuple[list[_Window], list[_Window]]:
    """Start on the original clock. A shifted subclip can also supply a complete native D0 window."""
    size, overlap = cfg.active_count, cfg.hierarchy.window_overlap
    hop = size - overlap
    preferred = [
        _Window(a, b - 1, total, 0, a, 0, b - a)
        for a, b in window_ranges(total, size, overlap)
        if not ((((1 << (b - a)) - 1) << a) & full)
    ]
    alternatives = list(preferred)
    # In a 16-spaced Full grid only 15 contiguous slots fit between Full anchors.
    # At an internal subclip boundary inference itself emits a shorter tail window.
    width = min(size, gap - 1)
    if width <= overlap:
        return preferred, alternatives
    bits = (1 << width) - 1
    for first in range(total - width + 1):
        if (bits << first) & full:
            continue
        # Keep the longest possible subclip so the D0 insertion clock retains depth.
        offset = first // hop * hop
        origin = first - offset
        span = (total - origin) if width == size else (offset + width)
        if span <= size or (width < size and offset == 0):
            continue
        alternatives.append(_Window(first, first + width - 1, span, origin, offset, 0, width))
    return preferred, alternatives


def _ordered_bounds(
    choices: Sequence[_Choices], total: int, orders: list[tuple[int, ...]]
) -> tuple[tuple[int, ...], list[int]] | None:
    for order in orders:
        bounds = []
        upper = total
        for role in reversed(order):
            bounds.append(upper)
            upper = choices[role].latest[upper]
            if upper < 0:
                break
        else:
            return order, bounds[::-1]
    return None


def _separate(
    choices: list[_Choices], total: int, orders: list[tuple[int, ...]], rng: random.Random
) -> list[_Window] | None:
    """Reserve disjoint envelopes, maximizing retained native Actives at these clocks."""
    if _ordered_bounds(choices, total, orders) is None:
        return None
    # At a fixed clock native windows have at most two sizes (the full size
    # and its terminal window). Search sizes, rather than individual origins.
    sizes = list(product(*(c.by_count for c in choices)))
    rng.shuffle(sizes)
    sizes.sort(key=sum, reverse=True)
    for counts in sizes:
        groups = [c.by_count[n] for c, n in zip(choices, counts, strict=True)]
        feasible = _ordered_bounds(groups, total, orders)
        if feasible is None:
            continue
        order, bounds = feasible
        lower = 0
        selected = {}
        for role, upper in zip(order, bounds, strict=True):
            pool = [w for w in groups[role].windows if w.first >= lower and w.last < upper]
            chosen = rng.choice(pool)
            lower = chosen.last + 1
            selected[role] = chosen
        return [selected[role] for role in range(len(choices))]
    raise RuntimeError("Feasible disjoint windows could not be reconstructed at their native sizes")


def _mask_shift(seed: int, key: str, epoch: int) -> int:
    return (_seed(seed, "three-mask-slots", key) + epoch) % 3


def disjoint_plans(sample_key: str, total: int, cfg: SamplerConfig, *, seed: int, epoch: int) -> tuple[Stage2Plan, ...]:
    """Plan all six roles together. The physical ID of even a finished Active is reserved."""
    if cfg.strategy != "disjoint_full" or epoch < 0 or total <= cfg.active_count:
        raise ValueError("disjoint_plans requires disjoint_full training on a Long original over 16 latents")
    full_plan = _sample(sample_key, total, "long", cfg, seed=seed, epoch=epoch)
    full = sum(1 << frame for frame in full_plan.ids)
    rng = random.Random(_seed(seed, "disjoint-layout", epoch, sample_key, total))
    orders = list(permutations(range(5)))
    rng.shuffle(orders)
    schedule = cfg.hierarchy.schedule()
    middle = []
    clocks = []
    for repeat in (1, 2, 3):
        draw_rng = random.Random(_seed(seed, "stage2", epoch, "long", sample_key, total, repeat))
        span, policy = _paired_span(total, repeat, draw_rng)
        first = initial_depth(span, cfg.active_count)
        step = _paired_step(policy, first, cfg, draw_rng)
        middle.append(_Choices(_middle_windows(total, span, step, full, cfg, rng), total))
        clocks.append((span, first, step))
    native, expanded = _d0_windows(total, full, full_plan.stride, cfg)
    d0 = _Choices(native, total)
    chosen = _separate([*middle, d0, d0], total, orders, rng)
    if chosen is None:
        d0 = _Choices(expanded, total)
        chosen = _separate([*middle, d0, d0], total, orders, rng)
    if chosen is None:
        # A sampled middle clock can be mathematically impossible (e.g. a dense
        # 16-Active window on a 16-spaced Full grid). Keep its length stratum,
        # trying the fewest clock changes that permit disjoint inference windows.
        alternatives = []
        for span, first, step in clocks:
            windows = []
            original_depth = schedule.active_depth(step, first)
            for depth in (1, 0):
                if depth == original_depth or depth > first:
                    continue
                start = (first - depth) * schedule.insertion_interval
                stop = start + (schedule.insertion_interval if depth else schedule.cycle_steps)
                alt_step = rng.randrange(start, stop)
                windows.extend(_middle_windows(total, span, alt_step, full, cfg, rng))
            alternatives.append(_Choices(windows, total))
        for count in (1, 2, 3):
            subsets = list(combinations(range(3), count))
            rng.shuffle(subsets)
            for subset in subsets:
                trial = [alternatives[i] if i in subset else middle[i] for i in range(3)]
                chosen = _separate([*trial, d0, d0], total, orders, rng)
                if chosen is not None:
                    break
            if chosen is not None:
                break
    if chosen is None:
        raise ValueError(
            f"Cannot place six disjoint inference windows for {sample_key} ({total} real latents) "
            "while retaining its Full anchors, middle length strata, and two D0 windows"
        )
    plans = [full_plan]
    occupied = set(full_plan.ids)
    for repeat, window in enumerate(chosen, start=1):
        if repeat >= 4:
            first = initial_depth(window.span, cfg.active_count)
            # Preserve the original scheduled D0 age even if a boundary window
            # needs a shorter source subclip and therefore a different first depth.
            clock_rng = random.Random(_seed(seed, "stage2", epoch, "long", sample_key, total, repeat))
            window = window._replace(step=_paired_step(PAIRED_SPAN_POLICIES[repeat], first, cfg, clock_rng))
        plan = _sample(sample_key, total, "long", cfg, seed=seed, epoch=epoch, repeat=repeat, placement=window)
        if (plan.ids[0], plan.ids[-1]) != (window.first, window.last) or occupied.intersection(plan.ids):
            raise RuntimeError("Disjoint inference windows do not match their reserved physical Active IDs")
        occupied.update(plan.ids)
        plans.append(plan)
    return tuple(plans)


def plan_sample(
    sample_key: str,
    total: int,
    source: str,
    cfg: SamplerConfig,
    *,
    seed: int,
    epoch: int,
    repeat: int = 0,
    native: bool = False,
    seen: int = 0,
) -> Stage2Plan:
    if cfg.strategy == "disjoint_full" and source == "long" and epoch >= 0:
        if type(repeat) is not int or not 0 <= repeat < cfg.long_repeats:
            raise ValueError("Invalid Long repeat index")
        return disjoint_plans(sample_key, total, cfg, seed=seed, epoch=epoch)[repeat]
    return _sample(sample_key, total, source, cfg, seed=seed, epoch=epoch, repeat=repeat, native=native, seen=seen)


def _disjoint_order(
    originals: Sequence[tuple[str, int]], seed: int, epoch: int
) -> list[tuple[str, int, int]]:
    """One visit per original per pass. Counterbalance roles and mask slots in short prefixes."""
    rng = random.Random(_seed(seed, "disjoint-rounds", epoch))
    strata: list[list[tuple[str, int]]] = [[] for _ in range(3)]
    for key, total in originals:
        strata[_mask_shift(seed, key, epoch)].append((key, total))
    phase = 0
    assigned = []
    for stratum in strata:
        rng.shuffle(stratum)
        assigned.append([(key, total, (phase + i) % 6) for i, (key, total) in enumerate(stratum)])
        phase += len(stratum)
    order = []
    for round_index in range(6):
        buckets: list[list[list[tuple[str, int, int]]]] = [[[] for _ in range(6)] for _ in range(3)]
        for shift, stratum in enumerate(assigned):
            for key, total, initial in stratum:
                repeat = (initial + round_index) % 6
                buckets[shift][repeat].append((key, total, repeat))
            for bucket in buckets[shift]:
                rng.shuffle(bucket)
        # A complete block contains each type once and each mask once per three
        # draws. Unequal hash strata leave at most 15 originals at the round end.
        blocks = [shift for shift, stratum in enumerate(buckets) for _ in range(min(map(len, stratum)))]
        rng.shuffle(blocks)
        for shift in blocks:
            a = [i + 3 * rng.randrange(2) for i in range(3)]
            b = [(i + 3) % 6 for i in a]
            rng.shuffle(a)
            rng.shuffle(b)
            order.extend(buckets[shift][i].pop() for i in (*a, *b))
        tail = [item for stratum in buckets for bucket in stratum for item in bucket]
        rng.shuffle(tail)
        order.extend(tail)
    return order


def epoch_plans(
    samples: Sequence[tuple[str, int, str]],
    cfg: SamplerConfig,
    *,
    seed: int,
    epoch: int,
    accum: int,
    warmup_updates: int,
    coverage: dict[str, int],
    stats: dict | None = None,
    limit: int | None = None,
) -> tuple[Stage2Plan, ...]:
    """Build the global plan before rank sharding. Coverage carries over across epochs."""
    if epoch < 0 or accum < 1 or warmup_updates < 0:
        raise ValueError("Invalid epoch, effective batch or warm-up count")
    originals = sorted((key, total) for key, total, source in samples if source == "long")
    if not originals or len({key for key, _ in originals}) != len(originals):
        raise ValueError("Stage 2 requires unique Long originals")
    if not cfg.hierarchy.insertion_interval or any(total <= cfg.active_count for _, total in originals):
        raise ValueError("Long training requires more than 16 latents and a positive insertion interval")
    size = len(originals) * cfg.long_repeats
    if limit is not None:
        if not 0 < limit <= size:
            raise ValueError("Invalid simulation size")
        size = limit
    # A partial accumulation group is flushed at every epoch boundary.
    warm = min(size, max(0, warmup_updates - epoch * math.ceil(size / accum)) * accum)
    d0_count = math.floor((size - warm) * cfg.joint_d0_fraction + 0.5)
    d0 = set(random.Random(_seed(seed, "native", epoch)).sample(range(warm, size), d0_count))
    if cfg.strategy == "disjoint_full":
        order = _disjoint_order(originals, seed, epoch)
    else:
        order = [(key, total, repeat) for repeat in range(cfg.long_repeats) for key, total in originals]
        random.Random(_seed(seed, "long-order", epoch)).shuffle(order)
    plans = []
    groups: dict[str, tuple[Stage2Plan, ...]] = {}
    for index, (key, total, repeat) in enumerate(order[:size]):
        seen = coverage.get(key, 0)
        if cfg.strategy == "disjoint_full":
            if key not in groups:
                groups[key] = disjoint_plans(key, total, cfg, seed=seed, epoch=epoch)
            plan = groups[key][repeat]
        else:
            plan = plan_sample(
                key, total, "long", cfg, seed=seed, epoch=epoch, repeat=repeat,
                native=cfg.strategy == "legacy" and index in d0, seen=seen,
            )
        coverage[key] = seen | _target_bits(plan.ids, plan.moving)
        plans.append(plan)
    if stats is not None:
        with_context = [p for p in plans if p.has_context]
        stats.update(
            seed=seed,
            epoch=epoch,
            strategy=cfg.strategy,
            originals=len(originals),
            long_repeats=cfg.long_repeats,
            samples=len(plans),
            warmup_draws=warm,
            joint_draws=size - warm,
            joint_d0=sum(p.timeline_depth == 0 for p in plans[warm:]),
            explicit_d0=sum(p.span_policy.startswith("d0_") for p in plans),
            joint_explicit_d0=sum(p.span_policy.startswith("d0_") for p in plans[warm:]),
            source_counts={"long": len(plans), "short": 0},
            depth_counts=dict(Counter(p.layout_depth for p in plans)),
            context_depth_counts=dict(Counter(p.layout_depth for p in with_context)),
            noise_depth_counts=dict(Counter(p.timeline_depth for p in plans)),
            span_counts=dict(Counter(p.span_policy for p in plans)),
            mask_slot_counts=dict(Counter(p.mask_slot for p in plans)),
            mode_counts=dict(Counter(p.mode for p in plans)),
            initial_context=sum(p.timeline_step == 0 for p in with_context),
            depth_remapped=sum(p.layout_depth != p.timeline_depth for p in plans),
            active_counts=dict(Counter(len(p.ids) for p in plans)),
            applicable=len(with_context),
            unique_targets_to_date=sum(bits.bit_count() for bits in coverage.values()),
        )
    return tuple(plans)


def _memory_tokens(refs: dict[int, tuple[int, ...]], spatial_pool: list[dict]) -> int:
    return sum(
        packed_count((0, 0, 24, 12), owner, tuple(sorted((*frames, owner))), spatial_pool)
        for owner, frames in refs.items()
        if frames
    )


def simulate(
    cfg: SamplerConfig,
    count: int,
    *,
    seed: int,
    spatial_pool: list[dict] | None = None,
    accum: int = 1,
    warmup_updates: int = 0,
) -> dict:
    if type(count) is not int or count < 1 or type(seed) is not int:
        raise ValueError("Simulation count must be positive and seed integral")
    if spatial_pool is None:
        from hicod.oaca import OACAConfig

        spatial_pool = OACAConfig.from_dict({"reference_policy": cfg.reference_policy}).spatial_pool
    boundaries = (189, 221, 257, 360, 366) if cfg.strategy == "disjoint_full" else (31, 121, 189, 361, 481)
    samples = [
        (f"synthetic/{i}", boundaries[i % len(boundaries)], "long") for i in range(math.ceil(count / cfg.long_repeats))
    ]
    stats: dict = {}
    plans = epoch_plans(
        samples,
        cfg,
        seed=seed,
        epoch=0,
        accum=accum,
        warmup_updates=warmup_updates,
        coverage={},
        stats=stats,
        limit=count,
    )
    refs = [p.references for p in plans]
    # Capability examples are separate from the sampled counts, including for a warm-up-only probe.
    coverage: dict[int, Stage2Plan] = {}
    for probe in range(2000):
        plan = plan_sample(f"coverage/{probe}", 481, "long", cfg, seed=seed, epoch=-1)
        coverage.setdefault(plan.layout_depth, plan)
        if len(coverage) == 6:
            break
    return {
        "count": count,
        "strategy": cfg.strategy,
        "reference_policy": cfg.reference_policy,
        "originals": stats["originals"],
        "long_repeats": cfg.long_repeats,
        "warmup_draws": stats["warmup_draws"],
        "joint_draws": stats["joint_draws"],
        "joint_d0": stats["joint_d0"],
        "explicit_d0": stats["explicit_d0"],
        "joint_explicit_d0": stats["joint_explicit_d0"],
        "initial_context": stats["initial_context"],
        "span_counts": stats["span_counts"],
        "mask_slots": stats["mask_slot_counts"],
        "depth_remapped": stats["depth_remapped"],
        "noise_depths": stats["noise_depth_counts"],
        "unique_targets": stats["unique_targets_to_date"],
        "sources": stats["source_counts"],
        "modes": stats["mode_counts"],
        "depths": stats["depth_counts"],
        "context_depths": stats["context_depth_counts"],
        "depths_by_mode": {
            mode: dict(Counter(p.layout_depth for p in plans if p.mode == mode)) for mode in TRAINING_MODES
        },
        "coverage_depths": sorted(coverage),
        "coverage_examples": {
            str(depth): {
                "source_start": plan.timeline_start,
                "source_span": plan.timeline_total,
                "active_count": len(plan.ids),
                "gap": plan.stride,
            }
            for depth, plan in sorted(coverage.items())
        },
        "actual_gaps": dict(Counter(p.stride for p in plans)),
        "active_counts": stats["active_counts"],
        "memory_times": dict(Counter(sum(1 + len(v) for v in r.values() if v) for r in refs)),
        "memory_tokens": dict(Counter(_memory_tokens(r, spatial_pool) for r in refs)),
        "reference_available": sum(any(r.values()) for r in refs),
        "reference_ratio": sum(any(r.values()) for r in refs) / len(plans),
        "completed": sum(len(p.ids) - sum(p.moving) for p in plans),
        "new": sum(sum(p.new) for p in plans),
        "moving": sum(sum(p.moving) for p in plans),
        "skip_reasons": dict(
            Counter("missing_warmup_context" for r in refs[: stats["warmup_draws"]] if not any(r.values()))
        ),
    }
