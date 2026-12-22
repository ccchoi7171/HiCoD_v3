"""Replayable Stage 2 draws sampled from the inference timeline."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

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

    @property
    def references(self) -> dict[int, tuple[int, ...]]:
        """Resolve physical-frame reads independently of the sampled noise clock."""
        return select_memory(
            self.global_ids, self.ids, num_frames=self.total, policy=self.reference_policy, active_gap=self.stride
        )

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
        if not isinstance(values, dict) or set(values) != required:
            raise ValueError(f"Stage 2 sampling requires exactly {sorted(required)}")
        if reference_policy not in MEMORY_REFERENCE_POLICIES:
            raise ValueError(f"Unknown memory reference policy: {reference_policy}")
        active, repeats, schedule = values["active_count"], values["long_repeats"], values["schedule"]
        if type(active) is not int or active != 16:
            raise ValueError("Stage 2 active_count must be exactly 16")
        if type(repeats) is not int or repeats not in (3, 4, 5):
            raise ValueError("Stage 2 long_repeats must be 3, 4 or 5")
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
        hierarchy = hierarchical if isinstance(hierarchical, JointConfig) else JointConfig(**hierarchical)
        if hierarchy.max_active_frames != active or hierarchy.noise_schedule != "linear":
            raise ValueError("Stage 2 sampling requires the matching linear inference hierarchy")
        return cls(active, repeats, d0, dict(probabilities), initial, remap, hierarchy, reference_policy)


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
    else:
        span, policy = _span(total, cfg.active_count, repeat, rng)
    first = initial_depth(span, cfg.active_count)
    # A noise-mode ablation must not advance the layout RNG.
    noise_rng = random.Random(_seed(plan_seed, "noise"))
    mode = noise_rng.choices(TRAINING_MODES, weights=[cfg.mode_probabilities[m] for m in TRAINING_MODES])[0]
    last_birth = schedule.last_birth_step(first)
    if diagnostic:
        step = rng.randrange(schedule.end_step(first))
    elif native:
        step = rng.randrange(last_birth, schedule.end_step(first))
    elif not last_birth:
        raise ValueError("Context sampling requires a Long span over 16 latents and a positive insertion interval")
    elif last_birth == 1 or (mode == "scheduled" and noise_rng.random() < cfg.initial_step_probability):
        step = 0
    else:
        step = rng.randrange(1, last_birth)
    point = joint_timeline_point(span, step, max_active=cfg.active_count, schedule=schedule)
    start, stop = rng.choice(window_ranges(len(point.ids), cfg.active_count, cfg.hierarchy.window_overlap))
    sigmas = point.sigmas[start:stop]
    next_sigmas = point.next_sigmas[start:stop]
    moving = point.moving[start:stop]
    new = tuple(birth == step for birth in point.birth_steps[start:stop])
    depth, layout, offset = point.depth, point.ids, start
    if (
        not diagnostic
        and mode == "scheduled"
        and step > 0
        and depth > 0
        and noise_rng.random() < cfg.depth_remap_probability
    ):
        remapped = _remap(span, first, depth, stop - start, cfg, rng)
        if remapped is not None:
            depth, layout, offset = remapped
    local_ids = layout[offset : offset + len(sigmas)]
    origin = _origin(rng, total - span, _target_bits(local_ids, moving), seen)
    global_ids = tuple(origin + frame for frame in layout)
    ids = global_ids[offset : offset + len(sigmas)]
    steps = cfg.hierarchy.denoising_steps
    if mode != "scheduled":
        shared = noise_rng.randrange(1, steps + 1) if mode == "uniform" else None
        levels = tuple((shared or noise_rng.randrange(1, steps + 1)) if move else 0 for move in moving)
        sigmas = tuple(level / steps for level in levels)
        next_sigmas = tuple(max(0, level - 1) / steps for level in levels)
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
    )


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
    # Interleave the two span policies throughout the epoch, including warm-up.
    order = [(key, total, repeat) for repeat in range(cfg.long_repeats) for key, total in originals]
    random.Random(_seed(seed, "long-order", epoch)).shuffle(order)
    plans = []
    for index, (key, total, repeat) in enumerate(order[:size]):
        seen = coverage.get(key, 0)
        plan = plan_sample(
            key, total, "long", cfg, seed=seed, epoch=epoch, repeat=repeat, native=index in d0, seen=seen
        )
        coverage[key] = seen | _target_bits(plan.ids, plan.moving)
        plans.append(plan)
    if stats is not None:
        with_context = [p for p in plans if p.has_context]
        stats.update(
            seed=seed,
            epoch=epoch,
            originals=len(originals),
            long_repeats=cfg.long_repeats,
            samples=len(plans),
            warmup_draws=warm,
            joint_draws=size - warm,
            joint_d0=d0_count,
            source_counts={"long": len(plans), "short": 0},
            depth_counts=dict(Counter(p.layout_depth for p in plans)),
            context_depth_counts=dict(Counter(p.layout_depth for p in with_context)),
            noise_depth_counts=dict(Counter(p.timeline_depth for p in plans)),
            span_counts=dict(Counter(p.span_policy for p in plans)),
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
    boundaries = (31, 121, 189, 361, 481)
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
        "reference_policy": cfg.reference_policy,
        "originals": stats["originals"],
        "long_repeats": cfg.long_repeats,
        "warmup_draws": stats["warmup_draws"],
        "joint_draws": stats["joint_draws"],
        "joint_d0": stats["joint_d0"],
        "initial_context": stats["initial_context"],
        "span_counts": stats["span_counts"],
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
