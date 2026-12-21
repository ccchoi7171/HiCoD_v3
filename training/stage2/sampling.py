"""Original-video sampling with replayable OACA training schedules."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from hicod.schedule import TrainingScheduleConfig, sample_training_state

MAX_LONG_STRIDE = 16


def _seed(seed: int, *parts: object) -> int:
    payload = "/".join((str(seed), *(str(part) for part in parts))).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


@dataclass(frozen=True)
class Stage2Plan:
    """One fixed-size Active layout and its independent mixed-noise state."""

    sample_key: str
    source: str
    total: int
    ids: tuple[int, ...]
    sigmas: tuple[float, ...]
    new: tuple[bool, ...]
    q: float
    stride: int
    seed: int
    epoch: int = 0
    mode: str = "scheduled"
    moving: tuple[bool, ...] = ()
    insertion_interval: int = 0
    waiting_step: int = 30
    phase: str = "independent"
    timeline_total: int = 0
    timeline_ids: tuple[int, ...] = ()
    timeline_first_depth: int = 0
    timeline_depth: int = 0
    timeline_step: int = 0

    def __post_init__(self) -> None:
        size = len(self.ids)
        if not self.sample_key or self.source not in ("short", "long"):
            raise ValueError("A Stage 2 plan requires a key and short/long source")
        if type(self.total) is not int or self.total < 16 or size != 16:
            raise ValueError("A Stage 2 plan must contain 16 valid Active latents")
        if len(self.sigmas) != size or len(self.new) != size:
            raise ValueError("Plan IDs, sigmas and old/new flags must align")
        if self.moving and len(self.moving) != size:
            raise ValueError("Moving flags must align with Active IDs")
        if self.ids != tuple(sorted(set(self.ids))) or self.ids[0] < 0 or self.ids[-1] >= self.total:
            raise ValueError("Active IDs must be unique, chronological and in range")
        if (
            type(self.stride) is not int
            or self.stride < 1
            or (
                (self.total != 16 or self.stride != 1)
                if self.source == "short"
                else self.stride % 2 or self.stride > MAX_LONG_STRIDE
            )
        ):
            raise ValueError("Expected a dense 16-latent Short clip or even-stride Long clip up to stride 16")
        if size > 1 and any(right - left != self.stride for left, right in zip(self.ids, self.ids[1:])):
            raise ValueError("Active IDs must use the declared constant stride")
        if sum(self.new) * 2 != size or any(left == right for left, right in zip(self.new, self.new[1:])):
            raise ValueError("Old and new Active positions must alternate equally")
        if not 0 < self.q <= 1 or not math.isfinite(self.q):
            raise ValueError("Plan q must be finite and in (0, 1]")
        for sigma, is_new in zip(self.sigmas, self.new, strict=True):
            if not math.isfinite(sigma) or not 0 <= sigma <= 1:
                raise ValueError("Every Active sigma must be finite and in [0, 1]")
        if self.mode not in ("scheduled", "uniform", "independent"):
            raise ValueError("Unknown Stage 2 schedule mode")
        if not self.moving or not any(self.moving):
            raise ValueError("A Stage 2 plan must train at least one moving Active")


@dataclass(frozen=True)
class SamplerConfig:
    """Strict settings for fixed-size, scheduled OACA sampling."""

    active_count: int
    short_per_long: float
    schedule: TrainingScheduleConfig

    @classmethod
    def from_dict(cls, values: dict) -> SamplerConfig:
        required = {"active_count", "short_per_long", "schedule"}
        if type(values) is not dict or set(values) != required:
            keys = set(values) if isinstance(values, dict) else set()
            raise ValueError(
                f"Stage 2 sampling keys mismatch; missing={sorted(required - keys)}, extra={sorted(keys - required)}"
            )
        active = values["active_count"]
        ratio = values["short_per_long"]
        if type(active) is not int or active != 16:
            raise ValueError("Stage 2 active_count must be exactly 16")
        if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio < 0:
            raise ValueError("short_per_long must be finite and nonnegative")
        raw_schedule = values["schedule"]
        if type(raw_schedule) is not dict:
            raise ValueError("Stage 2 schedule must be a mapping")
        return cls(active, float(ratio), TrainingScheduleConfig.from_dict(raw_schedule))


def epoch_counts(n_long: int, n_short: int, cfg: SamplerConfig) -> tuple[int, int]:
    """Return all Long originals and round-half-up the requested Short count."""
    if type(n_long) is not int or type(n_short) is not int or min(n_long, n_short) < 0:
        raise ValueError("Population counts must be nonnegative integers")
    requested = Fraction(n_long) * Fraction(str(cfg.short_per_long))
    rounded = (2 * requested.numerator + requested.denominator) // (2 * requested.denominator)
    return n_long, min(n_short, rounded)


def plan_sample(
    sample_key: str,
    total: int,
    source: str,
    cfg: SamplerConfig,
    *,
    seed: int,
    epoch: int,
) -> Stage2Plan:
    """Sample source stride and start, then draw an aligned mixed-noise state."""
    if type(sample_key) is not str or not sample_key or source not in ("short", "long"):
        raise ValueError("Invalid Stage 2 sample descriptor")
    if type(total) is not int or type(seed) is not int or type(epoch) is not int or epoch < -1:
        raise ValueError("total, seed and epoch must be integers, with epoch >= -1")
    plan_seed = _seed(seed, "stage2", epoch, source, sample_key, total)
    rng = random.Random(plan_seed)
    if source == "short":
        if total != cfg.active_count:
            raise ValueError(f"Short sample {sample_key!r} must have exactly {cfg.active_count} valid latents")
        stride = 1
        max_start = total - cfg.active_count
    else:
        max_stride = min(MAX_LONG_STRIDE, (total - 1) // (cfg.active_count - 1))
        even_strides = tuple(range(2, max_stride + 1, 2))
        if not even_strides:
            raise ValueError(f"Long sample {sample_key!r} cannot fit {cfg.active_count} Active latents at stride >= 2")
        stride = rng.choice(even_strides)
        max_start = total - 1 - (cfg.active_count - 1) * stride
    start = rng.randrange(max_start + 1)
    ids = tuple(start + stride * index for index in range(cfg.active_count))
    state = sample_training_state(rng, ids, cfg.schedule, memory_phase=source == "long")
    return Stage2Plan(
        sample_key,
        source,
        total,
        ids,
        state.sigmas,
        state.new,
        state.q,
        stride,
        plan_seed,
        epoch,
        state.mode,
        state.moving,
        state.insertion_interval,
        state.waiting_step,
        state.phase,
        state.timeline_total,
        state.timeline_ids,
        state.timeline_first_depth,
        state.timeline_depth,
        state.timeline_step,
    )


def _population(
    samples: Sequence[tuple[str, int, str]],
) -> tuple[list[tuple[str, int, str]], list[tuple[str, int, str]]]:
    if not samples:
        raise ValueError("Expected nonempty Stage 2 samples")
    seen: set[str] = set()
    short: list[tuple[str, int, str]] = []
    long: list[tuple[str, int, str]] = []
    for row in samples:
        if len(row) != 3:
            raise ValueError(f"Invalid Stage 2 sample descriptor {row!r}")
        key, total, source = row
        if (
            type(key) is not str
            or not key
            or key in seen
            or type(total) is not int
            or total < 1
            or source not in ("short", "long")
        ):
            raise ValueError(f"Invalid or duplicate Stage 2 sample descriptor {row!r}")
        seen.add(key)
        (short if source == "short" else long).append(row)
    return sorted(short), sorted(long)


def _epoch_order(count: int, seed: int, epoch: int) -> list[int]:
    order = list(range(count))
    random.Random(_seed(seed, "epoch-order", epoch)).shuffle(order)
    return order


def planned_updates(long_count: int, short_count: int, *, seed: int, epochs: int, accum: int) -> int:
    """Count groups that contain a Long draw, using the sampler's exact shuffle."""
    # Dense Short draws have no inactive observations. Every Long stride is >= 2.
    count = long_count + short_count
    return sum(
        len({offset // accum for offset, index in enumerate(_epoch_order(count, seed, epoch)) if index < long_count})
        for epoch in range(epochs)
    )


def epoch_plans(
    samples: Sequence[tuple[str, int, str]],
    cfg: SamplerConfig,
    *,
    seed: int,
    epoch: int,
    stats: dict | None = None,
) -> tuple[Stage2Plan, ...]:
    """Use every Long once and the next non-repeating slice of a fixed Short pool."""
    if type(seed) is not int or type(epoch) is not int or epoch < 0:
        raise ValueError("seed and epoch must be nonnegative integers")
    short, long = _population(samples)
    long_count, short_count = epoch_counts(len(long), len(short), cfg)
    if not long_count:
        raise ValueError("Stage 2 requires at least one Long training original")
    pool = list(short)
    random.Random(_seed(seed, "short-pool")).shuffle(pool)
    selected_short = (
        tuple(pool[(epoch * short_count + index) % len(pool)] for index in range(short_count)) if pool else ()
    )
    population = [*long, *selected_short]
    order = _epoch_order(len(population), seed, epoch)
    result = tuple(plan_sample(*population[index], cfg, seed=seed, epoch=epoch) for index in order)
    if stats is not None:
        stats.update(
            seed=seed,
            epoch=epoch,
            long=long_count,
            short=short_count,
            samples=len(result),
            source_counts=dict(Counter(plan.source for plan in result)),
            stride_counts=dict(Counter(plan.stride for plan in result)),
            q_one=sum(plan.q == 1 for plan in result),
        )
    return result


def simulate(cfg: SamplerConfig, count: int, *, seed: int) -> dict:
    """Exercise the production planner on dense and two valid Long boundaries."""
    if type(count) is not int or count < 1 or type(seed) is not int:
        raise ValueError("Simulation count must be a positive integer and seed must be an integer")
    short_count = count - round(count / (1 + cfg.short_per_long))
    boundaries = (31, 189, 360, 366, 481)
    plans = tuple(
        plan_sample(
            f"synthetic/{index}",
            16 if index < short_count else boundaries[index % len(boundaries)],
            "short" if index < short_count else "long",
            cfg,
            seed=seed,
            epoch=0,
        )
        for index in range(count)
    )
    report = {
        "count": count,
        "sources": dict(Counter(plan.source for plan in plans)),
        "strides": dict(Counter(plan.stride for plan in plans)),
        "starts": dict(Counter(plan.ids[0] for plan in plans)),
        "q_one": sum(plan.q == 1 for plan in plans),
        "parities": dict(Counter(plan.new[0] for plan in plans)),
        "modes": dict(Counter(plan.mode for plan in plans)),
        "phases": dict(Counter(plan.phase for plan in plans)),
        "moving_fraction": sum(sum(plan.moving) for plan in plans) / (16 * len(plans)),
        "insertion_intervals": dict(Counter(plan.insertion_interval for plan in plans)),
        "waiting_steps": dict(Counter(plan.waiting_step for plan in plans)),
    }
    return report
