"""Stage 1 sampling policies, shared by training and the CPU-only distribution check."""

from __future__ import annotations

import random
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from itertools import accumulate
from statistics import fmean

from training.input_source import SUBSETS, input_source
from training.masking import observation_slot_mask, sample_mask
from training.stage1.noise import MODES, sample_noise_state


@lru_cache(maxsize=256)
def _stride_cdf(lower: int, upper: int) -> tuple[float, ...]:
    return tuple(accumulate(1 / d for d in range(lower, upper + 1)))


def _check_active_shape(length: int, k: int) -> None:
    if type(k) is not int or type(length) is not int or k != 16 or length < k:
        raise ValueError(f"Stage 1 requires active_count=16 and valid length >= 16, got {k=} and {length=}")


def _stride_at_quantile(minimum: int, upper: int, quantile: float) -> int:
    cdf = _stride_cdf(minimum, upper)
    return min(minimum + bisect_right(cdf, quantile * cdf[-1]), upper)


def sample_active(
    rng: random.Random,
    length: int,
    k: int,
    *,
    long: bool,
    minimum: int = 2,
    repeat: int = 0,
    repeats: int = 1,
) -> tuple[int, ...]:
    """Use a fresh copy of the same video/epoch RNG for each repeat."""
    if type(repeats) is not int or type(repeat) is not int or not 0 <= repeat < repeats:
        raise ValueError(f"Invalid zero-based repeat {repeat} of {repeats}")
    if not long:
        _check_active_shape(length, k)
        if length != k:
            raise ValueError(f"Short Stage 1 requires exactly {k} valid latents, got {length}")
        return tuple(range(k))
    return _long_windows(rng, length, k, minimum, repeats)[repeat]


def sample_long_plan(seed: str, length: int, k: int, *, minimum: int, repeats: int) -> tuple[tuple[int, ...], ...]:
    """Rebuild the same full plan regardless of worker, read order or checkpoint cursor."""
    if not isinstance(seed, str) or not seed:
        raise ValueError("Long sampling requires a nonempty seed")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Long repeats must be a positive integer")
    stream = f"time/{seed}/0" if repeats == 1 else f"long-plan/{seed}/{length}/{k}/{minimum}/{repeats}"
    return _long_windows(random.Random(stream), length, k, minimum, repeats)


def _long_windows(rng: random.Random, length: int, k: int, minimum: int, repeats: int) -> tuple[tuple[int, ...], ...]:
    _check_active_shape(length, k)
    if type(minimum) is not int or minimum < 2:
        raise ValueError("long_min_stride must be an integer >= 2")
    upper = (length - 1) // (k - 1)
    if upper < minimum:
        raise ValueError(f"Long clip has no valid stride in [{minimum}, {upper}]")
    if repeats == 1:
        # Preserve the original single-draw and validation sequence.
        stride = _stride_at_quantile(minimum, upper, rng.random())
        start = rng.randrange(length - (k - 1) * stride)
        return (tuple(start + i * stride for i in range(k)),)

    stride_strata = list(range(repeats))
    start_strata = list(range(repeats))
    rng.shuffle(stride_strata)
    rng.shuffle(start_strata)

    strides = []
    for repeat in range(repeats):
        u = (stride_strata[repeat] + rng.random()) / repeats
        strides.append(_stride_at_quantile(minimum, upper, u))

    choices = [length - (k - 1) * stride for stride in strides]
    # The start domains are nested integer prefixes. Filling the smallest
    # domains first guarantees distinct starts whenever any assignment can.
    tie_breakers = [rng.random() for _ in range(repeats)]
    selection_order = sorted(range(repeats), key=lambda repeat: (choices[repeat], tie_breakers[repeat]))
    starts = [0] * repeats
    used: set[int] = set()
    for repeat in selection_order:
        count = choices[repeat]
        candidate = None
        # Draw within the assigned relative-position stratum. Retry only to
        # avoid an exact start collision with another repeat.
        for _ in range(16):
            u = (start_strata[repeat] + rng.random()) / repeats
            value = min(int(u * count), count - 1)
            if value not in used:
                candidate = value
                break
        if candidate is None:
            available = [value for value in range(count) if value not in used]
            candidate = rng.choice(available) if available else rng.randrange(count)
        starts[repeat] = candidate
        used.add(candidate)

    return tuple(tuple(start + i * stride for i in range(k)) for start, stride in zip(starts, strides, strict=True))


def mask_geometry(mask: dict) -> tuple[int, int, int, int]:
    """Canonical geometry key. The observed rectangle fully determines the binary mask."""
    return tuple(mask["bbox_latent"])


def observation_slot(epoch: int, repeat: int, draws_per_epoch: int) -> int:
    """Stage 1 schema-2 bundles hold three fixed masks per original video."""
    return 0 if epoch < 0 else (epoch * draws_per_epoch + repeat) % 3


def sample_draw_mask(seed: str, repeat: int, config: dict, *, distinct_repeats: bool) -> dict:
    """Replayably resample a Long repeat until its actual grid geometry is unique."""
    if type(repeat) is not int or repeat < 0:
        raise ValueError("repeat must be a nonnegative integer")
    seen: set[tuple[int, int, int, int]] = set()
    for draw in range(repeat + 1):
        for attempt in range(10_000):
            mask = sample_mask(random.Random(f"mask/{seed}/{draw}/{attempt}"), config)
            geometry = mask_geometry(mask)
            if not distinct_repeats or geometry not in seen:
                seen.add(geometry)
                break
        else:
            raise RuntimeError("Could not sample distinct Long mask geometry")
    return mask


def _record_mask(masks: dict, mask: dict) -> None:
    name = mask["mask_type"]
    row = masks.setdefault(name, {"count": 0, "min": 1.0, "max": 0.0, "max_error": 0.0})
    grid = mask["generation_mask"]
    actual = grid.count_nonzero().item() / grid.numel()
    if actual != mask["actual_generation_ratio"] or not 0.25 <= actual <= 0.75:
        raise ValueError(f"Invalid generated area for {name}: {actual}")
    row["count"] += 1
    row["min"] = min(row["min"], actual)
    row["max"] = max(row["max"], actual)
    row["max_error"] = max(row["max_error"], abs(actual - mask["target_generation_ratio"]))
    if mask["symmetric"] is None:
        return
    x, y, x2, y2 = mask["bbox_latent"]
    dx, dy = x - (grid.shape[1] - x2), y - (grid.shape[0] - y2)
    symmetric = max(abs(dx), abs(dy)) <= 1  # Same one-cell tolerance as training.masking.
    if symmetric != mask["symmetric"]:
        raise ValueError(f"Mask symmetry changed after grid alignment for {name}")
    row["symmetric"] = row.get("symmetric", 0) + symmetric
    row["exact_symmetric"] = row.get("exact_symmetric", 0) + (dx == dy == 0)
    if not symmetric:
        larger = row.setdefault("asymmetric_larger_margin", Counter())
        for delta, first, last in ((dx, "left", "right"), (dy, "top", "bottom")):
            if abs(delta) > 1:
                larger[first if delta > 0 else last] += 1


def simulate(cfg: dict, count: int) -> dict:
    """Probe the configured Short/Long draw ratio with three representative Long lengths."""
    if type(count) is not int or count < 1:
        raise ValueError("Simulation requires a positive integer sample count")
    k, repeats, minimum = (
        cfg["active_count"],
        cfg["long_repeats"],
        cfg["long_min_stride"],
    )
    if type(repeats) is not int or repeats < 1:
        raise ValueError("long_repeats must be a positive integer")
    rng = random.Random(cfg["seed"])
    modes: Counter[str] = Counter()
    groups: Counter[int] = Counter()
    bands: dict[str, Counter[str]] = {mode: Counter() for mode in MODES}
    gaps: dict[str, list[float]] = {mode: [] for mode in MODES}
    temporal: dict[str, dict] = {}
    strides: set[int] = set()
    starts: set[int] = set()
    geometries: set[tuple[int, int, int, int]] = set()
    duplicate_masks = 0
    masks: dict[str, dict] = {}
    cached_slots: dict[str, Counter[int]] = {
        subset: Counter() for subset in SUBSETS if input_source(cfg, subset) == "latent"
    }
    targets, actuals = [], []
    for i in range(count):
        cycle, slot = divmod(i, 20 + 3 * repeats)
        long = slot >= 20
        group, repeat = divmod(slot - 20, repeats) if long else (slot, 0)
        length = (360, 189, 366)[group % 3] if long else 16
        key = f"long_{length}" if long else "short_16"
        ids = (
            sample_long_plan(
                f"simulate/{cfg['seed']}/{cycle}/{key}/{group}",
                length,
                k,
                minimum=minimum,
                repeats=repeats,
            )[repeat]
            if long
            else sample_active(rng, length, k, long=False)
        )
        stride = ids[1] - ids[0]
        stats = temporal.setdefault(
            key,
            {
                "strides": Counter(),
                "starts": Counter(),
                "last_hits": 0,
                "duplicate_strides": 0,
                "duplicate_starts": 0,
            },
        )
        if ids[0] < 0 or ids[-1] >= length or stride < 1 or ids != tuple(ids[0] + j * stride for j in range(k)):
            raise ValueError(f"Invalid grid or padding in {key}: {ids}")
        stats["strides"][stride] += 1
        stats["starts"][ids[0]] += 1
        stats["last_hits"] += ids[-1] == length - 1
        if long:
            if repeat == 0:
                strides.clear()
                starts.clear()
                geometries.clear()
            stats["duplicate_strides"] += stride in strides
            stats["duplicate_starts"] += ids[0] in starts
            strides.add(stride)
            starts.add(ids[0])

        subset = "longvideos" if long else "121f"
        if subset in cached_slots:
            mask_slot = observation_slot(cycle, repeat, repeats if long else 1)
            cached_slots[subset][mask_slot] += 1
            mask = observation_slot_mask(subset, f"simulate/{key}/{group}", mask_slot, cfg["seed"], cfg["spatial_mask"])
        else:
            mask = sample_draw_mask(
                f"simulate/{cfg['seed']}/{cycle}/{key}/{group}",
                repeat,
                cfg["spatial_mask"],
                distinct_repeats=long,
            )
        if long:
            geometry = mask_geometry(mask)
            duplicate_masks += geometry in geometries
            geometries.add(geometry)
        _record_mask(masks, mask)
        targets.append(mask["target_generation_ratio"])
        actuals.append(mask["actual_generation_ratio"])
        state = sample_noise_state(rng, cfg["schedule"])
        modes[state.mode] += 1
        if state.mode == "hierarchical":
            groups[len(state.progress)] += 1
        for level in state.sigmas:
            if not 0 < level <= 1:
                raise ValueError("Simulation sampled an invalid Active sigma")
            band = "1" if level == 1 else "[0.8,1)" if level >= 0.8 else "[0.5,0.8)" if level >= 0.5 else "(0,0.5)"
            bands[state.mode][band] += 1
        gaps[state.mode].append(max(state.sigmas) - min(state.sigmas))
    report = {
        "seed": cfg["seed"],
        "samples": count,
        "active_count": k,
        "long_repeats": repeats,
        "long_min_stride": minimum,
        "long_repeat_duplicate_masks": duplicate_masks,
        "temporal": temporal,
        "modes": modes,
        "hierarchical_groups": groups,
        "sigma_counts": bands,
        "schedule": cfg["schedule"],
        "mode_probabilities": cfg["schedule"]["mode_probabilities"],
        "mean_sigma_gap": {m: fmean(g) for m, g in gaps.items() if g},
        "masks": masks,
        "mask_probabilities": cfg["spatial_mask"]["probabilities"],
        "area": {
            "target_mean": fmean(targets),
            "actual_mean": fmean(actuals),
            "mean_absolute_error": fmean(abs(a - t) for a, t in zip(actuals, targets, strict=True)),
            "actual_percent_bins": Counter(int(a * 100) for a in actuals),
        },
    }
    if cached_slots:
        report["cached_mask_slots"] = cached_slots
    return report
