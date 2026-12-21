"""Stage 1 sampling policies, shared by training and the CPU-only distribution check."""

from __future__ import annotations

import random
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from itertools import accumulate
from statistics import fmean

from hicod.schedule import TRAINING_MODES, sample_training_state
from training.masking import sample_mask


@lru_cache(maxsize=256)
def _stride_cdf(lower: int, upper: int) -> tuple[float, ...]:
    return tuple(accumulate(1 / d for d in range(lower, upper + 1)))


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
    """Return valid source-latent IDs. Long repeats stratify the inverse-stride CDF."""
    if type(k) is not int or type(length) is not int or k != 16 or length < k:
        raise ValueError(f"Stage 1 requires active_count=16 and valid length >= 16, got {k=} and {length=}")
    if type(minimum) is not int or minimum < 2:
        raise ValueError("long_min_stride must be an integer >= 2")
    if type(repeats) is not int or type(repeat) is not int or not 0 <= repeat < repeats:
        raise ValueError(f"Invalid zero-based repeat {repeat} of {repeats}")
    if not long:
        if length != k:
            raise ValueError(f"Short Stage 1 requires exactly {k} valid latents, got {length}")
        return tuple(range(k))
    upper = (length - 1) // (k - 1)
    if upper < minimum:
        raise ValueError(f"Long clip has no valid stride in [{minimum}, {upper}]")
    cdf = _stride_cdf(minimum, upper)
    u = (repeat + rng.random()) / repeats
    stride = minimum + bisect_right(cdf, u * cdf[-1])
    stride = min(stride, upper)
    max_start = length - 1 - (k - 1) * stride
    start = rng.randint(0, max_start)
    return tuple(start + i * stride for i in range(k))


def mask_geometry(mask: dict) -> tuple[int, int, int, int]:
    """Canonical geometry key. The observed rectangle fully determines the binary mask."""
    return tuple(mask["bbox_latent"])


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
    """Probe the pre-split 20:9 draw ratio with three representative Long lengths."""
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
    settings = {key: value for key, value in cfg["schedule"].items() if key != "waiting_loss"}
    modes: Counter[str] = Counter()
    phases: Counter[str] = Counter()
    moving_frames = 0
    gaps: dict[str, list[float]] = {mode: [] for mode in TRAINING_MODES}
    temporal: dict[str, dict] = {}
    strides: set[int] = set()
    geometries: set[tuple[int, int, int, int]] = set()
    duplicate_masks = 0
    masks: dict[str, dict] = {}
    targets, actuals = [], []
    for i in range(count):
        cycle, slot = divmod(i, 20 + 3 * repeats)
        long = slot >= 20
        group, repeat = divmod(slot - 20, repeats) if long else (slot, 0)
        length = (360, 189, 366)[group % 3] if long else 16
        ids = sample_active(rng, length, k, long=long, minimum=minimum, repeat=repeat, repeats=repeats)
        stride = ids[1] - ids[0]
        key = f"long_{length}" if long else "short_16"
        stats = temporal.setdefault(
            key,
            {
                "strides": Counter(),
                "starts": Counter(),
                "last_hits": 0,
                "duplicate_strides": 0,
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
                geometries.clear()
            stats["duplicate_strides"] += stride in strides
            strides.add(stride)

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
        state = sample_training_state(rng, k, settings, ids=ids)
        modes[state.mode] += 1
        phases[state.phase] += 1
        moving_frames += sum(state.moving)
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
        "phases": phases,
        "moving_fraction": moving_frames / (k * count),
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
    return report
