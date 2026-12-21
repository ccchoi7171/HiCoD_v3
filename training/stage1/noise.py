"""Continuous, replayable noise levels for one 16-Active Stage 1 window."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from hicod.schedule import LTX_STEPS, birth_depth, ltx_sigmas

MODES = ("hierarchical", "uniform", "independent")


@dataclass(frozen=True)
class NoiseState:
    mode: str
    sigmas: tuple[float, ...]  # Chronological Active order.
    progress: tuple[float, ...]  # Oldest to newest group, or per Active for independent noise.


def check_schedule(settings: object) -> None:
    if type(settings) is not dict or set(settings) != {"mode_probabilities"}:
        raise ValueError("Stage 1 schedule requires only mode_probabilities")
    probabilities = settings["mode_probabilities"]
    if (
        type(probabilities) is not dict
        or set(probabilities) != set(MODES)
        or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in probabilities.values())
        or not math.isclose(math.fsum(probabilities.values()), 1.0)
    ):
        raise ValueError(f"Expected probabilities for {MODES} summing to one")


def _sigma(progress: float) -> float:
    """Interpolate the official knots, including the final interval down to zero."""
    position = progress * LTX_STEPS
    index = int(position)
    table = ltx_sigmas()
    return table[index] + (position - index) * (table[index + 1] - table[index])


def sample_noise_state(rng: random.Random, settings: dict, *, mode: str | None = None) -> NoiseState:
    """Sample one flow-matching point without simulating an inference rollout."""
    if mode is None:
        weights = [settings["mode_probabilities"][name] for name in MODES]
        mode = rng.choices(MODES, weights=weights)[0]
    if mode == "independent":
        # Cover sigma space directly, including the low-noise tail.
        times = tuple(rng.random() for _ in range(16))
        return NoiseState(mode, tuple(1 - t for t in times), times)
    if mode not in ("uniform", "hierarchical"):
        raise ValueError(f"Unknown Stage 1 noise mode {mode!r}")

    # A continuous draw alone would almost surely miss insertion at exactly sigma=1.
    newest = 0.0 if rng.randrange(LTX_STEPS) == 0 else rng.random()
    if mode == "uniform":
        return NoiseState(mode, (_sigma(newest),) * 16, (newest,))

    # Sample the span once. Equal spacing is in solver time, not in physical sigma.
    depth = rng.randint(1, 4)
    oldest = newest + (1 - newest) * rng.random()
    oldest = min(oldest, math.nextafter(1.0, 0.0))
    gap = (oldest - newest) / depth
    progress = tuple(oldest - i * gap for i in range(depth)) + (newest,)
    levels = tuple(_sigma(t) for t in progress)
    # A 16-frame window with overlap 4 shifts by 12 ranks. Modulo the
    # hierarchy period, the reachable origins are exactly the multiples of 4.
    origin = rng.randrange(0, 1 << depth, 4)
    sigmas = tuple(levels[depth - birth_depth(origin + i, depth)] for i in range(16))
    return NoiseState(mode, sigmas, progress)
