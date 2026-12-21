"""Temporal coordinates, the LTX noise curve and the Stage 2 training clock."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from functools import lru_cache

LTX_STEPS = 30


def parse_memory_blocks(value: str) -> str | int:
    if value == "all":
        return value
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected 'all' or a positive integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected 'all' or a positive integer")
    return parsed


@lru_cache(maxsize=8)
def ltx_sigmas(steps: int = LTX_STEPS) -> tuple[float, ...]:
    """Match the LTX pipeline's default shift, independent of canvas and window size."""
    from ltx_core.components.schedulers import LTX2Scheduler

    if type(steps) is not int or steps < 1:
        raise ValueError("Expected a positive LTX step count")
    levels = LTX2Scheduler().execute(steps=steps, stretch=steps > 1).tolist()
    # The float32 shift can round the first knot down by one ULP. A newly
    # inserted latent must contain exactly zero clean signal.
    levels[0] = 1.0
    return tuple(levels)


def initial_depth(num_frames: int, max_active: int) -> int:
    """Smallest depth whose active set has at most ``max_active`` entries."""
    if type(num_frames) is not int or type(max_active) is not int or num_frames < 1 or max_active < 1:
        raise ValueError("Frame counts must be positive integers")
    return ((num_frames - 1) // max_active).bit_length()


def window_ranges(count: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Half-open offsets in the ordered active set, including a short tail."""
    if (
        type(count) is not int
        or type(size) is not int
        or type(overlap) is not int
        or count < 1
        or size < 1
        or not 0 <= 2 * overlap <= size
        or size == overlap
    ):
        raise ValueError("Expected positive integer count/size and 0 <= 2*overlap <= size")
    windows: list[tuple[int, int]] = []
    for start in range(0, count, size - overlap):
        end = min(start + size, count)
        windows.append((start, end))
        if end == count:
            break
    return windows


def birth_depth(frame_id: int, first_depth: int) -> int:
    """Depth at which a global latent ID first appears in the inference loop."""
    if type(frame_id) is not int or frame_id < 0 or type(first_depth) is not int or first_depth < 0:
        raise ValueError("frame_id and first_depth must be nonnegative integers")
    if frame_id == 0:
        return first_depth
    return min(first_depth, (frame_id & -frame_id).bit_length() - 1)


def active_ids(num_frames: int, depth: int) -> tuple[int, ...]:
    if type(num_frames) is not int or num_frames < 1 or type(depth) is not int or depth < 0:
        raise ValueError("num_frames must be positive and depth nonnegative")
    return tuple(range(0, num_frames, 1 << depth))


@dataclass(frozen=True)
class JointConfig:
    """Shared window geometry and the resolved per-latent denoising policy."""

    max_active_frames: int
    window_size: int
    window_overlap: int
    insertion_interval: int
    denoising_steps: int
    noise_schedule: str
    blending: str
    prompt_sigma: float
    schedule_version: str = "v2"

    def schedule(self) -> JointSchedule:
        return JointSchedule(self.denoising_steps, self.insertion_interval, self.noise_schedule)

    def for_stage1(self) -> JointConfig:
        """Use the LTX curve, preserving window and insertion settings."""
        return replace(self, noise_schedule="ltx", schedule_version="v3")

    def oaca_settings(self) -> dict:
        """Keep the existing OACA training and checkpoint contract strict."""
        if self.schedule_version != "v2":
            raise ValueError("OACA requires its saved v2 hierarchical schedule")
        return asdict(self)

    def __post_init__(self) -> None:
        for key in ("max_active_frames", "window_size", "denoising_steps"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.insertion_interval) is not int or self.insertion_interval < 0:
            raise ValueError("insertion_interval must be a nonnegative integer")
        if self.window_size != self.max_active_frames:
            raise ValueError("window_size must equal max_active_frames")
        if type(self.window_overlap) is not int or not 0 <= 2 * self.window_overlap <= self.window_size:
            raise ValueError("Pairwise blending requires integer window_overlap between 0 and half the window size")
        if self.blending != "linear_velocity":
            raise ValueError("Expected blending=linear_velocity")
        if type(self.prompt_sigma) not in (float, int) or not 0 <= self.prompt_sigma <= 1:
            raise ValueError("prompt_sigma must be in [0, 1]")
        if self.denoising_steps != LTX_STEPS:
            raise ValueError("Hierarchical inference uses one equal 30-step cycle per latent")
        if self.insertion_interval > self.denoising_steps:
            raise ValueError("insertion_interval cannot exceed the latent cycle")
        if self.max_active_frames > 16:
            raise ValueError("Hierarchical inference supports at most 16 simultaneous Active latents")
        if (self.schedule_version, self.noise_schedule) not in (("v3", "ltx"), ("v2", "linear")):
            raise ValueError("Expected a v3 LTX or v2 linear noise schedule")


@dataclass(frozen=True)
class JointSchedule:
    """Each frame advances for one uninterrupted cycle from its own birth."""

    cycle_steps: int = 30
    insertion_interval: int = 8
    noise_schedule: str = "ltx"

    def __post_init__(self) -> None:
        if type(self.cycle_steps) is not int or self.cycle_steps != LTX_STEPS:
            raise ValueError("cycle_steps must be 30")
        if type(self.insertion_interval) is not int or not 0 <= self.insertion_interval <= self.cycle_steps:
            raise ValueError("insertion_interval must lie in [0, cycle_steps]")
        if self.noise_schedule not in ("ltx", "linear"):
            raise ValueError("Expected an LTX or linear noise schedule")

    def last_birth_step(self, first_depth: int) -> int:
        if type(first_depth) is not int or first_depth < 0:
            raise ValueError("first_depth must be a nonnegative integer")
        return first_depth * self.insertion_interval

    def end_step(self, first_depth: int) -> int:
        return self.last_birth_step(first_depth) + self.cycle_steps

    def birth_step(self, frame_id: int, first_depth: int) -> int:
        depth = birth_depth(frame_id, first_depth)
        return (first_depth - depth) * self.insertion_interval

    def active_depth(self, step: int, first_depth: int) -> int:
        if type(step) is not int or not 0 <= step < self.end_step(first_depth):
            raise ValueError("step lies outside the joint schedule")
        if self.insertion_interval == 0:
            return 0
        return max(0, first_depth - step // self.insertion_interval)

    def sigma(self, step: int, birth_step: int, first_depth: int) -> float:
        """Completed frames stay at zero while later frames finish."""
        remaining = self.sigma_units(step, birth_step, first_depth)
        if self.noise_schedule == "ltx":
            return ltx_sigmas()[self.cycle_steps - remaining]
        return remaining / self.cycle_steps

    def sigma_units(self, step: int, birth_step: int, first_depth: int) -> int:
        """Count remaining updates independently of floating-point sigma values."""
        if type(step) is not int or type(birth_step) is not int or birth_step < 0:
            raise TypeError("step and birth_step must be nonnegative integers")
        if step < birth_step or step > self.end_step(first_depth):
            raise ValueError("A frame only has a sigma after birth and before schedule end")
        return max(0, self.cycle_steps - (step - birth_step))

    def moving(self, step: int, birth_step: int, first_depth: int) -> bool:
        return self.sigma_units(step, birth_step, first_depth) > 0

    def sigmas(self, step: int, ids: tuple[int, ...], first_depth: int) -> tuple[float, ...]:
        return tuple(self.sigma(step, self.birth_step(frame, first_depth), first_depth) for frame in ids)

    def depth_bounds(self, first_depth: int, depth: int) -> tuple[int, int]:
        if type(depth) is not int or not 0 <= depth <= first_depth:
            raise ValueError("depth must lie between zero and first_depth")
        start = (first_depth - depth) * self.insertion_interval
        stop = start + self.insertion_interval if depth else self.end_step(first_depth)
        return start, stop


@dataclass(frozen=True)
class JointTimelinePoint:
    total: int
    depth: int
    step: int
    end_step: int
    ids: tuple[int, ...]
    birth_steps: tuple[int, ...]
    sigmas: tuple[float, ...]
    next_sigmas: tuple[float, ...]
    moving: tuple[bool, ...]
    entry: bool


def joint_timeline_point(
    total: int,
    step: int,
    *,
    max_active: int,
    schedule: JointSchedule,
) -> JointTimelinePoint:
    """Reconstruct one joint inference update, including completed frames."""
    first = initial_depth(total, max_active)
    depth = schedule.active_depth(step, first)
    ids = active_ids(total, depth)
    births = tuple(schedule.birth_step(frame, first) for frame in ids)
    sigmas = tuple(schedule.sigma(step, birth, first) for birth in births)
    following = tuple(schedule.sigma(step + 1, birth, first) for birth in births)
    moving = tuple(schedule.moving(step, birth, first) for birth in births)
    start, _ = schedule.depth_bounds(first, depth)
    return JointTimelinePoint(
        total,
        depth,
        step,
        schedule.end_step(first),
        ids,
        births,
        sigmas,
        following,
        moving,
        step == start,
    )


TRAINING_MODES = ("scheduled", "uniform", "independent")
