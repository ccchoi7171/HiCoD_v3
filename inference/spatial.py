"""Map output pixels to a bounded VAE grid, preserving every requested outpaint side."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import torch
import torch.nn.functional as F
from ltx_core.types import VIDEO_SCALE_FACTORS

DEFAULT_CANVAS_TOKENS = 720  # 1280 x 576 with the LTX 32-pixel spatial stride.
Size = tuple[int, int]


@dataclass(frozen=True)
class SpatialPlan:
    canvas: Size  # Requested output and observation in pixels, height first.
    observation: Size
    position: tuple[int, int]  # Output pixel origin (x, y).
    grid: Size
    box: tuple[int, int, int, int]  # Working latent edges (y1, x1, y2, x2).
    scale: Size

    @property
    def working_canvas(self) -> Size:
        return self.grid[0] * self.scale[0], self.grid[1] * self.scale[1]

    @property
    def working_observation(self) -> Size:
        y1, x1, y2, x2 = self.box
        return (y2 - y1) * self.scale[0], (x2 - x1) * self.scale[1]


def resolve_position(
    value: list[int] | None,
    direction: str,
    *,
    canvas: tuple[int, int],
    observation: tuple[int, int],
) -> tuple[int, int]:
    """Return the observation's pixel-space (x, y) origin."""
    canvas_h, canvas_w = canvas
    obs_h, obs_w = observation
    if obs_h > canvas_h or obs_w > canvas_w:
        raise ValueError("Observation dimensions exceed the target canvas")
    if value is not None:
        if not isinstance(value, (tuple, list)) or len(value) != 2 or not all(type(item) is int for item in value):
            raise ValueError("observation_position must be [x, y]")
        x, y = value
    elif direction == "right":
        x, y = 0, (canvas_h - obs_h) // 2
    elif direction == "left":
        x, y = canvas_w - obs_w, (canvas_h - obs_h) // 2
    elif direction == "bottom":
        x, y = (canvas_w - obs_w) // 2, 0
    elif direction == "top":
        x, y = (canvas_w - obs_w) // 2, canvas_h - obs_h
    elif direction == "center":
        x, y = (canvas_w - obs_w) // 2, (canvas_h - obs_h) // 2
    else:
        raise ValueError(f"Unsupported outpaint direction: {direction}")
    if x < 0 or y < 0 or x + obs_w > canvas_w or y + obs_h > canvas_h:
        raise ValueError("Observation position lies outside the target canvas")
    return x, y


def _grid(target_h: float, target_w: float, min_h: int, min_w: int, budget: int) -> Size:
    """Find the closest feasible integer shape to a common isotropic reduction."""
    if type(budget) is not int or budget < min_h * min_w:
        raise ValueError(f"max_canvas_tokens must allow at least {min_h * min_w} tokens for this layout")
    factor = min(1.0, math.sqrt(budget / (target_h * target_w)))
    height, width = target_h * factor, target_w * factor
    # For a fixed height the nearest feasible width minimizes relative squared error.
    limit = min(max(min_h, round(height)), budget // min_w)
    shapes = ((h, min(max(min_w, round(width)), budget // h)) for h in range(min_h, limit + 1))
    return min(shapes, key=lambda hw: (hw[0] / height - 1) ** 2 + (hw[1] / width - 1) ** 2)


def _edges(start: int, extent: int, full: int, count: int) -> tuple[int, int]:
    # Leaving a cell for each nonempty strip prevents a narrow generated side
    # from vanishing or an observed edge from turning into a generated one.
    end = start + extent
    lower = min(max(int(start > 0), round(start * count / full)), count - 1 - int(end < full))
    upper = min(max(lower + 1, round(end * count / full)), count - int(end < full))
    return lower, upper


def plan_spatial(
    *,
    canvas: Size,
    observation: Size,
    position: list[int] | None = None,
    direction: str = "center",
    max_canvas_tokens: int = DEFAULT_CANVAS_TOKENS,
    scale: Size = (VIDEO_SCALE_FACTORS.height, VIDEO_SCALE_FACTORS.width),
) -> SpatialPlan:
    """Resolve pixel placement first, then snap the complete layout to one processing grid."""
    if len(canvas) != 2 or len(observation) != 2 or any(type(n) is not int or n < 1 for n in (*canvas, *observation)):
        raise ValueError("Expected positive integer height and width for the canvas and observation")
    if len(scale) != 2 or any(type(n) is not int or n < 1 for n in scale):
        raise ValueError("Expected positive integer VAE spatial strides")
    h, w = canvas
    oh, ow = observation
    x, y = resolve_position(position, direction, canvas=canvas, observation=observation)
    min_h = 1 + (y > 0) + (y + oh < h)
    min_w = 1 + (x > 0) + (x + ow < w)
    gh, gw = _grid(h / scale[0], w / scale[1], min_h, min_w, max_canvas_tokens)
    y1, y2 = _edges(y, oh, h, gh)
    x1, x2 = _edges(x, ow, w, gw)
    return SpatialPlan(canvas, observation, (x, y), (gh, gw), (y1, x1, y2, x2), scale)


def restore_frame(frame: torch.Tensor, plan: SpatialPlan, observation: torch.Tensor | None = None) -> torch.Tensor:
    """Resize the nine regions independently so rounding never shifts the observed rectangle."""
    x, y = plan.position
    h, w = plan.canvas
    oh, ow = plan.observation
    y1, x1, y2, x2 = plan.box
    sh, sw = plan.scale
    rows = (0, y1 * sh, y2 * sh, plan.working_canvas[0])
    cols = (0, x1 * sw, x2 * sw, plan.working_canvas[1])
    out_rows, out_cols = (0, y, y + oh, h), (0, x, x + ow, w)
    if (rows, cols) == (out_rows, out_cols):
        result = frame if observation is None else frame.clone()
    else:
        result = frame.new_empty((frame.shape[0], h, w))
        for i, (top, bottom) in enumerate(pairwise(out_rows)):
            for j, (left, right) in enumerate(pairwise(out_cols)):
                if top == bottom or left == right or (observation is not None and i == j == 1):
                    continue
                part = frame[:, rows[i] : rows[i + 1], cols[j] : cols[j + 1]]
                result[:, top:bottom, left:right] = F.interpolate(
                    part[None], size=(bottom - top, right - left), mode="bilinear", align_corners=False
                )[0]
    if observation is not None:
        result[:, y : y + oh, x : x + ow] = observation
    return result
