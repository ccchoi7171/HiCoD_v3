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


@dataclass(frozen=True)
class SpatialBlendingConfig:
    enabled: bool = True
    method: str = "laplacian_pyramid"
    reference_resolution: int = 768
    overlap_width: int = 32
    pyramid_levels: int = 4

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("spatial_blending.enabled must be a YAML boolean")
        if self.method != "laplacian_pyramid":
            raise ValueError("spatial_blending.method must be laplacian_pyramid")
        for key in ("reference_resolution", "overlap_width"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"spatial_blending.{key} must be a positive integer")
        if type(self.pyramid_levels) is not int or self.pyramid_levels != 4:
            raise ValueError("spatial_blending.pyramid_levels must be 4 (three details and a residual)")


def _gaussian_level(image: torch.Tensor, step: int) -> torch.Tensor:
    """Separable [1, 4, 6, 4, 1] / 16 at the given spacing, with replicated crop edges."""
    radius = 2 * step
    for axis, padding in ((2, (radius, radius, 0, 0)), (1, (0, 0, radius, radius))):
        padded = F.pad(image, padding, mode="replicate")
        size = image.shape[axis]
        filtered = padded.narrow(axis, 0, size) + padded.narrow(axis, 4 * step, size)
        filtered.add_(padded.narrow(axis, step, size), alpha=4)
        filtered.add_(padded.narrow(axis, 3 * step, size), alpha=4)
        image = filtered.add_(image, alpha=6).div_(16)
    return image


@dataclass(frozen=True)
class _Strip:
    region: tuple[slice, slice]
    interior: tuple[slice, slice]  # Excludes the filter halo within region.
    weights: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class BoundaryBlend:
    """Fixed generated-RGB weights for disjoint strips inside the observation."""

    width: int
    strips: tuple[_Strip, ...]

    @classmethod
    def for_plan(cls, plan: SpatialPlan, config: SpatialBlendingConfig) -> BoundaryBlend | None:
        if not config.enabled or plan.observation == plan.canvas:
            return None
        h, w = plan.canvas
        oh, ow = plan.observation
        x, y = plan.position
        axes = ((oh, y > 0, y + oh < h), (ow, x > 0, x + ow < w))
        width = round(config.overlap_width * min(h, w) / config.reference_resolution)
        for size, start, end in axes:
            if sides := int(start) + int(end):
                width = min(width, (size - 1) // sides)  # Keep a real, unblended core.
        if width < 1:
            return None

        def distances(size: int, start: bool, end: bool) -> torch.Tensor:
            pixels = torch.arange(size, dtype=torch.float32)
            distance = pixels if start else torch.full_like(pixels, width)
            return torch.minimum(distance, pixels.flip(0)) if end else distance

        dy, dx = (distances(*axis) for axis in axes)
        # Keep enough real pixels around each strip for all three filters.
        halo = 2 * sum(2**i for i in range(config.pyramid_levels - 1))
        top = width if y > 0 else 0
        bottom = oh - width if y + oh < h else oh
        strips = []
        for y0, y1, x0, x1 in (
            (0, top, 0, ow),
            (bottom, oh, 0, ow),
            (top, bottom, 0, width if x > 0 else 0),
            (top, bottom, ow - width if x + ow < w else ow, ow),
        ):
            if y0 == y1 or x0 == x1:
                continue
            distance = torch.minimum(dy[y0:y1, None], dx[None, x0:x1])
            weights = []
            for level in reversed(range(config.pyramid_levels)):
                band_width = width / (2**level)
                t = (1 - distance / band_width).clamp_(0, 1)
                weights.append(t.square() * (3 - 2 * t))  # Zero slope at both ends.
            row, col = max(0, y0 - halo), max(0, x0 - halo)
            region = (slice(row, y1 + halo), slice(col, x1 + halo))
            interior = (slice(y0 - row, y1 - row), slice(x0 - col, x1 - col))
            strips.append(_Strip(region, interior, tuple(weights)))
        return cls(width, tuple(strips))

    def apply(self, generated: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
        """Reconstruct three Laplacian details and the coarsest Gaussian in FP32."""
        # Linearity gives M*L(O) + (1-M)*L(G) = L(O) + (1-M)*L(G-O).
        # Filtering only the aligned crop difference excludes any canvas padding.
        result = original.float().clone()
        for strip in self.strips:
            region = (slice(None), *strip.region)
            interior = (slice(None), *strip.interior)
            fine = generated[region].float() - original[region].float()
            band = result[region][interior]
            # Undecimated levels keep masks in output pixels even at odd sizes.
            for level, weight in enumerate(strip.weights[:-1]):
                coarse = _gaussian_level(fine, 2**level)
                band.addcmul_(fine[interior] - coarse[interior], weight)
                fine = coarse
            band.addcmul_(fine[interior], strip.weights[-1])
            band.clamp_(0, 1)
            # At the outer endpoint avoid even reconstruction roundoff.
            band.copy_(torch.where(strip.weights[-1] == 1, generated[region][interior], band))
        return result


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


def restore_frame(
    frame: torch.Tensor,
    plan: SpatialPlan,
    observation: torch.Tensor | None = None,
    *,
    blend: BoundaryBlend | None = None,
) -> torch.Tensor:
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
                if top == bottom or left == right or (observation is not None and blend is None and i == j == 1):
                    continue
                part = frame[:, rows[i] : rows[i + 1], cols[j] : cols[j + 1]]
                result[:, top:bottom, left:right] = F.interpolate(
                    part[None], size=(bottom - top, right - left), mode="bilinear", align_corners=False
                )[0]
    if observation is not None:
        crop = result[:, y : y + oh, x : x + ow]
        crop.copy_(observation if blend is None else blend.apply(crop, observation))
    return result
