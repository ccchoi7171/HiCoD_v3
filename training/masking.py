"""Dynamic spatial masks for HiCoD outpainting training."""

from __future__ import annotations

import hashlib
import json
import math
import random
from functools import lru_cache
from typing import Any

import torch

SCALE = 32
DIRECTIONS = (
    "Left",
    "Right",
    "Top",
    "Bottom",
    "Top-Left",
    "Top-Right",
    "Bottom-Left",
    "Bottom-Right",
    "Left-Right",
    "Top-Bottom",
    "All Directions",
)


def _axis_margins(grid: int, before: bool, after: bool, minimum: int) -> list[tuple[int, int]]:
    """Keep at least one observed cell, extending only the selected sides."""
    return [
        (a, b)
        for a in (range(minimum, grid) if before else (0,))
        for b in (range(minimum, grid - a) if after else (0,))
    ]


@lru_cache(maxsize=32)
def _areas(
    grid: int,
    direction: str,
    symmetric: bool | None,
    ratio: tuple[float, float],
    split: tuple[float, float],
    minimum: int = 1,
) -> dict[int, list[tuple[int, int, int, int]]]:
    """Index every feasible combination of left, right, top and bottom margins by generated area."""
    sides = DIRECTIONS[:4] if direction == "All Directions" else direction.split("-")
    horizontal = _axis_margins(grid, "Left" in sides, "Right" in sides, minimum)
    vertical = _axis_margins(grid, "Top" in sides, "Bottom" in sides, minimum)
    grouped: dict[int, list[tuple[int, int, int, int]]] = {}
    cells = grid**2
    for left, right in horizontal:
        dx = left + right
        for top, bottom in vertical:
            dy = top + bottom
            area = cells - (grid - dx) * (grid - dy)
            if not ratio[0] <= area / cells <= ratio[1]:
                continue
            if symmetric is not None and symmetric != (abs(left - right) <= 1 and abs(top - bottom) <= 1):
                continue
            if symmetric is False and any(
                not split[0] <= margin / total <= split[1] for margin, total in ((left, dx), (top, dy)) if total
            ):
                continue
            grouped.setdefault(area, []).append((left, right, top, bottom))
    if not grouped:
        raise ValueError(f"No feasible mask for {direction}, symmetric={symmetric}")
    return grouped


def sample_mask(rng: random.Random, cfg: dict) -> dict[str, Any]:
    """Sample one time-invariant mask. True cells are generated, and boxes are observed xyxy."""
    size = cfg["canvas_size"]
    if type(size) is not int or size <= 0 or size % SCALE:
        raise ValueError(f"Training canvas_size must be a positive multiple of {SCALE} pixels")
    grid = size // SCALE
    probabilities = cfg["probabilities"]
    if (
        probabilities.keys() != set(DIRECTIONS)
        or math.fsum(probabilities.values()) != 1
        or min(probabilities.values()) < 0
    ):
        raise ValueError("Expected 11 nonnegative mask probabilities summing to 1")
    direction = rng.choices(DIRECTIONS, weights=[probabilities[name] for name in DIRECTIONS])[0]
    rules = cfg["all_directions"] if direction == "All Directions" else cfg
    ratio = tuple(rules["generation_ratio"])
    margin_px = rules.get("min_margin_px", SCALE)
    if type(margin_px) is not int or margin_px <= 0 or margin_px % SCALE:
        raise ValueError(f"min_margin_px must be a positive multiple of {SCALE} pixels")
    split = tuple(cfg["asymmetric_split"])
    target = rng.uniform(*ratio)
    symmetric = None
    if direction in ("Left-Right", "Top-Bottom", "All Directions"):
        key = "all" if direction == "All Directions" else "opposite"
        symmetric = rng.random() < cfg["symmetry_probability"][key]

    def axis_target(paired: bool) -> float | None:
        if not paired:
            return None
        return 0.5 if symmetric else rng.uniform(*split)

    tx = axis_target(direction in ("Left-Right", "All Directions"))
    ty = axis_target(direction in ("Top-Bottom", "All Directions"))
    options = _areas(grid, direction, symmetric, ratio, split, margin_px // SCALE)
    area = min(options, key=lambda n: abs(n - target * grid**2))
    placements = options[area]
    if symmetric is not None:
        errors = [
            (abs(left / (left + right) - tx) if tx is not None else 0)
            + (abs(top / (top + bottom) - ty) if ty is not None else 0)
            for left, right, top, bottom in placements
        ]
        best = min(errors)
        placements = [p for p, error in zip(placements, errors, strict=True) if error <= best + 1e-12]
    x, pad_right, y, pad_bottom = rng.choice(placements)
    right, bottom = grid - pad_right, grid - pad_bottom
    box = [x, y, right, bottom]
    actual = (grid**2 - (right - x) * (bottom - y)) / grid**2
    if not ratio[0] <= actual <= ratio[1]:
        raise ValueError("Generated area outside the configured interval")
    mask = torch.ones((grid, grid), dtype=torch.bool)
    mask[y:bottom, x:right] = False
    return {
        "mask_type": direction,
        "symmetric": symmetric,
        "target_split": [tx, ty],
        "target_generation_ratio": target,
        "actual_generation_ratio": actual,
        "canvas_size": [size, size],
        "bbox_format": "xyxy_exclusive",
        "bbox_latent": box,
        "bbox_pixel": [v * SCALE for v in box],
        "generation_mask": mask,
    }


def observation_slot_mask(subset: str, sample_id: str, slot: int, seed: int, config: dict) -> dict[str, Any]:
    """Replay one of three distinct crop boxes for this original."""
    if subset not in ("121f", "longvideos") or type(slot) is not int or slot not in (0, 1, 2):
        raise ValueError("Observation masks require a known subset and a slot in [0,2]")
    seen = set()
    for index in range(slot + 1):
        long_rng = None
        if subset == "longvideos":
            # Long schema-2 masks were seeded with the original VAE encoding identifier.
            namespace = "ltx25-rgb24-observed-crop-bf16-pad8-temporal128-overlap40-valid-v1"
            payload = json.dumps([namespace, seed, sample_id, index], separators=(",", ":")).encode()
            long_rng = random.Random(hashlib.sha256(payload).hexdigest())
        for attempt in range(1024):
            # Short slot n replays the RGB mask for Stage 1 epoch n, repeat zero.
            rng = long_rng or random.Random(f"mask/{seed}/{index}/121f/{sample_id}/0/{attempt}")
            mask = sample_mask(rng, config)
            box = tuple(mask["bbox_latent"])
            if box not in seen:
                seen.add(box)
                break
        else:
            raise ValueError(f"{subset}/{sample_id}: could not produce three distinct mask boxes")
    return mask
