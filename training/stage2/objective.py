"""OACA flow and temporal objectives."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class OACALossResult:
    """One Stage 2 OACA objective and its unweighted monitoring terms."""

    total: Tensor
    fm: Tensor
    weighted_fm: Tensor
    relation: Tensor
    trainable: bool
    stats: dict[str, int | float]


_OACA_KEYS = {"boundary_extra", "boundary_width", "temporal_weight"}


def validate_oaca_loss(cfg: dict[str, Any]) -> None:
    """Reject ambiguous or non-finite OACA loss settings before model loading."""
    if not isinstance(cfg, dict) or set(cfg) != _OACA_KEYS:
        keys = set(cfg) if isinstance(cfg, dict) else set()
        raise ValueError(
            f"Invalid OACA loss keys; missing={sorted(_OACA_KEYS - keys)}, unknown={sorted(keys - _OACA_KEYS)}"
        )
    for key in ("boundary_extra", "temporal_weight"):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"loss.{key} must be finite and nonnegative")
    width = cfg["boundary_width"]
    if type(width) is not int or width < 0:
        raise ValueError("loss.boundary_width must be a nonnegative integer")


def _active_validity(window: Any, active_mask: Tensor | None) -> tuple[Tensor, Tensor]:
    """Return per-frame and per-token learning validity without changing attention inputs."""
    count = len(window.active_ranges)
    if count < 1 or window.active_count % count:
        raise ValueError("Active ranges must evenly partition the active tokens")
    frame_valid = window.sigmas > 0
    if active_mask is not None:
        if active_mask.dtype != torch.bool or active_mask.shape != (count,):
            raise ValueError("active_mask must be boolean with one value per Active frame")
        frame_valid = frame_valid & active_mask.to(frame_valid.device)
    cells = window.active_count // count
    generated = window.generation_mask[:, : window.active_count]
    return frame_valid, generated & frame_valid.repeat_interleave(cells)[None]


def _boundary_mask(window: Any, valid: Tensor, width: int) -> Tensor:
    """Select generated cells touching the observed crop on the latent grid."""
    if width == 0:
        return torch.zeros_like(valid)
    count = len(window.active_ranges)
    height, width_cells = map(int, window.canvas_shape[-2:])
    cells = height * width_cells
    if window.active_count != count * cells:
        raise ValueError("OACA boundary weighting requires one token per latent spatial cell")
    generated = window.generation_mask[:, : window.active_count].reshape(-1, 1, height, width_cells)
    observed = (~generated).float()
    neighborhood = torch.nn.functional.max_pool2d(observed, 2 * width + 1, stride=1, padding=width).bool()
    boundary = (generated & neighborhood).reshape(1, window.active_count)
    return boundary & valid


def _weighted_mse(error: Tensor, weights: Tensor) -> Tensor:
    """Reduce a precomputed per-token MSE with FP32 weights."""
    weights = weights.float()
    denominator = weights.sum()
    return (error * weights).sum() / denominator.clamp_min(1)


def _temporal_relation(
    window: Any,
    velocity: Tensor,
    target: Tensor,
    frame_valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Vectorized clean-latent relation over neighboring valid Active frames."""
    batch, _, channels = velocity.shape
    count = len(window.active_ranges)
    cells = window.active_count // count
    active = window.tokens[:, : window.active_count].float().reshape(batch, count, cells, channels)
    predicted = velocity.float().reshape(batch, count, cells, channels)
    truth = target.float().reshape(batch, count, cells, channels)
    sigmas = window.sigmas.float().reshape(1, count, 1, 1)
    clean_prediction = active - sigmas * predicted
    clean_target = active - sigmas * truth
    generated = window.generation_mask[:, : window.active_count].expand(batch, -1).reshape(batch, count, cells)

    # Skip waiting frames while retaining each pair's original time gap.
    indices = frame_valid.nonzero(as_tuple=True)[0]
    left, right = indices[:-1], indices[1:]
    pair_valid = generated[:, left] & generated[:, right]
    pair_error = (
        ((clean_prediction[:, right] - clean_prediction[:, left]) - (clean_target[:, right] - clean_target[:, left]))
        .square()
        .mean(-1)
    )
    cell_counts = pair_valid.sum(-1)
    pair_means = (pair_error * pair_valid).sum(-1) / cell_counts.clamp_min(1)

    ids = torch.tensor(tuple(window.active_ranges), device=velocity.device, dtype=torch.float32)
    gaps = (ids[right] - ids[left]).clamp_min(1)
    valid_pairs = cell_counts > 0
    weights = valid_pairs.float() / gaps[None]
    relation = (pair_means * weights).sum() / weights.sum().clamp_min(torch.finfo(torch.float32).eps)

    pair_count = valid_pairs.sum()
    valid_cells = cell_counts.sum()
    expanded_gaps = gaps[None].expand_as(cell_counts)
    gap_sum = (expanded_gaps * valid_pairs).sum()
    gap_mean = gap_sum / pair_count.clamp_min(1)
    infinity = expanded_gaps.new_full((), torch.inf)
    gap_min = torch.where(
        pair_count > 0,
        torch.cat((expanded_gaps.masked_fill(~valid_pairs, torch.inf).flatten(), infinity[None])).amin(),
        expanded_gaps.new_zeros(()),
    )
    gap_max = torch.where(
        pair_count > 0,
        torch.cat((expanded_gaps.masked_fill(~valid_pairs, 0).flatten(), expanded_gaps.new_zeros(1))).amax(),
        expanded_gaps.new_zeros(()),
    )
    return relation, pair_count, valid_cells, gap_min, gap_max, gap_mean


def oaca_loss(
    window: Any,
    velocity: Tensor,
    target: Tensor,
    active_mask: Tensor | None,
    cfg: dict[str, Any],
) -> OACALossResult:
    """Compute boundary-weighted FM plus clean-latent temporal consistency.

    Waiting and sigma-zero frames remain in joint attention while being removed
    only from this objective. A draw with no valid target returns a graph zero
    and explicitly reports that it must not advance accumulation or optimizer state.
    """
    validate_oaca_loss(cfg)
    if velocity.shape != target.shape or velocity.shape != window.tokens[:, : window.active_count].shape:
        raise ValueError("Expected active-only velocity and target tensors")
    frame_valid, valid = _active_validity(window, active_mask)
    boundary = _boundary_mask(window, valid, cfg["boundary_width"])
    error = (velocity.float() - target.float()).square().mean(-1)
    valid_weights = valid.float()
    fm = _weighted_mse(error, valid_weights)
    boundary_weights = valid_weights + boundary.float() * float(cfg["boundary_extra"])
    weighted_fm = _weighted_mse(error, boundary_weights)
    relation, valid_pairs, relation_cells, gap_min, gap_max, gap_mean = _temporal_relation(
        window, velocity, target, frame_valid
    )
    total = weighted_fm + relation * float(cfg["temporal_weight"])
    values = (
        torch.stack(
            (
                fm,
                weighted_fm,
                relation,
                total,
                valid.sum(),
                boundary.sum(),
                frame_valid.sum(),
                valid_pairs,
                relation_cells,
                gap_min,
                gap_max,
                gap_mean,
            )
        )
        .detach()
        .float()
        .cpu()
        .tolist()
    )
    has_context = bool(
        getattr(window, "observation_context", None) is not None and window.observation_context.valid_count
    )
    trainable = bool(values[4]) and has_context
    stats: dict[str, int | float] = {
        "fm_unweighted": values[0],
        "fm_boundary_weighted": values[1],
        "temporal_relation": values[2],
        "total": values[3],
        "valid_tokens": int(values[4]),
        "boundary_tokens": int(values[5]),
        "valid_frames": int(values[6]),
        "valid_pairs": int(values[7]),
        "relation_tokens": int(values[8]),
        "temporal_gap_min": values[9],
        "temporal_gap_max": values[10],
        "temporal_gap_mean": values[11],
        "trainable": int(trainable),
    }
    return OACALossResult(total, fm, weighted_fm, relation, trainable, stats)
