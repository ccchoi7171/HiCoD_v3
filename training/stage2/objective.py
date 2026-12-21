"""OACA flow and temporal objectives, plus independent V1 correction utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from training.stage2.matching import AA, AM, EXISTING_TO_NEW, NEW_TO_EXISTING, MatchLabels

_KEYS = {"margin", "max_improvement", "keep_tolerance", "lambda_am", "lambda_aa"}


@dataclass(frozen=True)
class RelationResult:
    loss: Tensor
    stats: dict[str, int | float]


@dataclass(frozen=True)
class CorrectionResult:
    total: Tensor
    am: Tensor
    aa: Tensor
    weighted_am: Tensor
    weighted_aa: Tensor
    stats: dict[str, int | float]


@dataclass(frozen=True)
class LossResult:
    total: Tensor
    fm: Tensor
    am: Tensor
    aa: Tensor
    weighted_am: Tensor
    weighted_aa: Tensor
    stats: dict[str, int | float]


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


def validate_loss(cfg: dict[str, Any]) -> None:
    if not isinstance(cfg, dict) or set(cfg) != _KEYS:
        unknown = sorted(set(cfg) - _KEYS) if isinstance(cfg, dict) else []
        missing = sorted(_KEYS - set(cfg)) if isinstance(cfg, dict) else sorted(_KEYS)
        raise ValueError(f"Invalid correction_loss keys; missing={missing}, unknown={unknown}")
    for key, value in cfg.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"correction_loss.{key} must be finite and nonnegative")
    if cfg["margin"] <= 0 or cfg["max_improvement"] <= 0:
        raise ValueError("correction_loss margin and max_improvement must be positive")


def _zero(after: Tensor) -> Tensor:
    return after.reshape(-1)[:0].sum()


def relation_loss(
    before: Tensor, after: Tensor, confidence: Tensor, valid: Tensor | None, cfg: dict[str, Any]
) -> RelationResult:
    """Apply the stopped-baseline target and normalize each valid block."""
    validate_loss(cfg)
    if before.shape != after.shape or before.ndim != 3 or before.shape[-1] < 2:
        raise ValueError("Expected sparse logits [blocks,pairs,positive+negatives]")
    blocks, pairs, _ = before.shape
    if confidence.shape != (pairs,) or confidence.requires_grad:
        raise ValueError("Expected detached confidence [pairs]")
    if valid is None:
        valid = torch.isfinite(before) & torch.isfinite(after)
    if valid.shape != before.shape or valid.dtype != torch.bool:
        raise ValueError("Expected boolean validity matching sparse scores")
    if not torch.isfinite(confidence).all() or (confidence < 0).any():
        raise ValueError("Confidence must be finite and nonnegative")
    if pairs == 0:
        return RelationResult(_zero(after), {"valid_pairs": 0, "valid_blocks": 0})
    # Padding may carry sentinels. Exclude it before subtracting or squaring,
    # since multiplying an undefined margin by zero still spoils valid rows.
    if (valid & ~(torch.isfinite(before) & torch.isfinite(after))).any():
        raise FloatingPointError("Non-finite score on a valid correspondence")
    before = before.detach().masked_fill(~valid, 0)
    after = after.masked_fill(~valid, 0)
    candidate_valid = valid[..., :1] & valid[..., 1:]
    safe = before[..., 1:].detach().masked_fill(~candidate_valid, -torch.inf)
    hard = safe.argmax(-1, keepdim=True)
    before_negative = before[..., 1:].gather(-1, hard).squeeze(-1)
    after_negative = after[..., 1:].gather(-1, hard).squeeze(-1)
    baseline = (before[..., 0] - before_negative).detach()
    margin_after = after[..., 0] - after_negative
    target = torch.where(
        baseline < cfg["margin"],
        torch.minimum(baseline + cfg["max_improvement"], baseline.new_tensor(cfg["margin"])),
        torch.maximum(baseline - cfg["keep_tolerance"], baseline.new_tensor(cfg["margin"])),
    )
    active = (
        candidate_valid.any(-1)
        & torch.isfinite(baseline)
        & torch.isfinite(margin_after)
        & (confidence.to(after).unsqueeze(0) > 0)
    )
    weights = confidence.to(after).unsqueeze(0).expand(blocks, -1) * active
    penalty = (target - margin_after).clamp_min(0).square()
    denominator = weights.sum(1)
    block_loss = (penalty * weights).sum(1) / denominator.clamp_min(torch.finfo(after.dtype).eps)
    valid_blocks = denominator > 0
    loss = block_loss[valid_blocks].mean() if valid_blocks.any() else _zero(after)
    with torch.no_grad():
        b, a = baseline[active], margin_after[active]
        fixed_ok = (
            candidate_valid[..., 0]
            & torch.isfinite(before[..., 0])
            & torch.isfinite(before[..., 1])
            & torch.isfinite(after[..., 0])
            & torch.isfinite(after[..., 1])
            & (confidence.to(after).unsqueeze(0) > 0)
        )
        fb = (before[..., 0] - before[..., 1])[fixed_ok]
        fa = (after[..., 0] - after[..., 1])[fixed_ok]
        count = int(active.sum())
        stats: dict[str, int | float] = {
            "valid_pairs": count,
            "valid_blocks": int(valid_blocks.sum()),
            "hard_margin_before": float(b.mean()) if count else 0.0,
            "hard_margin_after": float(a.mean()) if count else 0.0,
            "hard_margin_delta": float((a - b).mean()) if count else 0.0,
            "hard_wrong_count": int((b <= 0).sum()),
            "hard_right_count": int((b > 0).sum()),
            "hard_wrong_to_right": float((a[b <= 0] > 0).float().mean()) if (b <= 0).any() else 0.0,
            "hard_right_to_wrong": float((a[b > 0] <= 0).float().mean()) if (b > 0).any() else 0.0,
            "fixed_valid_pairs": int(fixed_ok.sum()),
            "fixed_margin_before": float(fb.mean()) if fb.numel() else 0.0,
            "fixed_margin_after": float(fa.mean()) if fa.numel() else 0.0,
            "fixed_wrong_count": int((fb <= 0).sum()),
            "fixed_right_count": int((fb > 0).sum()),
            "fixed_wrong_to_right": float((fa[fb <= 0] > 0).float().mean()) if (fb <= 0).any() else 0.0,
            "fixed_right_to_wrong": float((fa[fb > 0] <= 0).float().mean()) if (fb > 0).any() else 0.0,
            "unweighted_penalty": float(penalty[active].mean()) if count else 0.0,
            "weighted_penalty": float(loss.detach()),
        }
    return RelationResult(loss, stats)


def _field(aux: Any, name: str) -> Tensor | None:
    return aux.get(name) if isinstance(aux, dict) else getattr(aux, name, None)


def correction_losses(aux: Any, labels: MatchLabels, cfg: dict[str, Any]) -> CorrectionResult:
    validate_loss(cfg)
    before, after, valid = _field(aux, "before"), _field(aux, "after"), _field(aux, "valid")
    if not isinstance(before, Tensor) or not isinstance(after, Tensor):
        raise TypeError("Correction auxiliary output must contain before and after")
    if before.shape[1] != len(labels.pairs) or before.shape[-1] != labels.pairs.shape[-1] - 1:
        raise ValueError("Auxiliary score dimensions do not match labels")
    labels = labels.to(after.device)
    results: dict[int, RelationResult] = {}
    for relation in (AM, AA):
        keep = labels.relation == relation
        relation_valid = valid[:, keep] if isinstance(valid, Tensor) else None
        results[relation] = relation_loss(before[:, keep], after[:, keep], labels.confidence[keep], relation_valid, cfg)
    am, aa = results[AM].loss, results[AA].loss
    weighted_am, weighted_aa = am * cfg["lambda_am"], aa * cfg["lambda_aa"]
    stats: dict[str, int | float] = {}
    for prefix, result in (("am", results[AM]), ("aa", results[AA])):
        stats.update({f"{prefix}_{key}": value for key, value in result.stats.items()})
    with torch.no_grad():
        for name, code in (("existing_to_new", EXISTING_TO_NEW), ("new_to_existing", NEW_TO_EXISTING)):
            subset = labels.directions == code
            stats[f"{name}_pairs"] = int(subset.sum())
            if subset.any() and before.shape[0]:
                mask = torch.ones_like(before[:, subset], dtype=torch.bool) if valid is None else valid[:, subset]
                hard = before[:, subset, 1:].detach().masked_fill(~mask[..., 1:], -torch.inf).argmax(-1, keepdim=True)
                b = before[:, subset, 0] - before[:, subset, 1:].gather(-1, hard).squeeze(-1)
                a = after[:, subset, 0] - after[:, subset, 1:].gather(-1, hard).squeeze(-1)
                ok = mask[..., 0] & mask[..., 1:].any(-1) & torch.isfinite(b) & torch.isfinite(a)
                stats[f"{name}_margin_delta"] = float((a[ok] - b[ok]).mean()) if ok.any() else 0.0
            else:
                stats[f"{name}_margin_delta"] = 0.0
    return CorrectionResult(weighted_am + weighted_aa, am, aa, weighted_am, weighted_aa, stats)


def stage2_loss(fm: Tensor, aux: Any, labels: MatchLabels, cfg: dict[str, Any]) -> LossResult:
    if fm.numel() != 1 or not torch.isfinite(fm):
        raise ValueError("Expected one finite flow-matching loss")
    if aux is None:
        if len(labels.pairs):
            raise ValueError("Nonempty correction labels require auxiliary scores")
        validate_loss(cfg)
        zero = fm * 0.0
        stats = {
            "fm": float(fm.detach()),
            "am_raw": 0.0,
            "aa_raw": 0.0,
            "am_valid_pairs": 0,
            "aa_valid_pairs": 0,
            "am_weighted": 0.0,
            "aa_weighted": 0.0,
            "total": float(fm.detach()),
        }
        return LossResult(fm, fm, zero, zero, zero, zero, stats)
    result = correction_losses(aux, labels, cfg)
    stats = {
        **result.stats,
        "fm": float(fm.detach()),
        "am_raw": float(result.am.detach()),
        "aa_raw": float(result.aa.detach()),
        "am_weighted": float(result.weighted_am.detach()),
        "aa_weighted": float(result.weighted_aa.detach()),
        "total": float((fm + result.total).detach()),
    }
    return LossResult(fm + result.total, fm, result.am, result.aa, result.weighted_am, result.weighted_aa, stats)
