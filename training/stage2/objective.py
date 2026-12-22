"""Masked flow matching and optional Memory Residual Supervision for Stage 2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class OACALossResult:
    total: Tensor
    fm: Tensor
    trainable: bool
    has_supervision: bool
    has_context: bool
    stats: dict[str, int | float | None]
    mrs: Tensor | None = None


def validate_oaca_loss(cfg: dict[str, Any]) -> None:
    if not isinstance(cfg, dict) or cfg.get("type") != "masked_flow_matching" or cfg.keys() - {"type", "mrs_weight"}:
        raise ValueError("Expected Stage 2 loss type=masked_flow_matching with optional mrs_weight")
    weight = cfg.get("mrs_weight", 0.0)
    if type(weight) not in (float, int) or not math.isfinite(weight) or weight < 0:
        raise ValueError("mrs_weight must be a finite, nonnegative number")


def active_validity(window: Any, active_mask: Tensor | None) -> tuple[Tensor, Tensor]:
    """Return FM's valid frames and generated tokens, in native Active order."""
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


def mrs_token_indices(window: Any, fm_valid: Tensor) -> Tensor:
    """Global generated token IDs whose moving owner has actual peripheral observations."""
    # ContextInput.references excludes each owner's own clean crop.
    references = window.observation_context.references
    ranges = window.active_ranges
    cells = window.active_count // len(ranges)
    if (
        tuple(references) != tuple(ranges)
        or fm_valid.shape != (1, window.active_count)
        or any(span != (i * cells, (i + 1) * cells) for i, span in enumerate(ranges.values()))
    ):
        raise ValueError("MRS requires one native canvas per ordered observation-context owner")
    backed = torch.tensor([bool(refs) for refs in references.values()], dtype=torch.bool, device=fm_valid.device)
    valid = fm_valid.reshape(len(ranges), cells) & backed[:, None]
    return valid.reshape(-1).nonzero(as_tuple=True)[0]


def memory_residual_loss(
    projection: torch.nn.Linear,
    delta_u: Tensor,
    owner_token_index: Tensor | None,
    token_indices: Tensor,
    residual_target: Tensor,
    active_count: int,
) -> Tensor:
    """Gather the exact supervised R rows and regress their detached velocity residuals."""
    if delta_u.ndim != 3 or delta_u.size(0) != 1 or not token_indices.numel():
        raise ValueError("MRS needs a nonempty selection of native R tokens")
    if owner_token_index is None:
        if delta_u.size(1) != active_count:
            raise ValueError("Dense MRS queries must cover the complete Active sequence")
        packed_indices = token_indices
    else:
        # OACA.prepare emits increasing absolute Active token IDs when R is sparse.
        if owner_token_index.shape != (delta_u.size(1),) or not owner_token_index.numel():
            raise ValueError("Sparse MRS queries must each have one Active token ID")
        packed_indices = torch.searchsorted(owner_token_index, token_indices).clamp_max(owner_token_index.numel() - 1)
        if not torch.equal(owner_token_index.index_select(0, packed_indices), token_indices):
            raise ValueError("MRS capture is missing a supervised Active token")
    with torch.autocast(delta_u.device.type, enabled=False):
        prediction = projection(delta_u[0].index_select(0, packed_indices).float())
        if prediction.shape != residual_target.shape:
            raise ValueError("MRS projection and detached velocity residual must have identical shapes")
        return (prediction - residual_target).square().mean()


def oaca_loss(
    window: Any,
    velocity: Tensor,
    target: Tensor,
    active_mask: Tensor | None,
    cfg: dict[str, Any],
    *,
    validity: tuple[Tensor, Tensor] | None = None,
    mrs: Tensor | None = None,
    mrs_valid_tokens: int = 0,
) -> OACALossResult:
    """Average FP32 FM error over the existing mask and add any supervised MRS term."""
    validate_oaca_loss(cfg)
    if velocity.shape != target.shape or velocity.shape != window.tokens[:, : window.active_count].shape:
        raise ValueError("Expected active-only velocity and target tensors")
    frame_valid, valid = active_validity(window, active_mask) if validity is None else validity
    valid_count = valid.sum()
    has_supervision = bool(valid_count.detach().item())
    if has_supervision:
        # Select before arithmetic. Invalid/padded values may deliberately be
        # NaN and multiplication by a zero mask would still propagate them.
        prediction = velocity[valid].float()
        label = target[valid].float()
        fm = (prediction - label).square().mean()
    else:
        fm = torch.zeros((), device=velocity.device, dtype=torch.float32)
    context = getattr(window, "observation_context", None)
    has_context = bool(context is not None and context.valid_count)
    total = fm if mrs is None else fm + cfg["mrs_weight"] * mrs
    measures = [fm.detach(), valid_count.detach(), frame_valid.sum().detach()]
    if mrs is not None:
        measures.extend((mrs.detach(), total.detach()))
    values = torch.stack(measures).float().cpu().tolist()
    trainable = has_supervision and total.requires_grad
    stats: dict[str, int | float | None] = {
        "fm": values[0],
        "mrs": None if mrs is None else values[3],
        "mrs_valid_tokens": mrs_valid_tokens,
        "total": values[0] if mrs is None else values[4],
        "valid_tokens": int(values[1]),
        "valid_frames": int(values[2]),
        "has_supervision": int(has_supervision),
        "has_context": int(has_context),
        "trainable": int(trainable),
    }
    return OACALossResult(
        total,
        fm,
        trainable,
        has_supervision,
        has_context,
        stats,
        mrs,
    )
