"""The Stage 1 LTX token reduction and the Stage 2 generated, moving-token reduction."""

from __future__ import annotations

from typing import Any

import torch
from ltx_trainer.training_strategies.flexible.conditioning import compute_modality_loss
from torch import Tensor

from hicod.dit import JointInput
from training.losses.common import OACALossResult, active_validity
from training.losses.factory import resolve_loss
from training.losses.mcd import MCDResult, empty_mcd_stats


def joint_loss(
    window: JointInput,
    velocity: Tensor,
    target: Tensor,
    active_mask: Tensor | None = None,
) -> Tensor:
    """Average generated-token FM error, optionally over selected Active frames.

    A paused frame remains an Attention input.  Excluding it here only prevents
    a teacher-forced FM target from updating a state that inference holds fixed.
    """
    if velocity.shape != target.shape or target.shape != window.tokens[:, : window.active_count].shape:
        raise ValueError("Expected active-only predictions and targets")
    mask = window.generation_mask[:, : window.active_count]
    if active_mask is not None:
        count = len(window.active_ranges)
        if active_mask.dtype != torch.bool or active_mask.shape != (count,):
            raise ValueError("active_mask must be boolean with one value per Active frame")
        cells = window.active_count // count
        mask = mask & active_mask.to(mask.device).repeat_interleave(cells)[None]
    # Flexible clamps its denominator. An empty target is invalid for HiCoD.
    if not mask.any(dim=1).all():
        raise ValueError("Each sample must contain at least one generated active token")
    return compute_modality_loss(velocity.float(), target.float(), mask).mean()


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
    mcd: MCDResult | None = None,
    memory_valid_tokens: int = 0,
    memory_valid_actives: int = 0,
) -> OACALossResult:
    """Apply the native Stage 2 FM reduction and the selected auxiliary objective."""
    settings = resolve_loss(cfg)
    if velocity.shape != target.shape or velocity.shape != window.tokens[:, : window.active_count].shape:
        raise ValueError("Expected active-only velocity and target tensors")
    if mrs is not None and not settings.needs_mrs_projection:
        raise ValueError("An MRS loss requires active FM + MRS supervision")
    if mcd is not None and not settings.uses_mcd:
        raise ValueError("An MCD loss requires active FM + MCD supervision")
    frame_valid, valid = active_validity(window, active_mask) if validity is None else validity
    valid_count = valid.sum()
    has_supervision = bool(valid_count.detach().item())
    if has_supervision:
        # Select before arithmetic. Invalid/padded values may deliberately be NaN.
        prediction = velocity[valid].float()
        label = target[valid].float()
        fm = (prediction - label).square().mean()
    else:
        fm = torch.zeros((), device=velocity.device, dtype=torch.float32)
    context = getattr(window, "observation_context", None)
    has_context = bool(context is not None and context.valid_count)
    auxiliary = mcd.loss if mcd is not None else mrs
    weight = settings.mcd_weight if mcd is not None else settings.mrs_weight
    measures = [fm.detach(), valid_count.detach(), frame_valid.sum().detach()]
    total = fm
    if auxiliary is not None:
        weighted = weight * auxiliary
        total = fm + weighted
        measures.extend((auxiliary.detach(), total.detach(), weighted.detach()))
    values = torch.stack(measures).float().cpu().tolist()
    trainable = has_supervision and total.requires_grad
    mrs_value = values[3] if mrs is not None else None
    mcd_value = values[3] if mcd is not None else (0.0 if settings.mode == "fm_mcd" else None)
    total_value = values[0] if auxiliary is None else values[4]
    stats = {
        "loss_mode": settings.mode,
        "loss_fm": values[0],
        "loss_total": total_value,
        "loss_mrs": mrs_value,
        "loss_mcd": mcd_value,
        "weighted_auxiliary_loss": values[5] if auxiliary is not None else 0.0,
        "fm": values[0],
        "mrs": mrs_value,
        "mrs_valid_tokens": mrs_valid_tokens,
        "total": total_value,
        "valid_tokens": int(values[1]),
        "valid_frames": int(values[2]),
        "valid_memory_tokens": max(memory_valid_tokens, mrs_valid_tokens),
        "valid_memory_actives": memory_valid_actives,
        "has_supervision": int(has_supervision),
        "has_context": int(has_context),
        "trainable": int(trainable),
    }
    if settings.mode == "fm_mcd":
        paired = empty_mcd_stats() if mcd is None else mcd.stats
        stats.update(paired)
        if mcd is None:
            stats.update(
                valid_memory_tokens=memory_valid_tokens,
                valid_memory_actives=memory_valid_actives,
            )
        stats.update(
            mcd_weight=settings.mcd_weight,
            mcd_tau=settings.mcd_tau,
            mcd_residual_scale=settings.mcd_residual_scale,
        )
    return OACALossResult(
        total,
        fm,
        trainable,
        has_supervision,
        has_context,
        stats,
        mrs,
        mcd.loss if mcd is not None else None,
    )
