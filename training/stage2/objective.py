"""The single masked flow-matching objective used by Stage 2."""

from __future__ import annotations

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
    stats: dict[str, int | float]


def validate_oaca_loss(cfg: dict[str, Any]) -> None:
    if cfg != {"type": "masked_flow_matching"}:
        raise ValueError("Stage 2 loss must be exactly type=masked_flow_matching")


def _active_validity(window: Any, active_mask: Tensor | None) -> tuple[Tensor, Tensor]:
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


def oaca_loss(
    window: Any,
    velocity: Tensor,
    target: Tensor,
    active_mask: Tensor | None,
    cfg: dict[str, Any],
) -> OACALossResult:
    """Average FP32 FM error over generated, moving, positive-sigma tokens."""
    validate_oaca_loss(cfg)
    if velocity.shape != target.shape or velocity.shape != window.tokens[:, : window.active_count].shape:
        raise ValueError("Expected active-only velocity and target tensors")
    frame_valid, valid = _active_validity(window, active_mask)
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
    values = torch.stack((fm.detach(), valid_count.detach(), frame_valid.sum().detach())).float().cpu().tolist()
    stats: dict[str, int | float] = {
        "fm": values[0],
        "total": values[0],
        "valid_tokens": int(values[1]),
        "valid_frames": int(values[2]),
        "has_supervision": int(has_supervision),
        "has_context": int(has_context),
        "trainable": int(has_supervision and fm.requires_grad),
    }
    return OACALossResult(
        fm,
        fm,
        has_supervision and fm.requires_grad,
        has_supervision,
        has_context,
        stats,
    )
