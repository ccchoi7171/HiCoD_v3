"""Shared text conditioning and generated-token loss for both HiCoD training stages."""

import torch
from ltx_trainer.training_strategies.flexible.conditioning import compute_modality_loss
from torch import Tensor

from hicod.dit import JointInput
from models.ltx import LTXVideo


def sample_noise(shape: tuple[int, ...], generator: torch.Generator) -> Tensor:
    """Give every [B,C,K,H,W] element an independent Gaussian draw."""
    return torch.randn(shape, device=generator.device, dtype=torch.float32, generator=generator)


def training_context(
    model: LTXVideo,
    conditions: dict[str, Tensor],
    *,
    drop_caption: bool,
    empty_prompt: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Use cached text connector inputs or a real encoded empty prompt."""
    if drop_caption:
        return model.encode_text("") if empty_prompt is None else empty_prompt
    return model.connect_text({k: v.unsqueeze(0) for k, v in conditions.items()})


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
