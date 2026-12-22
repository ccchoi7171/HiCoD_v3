"""Shared text conditioning and generated-token loss for both HiCoD training stages."""

import torch
from torch import Tensor

from models.ltx import LTXVideo
from training.losses.flow_matching import joint_loss

__all__ = ["joint_loss", "sample_noise", "training_context"]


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
