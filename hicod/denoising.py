"""Mixed-noise flow matching and per-frame Euler updates on the same joint token layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from ltx_core.components.diffusion_steps import EulerDiffusionStep
from ltx_core.utils import to_denoised
from torch import Tensor

from hicod.dit import JointInput, prepare_joint_input
from hicod.memory import MemoryInput, ObservationMemoryBank
from models.ltx import LTXVideo

if TYPE_CHECKING:
    from hicod.context import ContextInput


def training_pair(
    model: LTXVideo,
    bank: ObservationMemoryBank,
    gt: Tensor,
    ids: tuple[int, ...],
    sigmas: Tensor,
    noise: Tensor,
    *,
    memory: MemoryInput | None = None,
    observation_context: ContextInput | None = None,
    active_only: bool = False,
    local_time: bool = False,
) -> tuple[JointInput, Tensor]:
    """Mix each active frame at its own sigma and mask the velocity target to generated cells."""
    if (
        gt.ndim != 4
        or gt.shape[0] != bank.latent.shape[0]
        or gt.shape[-2:] != bank.canvas_size
        or not gt.is_floating_point()
    ):
        raise ValueError("Expected floating GT latents on the observation canvas")
    if not active_only and (not ids or any(type(i) is not int or not 0 <= i < bank.num_frames for i in ids)):
        raise ValueError("Invalid active frame indices")
    if not noise.is_floating_point():
        raise ValueError("Expected floating point noise")
    # Packed targets already follow the selected IDs. Never index this short
    # tensor with original video offsets, even for a nonzero start.
    if active_only:
        if gt.shape[1] != len(ids):
            raise ValueError("Packed GT must contain exactly the requested active IDs")
        selected = gt
    else:
        if gt.shape[1] < bank.num_frames:
            raise ValueError("Dense GT does not cover the original observation timeline")
        selected = gt.index_select(1, torch.tensor(ids, device=gt.device))
    clean = selected.unsqueeze(0).to(noise)
    if clean.shape != noise.shape or sigmas.shape != (len(ids),):
        raise ValueError("Expected one noise frame and one sigma per active frame")
    # LTX Flexible flow interpolation and velocity, broadcast over space only.
    levels = sigmas.to(device=noise.device, dtype=torch.float32).view(1, 1, -1, 1, 1)
    active = ((1 - levels) * clean + levels * noise).to(noise.dtype)
    window = prepare_joint_input(
        model,
        bank,
        active,
        ids,
        sigmas,
        memory,
        active_only=active_only,
        local_time=local_time,
        observation_context=observation_context,
    )
    target = model.patchify(noise - clean).to(window.tokens.device)
    return window, target.masked_fill(~window.generation_mask[:, : window.active_count, None], 0)


@torch.no_grad()
def step_active(model: LTXVideo, window: JointInput, velocity: Tensor, next_sigmas: Tensor) -> Tensor:
    """Run official Euler on each moving frame. Return [1,C,K,H,W] in input order."""
    active = window.tokens[:, : window.active_count]
    if velocity.shape != active.shape or next_sigmas.shape != window.sigmas.shape:
        raise ValueError("Expected active-only velocity and one next sigma per frame")
    levels = torch.stack((window.sigmas, next_sigmas.to(window.sigmas)), dim=-1)
    if not ((levels[:, 1] >= 0) & (levels[:, 1] <= levels[:, 0])).all():
        raise ValueError("Next sigma must be between zero and the current sigma")
    stepper = EulerDiffusionStep()
    updated = []
    for (a, b), schedule in zip(window.active_ranges.values(), levels, strict=True):
        x = active[:, a:b]
        if schedule[0] == schedule[1]:
            updated.append(x)
            continue
        denoised = to_denoised(x, velocity[:, a:b], schedule[0])
        proposal = stepper.step(x, denoised, schedule, 0)
        updated.append(torch.where(window.generation_mask[:, a:b, None], proposal, x))
    return model.unpatchify(torch.cat(updated, dim=1), window.canvas_shape)
