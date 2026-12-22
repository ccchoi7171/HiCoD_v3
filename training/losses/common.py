"""Active validity and packed supervision shared by Stage 2 training objectives."""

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
    stats: dict[str, str | int | float | None]
    mrs: Tensor | None = None
    mcd: Tensor | None = None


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


def memory_token_mask(window: Any, fm_valid: Tensor) -> Tensor:
    """Generated, moving rows grouped by physical owner, with real peripheral observations."""
    # ContextInput.references excludes each owner's own clean crop.
    references = window.observation_context.references
    ranges = window.active_ranges
    cells = window.active_count // len(ranges)
    if (
        tuple(references) != tuple(ranges)
        or fm_valid.shape != (1, window.active_count)
        or any(span != (i * cells, (i + 1) * cells) for i, span in enumerate(ranges.values()))
    ):
        raise ValueError("Memory supervision requires one native canvas per ordered observation-context owner")
    backed = torch.tensor(
        [bool(refs) for refs in references.values()],
        dtype=torch.bool,
        device=fm_valid.device,
    )
    return fm_valid.reshape(len(ranges), cells) & backed[:, None]


def memory_token_indices(window: Any, fm_valid: Tensor) -> Tensor:
    """Indices of eligible rows in the native sample's flattened Active canvas."""
    return memory_token_mask(window, fm_valid).reshape(-1).nonzero(as_tuple=True)[0]
