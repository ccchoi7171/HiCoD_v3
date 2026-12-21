"""OACA additions to native LTX video self-attention."""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import sdpa_kernel


def oaca_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    heads: int,
    mask: Tensor | None = None,
    *,
    delta: Tensor,
    native,
    masked,
    context_qk: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """LTX has already normalized and rotated Q/K. Attach context to source values."""
    values = v + delta.to(v.dtype)
    if context_qk is None:
        if mask is None:
            return native(q, k, values, heads)
        return masked(q, k, values, heads, mask)

    # Keep N unchanged. The two dot products occupy disjoint channels with
    # alpha**2 / sqrt(d) = 1 / sqrt(dr). Pad V for equal-width fused SDPA.
    d = q.size(-1) // heads
    dr = context_qk[0].size(-1) // heads
    alpha = (d / dr) ** 0.25

    def split(t: Tensor) -> Tensor:
        return t.unflatten(-1, (heads, -1)).transpose(1, 2)

    qh, kh = (
        torch.cat((split(h), split(r).to(h.dtype) * alpha), dim=-1) for h, r in zip((q, k), context_qk, strict=True)
    )
    if mask is not None and mask.ndim == 3:
        mask = mask.unsqueeze(1)
    # Pinned LTX snapshots SDPA priority when constructing each attention.
    # Keep that order even when other operations changed Torch's defaults.
    priority = getattr(native if mask is None else masked, "_priority", None)
    with sdpa_kernel(priority, set_priority=True) if priority else nullcontext():
        output = F.scaled_dot_product_attention(
            qh,
            kh,
            F.pad(split(values), (0, dr)),
            attn_mask=mask,
            scale=d**-0.5,
        )
    return output[..., :d].transpose(1, 2).flatten(2)
