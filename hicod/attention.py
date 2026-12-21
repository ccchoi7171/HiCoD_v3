"""Relation-dependent LTX RoPE and one softmax per query, without a dense production mask."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from ltx_core.model.transformer.rope import LTXRopeType, apply_rotary_emb
from torch import Tensor
from torch.nn.attention import sdpa_kernel

if TYPE_CHECKING:
    from hicod.correction import CorrectionRuntime
    from hicod.utility import UtilityRuntime

Span = tuple[int, int]
RoPE = tuple[Tensor, Tensor]


@dataclass(frozen=True)
class JointAttention:
    """One window. Active and memory spans are local to their respective sequences."""

    relative_pe: RoPE
    actual_pe: RoPE
    active_ranges: dict[int, Span]
    memory_ranges: dict[int, Span]
    reference_map: dict[int, tuple[Span, ...]]
    rope_type: LTXRopeType
    backend: str = "sdpa"
    generation_mask: Tensor | None = None
    active_sigmas: Tensor | None = None
    correction: CorrectionRuntime | None = None
    utility: UtilityRuntime | None = None
    group_bias: Tensor | None = None  # [1, active tokens, source groups], shared over heads
    key_groups: Tensor | None = None
    query_chunk: int = 128
    shared_rope: bool = False

    @cached_property
    def rows(self) -> tuple[tuple[Span, tuple[Span, ...]], ...]:
        """Translate memory offsets once. Only the same memory frame can attend to itself."""
        for ranges in (self.active_ranges, self.memory_ranges):
            cursor = 0
            for start, end in ranges.values():
                if start != cursor or start >= end:
                    raise ValueError("Frame spans must partition the sequence in token order")
                cursor = end
        if not self.active_ranges or self.active_ranges.keys() != self.reference_map.keys():
            raise ValueError("Expected one reference list per active frame")
        if self.active_ranges.keys() & self.memory_ranges.keys():
            raise ValueError("An active frame cannot also be a memory frame")
        n = self.active_count
        owners: dict[Span, list[Span]] = {span: [] for span in self.memory_ranges.values()}
        rows = []
        for i, span in self.active_ranges.items():
            refs = self.reference_map[i]
            if len(set(refs)) != len(refs) or any(r not in owners for r in refs):
                raise ValueError("Invalid or duplicate memory reference")
            for r in refs:
                owners[r].append(span)
            rows.append((span, ((0, n), *((n + a, n + b) for a, b in refs))))
        for (a, b), active in owners.items():
            own = (n + a, n + b)
            rows.append((own, (*active, own)))
        return tuple(rows)

    @cached_property
    def active_count(self) -> int:
        return sum(b - a for a, b in self.active_ranges.values())

    @cached_property
    def valid_count(self) -> int:
        return self.active_count + sum(b - a for a, b in self.memory_ranges.values())

    @cached_property
    def dense_mask(self) -> Tensor:
        """Boolean permission matrix for small reference checks only."""
        n = self.valid_count
        mask = torch.zeros((n, n), dtype=torch.bool, device=self.actual_pe[0].device)
        for (start, end), keys in self.rows:
            for a, b in keys:
                mask[start:end, a:b] = True
        return mask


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
    """LTX has already normalized and rotated Q/K. Attach context to the source values."""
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
        output = F.scaled_dot_product_attention(qh, kh, F.pad(split(values), (0, dr)), attn_mask=mask, scale=d**-0.5)
    return output[..., :d].transpose(1, 2).flatten(2)


def _reference(qr: Tensor, kr: Tensor, qa: Tensor, ka: Tensor, v: Tensor, plan: JointAttention) -> Tensor:
    n = plan.active_count
    dtype = torch.float64 if qa.dtype == torch.float64 else torch.float32
    scores = qa.to(dtype) @ ka.to(dtype).transpose(-2, -1)
    scores[..., :n, :n] = qr.to(dtype) @ kr.to(dtype).transpose(-2, -1)
    scores = scores * (qa.shape[-1] ** -0.5)
    if plan.group_bias is not None:
        assert plan.key_groups is not None
        bias = plan.group_bias.index_select(-1, plan.key_groups).unsqueeze(1)
        scores = scores + F.pad(bias, (0, 0, 0, plan.valid_count - n))
    weights = scores.masked_fill(~plan.dense_mask, -torch.inf).softmax(-1)
    return (weights @ v.to(dtype)).to(v.dtype)


@torch.no_grad()
def _sample_mass(q, k, start, groups, scale, plan):
    """Profile one generated query in each owner row without materializing full attention."""
    runtime = plan.utility
    valid = runtime.layout.valid[0, start : start + q.size(2)].any(-1)
    index = valid.long().argmax()
    logits = (q[:, :, index : index + 1].float() @ k.float().transpose(-2, -1)) * scale
    before = logits.softmax(-1).mean((0, 1, 2))
    adjusted = logits + plan.group_bias[0, start + index].index_select(0, groups)
    after = adjusted.softmax(-1).mean((0, 1, 2))
    if valid.any():

        def grouped(weight):
            return weight.new_zeros(len(runtime.layout.ids)).scatter_add_(0, groups, weight).tolist()

        runtime.mass[str(int(start + index))] = {
            "before": grouped(before),
            "after": grouped(after),
        }


def _biased_sdpa(q, k, v, start, keys, scale, plan):
    # Head-shared additive mask, built only for this owner's legal keys and query chunk.
    # Align row strides to 8 for memory-efficient CUDA SDPA. Preserve the original scale.
    groups = torch.cat([plan.key_groups[a:b] for a, b in keys])
    if plan.utility is not None and plan.utility.profile and plan.utility.mass is not None:
        _sample_mass(q, k, start, groups, scale, plan)
    if q.is_cuda and plan.group_bias.requires_grad and not (q.requires_grad or k.requires_grad or v.requires_grad):
        # CUDA efficient SDPA in torch 2.11 omits backward log-sum-exp storage
        # when only the mask needs grad. A local leaf requests that storage for
        # frozen-model probes without making any parameter trainable.
        q = q.detach().requires_grad_()
    pieces = []
    for lo in range(0, q.size(2), plan.query_chunk):
        hi = min(lo + plan.query_chunk, q.size(2))
        mask = plan.group_bias[:, start + lo : start + hi].index_select(-1, groups).unsqueeze(1)
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            mask = mask.to(q.dtype)
        padding = -mask.size(-1) % 8
        if padding:
            mask = F.pad(mask, (0, padding))[..., : groups.numel()]
        pieces.append(F.scaled_dot_product_attention(q[:, :, lo:hi], k, v, attn_mask=mask, scale=scale))
    return torch.cat(pieces, dim=2)


def _sdpa(qr: Tensor, kr: Tensor, qa: Tensor, ka: Tensor, v: Tensor, plan: JointAttention) -> Tensor:
    """Gather only legal keys. For active rows, dot [Qr,Qa] with [Kr,0] or [0,Ka].

    Zero-extending V keeps flash-compatible equal head widths. Scaling still
    uses the original head width. Each row makes a single differentiable SDPA
    call including all of its keys, so no external LSE gradients are needed.
    """
    n = plan.active_count
    width = qa.shape[-1]
    scale = width**-0.5
    if n == plan.valid_count:
        return F.scaled_dot_product_attention(qr, kr, v, scale=scale)

    active_keys = None if plan.shared_rope else F.pad(kr, (0, width))
    outputs = []
    for (start, end), keys in plan.rows:
        if plan.shared_rope or start >= n:
            # In v3 every legal edge uses the same rotation. No doubled head width.
            q = qa[:, :, start:end]
            k = torch.cat([ka[:, :, a:b] for a, b in keys], dim=2)
            values = torch.cat([v[:, :, a:b] for a, b in keys], dim=2)
            if start < n and plan.group_bias is not None:
                out = _biased_sdpa(q, k, values, start, keys, scale, plan)
            else:
                out = F.scaled_dot_product_attention(q, k, values, scale=scale)
        else:
            assert active_keys is not None
            if len(keys) == 1:
                out = F.scaled_dot_product_attention(qr[:, :, start:end], kr, v[:, :, :n], scale=scale)
            else:
                q = torch.cat((qr[:, :, start:end], qa[:, :, start:end]), dim=-1)
                memory_keys = torch.cat([ka[:, :, a:b] for a, b in keys[1:]], dim=2)
                k = torch.cat((active_keys, F.pad(memory_keys, (width, 0))), dim=2)
                values = torch.cat([v[:, :, a:b] for a, b in keys], dim=2)
                padded = F.pad(values, (0, width))
                if plan.group_bias is None:
                    out = F.scaled_dot_product_attention(q, k, padded, scale=scale)[..., :width]
                else:
                    out = _biased_sdpa(q, k, padded, start, keys, scale, plan)[..., :width]
        outputs.append(out)
    return torch.cat(outputs, dim=2)


def joint_attention(q: Tensor, k: Tensor, v: Tensor, heads: int, plan: JointAttention) -> Tensor:
    """LTX masked backend after QK normalization, before head gates and output projection.

    Inputs [B,T,H*D] may have a common, right-padded suffix. Never evaluate
    padded queries or include them as keys. Heterogeneous windows run separately.
    """
    n, total = plan.active_count, plan.valid_count
    if total > q.shape[1] or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("QKV sequences do not match the window")
    if plan.backend not in ("sdpa", "reference"):
        raise ValueError("Expected sdpa or reference attention")

    if plan.utility is not None:
        runtime = plan.utility
        bias = runtime.apply(q[:, :total], k[:, :total], v[:, :total])
        if runtime.profile and runtime.mass is None:
            runtime.mass = {}
        elif runtime.profile:
            # Checkpoint replay does not collect a second set of statistics.
            plan = replace(plan, utility=None)
        # A disabled revision must use precisely the original attention kernel.
        # A zero-valued joint bias still carries supervision at initialization.
        if runtime.override is not None or runtime.mode != "revision" or runtime.cfg["beta"] != 0:
            plan = replace(
                plan,
                group_bias=bias,
                key_groups=runtime.layout.key_groups,
                query_chunk=runtime.cfg["query_chunk"],
            )
    if plan.group_bias is not None and (
        plan.key_groups is None
        or plan.key_groups.shape != (total,)
        or plan.group_bias.shape[:2] != (q.size(0), n)
        or plan.query_chunk < 1
    ):
        raise ValueError("Group bias does not match the packed attention plan")

    def split(x: Tensor) -> Tensor:
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)

    qa, ka = (split(apply_rotary_emb(x[:, :total], plan.actual_pe, plan.rope_type)) for x in (q, k))
    if plan.shared_rope:
        qr, kr = qa[:, :, :n], ka[:, :, :n]
    else:
        qr, kr = (split(apply_rotary_emb(x[:, :n], plan.relative_pe, plan.rope_type)) for x in (q, k))
    attend = _sdpa if plan.backend == "sdpa" else _reference
    result = attend(qr, kr, qa, ka, split(v[:, :total]), plan).transpose(1, 2).flatten(2)
    return F.pad(result, (0, 0, 0, q.shape[1] - total)) if total < q.shape[1] else result
