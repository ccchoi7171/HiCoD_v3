"""Observation-anchored readout for the video stream of a frozen LTX DiT."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if TYPE_CHECKING:
    from hicod.context import ContextInput
    from hicod.dit import JointInput


@dataclass(frozen=True)
class OACAConfig:
    mode: str = "v_only"
    encoder_dim: int = 256
    encoder_heads: int = 8
    encoder_layers: int = 4
    spatial_window: tuple[int, int] = (4, 4)
    readout_dim: int = 256
    context_head_dim: int = 16

    def __post_init__(self) -> None:
        if self.mode not in ("v_only", "qkv"):
            raise ValueError("OACA mode must be v_only or qkv")
        if not isinstance(self.spatial_window, (tuple, list)) or len(self.spatial_window) != 2:
            raise ValueError("OACA spatial_window must contain two positive dimensions")
        object.__setattr__(self, "spatial_window", tuple(self.spatial_window))
        dims = (self.encoder_dim, self.encoder_heads, self.encoder_layers, self.readout_dim, self.context_head_dim)
        if any(type(v) is not int or v < 1 for v in (*dims, *self.spatial_window)):
            raise ValueError("Expected positive integer OACA dimensions")
        if self.encoder_dim % self.encoder_heads or self.readout_dim % self.encoder_heads:
            raise ValueError("OACA encoder_dim and readout_dim must be divisible by encoder_heads")

    @classmethod
    def from_dict(cls, cfg: dict) -> OACAConfig:
        if not isinstance(cfg, dict) or set(cfg) - {field.name for field in fields(cls)}:
            raise ValueError("Invalid OACA configuration keys")
        return cls(**cfg)

    def to_dict(self) -> dict:
        return {**asdict(self), "spatial_window": list(self.spatial_window)}


Encoded = tuple[Tensor | None, ...]


class ContextCache:
    """Bounded inference-only window cache. Observation banks are immutable per video."""

    def __init__(self, max_bytes: int = 512 * 1024**2):
        self.max_bytes = max_bytes
        self._entries: OrderedDict[tuple, tuple[Encoded, int]] = OrderedDict()
        self._bytes = 0

    def clear(self) -> None:
        self._entries.clear()
        self._bytes = 0

    def encode(self, encoder: nn.Module, source: ContextInput, dtype: torch.dtype) -> Encoded:
        if torch.is_grad_enabled() or encoder.training:
            return encoder(source)
        bank = source.bank
        # Keep the actual bank and encoder as identity keys. This also prevents
        # a recycled tensor address from hitting a previous video's entry.
        version = None if bank.latent.is_inference() else bank.latent._version
        parameters = tuple(encoder.parameters())
        revisions = tuple(None if p.is_inference() else p._version for p in parameters)
        key = (encoder, revisions, parameters[0].device, dtype, bank, version, tuple(source.references.items()))
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key][0]
        encoded = encoder(source)
        size = sum(t.numel() * t.element_size() for t in encoded if t is not None)
        if size <= self.max_bytes:
            while self._entries and self._bytes + size > self.max_bytes:
                self._bytes -= self._entries.popitem(last=False)[1][1]
            self._entries[key] = encoded, size
            self._bytes += size
        return encoded


@dataclass(frozen=True)
class Anchors:
    """One row per Active. Missing contexts have no local keys or values."""

    encoded: Encoded
    observed: Tensor
    positions: Tensor

    @classmethod
    def build(cls, window: JointInput, encoded: Encoded) -> Anchors:
        _, _, frames, h, w = window.canvas_shape
        if len(encoded) != frames:
            raise ValueError("Expected exactly one local context per Active")
        # HiCoD's generation mask is the complement of the observed indicator.
        visible = ~window.generation_mask
        clean = window.tokens.masked_fill(~visible[..., None], 0)
        y, x = torch.meshgrid(
            (torch.arange(h, device=clean.device) + 0.5) / h,
            (torch.arange(w, device=clean.device) + 0.5) / w,
            indexing="ij",
        )
        xy = torch.stack((y, x), -1).reshape(1, h * w, 2).repeat(1, frames, 1)
        return cls(encoded, clean, torch.cat((xy, visible[..., None]), -1))


class LocalReadout(nn.Module):
    """Every canvas query reads the complete space-time bank of its own Active."""

    def __init__(self, hidden: int, channels: int, config: OACAConfig):
        super().__init__()
        dim = config.readout_dim
        self.heads = config.encoder_heads
        self.hidden = nn.Linear(hidden, dim, bias=False)
        self.observation = nn.Linear(channels, dim, bias=False)
        self.position = nn.Linear(3, dim)
        self.key = nn.Linear(config.encoder_dim, dim, bias=False)
        self.value = nn.Linear(config.encoder_dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, hidden: Tensor, anchors: Anchors) -> Tensor:
        q = self.hidden(hidden) + self.observation(anchors.observed) + self.position(anchors.positions)
        rows = []
        for query, context in zip(q.chunk(len(anchors.encoded), dim=1), anchors.encoded, strict=True):
            if context is None:
                rows.append(torch.zeros_like(query))
                continue
            qh, kh, vh = (
                t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
                for t in (query, self.key(context), self.value(context))
            )
            rows.append(F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2).flatten(2))
        # No output bias. A missing row must remain exactly zero after projection.
        return self.out(torch.cat(rows, dim=1))


@torch.no_grad()
def _score_rms(q: Tensor, k: Tensor, heads: int) -> Tensor:
    """Frobenius norm of the context scores via two small d_r by d_r Gram matrices."""

    def gram(t: Tensor) -> Tensor:
        x = t.unflatten(-1, (heads, -1)).transpose(1, 2).float()
        return x.transpose(-1, -2) @ x

    mean_square = (gram(q) * gram(k)).sum((-1, -2)).mean()
    return (mean_square.clamp_min(0) / (q.size(1) ** 2 * (q.size(-1) // heads))).sqrt()


class OACABlock(nn.Module):
    def __init__(self, attention: nn.Module, channels: int, config: OACAConfig):
        super().__init__()
        self.readout = LocalReadout(attention.to_q.in_features, channels, config)
        self.value = nn.Linear(config.readout_dim, attention.to_v.out_features, bias=False)
        nn.init.zeros_(self.value.weight)
        self.heads = attention.heads
        self.mode = config.mode
        if self.mode == "qkv":
            width = self.heads * config.context_head_dim
            self.query = nn.Linear(config.readout_dim, width, bias=False)
            self.key = nn.Linear(config.readout_dim, width, bias=False)
            # A nonzero query is needed for the first backward to reach W_KR.
            nn.init.zeros_(self.key.weight)

    def forward(
        self, hidden: Tensor, anchors: Anchors, stats: dict | None = None
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        with torch.autocast(hidden.device.type, dtype=torch.bfloat16, enabled=hidden.dtype == torch.bfloat16):
            readout = self.readout(hidden, anchors)
            delta = self.value(readout)
            score = (self.query(readout), self.key(readout)) if self.mode == "qkv" else None
        if stats is not None:
            stats["delta_v_rms"] = torch.linalg.vector_norm(delta.detach(), dtype=torch.float32) / delta.numel() ** 0.5
            if score is not None:
                stats["context_score_rms"] = _score_rms(*score, self.heads)
        return delta, score


class OACA(nn.Module):
    """One shared encoder and independent readout and projection parameters per video block."""

    def __init__(self, base: nn.Module, config: OACAConfig):
        super().__init__()
        from hicod.context import ContextEncoder

        channels = base.patchify_proj.in_features
        self.config = config
        self.encoder = ContextEncoder(channels, config)
        self.blocks = nn.ModuleList(OACABlock(b.attn1, channels, config) for b in base.transformer_blocks)

    def anchors(self, window: JointInput, dtype: torch.dtype, cache: ContextCache | None) -> Anchors:
        source = window.observation_context
        if source is None or not source.valid_count:
            raise ValueError("Empty context should use native Active attention")
        with torch.autocast(window.tokens.device.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            encoded = self.encoder(source) if cache is None else cache.encode(self.encoder, source, dtype)
        return Anchors.build(window, encoded)


def install_oaca(base: nn.Module, config: dict) -> OACA:
    """Install FP32 trainable weights without changing LTX's state or its forward handlers."""
    if hasattr(base, "hicod_oaca"):
        raise ValueError("OACA is already installed on this video model")
    module = OACA(base, OACAConfig.from_dict(config)).to(device=base.patchify_proj.weight.device)
    base.hicod_oaca = module
    return module
