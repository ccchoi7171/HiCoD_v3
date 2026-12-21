"""Per-Active observation context and its shared space-time encoder."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from hicod.memory import ObservationMemoryBank, select_memory

if TYPE_CHECKING:
    from hicod.oaca import OACAConfig


@dataclass(frozen=True, eq=False)
class ContextInput:
    """Immutable observation ownership for one chronological Active window.

    ``references`` contains every window Active in order. Values never include
    their center because the encoder adds that observation exactly once.
    """

    bank: ObservationMemoryBank
    references: Mapping[int, tuple[int, ...]]

    def __post_init__(self) -> None:
        owners = tuple(self.references)
        if owners != tuple(sorted(set(owners))):
            raise ValueError("Context owners must be unique and chronological")
        available = self.bank.id_to_offset
        for owner, frames in self.references.items():
            if owner not in available:
                raise ValueError("Context center was not encoded into the observation bank")
            if (
                tuple(sorted(set(frames))) != frames
                or owner in frames
                or any(frame not in available for frame in frames)
            ):
                raise ValueError("Context references must be encoded, unique and exclude their center")
        object.__setattr__(self, "references", MappingProxyType(dict(self.references)))

    @property
    def valid_count(self) -> int:
        return sum(bool(frames) for frames in self.references.values())


def build_context(
    bank: ObservationMemoryBank,
    global_ids: tuple[int, ...] | list[int],
    window_ids: tuple[int, ...] | list[int],
) -> ContextInput | None:
    """Apply the common nearest-Active ownership rule without spatial pooling."""
    references = select_memory(global_ids, window_ids, num_frames=bank.num_frames)
    if not any(references.values()):
        return None
    return ContextInput(bank, references)


class _FocalBlock(nn.Module):
    """Attend over full time in a local window plus one pooled token per time."""

    def __init__(self, dim: int, heads: int, spatial_window: tuple[int, int]):
        super().__init__()
        self.heads = heads
        self.window = spatial_window
        self.norm1 = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.projection = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, features: Tensor) -> Tensor:
        # Each call owns one Active. No batch dimension is shared across videos
        # or Active contexts, so attention cannot cross those boundaries.
        if features.ndim != 5 or features.shape[0] != 1:
            raise ValueError("Expected one context feature map [1,T,H,W,C]")
        residual = features
        values = self.norm1(features)
        _, frames, height, width, dim = values.shape
        window_h, window_w = self.window
        padded_h = (height + window_h - 1) // window_h * window_h
        padded_w = (width + window_w - 1) // window_w * window_w
        padded = F.pad(values, (0, 0, 0, padded_w - width, 0, padded_h - height))
        valid = values.new_ones((1, frames, height, width, 1))
        valid = F.pad(valid, (0, 0, 0, padded_w - width, 0, padded_h - height))

        rows, columns = padded_h // window_h, padded_w // window_w
        local = (
            padded.view(1, frames, rows, window_h, columns, window_w, dim)
            .permute(0, 2, 4, 1, 3, 5, 6)
            .reshape(rows * columns, frames * window_h * window_w, dim)
        )
        local_valid = (
            valid.view(1, frames, rows, window_h, columns, window_w, 1)
            .permute(0, 2, 4, 1, 3, 5, 6)
            .reshape(rows * columns, frames * window_h * window_w)
            .bool()
        )
        # A per-time global summary lets a local query see wider spatial
        # context. Normalization uses only real, non-padding cells.
        pooled = (padded * valid).sum((2, 3)) / valid.sum((2, 3)).clamp_min(1)
        pooled = pooled.expand(rows * columns, -1, -1)
        keys = torch.cat((local, pooled), dim=1)
        key_valid = torch.cat(
            (
                local_valid,
                torch.ones((rows * columns, frames), dtype=torch.bool, device=values.device),
            ),
            dim=1,
        )

        def heads(tensor: Tensor) -> Tensor:
            return tensor.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        query = heads(self.query(local))
        key = heads(self.key(keys))
        value = heads(self.value(keys))
        # Mask only keys. Padded queries are discarded after reconstruction.
        bias = torch.zeros(
            (rows * columns, 1, 1, keys.shape[1]),
            dtype=query.dtype,
            device=query.device,
        ).masked_fill_(~key_valid[:, None, None], -torch.inf)
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=bias)
        attended = self.projection(attended.transpose(1, 2).flatten(2))
        attended = attended.masked_fill(~local_valid[..., None], 0)
        attended = (
            attended.view(1, rows, columns, frames, window_h, window_w, dim)
            .permute(0, 3, 1, 4, 2, 5, 6)
            .reshape(1, frames, padded_h, padded_w, dim)[:, :, :height, :width]
        )
        features = residual + attended
        return features + self.ffn(self.norm2(features))


class ContextEncoder(nn.Module):
    """Shared Temporal Focal Transformer for full-resolution crop latents."""

    def __init__(self, channels: int, config: OACAConfig):
        super().__init__()
        if type(channels) is not int or channels < 1:
            raise ValueError("Expected a positive observation channel count")
        dim = config.encoder_dim
        self.input = nn.Linear(channels, dim)
        self.position = nn.Sequential(nn.Linear(3, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(
            _FocalBlock(dim, config.encoder_heads, config.spatial_window) for _ in range(config.encoder_layers)
        )
        self.output_norm = nn.LayerNorm(dim)
        self.gradient_checkpointing = False

    @staticmethod
    def _time_center(frame: int, bank: ObservationMemoryBank) -> float:
        """Center of the LTX causal time interval in seconds."""
        stride = bank.scale_factors.time
        start = max(0, frame * stride + 1 - stride)
        stop = max(0, (frame + 1) * stride + 1 - stride)
        return (start + stop) / (2 * bank.fps)

    def _encode(self, source: ContextInput, owner: int, references: tuple[int, ...]) -> Tensor:
        bank = source.bank
        ids = tuple(sorted((*references, owner)))
        # ContextInput validation guarantees all selected frames exist.
        frames = torch.stack([bank.frame(frame) for frame in ids]).to(self.input.weight.device)
        # [T,C,H,W] -> [1,T,H,W,C]
        frames = frames.permute(0, 2, 3, 1).unsqueeze(0)
        _, count, height, width, _ = frames.shape
        y1, x1, _, _ = bank.box
        canvas_h, canvas_w = bank.canvas_size
        y = (torch.arange(height, device=frames.device, dtype=frames.dtype) + y1 + 0.5) / canvas_h
        x = (torch.arange(width, device=frames.device, dtype=frames.dtype) + x1 + 0.5) / canvas_w
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        center = self._time_center(owner, bank)
        delta = frames.new_tensor([self._time_center(frame, bank) - center for frame in ids])
        coordinates = torch.stack(
            (
                delta[:, None, None].expand(count, height, width),
                yy[None].expand(count, -1, -1),
                xx[None].expand(count, -1, -1),
            ),
            dim=-1,
        ).unsqueeze(0)
        encoded = self.input(frames) + self.position(coordinates)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                encoded = checkpoint(block, encoded, use_reentrant=False, preserve_rng_state=True)
            else:
                encoded = block(encoded)
        return self.output_norm(encoded).reshape(1, count * height * width, -1)

    def forward(self, source: ContextInput) -> tuple[Tensor | None, ...]:
        if not isinstance(source, ContextInput):
            raise TypeError("Expected an OACA ContextInput")
        return tuple(
            None if not references else self._encode(source, owner, references)
            for owner, references in source.references.items()
        )
