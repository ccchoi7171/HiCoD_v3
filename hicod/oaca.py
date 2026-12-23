"""Shared-weight observation reads and cooperative attention inside an LTX video block."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field, fields, replace
from itertools import groupby
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from ltx_core.model.transformer.rope import apply_rotary_emb
from ltx_core.model.transformer.transformer_args import (
    TransformerArgs,
    apply_keyframes_absolute_embedding,
)
from ltx_core.utils import rms_norm
from torch import Tensor, nn

from hicod.attention import oaca_attention
from hicod.context import pack_memory
from hicod.memory import MEMORY_REFERENCE_POLICIES

if TYPE_CHECKING:
    from hicod.dit import JointInput


def _fixed_pool(policy: str) -> list[dict]:
    tail = ((16, 4), (None, 8)) if policy == "next_active" else ((None, 4),)
    return [{"max_distance": limit, "kernel": kernel} for limit, kernel in ((1, 1), (4, 2), *tail)]


def _default_pool(policy: str) -> list[dict]:
    if policy == "next_active":
        return [{"max_distance": None, "kernel": "dyadic"}]
    return _fixed_pool(policy)


@dataclass(frozen=True)
class OACAConfig:
    mode: str = "v_only"
    memory_query_blocks: int | str = "all"
    context_head_dim: int = 16
    spatial_pool: list[dict] = field(default_factory=lambda: _default_pool("midpoint"))
    value_gate_init: float = 0.0
    context_lora: dict = field(default_factory=lambda: {"rank": 128, "alpha": 128, "dropout": 0.0})
    reference_policy: str = "midpoint"

    def __post_init__(self) -> None:
        if self.mode not in ("v_only", "qkv"):
            raise ValueError("OACA mode must be v_only or qkv")
        if self.reference_policy not in MEMORY_REFERENCE_POLICIES:
            raise ValueError(f"Unknown OACA reference_policy: {self.reference_policy!r}")
        count = self.memory_query_blocks
        if count != "all" and (type(count) is not int or count < 1):
            raise ValueError("memory_query_blocks must be 'all' or a positive integer")
        if type(self.context_head_dim) is not int or self.context_head_dim < 1:
            raise ValueError("Expected a positive integer context_head_dim")
        if type(self.value_gate_init) not in (int, float) or self.value_gate_init != 0:
            raise ValueError("value_gate_init must be zero for native initialization")
        cfg = self.context_lora
        if not isinstance(cfg, dict) or set(cfg) != {"rank", "alpha", "dropout"}:
            raise ValueError("context_lora requires rank, alpha and dropout")
        if any(type(cfg[k]) is not int or cfg[k] < 1 for k in ("rank", "alpha")):
            raise ValueError("Context rank and alpha must be positive integers")
        if type(cfg["dropout"]) not in (int, float) or not 0 <= cfg["dropout"] < 1:
            raise ValueError("Context dropout must lie in [0, 1)")
        if not isinstance(self.spatial_pool, list) or not self.spatial_pool:
            raise ValueError("Expected a list of spatial pooling rules")
        if self.reference_policy == "next_active" and self.spatial_pool == _default_pool("next_active"):
            return
        previous = -1
        for i, rule in enumerate(self.spatial_pool):
            if not isinstance(rule, dict) or set(rule) != {"max_distance", "kernel"}:
                raise ValueError("Each spatial pooling rule needs max_distance and kernel")
            limit = rule["max_distance"]
            if type(rule["kernel"]) is not int or rule["kernel"] < 1:
                raise ValueError("Expected a positive pooling kernel")
            if i == len(self.spatial_pool) - 1:
                if limit is not None:
                    raise ValueError("The last pooling rule must cover all remaining distances")
            elif type(limit) is not int or limit <= previous:
                raise ValueError("Expected strictly increasing nonnegative pooling distances")
            previous = limit
        if self.reference_policy == "next_active":
            if self.spatial_pool == _default_pool("midpoint"):
                # Archived experiment YAMLs explicitly list the former three defaults.
                object.__setattr__(self, "spatial_pool", _default_pool("next_active"))
            elif self.spatial_pool != _fixed_pool("next_active"):
                raise ValueError("next_active requires dyadic pooling or the saved legacy 1/2/4/8 table")

    def resolve(self, num_blocks: int) -> int:
        count = self.memory_query_blocks
        if type(num_blocks) is not int or num_blocks < 1 or (isinstance(count, int) and count > num_blocks):
            raise ValueError(f"memory_query_blocks must be all or in 1..{num_blocks}")
        return count if isinstance(count, int) else num_blocks

    @classmethod
    def from_dict(cls, cfg: dict, *, reference_policy: str | None = None) -> OACAConfig:
        if not isinstance(cfg, dict):
            raise TypeError("Expected an OACA configuration object")
        unknown = set(cfg) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown or retired OACA settings: {sorted(unknown)}")
        config = cls(**cfg)
        if reference_policy is None or reference_policy == config.reference_policy:
            return config
        pool = config.spatial_pool
        if pool in (_default_pool(config.reference_policy), _fixed_pool(config.reference_policy)):
            pool = _default_pool(reference_policy)
        return replace(config, reference_policy=reference_policy, spatial_pool=pool)

    def to_dict(self) -> dict:
        result = asdict(self)
        if self.reference_policy == "midpoint":
            # Keep historical adapter metadata and optimizer settings fingerprints byte-compatible.
            del result["reference_policy"]
        return result


@dataclass(frozen=True)
class CenterSlots:
    """A compact K/V gather over the real clean crops of the Full R owners."""

    index: Tensor
    lengths: tuple[int, ...]

    def select(self, kv: tuple[Tensor, Tensor] | None) -> tuple[Tensor, Tensor]:
        if kv is None:
            raise ValueError("Center K/V selection requires a memory-reading block")
        k, v = kv
        return k.index_select(1, self.index), v.index_select(1, self.index)


@dataclass(frozen=True)
class Memory:
    """Static projected observations, rotary factors and packed row layout."""

    x: Tensor
    pe: tuple[Tensor, Tensor]
    lengths: tuple[int, ...]
    center_spans: tuple[tuple[int, int], ...] = ()

    def center_slots(self) -> CenterSlots:
        if not self.center_spans or len(self.center_spans) != sum(length > 0 for length in self.lengths):
            raise ValueError("Expected one clean center span for each eligible Full owner")
        lengths = tuple(stop - start for start, stop in self.center_spans)
        index = torch.cat([torch.arange(start, stop, device=self.x.device) for start, stop in self.center_spans])
        return CenterSlots(index, lengths)


def _project(base: nn.Module, window: JointInput, config: OACAConfig, dtype: torch.dtype) -> Memory:
    packed = pack_memory(window, config.spatial_pool)
    prep = base.video_args_preprocessor
    x = prep.patchify_proj(packed.tokens.to(dtype))
    x = apply_keyframes_absolute_embedding(x, packed.keyframes_mask, prep.keyframes_embedding_provider)
    pe = prep._prepare_positional_embeddings(
        packed.positions, prep.inner_dim, prep.max_pos, prep.use_middle_indices_grid, prep.num_attention_heads, dtype
    )
    return Memory(x, pe, packed.lengths, packed.center_spans)


class ContextCache:
    """A bounded inference cache. Never retain H, R, per-block projections or autograd graphs."""

    def __init__(self, max_bytes: int = 512 * 1024**2):
        self.max_bytes = max_bytes
        self._entries: OrderedDict[tuple, tuple[Memory, int]] = OrderedDict()
        self._bytes = 0

    def clear(self) -> None:
        self._entries.clear()
        self._bytes = 0

    def get(self, base: nn.Module, window: JointInput, config: OACAConfig, dtype: torch.dtype) -> Memory:
        if torch.is_grad_enabled() or base.training or base.hicod_oaca.training or not window.has_native_grid:
            return _project(base, window, config, dtype)
        source = window.observation_context
        assert source is not None
        bank = source.bank
        # Keep bank/model identity as well as tensor versions. Inference tensors
        # have no version counter and are immutable for the lifetime of a run.
        tensors = [bank.latent, *base.patchify_proj.parameters()]
        marker = getattr(base, "keyframes_abs_pos_embedding", None)
        if marker is not None:
            tensors.append(marker)
        versions = tuple((t, None if t.is_inference() else t._version) for t in tensors)
        pool = tuple((r["max_distance"], r["kernel"]) for r in config.spatial_pool)
        # Native positions and masks are deterministic from this immutable
        # bank's fps, canvas/crop, frame order and relative grid. No GPU reads.
        key = (base, versions, bank, source.rows, config.reference_policy, pool, dtype, window.tokens.device)
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key][0]
        memory = _project(base, window, config, dtype)
        size = sum(t.numel() * t.element_size() for t in (memory.x, *memory.pe))
        if size <= self.max_bytes:
            while self._entries and self._bytes + size > self.max_bytes:
                self._bytes -= self._entries.popitem(last=False)[1][1]
            self._entries[key] = memory, size
            self._bytes += size
        return memory


class ContextLoRA(nn.Module):
    """One additive low-rank update, called only for its explicit R or M role."""

    def __init__(self, projection: nn.Module, rank: int, alpha: int, dropout: float):
        super().__init__()
        self.A = nn.Linear(projection.in_features, rank, bias=False, dtype=torch.float32)
        self.B = nn.Linear(rank, projection.out_features, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.B.weight)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank

    def forward(self, x: Tensor) -> Tensor:
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.dtype == torch.bfloat16):
            return self.B(self.A(self.dropout(x))) * self.scale


_TARGETS = {
    "q": "attn1.to_q",
    "k": "attn1.to_k",
    "v": "attn1.to_v",
    "out": "attn1.to_out.0",
    "ff_in": "ff.net.0.proj",
    "ff_out": "ff.net.2",
}


def _linear_value(projection: nn.Module, x: Tensor) -> Tensor:
    """Shared V without its bias. Keep the inherited PEFT update and its original scale."""
    value = F.linear(x, projection.weight)
    if hasattr(projection, "lora_A"):
        a = projection.lora_A["default"]
        b = projection.lora_B["default"]
        dropped = projection.lora_dropout["default"](x.to(a.weight.dtype))
        value = (value + b(a(dropped)) * projection.scaling["default"]).to(value.dtype)
    return value


def _modulate(block, x, shift, scale):
    return rms_norm(x, eps=block.norm_eps) * (1 + scale) + shift


def _finish(block, args, normalized, attended, gate, context=None):
    """Complete one native video stream, optionally adding the R-only output and FFN updates."""
    attn = block.attn1
    if attn.to_gate_logits is not None:
        gates = 2.0 * torch.sigmoid(attn.to_gate_logits(normalized))
        attended = (attended.unflatten(-1, (attn.heads, attn.dim_head)) * gates.unsqueeze(-1)).flatten(2)
    if context is None:
        out = attn.to_out(attended)
    else:
        out = attn.to_out[1](attn.to_out[0](attended) + context["out"](attended))
    x = args.x + out * gate
    x = x + block._apply_text_cross_attention(
        rms_norm(x, eps=block.norm_eps),
        args.context,
        block.attn2,
        block.scale_shift_table,
        getattr(block, "prompt_scale_shift_table", None),
        args.timestep_embedding,
        args.prompt_timestep,
        args.context_mask,
        cross_attention_adaln=block.cross_attention_adaln,
    )
    shift, scale, gate = block.get_ada_values(block.scale_shift_table, 1, args.timestep_embedding, slice(3, 6))
    z = _modulate(block, x, shift, scale)
    if context is None:
        return x + block.ff(z) * gate
    layers = block.ff.net
    z = layers[1](F.gelu(layers[0].proj(z) + context["ff_in"](z), approximate="tanh"))
    return x + (layers[2](z) + context["ff_out"](z)) * gate


def _local_read(attn, q, k, v, lengths, memory_kv):
    """Batch consecutive, equally sized rows. Each row has exactly one softmax over H and M."""
    owners = len(lengths)
    cells = q.shape[1] // owners
    q, k, v = (t.reshape(owners, cells, -1) for t in (q, k, v))
    if memory_kv is None:
        return attn.attention_function(q, k, v, attn.heads).reshape(1, owners * cells, -1)
    rows = []
    start = offset = 0
    for size, run in groupby(lengths):
        count = sum(1 for _ in run)
        stop = start + count
        end = offset + count * size
        local_k, local_v = (
            torch.cat((h[start:stop], m[:, offset:end].reshape(count, size, -1)), dim=1)
            for h, m in zip((k, v), memory_kv, strict=True)
        )
        rows.append(attn.attention_function(q[start:stop], local_k, local_v, attn.heads))
        start, offset = stop, end
    return torch.cat(rows, dim=0).reshape(1, owners * cells, -1)


@torch.no_grad()
def _score_rms(q: Tensor, k: Tensor, heads: int) -> Tensor:
    """Compute RMS of the additional logits via small Gram matrices."""

    def gram(t: Tensor) -> Tensor:
        x = t.unflatten(-1, (heads, -1)).transpose(1, 2).float()
        return x.transpose(-1, -2) @ x

    mean_square = (gram(q) * gram(k)).sum((-1, -2)).mean()
    return (mean_square.clamp_min(0) / (q.size(1) ** 2 * (q.size(-1) // heads))).sqrt()


class OACABlock(nn.Module):
    """The only parameters added to a video block. The native weights stay on the backbone."""

    def __init__(self, block: nn.Module, config: OACAConfig, read_memory: bool):
        super().__init__()
        self.context = nn.ModuleDict(
            {
                name: ContextLoRA(block.get_submodule(path), **config.context_lora)
                for name, path in _TARGETS.items()
                if name != "k" or read_memory
            }
        )
        self.gate = nn.Parameter(torch.tensor(config.value_gate_init, dtype=torch.float32))
        self.heads = block.attn1.heads
        if config.mode == "qkv":
            width = self.heads * config.context_head_dim
            hidden = block.attn1.to_q.in_features
            self.query = nn.Linear(hidden, width, bias=False, dtype=torch.float32)
            self.key = nn.Linear(hidden, width, bias=False, dtype=torch.float32)
            nn.init.zeros_(self.key.weight)

    def _memory_kv(self, block, args, memory):
        # HiCoD always reserves table row 0 for clean observations. Reuse the
        # exact same AdaLN projection, even when Cooperative dropout is enabled.
        table = replace(args.timestep_embedding, token_indices=None)
        shift, scale = block.get_ada_values(block.scale_shift_table, 1, table, slice(0, 2))
        x = _modulate(block, memory.x, shift[:, :1], scale[:, :1])
        attn = block.attn1
        k = attn.k_norm(attn.to_k(x) + self.context["k"](x))
        k = apply_rotary_emb(k, memory.pe, attn.rope_type)
        return k, attn.to_v(x) + self.context["v"](x)

    def forward(
        self,
        args: TransformerArgs,
        r: Tensor,
        memory: Memory,
        index: Tensor | None,
        *,
        block,
        stats=None,
        center: CenterSlots | None = None,
        capture_delta: bool = False,
    ):
        """Update R first, then deliver its current values through one N-by-N joint attention."""
        attn = block.attn1
        shift, scale, gate = block.get_ada_values(block.scale_shift_table, 1, args.timestep_embedding, slice(0, 3))
        h = _modulate(block, args.x, shift, scale)
        vh = attn.to_v(h)
        qh = apply_rotary_emb(attn.q_norm(attn.to_q(h)), args.positional_embeddings, attn.rope_type)
        kh = apply_rotary_emb(attn.k_norm(attn.to_k(h)), args.positional_embeddings, attn.rope_type)

        def select(value):
            return value if index is None else value.index_select(1, index)

        def scatter(value):
            if index is None:
                return value
            return value.new_zeros((1, h.shape[1], value.shape[-1])).index_copy_(1, index, value)

        local = replace(args, x=r)
        if index is not None:
            times = args.timestep_embedding
            local = replace(
                local,
                timestep_embedding=replace(times, token_indices=select(times.token_indices)),
                positional_embeddings=tuple(t.index_select(-2, index) for t in args.positional_embeddings),
            )
        rs, rc, rg = select(shift), select(scale), select(gate)
        xr = _modulate(block, r, rs, rc)
        qr = attn.q_norm(attn.to_q(xr) + self.context["q"](xr))
        qr = apply_rotary_emb(qr, local.positional_embeddings, attn.rope_type)
        memory_kv = self._memory_kv(block, args, memory) if "k" in self.context else None
        lengths = tuple(m for m in memory.lengths if m)
        # Project the full physical M first, including in the no-grad Center
        # pass. This gives all shared tokens identical projection dropout draws.
        if center is not None and not capture_delta:
            memory_kv, lengths = center.select(memory_kv), center.lengths
        local_k, local_v = select(kh), select(vh)
        u = _local_read(attn, qr, local_k, local_v, lengths, memory_kv)
        if capture_delta:
            assert center is not None
            # The native local attention has zero dropout. Both reads share the
            # actual rotated Q/H-K, H-V and the same projected center M-K/V.
            u_center = _local_read(attn, qr, local_k, local_v, center.lengths, center.select(memory_kv))
            delta_u = u.float() - u_center
            del u_center
        del memory_kv, local_k, local_v
        r_next = _finish(block, local, xr, u, rg, self.context)
        z = _modulate(block, r_next, rs, rc)
        value = _linear_value(attn.to_v, z) + self.context["v"](z)
        delta = scatter(self.gate * value)
        score = None
        if hasattr(self, "query"):
            with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=z.dtype == torch.bfloat16):
                score = (scatter(self.query(z)), scatter(self.key(z)))
        if stats is not None:
            norm = torch.linalg.vector_norm(delta.detach(), dtype=torch.float32)
            stats["delta_v_rms"] = norm / delta.numel() ** 0.5
            stats["delta_v_ratio"] = norm / (torch.linalg.vector_norm(vh.detach(), dtype=torch.float32) + 1e-8)
            stats["gate"] = self.gate.detach().clone()
            if score is not None:
                stats["context_score_rms"] = _score_rms(*score, self.heads)
        y = oaca_attention(
            qh,
            kh,
            vh,
            self.heads,
            args.self_attention_mask,
            delta=delta,
            context_qk=score,
            native=attn.attention_function,
            masked=attn.masked_attention_function,
        )
        args = replace(args, x=_finish(block, args, h, y, gate))
        return (args, r_next, delta_u) if capture_delta else (args, r_next)


class OACA(nn.Module):
    def __init__(self, base: nn.Module, config: OACAConfig):
        super().__init__()
        self.config = config
        self.memory_query_blocks = config.resolve(len(base.transformer_blocks))
        self.blocks = nn.ModuleList(
            OACABlock(block, config, i < self.memory_query_blocks) for i, block in enumerate(base.transformer_blocks)
        )

    def prepare(self, base, args, window: JointInput, cache: ContextCache | None):
        memory = (
            _project(base, window, self.config, args.x.dtype)
            if cache is None
            else cache.get(base, window, self.config, args.x.dtype)
        )
        lengths = memory.lengths
        if all(lengths):
            return args.x.clone(), memory, None
        # Keep only eligible R rows. index_select copies storage without detaching H.
        cells = args.x.shape[1] // len(lengths)
        owners = torch.tensor([i for i, m in enumerate(lengths) if m], device=args.x.device)
        index = (owners[:, None] * cells + torch.arange(cells, device=args.x.device)).flatten()
        return args.x.index_select(1, index), memory, index


def install_oaca(base: nn.Module, config: dict) -> OACA:
    if hasattr(base, "hicod_oaca"):
        raise ValueError("OACA is already installed on this video model")
    with torch.device(base.patchify_proj.weight.device):
        module = OACA(base, OACAConfig.from_dict(config))
    base.hicod_oaca = module
    return module


def trainable_manifest(base: nn.Module) -> list[dict]:
    """Describe both phases, including Cooperative weights temporarily frozen in 2A."""
    module = base.hicod_oaca
    config = module.config
    rows = []
    seen = set()
    for name, parameter in base.named_parameters(remove_duplicate=False):
        rank = alpha = index = None
        if ".lora_" in name:
            parent, suffix = name.split(".lora_", 1)
            projection = base.get_submodule(parent)
            if suffix not in {"A.default.weight", "B.default.weight"} or projection.merged:
                raise ValueError(f"Expected a single unmerged Cooperative adapter at {name}")
            rank = projection.r["default"]
            alpha = projection.lora_alpha["default"]
            target = parent
            if parent.startswith("transformer_blocks."):
                _, number, target = parent.split(".", 2)
                index = int(number)
            role = "cooperative"
        elif name.startswith("hicod_oaca.blocks."):
            _, _, number, target = name.split(".", 3)
            index = int(number)
            if target.startswith("context."):
                role = "context"
                target = _TARGETS[target.split(".")[1]]
                rank, alpha = config.context_lora["rank"], config.context_lora["alpha"]
            elif target == "gate":
                role = "gate"
            elif target in ("query.weight", "key.weight"):
                role = "score"
                rank = config.context_head_dim
            else:
                raise ValueError(f"Unknown Stage 2 target {name}")
        elif parameter.requires_grad:
            raise ValueError(f"Unexpected trainable backbone parameter {name}")
        else:
            continue
        if parameter.dtype != torch.float32 or id(parameter) in seen:
            raise ValueError(f"Repeated or non-FP32 Stage 2 parameter {name}")
        seen.add(id(parameter))
        rows.append(
            {
                "name": name,
                "block": index,
                "role": role,
                "target": target,
                "rank": rank,
                "alpha": alpha,
                "count": parameter.numel(),
                "dtype": str(parameter.dtype),
            }
        )
    blocks = len(base.transformer_blocks)
    expected = (11 + 2 * (config.mode == "qkv")) * blocks + 2 * config.resolve(blocks)
    if sum(row["role"] != "cooperative" for row in rows) != expected:
        raise ValueError("Missing or extra Stage 2 targets")
    return rows


def parameter_groups(base: nn.Module) -> dict[str, list[nn.Parameter]]:
    """Return each adapter parameter exactly once, in stable checkpoint order."""
    groups: dict[str, list[nn.Parameter]] = {"cooperative": [], "context": [], "gate": []}
    if base.hicod_oaca.config.mode == "qkv":
        groups["score"] = []
    parameters = dict(base.named_parameters())
    for row in trainable_manifest(base):
        groups[row["role"]].append(parameters[row["name"]])
    if not all(groups.values()):
        raise ValueError("Missing Cooperative or Context adapter group")
    return groups
