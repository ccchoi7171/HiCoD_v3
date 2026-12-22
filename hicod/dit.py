"""V3 joint denoising on the native LTX Active sequence."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch
from ltx_core.guidance.perturbations import BatchedPerturbationConfig, PerturbationType
from ltx_core.model.transformer import Modality, TokenTimesteps
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from hicod.context import ContextInput
    from hicod.memory import ObservationMemoryBank
    from hicod.oaca import ContextCache
    from models.ltx import LTXVideo

Span = tuple[int, int]


def _grid_revision(*tensors: Tensor) -> tuple:
    return tuple((id(t), None if t.is_inference() else t._version) for t in tensors)


@dataclass(frozen=True)
class JointInput:
    """Active tokens on the shared local clock with optional OACA context."""

    tokens: Tensor
    active_ranges: dict[int, Span]
    positions: Tensor
    keyframes_mask: Tensor
    timesteps: TokenTimesteps
    generation_mask: Tensor
    canvas_shape: torch.Size
    observation_context: ContextInput | None = None

    # Only the native layout derived from a bank and ordered owner IDs can be
    # reused across steps. Custom/replaced grids bypass static projection caching.
    native_grid: tuple | None = None

    @property
    def has_native_grid(self) -> bool:
        return self.native_grid == _grid_revision(self.positions, self.keyframes_mask, self.generation_mask)

    @property
    def active_count(self) -> int:
        return self.tokens.shape[1]

    @property
    def sigmas(self) -> Tensor:
        return self.timesteps.values[0, 1:]


def prepare_joint_input(
    model: LTXVideo,
    bank: ObservationMemoryBank,
    active: Tensor,
    frame_ids: tuple[int, ...],
    sigmas: Tensor,
    *,
    active_only: bool = False,
    observation_context: ContextInput | None = None,
) -> JointInput:
    """Restore observations and place every Active on the frozen V3 local clock."""
    ids = tuple(frame_ids)
    if not ids or ids != tuple(sorted(set(ids))) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Expected unique chronological original frame indices")
    packed_stage1 = active_only and bank.original_ids is None
    if packed_stage1:
        if len(ids) != bank.num_frames or len(ids) != bank.latent.shape[1]:
            raise ValueError("Expected one packed observation per original Active ID")
    elif max(ids) >= bank.num_frames:
        raise ValueError("Original frame index outside the observation bank")
    if active.shape != (1, bank.latent.shape[0], len(ids), *bank.canvas_size) or not active.is_floating_point():
        raise ValueError("Active canvas must be floating [1,C,K,H,W] matching the bank")
    if model.scale_factors != bank.scale_factors or model.patchifier.patch_size != (1, 1, 1):
        raise ValueError("Observation bank and LTX video grid must match")

    active = active.to(device=model.device)
    sigmas = sigmas.to(device=active.device, dtype=torch.float32)
    if sigmas.shape != (len(ids),) or not torch.isfinite(sigmas).all() or not ((sigmas >= 0) & (sigmas <= 1)).all():
        raise ValueError("Expected one finite flow sigma in [0,1] per active latent")
    if packed_stage1:
        crop = bank.latent
    else:
        try:
            offsets = [bank.id_to_offset[i] for i in ids]
        except KeyError as error:
            raise ValueError("Packed observation bank is missing an active frame") from error
        crop = bank.latent.index_select(1, torch.tensor(offsets, device=bank.latent.device))

    # V3 always uses the same equal-rank local clock. Original IDs govern only
    # observation selection and ownership, never Active RoPE or keyframe flags.
    order = torch.arange(len(ids), device="cpu")
    state = model.spatial_state(
        [crop.to(active)],
        [bank.box],
        canvas_size=bank.canvas_size,
        fps=bank.fps,
        frame_ids=order,
    )
    generated = state.denoise_mask.tensor.squeeze(-1).bool()
    tokens = torch.where(generated.unsqueeze(-1), model.patchify(active), state.clean_latent)
    size = active.shape[-2] * active.shape[-1]
    ranges = {frame: (index * size, (index + 1) * size) for index, frame in enumerate(ids)}
    indices = torch.arange(1, len(ids) + 1, device=active.device).repeat_interleave(size)[None]
    timesteps = TokenTimesteps(torch.nn.functional.pad(sigmas, (1, 0))[None], indices * generated, zero_index=0)
    if observation_context is not None and (
        observation_context.bank is not bank or tuple(observation_context.references) != ids
    ):
        raise ValueError("OACA expects this window's ordered Active IDs and original observation bank")
    return JointInput(
        tokens,
        ranges,
        state.positions,
        state.keyframes_mask,
        timesteps,
        generated,
        active.shape,
        observation_context,
        _grid_revision(state.positions, state.keyframes_mask, generated) if observation_context is not None else None,
    )


def _isolated_attention(q, k, v, heads, *, native, cells: int):
    rows = (x.reshape(-1, cells, x.shape[-1]) for x in (q, k, v))
    return native(*rows, heads).reshape_as(q)


def _forward_isolated(net: nn.Module, video: Modality, window: JointInput) -> Tensor:
    """Batch frames independently for the diagnostic without installing persistent handlers."""
    cells = window.canvas_shape[-2] * window.canvas_shape[-1]
    if video.latent.shape[1] != cells * len(window.active_ranges) or any(
        span != (index * cells, (index + 1) * cells) for index, span in enumerate(window.active_ranges.values())
    ):
        raise ValueError("Isolation requires one complete canvas per active frame")
    base = net.get_base_model() if hasattr(net, "get_base_model") else net
    blocks = nn.ModuleList()
    for block in base.transformer_blocks:
        attention = copy(block.attn1)
        attention.attention_function = partial(_isolated_attention, native=block.attn1.attention_function, cells=cells)
        local = copy(block)
        local._modules = {**block._modules, "attn1": attention}
        blocks.append(local)
    isolated = copy(base)
    isolated._modules = {**base._modules, "transformer_blocks": blocks}
    return isolated(video=video, audio=None, perturbations=None)[0]


def _forward_oaca(
    net: nn.Module,
    video: Modality,
    *,
    window: JointInput,
    cache: ContextCache | None,
    stats: dict | None,
    center_only: bool = False,
    mrs_capture: list[tuple[Tensor, Tensor | None]] | None = None,
) -> Tensor:
    base = net.get_base_model() if hasattr(net, "get_base_model") else net
    oaca = getattr(base, "hicod_oaca", None)
    if oaca is None:
        raise ValueError("Observation context requires a loaded OACA adapter")
    args = base.video_args_preprocessor.prepare(video, None)
    r, memory, owner_index = oaca.prepare(base, args, window, cache)
    center = memory.center_slots() if center_only or mrs_capture is not None else None
    perturbations = BatchedPerturbationConfig.empty(1, base.num_blocks, args.x.device, args.x.dtype)
    for index, (block, module) in enumerate(zip(base.transformer_blocks, oaca.blocks, strict=True)):
        args = base.block_input_processor(
            args,
            perturbations,
            index,
            self_attn_type=PerturbationType.SKIP_VIDEO_SELF_ATTN,
            cross_attn_type=PerturbationType.SKIP_A2V_CROSS_ATTN,
        )
        capture = mrs_capture if index == 0 else None
        run = partial(
            module,
            block=block,
            stats=None if stats is None else stats.setdefault(index, {}),
            center=center if capture is not None or (center_only and index < oaca.memory_query_blocks) else None,
            capture_delta=capture is not None,
        )
        if base._enable_gradient_checkpointing and torch.is_grad_enabled():
            output = checkpoint(run, args, r, memory, owner_index, use_reentrant=False)
        else:
            output = run(args, r, memory, owner_index)
        if capture is not None:
            # Checkpoint recomputation must never mutate the training capture.
            # The differentiable auxiliary activation is an explicit block output.
            args, r, delta_u = output
            capture.append((delta_u, owner_index))
        else:
            args, r = output
        del output
    return base._process_output(base.scale_shift_table, base.norm_out, base.proj_out, args.x, args.timestep_embedding)


def predict_joint(
    model: LTXVideo,
    window: JointInput,
    context: Tensor,
    context_mask: Tensor,
    *,
    prompt_sigma: Tensor | float,
    isolate_actives: bool = False,
    disable_oaca: bool = False,
    oaca_stats: dict | None = None,
    oaca_cache: ContextCache | None = None,
    center_only: bool = False,
    mrs_capture: list[tuple[Tensor, Tensor | None]] | None = None,
) -> Tensor:
    """Predict Active velocities, zeroing observation cells in the result.

    Center keeps Full R ownership and reads each owner's own clean crop.
    A Full MRS capture receives the first local delta and the R-to-H token
    index, which is None when all owners are eligible.
    """
    prompt_sigma = torch.as_tensor(prompt_sigma, dtype=torch.float32)
    if (
        prompt_sigma.numel() != 1
        or not torch.isfinite(prompt_sigma).all()
        or not ((prompt_sigma >= 0) & (prompt_sigma <= 1)).all()
    ):
        raise ValueError("Expected one finite prompt sigma in [0,1]")
    source = window.observation_context
    conditioned = source is not None and source.valid_count and not disable_oaca
    if center_only and mrs_capture is not None:
        raise ValueError("MRS capture requires the Full OACA forward")
    if (center_only or mrs_capture is not None) and not conditioned:
        raise ValueError("Center and MRS require an OACA window with surrounding observations")
    transformer_fn = None
    if isolate_actives:
        if conditioned:
            raise ValueError("Active isolation requires an unconditioned window")
        transformer_fn = partial(_forward_isolated, window=window)
    elif conditioned:
        transformer_fn = partial(
            _forward_oaca,
            window=window,
            cache=oaca_cache,
            stats=oaca_stats,
            center_only=center_only,
            mrs_capture=mrs_capture,
        )
    velocity = model(
        window.tokens,
        context=context,
        context_mask=context_mask,
        sigma=prompt_sigma,
        timesteps=window.timesteps,
        keyframes_mask=window.keyframes_mask,
        positions=window.positions,
        transformer_fn=transformer_fn,
    )
    return velocity.masked_fill(~window.generation_mask[..., None], 0)
