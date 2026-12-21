"""One HiCoD video window, shared by training and inference. No sampling policy."""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Literal, overload

import torch
from ltx_core.guidance.perturbations import BatchedPerturbationConfig, PerturbationType
from ltx_core.model.transformer import Modality, TokenTimesteps
from torch import Tensor, nn

from hicod.attention import (
    JointAttention,
    Span,
    joint_attention,
    oaca_attention,
)
from hicod.correction import CorrectionRuntime
from hicod.utility import UtilityAux, UtilityLayout, UtilityRuntime

if TYPE_CHECKING:
    from ltx_core.model.transformer.transformer_args import TransformerArgs

    from hicod.context import ContextInput
    from hicod.memory import MemoryInput, ObservationMemoryBank
    from hicod.oaca import ContextCache
    from models.ltx import LTXVideo


@dataclass(frozen=True)
class JointInput:
    """Active-only tokens with optional local context. Only V1 packs global memory tokens."""

    tokens: Tensor
    active_ranges: dict[int, Span]
    relative_positions: Tensor
    actual_positions: Tensor
    keyframes_mask: Tensor
    timesteps: TokenTimesteps
    generation_mask: Tensor  # [1,N] False for observations and memory
    canvas_shape: torch.Size  # [1,C,K,H,W]
    memory: MemoryInput | None
    local_time: bool = False
    observation_context: ContextInput | None = None

    @property
    def active_count(self) -> int:
        return self.relative_positions.shape[2]

    @property
    def sigmas(self) -> Tensor:
        return self.timesteps.values[0, 1:]


def _local_memory(
    memory: MemoryInput,
    ids: tuple[int, ...],
    stride: int,
    active_bounds: Tensor,
    seconds_per_latent: float,
) -> MemoryInput:
    """Interpolate LTX's causal time bounds at fractional Active ranks.

    Inference can include the preceding/following half interval at window
    boundaries. Translate the endpoint there to preserve its positive width.
    Spatial extents, original IDs, ownership and physical kernels stay intact.
    """
    if stride < 1 or any(frame != ids[0] + i * stride for i, frame in enumerate(ids)):
        raise ValueError("Local Memory time requires a regular increasing Active grid")
    ranks = active_bounds.new_tensor([(j - ids[0]) / stride for j in memory.frame_indices])
    interior = ranks.clamp(0, len(ids) - 1)
    lo, hi = interior.floor().long(), interior.ceil().long()
    bounds = torch.lerp(active_bounds[lo], active_bounds[hi], (interior - lo)[:, None])
    bounds += (ranks - interior)[:, None] * seconds_per_latent
    counts = [end - start for start, end in memory.frame_token_ranges.values()]
    positions = memory.positions.clone()
    positions[0, 0] = bounds.repeat_interleave(lo.new_tensor(counts), dim=0, output_size=memory.token_count)
    return replace(memory, positions=positions)


def prepare_joint_input(
    model: LTXVideo,
    bank: ObservationMemoryBank,
    active: Tensor,
    frame_ids: tuple[int, ...],
    sigmas: Tensor,
    memory: MemoryInput | None = None,
    *,
    active_only: bool = False,
    local_time: bool = False,
    time_stride: int | None = None,
    observation_context: ContextInput | None = None,
) -> JointInput:
    """Restore observations over current [1,C,K,H,W] samples. Sigmas follow caller order.

    Stage 1 and local-time windows start at local time zero even when the
    first source ID is nonzero. Index the observation bank with original IDs.
    """
    ids = tuple(frame_ids)
    if not ids or len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Expected unique valid original frame indices")
    packed_stage1 = active_only and bank.original_ids is None
    if packed_stage1:
        if memory is not None:
            raise ValueError("Only an explicitly indexed observation bank can provide packed memory")
        if len(ids) != bank.num_frames or len(ids) != bank.latent.shape[1] or ids != tuple(sorted(ids)):
            raise ValueError("Expected one packed observation per strictly increasing original frame index")
    elif max(ids) >= bank.num_frames or (active_only and ids != tuple(sorted(ids))):
        raise ValueError("Original frame index outside the observation bank or out of order")
    if active.shape != (1, bank.latent.shape[0], len(ids), *bank.canvas_size) or not active.is_floating_point():
        raise ValueError("Active canvas must be floating [1,C,K,H,W] matching the bank")
    if model.scale_factors != bank.scale_factors or model.patchifier.patch_size != (
        1,
        1,
        1,
    ):
        raise ValueError("Observation bank and LTX video grid must match")
    active = active.to(device=model.device)
    sigmas = sigmas.to(device=active.device, dtype=torch.float32)
    if sigmas.shape != (len(ids),) or not ((sigmas >= 0) & (sigmas <= 1)).all():
        raise ValueError("Expected one finite flow sigma in [0,1] per active latent")
    if packed_stage1:
        # Source IDs identify the selected crops, never Stage 1 RoPE or keyframes.
        order = torch.arange(len(ids), device="cpu")
        crop = bank.latent
    else:
        order = torch.tensor(ids, device="cpu")
        try:
            offsets = [bank.id_to_offset[i] for i in ids]
            crop = bank.latent.index_select(1, torch.tensor(offsets, device=bank.latent.device))
        except KeyError as error:
            raise ValueError("Packed observation bank is missing an active frame") from error
    if local_time:
        if ids != tuple(sorted(ids)):
            raise ValueError("Expected chronological Active IDs for local time")
        order = torch.arange(len(ids), device="cpu")
    crop = crop.to(active)
    state = model.spatial_state([crop], [bank.box], canvas_size=bank.canvas_size, fps=bank.fps, frame_ids=order)
    generated = state.denoise_mask.tensor.squeeze(-1).bool()
    tokens = torch.where(generated.unsqueeze(-1), model.patchify(active), state.clean_latent)
    actual, keyframes = state.positions, state.keyframes_mask

    if packed_stage1 or local_time:
        relative = actual
    else:
        # Legacy dual-clock checkpoints reserve the one-RGB-frame cell for the true L0.
        ranks = order.argsort().argsort() + int(0 not in ids)
        relative, _ = model.positions(active, bank.fps, frame_ids=ranks)
    size = active.shape[-2] * active.shape[-1]
    ranges = {i: (j * size, (j + 1) * size) for j, i in enumerate(ids)}
    # LTX Flexible uses flow sigma directly before the model's own timestep
    # multiplier. Index zero is shared by observed pixels and all memory.
    indices = torch.arange(1, len(ids) + 1, device=active.device).repeat_interleave(size)[None]
    timesteps = TokenTimesteps(torch.nn.functional.pad(sigmas, (1, 0))[None], indices * generated, zero_index=0)
    if observation_context is not None and (
        memory is not None or observation_context.bank is not bank or tuple(observation_context.references) != ids
    ):
        raise ValueError("OACA expects this window's ordered Active IDs and original observation bank")
    if memory is not None:
        if memory.reference_map.keys() != ranges.keys() or memory.tokens.shape != (
            1,
            memory.token_count,
            active.shape[1],
        ):
            raise ValueError("Memory must describe the same window and latent channels")
        if memory.token_count:
            if local_time:
                stride = time_stride if time_stride is not None else (ids[1] - ids[0] if len(ids) > 1 else 0)
                memory = _local_memory(
                    memory,
                    ids,
                    stride,
                    relative[0, 0, ::size],
                    bank.scale_factors.time / bank.fps,
                )
            tokens = torch.cat((tokens, memory.tokens.to(tokens)), dim=1)
            actual = torch.cat((actual, memory.positions.to(actual)), dim=2)
            timesteps = timesteps.pad_tokens(memory.token_count)
            generated = torch.nn.functional.pad(generated, (0, memory.token_count))
            keyframes = torch.nn.functional.pad(keyframes, (0, 0, 0, memory.token_count))
    return JointInput(
        tokens,
        ranges,
        relative,
        actual,
        keyframes,
        timesteps,
        generated,
        active.shape,
        memory,
        local_time,
        observation_context,
    )


@dataclass(frozen=True)
class _IsolatedActives:
    tokens_per_frame: int


@dataclass(frozen=True)
class CorrectionAux:
    """Explicit differentiable outputs of selected checkpointed attention blocks."""

    before: Tensor
    after: Tensor
    valid: Tensor
    block_indices: Tensor
    gate_mean: Tensor
    gate_min: Tensor
    gate_max: Tensor
    correction_norm: Tensor
    hidden_norm: Tensor
    valid_queries: Tensor
    lookup_elements: Tensor
    timings: tuple[dict[str, float], ...] = ()
    gate_histogram: Tensor | None = None


def _masked(q, k, v, heads, mask, *, fallback, unmasked):
    if isinstance(mask, JointAttention):
        return joint_attention(q, k, v, heads, mask)
    if isinstance(mask, _IsolatedActives):
        # Q/K already carry the normal rank-based RoPE. Treat frames as
        # separate batch rows only for self-attention, without a dense mask.
        rows = (x.reshape(-1, mask.tokens_per_frame, x.shape[-1]) for x in (q, k, v))
        return unmasked(*rows, heads).reshape_as(q)
    return fallback(q, k, v, heads, mask)


def _run_video_blocks(net: nn.Module, args: TransformerArgs) -> Tensor:
    enable_joint_attention(net)
    perturbations = BatchedPerturbationConfig.empty(1, net.num_blocks, args.x.device, args.x.dtype)
    result, _ = net._process_transformer_blocks(video=args, audio=None, perturbations=perturbations)
    return net._process_output(
        net.scale_shift_table,
        net.norm_out,
        net.proj_out,
        result.x,
        result.timestep_embedding,
    )


def _oaca_block(video, *, block, module, anchors, stats):
    """Bind a readout to this invocation only, including non-reentrant replay.

    Shallow module views share all LTX and PEFT projections. The native
    attention sees the real post-AdaLN input and retains RoPE, head gating,
    output projection, and perturbation handling. No hooks survive the call.
    """
    attention = block.attn1

    def attend(hidden, **kwargs):
        delta, score = module(hidden, anchors, stats)
        operation = partial(
            oaca_attention,
            delta=delta,
            context_qk=score,
            native=attention.attention_function,
            masked=attention.masked_attention_function,
        )
        local = copy(attention)
        local.attention_function = local.masked_attention_function = operation
        return local(hidden, **kwargs)

    local_block = copy(block)
    local_block._modules = {**block._modules, "attn1": attend}
    return local_block(video=video, audio=None)[0]


def _forward_oaca(
    net: nn.Module, video: Modality, *, window: JointInput, cache: ContextCache | None, stats: dict | None
) -> Tensor:
    base = net.get_base_model() if hasattr(net, "get_base_model") else net
    oaca = getattr(base, "hicod_oaca", None)
    if oaca is None:
        raise ValueError("Observation context requires a loaded OACA adapter")
    args = base.video_args_preprocessor.prepare(video, None)
    oaca.encoder.gradient_checkpointing = base._enable_gradient_checkpointing
    anchors = oaca.anchors(window, video.latent.dtype, cache)
    perturbations = BatchedPerturbationConfig.empty(1, base.num_blocks, args.x.device, args.x.dtype)
    for index, (block, module) in enumerate(zip(base.transformer_blocks, oaca.blocks, strict=True)):
        args = base.block_input_processor(
            args,
            perturbations,
            index,
            self_attn_type=PerturbationType.SKIP_VIDEO_SELF_ATTN,
            cross_attn_type=PerturbationType.SKIP_A2V_CROSS_ATTN,
        )
        run = partial(
            _oaca_block,
            block=block,
            module=module,
            anchors=anchors,
            stats=None if stats is None else stats.setdefault(index, {}),
        )
        if base._enable_gradient_checkpointing and torch.is_grad_enabled():
            args = torch.utils.checkpoint.checkpoint(run, args, use_reentrant=False)
        else:
            args = run(args)
    return base._process_output(base.scale_shift_table, base.norm_out, base.proj_out, args.x, args.timestep_embedding)


def _run_tapped_blocks(
    net: nn.Module,
    args: TransformerArgs,
    plan: JointAttention,
    runtimes: Mapping[int, CorrectionRuntime | UtilityRuntime],
    *,
    checkpoint_diagnostic: bool = False,
) -> tuple[Tensor, list[tuple[Tensor, ...]], list[int]]:
    """Expose selected outputs through native non-reentrant checkpoint replay exactly once."""
    enable_joint_attention(net)
    perturbations = BatchedPerturbationConfig.empty(1, net.num_blocks, args.x.device, args.x.dtype)
    captures: list[tuple[Tensor, ...]] = []
    block_indices: list[int] = []
    video = args
    for index, block in enumerate(net.transformer_blocks):
        video = net.block_input_processor(
            video,
            perturbations,
            index,
            self_attn_type=PerturbationType.SKIP_VIDEO_SELF_ATTN,
            cross_attn_type=PerturbationType.SKIP_A2V_CROSS_ATTN,
        )
        runtime = runtimes.get(index)
        if runtime is not None:
            selected = (
                replace(plan, utility=runtime)
                if isinstance(runtime, UtilityRuntime)
                else replace(plan, correction=runtime)
            )
            video = replace(video, self_attention_mask=selected)

        def run_block(video_args, audio_args, *, _block=block, _runtime=runtime):
            if _runtime is None or not _runtime.collect:
                return _block(video=video_args, audio=audio_args)
            try:
                video_out, audio_out = _block(video=video_args, audio=audio_args)
                if _runtime.capture is None:
                    raise RuntimeError("Selected attention block did not produce diagnostics")
                return video_out, audio_out, *_runtime.capture
            finally:
                # Non-reentrant checkpointing can stop inside the block during replay.
                _runtime.capture = None

        if (net._enable_gradient_checkpointing and net.training) or checkpoint_diagnostic:
            output = torch.utils.checkpoint.checkpoint(run_block, video, None, use_reentrant=False)
        else:
            output = run_block(video, None)
        video = output[0]
        if runtime is not None and runtime.collect:
            captures.append(tuple(output[2:]))
            block_indices.append(index)
        video = replace(video, self_attention_mask=plan)

    prediction = net._process_output(
        net.scale_shift_table,
        net.norm_out,
        net.proj_out,
        video.x,
        video.timestep_embedding,
    )
    return prediction, captures, block_indices


def _run_utility_blocks(net, args, plan, kernels, mode, override, summary, profile, return_aux):
    modules = net.hicod_utilities
    cfg = net.hicod_utility_config
    layout = UtilityLayout.build(plan, kernels, cfg["grouping"])
    blocks = tuple(map(int, modules.keys()))
    valid = layout.valid.expand(len(blocks), *layout.valid.shape)
    count = int(layout.valid.sum()) * len(blocks)
    if override is not None and override.shape != valid.shape:
        raise ValueError("Bias intervention must match [blocks,1,active_tokens,groups]")
    if mode not in ("joint", "revision"):
        raise ValueError("Expected joint training or revision for memory utility")
    if count == 0 or (mode == "revision" and cfg["beta"] == 0 and override is None and not return_aux):
        prediction = _run_video_blocks(net, args)
        if not return_aux:
            return prediction
        zero = prediction.new_zeros(valid.shape, dtype=torch.float32)
        return prediction, UtilityAux(zero, valid, zero, zero.new_zeros(()), layout, blocks, ())
    runtimes = {
        index: UtilityRuntime(
            modules[str(index)],
            layout,
            cfg,
            mode,
            count,
            None if override is None else override[i],
            summary,
            return_aux,
            profile,
        )
        for i, index in enumerate(blocks)
    }
    prediction, captures, _ = _run_tapped_blocks(
        net,
        args,
        plan,
        runtimes,
        checkpoint_diagnostic=override is not None and override.requires_grad,
    )
    if not return_aux:
        return prediction
    u, bias, penalties = (torch.stack(parts) for parts in zip(*captures, strict=True))
    return prediction, UtilityAux(
        u,
        valid,
        bias,
        penalties.sum(),
        layout,
        blocks,
        tuple(r.mass or {} for r in runtimes.values()),
    )


def _run_corrected_blocks(
    net: nn.Module,
    args: TransformerArgs,
    plan: JointAttention,
    score_pairs: Tensor | None,
    score_relations: Tensor | None,
    profile: bool = False,
    return_aux: bool = True,
) -> Tensor | tuple[Tensor, CorrectionAux]:
    """Run each block once and expose selected sparse scores through checkpoint outputs."""
    enable_joint_attention(net)
    corrections = getattr(net, "hicod_corrections", None)
    if corrections is None or not corrections:
        raise ValueError("Correction was requested before install_corrections")
    runtimes = {
        int(key): CorrectionRuntime(module, score_pairs, score_relations, profile=profile, collect=return_aux)
        for key, module in corrections.items()
    }
    prediction, captures, block_indices = _run_tapped_blocks(net, args, plan, runtimes)
    timings = [r.timings for r in runtimes.values() if r.timings]
    if not return_aux:
        return prediction
    before = torch.stack([value[0] for value in captures])
    after = torch.stack([value[1] for value in captures])
    valid = torch.stack([value[2] & value[3] for value in captures])

    def metric(index: int) -> Tensor:
        return torch.stack([value[index] for value in captures])

    aux = CorrectionAux(
        before,
        after,
        valid,
        torch.tensor(block_indices, dtype=torch.long, device=prediction.device),
        gate_mean=metric(4),
        gate_min=metric(5),
        gate_max=metric(6),
        correction_norm=metric(7),
        hidden_norm=metric(8),
        valid_queries=metric(9),
        lookup_elements=metric(10),
        timings=tuple(timings),
        gate_histogram=metric(11) if profile else None,
    )
    return prediction, aux


def _forward_isolated(net: nn.Module, video: Modality, window: JointInput) -> Tensor:
    cells = window.canvas_shape[-2] * window.canvas_shape[-1]
    if video.latent.shape[1] != cells * len(window.active_ranges) or any(
        span != (i * cells, (i + 1) * cells) for i, span in enumerate(window.active_ranges.values())
    ):
        raise ValueError("Isolation requires one complete canvas per active frame")
    args = net.video_args_preprocessor.prepare(video, None)
    return _run_video_blocks(net, replace(args, self_attention_mask=_IsolatedActives(cells)))


def forward_with_memory(
    net: nn.Module,
    video: Modality,
    window: JointInput,
    backend: str,
    score_pairs: Tensor | None = None,
    score_relations: Tensor | None = None,
    return_aux: bool = False,
    disable_correction: bool = False,
    utility_mode: str = "revision",
    disable_utility: bool = False,
    utility_override: Tensor | None = None,
    utility_summary: str = "normal",
    profile: bool = False,
) -> Tensor | tuple[Tensor, CorrectionAux | UtilityAux]:
    """Use pinned LTX preprocessing, native checkpointed blocks and the original output head."""
    prep = net.video_args_preprocessor
    args = prep.prepare(video, None)
    rel = (
        args.positional_embeddings
        if window.local_time
        else prep._prepare_positional_embeddings(
            window.relative_positions.to(video.latent.device),
            prep.inner_dim,
            prep.max_pos,
            prep.use_middle_indices_grid,
            prep.num_attention_heads,
            video.latent.dtype,
        )
    )
    mem = window.memory
    if mem is None or not mem.token_count:
        raise ValueError("Memory attention requires nonempty memory")
    plan = JointAttention(
        rel,
        args.positional_embeddings,
        window.active_ranges,
        mem.frame_token_ranges,
        mem.reference_map,
        prep.rope_type,
        backend,
        window.generation_mask[:, : window.active_count],
        torch.cat(
            [window.sigmas[i].expand(end - start) for i, (start, end) in enumerate(window.active_ranges.values())]
        ),
        shared_rope=window.local_time,
    )
    if plan.valid_count != video.latent.shape[1]:
        raise ValueError("Memory token ranges do not match the input sequence")
    # Pass the immutable plan through the block arguments, including checkpoint
    # recomputation. Disable the single default rotation, not QK normalization.
    args = replace(args, positional_embeddings=None, self_attention_mask=plan)
    corrections = getattr(net, "hicod_corrections", None)
    if type(profile) is not bool:
        raise ValueError("profile must be boolean")
    if getattr(net, "hicod_utilities", None) and not disable_utility:
        if score_pairs is not None or score_relations is not None:
            raise ValueError("Legacy matching is incompatible with utility")
        return _run_utility_blocks(
            net,
            args,
            plan,
            mem.kernel_sizes,
            utility_mode,
            utility_override,
            utility_summary,
            profile,
            return_aux,
        )
    if utility_override is not None:
        raise ValueError("A bias intervention requires an enabled utility predictor")
    enabled = not disable_correction and corrections is not None and bool(corrections)
    if score_pairs is not None and not enabled:
        raise ValueError("Sparse correction scores require an enabled correction module")
    if enabled:
        return _run_corrected_blocks(net, args, plan, score_pairs, score_relations, profile, return_aux)
    prediction = _run_video_blocks(net, args)
    if return_aux:
        empty = prediction.new_empty((0, 0, 0), dtype=torch.float32)
        scalar = prediction.new_empty((0,), dtype=torch.float32)
        aux = CorrectionAux(
            empty,
            empty,
            torch.empty((0, 0, 0), dtype=torch.bool, device=prediction.device),
            torch.empty((0,), dtype=torch.long, device=prediction.device),
            scalar,
            scalar,
            scalar,
            scalar,
            scalar,
            scalar,
            scalar,
        )
        return prediction, aux
    return prediction


def enable_joint_attention(net: nn.Module) -> None:
    """Install the joint dispatch once per video block, retaining its native mask handler."""
    for block in net.transformer_blocks:
        attn = block.attn1
        handler = attn.masked_attention_function
        if isinstance(handler, partial) and handler.func is _masked:
            continue
        attn.masked_attention_function = partial(_masked, fallback=handler, unmasked=attn.attention_function)


@overload
def predict_joint(
    model: LTXVideo,
    window: JointInput,
    context: Tensor,
    context_mask: Tensor,
    *,
    prompt_sigma: Tensor | float,
    backend: str = "sdpa",
    isolate_actives: bool = False,
    score_pairs: Tensor | None = None,
    score_relations: Tensor | None = None,
    return_aux: Literal[False] = False,
    disable_correction: bool = False,
    utility_mode: str = "revision",
    disable_utility: bool = False,
    utility_override: Tensor | None = None,
    utility_summary: str = "normal",
    profile: bool = False,
    disable_oaca: bool = False,
    oaca_stats: dict | None = None,
    oaca_cache: ContextCache | None = None,
) -> Tensor: ...


@overload
def predict_joint(
    model: LTXVideo,
    window: JointInput,
    context: Tensor,
    context_mask: Tensor,
    *,
    prompt_sigma: Tensor | float,
    backend: str = "sdpa",
    isolate_actives: bool = False,
    score_pairs: Tensor | None = None,
    score_relations: Tensor | None = None,
    return_aux: bool,
    disable_correction: bool = False,
    utility_mode: str = "revision",
    disable_utility: bool = False,
    utility_override: Tensor | None = None,
    utility_summary: str = "normal",
    profile: bool = False,
    disable_oaca: bool = False,
    oaca_stats: dict | None = None,
    oaca_cache: ContextCache | None = None,
) -> Tensor | tuple[Tensor, CorrectionAux | UtilityAux]: ...


def predict_joint(
    model: LTXVideo,
    window: JointInput,
    context: Tensor,
    context_mask: Tensor,
    *,
    prompt_sigma: Tensor | float,
    backend: str = "sdpa",
    isolate_actives: bool = False,
    score_pairs: Tensor | None = None,
    score_relations: Tensor | None = None,
    return_aux: bool = False,
    disable_correction: bool = False,
    utility_mode: str = "revision",
    disable_utility: bool = False,
    utility_override: Tensor | None = None,
    utility_summary: str = "normal",
    profile: bool = False,
    disable_oaca: bool = False,
    oaca_stats: dict | None = None,
    oaca_cache: ContextCache | None = None,
) -> Tensor | tuple[Tensor, CorrectionAux | UtilityAux]:
    """Predict [1,active_tokens,C] velocities, zero outside generated cells.

    The prompt-side AdaLN requires one explicit global sigma. It is not
    inferred from the active timesteps or from any sampling schedule.
    For a no-memory diagnostic, isolate_actives blocks all cross-frame
    self-attention while preserving each frame's observations and positions.
    """
    if backend not in ("sdpa", "reference"):
        raise ValueError("Unknown joint attention backend")
    prompt_sigma = torch.as_tensor(prompt_sigma, dtype=torch.float32)
    if prompt_sigma.numel() != 1 or not ((prompt_sigma >= 0) & (prompt_sigma <= 1)).all():
        raise ValueError("Expected one finite prompt sigma in [0,1]")
    with_memory = window.memory is not None and window.memory.token_count > 0
    source = window.observation_context
    conditioned = source is not None and source.valid_count and not disable_oaca
    transformer_fn = None
    if isolate_actives:
        if window.memory is not None or conditioned:
            raise ValueError("Active isolation requires an unconditioned window")
        transformer_fn = partial(_forward_isolated, window=window)
    elif conditioned:
        if with_memory or return_aux or score_pairs is not None or utility_override is not None:
            raise ValueError("OACA cannot be combined with legacy Memory diagnostics")
        transformer_fn = partial(_forward_oaca, window=window, cache=oaca_cache, stats=oaca_stats)
    elif with_memory:
        transformer_fn = partial(
            forward_with_memory,
            window=window,
            backend=backend,
            score_pairs=score_pairs,
            score_relations=score_relations,
            return_aux=return_aux,
            disable_correction=disable_correction,
            utility_mode=utility_mode,
            disable_utility=disable_utility,
            utility_override=utility_override,
            utility_summary=utility_summary,
            profile=profile,
        )
    elif return_aux or score_pairs is not None or utility_override is not None:
        raise ValueError("Correction diagnostics require nonempty Observation Memory")
    result = model(
        window.tokens,
        context=context,
        context_mask=context_mask,
        sigma=prompt_sigma,
        timesteps=window.timesteps,
        keyframes_mask=window.keyframes_mask,
        positions=window.actual_positions if with_memory else window.relative_positions,
        transformer_fn=transformer_fn,
    )
    aux = None
    velocity = result
    if return_aux:
        velocity, aux = result
    n = window.active_count
    velocity = velocity[:, :n].masked_fill(~window.generation_mask[:, :n, None], 0)
    return (velocity, aux) if return_aux else velocity
