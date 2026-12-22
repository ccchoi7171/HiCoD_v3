"""V3 hierarchical inference on one shared equal-cycle clock."""

from __future__ import annotations

import torch
from ltx_core.components.guiders import MultiModalGuider
from torch import Tensor

from hicod.context import build_context
from hicod.denoising import step_active
from hicod.dit import predict_joint, prepare_joint_input
from hicod.memory import ObservationMemoryBank
from hicod.oaca import ContextCache
from hicod.schedule import (
    JointConfig,
    active_ids,
    initial_depth,
    window_ranges,
)
from models.ltx import OACA_STAGE2_ARCHITECTURE, LTXVideo


def window_weights(start: int, end: int, count: int, overlap: int) -> Tensor:
    """Unnormalized velocity weights. Outer video edges have no fade."""
    weights = torch.ones(end - start, dtype=torch.float32)
    if overlap:
        ramp = torch.arange(1, overlap + 1, dtype=torch.float32) / (overlap + 1)
        if start:
            weights[:overlap] *= ramp
        if end < count:
            weights[-overlap:] *= ramp.flip(0)
    return weights


@torch.inference_mode()
def denoise_joint(
    model: LTXVideo,
    bank: ObservationMemoryBank,
    contexts: Tensor,
    masks: Tensor,
    guider: MultiModalGuider,
    generator: torch.Generator,
    config: JointConfig,
    *,
    disable_oaca: bool = False,
    use_oaca_cache: bool = True,
    stats: dict[str, object] | None = None,
) -> Tensor:
    """Denoise Stage 1 or OACA V3 using the sole supported public sampler."""
    if type(disable_oaca) is not bool or type(use_oaca_cache) is not bool:
        raise TypeError("disable_oaca and use_oaca_cache must be bool")
    prompts = list(zip(contexts.split(1), masks.split(1), strict=True))
    if len(prompts) != 1 + int(guider.do_unconditional_generation()):
        raise ValueError("Expected one positive context and a negative context only for CFG")

    spec = getattr(model, "stage2_spec", None)
    oaca = isinstance(spec, dict) and spec.get("architecture") == OACA_STAGE2_ARCHITECTURE
    if spec is not None and not oaca:
        raise ValueError("Only Stage 1 and V3 OACA checkpoints support hierarchical inference")
    if disable_oaca and not oaca:
        raise ValueError("OACA OFF is only valid for a V3 OACA checkpoint")
    # Older Stage 2 checkpoints used midpoint ownership and carry no policy field.
    reference_policy = spec.get("oaca", {}).get("reference_policy", "midpoint") if spec is not None else "midpoint"
    last_memory_depth = 0 if reference_policy == "next_active" else 1
    context_cache = ContextCache() if oaca and not disable_oaca and use_oaca_cache else None

    count = bank.num_frames
    device = generator.device
    first = initial_depth(count, config.max_active_frames)
    schedule = config.schedule()
    end_step = schedule.end_step(first)
    channels = bank.latent.shape[0]
    cells = bank.canvas_size[0] * bank.canvas_size[1]
    state = torch.empty((1, channels, count, *bank.canvas_size), device=device, dtype=torch.float32)
    state.normal_(generator=generator)
    initialized = torch.zeros(count, dtype=torch.bool)
    y1, x1, y2, x2 = bank.box

    window_calls = 0
    executed_steps = 0
    reference_counts_by_depth: dict[str, int] = {}
    oaca_bypass_windows = 0
    oaca_windows = 0
    oaca_first: dict[str, dict[str, float]] | None = None
    oaca_last: dict[str, dict[str, float]] | None = None

    for depth in range(first, -1, -1):
        stride = 1 << depth
        ids = active_ids(count, depth)
        new_ids = tuple(frame for frame in ids if not initialized[frame])
        if new_ids:
            state[0, :, new_ids, y1:y2, x1:x2] = bank.latent[:, new_ids].to(state)
            initialized[list(new_ids)] = True
        active = state[:, :, ::stride]
        k = len(ids)
        start_step, stop_step = schedule.depth_bounds(first, depth)
        if start_step == stop_step:
            continue

        depth_context = None
        if oaca and not disable_oaca and depth >= last_memory_depth:
            depth_context = build_context(bank, ids, ids, policy=reference_policy, active_gap=stride)
        windows = []
        weight_sum = torch.zeros(k, dtype=torch.float32)
        for start, stop in window_ranges(k, config.window_size, config.window_overlap):
            weights = window_weights(start, stop, k, config.window_overlap)
            weight_sum[start:stop] += weights
            observation_context = depth_context.window(start, stop) if depth_context is not None else None
            windows.append((start, stop, weights.to(device).view(-1, 1, 1), observation_context))
        reference_counts_by_depth[str(depth)] = sum(
            sum(len(values) for values in context.references.values())
            for _, _, _, context in windows
            if context is not None
        )
        if not (weight_sum > 0).all():
            raise RuntimeError("Incomplete active window coverage")
        divisor = weight_sum.to(device).view(-1, 1, 1)
        sigmas = torch.tensor(schedule.sigmas(start_step, ids, first), device=device, dtype=torch.float32)

        for step in range(start_step, stop_step):
            next_sigmas = torch.tensor(
                schedule.sigmas(step + 1, ids, first),
                device=device,
                dtype=torch.float32,
            )
            full = prepare_joint_input(model, bank, active, ids, sigmas)
            accumulated = state.new_zeros((k, cells, channels))
            for start, stop, weight, observation_context in windows:
                window = (
                    full
                    if observation_context is None and stop - start == k
                    else prepare_joint_input(
                        model,
                        bank,
                        active[:, :, start:stop],
                        ids[start:stop],
                        sigmas[start:stop],
                        observation_context=observation_context,
                    )
                )
                probe = (
                    oaca
                    and observation_context is not None
                    and start == 0
                    and (oaca_first is None or (depth == last_memory_depth and step == stop_step - 1))
                )
                captured: dict[int, dict[str, Tensor]] = {}
                predictions = []
                for prompt_index, (context, mask) in enumerate(prompts):
                    predictions.append(
                        predict_joint(
                            model,
                            window,
                            context,
                            mask,
                            prompt_sigma=config.prompt_sigma,
                            disable_oaca=disable_oaca,
                            oaca_cache=context_cache,
                            oaca_stats=captured if probe and prompt_index == 0 else None,
                        ).float()
                    )
                if captured:
                    serial = {
                        str(block): {name: float(value.item()) for name, value in values.items()}
                        for block, values in captured.items()
                    }
                    if oaca_first is None:
                        oaca_first = serial
                    if depth == last_memory_depth and step == stop_step - 1:
                        oaca_last = serial
                if oaca:
                    if observation_context is None or not observation_context.valid_count:
                        oaca_bypass_windows += 1
                    else:
                        oaca_windows += 1
                window_calls += 1
                velocity = guider.calculate(
                    predictions[0],
                    predictions[1] if len(predictions) == 2 else 0.0,
                    0.0,
                    0.0,
                )
                if not torch.isfinite(velocity).all():
                    raise FloatingPointError(
                        f"Non-finite velocity at step {step}, depth {depth}, window {start}:{stop}"
                    )
                accumulated[start:stop].addcmul_(velocity.view(stop - start, cells, channels), weight)
            blended = accumulated.div_(divisor).view(1, k * cells, channels)
            active.copy_(step_active(model, full, blended, next_sigmas))
            if not torch.isfinite(active).all():
                raise FloatingPointError(f"Non-finite Euler result at step {step}, depth {depth}")
            if not torch.equal(active[0, :, :, y1:y2, x1:x2], bank.latent[:, :count:stride].to(device)):
                raise RuntimeError(f"Observation drift at step {step}, depth {depth}")
            sigmas = next_sigmas
            executed_steps += 1
            print(
                f"Joint step {step + 1}/{end_step}, depth {depth}, active {k}, windows {len(windows)}",
                flush=True,
            )

    if sigmas.count_nonzero() or not initialized.all():
        raise RuntimeError("Some Active latents did not complete their denoising cycle")
    if stats is not None:
        if oaca:
            stats.update(memory_reference_policy=reference_policy, complete_observation_latents=bank.observed_frames)
        stats.update(
            initial_depth=first,
            depth_zero_denoising_steps=config.denoising_steps,
            global_denoising_steps=end_step,
            window_prediction_calls=window_calls,
            dit_forward_calls=window_calls * len(prompts),
            executed_joint_steps=executed_steps,
            oaca_reference_count_by_depth=reference_counts_by_depth,
            oaca_windows=oaca_windows,
            oaca_bypass_windows=oaca_bypass_windows,
            oaca_cache_enabled=context_cache is not None,
            oaca_first=oaca_first,
            oaca_last=oaca_last,
        )
    return state
