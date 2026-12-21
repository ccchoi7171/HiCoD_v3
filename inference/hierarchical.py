"""Hierarchical inference on a single global timeline, with windowed velocity prediction."""

from dataclasses import dataclass

import torch
from ltx_core.components.guiders import MultiModalGuider
from torch import Tensor

from hicod.context import build_context
from hicod.denoising import step_active
from hicod.dit import predict_joint, prepare_joint_input
from hicod.memory import ObservationMemoryBank, build_observation_memory
from hicod.oaca import ContextCache
from hicod.schedule import (
    V2Schedule,
    active_ids,
    birth_depth,
    depth_bounds,
    initial_depth,
    linear_sigma_values,
    schedule_end,
    window_ranges,
)
from models.ltx import LTXVideo


@dataclass(frozen=True)
class JointConfig:
    max_active_frames: int
    window_size: int
    window_overlap: int
    insertion_interval: int
    denoising_steps: int
    noise_schedule: str
    blending: str
    prompt_sigma: float
    schedule_version: str = "legacy"
    waiting_step: int = 30

    def __post_init__(self) -> None:
        for key in ("max_active_frames", "window_size", "denoising_steps"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.insertion_interval) is not int or self.insertion_interval < 0:
            raise ValueError("insertion_interval must be a nonnegative integer")
        if self.window_size != self.max_active_frames:
            raise ValueError("window_size must equal max_active_frames")
        if type(self.window_overlap) is not int or not 0 <= 2 * self.window_overlap <= self.window_size:
            raise ValueError("Pairwise blending requires integer window_overlap between 0 and half the window size")
        if self.noise_schedule != "linear" or self.blending != "linear_velocity":
            raise ValueError("Expected noise_schedule=linear and blending=linear_velocity")
        if type(self.prompt_sigma) not in (float, int) or not 0 <= self.prompt_sigma <= 1:
            raise ValueError("prompt_sigma must be in [0, 1]")
        if self.schedule_version not in ("legacy", "v2"):
            raise ValueError("schedule_version must be legacy or v2")
        if self.schedule_version == "legacy" and self.insertion_interval < 1:
            raise ValueError("Legacy inference requires a positive insertion_interval")
        if self.schedule_version == "v2" and self.denoising_steps != 30:
            raise ValueError("V2 inference uses one equal 30-step cycle per latent")
        if self.schedule_version == "v2" and self.insertion_interval > self.denoising_steps:
            raise ValueError("V2 insertion_interval cannot exceed the latent cycle")
        if self.schedule_version == "v2" and self.max_active_frames > 16:
            raise ValueError("V2 inference supports at most 16 simultaneous Active latents")
        if self.schedule_version == "v2" and (
            type(self.waiting_step) is not int or not 1 <= self.waiting_step <= self.denoising_steps
        ):
            raise ValueError("waiting_step must lie in [1, denoising_steps]")


def linear_sigmas(
    step: int, end_step: int, birth_depths: Tensor, insertion_interval: int, denoising_steps: int
) -> Tensor:
    """Remaining fraction of each active's lifetime. No scheduler shift."""
    values = linear_sigma_values(
        step, end_step, tuple(int(value) for value in birth_depths.tolist()), insertion_interval, denoising_steps
    )
    return torch.tensor(values, device=birth_depths.device, dtype=torch.float32)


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
def _denoise_common(
    model: LTXVideo,
    bank: ObservationMemoryBank,
    contexts: Tensor,
    masks: Tensor,
    guider: MultiModalGuider,
    generator: torch.Generator,
    config: JointConfig,
    *,
    v2: bool,
    disable_oaca: bool = False,
    use_oaca_cache: bool = True,
    stats: dict[str, object] | None = None,
) -> Tensor:
    """Run one shared coordinate/window loop with the selected clock policy."""
    prompts = list(zip(contexts.split(1), masks.split(1), strict=True))
    if len(prompts) != 1 + int(guider.do_unconditional_generation()):
        raise ValueError("Expected one positive context and a negative context only for CFG")
    count = bank.num_frames
    # Older adapters were fitted with separate clocks for Memory and Active edges.
    spec = getattr(model, "stage2_spec", None)
    oaca = isinstance(spec, dict) and spec.get("architecture") == "hicod_oaca"
    local_time = spec is None or oaca or spec["version"] >= 3
    context_cache = ContextCache() if oaca and not disable_oaca and use_oaca_cache else None
    device = generator.device
    first = initial_depth(count, config.max_active_frames)
    interval, steps = config.insertion_interval, config.denoising_steps
    schedule = V2Schedule(steps, interval, config.waiting_step) if v2 else None
    end_step = schedule.end_step(first) if schedule is not None else schedule_end(first, interval, steps)
    window_calls = 0
    channels = bank.latent.shape[0]
    cells = bank.canvas_size[0] * bank.canvas_size[1]
    # Keep integration and blending in FP32. LTX casts model inputs to its configured precision.
    state = torch.empty((1, channels, count, *bank.canvas_size), device=device, dtype=torch.float32)
    if v2:
        # One chronological draw is both the state and the stable per-ID noise
        # bank used by insertion ablations; no duplicate full canvas is kept.
        state.normal_(generator=generator)
    initialized = torch.zeros(count, dtype=torch.bool)
    births = torch.full((count,), -1, dtype=torch.long)
    y1, x1, y2, x2 = bank.box
    executed_steps = 0
    skipped_steps = 0
    reference_counts_by_depth: dict[str, int] = {}
    oaca_bypass_windows = 0
    oaca_windows = 0
    oaca_first: dict[str, dict[str, float]] | None = None
    oaca_last: dict[str, dict[str, float]] | None = None
    for depth in range(first, -1, -1):
        stride = 1 << depth
        ids = active_ids(count, depth)
        if v2:
            new_ids = tuple(frame for frame in ids if not initialized[frame])
            if new_ids:
                state[0, :, new_ids, y1:y2, x1:x2] = bank.latent[:, new_ids].to(state)
                initialized[list(new_ids)] = True
                births[list(new_ids)] = depth
        else:
            # Preserve the exact legacy draw order and strided normal_ calls.
            new = slice(0, count, stride) if depth == first else slice(stride, count, 2 * stride)
            births[new] = depth
            state[:, :, new].normal_(generator=generator)
            state[0, :, new, y1:y2, x1:x2] = bank.latent[:, new]
        active = state[:, :, ::stride]
        birth_depths = torch.tensor([birth_depth(i, first) for i in ids], dtype=torch.long)
        k = len(ids)
        if schedule is None:
            start_step, stop_step = depth_bounds(first, depth, interval, steps)
        else:
            start_step, stop_step = schedule.depth_bounds(first, depth)
            if start_step == stop_step:
                # K=0 births all frames together; coarser layouts exist only
                # to initialize IDs and must not allocate unused Memory packs.
                continue
        # The global active set and all references are immutable until the next insertion.
        windows = []
        weight_sum = torch.zeros(k, dtype=torch.float32)
        for start, stop in window_ranges(k, config.window_size, config.window_overlap):
            weights = window_weights(start, stop, k, config.window_overlap)
            weight_sum[start:stop] += weights
            legacy_memory = (
                build_observation_memory(
                    bank,
                    depth,
                    ids,
                    ids[start:stop],
                    device,
                )
                if depth and spec is not None and not oaca
                else None
            )
            observation_context = (
                build_context(bank, ids, ids[start:stop])
                if depth and oaca and not disable_oaca
                else None
            )
            windows.append((start, stop, weights.to(device).view(-1, 1, 1), legacy_memory, observation_context))
        reference_counts_by_depth[str(depth)] = sum(
            sum(len(values) for values in observation_context.references.values())
            for _, _, _, _, observation_context in windows
            if observation_context is not None
        )
        if not (weight_sum > 0).all():
            raise RuntimeError("Incomplete active window coverage")
        divisor = weight_sum.to(device).view(-1, 1, 1)
        if schedule is None:
            sigmas = linear_sigmas(start_step, end_step, birth_depths, interval, steps)
        else:
            sigmas = torch.tensor(schedule.sigmas(start_step, ids, first), device=device, dtype=torch.float32)
        moving_steps = (
            [
                step
                for step in range(start_step, stop_step)
                if schedule.sigmas(step, ids, first) != schedule.sigmas(step + 1, ids, first)
            ]
            if schedule is not None
            else list(range(start_step, stop_step))
        )
        last_moving_step = moving_steps[-1] if moving_steps else None
        for step in range(start_step, stop_step):
            next_sigmas = (
                linear_sigmas(step + 1, end_step, birth_depths, interval, steps)
                if schedule is None
                else torch.tensor(schedule.sigmas(step + 1, ids, first), device=device, dtype=torch.float32)
            )
            if schedule is not None and torch.equal(sigmas, next_sigmas):
                skipped_steps += 1
                sigmas = next_sigmas
                continue
            full = prepare_joint_input(model, bank, active, ids, sigmas, local_time=local_time)
            accumulated = state.new_zeros((k, cells, channels))
            for start, stop, weight, memory, observation_context in windows:
                window = (
                    full
                    if memory is None and observation_context is None and stop - start == k
                    else prepare_joint_input(
                        model,
                        bank,
                        active[:, :, start:stop],
                        ids[start:stop],
                        sigmas[start:stop],
                        memory,
                        observation_context=observation_context,
                        local_time=local_time,
                        time_stride=stride,
                    )
                )
                probe = (
                    oaca
                    and observation_context is not None
                    and start == 0
                    and (oaca_first is None or (depth == 1 and step == last_moving_step))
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
                    if depth == 1 and step == last_moving_step:
                        oaca_last = serial
                if oaca:
                    if observation_context is None or not observation_context.valid_count:
                        oaca_bypass_windows += 1
                    else:
                        oaca_windows += 1
                window_calls += 1
                velocity = guider.calculate(predictions[0], predictions[1] if len(predictions) == 2 else 0.0, 0.0, 0.0)
                if not torch.isfinite(velocity).all():
                    raise FloatingPointError(
                        f"Non-finite velocity at step {step}, depth {depth}, window {start}:{stop}"
                    )
                accumulated[start:stop].addcmul_(velocity.view(stop - start, cells, channels), weight)
            # Every window has read the same snapshot. Integrate each frame only once.
            blended = accumulated.div_(divisor).view(1, k * cells, channels)
            active.copy_(step_active(model, full, blended, next_sigmas))
            if not torch.isfinite(active).all():
                raise FloatingPointError(f"Non-finite Euler result at step {step}, depth {depth}")
            if not torch.equal(active[0, :, :, y1:y2, x1:x2], bank.latent[:, :count:stride].to(device)):
                raise RuntimeError(f"Observation drift at step {step}, depth {depth}")
            sigmas = next_sigmas
            executed_steps += 1
            print(f"Joint step {step + 1}/{end_step}, depth {depth}, active {k}, windows {len(windows)}", flush=True)
    if (births < 0).any() or sigmas.count_nonzero() or (v2 and not initialized.all()):
        raise RuntimeError("Incomplete joint convergence")
    if stats is not None:
        stats.update(
            initial_depth=first,
            depth_zero_denoising_steps=steps,
            global_denoising_steps=end_step,
            window_prediction_calls=window_calls,
            dit_forward_calls=window_calls * len(prompts),
            executed_joint_steps=executed_steps,
            skipped_waiting_steps=skipped_steps,
            oaca_reference_count_by_depth=reference_counts_by_depth,
            oaca_windows=oaca_windows,
            oaca_bypass_windows=oaca_bypass_windows,
            oaca_cache_enabled=context_cache is not None,
            oaca_first=oaca_first,
            oaca_last=oaca_last,
        )
    return state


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
    """Dispatch legacy V1 or the shared equal-cycle Stage 1/V3 sampler."""
    spec = getattr(model, "stage2_spec", None)
    oaca = isinstance(spec, dict) and spec.get("architecture") == "hicod_oaca"
    version = spec.get("version") if isinstance(spec, dict) and not oaca else None
    if oaca and config.schedule_version != "v2":
        raise ValueError("An OACA checkpoint requires the equal-cycle hierarchical schedule")
    if version is not None and config.schedule_version == "v2":
        raise ValueError("A legacy Stage 2 checkpoint cannot use the V2 equal-cycle schedule")
    return _denoise_common(
        model,
        bank,
        contexts,
        masks,
        guider,
        generator,
        config,
        v2=config.schedule_version == "v2",
        disable_oaca=disable_oaca,
        use_oaca_cache=use_oaca_cache,
        stats=stats,
    )
