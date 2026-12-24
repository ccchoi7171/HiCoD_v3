"""Stage 1 schedule over one globally ordered, immutable source split."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
from functools import partial
from itertools import islice
from pathlib import Path

import torch
import torch.distributed as dist

from hicod.schedule import ltx_sigmas
from models.lora import validate_stage_lora
from models.ltx import LTXVideo, project_path
from training.data import inspect_contents, read_conditions
from training.index import (
    Sample,
    build_index,
    select_subset,
    training_subset,
)
from training.input_source import check_input_sources, input_source, signature_data
from training.masking import sample_mask
from training.runtime import (
    checkpoint_due,
    claim_output,
    prefetch,
    publish_checkpoint_alias,
    record_event,
    timestamp,
)
from training.stage1.active import (
    Decoded,
    forward_loss,
    prepare,
    read_draw,
)
from training.stage1.noise import check_schedule
from training.stage1.sampling import simulate
from training.stage1.validation import check_validation, evaluate, validation_spec
from training.stage2.source_cache import (
    CachedSample,
    build_stage1_source_index,
    inspect_stage1_source_contents,
)
from training.trainer import accumulated_step, load_lora, resume, save_checkpoint
from training.validation import validate_checkpoint, validation_schedule


def _check_config(cfg: dict) -> None:
    if cfg.get("stage") != "stage1" or cfg["spatial_mask"]["canvas_size"] != 768:
        raise ValueError("Stage 1 requires its own 768px configuration")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**63:
        raise ValueError("Expected a nonnegative 63-bit seed")
    check_input_sources(cfg)
    for name in (
        "epochs",
        "batch_size",
        "gradient_accumulation_steps",
        "active_count",
        "long_min_stride",
        "long_repeats",
        "save_every_samples",
        "log_every",
        "validate_every_epochs",
    ):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"Expected positive integer {name}")
    if cfg.get("render_on_error", "stop") not in ("stop", "skip"):
        raise ValueError("render_on_error must be stop or skip")
    if type(cfg.get("render_timeout", 600)) is not int or cfg.get("render_timeout", 600) < 1:
        raise ValueError("Expected positive integer render_timeout")
    if type(cfg["cpu_prefetch"]) is not bool or type(cfg["gradient_checkpointing"]) is not bool:
        raise ValueError("cpu_prefetch and gradient_checkpointing must be true or false")
    if (cfg["active_count"], cfg["long_min_stride"]) != (16, 2):
        raise ValueError("Stage 1 requires 16 actives and minimum Long stride 2")
    for name in ("validation_limit", "short_limit", "long_limit"):
        if type(cfg[name]) is not int or cfg[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not 0 <= cfg["prompt_sigma"] <= 1 or not 0 <= cfg["caption_dropout"] <= 1:
        raise ValueError("prompt_sigma and caption_dropout must lie in [0,1]")
    for key in ("learning_rate", "final_learning_rate", "max_grad_norm", "weight_decay"):
        if not math.isfinite(cfg[key]) or cfg[key] < 0 or (key != "weight_decay" and cfg[key] == 0):
            raise ValueError(f"Invalid {key}")
    if cfg["final_learning_rate"] > cfg["learning_rate"]:
        raise ValueError("final_learning_rate must not exceed learning_rate")
    check_schedule(cfg.get("schedule"))
    validate_stage_lora(cfg.get("lora", {}))
    obsolete = {"save_every", "validations_per_epoch", "early_stopping", "overfit_manifest"} & cfg.keys()
    if obsolete:
        raise ValueError(f"Obsolete Stage 1 settings: {sorted(obsolete)}")
    sample_mask(random.Random(0), cfg["spatial_mask"])


def _epoch(samples: Sequence[Sample | CachedSample], cfg: dict, epoch: int) -> list[tuple[Sample | CachedSample, int]]:
    draws = [(s, i) for s in samples for i in range(cfg["long_repeats"] if s.subset == "longvideos" else 1)]
    random.Random(f"order/{cfg['seed']}/{epoch}").shuffle(draws)
    return draws


def _inputs(draws: Sequence[tuple[Sample | CachedSample, int]], cfg: dict, epoch: int) -> Iterator[Decoded]:
    """Overlap at most one CPU read with GPU work, preserving exact draw order."""

    def load(draw: tuple[Sample | CachedSample, int]) -> Decoded:
        sample, repeat = draw
        try:
            return read_draw(sample, cfg, epoch=epoch, repeat=repeat)
        except Exception as error:
            error.add_note(f"Stage 1 sample {sample.subset}/{sample.id}, epoch {epoch}, repeat {repeat}")
            raise

    yield from prefetch(draws, load, cfg["cpu_prefetch"])


def _rank_world() -> tuple[int, int]:
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


@contextmanager
def _writer() -> Iterator[bool]:
    """Propagate rank-zero validation and I/O errors before the next collective."""
    rank, world = _rank_world()
    status: list[str | None] = [None]
    try:
        yield rank == 0
    except Exception as exc:
        status[0] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if world > 1:
            dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
        raise RuntimeError(f"Stage 1 rank zero failed: {status[0]}")


def _step(model, params, optimizer, inputs, count, cfg, empty_prompt, profile):
    device = model.device
    rank, world = _rank_world() if optimizer is not None else (0, 1)
    local_count = len(range(rank, count, world))
    cuda = device.type == "cuda"
    if profile and cuda:
        torch.cuda.reset_peak_memory_stats(device)
    tick = timestamp(device, profile)
    samples = []

    def losses() -> Iterator[torch.Tensor]:
        for draw in islice(inputs, local_count):
            info = draw.info
            try:
                example = prepare(model, draw, empty_prompt=empty_prompt, profile=profile)
                start = timestamp(device, profile)
                loss = forward_loss(model, example, cfg)
                forward = timestamp(device, profile)
                yield loss
                if profile:
                    example.info.update(
                        forward_s=forward - start,
                        backward_s=timestamp(device, profile) - forward,
                        loss=loss.item(),
                    )
                samples.append(example.info)
            except Exception as error:
                error.add_note(f"Stage 1 sample {info['subset']}/{info['id']}, repeat {info['repeat']}")
                raise

    from training.metrics import update_metrics

    with update_metrics(optimizer, model, profile) as metrics:
        loss, norm, _ = accumulated_step(
            params, optimizer, losses(), local_count, cfg["max_grad_norm"], global_count=count if world > 1 else None
        )
    if world > 1 and profile:
        shards: list[list[dict]] = [[] for _ in range(world)]
        dist.all_gather_object(shards, samples)
        samples = [shards[i % world][i // world] for i in range(count)]
    return {
        "loss": loss,
        "grad_norm": norm,
        "samples": samples,
        "effective_batch": count,
        "seconds": timestamp(device, profile) - tick,
        "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0,
        **metrics,
    }


def _signature(cfg: dict, fingerprint: str) -> dict:
    # Epoch budget determines the LR horizon and therefore belongs to the
    # exact resume contract. Logging and device placement do not.
    mutable = {"output_dir", "resume", "log_every", "device", "cpu_prefetch", "render_on_error", "render_timeout"}
    settings = {k: v for k, v in cfg.items() if k not in mutable}
    settings["ltx_sigmas"] = ltx_sigmas()
    settings["data"] = signature_data(cfg)
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    digest.update(project_path(cfg["base_config"]).read_bytes())
    return {
        "stage": "stage1",
        # A discrete K/W cursor cannot replay continuous per-group draws.
        "version": 6,
        "world_size": _rank_world()[1],
        "seed": cfg["seed"],
        "index": fingerprint,
        "config": digest.hexdigest(),
    }


def _linear_scheduler(optimizer, *, total_updates: int, initial: float, final: float):
    """Decay after each optimizer update, reaching ``final`` after the run."""
    if total_updates < 1 or not 0 < final <= initial:
        raise ValueError("Expected positive updates and 0 < final LR <= initial LR")
    ratio = final / initial

    def factor(completed: int) -> float:
        return 1.0 + (ratio - 1.0) * min(completed, total_updates) / total_updates

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _optimizer(params, cfg: dict, total_updates: int):
    """Build the exact AdamW and update-count based linear schedule used by Stage 1."""
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = _linear_scheduler(
        optimizer,
        total_updates=total_updates,
        initial=cfg["learning_rate"],
        final=cfg["final_learning_rate"],
    )
    return optimizer, scheduler


def _train(cfg, model, params, empty_prompt, training, held_out, report, output):
    rank, world = _rank_world()
    accum = cfg["batch_size"] * cfg["gradient_accumulation_steps"] * world
    per_epoch = len(_epoch(training, cfg, 0))
    updates = math.ceil(per_epoch / accum)
    total_updates = updates * cfg["epochs"]
    data_spec = _signature(cfg, report["fingerprint"])
    if world > 1:
        signatures = [None] * world
        dist.all_gather_object(signatures, (data_spec, cfg["epochs"], cfg["resume"]))
        if any(sig != signatures[0] for sig in signatures):
            raise ValueError("All ranks must use the same training data, settings and resume point")
        with torch.no_grad():
            for param in params:
                dist.broadcast(param, src=0)
    optimizer, scheduler = _optimizer(params, cfg, total_updates)
    step = 0
    state: dict = {
        "epoch": 0,
        "next_sample": 0,
        "completed_samples": 0,
        "best": None,
        "history": [],
    }
    validation_after_samples = validation_schedule(cfg, held_out, per_epoch)
    if held_out:
        state["validation"] = validation_spec(cfg, held_out)
    if cfg["resume"]:
        step = resume(
            project_path(cfg["resume"]),
            optimizer,
            model.device,
            data_spec,
            stage_state=state,
        )
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        if world > 1:
            py_rng, cpu_rng, cuda_rng = state["rank_rng"][rank]
            random.setstate(py_rng)
            torch.set_rng_state(cpu_rng)
            if model.device.type == "cuda":
                torch.cuda.set_rng_state(cuda_rng, model.device)
        if (
            not 0 <= state["epoch"] <= cfg["epochs"]
            or (state["epoch"] == cfg["epochs"] and (state["next_sample"] or "validation_id" not in state))
            or not 0 <= state["next_sample"] < per_epoch
            or state["next_sample"] % accum
            or step != state["epoch"] * updates + state["next_sample"] // accum
            or state["completed_samples"] != state["epoch"] * per_epoch + state["next_sample"]
            or scheduler.last_epoch != step
        ):
            raise ValueError("Invalid checkpoint cursor or epoch budget exhausted")
    log = output / "train.jsonl"
    split_path = output / "split.json"
    with _writer() as writer:
        if writer:
            from training.metrics import save_config

            save_config(output, cfg)
            if split_path.exists():
                if json.loads(split_path.read_text()) != report["members"]:
                    raise ValueError("Recorded split and index disagree")
            else:
                with split_path.open("x") as f:
                    json.dump(report["members"], f)
            record_event(
                log,
                event="setup",
                config=cfg,
                signature=data_spec,
                resumed_step=step,
                completed_samples=state["completed_samples"],
                epoch=state["epoch"],
                next_sample=state["next_sample"],
                pending_validation=state.get("pending_validation", False),
                pending_render=state.get("pending_render", False),
                samples_per_epoch=per_epoch,
                effective_batch=accum,
                updates_per_epoch=updates,
                total_updates=total_updates,
                validation_after_samples=validation_after_samples,
                validate_every_epochs=cfg["validate_every_epochs"],
                checkpoint_every_samples=cfg["save_every_samples"],
            )

    def finish_validation() -> None:
        validate_checkpoint(
            model,
            held_out,
            cfg,
            output,
            state,
            step,
            evaluate=evaluate,
            record=record_event,
            publish=publish_checkpoint_alias,
        )

    def save_canonical(name: str, *, validation_due: bool) -> None:
        started = timestamp(model.device, True)
        state.update(scheduler=scheduler.state_dict(), scaler=None, python_rng=random.getstate())
        path = output / f"{name}.safetensors"
        if validation_due:
            state["pending_validation"] = True
        token = save_checkpoint(path, model, optimizer, step, model.device, data_spec, stage_state=state)
        latest = output / "last.safetensors"
        if path != latest:
            publish_checkpoint_alias(path, latest)
        if not state["next_sample"] and name.startswith("sample_"):
            publish_checkpoint_alias(path, output / f"epoch_{state['epoch']:03d}.safetensors")
        record_event(
            log,
            event="checkpoint",
            checkpoint_s=timestamp(model.device, True) - started,
            epoch_s=timestamp(model.device, True) - epoch_started if not state["next_sample"] and full_epoch else None,
            path=(
                path.relative_to(project_path(".")).as_posix()
                if path.is_relative_to(project_path("."))
                else path.as_posix()
            ),
            step=step,
            epoch=state["epoch"],
            next_sample=state["next_sample"],
            completed_samples=state["completed_samples"],
            latest="last.safetensors",
            pending_validation=validation_due,
            run_id=token,
        )
        if validation_due:
            state["validation_id"] = token
            finish_validation()

    if "validation_id" in state:
        with _writer() as writer:
            if writer:
                finish_validation()

    for epoch in range(state["epoch"], cfg["epochs"]):
        epoch_started = timestamp(model.device, True)
        full_epoch = state["next_sample"] == 0
        draws = _epoch(training, cfg, epoch)
        for start in range(state["next_sample"], per_epoch, accum):
            group = draws[start : start + accum]
            step += 1
            end = start + len(group)
            previous_samples = state["completed_samples"]
            applied_lr = optimizer.param_groups[0]["lr"]
            profile = step == 1 or step % cfg["log_every"] == 0 or end == per_epoch
            stats = _step(
                model,
                params,
                optimizer,
                _inputs(group[rank::world], cfg, epoch),
                len(group),
                cfg,
                empty_prompt,
                profile,
            )
            scheduler.step()
            state.update(
                epoch=epoch + int(end == per_epoch),
                next_sample=end % per_epoch,
                completed_samples=previous_samples + len(group),
            )
            if profile and rank == 0:
                record_event(
                    log,
                    event="train",
                    step=step,
                    epoch=epoch,
                    next_sample=state["next_sample"],
                    lr=applied_lr,
                    next_lr=scheduler.get_last_lr()[0],
                    completed_samples=state["completed_samples"],
                    **stats,
                )
            epoch_end = end == per_epoch
            validation_due = epoch_end and state["completed_samples"] in validation_after_samples
            if validation_due:
                optimizer.zero_grad(set_to_none=True)
            periodic = checkpoint_due(previous_samples, state["completed_samples"], cfg["save_every_samples"])
            if periodic or epoch_end:
                if world > 1:
                    gpu_rng = torch.cuda.get_rng_state(model.device) if model.device.type == "cuda" else None
                    state["rank_rng"] = [None] * world
                    dist.all_gather_object(state["rank_rng"], (random.getstate(), torch.get_rng_state(), gpu_rng))
                with _writer() as writer:
                    if writer:
                        name = f"sample_{state['completed_samples']:09d}" if periodic else f"epoch_{state['epoch']:03d}"
                        save_canonical(name, validation_due=validation_due)


@contextmanager
def _training_session(cfg: dict, output: Path) -> Iterator[None]:
    """Under torchrun, bind the local device before any NCCL collective or model allocation."""
    launch = int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized()
    if launch:
        cuda = torch.device(cfg["device"]).type == "cuda"
        if cuda:
            local = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local)
            cfg["device"] = f"cuda:{local}"
        # The other ranks wait while rank zero does a full held-out evaluation.
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=3))
    try:
        with ExitStack() as stack:
            with _writer() as writer:
                if writer:
                    stack.enter_context(claim_output(output, cfg["resume"]))
            yield
    finally:
        if launch:
            dist.destroy_process_group()


def run(
    cfg: dict,
    *,
    check_data: bool = False,
    simulate_count: int | None = None,
    dry_run: bool = False,
    validate: bool = False,
    allow_partial: bool = False,
    selected: list[str] | None = None,
    diagnose: bool = False,
    inference_steps: int = 0,
) -> None:
    """Only the default action can write checkpoints or construct an optimizer."""
    _check_config(cfg)
    if sum((check_data, dry_run, validate, simulate_count is not None)) > 1:
        raise ValueError("Choose exactly one verification action")
    if allow_partial and not (check_data or dry_run or validate):
        raise ValueError("Partial data can only be used for verification")
    if selected and not allow_partial:
        raise ValueError("--sample requires --allow-partial")
    if inference_steps < 0 or ((diagnose or inference_steps) and not validate):
        raise ValueError("Diagnostics and positive inference steps require --validate")
    if simulate_count is not None:
        record_event(None, event="simulation", **simulate(cfg, simulate_count))
        return
    samples: Sequence[Sample | CachedSample]
    if any(input_source(cfg, subset) == "latent" for subset in ("121f", "longvideos")):
        mixed, report = build_stage1_source_index(cfg, partial=allow_partial, selected=selected)
        samples = mixed
        inspect = partial(inspect_stage1_source_contents, mixed, cfg, selected=bool(selected))
    else:
        rgb, report = build_index(cfg, partial=allow_partial, selected=selected)
        samples = rgb
        inspect = partial(inspect_contents, rgb, cfg, selected=bool(selected))
    world = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
    training = training_subset(samples, cfg)
    selected_samples = len(_epoch(training, cfg, 0))
    plan = {}
    for name in ("splits", "usable_splits"):
        split = report[name]
        n = split["121f"]["train"] + cfg["long_repeats"] * split["longvideos"]["train"]
        plan[name] = {
            "samples": n,
            "updates": math.ceil(n / (cfg["batch_size"] * cfg["gradient_accumulation_steps"] * world)),
        }
    plan["selected"] = {
        "samples": selected_samples,
        "updates": math.ceil(selected_samples / (cfg["batch_size"] * cfg["gradient_accumulation_steps"] * world)),
    }
    record_event(
        None,
        event="inventory",
        **{k: v for k, v in report.items() if k != "members"},
        epoch_plan=plan,
    )
    if check_data:
        rows = inspect()
        record_event(None, event="content_check", inspected=len(rows), samples=rows)
        return
    if selected and any(s.split != ("validation" if validate else "train") for s in samples):
        raise ValueError("Named samples must belong to the requested split. Test IDs are excluded.")
    held_out = select_subset(samples, "validation", cfg["validation_limit"], cfg["seed"])
    if dry_run and not selected:
        training = select_subset(training, "train", 1, cfg["seed"])
    if not validate and not training:
        raise ValueError("Missing complete Stage 1 training inputs")
    if not held_out and (validate or (not dry_run and cfg.get("render_validation"))):
        raise ValueError("Validation and rendering require a nonempty validation split")
    output = project_path(cfg["output_dir"])
    if (
        cfg["resume"]
        and not (dry_run or validate)
        and project_path(cfg["resume"]).parent == output
        and project_path(cfg["resume"]).name != "last.safetensors"
    ):
        raise ValueError("Use last.safetensors for in-place resume, or choose an empty output directory")
    validation = check_validation(cfg, held_out, selected=bool(selected)) if validate else None
    with nullcontext() if dry_run or validate else _training_session(cfg, output):
        _execute(cfg, training, held_out, report, output, dry_run, validation, diagnose, inference_steps)


def _execute(cfg, training, held_out, report, output, dry_run, validation, diagnose, inference_steps):
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats()
    start = timestamp(device, True)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = LTXVideo(cfg["base_config"], device=device, precision=cfg["precision"], lora=cfg["lora"])
    if validation is not None:
        model.eval()
        model.load_transformer(adapter_path=cfg["resume"]).requires_grad_(False)
        result = evaluate(model, held_out, cfg, diagnose=diagnose, inference_steps=inference_steps)
        record_event(
            None,
            event="validation",
            checkpoint=cfg["resume"],
            **validation,
            **result,
            seconds=timestamp(device, True) - start,
            peak_gib=torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0,
        )
        return

    empty_prompt = None
    if cfg["caption_dropout"]:
        empty_prompt = model.encode_text("")
        model.release_auxiliaries()
    trainable = load_lora(model, cfg["resume"])
    base = model.load_transformer().get_base_model()
    base.set_gradient_checkpointing(cfg["gradient_checkpointing"])
    params = list(trainable.values())
    # Initialize the frozen connector before restoring the training RNG.
    first = training[0]
    first.assert_unchanged()
    model.connect_text({k: v[None] for k, v in read_conditions(first.condition, first.id).items()})
    record_event(
        None,
        event="ready",
        load_s=timestamp(device, True) - start,
        trainable=sum(p.numel() for p in params),
        lora=model.strategy_config.lora.model_dump(),
        gradient_checkpointing=base._enable_gradient_checkpointing,
        prompt_sigma=cfg["prompt_sigma"],
        caption_dropout=cfg["caption_dropout"],
    )
    if dry_run:
        inputs = _inputs([(sample, 0) for sample in training], cfg, 0)
        for _ in training:
            try:
                result = _step(model, params, None, inputs, 1, cfg, empty_prompt, True)
                if not result["grad_norm"] or any(p.grad is None for p in params):
                    raise RuntimeError("Expected connected LoRA gradients and a positive total norm")
            finally:
                model.zero_grad(set_to_none=True)
            record_event(
                None,
                event="dry_run",
                **result,
                optimizer_steps=0,
                gradients_cleared=all(p.grad is None for p in params),
            )
        return
    _train(cfg, model, params, empty_prompt, training, held_out, report, output)
