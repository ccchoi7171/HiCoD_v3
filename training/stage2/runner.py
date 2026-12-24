"""Stage 2 training over immutable source groups."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import timedelta
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

from hicod.oaca import OACAConfig, parameter_groups, trainable_manifest
from models.checkpoint import load_adapter, load_original
from models.ltx import (
    LTX_25_VIDEO_BLOCKS,
    OACA_STAGE2_ARCHITECTURE,
    LTXVideo,
    project_path,
    stage2_metadata,
)
from training.data import frame_count, inspect_contents
from training.index import (
    Sample,
    build_index,
    select_subset,
    training_subset,
)
from training.input_source import input_source, signature_data
from training.losses.factory import resolve_loss
from training.runtime import (
    checkpoint_due,
    claim_output,
    prefetch,
    publish_checkpoint_alias,
    record_event,
    timestamp,
)
from training.stage2.active import prepare, read_draw
from training.stage2.config import checked_config
from training.stage2.optimization import (
    PHASE_CONTEXT,
    PHASE_JOINT,
    backward_stage2,
    build_optimizer,
    configure_phase,
    finish_update,
    group_gradient_norms,
    install_mrs_projection,
    phase_for_update,
)
from training.stage2.sampling import (
    SamplerConfig,
    Stage2Plan,
    epoch_plans,
    simulate,
)
from training.stage2.source_cache import (
    CachedSample,
    build_cached_index,
    inspect_cached_contents,
)
from training.stage2.validation import (
    cases_for,
    descriptor,
    evaluate,
    peak,
    predict_loss,
    summarize_losses,
    validation_spec,
)
from training.trainer import (
    checkpoint_loss,
    load_mrs_projection,
    resume,
    save_checkpoint,
)
from training.validation import validate_checkpoint, validation_schedule

DEFAULT_STAGE1_ADAPTER = "outputs/v3/stage1/last.safetensors"


def _adapter(cfg: dict, *, require_training_state: bool) -> int:
    """Validate the cheap checkpoint contract before loading the 22B model."""
    stage2_path = cfg["resume"] or cfg.get("init_stage2_adapter")
    path = stage2_path or cfg["stage1_adapter"]
    if not path:
        return 0
    with safe_open(project_path(path), framework="pt") as stream:
        metadata = stream.metadata() or {}
        spec = stage2_metadata(metadata)
        if not spec and "hicod_lora" not in metadata:
            raise ValueError("Stage 1 initialization requires HiCoD LoRA metadata")
        if stage2_path:
            if not spec or spec.get("architecture") != OACA_STAGE2_ARCHITECTURE:
                raise ValueError("Only an OACA Stage 2 checkpoint can resume V3 training")
            if spec["oaca"] != cfg["oaca"] or spec["hierarchical"] != cfg["hierarchical"]:
                raise ValueError("Stage 2 OACA architecture or inference schedule differs from checkpoint")
            if cfg["resume"] and require_training_state:
                saved = checkpoint_loss(metadata)
                if saved is not None and saved != resolve_loss(cfg["loss"]):
                    raise ValueError("Stage 2 resume requires its saved loss. Use --init-stage2-adapter for a new run")
                if not project_path(path).with_suffix(".pt").is_file():
                    raise ValueError("Resuming the training objective requires the matching .pt state")
        elif spec:
            raise ValueError("Use --resume or --init-stage2-adapter for Stage 2 weights and --stage1-adapter for Stage 1")
        return int(metadata["step"]) if cfg["resume"] else 0


def _model(cfg: dict, *, validation: bool, original_stage1: bool = False):
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    start = timestamp(device, True)
    model = LTXVideo(
        cfg["base_config"],
        device=device,
        precision=cfg["precision"],
    )
    empty_prompt = None
    if cfg["caption_dropout"] and not validation:
        empty_prompt = model.encode_text("")
        model.release_auxiliaries()
    if original_stage1:
        if not validation or not cfg["resume"]:
            raise ValueError("Original Stage 1 comparison requires Stage 2 validation resume")
        with safe_open(project_path(cfg["resume"]), framework="pt") as stream:
            spec = stage2_metadata(stream.metadata() or {})
        assert spec is not None
        net = load_original(model, spec, cfg["stage1_adapter"])
    else:
        net = load_adapter(
            model,
            stage1_adapter=cfg["stage1_adapter"],
            resume=cfg["resume"] or cfg.get("init_stage2_adapter"),
            oaca=cfg["oaca"],
            hierarchical=cfg["hierarchical"],
            trainable=not validation,
        )
    base = net.get_base_model()
    base.set_gradient_checkpointing(cfg["gradient_checkpointing"] and not validation)
    model.requires_grad_(False).eval()
    net.train(not validation)
    if original_stage1:
        assert spec is not None
        record_event(
            None,
            event="ready",
            initialization=cfg["stage1_adapter"] or spec["stage1_origin"]["path"],
            comparison="original_stage1",
            gradient_checkpointing=False,
            load_s=timestamp(device, True) - start,
            parameters={},
            validation=True,
        )
        return model, {}, empty_prompt
    groups = parameter_groups(base)
    if not validation and resolve_loss(cfg["loss"]).needs_mrs_projection:
        head = install_mrs_projection(model, base)
        groups["mrs"] = [head.weight]
    grouped_ids = [id(parameter) for parameters in groups.values() for parameter in parameters]
    if len(grouped_ids) != len(set(grouped_ids)) or not all(groups.values()):
        raise RuntimeError("Stage 2 optimizer groups overlap or are empty")
    named = {id(parameter): name for name, parameter in model.named_parameters(remove_duplicate=False)}
    names = {
        key: [named.get(id(parameter), "<shared>") for parameter in parameters] for key, parameters in groups.items()
    }
    if any(parameter.dtype != torch.float32 for parameters in groups.values() for parameter in parameters):
        raise RuntimeError("Stage 2 trainable parameters must remain FP32")
    if validation:
        for parameters in groups.values():
            for parameter in parameters:
                parameter.requires_grad_(False)
    else:
        configure_phase(groups, PHASE_CONTEXT)
    manifest = trainable_manifest(base)
    if not manifest:
        raise RuntimeError("Empty Stage 2 trainable manifest")
    record_event(
        None,
        event="ready",
        initialization=cfg["resume"] or cfg.get("init_stage2_adapter") or cfg["stage1_adapter"],
        gradient_checkpointing=base._enable_gradient_checkpointing,
        load_s=timestamp(device, True) - start,
        parameters={
            key: {
                "numel": sum(p.numel() for p in params),
                "tensors": len(params),
                "dtype": sorted({str(p.dtype) for p in params}),
                "examples": names[key][:4],
            }
            for key, params in groups.items()
        },
        trainable_manifest=manifest,
        oaca=cfg["oaca"],
        validation=validation,
    )
    return model, groups, empty_prompt


def _group(
    model,
    groups,
    cfg,
    draws,
    empty_prompt,
    optimizer,
    *,
    phase,
    profile,
    disable_oaca=False,
):
    """Accumulate one local shard and perform one globally normalized update."""
    device = model.device
    if profile and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = timestamp(device, profile)
    rows = []
    settings = resolve_loss(cfg["loss"])
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    configure_phase(groups, phase)

    def load(draw):
        sample, plan = draw
        try:
            return read_draw(sample, cfg, plan, plan.seed)
        except Exception as exc:
            exc.add_note(f"Stage 2 draw {plan.seed}, {plan.sample_key}")
            raise

    valid_losses: list[float] = []
    skipped = 0
    invalid = False

    def forward_backward():
        nonlocal invalid, skipped
        for decoded in prefetch(draws, load, cfg["cpu_prefetch"]):
            example = prepare(model, decoded, cfg, empty_prompt, profile=profile)
            result, velocity = predict_loss(model, example, cfg, profile=profile, disable_oaca=disable_oaca)
            tick = timestamp(device, profile)
            eligible = result.has_supervision and (phase == PHASE_JOINT or result.has_context)
            if eligible:
                if not torch.isfinite(result.total):
                    invalid = True
                else:
                    backward_stage2(result, groups, phase=phase, mcd_weight=settings.mcd_weight)
                    valid_losses.append(float(result.total.detach()))
            else:
                skipped += 1
            if profile:
                example.info["eligible_for_update"] = eligible
                example.info["backward_s"] = timestamp(device, profile) - tick
            rows.append(example.info)
            del example, decoded, result, velocity

    from training.metrics import update_metrics

    with update_metrics(optimizer, model, profile) as metrics:
        failure = None
        try:
            forward_backward()
        except Exception as exc:
            if not dist.is_initialized():
                raise
            failure = f"rank {dist.get_rank()} {type(exc).__name__}: {exc}"
        if dist.is_initialized():
            messages: list[str | None] = [None] * dist.get_world_size()
            dist.all_gather_object(messages, failure)
            failures = [message for message in messages if message is not None]
            if failures:
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                raise RuntimeError("Stage 2 distributed draw failed: " + " | ".join(failures))
        if dist.is_initialized():
            invalid_tensor = torch.tensor(invalid, device=device, dtype=torch.uint8)
            dist.all_reduce(invalid_tensor)
            invalid = bool(invalid_tensor.item())
        if invalid:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Non-finite Stage 2 loss on at least one rank")
        update = finish_update(
            groups,
            optimizer,
            local_loss_sum=sum(valid_losses),
            local_count=len(valid_losses),
            max_norm=cfg["max_grad_norm"],
            device=device,
        )
        grad_norms = group_gradient_norms(groups) if profile else {}
    counts = torch.tensor((len(draws), skipped), dtype=torch.int64, device=device)
    if dist.is_initialized():
        dist.all_reduce(counts)
    if profile and dist.is_initialized():
        shards = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
        dist.gather_object(rows, shards, dst=0)
        if shards is not None:
            # _train shards each accumulation group by rank-strided indices.
            rows = [shard[i] for i in range(max(map(len, shards))) for shard in shards if i < len(shard)]
    summary = {}
    if profile:
        summary = summarize_losses([row["losses"] for row in rows if row["eligible_for_update"]], settings)
    return {
        **summary,
        "group_grad_norms": grad_norms,
        **metrics,
        "consumed_draws": int(counts[0]),
        "skipped_draws": int(counts[1]),
        "phase": phase,
        "samples": rows,
        "seconds": timestamp(device, profile) - start,
        **peak(device),
        **update,
    }


def _signature(cfg, report):
    mutable = {
        "stage1_adapter",
        "init_stage2_adapter",
        "resume",
        "device",
        "output_dir",
        "save_every_samples",
        "stop_after_draws",
        "log_every",
        "cpu_prefetch",
        "render_on_error",
        "render_timeout",
        "validation",  # Matched ON/OFF diagnostics do not change FM or the checkpoint score.
    }
    settings = {key: value for key, value in cfg.items() if key not in mutable}
    loss = resolve_loss(settings["loss"])
    settings["loss"] = loss.training_signature()
    if "data" in settings:
        settings["data"] = signature_data(cfg)
    return {
        "stage": "stage2",
        "version": 3,
        "strategy": "context_warmup_then_joint_masked_flow" + {"fm": "", "fm_mrs": "_mrs", "fm_mcd": "_mcd"}[loss.mode],
        "world_size": _rank_world()[1],
        "index": report["fingerprint"],
        "members": report["members"],
        "config": settings,
        "base_sha256": hashlib.sha256(project_path(cfg["base_config"]).read_bytes()).hexdigest(),
    }


def _training_index(samples: Sequence[Sample | CachedSample]) -> dict[tuple[str, int, str], Sample | CachedSample]:
    """Resolve missing MP4 lengths once, in stable order, before occupying the accelerator."""

    def resolve(sample: Sample | CachedSample):
        if sample.frames is None:
            sample = replace(sample, frames=frame_count(sample))
        return descriptor(sample), sample

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(resolve, (s for s in samples if s.subset == "longvideos")))


def _validation_value(metrics: dict) -> float | None:
    value = metrics.get("score")
    if value is None:
        return None
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value):
        raise FloatingPointError("Validation did not return a finite Long context score")
    return float(value)


def _rank_world() -> tuple[int, int]:
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


@contextmanager
def _writer() -> Iterator[bool]:
    """Let rank zero own files and propagate its failure before another collective."""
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
        raise RuntimeError(f"Stage 2 rank zero failed: {status[0]}")


def _check_stage1_validation_members(
    cfg: dict,
    held_out: Sequence[Sample | CachedSample],
    *,
    partial: bool = False,
    training_members: list | None = None,
) -> None:
    """Check validation identities and prevent train/test reassignment on a fresh run."""
    path = cfg.get("init_stage2_adapter") or cfg.get("stage1_adapter")
    # Resume verifies the saved Stage 2 split and Stage 1 digest independently
    # of where the user keeps the identical Stage 1 weights.
    if cfg.get("resume") or not path:
        return
    adapter = project_path(path)
    with safe_open(adapter, framework="pt") as stream:
        encoded = (stream.metadata() or {}).get("hicod_validation")
    long_only = (
        cfg.get("sampling", {}).get("strategy") == "disjoint_full" or input_source(cfg, "longvideos") == "latent"
    )
    if training_members is not None or (long_only and held_out):
        split = adapter.with_name("split.json")
        # Adapter metadata only lists validation. It cannot distinguish test from train.
        if not split.is_file():
            raise ValueError("Cannot verify the initialization split. Keep split.json beside the adapter")
        parent_members = json.loads(split.read_text())
        if long_only:
            # Stage 1 can contain Short originals and fingerprint another source
            # representation. Compare IDs and groups across the shared population.
            by_id = {(subset, sid): (group, part) for subset, sid, group, part in parent_members}
            by_group = {group: part for _, _, group, part in parent_members}
            if any(by_group[group] != part for _, _, group, part in parent_members):
                raise ValueError("Initialization adapter assigns a source group to multiple splits")
            current_members = training_members if training_members is not None else [
                (s.subset, s.id, s.group, s.split) for s in held_out
            ]
            for subset, sid, group, part in current_members:
                if by_id.get((subset, sid), (group, part)) != (group, part) or by_group.get(group, part) != part:
                    raise ValueError(f"{subset}/{sid}: source group or split differs from initialization adapter")
            return
        if parent_members != training_members:
            raise ValueError("Initialization adapter and Stage 2 train/validation/test splits differ")
    if long_only or encoded is None:
        return
    saved = json.loads(encoded)
    current = {
        f"{sample.subset}/{sample.id}": hashlib.sha256(
            json.dumps((sample.group, sample.source, sample.frames, sample.snapshot())).encode()
        ).hexdigest()
        for sample in held_out
    }
    members = saved.get("members") if isinstance(saved, dict) else None
    if not isinstance(members, dict) or not (current.items() <= members.items() if partial else current == members):
        raise ValueError("Initialization adapter and Stage 2 use different validation originals or source files")


def _train(model, groups, cfg, training_index, held_out, report, empty_prompt, output: Path):
    rank, world = _rank_world()
    accum = cfg["gradient_accumulation_steps"] * cfg.get("batch_size", 1) * world
    sampler = SamplerConfig.from_run(cfg)
    specs = list(training_index)
    long_count = sum(source == "long" for _, _, source in specs)
    if not long_count:
        raise ValueError("Stage 2 training requires at least one Long original")
    per_epoch = long_count * sampler.long_repeats
    updates = math.ceil(per_epoch / accum)
    total_updates = updates * cfg["epochs"]
    stop_after = cfg.get("stop_after_draws")
    signature = _signature(cfg, report)
    state: dict = {
        "epoch": 0,
        "next_sample": 0,
        "completed_samples": 0,
        "completed_updates": 0,
        "group_updates": {name: 0 for name in groups},
        "trainable_draws": 0,
        "skipped_draws": 0,
        "best": None,
        "history": [],
    }
    validation_after_samples = validation_schedule(cfg, held_out, per_epoch)
    if held_out:
        state["validation"] = validation_spec(cfg, held_out)
    by_key = {key[0]: sample for key, sample in training_index.items()}
    optimizer, scheduler = build_optimizer(groups, cfg, total_updates=total_updates)
    if world > 1:
        signatures = [None] * world
        dist.all_gather_object(signatures, (signature, cfg["epochs"], cfg["resume"], stop_after))
        if any(value != signatures[0] for value in signatures):
            raise ValueError("All ranks must use the same Stage 2 settings and resume point")
        with torch.no_grad():
            for parameters in groups.values():
                for parameter in parameters:
                    dist.broadcast(parameter, src=0)
    step = 0
    if cfg["resume"]:
        step = resume(
            project_path(cfg["resume"]),
            optimizer,
            model.device,
            signature,
            stage_state=state,
            mrs_projection=getattr(model, "mrs_projection", None),
        )
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        if world > 1:
            python_rng, cpu_rng, cuda_rng = state["rank_rng"][rank]
            random.setstate(python_rng)
            torch.set_rng_state(cpu_rng)
            if model.device.type == "cuda":
                torch.cuda.set_rng_state(cuda_rng, model.device)
        if (
            not 0 <= state["epoch"] <= cfg["epochs"]
            or (state["epoch"] == cfg["epochs"] and (state["next_sample"] or "validation_id" not in state))
            or not 0 <= state["next_sample"] < per_epoch
            or state["next_sample"] % accum
            or step != state["epoch"] * updates + state["next_sample"] // accum
            or step != state.get("completed_updates")
            or state["completed_samples"] != state["epoch"] * per_epoch + state["next_sample"]
            or scheduler.last_epoch != step
            or state.get("phase") != phase_for_update(step, cfg["context_warmup_updates"])
            or set(state.get("group_updates", ())) != set(groups)
            or any(
                type(count) is not int or not 0 <= count <= step for count in state.get("group_updates", {}).values()
            )
        ):
            raise ValueError("Invalid Stage 2 checkpoint cursor or epoch budget exhausted")
        if stop_after is not None and state["completed_samples"] >= stop_after:
            raise ValueError("Resume checkpoint already reached --stop-after-draws; choose a later count or omit it")
    log = output / "train.jsonl"
    split = output / "split.json"
    with _writer() as writer:
        if writer:
            if split.exists():
                if json.loads(split.read_text()) != report["members"]:
                    raise ValueError("Recorded split and Stage 2 inventory disagree")
            else:
                with split.open("x") as stream:
                    json.dump(report["members"], stream)
            from training.metrics import save_config

            save_config(output, {key: value for key, value in cfg.items() if key != "stop_after_draws"})
            record_event(
                log,
                event="setup",
                resumed_step=step,
                completed_samples=state["completed_samples"],
                epoch=state["epoch"],
                next_sample=state["next_sample"],
                phase=phase_for_update(step, cfg["context_warmup_updates"]),
                pending_validation=state.get("pending_validation", False),
                config=cfg,
                fingerprint=report["fingerprint"],
                samples_per_epoch=per_epoch,
                long_originals=long_count,
                source_samples={"long": per_epoch, "short": 0},
                effective_batch_upper_bound=accum,
                update_group_upper_bound=updates,
                planned_updates=total_updates,
                context_only_run=total_updates <= cfg["context_warmup_updates"],
                validation_after_samples=validation_after_samples,
                checkpoint_every_samples=cfg["save_every_samples"],
                stop_after_draws=stop_after,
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
            score=_validation_value,
        )

    def save_canonical(name: str, *, validation_due: bool) -> None:
        started = timestamp(model.device, True)
        state.update(
            phase=phase_for_update(step, cfg["context_warmup_updates"]),
            scheduler=scheduler.state_dict(),
            scaler=None,
            python_rng=random.getstate(),
        )
        path = output / f"{name}.safetensors"
        if validation_due:
            state["pending_validation"] = True
        token = save_checkpoint(path, model, optimizer, step, model.device, signature, stage_state=state)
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
            path=(Path(cfg.get("output_dir", f"outputs/v3/stage2/{cfg['oaca']['mode']}")) / path.name).as_posix(),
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

    # On resume, rebuild only plan metadata for earlier epochs. This recreates
    # coverage without touching the training RNG, decoding frames or storing a sidecar.
    coverage: dict[str, int] = {}
    for epoch in range(cfg["epochs"]):
        stats: dict = {}
        plans = epoch_plans(
            specs,
            sampler,
            seed=cfg["seed"],
            epoch=epoch,
            accum=accum,
            warmup_updates=cfg["context_warmup_updates"],
            coverage=coverage,
            stats=stats,
        )
        if epoch < state["epoch"]:
            continue
        epoch_started = timestamp(model.device, True)
        full_epoch = state["next_sample"] == 0
        if len(plans) != per_epoch or len({(p.sample_key, p.repeat) for p in plans}) != per_epoch:
            raise RuntimeError("Stage 2 epoch sampler violated its Long repeat budget")
        if rank == 0:
            record_event(log, event="sampling", epoch=epoch, distribution=stats)
        for start in range(state["next_sample"], per_epoch, accum):
            selected = plans[start : start + accum]
            group = [(by_key[plan.sample_key], plan) for plan in selected]
            end = start + len(group)
            previous_samples = state["completed_samples"]
            group_number = start // accum + 1
            profile = group_number == 1 or group_number % cfg["log_every"] == 0 or end == per_epoch
            phase = phase_for_update(step, cfg["context_warmup_updates"])
            applied_lr = [group["lr"] for group in optimizer.param_groups]
            result = _group(
                model,
                groups,
                cfg,
                group[rank::world],
                empty_prompt,
                optimizer,
                phase=phase,
                profile=profile,
            )
            if not result["updated"] or result["effective_batch"] != len(group):
                raise RuntimeError("A scheduled Stage 2 draw failed to provide the required supervision")
            step += 1
            scheduler.step()
            for name in result["updated_groups"]:
                state["group_updates"][name] += 1
            state.update(
                epoch=epoch + int(end == per_epoch),
                next_sample=end % per_epoch,
                completed_samples=previous_samples + len(group),
                completed_updates=step,
                trainable_draws=state["trainable_draws"] + result["effective_batch"],
                skipped_draws=state["skipped_draws"] + result["skipped_draws"],
            )
            if profile and rank == 0:
                record_event(
                    log,
                    event="train",
                    step=step,
                    epoch=epoch,
                    next_sample=state["next_sample"],
                    completed_samples=state["completed_samples"],
                    group_updates=dict(state["group_updates"]),
                    lr=applied_lr,
                    next_lr=scheduler.get_last_lr(),
                    **result,
                )
            epoch_end = end == per_epoch
            validation_due = epoch_end and state["completed_samples"] in validation_after_samples
            if validation_due:
                optimizer.zero_grad(set_to_none=True)
            periodic = checkpoint_due(previous_samples, state["completed_samples"], cfg["save_every_samples"])
            pause = stop_after is not None and stop_after <= state["completed_samples"] < per_epoch * cfg["epochs"]
            if periodic or epoch_end or pause:
                if world > 1:
                    gpu_rng = torch.cuda.get_rng_state(model.device) if model.device.type == "cuda" else None
                    state["rank_rng"] = [None] * world
                    dist.all_gather_object(
                        state["rank_rng"],
                        (random.getstate(), torch.get_rng_state(), gpu_rng),
                    )
                with _writer() as writer:
                    if writer:
                        if periodic or not epoch_end:
                            name = f"sample_{state['completed_samples']:09d}"
                        else:
                            name = f"epoch_{state['epoch']:03d}"
                        save_canonical(name, validation_due=validation_due)
                        if pause:
                            record_event(
                                log, event="paused", stop_after_draws=stop_after,
                                completed_samples=state["completed_samples"], step=step,
                            )
            if pause:
                return


@contextmanager
def _training_session(cfg: dict, output: Path, *, writable: bool) -> Iterator[None]:
    """Initialize torchrun locally and give rank zero exclusive output ownership."""
    launch = int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized()
    if launch:
        cuda = torch.device(cfg["device"]).type == "cuda"
        if cuda:
            local = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local)
            cfg["device"] = f"cuda:{local}"
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=3))
    try:
        with ExitStack() as stack:
            if writable:
                with _writer() as writer:
                    if writer:
                        stack.enter_context(claim_output(output, cfg["resume"], stage="stage2"))
            yield
    finally:
        if launch:
            dist.destroy_process_group()


def _dry_run_probes(training: Sequence[Sample | CachedSample], cfg: dict, *, selected: bool):
    """Decode at most one example per subset by default and exercise a real memory read."""
    probes: list[tuple[Sample | CachedSample, Stage2Plan]] = []
    found = set()
    for sample in training:
        if not selected and sample.subset in found:
            continue
        plans = cases_for(sample, cfg)
        if plans:
            probes.extend((sample, plan) for plan in plans)
            found.add(sample.subset)
        elif selected:
            raise ValueError(f"No eligible Long OACA dry-run draw for {sample.id}")
        if not selected and len(found) == 2:
            break
    if not any(plan.has_context for _, plan in probes):
        raise ValueError(
            "Stage 2 --dry-run needs a Long sample for midpoint or a real neighboring crop for next_active"
        )
    return probes


def _diagnose_mcd_draw(model, groups, cfg, draw, empty_prompt, phase):
    """Compare fixed weights on the very same training draw without an optimizer."""
    from training.losses.diagnostics import diagnose_mcd_gradients

    sample, plan = draw
    decoded = read_draw(sample, cfg, plan, plan.seed)
    example = prepare(model, decoded, cfg, empty_prompt)
    result, _ = predict_loss(model, example, cfg, profile=False)
    if not torch.isfinite(result.total):
        raise FloatingPointError("Non-finite Stage 2 gradient diagnostic objective")
    if result.mcd is None:
        report = {"reverse_passes": 0, "skipped": "no eligible generated token with peripheral memory"}
    else:
        report = diagnose_mcd_gradients(
            result.fm, result.mcd, model.transformer.get_base_model(), groups, max_norm=cfg["max_grad_norm"]
        )
    record_event(
        None,
        event="mcd_gradient_diagnostic",
        phase=phase,
        id=sample.id,
        draw_seed=plan.seed,
        ids=plan.ids,
        sigmas=plan.sigmas,
        optimizer_steps=0,
        losses=result.stats,
        **report,
    )
    return result.mcd is not None


def run(
    cfg: dict,
    *,
    check_data=False,
    simulate_count=None,
    dry_run=False,
    validate=False,
    allow_partial=False,
    selected=None,
    diagnose=False,
    diagnose_mcd_gradients=None,
    disable_oaca=False,
    original_stage1=False,
):
    """The training branch is the only branch that creates an optimizer or output."""
    raw = dict(cfg)
    if not (raw.get("resume") or raw.get("init_stage2_adapter")) and not check_data and simulate_count is None:
        raw["stage1_adapter"] = raw.get("stage1_adapter") or DEFAULT_STAGE1_ADAPTER
    cfg = checked_config(raw)
    settings = resolve_loss(cfg["loss"])
    if sum((check_data, simulate_count is not None, dry_run, validate)) > 1:
        raise ValueError("Choose one Stage 2 action")
    if cfg.get("stop_after_draws") is not None and (check_data or simulate_count is not None or dry_run or validate):
        raise ValueError("--stop-after-draws is for Stage 2 training")
    if (allow_partial or selected) and not (check_data or dry_run or validate):
        raise ValueError("Partial data is restricted to verification")
    if selected and not allow_partial:
        raise ValueError("--sample requires --allow-partial")
    if diagnose and not validate:
        raise ValueError("--diagnose requires --validate")
    if diagnose_mcd_gradients is not None:
        if not dry_run or not settings.uses_mcd or diagnose_mcd_gradients not in (PHASE_CONTEXT, PHASE_JOINT):
            raise ValueError("MCD gradient diagnostics require --dry-run, positive fm_mcd and a training phase")
        if _rank_world()[1] != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("MCD gradient diagnostics measure one draw on a single rank")
    if disable_oaca and not validate:
        raise ValueError("OACA OFF is restricted to validation diagnostics")
    if original_stage1 and (not validate or not cfg["resume"]):
        raise ValueError("Original Stage 1 comparison requires --validate with --resume")
    if original_stage1 and disable_oaca:
        raise ValueError("Choose either Original Stage 1 or adapted Cooperative OACA OFF")
    if not check_data and simulate_count is None:
        if validate and not cfg["resume"]:
            raise ValueError("Stage 2 validation requires an OACA --resume checkpoint")
        if not (cfg["resume"] or cfg.get("init_stage2_adapter") or cfg["stage1_adapter"]):
            raise ValueError("Fresh Stage 2 verification or training requires an initialization adapter")
    sampler = SamplerConfig.from_run(cfg)
    # Preflight runs before _training_session initializes the process group.
    world = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
    effective_batch = cfg["gradient_accumulation_steps"] * cfg["batch_size"] * world
    if simulate_count is not None:
        memory_blocks = OACAConfig.from_dict(cfg["oaca"]).resolve(LTX_25_VIDEO_BLOCKS)
        record_event(
            None,
            event="simulation",
            oaca_mode=cfg["oaca"]["mode"],
            memory_query_blocks=cfg["oaca"]["memory_query_blocks"],
            resolved_memory_blocks=memory_blocks,
            **simulate(
                sampler,
                simulate_count,
                seed=cfg["seed"],
                spatial_pool=cfg["oaca"]["spatial_pool"],
                accum=effective_batch,
                warmup_updates=cfg["context_warmup_updates"],
            ),
        )
        return
    require_training_state = not validate and (not dry_run or settings.needs_mrs_projection)
    checkpoint_step = 0 if check_data else _adapter(cfg, require_training_state=require_training_state)
    samples: Sequence[Sample | CachedSample]
    if input_source(cfg, "longvideos") == "latent":
        cached_samples, report = build_cached_index(cfg, partial=allow_partial, selected=selected)
        samples = cached_samples
        inspect = partial(inspect_cached_contents, cached_samples)
    else:
        subsets = ("longvideos",) if sampler.strategy == "disjoint_full" else ("121f", "longvideos")
        rgb_samples, report = build_index(cfg, partial=allow_partial, selected=selected, subsets=subsets)
        samples = rgb_samples
        inspect = partial(inspect_contents, rgb_samples)
    if (
        not check_data
        and selected
        and any(sample.split != ("validation" if validate else "train") for sample in samples)
    ):
        raise ValueError("Named samples must belong to the requested split and cannot be test originals")
    training = training_subset(samples, cfg)
    held_out = [sample for sample in samples if sample.split == "validation"]
    validation_limit = cfg.get("validation_limit", 0)
    if validation_limit:
        held_out = select_subset(held_out, "validation", validation_limit, cfg["seed"])
    long_count = sum(sample.subset == "longvideos" for sample in training)
    per_epoch = long_count * sampler.long_repeats
    budget = {
        "samples_per_epoch": per_epoch,
        "long_originals": long_count,
        "source_samples": {"long": per_epoch, "short": 0},
        "update_group_upper_bound": math.ceil(per_epoch / effective_batch),
    }
    record_event(
        None,
        event="inventory",
        budget=budget,
        **{key: value for key, value in report.items() if key != "members"},
    )
    if check_data:
        rows = inspect(cfg, selected=bool(selected))
        record_event(
            None,
            event="content_check",
            inspected=len(rows),
            samples=rows,
            budget=budget,
        )
        return
    if not validate and not training:
        raise ValueError("No complete Stage 2 training originals in the selected split")
    if not held_out and (validate or (not dry_run and cfg.get("render_validation"))):
        raise ValueError("Validation and rendering require a nonempty validation split")
    if not (dry_run and selected):
        _check_stage1_validation_members(
            cfg,
            held_out,
            partial=allow_partial,
            training_members=None if dry_run or validate else report["members"],
        )
    if not (dry_run or validate) and not long_count:
        raise ValueError("Stage 2 training requires at least one valid Long original")
    probes = _dry_run_probes(training, cfg, selected=bool(selected)) if dry_run else []
    validation_specification = validation_spec(cfg, held_out, partial=allow_partial) if validate else None
    output = project_path(cfg["output_dir"])
    if (
        cfg["resume"]
        and not (dry_run or validate)
        and project_path(cfg["resume"]).parent == output
        and project_path(cfg["resume"]).name != "last.safetensors"
    ):
        raise ValueError("Use last.safetensors for in-place resume, or choose an empty output directory")
    with _training_session(cfg, output, writable=not (dry_run or validate)):
        training_index = {} if dry_run or validate else _training_index(training)
        if training_index and (
            not sampler.hierarchy.insertion_interval or any(t <= sampler.active_count for _, t, _ in training_index)
        ):
            raise ValueError("Stage 2 requires Long originals over 16 latents and a positive insertion interval")
        model, groups, empty_prompt = _model(cfg, validation=validate, original_stage1=original_stage1)
        if validate:
            assert validation_specification is not None
            record_event(
                None,
                event="validation",
                policy=validation_specification["policy"],
                checkpoint=cfg["resume"],
                comparison=(
                    "original_stage1" if original_stage1 else "adapted_cooperative" if disable_oaca else "full_oaca"
                ),
                **evaluate(
                    model,
                    held_out,
                    cfg,
                    diagnose=diagnose,
                    disable_oaca=disable_oaca or original_stage1,
                ),
            )
        elif diagnose_mcd_gradients is not None:
            configure_phase(groups, diagnose_mcd_gradients)
            measured = sum(
                _diagnose_mcd_draw(model, groups, cfg, draw, empty_prompt, diagnose_mcd_gradients) for draw in probes
            )
            if not measured:
                raise ValueError(
                    "No eligible gradient measurement. Select a Long draw with moving, memory-backed tokens"
                )
        elif dry_run:
            if cfg["resume"] and settings.needs_mrs_projection:
                load_mrs_projection(project_path(cfg["resume"]), model.mrs_projection, settings.mrs_weight)
            for draw in probes:
                try:
                    result = _group(
                        model,
                        groups,
                        cfg,
                        [draw],
                        empty_prompt,
                        None,
                        phase=phase_for_update(checkpoint_step, cfg["context_warmup_updates"]),
                        profile=True,
                        disable_oaca=disable_oaca,
                    )
                    applicable = result["samples"][0]["oaca_applicable"]
                    if draw[1].has_context and (not applicable or not result["effective_batch"]):
                        raise RuntimeError("Dry-run did not exercise the planned OACA path")
                    if applicable and not result["group_grad_norms"].get("gate", 0):
                        raise RuntimeError("Missing OACA value-gate gradient on an applicable dry-run draw")
                    if applicable and cfg["oaca"]["mode"] == "qkv" and not result["group_grad_norms"].get("score", 0):
                        raise RuntimeError("Missing OACA score gradient on an applicable QKV dry-run draw")
                    mrs_tokens = result["samples"][0]["losses"].get("mrs_valid_tokens")
                    if mrs_tokens and not result["group_grad_norms"].get("mrs", 0):
                        raise RuntimeError("Missing MRS projection gradient on a supervised dry-run draw")
                finally:
                    model.zero_grad(set_to_none=True)
                record_event(
                    None,
                    event="dry_run",
                    optimizer_steps=0,
                    gradients_cleared=all(parameter.grad is None for parameter in model.parameters()),
                    **result,
                )
        else:
            _train(
                model,
                groups,
                cfg,
                training_index,
                held_out,
                report,
                empty_prompt,
                output,
            )
