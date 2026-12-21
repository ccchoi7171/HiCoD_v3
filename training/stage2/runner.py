"""Single-device Stage 2 training over immutable source groups."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open

from models.ltx import LTXVideo, project_path, stage2_metadata
from training.stage1.active import _frame_count, inspect_contents, timestamp
from training.stage1.index import Sample, build_index
from training.stage1.runner import (
    _checkpoint_due,
    _claim,
    _publish_checkpoint_alias,
    _record,
    _subset,
    prefetch,
)
from training.stage2.active import prepare, read_draw
from training.stage2.config import checked_config
from training.stage2.long_clip import load_adapter
from training.stage2.sampling import (
    MAX_LONG_STRIDE,
    SamplerConfig,
    epoch_counts,
    epoch_plans,
    simulate,
)
from training.stage2.validation import (
    SCORE_WEIGHTS,
    cases_for,
    descriptor,
    evaluate,
    peak,
    predict_loss,
    validation_spec,
)
from training.trainer import resume, save_checkpoint
from training.validation import validate_checkpoint

DEFAULT_STAGE1_ADAPTER = "outputs/v2/stage1/best.safetensors"


def _sampler(cfg: dict) -> SamplerConfig:
    """Keep source sampling independent from whether a draw has OACA context."""
    return SamplerConfig.from_dict(cfg["sampling"])


def _adapter(cfg: dict, *, verify: bool) -> None:
    """Validate the cheap checkpoint contract before loading the 22B model."""
    path = cfg["resume"] or cfg["stage1_adapter"]
    if not path:
        return
    with safe_open(project_path(path), framework="pt") as stream:
        metadata = stream.metadata() or {}
        spec = stage2_metadata(metadata)
        if not spec and "hicod_lora" not in metadata:
            raise ValueError("Stage 1 initialization requires HiCoD LoRA metadata")
        if cfg["resume"]:
            if not spec or spec.get("architecture") != "hicod_oaca":
                raise ValueError("Only an OACA Stage 2 checkpoint can resume V3 training")
            if spec["oaca"] != cfg["oaca"] or spec["hierarchical"] != cfg["hierarchical"]:
                raise ValueError("Stage 2 OACA architecture or inference schedule differs from checkpoint")
            if not verify and not project_path(path).with_suffix(".pt").is_file():
                raise ValueError("Training resume also requires the matching .pt state")
        elif spec:
            raise ValueError("Use --resume for a Stage 2 checkpoint and --stage1-adapter for Stage 1")


def _model(cfg: dict, *, validation: bool):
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
    net = load_adapter(
        model,
        stage1_adapter=cfg["stage1_adapter"],
        resume=cfg["resume"],
        oaca=cfg["oaca"],
        hierarchical=cfg["hierarchical"],
        trainable=not validation,
    )
    base = net.get_base_model()
    base.set_gradient_checkpointing(cfg["gradient_checkpointing"] and not validation)
    oaca = base.hicod_oaca
    model.requires_grad_(False).eval()
    oaca.requires_grad_(not validation).train(not validation)
    groups: dict[str, list] = {"encoder": list(oaca.encoder.parameters())}
    for name in ("readout", "value", "query", "key"):
        parameters = []
        seen = set()
        for block in oaca.blocks:
            module = getattr(block, name, None)
            if module is None:
                continue
            for parameter in module.parameters():
                if id(parameter) not in seen:
                    parameters.append(parameter)
                    seen.add(id(parameter))
        if parameters:
            groups[name] = parameters
    oaca_ids = {id(parameter) for parameter in oaca.parameters()}
    if any(parameter.dtype != torch.float32 for parameter in oaca.parameters()):
        raise RuntimeError("OACA trainable parameters must remain FP32")
    grouped_ids = [id(parameter) for parameters in groups.values() for parameter in parameters]
    if len(grouped_ids) != len(set(grouped_ids)) or set(grouped_ids) != oaca_ids:
        raise RuntimeError("OACA optimizer groups overlap or omit trainable parameters")
    names: dict[str, list[str]] = {key: [] for key in groups}
    parameter_groups = {id(parameter): key for key, parameters in groups.items() for parameter in parameters}
    seen = set()
    for name, parameter in model.named_parameters(remove_duplicate=False):
        if id(parameter) in oaca_ids:
            names[parameter_groups[id(parameter)]].append(name)
        if not parameter.requires_grad:
            continue
        group = parameter_groups.get(id(parameter))
        if group not in groups or id(parameter) in seen:
            raise RuntimeError(f"Unexpected or repeated trainable parameter: {name}")
        seen.add(id(parameter))
    if not all(groups.values()) or (not validation and len(seen) != len(oaca_ids)):
        raise RuntimeError("An expected trainable parameter group is empty")
    _record(
        None,
        event="ready",
        initialization=cfg["resume"] or cfg["stage1_adapter"],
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
        oaca=cfg["oaca"],
        validation=validation,
    )
    return model, groups, empty_prompt


def _norm(params) -> float:
    norms = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return torch.stack(norms).norm().item() if norms else 0.0


def _group(model, groups, cfg, draws, empty_prompt, optimizer, *, profile, disable_oaca=False):
    device = model.device
    if profile and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = timestamp(device, profile)
    rows = []
    grad_norms = {}
    params = [parameter for group in groups.values() for parameter in group]
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    def load(draw):
        sample, plan = draw
        try:
            return read_draw(sample, cfg, plan, plan.seed)
        except Exception as exc:
            exc.add_note(f"Stage 2 draw {plan.seed}, {plan.sample_key}")
            raise

    valid_losses: list[float] = []
    skipped = 0
    divisor = len(draws)

    def forward_backward():
        nonlocal skipped
        for decoded in prefetch(draws, load, cfg["cpu_prefetch"]):
            example = prepare(model, decoded, cfg, empty_prompt, profile=profile)
            result, velocity = predict_loss(model, example, cfg, profile=profile, disable_oaca=disable_oaca)
            tick = timestamp(device, profile)
            if result.trainable:
                if not torch.isfinite(result.total):
                    raise FloatingPointError("Non-finite Stage 2 loss")
                (result.total / divisor).backward()
                valid_losses.append(float(result.total.detach()))
            else:
                skipped += 1
            if profile:
                example.info["backward_s"] = timestamp(device, profile) - tick
            rows.append(example.info)
            del example, decoded, result, velocity
    from training.metrics import update_metrics

    with update_metrics(optimizer, model, profile) as metrics:
        forward_backward()
        if valid_losses:
            # Losses were divided by consumed draws so they could be released
            # immediately. Rescale once to the actual trainable denominator.
            scale = divisor / len(valid_losses)
            for parameter in params:
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
            if profile:
                grad_norms.update({key: _norm(group) for key, group in groups.items()})
            norm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True).item()
            if optimizer is not None:
                optimizer.step()
        else:
            norm = 0.0
            if profile:
                grad_norms.update({key: 0.0 for key in groups})
    return {
        "loss": sum(valid_losses) / len(valid_losses) if valid_losses else 0.0,
        "grad_norm": norm,
        "group_grad_norms": grad_norms,
        **metrics,
        "effective_batch": len(valid_losses),
        "consumed_draws": len(draws),
        "skipped_draws": skipped,
        "updated": bool(valid_losses and optimizer is not None),
        "samples": rows,
        "seconds": timestamp(device, profile) - start,
        **peak(device),
    }


def _signature(cfg, report):
    mutable = {
        "stage1_adapter",
        "resume",
        "device",
        "output_dir",
        "save_every_samples",
        "log_every",
        "cpu_prefetch",
        "render_on_error",
        "render_timeout",
        "validation",  # Matched ON/OFF diagnostics do not change FM or the checkpoint score.
    }
    settings = {key: value for key, value in cfg.items() if key not in mutable}
    return {
        "stage": "stage2",
        "version": 1,
        "max_long_stride": MAX_LONG_STRIDE,
        "score_weights": dict(SCORE_WEIGHTS),
        "index": report["fingerprint"],
        "members": report["members"],
        "config": settings,
        "base_sha256": hashlib.sha256(project_path(cfg["base_config"]).read_bytes()).hexdigest(),
    }


def _training_index(samples: list[Sample]) -> dict[tuple[str, int, str], Sample]:
    """Resolve missing MP4 lengths once, in stable order, before occupying the accelerator."""

    def resolve(sample: Sample):
        if sample.frames is None:
            sample = replace(sample, frames=_frame_count(sample))
        return descriptor(sample), sample

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(resolve, samples))


def _validation_value(metrics: dict) -> float:
    value = metrics.get("score")
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value):
        raise FloatingPointError("Validation did not return a finite weighted Short/Long score")
    return float(value)


def _epoch_trainable(state: dict, epoch: int) -> int:
    """Restore the current epoch's valid-draw count when resuming mid-epoch."""
    count = state.get("epoch_trainable_draws", 0) if state.get("epoch") == epoch else 0
    if type(count) is not int or count < 0:
        raise ValueError("Invalid Stage 2 epoch trainable-draw cursor")
    return count


def _training_subset(samples: list[Sample], cfg: dict) -> list[Sample]:
    """Apply stable per-subset caps without changing the persisted source split."""
    result = []
    for subset, key in (("121f", "short_limit"), ("longvideos", "long_limit")):
        rows = [sample for sample in samples if sample.split == "train" and sample.subset == subset]
        rows.sort(key=lambda sample: sample.id)
        random.Random(f"{cfg['seed']}/train/{subset}").shuffle(rows)
        limit = cfg.get(key, 0)
        result.extend(rows[:limit] if limit else rows)
    return result


def _check_stage1_validation_members(
    cfg: dict,
    held_out: list[Sample],
    *,
    partial: bool = False,
    training_members: list | None = None,
) -> None:
    """Check validation identities and prevent train/test reassignment on a fresh run."""
    path = cfg.get("stage1_adapter")
    # Resume verifies the saved Stage 2 split and Stage 1 digest independently
    # of where the user keeps the identical Stage 1 weights.
    if cfg.get("resume") or not path:
        return
    adapter = project_path(path)
    with safe_open(adapter, framework="pt") as stream:
        encoded = (stream.metadata() or {}).get("hicod_validation")
    if training_members is not None:
        split = adapter.with_name("split.json")
        # Adapter metadata only lists validation. It cannot distinguish test from train.
        if not split.is_file():
            raise ValueError("Cannot verify the Stage 1 split. Keep its split.json beside the adapter")
        if json.loads(split.read_text()) != training_members:
            raise ValueError("Stage 1 and Stage 2 train/validation/test splits differ")
    if encoded is None:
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
        raise ValueError("Stage 1 adapter and Stage 2 use different validation originals or source files")


def _train(model, groups, cfg, training_index, held_out, report, empty_prompt, output: Path):
    accum = cfg["gradient_accumulation_steps"] * cfg.get("batch_size", 1)
    sampler = _sampler(cfg)
    sources = [key[2] for key in training_index]
    long_count, short_count = epoch_counts(sources.count("long"), sources.count("short"), sampler)
    per_epoch = long_count + short_count
    updates = math.ceil(per_epoch / accum)
    total_updates = updates * cfg["epochs"]
    signature = _signature(cfg, report)
    state: dict = {
        "epoch": 0,
        "next_sample": 0,
        "completed_samples": 0,
        "completed_updates": 0,
        "trainable_draws": 0,
        "skipped_draws": 0,
        "epoch_trainable_draws": 0,
        "best": None,
        "history": [],
        "validation": validation_spec(cfg, held_out),
    }
    specs = list(training_index)
    by_key = {key[0]: sample for key, sample in training_index.items()}
    optimizer = torch.optim.AdamW(
        [{"name": key, "params": params, "lr": cfg["learning_rate"]} for key, params in groups.items()],
        weight_decay=cfg["weight_decay"],
    )
    minimum = cfg.get("final_learning_rate")
    if minimum is None:
        schedule = lambda _: 1.0
    else:
        ratio = minimum / cfg["learning_rate"]
        schedule = lambda completed: 1.0 + (ratio - 1.0) * min(completed, total_updates) / total_updates
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        [schedule for _ in optimizer.param_groups],
    )
    step = 0
    if cfg["resume"]:
        step = resume(
            project_path(cfg["resume"]),
            optimizer,
            model.device,
            signature,
            stage_state=state,
        )
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        if (
            not 0 <= state["epoch"] <= cfg["epochs"]
            or (state["epoch"] == cfg["epochs"] and (state["next_sample"] or "validation_id" not in state))
            or not 0 <= state["next_sample"] < per_epoch
            or state["next_sample"] % accum
            or step != state.get("completed_updates")
            or state["completed_samples"] != state["epoch"] * per_epoch + state["next_sample"]
            or scheduler.last_epoch != step
        ):
            raise ValueError("Invalid Stage 2 checkpoint cursor or epoch budget exhausted")
    log = output / "train.jsonl"
    split = output / "split.json"
    if split.exists():
        if json.loads(split.read_text()) != report["members"]:
            raise ValueError("Recorded split and Stage 2 inventory disagree")
    else:
        with split.open("x") as stream:
            json.dump(report["members"], stream)
    from training.metrics import save_config

    save_config(output, cfg)
    _record(
        log,
        event="setup",
        resumed_step=step,
        pending_validation=state.get("pending_validation", False),
        pending_render=state.get("pending_render", False),
        config=cfg,
        fingerprint=report["fingerprint"],
        samples_per_epoch=per_epoch,
        source_samples={"long": long_count, "short": short_count},
        update_group_upper_bound=updates,
        total_update_upper_bound=total_updates,
        validation_after_samples=[
            per_epoch * epoch
            for epoch in range(1, cfg["epochs"] + 1)
            if epoch % cfg.get("validate_every_epochs", 1) == 0 or epoch == cfg["epochs"]
        ],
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
            record=_record,
            publish=_publish_checkpoint_alias,
            score=_validation_value,
        )

    def save_canonical(name: str, *, validation_due: bool) -> None:
        started = timestamp(model.device, True)
        state.update(scheduler=scheduler.state_dict(), scaler=None, python_rng=random.getstate())
        path = output / f"{name}.safetensors"
        if validation_due:
            state["pending_validation"] = True
        token = save_checkpoint(path, model, optimizer, step, model.device, signature, stage_state=state)
        latest = output / "last.safetensors"
        if path != latest:
            _publish_checkpoint_alias(path, latest)
        if not state["next_sample"] and name.startswith("sample_"):
            _publish_checkpoint_alias(path, output / f"epoch_{state['epoch']:03d}.safetensors")
        _record(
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
        finish_validation()

    for epoch in range(state["epoch"], cfg["epochs"]):
        epoch_started = timestamp(model.device, True)
        full_epoch = state["next_sample"] == 0
        stats: dict = {}
        plans = epoch_plans(specs, sampler, seed=cfg["seed"], epoch=epoch, stats=stats)
        if len(plans) != per_epoch or len({p.sample_key for p in plans if p.source == "long"}) != long_count:
            raise RuntimeError("Stage 2 epoch sampler violated its original-level budget")
        _record(log, event="sampling", epoch=epoch, distribution=stats)
        epoch_trainable = _epoch_trainable(state, epoch)
        for start in range(state["next_sample"], per_epoch, accum):
            selected = plans[start : start + accum]
            group = [(by_key[plan.sample_key], plan) for plan in selected]
            end = start + len(group)
            previous_samples = state["completed_samples"]
            group_number = start // accum + 1
            profile = group_number == 1 or group_number % cfg["log_every"] == 0 or end == per_epoch
            applied_lr = [group["lr"] for group in optimizer.param_groups]
            result = _group(model, groups, cfg, group, empty_prompt, optimizer, profile=profile)
            if result["updated"]:
                step += 1
                scheduler.step()
            epoch_trainable += result["effective_batch"]
            state.update(
                epoch=epoch + int(end == per_epoch),
                next_sample=end % per_epoch,
                completed_samples=previous_samples + len(group),
                completed_updates=step,
                trainable_draws=state["trainable_draws"] + result["effective_batch"],
                skipped_draws=state["skipped_draws"] + result["skipped_draws"],
                epoch_trainable_draws=0 if end == per_epoch else epoch_trainable,
            )
            if end == per_epoch and epoch_trainable == 0:
                raise RuntimeError("A complete Stage 2 epoch contained no OACA-trainable draw")
            if profile:
                _record(
                    log,
                    event="train",
                    step=step,
                    epoch=epoch,
                    next_sample=state["next_sample"],
                    completed_samples=state["completed_samples"],
                    lr=applied_lr,
                    next_lr=scheduler.get_last_lr(),
                    **result,
                )
            epoch_end = end == per_epoch
            validation_due = epoch_end and (
                state["epoch"] % cfg.get("validate_every_epochs", 1) == 0 or state["epoch"] == cfg["epochs"]
            )
            if validation_due:
                optimizer.zero_grad(set_to_none=True)
            periodic = _checkpoint_due(previous_samples, state["completed_samples"], cfg["save_every_samples"])
            if periodic or epoch_end:
                name = (
                    f"sample_{state['completed_samples']:09d}"
                    if periodic
                    else f"epoch_{state['epoch']:03d}"
                )
                save_canonical(name, validation_due=validation_due)


def _distributed_launch() -> bool:
    return torch.distributed.is_initialized() or int(os.environ.get("WORLD_SIZE", "1")) > 1


def run(
    cfg: dict,
    *,
    check_data=False,
    simulate_count=None,
    dry_run=False,
    validate=False,
    allow_partial=False,
    staging=False,
    selected=None,
    diagnose=False,
    disable_oaca=False,
):
    """The training branch is the only branch that creates an optimizer or output."""
    raw = dict(cfg)
    if not raw.get("resume") and not check_data and simulate_count is None:
        raw["stage1_adapter"] = raw.get("stage1_adapter") or DEFAULT_STAGE1_ADAPTER
    cfg = checked_config(raw)
    if _distributed_launch():
        raise ValueError("Stage 2 currently requires one process and one GPU")
    if sum((check_data, simulate_count is not None, dry_run, validate)) > 1:
        raise ValueError("Choose one Stage 2 action")
    if (allow_partial or staging or selected) and not (check_data or dry_run or validate):
        raise ValueError("Partial data is restricted to verification")
    if (selected or staging) and not allow_partial:
        raise ValueError("--sample and --staging require --allow-partial")
    if diagnose and not validate:
        raise ValueError("--diagnose requires --validate")
    if disable_oaca and not validate:
        raise ValueError("OACA OFF is restricted to validation diagnostics")
    if not check_data and simulate_count is None:
        if validate and not cfg["resume"]:
            raise ValueError("Stage 2 validation requires an OACA --resume checkpoint")
        if not cfg["resume"] and not cfg["stage1_adapter"]:
            raise ValueError("Fresh Stage 2 verification or training requires --stage1-adapter")
    sampler = _sampler(cfg)
    if simulate_count is not None:
        _record(
            None,
            event="simulation",
            **simulate(sampler, simulate_count, seed=cfg["seed"]),
        )
        return
    if not check_data:
        _adapter(cfg, verify=validate or dry_run)
    samples, report = build_index(cfg, staging=staging, partial=allow_partial, selected=selected)
    if (
        not check_data
        and selected
        and any(sample.split != ("validation" if validate else "train") for sample in samples)
    ):
        raise ValueError("Named samples must belong to the requested split and cannot be test originals")
    training = _training_subset(samples, cfg)
    held_out = [sample for sample in samples if sample.split == "validation"]
    validation_limit = cfg.get("validation_limit", 0)
    if validation_limit:
        held_out = _subset(held_out, "validation", validation_limit, cfg["seed"])
    long_count, short_count = epoch_counts(
        sum(sample.subset == "longvideos" for sample in training),
        sum(sample.subset == "121f" for sample in training),
        sampler,
    )
    budget = {
        "samples_per_epoch": long_count + short_count,
        "source_samples": {"long": long_count, "short": short_count},
        "update_group_upper_bound": math.ceil(
            (long_count + short_count) / (cfg["gradient_accumulation_steps"] * cfg.get("batch_size", 1))
        ),
    }
    _record(
        None,
        event="inventory",
        budget=budget,
        **{key: value for key, value in report.items() if key != "members"},
    )
    if check_data:
        rows = inspect_contents(samples, cfg, selected=bool(selected))
        _record(
            None,
            event="content_check",
            inspected=len(rows),
            samples=rows,
            budget=budget,
        )
        return
    if (not validate and not training) or (not dry_run and not held_out):
        raise ValueError("Missing complete training or validation quartets")
    if not (dry_run and selected):
        _check_stage1_validation_members(
            cfg,
            held_out,
            partial=allow_partial,
            training_members=None if dry_run or validate else report["members"],
        )
    if not (dry_run or validate) and not long_count:
        raise ValueError("Stage 2 training requires at least one valid Long original")
    probes = []
    if dry_run:
        candidates = training
        pool = candidates if selected else _subset(candidates, "train", 1, cfg["seed"])
        probes = [(sample, plan) for sample in pool for plan in cases_for(sample, cfg)]
    validation_specification = validation_spec(cfg, held_out, partial=allow_partial) if validate else None
    output = project_path(cfg["output_dir"])
    if (
        cfg["resume"]
        and not (dry_run or validate)
        and project_path(cfg["resume"]).parent == output
        and project_path(cfg["resume"]).name != "last.safetensors"
    ):
        raise ValueError("Use last.safetensors for in-place resume, or choose an empty output directory")
    with nullcontext() if dry_run or validate else _claim(output, cfg["resume"], stage="stage2"):
        training_index = {} if dry_run or validate else _training_index(training)
        model, groups, empty_prompt = _model(cfg, validation=validate)
        if validate:
            assert validation_specification is not None
            _record(
                None,
                event="validation",
                policy=validation_specification["policy"],
                checkpoint=cfg["resume"],
                **evaluate(model, held_out, cfg, diagnose=diagnose, disable_oaca=disable_oaca),
            )
        elif dry_run:
            for draw in probes:
                try:
                    result = _group(
                        model, groups, cfg, [draw], empty_prompt, None, profile=True, disable_oaca=disable_oaca
                    )
                    if result["effective_batch"] and not result["group_grad_norms"].get("value", 0):
                        raise RuntimeError("Missing OACA value gradient on an applicable dry-run draw")
                    if (
                        result["effective_batch"]
                        and cfg["oaca"]["mode"] == "qkv"
                        and not result["group_grad_norms"].get("key", 0)
                    ):
                        raise RuntimeError("Missing OACA key gradient on an applicable QKV dry-run draw")
                finally:
                    model.zero_grad(set_to_none=True)
                _record(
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
