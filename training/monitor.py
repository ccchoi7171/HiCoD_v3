"""Read-only resource and progress monitor for HiCoD V3 runs."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path
from statistics import fmean

import yaml

ROOT = Path(__file__).resolve().parents[1]
_TIMING_FIELDS = (
    "read_s",
    "decode_s",
    "vae_s",
    "conditioning_s",
    "packing_s",
    "forward_s",
    "backward_s",
)
_FRAME_FIELDS = ("decoded_rgb_frames", "vae_input_frames")


def _experiment(value: str) -> Path:
    """Resolve one ignored output directory without accepting absolute or escaping paths."""
    raw = Path(value)
    path = (ROOT / raw).resolve()
    outputs = (ROOT / "outputs").resolve()
    if raw.is_absolute() or not path.is_relative_to(outputs) or path == outputs:
        raise ValueError("Experiment must be a relative subdirectory of outputs/")
    return path


def _number(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _nonfinite(value) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_nonfinite(item) for item in value.values())
    if isinstance(value, list):
        return any(_nonfinite(item) for item in value)
    return False


def _events(path: Path) -> tuple[list[dict], int]:
    """Read all complete JSONL records while tolerating an in-progress final write."""
    if not path.is_file():
        return [], 0
    try:
        encoded = path.read_text(errors="replace")
    except OSError:
        return [], 1
    lines = encoded.splitlines()
    incomplete = int(bool(encoded) and not encoded.endswith("\n"))
    records: list[dict] = []
    invalid = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            if incomplete and index == len(lines) - 1:
                continue
            invalid += 1
            continue
        if isinstance(value, dict):
            records.append(value)
        else:
            invalid += 1
    return records, invalid + incomplete


def _stats(values: list[float]) -> dict:
    return {
        "count": len(values),
        "mean": fmean(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "total": sum(values) if values else None,
    }


def _sample_source(sample: dict) -> str:
    source = sample.get("source")
    if source in ("short", "long"):
        return source
    return "short" if sample.get("subset") == "121f" else "long"


def _costs(samples: list[dict]) -> dict:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for sample in samples:
        source = _sample_source(sample)
        buckets[f"source/{source}"].append(sample)
        stride = sample.get("stride")
        if source == "long" and isinstance(stride, int):
            buckets[f"stride/{stride}"].append(sample)

    def aggregate(rows: list[dict]) -> dict:
        result: dict = {
            field: _stats([value for row in rows if (value := _number(row.get(field))) is not None])
            for field in _TIMING_FIELDS
        }
        result.update(
            {
                field: _stats([value for row in rows if (value := _number(row.get(field))) is not None])
                for field in _FRAME_FIELDS
            }
        )
        result["samples"] = len(rows)
        return result

    return {
        "overall": aggregate(samples),
        "by_source": {
            key.removeprefix("source/"): aggregate(rows) for key, rows in buckets.items() if key.startswith("source/")
        },
        "by_stride": {
            key.removeprefix("stride/"): aggregate(rows) for key, rows in buckets.items() if key.startswith("stride/")
        },
    }


def _json_object(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        return {"status": "failed", "error": f"invalid {path.name}: {error}"}
    return value if isinstance(value, dict) else {"status": "failed", "error": f"invalid {path.name}: expected object"}


def _estimate(experiment: Path, stage: str) -> tuple[dict[str, float], str | None]:
    value = _json_object(experiment / "estimate.json")
    candidate = value.get(stage) if value else None
    raw: dict = candidate if isinstance(candidate, dict) else {}
    result: dict[str, float] = {}
    for key in (
        "sample_seconds",
        "validation_seconds",
        "render_seconds",
        "checkpoint_seconds",
    ):
        number = _number(raw.get(key))
        if number is not None and number >= 0:
            result[key] = number
    source = (experiment / "estimate.json").relative_to(ROOT).as_posix() if result else None
    return result, source


def _config(run: Path, setup: dict | None) -> dict:
    if setup and isinstance(setup.get("config"), dict):
        return setup["config"]
    path = run / "config.yaml"
    try:
        value = yaml.safe_load(path.read_text()) if path.is_file() else {}
    except (OSError, yaml.YAMLError):
        return {}
    return value if isinstance(value, dict) else {}


def _stage2_variant(run: Path, config: dict) -> tuple[str, str, str] | None:
    """Identify a saved run or infer its configuration from a pending standard directory."""
    stem = run.name.removesuffix("_next_active")
    oaca = config.get("oaca", {})
    mode = oaca.get("mode") or stem.removesuffix("_mrs").removesuffix("_mcd")
    if mode not in ("v_only", "qkv"):
        return None
    if config:
        policy = oaca.get("reference_policy", "midpoint")
        loss = config.get("loss", {})
        loss_mode = loss.get("mode")
        if loss_mode is None:
            loss_mode = "fm_mrs" if (_number(loss.get("mrs_weight")) or 0) > 0 else "fm"
    else:
        policy = "midpoint" if stem == run.name else "next_active"
        loss_mode = {"_mrs": "fm_mrs", "_mcd": "fm_mcd"}.get(stem[len(mode):], "fm")
    return mode, policy, loss_mode


def _checkpoint_total(samples_per_epoch: int, epochs: int, effective_batch: int, save_every: int) -> int:
    total = 0
    completed = 0
    for _epoch in range(epochs):
        for start in range(0, samples_per_epoch, effective_batch):
            previous = completed
            completed += min(effective_batch, samples_per_epoch - start)
            periodic = previous // save_every < completed // save_every
            if periodic or completed % samples_per_epoch == 0:
                total += 1
    return total


def _resume_records(records: list[dict]) -> tuple[list[dict], int]:
    """Discard superseded progress after each checkpoint-backed resume boundary."""
    current: list[dict] = []
    superseded = 0
    for row in records:
        resumed_step = row.get("resumed_step")
        cursor = row.get("completed_samples")
        if row.get("event") != "setup" or not isinstance(resumed_step, int) or (resumed_step <= 0 and not cursor):
            current.append(row)
            continue
        pending_validation = row.get("pending_validation") is True
        pending_render = row.get("pending_render") is True
        resume_checkpoint = next(
            (
                record
                for record in reversed(current)
                if record.get("event") == "checkpoint"
                and record.get("step") == resumed_step
                and (cursor is None or record.get("completed_samples") == cursor)
            ),
            None,
        )
        resume_epoch = row.get("epoch", resume_checkpoint.get("epoch") if resume_checkpoint else None)
        kept = []
        for record in current:
            event = record.get("event")
            step = record.get("step")
            epoch = record.get("epoch")
            # All-bypass groups advance the sample cursor without advancing step.
            consumed = record.get("completed_samples")
            if isinstance(cursor, int) and isinstance(consumed, int) and consumed > cursor:
                continue
            if event == "setup":
                continue
            if event in ("error", "failed", "failure"):
                continue
            if event == "render" and (pending_validation or pending_render):
                same_step = isinstance(step, int) and step == resumed_step
                same_epoch = isinstance(epoch, int) and isinstance(resume_epoch, int) and epoch == resume_epoch
                if same_step or same_epoch:
                    continue
            if isinstance(step, int):
                if event == "validation" and step == resumed_step and pending_validation:
                    continue
                if step <= resumed_step:
                    kept.append(record)
                continue
            if event == "sampling" and isinstance(epoch, int) and isinstance(resume_epoch, int):
                if epoch < resume_epoch:
                    kept.append(record)
                continue
            if event == "render" and isinstance(epoch, int) and isinstance(resume_epoch, int):
                if epoch <= resume_epoch:
                    kept.append(record)
                continue
            kept.append(record)
        superseded += len(current) - len(kept)
        current = [*kept, row]
    return current, superseded


def _stage_summary(run: Path, stage: str) -> dict:
    raw_records, invalid = _events(run / "train.jsonl")
    records, superseded = _resume_records(raw_records)
    setup = next((row for row in reversed(records) if row.get("event") == "setup"), None)
    trains = [row for row in records if row.get("event") == "train"]
    validations = [row for row in records if row.get("event") == "validation"]
    renders = [row for row in records if row.get("event") == "render"]
    checkpoints = [row for row in records if row.get("event") == "checkpoint"]
    failures = [row for row in records if row.get("event") in ("error", "failed", "failure")]
    nonfinite = sum(_nonfinite(row) for row in records)
    samples: list[dict] = []
    for row in trains:
        row_samples = row.get("samples")
        if isinstance(row_samples, list):
            samples.extend(sample for sample in row_samples if isinstance(sample, dict))
    config = _config(run, setup)
    variant = _stage2_variant(run, config) if stage == "stage2" else None
    mode, reference_policy, loss_mode = variant or (None, None, None)
    default_per_epoch = 150 if stage == "stage1" else 100
    per_epoch_value = setup.get("samples_per_epoch") if setup else None
    per_epoch = per_epoch_value if isinstance(per_epoch_value, int) and per_epoch_value > 0 else default_per_epoch
    epochs = int(config.get("epochs", 10)) if isinstance(config, dict) else 10
    total = per_epoch * epochs
    completed = max((int(row.get("completed_samples", 0)) for row in records), default=0)
    effective_batches = [int(row.get("effective_batch", 0)) for row in trains if int(row.get("effective_batch", 0)) > 0]
    consumed_draws = [
        int(row.get("consumed_draws", row.get("effective_batch", 0)))
        for row in trains
        if int(row.get("consumed_draws", row.get("effective_batch", 0))) > 0
    ]
    configured_batch = int(setup.get("effective_batch", 0)) if setup else 0
    if configured_batch < 1:
        configured_batch = int(config.get("batch_size", 1)) * int(config.get("gradient_accumulation_steps", 4))
    configured_batch = max(configured_batch, 1)
    derived_upper_bound = math.ceil(per_epoch / configured_batch)
    updates_per_epoch = int(setup.get("update_group_upper_bound", 0)) if setup else 0
    if updates_per_epoch < 1:
        updates_per_epoch = int(setup.get("updates_per_epoch", 0)) if setup else 0
    if updates_per_epoch < 1:
        updates_per_epoch = derived_upper_bound
    total_updates = int(setup.get("total_update_upper_bound", 0)) if setup else 0
    if total_updates < 1:
        total_updates = updates_per_epoch * epochs
    completed_updates = max(
        (int(row.get("step", 0)) for row in (*trains, *checkpoints)),
        default=0,
    )
    if setup:
        completed_updates = max(completed_updates, int(setup.get("resumed_step", 0)))
    step_seconds = [value for row in trains if (value := _number(row.get("seconds"))) is not None]
    measured_draws = sum(consumed_draws)
    measured_per_sample = sum(step_seconds) / measured_draws if step_seconds and measured_draws else None
    estimate, estimate_path = _estimate(run, stage)
    per_sample = measured_per_sample if measured_per_sample is not None else estimate.get("sample_seconds")
    validation_seconds = [
        value for row in validations if (value := _number(row.get("validation_s", row.get("seconds")))) is not None
    ]
    render_seconds = [value for row in renders if (value := _number(row.get("seconds"))) is not None]
    render_samples: list[dict] = []
    render_skips: list[dict] = []
    for row in renders:
        if isinstance(row.get("samples"), list):
            render_samples.extend(sample for sample in row["samples"] if isinstance(sample, dict))
        if isinstance(row.get("skipped"), list):
            render_skips.extend(skip for skip in row["skipped"] if isinstance(skip, dict))
    inference_samples = [row for row in render_samples if isinstance(row.get("inference_stats"), dict)]
    architecture_samples = [row for row in render_samples if isinstance(row.get("stage2_spec"), dict)]
    generated_psnr = [value for row in renders if (value := _number(row.get("generated_rgb_psnr"))) is not None]
    if not generated_psnr:
        generated_psnr = [
            value for row in render_samples if (value := _number(row.get("generated_rgb_psnr"))) is not None
        ]
    checkpoint_seconds = [
        value for row in checkpoints if (value := _number(row.get("checkpoint_s", row.get("seconds")))) is not None
    ]
    completed_epochs = max(
        (int(row.get("epoch", 0)) for row in validations),
        default=completed // per_epoch,
    )
    interval = max(int(config.get("validate_every_epochs", 1)), 1)
    validation_schedule = setup.get("validation_after_samples") if setup else None
    # Older logs have no explicit schedule. An empty one means training only.
    validation_total = (
        len(validation_schedule) if isinstance(validation_schedule, list) else math.ceil(epochs / interval)
    )
    render_total = validation_total if config.get("render_validation") else 0
    save_every = max(int(config.get("save_every_samples", 5000)), 1)
    checkpoint_total = _checkpoint_total(per_epoch, epochs, configured_batch, save_every)
    durations = {
        "sample_seconds": per_sample,
        "validation_seconds": fmean(validation_seconds) if validation_seconds else estimate.get("validation_seconds"),
        "render_seconds": fmean(render_seconds) if render_seconds else estimate.get("render_seconds"),
        "checkpoint_seconds": fmean(checkpoint_seconds) if checkpoint_seconds else estimate.get("checkpoint_seconds"),
    }
    remaining = {
        "samples": max(total - completed, 0),
        "validations": max(validation_total - len(validations), 0),
        "renders": max(render_total - len(renders), 0),
        "checkpoints": max(checkpoint_total - len(checkpoints), 0),
    }
    components = {
        "training": None if durations["sample_seconds"] is None else remaining["samples"] * durations["sample_seconds"],
        "validation": None
        if durations["validation_seconds"] is None
        else remaining["validations"] * durations["validation_seconds"],
        "render": None if durations["render_seconds"] is None else remaining["renders"] * durations["render_seconds"],
        "checkpoint": None
        if durations["checkpoint_seconds"] is None
        else remaining["checkpoints"] * durations["checkpoint_seconds"],
    }
    eta = sum(value for value in components.values() if value is not None)
    complete_eta = all(
        components[component] is not None or remaining[item] == 0
        for item, component in (
            ("samples", "training"),
            ("validations", "validation"),
            ("renders", "render"),
            ("checkpoints", "checkpoint"),
        )
    )
    epoch_estimate = None
    if per_sample is not None:
        epoch_estimate = per_epoch * per_sample
        if validation_total and durations["validation_seconds"] is not None:
            epoch_estimate += durations["validation_seconds"] / interval
        if render_total and durations["render_seconds"] is not None:
            epoch_estimate += durations["render_seconds"] / interval
        if durations["checkpoint_seconds"] is not None:
            epoch_estimate += checkpoint_total * durations["checkpoint_seconds"] / epochs

    trainable = [row for row in trains if int(row.get("effective_batch", 1)) > 0]
    losses = [value for row in trainable if (value := _number(row.get("loss"))) is not None]
    trainable_samples = [
        (sample, sample.get("losses", {})) for sample in samples if sample.get("losses", {}).get("trainable", 1)
    ]
    fm_losses = [
        value
        for sample, loss in trainable_samples
        if (value := _number(loss.get("loss_fm", sample.get("loss", loss.get("fm"))))) is not None
    ]
    auxiliary_summary: dict = {}
    if loss_mode in ("fm_mrs", "fm_mcd"):
        auxiliary_summary["total_loss_per_sample"] = _stats([
            value for _, loss in trainable_samples
            if (value := _number(loss.get("loss_total", loss.get("loss_train", loss.get("total"))))) is not None
        ])
    if loss_mode == "fm_mrs":
        residuals = [
            (value, loss["mrs_valid_tokens"])
            for _, loss in trainable_samples
            if (_number(loss.get("mrs_valid_tokens")) or 0) > 0 and (value := _number(loss.get("mrs"))) is not None
        ]
        auxiliary_summary["mrs_weight"] = _number(config.get("loss", {}).get("mrs_weight"))
        auxiliary_summary["mrs_loss_per_sample"] = {
            **_stats([value for value, _ in residuals]),
            "valid_tokens": sum(tokens for _, tokens in residuals),
        }
    if loss_mode == "fm_mcd":
        for key in ("mcd_weight", "mcd_tau", "mcd_residual_scale"):
            auxiliary_summary[key] = _number(config.get("loss", {}).get(key))
        paired = [loss for _, loss in trainable_samples if _number(loss.get("full_fm")) is not None]
        auxiliary_summary["mcd_loss_per_sample"] = _stats([
            value for loss in paired if (value := _number(loss.get("loss_mcd"))) is not None
        ])
        auxiliary_summary["paired_memory_per_sample"] = {
            key: _stats([value for loss in paired if (value := _number(loss.get(key))) is not None])
            for key in ("center_fm", "full_fm", "center_minus_full", "correction_rms",
                        "residual_rms", "correction_cosine", "improved_active_ratio")
        }
    epoch_seconds = [value for row in checkpoints if (value := _number(row.get("epoch_s"))) is not None]
    validation_values = []
    for row in validations:
        for key in ("score", "loss", "fm"):
            value = _number(row.get(key))
            if value is not None:
                validation_values.append({"epoch": row.get("epoch"), "key": key, "value": value})
                break
    optimizer = [value for row in trains if (value := _number(row.get("optimizer_s"))) is not None]
    peaks = {}
    for key in (
        "post_update_allocated_gib",
        "optimizer_state_gib",
        "peak_allocated_gib",
        "peak_reserved_gib",
    ):
        values = [value for row in trains if (value := _number(row.get(key))) is not None]
        peaks[key] = max(values) if values else None
    gradient_names = ("cooperative", "context", "gate", "score") if stage == "stage2" else ("lora",)
    if loss_mode == "fm_mrs":
        gradient_names = (*gradient_names, "mrs")
    gradients: dict[str, list[float]] = {name: [] for name in gradient_names}
    for row in trains:
        raw_groups = row.get("group_grad_norms")
        groups = raw_groups if isinstance(raw_groups, dict) else {}
        if stage == "stage1" and (value := _number(groups.get("lora", row.get("grad_norm")))) is not None:
            gradients["lora"].append(value)
        for name in gradient_names if stage == "stage2" else ():
            if (value := _number(groups.get(name))) is not None:
                gradients[name].append(value)
    oaca_rows = [sample for sample in samples if isinstance(sample.get("oaca_signals"), dict)]
    oaca_updates = next(
        (row["parameter_delta_groups"] for row in trains if isinstance(row.get("parameter_delta_groups"), dict)),
        None,
    )
    observed_group_updates = {
        name: sum(
            1
            for row in trains
            if row.get("updated") is True
            and isinstance(row.get("group_grad_norms"), dict)
            and (_number(row["group_grad_norms"].get(name)) or 0) > 0
        )
        for name in gradient_names
    }

    final_checkpoint = any(int(row.get("completed_samples", 0)) >= total for row in checkpoints)
    final_validation = not validation_total or any(
        int(row.get("completed_samples", 0)) >= total or int(row.get("epoch", 0)) >= epochs for row in validations
    )
    final_render = not render_total or any(int(row.get("epoch", -1)) >= epochs for row in renders)
    complete = completed >= total and total and final_checkpoint and final_validation and final_render
    if failures or nonfinite:
        status = "failed"
    elif complete:
        status = "completed"
    elif setup or trains:
        status = "running"
    else:
        status = "pending"
    return {
        "status": status,
        "stage": stage,
        "mode": mode,
        "reference_policy": reference_policy,
        "loss_mode": loss_mode,
        "directory": run.relative_to(ROOT).as_posix(),
        "log": (run / "train.jsonl").relative_to(ROOT).as_posix(),
        "records": len(records),
        "raw_records": len(raw_records),
        "superseded_records": superseded,
        "invalid_or_partial_records": invalid,
        "stability": {"failures": failures, "nonfinite_records": nonfinite},
        "epochs": {"completed": completed_epochs, "total": epochs},
        "samples": {"completed": completed, "per_epoch": per_epoch, "total": total},
        "updates": {
            "completed": completed_updates,
            "logged": len(trains),
            "per_epoch": updates_per_epoch,
            "total": setup.get("planned_updates", total_updates) if setup else total_updates,
            "upper_bound_per_epoch": updates_per_epoch,
            "upper_bound_total": total_updates,
            "actual_total": completed_updates if complete else None,
        },
        "effective_batch": {
            "configured": configured_batch,
            **_stats([float(value) for value in effective_batches]),
        },
        "consumed_draws": _stats([float(value) for value in consumed_draws]),
        "learning_rate": trains[-1].get("lr") if trains else None,
        "next_learning_rate": trains[-1].get("next_lr") if trains else None,
        "loss": {**_stats(losses), "latest": losses[-1] if losses else None},
        "fm_loss_per_sample": _stats(fm_losses),
        **auxiliary_summary,
        "epoch_seconds": _stats(epoch_seconds),
        "validation": {
            "count": len(validations),
            "expected": validation_total,
            "latest": validation_values[-1] if validation_values else None,
            "history": validation_values,
            "seconds": _stats(validation_seconds),
        },
        "renders": {
            "count": len(renders),
            "expected": render_total,
            "seconds": _stats(render_seconds),
            "successful_samples": len(render_samples),
            "skipped_samples": len(render_skips),
            "latest_skipped": render_skips[-1] if render_skips else None,
            "skipped": render_skips,
            "inference_samples": len(inference_samples),
            "latest_inference_stats": inference_samples[-1].get("inference_stats") if inference_samples else None,
            "latest_stage2_spec": architecture_samples[-1].get("stage2_spec") if architecture_samples else None,
            "generated_rgb_psnr": {
                **_stats(generated_psnr),
                "latest": generated_psnr[-1] if generated_psnr else None,
            },
        },
        "gradients": {
            key: {**_stats(values), "latest": values[-1] if values else None} for key, values in gradients.items()
        },
        "oaca": {
            "first_update_groups": oaca_updates,
            "signal_samples": len(oaca_rows),
            "latest_signals": oaca_rows[-1].get("oaca_signals") if oaca_rows else None,
            "latest_losses": oaca_rows[-1].get("losses") if oaca_rows else None,
            "phase": next((row.get("phase") for row in reversed(trains) if isinstance(row.get("phase"), str)), None),
            "observed_group_updates": observed_group_updates,
        },
        "optimizer_seconds": _stats(optimizer),
        "checkpoint_seconds": _stats(checkpoint_seconds),
        "gpu_memory_gib": peaks,
        "costs": _costs(samples),
        "eta": {
            "seconds": eta if complete_eta else None,
            "known_seconds": eta,
            "complete": complete_eta,
            "sample_seconds": per_sample,
            "source": "current_run" if measured_per_sample is not None else (estimate_path or "unavailable"),
            "durations": durations,
            "remaining": remaining,
            "components": components,
            "estimated_epoch_seconds": epoch_estimate,
        },
        "latest_checkpoint": checkpoints[-1] if checkpoints else None,
        "completion": {
            "checkpoint": final_checkpoint,
            "validation": final_validation,
            "render": final_render,
            "ready": bool(complete),
        },
    }


def _resource_history(experiment: Path, current: dict | None) -> dict:
    records, invalid = _events(experiment / "monitor" / "resources.jsonl")
    if current is not None and (not records or records[-1] != current):
        records.append(current)
    cpu = [value for row in records if (value := _number(row.get("cpu_rss_gib"))) is not None]
    gpu_rows = [row["gpu"] for row in records if isinstance(row.get("gpu"), dict)]

    def gpu_values(key: str) -> list[float]:
        return [value for row in gpu_rows if (value := _number(row.get(key))) is not None]

    latest = records[-1] if records else None
    return {
        "records": len(records),
        "invalid_or_partial_records": invalid,
        "current": latest,
        "cpu_rss_gib": {**_stats(cpu), "latest": cpu[-1] if cpu else None},
        "gpu": {
            key: {**_stats(values), "latest": values[-1] if values else None}
            for key in (
                "memory_total_mib",
                "memory_used_mib",
                "memory_free_mib",
                "gpu_utilization_percent",
                "memory_utilization_percent",
                "power_watts",
            )
            if (values := gpu_values(key)) or key == "memory_total_mib"
        },
    }


def _run_identity(run: Path) -> tuple[str, str]:
    config = _config(run, None)
    if config.get("stage") not in ("stage1", "stage2"):
        records, _invalid = _events(run / "train.jsonl")
        setup = next((row for row in reversed(records) if row.get("event") == "setup"), None)
        config = _config(run, setup)
    stage = config.get("stage")
    if stage not in ("stage1", "stage2"):
        stage = "stage2" if run.parent.name == "stage2" else "stage1"
    if stage == "stage2" and (variant := _stage2_variant(run, config)):
        mode, policy, loss_mode = variant
        objective = loss_mode.removeprefix("fm")
        suffix = "_next_active" if policy == "next_active" else ""
        return f"stage2/{mode}{objective}{suffix}", stage
    return stage, stage


def _runs(experiment: Path) -> dict[str, tuple[Path, str]]:
    if (
        (experiment / "train.jsonl").is_file()
        or (experiment / "config.yaml").is_file()
        or (experiment.parent.name == "stage2" and _stage2_variant(experiment, {}))
    ):
        name, stage = _run_identity(experiment)
        return {name: (experiment, stage)}
    candidates = {
        "stage1": (experiment / "stage1", "stage1"),
        "stage2/v_only": (experiment / "stage2" / "v_only", "stage2"),
        "stage2/qkv": (experiment / "stage2" / "qkv", "stage2"),
    }
    variants = {}
    for path in sorted((experiment / "stage2").glob("*")):
        name = f"stage2/{path.name}"
        if name not in candidates and path.is_dir() and _stage2_variant(path, {}):
            variants[name] = (path, "stage2")
    if variants:
        # Standalone variants can use an external Stage 1. Only the legacy comparison reserves three slots.
        existing = {name: run for name, run in candidates.items() if run[0].is_dir()}
        return existing | variants
    return candidates


def summarize(experiment: Path, resource: dict | None = None) -> dict:
    runs = {name: _stage_summary(run, stage) for name, (run, stage) in _runs(experiment).items()}
    if any(run["status"] == "failed" for run in runs.values()):
        status = "failed"
    elif runs and all(run["status"] == "completed" for run in runs.values()):
        status = "completed"
    elif any(run["status"] == "running" for run in runs.values()):
        status = "running"
    else:
        status = "pending"
    known_etas = [run["eta"]["seconds"] for run in runs.values() if run["eta"]["seconds"] is not None]
    known_partial_etas = [run["eta"]["known_seconds"] for run in runs.values()]
    return {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "experiment": experiment.relative_to(ROOT).as_posix(),
        "status": status,
        "resource": _resource_history(experiment, resource),
        "eta_seconds": sum(known_etas) if known_etas else None,
        "known_eta_seconds": sum(known_partial_etas),
        "runs": runs,
        "stages": runs,
    }


def _process_tree(pid: int) -> tuple[list[int], int, bool]:
    parents: dict[int, list[int]] = defaultdict(list)
    states: dict[int, str] = {}
    rss: dict[int, int] = {}
    page = os.sysconf("SC_PAGE_SIZE")
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            process = int(entry.name)
            tail = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            states[process] = tail[0]
            parents[int(tail[1])].append(process)
            rss[process] = int((entry / "statm").read_text().split()[1]) * page
        except (IndexError, OSError, ValueError):
            continue
    queue = deque([pid])
    tree = []
    while queue:
        process = queue.popleft()
        if process in tree:
            continue
        tree.append(process)
        queue.extend(parents.get(process, ()))
    alive = pid in states and states[pid] != "Z"
    return tree, sum(rss.get(process, 0) for process in tree), alive


def _gpu(gpu: int) -> dict | None:
    fields = "timestamp,name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,power.draw"
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu}",
                f"--query-gpu={fields}",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        values = [value.strip() for value in result.stdout.strip().split(",")]
        if len(values) != 8:
            return {"error": "unexpected nvidia-smi output"}
        names = (
            "timestamp",
            "name",
            "memory_total_mib",
            "memory_used_mib",
            "memory_free_mib",
            "gpu_utilization_percent",
            "memory_utilization_percent",
            "power_watts",
        )
        row: dict[str, object] = dict(zip(names, values, strict=True))
        for key in names[2:]:
            value = row[key]
            try:
                row[key] = float(value) if isinstance(value, (str, int, float)) else None
            except ValueError:
                row[key] = None
        return row
    except (FileNotFoundError, subprocess.SubprocessError) as error:
        return {"error": str(error)}


def resource_snapshot(pid: int, gpu: int) -> dict:
    processes, rss, alive = _process_tree(pid)
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "supervisor_pid": pid,
        "process_alive": alive,
        "processes": processes,
        "cpu_rss_gib": rss / 2**30,
        "gpu": _gpu(gpu),
    }


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def record(experiment: Path, resource: dict) -> None:
    """Append one resource snapshot and atomically publish its progress summary."""
    monitor = experiment / "monitor"
    monitor.mkdir(parents=True, exist_ok=True)
    with (monitor / "resources.jsonl").open("a") as stream:
        stream.write(json.dumps(resource, allow_nan=False) + "\n")
    _atomic_json(monitor / "summary.json", summarize(experiment, resource))


def watch(
    experiment: Path,
    pid: int,
    gpu: int,
    interval: float,
    *,
    snapshot: Callable[[int, int], dict] = resource_snapshot,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    while True:
        resource = snapshot(pid, gpu)
        record(experiment, resource)
        if not resource.get("process_alive"):
            return
        sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--experiment", default="outputs/v3")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--interval", type=float, default=15.0)
    args = parser.parse_args()
    experiment = _experiment(args.experiment)
    if args.watch:
        if args.pid is None or args.pid < 1 or not math.isfinite(args.interval) or args.interval <= 0:
            parser.error("--watch requires a positive --pid and --interval")
        if args.gpu < 0:
            parser.error("--gpu must be nonnegative")
        try:
            watch(experiment, args.pid, args.gpu, args.interval)
        except KeyboardInterrupt:
            pass
        return
    if args.pid is not None:
        parser.error("--pid is only valid with --watch")
    print(json.dumps(summarize(experiment), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
