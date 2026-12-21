"""Read-only resource and progress monitor for sequential HiCoD experiments."""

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


def _config(experiment: Path, stage: str, setup: dict | None) -> dict:
    if setup and isinstance(setup.get("config"), dict):
        return setup["config"]
    path = experiment / "configs" / f"{stage}.yaml"
    try:
        value = yaml.safe_load(path.read_text()) if path.is_file() else {}
    except (OSError, yaml.YAMLError):
        return {}
    return value if isinstance(value, dict) else {}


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
        if row.get("event") != "setup" or not isinstance(row.get("resumed_step"), int) or row["resumed_step"] <= 0:
            current.append(row)
            continue
        resumed_step = row["resumed_step"]
        pending_validation = row.get("pending_validation") is True
        pending_render = row.get("pending_render") is True
        resume_checkpoint = next(
            (
                record
                for record in reversed(current)
                if record.get("event") == "checkpoint" and record.get("step") == resumed_step
            ),
            None,
        )
        resume_epoch = resume_checkpoint.get("epoch") if resume_checkpoint else None
        kept = []
        for record in current:
            event = record.get("event")
            step = record.get("step")
            epoch = record.get("epoch")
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


def _stage_summary(experiment: Path, stage: str) -> dict:
    raw_records, invalid = _events(experiment / stage / "train.jsonl")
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
    config = _config(experiment, stage, setup)
    default_per_epoch = 150 if stage == "stage1" else 100
    per_epoch_value = setup.get("samples_per_epoch") if setup else None
    per_epoch = per_epoch_value if isinstance(per_epoch_value, int) and per_epoch_value > 0 else default_per_epoch
    epochs = int(config.get("epochs", 10)) if isinstance(config, dict) else 10
    total = per_epoch * epochs
    completed = max((int(row.get("completed_samples", 0)) for row in records), default=0)
    effective_batches = [int(row.get("effective_batch", 0)) for row in trains if int(row.get("effective_batch", 0)) > 0]
    effective = sum(effective_batches)
    configured_batch = int(setup.get("effective_batch", 0)) if setup else 0
    if configured_batch < 1:
        configured_batch = int(config.get("batch_size", 1)) * int(config.get("gradient_accumulation_steps", 4))
    configured_batch = max(configured_batch, 1)
    updates_per_epoch = int(setup.get("updates_per_epoch", 0)) if setup else math.ceil(per_epoch / configured_batch)
    if updates_per_epoch < 1:
        updates_per_epoch = math.ceil(per_epoch / configured_batch)
    total_updates = updates_per_epoch * epochs
    step_seconds = [value for row in trains if (value := _number(row.get("seconds"))) is not None]
    measured_per_sample = sum(step_seconds) / effective if step_seconds and effective else None
    estimate, estimate_path = _estimate(experiment, stage)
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
    checkpoint_seconds = [
        value for row in checkpoints if (value := _number(row.get("checkpoint_s", row.get("seconds")))) is not None
    ]
    completed_epochs = max(
        (int(row.get("epoch", 0)) for row in validations),
        default=completed // per_epoch,
    )
    interval = max(int(config.get("validate_every_epochs", 1)), 1)
    epoch_validations = math.ceil(epochs / interval)
    baseline_runs = int(bool(config.get("overfit_manifest")))
    validation_total = epoch_validations + baseline_runs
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
        if durations["validation_seconds"] is not None:
            epoch_estimate += durations["validation_seconds"] / interval
        if render_total and durations["render_seconds"] is not None:
            epoch_estimate += durations["render_seconds"] / interval
        if durations["checkpoint_seconds"] is not None:
            epoch_estimate += checkpoint_total * durations["checkpoint_seconds"] / epochs

    losses = [value for row in trains if (value := _number(row.get("loss"))) is not None]
    fm_losses = [
        value
        for sample in samples
        if (value := _number(sample.get("losses", {}).get("loss_fm", sample.get("loss")))) is not None
    ]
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
    # Utility remains readable for historical runs. New Stage 2 updates only OACA.
    gradients: dict[str, list[float]] = {"lora": [], "utility": [], "oaca": []}
    for row in trains:
        raw_groups = row.get("group_grad_norms")
        groups = raw_groups if isinstance(raw_groups, dict) else {}
        if (value := _number(groups.get("lora", row.get("grad_norm")))) is not None:
            gradients["lora"].append(value)
        if (value := _number(groups.get("utility"))) is not None:
            gradients["utility"].append(value)
        oaca_norms = [
            value
            for key in ("encoder", "readout", "value", "query", "key")
            if (value := _number(groups.get(key))) is not None
        ]
        if (value := _number(groups.get("oaca"))) is not None:
            oaca_norms.append(value)
        if oaca_norms:
            gradients["oaca"].append(math.sqrt(math.fsum(value * value for value in oaca_norms)))
    utility_rows = [sample for sample in samples if isinstance(sample.get("utility_signals"), dict)]
    first_utility_update = next(
        (row["utility_first_update"] for row in trains if isinstance(row.get("utility_first_update"), dict)),
        None,
    )
    oaca_rows = [sample for sample in samples if isinstance(sample.get("oaca_signals"), dict)]
    first_oaca_update = next(
        (
            update
            for row in trains
            if isinstance(
                update := row.get("oaca_first_update", row.get("parameter_delta_groups", {}).get("oaca")),
                dict,
            )
        ),
        None,
    )

    final_checkpoint = any(int(row.get("completed_samples", 0)) >= total for row in checkpoints)
    final_validation = any(
        not row.get("baseline")
        and (int(row.get("completed_samples", 0)) >= total or int(row.get("epoch", 0)) >= epochs)
        for row in validations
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
        "log": (experiment / stage / "train.jsonl").relative_to(ROOT).as_posix(),
        "records": len(records),
        "raw_records": len(raw_records),
        "superseded_records": superseded,
        "invalid_or_partial_records": invalid,
        "stability": {"failures": failures, "nonfinite_records": nonfinite},
        "epochs": {"completed": completed_epochs, "total": epochs},
        "samples": {"completed": completed, "per_epoch": per_epoch, "total": total},
        "updates": {
            "completed": int(trains[-1].get("step", len(trains))) if trains else 0,
            "logged": len(trains),
            "per_epoch": updates_per_epoch,
            "total": total_updates,
        },
        "effective_batch": {
            "configured": configured_batch,
            **_stats([float(value) for value in effective_batches]),
        },
        "learning_rate": trains[-1].get("lr") if trains else None,
        "loss": {**_stats(losses), "latest": losses[-1] if losses else None},
        "fm_loss_per_sample": _stats(fm_losses),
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
        },
        "gradients": {
            key: {**_stats(values), "latest": values[-1] if values else None} for key, values in gradients.items()
        },
        "utility": {
            "first_update": first_utility_update,
            "signal_samples": len(utility_rows),
            "latest_signals": utility_rows[-1].get("utility_signals") if utility_rows else None,
            "latest_losses": utility_rows[-1].get("losses") if utility_rows else None,
        },
        "oaca": {
            "first_update": first_oaca_update,
            "signal_samples": len(oaca_rows),
            "latest_signals": oaca_rows[-1].get("oaca_signals") if oaca_rows else None,
            "latest_losses": oaca_rows[-1].get("losses") if oaca_rows else None,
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


def summarize(experiment: Path, resource: dict | None = None) -> dict:
    stages = {stage: _stage_summary(experiment, stage) for stage in ("stage1", "stage2")}
    supervisor = _json_object(experiment / "status.json")
    supervisor_status = supervisor.get("status") if supervisor else None
    supervisor_stage = supervisor.get("stage") if supervisor else None
    if supervisor_status == "failed" or any(stage["status"] == "failed" for stage in stages.values()):
        status = "failed"
    elif supervisor_status == "completed":
        status = "completed"
    elif supervisor_status == "running" and supervisor_stage in ("stage1", "stage2"):
        status = supervisor_stage
    elif stages["stage2"]["status"] == "completed":
        status = "completed"
    elif stages["stage2"]["status"] == "running":
        status = "stage2"
    elif stages["stage1"]["status"] == "completed":
        status = "awaiting_stage2"
    elif stages["stage1"]["status"] == "running":
        status = "stage1"
    else:
        status = "pending"
    known_etas = [stage["eta"]["seconds"] for stage in stages.values() if stage["eta"]["seconds"] is not None]
    known_partial_etas = [stage["eta"]["known_seconds"] for stage in stages.values()]
    return {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "experiment": experiment.relative_to(ROOT).as_posix(),
        "status": status,
        "supervisor": supervisor,
        "resource": _resource_history(experiment, resource),
        "eta_seconds": sum(known_etas) if known_etas else None,
        "known_eta_seconds": sum(known_partial_etas),
        "stages": stages,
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
    parser.add_argument("--experiment", default="outputs/stage1_overfit75_25")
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
