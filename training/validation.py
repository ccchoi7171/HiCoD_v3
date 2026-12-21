"""Commit epoch metrics independently of the large, immutable training snapshot."""

from __future__ import annotations

import json
import math
from pathlib import Path

from models.ltx import project_path
from training.monitor import _atomic_json
from training.runtime import timestamp


def validation_schedule(cfg: dict, held_out: list, per_epoch: int) -> list[int]:
    """Return completed-sample boundaries for validation, including the final epoch when enabled."""
    if not held_out:
        return []
    final = cfg["epochs"]
    interval = cfg.get("validate_every_epochs", 1)
    return [epoch * per_epoch for epoch in range(interval, final, interval)] + [final * per_epoch]


def _metrics_path(output: Path, epoch: int) -> Path:
    return output / "validation" / f"epoch_{epoch:03d}" / "metrics.json"


def _apply_score(state: dict, value: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise FloatingPointError("Expected a finite validation score")
    count = state["completed_samples"]
    if state["history"] and state["history"][-1][0] >= count:
        raise ValueError("Duplicate or out-of-order validation result")
    state["history"] = [*state["history"], [count, value]]
    improved = state["best"] is None or value < state["best"]
    if improved:
        state["best"] = value
    return improved


def checkpoint_progress(path: Path, snapshot: dict) -> dict:
    """Reconcile a pre-validation snapshot with its own completed work, including through aliases."""
    state = snapshot[snapshot["data"].get("stage", "stage1")].copy()
    if not state.get("pending_validation"):
        return state
    if state["next_sample"] or state["epoch"] < 1:
        raise ValueError("Validation requires an epoch boundary")
    state["validation_id"] = snapshot["run_id"]
    metrics = _metrics_path(path.parent, state["epoch"])
    try:
        result = json.loads(metrics.read_text())
    except FileNotFoundError:
        return state
    if result["run_id"] != snapshot["run_id"]:
        # An earlier attempt at this epoch must never supply the new snapshot's score.
        return state
    if (
        result["step"] != snapshot["step"]
        or result["epoch"] != state["epoch"]
        or result["completed_samples"] != state["completed_samples"]
        or type(result["render_pending"]) is not bool
    ):
        raise ValueError(f"Inconsistent checkpoint validation result in {metrics}")
    if result["value"] is not None or snapshot["data"].get("stage") != "stage2":
        _apply_score(state, result["value"])
    state.pop("pending_validation")
    if result["render_pending"]:
        state["pending_render"] = True
    else:
        state.pop("validation_id")
    return state


def validate_checkpoint(
    model,
    held_out,
    cfg,
    output: Path,
    state: dict,
    step: int,
    *,
    evaluate,
    record,
    publish,
    score=None,
) -> None:
    """Commit Best after FM, then render. A resume can enter at either boundary."""
    log = output / "train.jsonl"
    epoch = state["epoch"]
    metrics = _metrics_path(output, epoch)
    token = state.pop("validation_id")
    result = {
        "run_id": token,
        "epoch": epoch,
        "step": step,
        "completed_samples": state["completed_samples"],
    }
    if cfg.get("resume") and not (output / "last.safetensors").exists():
        # An explicitly branched resume can start in an empty output directory.
        source = project_path(cfg["resume"])
        if source.parent != output:
            publish(source, output / f"epoch_{epoch:03d}.safetensors")
            publish(source, output / "last.safetensors")
    if state.pop("pending_validation", False):
        started = timestamp(model.device, True)
        measured = evaluate(model, held_out, cfg)
        seconds = timestamp(model.device, True) - started
        value = score(measured) if score else measured["loss"]
        improved = value is not None and _apply_score(state, value)
        record(
            log,
            event="validation",
            **result,
            **measured,
            **{"best_score" if score else "best": state["best"]},
            history=state["history"],
            improved=improved,
            validation_s=seconds,
        )
        if improved:
            publish(output / "last.safetensors", output / "best.safetensors")
        metrics.parent.mkdir(parents=True, exist_ok=True)
        _atomic_json(
            metrics,
            dict(result, value=value, render_pending=bool(cfg.get("render_validation"))),
        )
    state.pop("pending_render", None)
    if cfg.get("render_validation"):
        from training.render import render_validation

        rendered = render_validation(model, held_out, {**cfg, "_validation_id": token}, output, epoch)
        record(log, event="render", **rendered)
        previous = json.loads(metrics.read_text())
        _atomic_json(metrics, dict(result, value=previous["value"], render_pending=False))
