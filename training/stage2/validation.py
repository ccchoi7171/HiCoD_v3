"""One fixed supervised prediction for every held-out original."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from statistics import fmean

import torch
from safetensors import safe_open

from hicod.dit import predict_joint
from models.ltx import project_path
from training.observation import STRIDE
from training.stage1.active import _frame_count, timestamp
from training.stage1.index import Sample
from training.stage2.active import Example, prepare, read_draw
from training.stage2.objective import oaca_loss
from training.stage2.sampling import SamplerConfig, Stage2Plan, plan_sample

SCORE_WEIGHTS = {"short": 0.2, "long": 0.8}


def descriptor(sample: Sample) -> tuple[str, int, str]:
    sample.assert_unchanged()
    return (
        f"{sample.subset}/{sample.id}",
        1 + (_frame_count(sample) - 1) // STRIDE,
        "short" if sample.subset == "121f" else "long",
    )


def cases_for(sample: Sample, cfg: dict, *, validation: bool = False) -> list[Stage2Plan]:
    """Replay one fixed validation or dry-run draw with the shared V2 clock."""
    key, total, source = descriptor(sample)
    epoch = -1 if validation else 0
    return [
        plan_sample(
            key,
            total,
            source,
            SamplerConfig.from_dict(cfg["sampling"]),
            seed=cfg["seed"],
            epoch=epoch,
        )
    ]


def validation_spec(cfg: dict, held_out: list[Sample], *, partial: bool = False) -> dict:
    """Bind the complete validation split and fixed draw policy to a checkpoint."""
    policy = {
        key: cfg[key]
        for key in (
            "seed",
            "precision",
            "spatial_mask",
            "hierarchical",
            "sampling",
            "oaca",
            "loss",
        )
    }
    policy["version"] = 1
    policy["score"] = SCORE_WEIGHTS

    def digest(value) -> str:
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    members: dict[str, str] = {
        f"{sample.subset}/{sample.id}": digest((sample.group, sample.source, sample.frames, sample.snapshot()))
        for sample in held_out
    }
    policy_digest = digest(policy)
    spec = {"policy": policy_digest, "members": members}
    if cfg["resume"]:
        with safe_open(project_path(cfg["resume"]), framework="pt") as stream:
            saved = json.loads((stream.metadata() or {}).get("hicod_validation", "{}"))
        saved_members = saved.get("members", {}) if isinstance(saved, dict) else {}
        if not isinstance(saved_members, dict):
            saved_members = {}
        same_members = members.items() <= saved_members.items() if partial else members == saved_members
        if policy_digest != (saved.get("policy") if isinstance(saved, dict) else None) or not same_members:
            raise ValueError("Different validation settings, split or source files from this Stage 2 adapter")
    return spec


def _metrics(example: Example, velocity: torch.Tensor) -> dict:
    mask = example.window.generation_mask[:, : velocity.size(1)]
    error = (velocity.detach().float() - example.target.float()).square().mean(-1)
    plan = example.plan
    count = len(plan.ids)
    flat_mask = mask.reshape(count, -1)
    per_frame = ((error * mask).reshape(count, -1).sum(1) / flat_mask.sum(1).clamp_min(1)).tolist()
    stats: dict = {
        "frame_fm": per_frame,
        "active_tokens": velocity.size(1),
        "span": plan.ids[-1] - plan.ids[0],
    }
    for name, wanted in (("new", True), ("existing", False)):
        values = [loss for loss, is_new in zip(per_frame, plan.new, strict=True) if is_new == wanted]
        stats[name + "_frames"] = len(values)
        stats[name + "_fm"] = fmean(values) if values else None
    moving = tuple(getattr(plan, "moving", ()) or (True,) * count)
    for name, wanted in (("moving", True), ("paused", False)):
        values = [loss for loss, is_moving in zip(per_frame, moving, strict=True) if is_moving == wanted]
        stats[name + "_frames"] = len(values)
        stats[name + "_fm"] = fmean(values) if values else None
    return stats


def _active_mask(example: Example) -> torch.Tensor:
    nonzero = torch.tensor([sigma > 0 for sigma in example.plan.sigmas], dtype=torch.bool, device=example.target.device)
    moving = tuple(getattr(example.plan, "moving", ()) or (True,) * len(example.plan.ids))
    return nonzero & torch.tensor(moving, dtype=torch.bool, device=example.target.device)


def predict_loss(model, example: Example, cfg: dict, *, profile: bool, disable_oaca: bool = False):
    """Run one supervised OACA prediction, optionally taking the native Stage 1 path."""
    window, info = example.window, example.info
    context = getattr(window, "observation_context", None)
    has_context = bool(context is not None and context.valid_count)
    oaca_stats: dict = {}
    start = timestamp(model.device, profile)
    velocity = predict_joint(
        model,
        window,
        example.context,
        example.context_mask,
        prompt_sigma=cfg["hierarchical"]["prompt_sigma"],
        disable_oaca=disable_oaca,
        oaca_stats=oaca_stats if profile and has_context and not disable_oaca else None,
        profile=profile,
    )
    predicted = timestamp(model.device, profile)
    result = oaca_loss(window, velocity, example.target, _active_mask(example), cfg["loss"])
    # A native bypass can still be evaluated, but the frozen Stage 1 model has
    # no Stage 2 parameter path for this draw.
    trainable = bool(result.trainable and has_context and not disable_oaca)
    result = replace(result, trainable=trainable, stats={**result.stats, "trainable": int(trainable)})
    info["losses"] = {
        **result.stats,
        "loss_fm": float(result.fm.detach()),
        "loss_train": float(result.total.detach()),
    }
    info["oaca_applicable"] = has_context
    if profile:
        serial_stats: dict[int, dict[str, float]] = {int(block): {} for block in oaca_stats}
        tensor_entries = [
            (int(block), name, value.detach().float().reshape(()))
            for block, values in oaca_stats.items()
            for name, value in values.items()
            if isinstance(value, torch.Tensor)
        ]
        tensor_values = torch.stack([value for _, _, value in tensor_entries]).cpu().tolist() if tensor_entries else []
        for (block, name, _), value in zip(tensor_entries, tensor_values, strict=True):
            serial_stats[block][name] = value
        for block, values in oaca_stats.items():
            for name, value in values.items():
                if not isinstance(value, torch.Tensor):
                    serial_stats[int(block)][name] = float(value)
        info["oaca"] = {
            "enabled": has_context and not disable_oaca,
            "mode": cfg["oaca"]["mode"],
            "blocks": serial_stats,
        }
        if serial_stats:
            info["oaca_signals"] = {
                key: _mean([stats[key] for stats in serial_stats.values() if key in stats])
                for key in ("delta_v_rms", "context_score_rms")
            }
        info.update(forward_s=predicted - start, **_metrics(example, velocity))
    return result, velocity


def peak(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"allocated_gib": 0, "reserved_gib": 0}
    return {
        "allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
    }


def _mean(values: Sequence[float | int]) -> float | None:
    return fmean(values) if values else None


@torch.no_grad()
def evaluate(model, held_out, cfg, *, diagnose=False, disable_oaca=False) -> dict:
    """Evaluate fixed FM draws and optional identical-input OACA ON/OFF diagnostics."""
    modes = [(module, module.training) for module in model.modules()]
    python_rng = random.getstate()
    rows: list[dict] = []
    try:
        model.eval()
        devices = [model.device] if model.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            random.seed(cfg["seed"])
            torch.random.default_generator.manual_seed(cfg["seed"])
            if devices:
                torch.cuda.manual_seed(cfg["seed"])
            for sample in held_out:
                plan = cases_for(sample, cfg, validation=True)[0]
                if devices:
                    torch.cuda.reset_peak_memory_stats(model.device)
                draw = read_draw(sample, cfg, plan, plan.seed, validation=True)
                ex = prepare(model, draw, cfg, None, profile=True)
                result, velocity = predict_loss(model, ex, cfg, profile=True, disable_oaca=disable_oaca)
                if not torch.isfinite(result.total):
                    raise FloatingPointError("Non-finite Stage 2 validation loss")
                ex.info.update(peak(model.device))
                if ex.info["oaca_applicable"] and not disable_oaca and (diagnose or cfg["validation"]["oaca_ablation"]):
                    if devices:
                        torch.cuda.reset_peak_memory_stats(model.device)
                    on_losses = dict(ex.info["losses"])
                    off, velocity_off = predict_loss(model, ex, cfg, profile=False, disable_oaca=True)
                    ex.info["losses"] = on_losses
                    delta = velocity.detach().float() - velocity_off.detach().float()
                    ex.info["oaca_ablation"] = {
                        "fm_on": float(result.fm.detach()),
                        "fm_off": float(off.fm.detach()),
                        "fm_delta": float(result.fm.detach() - off.fm.detach()),
                        "velocity_delta_rms": delta.square().mean().sqrt().item(),
                        "velocity_delta_relative": (
                            delta.square().mean().sqrt()
                            / velocity_off.detach().float().square().mean().sqrt().clamp_min(1e-12)
                        ).item(),
                        **peak(model.device),
                    }
                rows.append(ex.info)
                del draw, ex, velocity
    finally:
        for module, mode in modes:
            module.training = mode
        random.setstate(python_rng)
    if not rows:
        raise ValueError("No held-out cases")

    by_source = {}
    for source in ("short", "long"):
        selected = [row for row in rows if row["source"] == source]
        by_source[source] = {
            "samples": len(selected),
            "fm": _mean([row["losses"]["loss_fm"] for row in selected]),
        }
    short_fm, long_fm = by_source["short"]["fm"], by_source["long"]["fm"]
    score = None
    if short_fm is not None and long_fm is not None:
        score = SCORE_WEIGHTS["short"] * short_fm + SCORE_WEIGHTS["long"] * long_fm
    by_active = {
        name: {
            "frames": sum(row.get(name + "_frames", 0) for row in rows),
            "fm": _mean([row[name + "_fm"] for row in rows if row.get(name + "_fm") is not None]),
        }
        for name in ("existing", "new", "moving", "paused")
    }
    noise: dict[str, list[float]] = {
        "[0,.25)": [],
        "[.25,.5)": [],
        "[.5,.75)": [],
        "[.75,1]": [],
    }
    for row in rows:
        for sigma, loss in zip(row["sigmas"], row["frame_fm"], strict=True):
            key = (
                "[0,.25)" if sigma < 0.25 else "[.25,.5)" if sigma < 0.5 else "[.5,.75)" if sigma < 0.75 else "[.75,1]"
            )
            noise[key].append(loss)
    ablations = [row["oaca_ablation"] for row in rows if "oaca_ablation" in row]
    oaca_blocks = [stats for row in rows for stats in row.get("oaca", {}).get("blocks", {}).values()]
    applicable = [row for row in rows if row.get("oaca_applicable")]
    enabled = [row for row in rows if row.get("oaca", {}).get("enabled")]
    context_counts = [int(row.get("context_active_count", 0)) for row in applicable]
    oaca_summary = {
        key: _mean([float(stats[key]) for stats in oaca_blocks if key in stats])
        for key in ("delta_v_rms", "context_score_rms")
    }
    return {
        "loss": fmean(row["losses"]["loss_train"] for row in rows),
        "fm": fmean(row["losses"]["loss_fm"] for row in rows),
        "score": score,
        "score_weights": dict(SCORE_WEIGHTS),
        "by_source": by_source,
        "by_active": by_active,
        "by_noise": {key: {"frames": len(values), "fm": _mean(values)} for key, values in noise.items()},
        "oaca_ablation": {
            "samples": len(ablations),
            "fm_on": _mean([row["fm_on"] for row in ablations]),
            "fm_off": _mean([row["fm_off"] for row in ablations]),
            "fm_delta": _mean([row["fm_delta"] for row in ablations]),
            "velocity_delta_rms": _mean([row["velocity_delta_rms"] for row in ablations]),
            "velocity_delta_relative": _mean([row["velocity_delta_relative"] for row in ablations]),
        },
        "oaca": {
            "mode": cfg["oaca"]["mode"],
            "applicable_samples": len(applicable),
            "enabled_samples": len(enabled),
            "bypass_samples": len(rows) - len(applicable),
            "bypass_ratio": (len(rows) - len(applicable)) / len(rows),
            "fm": _mean([row["losses"]["loss_fm"] for row in applicable]),
            "valid_active_count": sum(context_counts),
            "valid_active_mean": _mean(context_counts),
            "blocks": len(oaca_blocks),
            **oaca_summary,
        },
        "stride_counts": dict(Counter(row["stride"] for row in rows)),
        "samples": rows,
    }
