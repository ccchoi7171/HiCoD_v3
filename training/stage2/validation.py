"""One fixed supervised prediction for every held-out original."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from functools import partial
from statistics import fmean

import torch
from safetensors import safe_open

from hicod.dit import predict_joint
from hicod.oaca import OACAConfig
from models.ltx import project_path
from training.data import frame_count
from training.index import Sample
from training.observation import STRIDE
from training.runtime import timestamp
from training.stage2.active import Example, prepare, read_draw
from training.stage2.objective import (
    active_validity,
    memory_residual_loss,
    mrs_token_indices,
    oaca_loss,
)
from training.stage2.sampling import SamplerConfig, Stage2Plan, plan_sample


def descriptor(sample: Sample) -> tuple[str, int, str]:
    sample.assert_unchanged()
    return (
        f"{sample.subset}/{sample.id}",
        1 + (frame_count(sample) - 1) // STRIDE,
        "short" if sample.subset == "121f" else "long",
    )


def cases_for(sample: Sample, cfg: dict, *, validation: bool = False) -> list[Stage2Plan]:
    """Replay one fixed validation or dry-run draw with the shared hierarchical clock."""
    key, total, source = descriptor(sample)
    sampler = SamplerConfig.from_run(cfg)
    if validation or source == "short":
        return [plan_sample(key, total, source, sampler, seed=cfg["seed"], epoch=-1 if validation else 0)]
    if total > sampler.active_count and sampler.hierarchy.insertion_interval:
        return [plan_sample(key, total, source, sampler, seed=cfg["seed"], epoch=0)]
    if sampler.reference_policy == "next_active" and total > 1:
        return [plan_sample(key, total, source, sampler, seed=cfg["seed"], epoch=0, native=True)]
    return []


def validation_spec(cfg: dict, held_out: list[Sample], *, partial: bool = False) -> dict:
    """Bind the complete validation split and fixed draw policy to a checkpoint."""
    policy = {
        key: cfg[key]
        for key in (
            "seed",
            "precision",
            "spatial_mask",
            "hierarchical",
            "oaca",
            "loss",
        )
    }
    # Training repeats, warm-up quotas and depth remaps never affect a fixed
    # validation draw. Only the noise mixture and inference geometry do.
    policy["mode_probabilities"] = cfg["sampling"]["schedule"]["mode_probabilities"]
    policy["oaca"] = OACAConfig.from_dict(cfg["oaca"]).to_dict()
    # The published adapter is scored with FM, even when training also fits an MRS head.
    policy["loss"] = {"type": cfg["loss"]["type"]}
    policy["version"] = 3
    policy["score"] = "long_context_masked_flow_matching"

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
    errors = (error.masked_fill(~mask, 0).reshape(count, -1).sum(1) / flat_mask.sum(1).clamp_min(1)).tolist()
    # Keep completed Actives in the frame counts, but never score them as
    # low-noise predictions or include their errors in an FM average.
    per_frame = [loss if move else None for loss, move in zip(errors, plan.moving, strict=True)]
    stats: dict = {
        "frame_fm": per_frame,
        "active_tokens": velocity.size(1),
        "span": plan.ids[-1] - plan.ids[0],
    }
    for name, flags, wanted in (
        ("new", plan.new, True),
        ("existing", plan.new, False),
        ("moving", plan.moving, True),
        ("completed", plan.moving, False),
    ):
        values = [loss for loss, flag in zip(per_frame, flags, strict=True) if flag == wanted]
        stats[name + "_frames"] = len(values)
        stats[name + "_fm"] = _mean([loss for loss in values if loss is not None])
    return stats


def _active_mask(example: Example) -> torch.Tensor:
    nonzero = torch.tensor(
        [sigma > 0 for sigma in example.plan.sigmas],
        dtype=torch.bool,
        device=example.target.device,
    )
    moving = example.plan.moving
    return nonzero & torch.tensor(moving, dtype=torch.bool, device=example.target.device)


def predict_loss(
    model, example: Example, cfg: dict, *, profile: bool, disable_oaca: bool = False, fm_only: bool = False
):
    """Supervise the full prediction and, for eligible queries, the first local memory read."""
    window, info = example.window, example.info
    context = getattr(window, "observation_context", None)
    has_context = bool(context is not None and context.valid_count)
    oaca_stats: dict = {}
    start = timestamp(model.device, profile)
    predict = partial(
        predict_joint,
        model,
        window,
        example.context,
        example.context_mask,
        prompt_sigma=cfg["hierarchical"]["prompt_sigma"],
        disable_oaca=disable_oaca,
    )
    active_mask = _active_mask(example)
    validity = None
    residual_target = None
    capture: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    if cfg["loss"].get("mrs_weight", 0) and has_context and not (disable_oaca or fm_only):
        validity = active_validity(window, active_mask)
        indices = mrs_token_indices(window, validity[1])
        if indices.numel():
            if getattr(model, "mrs_projection", None) is None:
                raise ValueError("Positive mrs_weight requires the Stage 2 training projection")
            # Replay the Full pass's initial dropout state without advancing the training RNG.
            devices = [model.device] if model.device.type == "cuda" else []
            with torch.no_grad(), torch.random.fork_rng(devices=devices):
                center = predict(center_only=True)
                if center.shape != example.target.shape:
                    raise ValueError("Center velocity and FM target shapes must match")
                residual_target = (
                    example.target[0].index_select(0, indices).float() - center[0].index_select(0, indices).float()
                ).detach()
                del center
            if profile:
                info["mrs_center_s"] = timestamp(model.device, True) - start
            predict = partial(predict, mrs_capture=capture)
    velocity = predict(
        oaca_stats=oaca_stats if profile and has_context and not disable_oaca else None,
    )
    mrs = None
    if residual_target is not None:
        if len(capture) != 1:
            raise RuntimeError("Expected one differentiable capture from the first OACA memory query")
        delta_u, owner_index = capture.pop()
        mrs = memory_residual_loss(
            model.mrs_projection, delta_u, owner_index, indices, residual_target, window.active_count
        )
        del delta_u
    predicted = timestamp(model.device, profile)
    result = oaca_loss(
        window,
        velocity,
        example.target,
        active_mask,
        cfg["loss"],
        validity=validity,
        mrs=mrs,
        mrs_valid_tokens=residual_target.size(0) if residual_target is not None else 0,
    )
    info["losses"] = {
        **result.stats,
        "loss_fm": result.stats["fm"],
        "loss_train": result.stats["total"],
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
            "reference_policy": cfg["oaca"].get("reference_policy", "midpoint"),
            "blocks": serial_stats,
        }
        if serial_stats:
            info["oaca_signals"] = {
                key: _mean([stats[key] for stats in serial_stats.values() if key in stats])
                for key in ("gate", "delta_v_rms", "delta_v_ratio", "context_score_rms")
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
    """Score adapters on fixed FM draws. A training model can also report its MRS objective."""
    modes = [(module, module.training) for module in model.modules()]
    python_rng = random.getstate()
    rows: list[dict] = []
    configured_weight = cfg["loss"].get("mrs_weight", 0.0)
    include_mrs = bool(configured_weight and not disable_oaca and getattr(model, "mrs_projection", None) is not None)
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
                result, velocity = predict_loss(
                    model, ex, cfg, profile=True, disable_oaca=disable_oaca, fm_only=not include_mrs
                )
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
    path_losses: dict[str, list[float]] = {
        key: [] for key in ("long_context", "long_native", "short_context", "short_native")
    }
    for row in rows:
        if row["losses"].get("valid_tokens", 0):
            path = "context" if row.get("oaca_applicable") else "native"
            path_losses[f"{row['source']}_{path}"].append(row["losses"]["loss_fm"])
    score = _mean(path_losses["long_context"])
    by_active = {
        name: {
            "frames": sum(row.get(name + "_frames", 0) for row in rows),
            "fm": _mean([row[name + "_fm"] for row in rows if row.get(name + "_fm") is not None]),
        }
        for name in ("existing", "new", "moving", "completed")
    }
    noise: dict[str, list[float]] = {
        "[0,.25)": [],
        "[.25,.5)": [],
        "[.5,.75)": [],
        "[.75,1]": [],
    }
    for row in rows:
        for sigma, loss in zip(row["sigmas"], row["frame_fm"], strict=True):
            if loss is None:
                continue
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
        for key in ("gate", "delta_v_rms", "delta_v_ratio", "context_score_rms")
    }
    mrs_rows = [row["losses"] for row in rows if row["losses"]["mrs_valid_tokens"]]
    return {
        "loss": fmean(row["losses"]["loss_train"] for row in rows),
        "loss_policy": "masked_flow_matching+mrs" if include_mrs else "masked_flow_matching",
        "fm": fmean(row["losses"]["loss_fm"] for row in rows),
        "mrs": {
            "configured_weight": configured_weight,
            "effective_weight": configured_weight if include_mrs else 0.0,
            "samples": len(mrs_rows),
            "valid_tokens": sum(row["mrs_valid_tokens"] for row in mrs_rows),
            "mean_eligible_loss": _mean([row["mrs"] for row in mrs_rows]),
        },
        "score": score,
        "score_policy": "long_context_masked_flow_matching",
        "by_source": by_source,
        "by_path": {name: {"samples": len(values), "fm": _mean(values)} for name, values in path_losses.items()},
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
            "reference_policy": cfg["oaca"].get("reference_policy", "midpoint"),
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
