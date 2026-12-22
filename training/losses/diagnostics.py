"""Single-draw MCD gradient measurements for the opt-in Stage 2 dry run."""

from __future__ import annotations

import math
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial

import torch
from torch import Tensor, nn

from hicod.oaca import trainable_manifest
from training.stage2.optimization import mcd_parameters

MCD_WEIGHTS = (0.001, 0.002, 0.005, 0.01, 0.02)


@dataclass
class _Moments:
    fm2: float = 0.0
    mcd2: float = 0.0
    dot: float = 0.0
    trainable: int = 0
    frozen: int = 0
    routed: int = 0
    fm_connected: int = 0
    fm_zero: int = 0
    mcd_connected: int = 0
    mcd_zero: int = 0

    def norm(self, fm_scale: float, mcd_scale: float) -> float:
        squared = fm_scale**2 * self.fm2 + mcd_scale**2 * self.mcd2 + 2 * fm_scale * mcd_scale * self.dot
        return math.sqrt(max(0.0, squared))


def _scopes(row: dict, blocks: set[int]) -> list[str]:
    role = row["role"]
    names = ["all", role]
    if role != "cooperative":
        names.append("oaca")
    if role == "score":
        names.append("joint_memory_q" if row["target"] == "query.weight" else "joint_memory_k")
    if role == "context" and row["target"] in ("attn1.to_q", "attn1.to_k", "attn1.to_v"):
        names.append("context_" + row["target"][-1])
    if role == "gate" or (role == "context" and row["target"] == "attn1.to_v"):
        # Shared Context V also supplies the local memory value. A parameter
        # gradient cannot attribute these two uses to distinct operations.
        names.append("memory_value")
    if row["block"] in blocks:
        names += [f"block/{row['block']}/{name}" for name in names]
    return names


def _energy_and_dot(gradient: Tensor, fm: Tensor | None) -> tuple[float, float]:
    # Inputs are on CPU. Bound temporary FP64 storage even for 22B projections.
    chunk_size = 262_144
    flat = gradient.reshape(-1)
    other = None if fm is None else fm.reshape(-1)
    energy = dot = 0.0
    for start in range(0, flat.numel(), chunk_size):
        current = flat[start : start + chunk_size].double()
        energy += current.dot(current).item()
        if other is not None:
            dot += current.dot(other[start : start + chunk_size].double()).item()
    if not math.isfinite(energy) or not math.isfinite(dot):
        raise FloatingPointError("Non-finite gradient in Stage 2 MCD diagnostic")
    return energy, dot


def _cosine(dot: float, left: float, right: float) -> float | None:
    return max(-1.0, min(1.0, dot / (left * right))) if left and right else None


def _clip_scale(norm: float, max_norm: float) -> float:
    # The single L2 clip in finish_update uses torch.nn.utils.clip_grad_norm_.
    return min(1.0, max_norm / (norm + 1e-6))


def _summarize(m: _Moments, fm_clip: float, combined_clips: dict[float, float]) -> dict:
    fm, mcd = math.sqrt(m.fm2), math.sqrt(m.mcd2)
    weights = {}
    for weight, clip in combined_clips.items():
        norm = m.norm(1.0, weight)
        cosine = _cosine(m.fm2 + weight * m.dot, fm, norm)
        # Compare two independently globally clipped alternatives. Even
        # Cooperative can change magnitude when the global clip factor shifts.
        delta = m.norm(clip - fm_clip, clip * weight)
        weights[str(weight)] = {
            "weighted_mcd_norm": weight * mcd,
            "weighted_mcd_over_fm": weight * mcd / fm if fm else None,
            "combined_norm": norm,
            "combined_fm_cosine": cosine,
            "combined_fm_angle_degrees": None if cosine is None else math.degrees(math.acos(cosine)),
            "fm_only_clipped_norm": fm_clip * fm,
            "combined_clipped_norm": clip * norm,
            "weighted_mcd_in_clipped_combined_norm": clip * weight * mcd,
            "clipped_change_from_fm_only_norm": delta,
            "clipped_change_over_fm_only": delta / (fm_clip * fm) if fm else None,
        }
    return {
        "trainable_tensors": m.trainable,
        "frozen_tensors": m.frozen,
        "fm_connected": m.fm_connected,
        "fm_zero": m.fm_zero,
        "mcd_routed": m.routed,
        "mcd_connected": m.mcd_connected,
        "mcd_zero": m.mcd_zero,
        "fm_norm": fm,
        "mcd_norm": mcd,
        "fm_mcd_cosine": _cosine(m.dot, fm, mcd),
        "weights": weights,
    }


def diagnose_mcd_gradients(
    fm: Tensor,
    mcd: Tensor,
    base: nn.Module,
    groups: dict,
    *,
    max_norm: float,
    blocks=None,
) -> dict:
    """Measure both unweighted gradients on one existing graph without stepping.

    Both backwards stream leaf gradients to CPU and release their accelerator
    storage. Only FM gradients of MCD-routed leaves survive between traversals.
    The resulting two norms and inner product determine all five comparisons,
    including the single global clipping operation for this draw. An isolated
    dry run must start with empty .grad buffers.
    """
    if not math.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("Diagnostic max_norm must be finite and positive")
    if any(loss is None or loss.ndim or not loss.requires_grad for loss in (fm, mcd)):
        raise ValueError("MCD diagnostics require two differentiable scalar losses on one eligible draw")
    nblocks = len(base.transformer_blocks)
    selected = {0, nblocks // 2, nblocks - 1} if blocks is None else set(blocks)
    if any(type(index) is not int or not 0 <= index < nblocks for index in selected):
        raise ValueError("Diagnostic block indices must index the Stage 2 transformer")
    parameters = dict(base.named_parameters())
    role_by_id = {id(p): name for name, params in groups.items() for p in params}
    routed = tuple(mcd_parameters(groups))
    routed_ids = {id(p) for p in routed}
    optimized = []
    scopes: dict[int, list[str]] = {}
    moments: dict[str, _Moments] = {}
    for row in trainable_manifest(base):
        parameter = parameters[row["name"]]
        key = id(parameter)
        if role_by_id.get(key) != row["role"]:
            raise ValueError(f"Incorrect Stage 2 optimizer role for {row['name']}")
        if parameter.grad is not None:
            raise ValueError("Run MCD diagnostics on a fresh probe with no pending gradient accumulation")
        scopes[key] = _scopes(row, selected)
        if parameter.requires_grad:
            optimized.append(parameter)
        for scope in scopes[key]:
            row_stats = moments.setdefault(scope, _Moments())
            row_stats.trainable += int(parameter.requires_grad)
            row_stats.frozen += int(not parameter.requires_grad)
            row_stats.routed += int(key in routed_ids)
    if role_by_id.keys() != scopes.keys() or not routed:
        raise ValueError("MCD diagnostics require the native Stage 2 optimizer groups without an MRS head")

    fm_cache: dict[int, Tensor] = {}

    def collect(parameter: nn.Parameter, *, auxiliary: bool) -> None:
        key = id(parameter)
        gradient = parameter.grad.detach().cpu()
        parameter.grad = None
        previous = fm_cache.pop(key, None) if auxiliary else None
        energy, dot = _energy_and_dot(gradient, previous)
        if not auxiliary and key in routed_ids and energy:
            fm_cache[key] = gradient
        for scope in scopes[key]:
            row_stats = moments[scope]
            if auxiliary:
                row_stats.mcd_connected += 1
                row_stats.mcd_zero += int(energy == 0)
                row_stats.mcd2 += energy
                row_stats.dot += dot
            else:
                row_stats.fm_connected += 1
                row_stats.fm_zero += int(energy == 0)
                row_stats.fm2 += energy

    for loss, inputs, auxiliary in ((fm, optimized, False), (mcd, routed, True)):
        with ExitStack() as stack:
            for parameter in inputs:
                handle = parameter.register_post_accumulate_grad_hook(partial(collect, auxiliary=auxiliary))
                stack.callback(handle.remove)
            try:
                torch.autograd.backward(loss, inputs=inputs, retain_graph=not auxiliary)
            finally:
                for parameter in inputs:
                    parameter.grad = None
    fm_cache.clear()
    total = moments["all"]
    fm_clip = _clip_scale(math.sqrt(total.fm2), max_norm)
    combined_clips = {weight: _clip_scale(total.norm(1.0, weight), max_norm) for weight in MCD_WEIGHTS}
    return {
        "reverse_passes": 2,
        "weights": list(MCD_WEIGHTS),
        "blocks": sorted(selected),
        "clipping_scope": "all_trainable_parameters_single_draw",
        "max_grad_norm": max_norm,
        "fm_only_clip_scale": fm_clip,
        "combined_clip_scales": {str(weight): value for weight, value in combined_clips.items()},
        "groups": {name: _summarize(values, fm_clip, combined_clips) for name, values in moments.items()},
    }
