"""Memory Correction Direction on generated velocity rows of each physical Active."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class MCDResult:
    loss: Tensor
    stats: dict[str, int | float | None]


PAIRED_METRICS = (
    "center_fm",
    "full_fm",
    "center_minus_full",
    "correction_rms",
    "residual_rms",
    "correction_residual_dot",
    "correction_cosine",
    "correction_energy",
    "correction_gain",
    "improved_active_ratio",
)


def empty_mcd_stats() -> dict[str, int | float | None]:
    """A missing counterfactual has no measured errors or direction."""
    return {
        **dict.fromkeys(PAIRED_METRICS),
        "correction_cosine_count": 0,
        "valid_memory_tokens": 0,
        "valid_memory_actives": 0,
    }


def memory_correction_loss(
    full: Tensor,
    center: Tensor,
    target: Tensor,
    owner_ids: Tensor,
    *,
    owners_per_sample: int,
    tau: float,
    residual_scale: float,
    batch_size: int = 1,
) -> MCDResult:
    """Score selected [token, velocity channel] rows. Center and target are constants.

    owner_ids assigns each row to sample * owners_per_sample + its native Active
    slot. No row for an owner means that it does not participate. Unused slots
    permit different layouts per sample, including samples without supervision.
    """
    if (
        full.ndim != 2
        or full.shape != center.shape
        or full.shape != target.shape
        or not full.size(1)
        or any(not value.is_floating_point() or value.device != full.device for value in (full, center, target))
    ):
        raise ValueError("Expected aligned floating-point Full, Center and target velocity rows")
    if owner_ids.shape != (full.size(0),) or owner_ids.dtype != torch.long or owner_ids.device != full.device:
        raise ValueError("Expected one integer Active slot per selected velocity row on the same device")
    if type(batch_size) is not int or batch_size <= 0 or type(owners_per_sample) is not int or owners_per_sample <= 0:
        raise ValueError("Expected a positive batch size and positive number of owner slots per sample")
    if any(not math.isfinite(x) or x <= 0 for x in (tau, residual_scale)):
        raise ValueError("MCD tau and residual scale must be finite and positive")
    dtype = torch.float64 if torch.float64 in (full.dtype, center.dtype, target.dtype) else torch.float32
    prediction = full.to(dtype)
    if not full.size(0):
        return MCDResult(prediction.sum(), empty_mcd_stats())

    slot_count = batch_size * owners_per_sample
    counts = torch.bincount(owner_ids, minlength=slot_count)
    if counts.numel() != slot_count:
        raise ValueError("A selected velocity row refers to an owner outside its batch")
    order = torch.argsort(owner_ids, stable=True)
    occupied = counts.reshape(batch_size, owners_per_sample) > 0
    owners_in_sample = occupied.sum(dim=1).clamp_min(1)

    def owner_means(token_values: Tensor) -> Tensor:
        # Only small per-token moments are sorted. Empty owner slots reduce to zero.
        sums = torch.segment_reduce(token_values.index_select(0, order), "sum", lengths=counts)
        return (sums / counts.clamp_min(1)[:, None]).reshape(batch_size, owners_per_sample, -1)

    def sample_mean(owner_values: Tensor) -> Tensor:
        return (owner_values.masked_fill(~occupied, 0).sum(dim=1) / owners_in_sample).mean()

    teacher = center.detach().to(dtype)
    label = target.detach().to(dtype)
    residual = label - teacher
    correction = prediction - teacher
    dot, energy = owner_means(
        torch.stack(
            ((residual * correction).mean(dim=1), correction.square().mean(dim=1)),
            dim=1,
        )
    ).unbind(dim=-1)
    loss = sample_mean(-dot / (residual_scale * (energy + tau**2).sqrt()))

    with torch.no_grad():
        residual_energy, full_error = owner_means(
            torch.stack(
                (
                    residual.square().mean(dim=1),
                    (prediction - label).square().mean(dim=1),
                ),
                dim=1,
            )
        ).unbind(dim=-1)
        correction_rms, residual_rms = energy.sqrt(), residual_energy.sqrt()
        defined = occupied & (correction_rms > 0) & (residual_rms > 0)
        # An undefined direction contributes neither to a cosine numerator nor its count.
        cosine = dot / (correction_rms * residual_rms).masked_fill(~defined, 1)
        cosine_counts = defined.sum(dim=1)
        cosine_by_sample = cosine.masked_fill(~defined, 0).sum(dim=1) / cosine_counts.clamp_min(1)
        measured = {
            "center_fm": sample_mean(residual_energy),
            "full_fm": sample_mean(full_error),
            "center_minus_full": sample_mean(residual_energy - full_error),
            "correction_rms": sample_mean(correction_rms),
            "residual_rms": sample_mean(residual_rms),
            "correction_residual_dot": sample_mean(dot),
            "correction_cosine": cosine_by_sample.sum() / (cosine_counts > 0).sum().clamp_min(1),
            "correction_energy": sample_mean(energy),
            "correction_gain": sample_mean(2 * dot - energy),
            "improved_active_ratio": sample_mean((full_error < residual_energy).to(dtype)),
            "correction_cosine_count": cosine_counts.sum(),
            "valid_memory_actives": occupied.sum(),
        }
        values = torch.stack(tuple(measured.values())).cpu().tolist()
    stats = dict(zip(measured, values, strict=True))
    stats["valid_memory_actives"] = int(stats["valid_memory_actives"])
    stats["correction_cosine_count"] = int(stats["correction_cosine_count"])
    if not stats["correction_cosine_count"]:
        stats["correction_cosine"] = None
    stats["valid_memory_tokens"] = full.size(0)
    return MCDResult(loss, stats)
