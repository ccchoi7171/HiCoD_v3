"""Decode and pack one replayable Stage 2 draw on the original timeline."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import torch
from torch import Tensor

from hicod.context import ContextInput
from hicod.denoising import training_pair
from hicod.dit import JointInput
from hicod.memory import ObservationMemoryBank, select_memory
from models.ltx import LTXVideo
from training.masking import sample_mask
from training.objective import training_context
from training.observation import ActiveCrop, encode_active_crops, read_active_crops
from training.stage1.active import _read_gt, _read_text, timestamp
from training.stage1.index import Sample
from training.stage1.sampling import sample_noise
from training.stage2.sampling import Stage2Plan


def _plan_values(plan: Stage2Plan, valid: int) -> tuple[tuple[int, ...], tuple[float, ...]]:
    ids = tuple(plan.ids)
    sigmas = tuple(float(v) for v in plan.sigmas)
    if (
        len(ids) != 16
        or ids != tuple(sorted(set(ids)))
        or any(not 0 <= i < valid for i in ids)
        or len(sigmas) != len(ids)
        or any(not 0 <= value <= 1 for value in sigmas)
        or int(plan.total) != valid
    ):
        raise ValueError("Stage 2 plan does not match the sample's valid original timeline")
    stride = ids[1] - ids[0]
    if (
        plan.source not in ("short", "long")
        or stride != plan.stride
        or any(right - left != stride for left, right in pairwise(ids))
    ):
        raise ValueError("Stage 2 plan must use one chronological temporal stride")
    if (plan.source == "short" and stride != 1) or (plan.source == "long" and stride < 2):
        raise ValueError("Short plans require stride 1 and Long plans require stride >= 2")
    return ids, sigmas


@dataclass
class Decoded:
    """CPU-only draw. Model and VAE work belongs to ``prepare``."""

    sample: Sample
    gt: Tensor
    features: dict[str, Tensor]
    crops: list[ActiveCrop]
    metadata: dict[str, Any]
    plan: Stage2Plan
    seed: str
    requested_ids: tuple[int, ...]
    references: dict[int, tuple[int, ...]]
    info: dict[str, Any]


@dataclass
class Example:
    window: JointInput
    target: Tensor
    context: Tensor
    context_mask: Tensor
    plan: Stage2Plan
    info: dict[str, Any]


@torch.no_grad()
def read_draw(
    sample: Sample,
    cfg: dict,
    plan: Stage2Plan,
    seed: int,
    *,
    validation: bool = False,
) -> Decoded:
    """Read only the union of Active and OACA context causal RGB intervals."""
    tick = time.perf_counter()
    sample.assert_unchanged()
    if sample.subset not in ("121f", "longvideos"):
        raise ValueError("Unknown Stage 2 source subset")
    draw_seed = f"{cfg['seed']}/{seed}/{sample.subset}/{sample.id}/{int(validation)}"
    metadata = sample_mask(random.Random("mask/" + draw_seed), cfg["spatial_mask"])
    metadata["sample_id"] = sample.id
    read_done = time.perf_counter()
    gt, frames, valid = _read_gt(sample)
    gt_done = time.perf_counter()
    ids, sigmas = _plan_values(plan, valid)
    expected_source = "short" if sample.subset == "121f" else "long"
    if plan.source != expected_source:
        raise ValueError("Stage 2 plan source does not match the dataset subset")
    if plan.sample_key != f"{sample.subset}/{sample.id}":
        raise ValueError("Stage 2 plan key does not match the requested sample")
    if (plan.source == "short" and valid != 16) or (plan.source == "long" and plan.stride % 2):
        raise ValueError("Short clips require exactly 16 latents and Long stride must be even")
    cache_latent_count = gt.shape[1]
    selected_gt = gt.index_select(1, torch.tensor(ids))
    if not torch.isfinite(selected_gt).all():
        raise ValueError(f"Non-finite Active target in {sample.id}")
    references = select_memory(ids, ids, num_frames=valid, sparse=False)
    requested_ids = tuple(sorted(set(ids).union(*(set(values) for values in references.values()))))
    crops = read_active_crops(
        sample.video,
        metadata,
        requested_ids,
        cache_latent_count,
        fixed_length=sample.subset == "121f",
    )
    if metadata["frames"] != frames:
        raise ValueError(f"{sample.video}: expected {frames} RGB frames, got {metadata['frames']}")
    decoded_done = time.perf_counter()
    features = _read_text(sample)
    cache_done = time.perf_counter()
    dropped = not validation and random.Random("drop/" + draw_seed).random() < float(cfg.get("caption_dropout", 0.0))
    decoded_frames = sum(stop - first for first, stop in metadata["rgb_ranges"])
    x1, y1, x2, y2 = metadata["bbox_latent"]
    info = {
        "subset": sample.subset,
        "id": sample.id,
        "source": plan.source,
        "dataset_source": sample.source,
        "frames": frames,
        "valid": valid,
        "ids": ids,
        "sigmas": sigmas,
        "new": tuple(plan.new),
        "q": float(plan.q),
        "stride": int(plan.stride),
        "schedule_mode": getattr(plan, "mode", "independent"),
        "schedule_phase": getattr(plan, "phase", None),
        "insertion_interval": getattr(plan, "insertion_interval", None),
        "waiting_step": getattr(plan, "waiting_step", None),
        "moving": tuple(getattr(plan, "moving", ()) or (True,) * len(ids)),
        "schedule_timeline": {
            "total": getattr(plan, "timeline_total", 0),
            "ids": tuple(getattr(plan, "timeline_ids", ())),
            "first_depth": getattr(plan, "timeline_first_depth", 0),
            "depth": getattr(plan, "timeline_depth", 0),
            "step": getattr(plan, "timeline_step", 0),
        },
        "reference_count": sum(map(len, references.values())),
        "context_references": {str(owner): values for owner, values in references.items()},
        "requested_ids": requested_ids,
        "selected_id_count": len(requested_ids),
        "active_id_count": len(ids),
        "decoded_rgb_frames": metadata.get("decoded_frames", decoded_frames),
        "kept_rgb_frames": decoded_frames,
        "rgb_ranges": tuple(metadata["rgb_ranges"]),
        "bank_box": (y1, x1, y2, x2),
        "canvas_size": (24, 24),
        "mask_type": metadata["mask_type"],
        "generation_ratio": metadata["actual_generation_ratio"],
        "dropped": dropped,
        "mask_s": read_done - tick,
        "read_s": (gt_done - read_done) + (cache_done - decoded_done),
        "decode_s": decoded_done - gt_done,
        "cache_text_s": (gt_done - read_done) + (cache_done - decoded_done),
    }
    return Decoded(
        sample,
        selected_gt,
        features,
        crops,
        metadata,
        plan,
        draw_seed,
        requested_ids,
        references,
        info,
    )


@torch.no_grad()
def prepare(
    model: LTXVideo,
    decoded: Decoded,
    cfg: dict,
    empty_prompt: tuple[Tensor, Tensor] | None,
    *,
    profile: bool = False,
) -> Example:
    """Encode packed observed RGB and build one observation-anchored OACA input."""
    tick = timestamp(model.device, profile)
    observed = encode_active_crops(model, decoded.crops, decoded.metadata)
    encoded = timestamp(model.device, profile)
    ids = tuple(decoded.plan.ids)
    if observed.shape[1] != len(decoded.requested_ids):
        raise ValueError("Packed observation count changed during VAE encoding")
    bank = ObservationMemoryBank(
        observed,
        decoded.info["frames"],
        decoded.metadata["fps"],
        decoded.info["canvas_size"],
        decoded.info["bank_box"],
        model.scale_factors,
        storage_device=model.device,
        original_ids=decoded.requested_ids,
        total_frames=decoded.info["valid"],
    )
    observation_context = ContextInput(bank, decoded.references) if any(decoded.references.values()) else None
    if decoded.info["dropped"] and empty_prompt is None:
        raise ValueError("Missing precomputed empty prompt for caption dropout")
    # A fresh process may lazily construct the frozen text connector after RNG restore.
    # Its initialization must not shift later LoRA dropout or depend on a dropped caption.
    with torch.random.fork_rng(devices=[model.device] if model.device.type == "cuda" else []):
        context, context_mask = training_context(
            model,
            decoded.features,
            drop_caption=decoded.info["dropped"],
            empty_prompt=empty_prompt,
        )
    selected = decoded.gt.to(model.device)
    generator = torch.Generator(device=model.device).manual_seed(
        random.Random("epsilon/" + decoded.seed).getrandbits(63)
    )
    noise = sample_noise((1, *selected.shape), generator)
    sigmas = torch.tensor(decoded.plan.sigmas, dtype=torch.float32, device=model.device)
    window, target = training_pair(
        model,
        bank,
        selected,
        ids,
        sigmas,
        noise,
        observation_context=observation_context,
        active_only=True,
        local_time=True,
    )
    finished = timestamp(model.device, profile)
    decoded.info.update(
        original_ids=bank.original_ids,
        context_ids=tuple(sorted({frame for values in decoded.references.values() for frame in values})),
        id_to_offset=bank.id_to_offset,
        context_active_count=0 if observation_context is None else observation_context.valid_count,
        vae_input_frames=decoded.metadata.get("vae_input_frames"),
        vae_s=encoded - tick,
        packing_s=finished - encoded,
    )
    return Example(window, target, context, context_mask, decoded.plan, decoded.info)
