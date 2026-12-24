"""Decode and pack one replayable Stage 2 draw on the original timeline."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from hicod.context import ContextInput
from hicod.denoising import training_pair
from hicod.dit import JointInput
from hicod.memory import ObservationMemoryBank
from models.ltx import LTXVideo
from training.data import read_ground_truth, read_text_features
from training.index import Sample
from training.input_source import input_source
from training.masking import observation_slot_mask, sample_mask
from training.objective import sample_noise, training_context
from training.observation import ActiveCrop, encode_active_crops, read_active_crops
from training.runtime import timestamp
from training.stage2.cache_observations import encode_crop, read_source_rgb
from training.stage2.sampling import Stage2Plan
from training.stage2.source_cache import CachedSample, load_observation


@dataclass
class Decoded:
    """CPU-only draw. Model and VAE work belongs to ``prepare``."""

    sample: Sample | CachedSample
    gt: Tensor
    features: dict[str, Tensor]
    crops: list[ActiveCrop]
    metadata: dict[str, Any]
    plan: Stage2Plan
    seed: str
    requested_ids: tuple[int, ...]
    references: dict[int, tuple[int, ...]]
    info: dict[str, Any]
    observed: Tensor | None = None
    rgb: Tensor | None = None


@dataclass
class Example:
    window: JointInput
    target: Tensor
    context: Tensor
    context_mask: Tensor
    plan: Stage2Plan
    info: dict[str, Any]


def rgb_mask(sample: Sample, cfg: dict, plan: Stage2Plan, draw_seed: str) -> dict:
    """Select the producer's slot geometry or the archived per-draw RGB geometry."""
    if cfg.get("sampling", {}).get("strategy") == "disjoint_full":
        mask = observation_slot_mask(sample.subset, sample.id, plan.mask_slot, cfg["seed"], cfg["spatial_mask"])
        mask["slot"] = plan.mask_slot
    else:
        mask = sample_mask(random.Random("mask/" + draw_seed), cfg["spatial_mask"])
    mask["sample_id"] = sample.id
    return mask


def read_full_observation(sample: Sample, metadata: dict, frames: int) -> Tensor:
    """Decode the full timeline into a buffer containing only the observed RGB rectangle."""
    pixels = read_source_rgb(sample.video, frames, metadata["bbox_pixel"])
    sample.assert_unchanged()
    metadata.update(frames=frames, fps=24, decoded_frames=frames, rgb_ranges=[(0, frames)])
    return pixels


def encode_full_observation(model: LTXVideo, rgb: Tensor) -> Tensor:
    """Use the Long cache producer's causal alignment, tile blending and BF16 output."""
    _, height, width, _ = rgb.shape
    return encode_crop(model, rgb, (0, 0, width, height), require_bf16=False, output_device=model.device)


@torch.no_grad()
def read_draw(
    sample: Sample | CachedSample,
    cfg: dict,
    plan: Stage2Plan,
    seed: int,
    *,
    validation: bool = False,
) -> Decoded:
    """Read the shared GT/text and the selected observation source at original time IDs."""
    tick = time.perf_counter()
    sample.assert_unchanged()
    if sample.subset not in ("121f", "longvideos"):
        raise ValueError("Unknown Stage 2 source subset")
    if plan.reference_policy != cfg["oaca"].get("reference_policy", "midpoint"):
        raise ValueError("Stage 2 plan and run use different memory reference policies")
    draw_seed = f"{cfg['seed']}/{seed}/{sample.subset}/{sample.id}/{int(validation)}"
    cached = isinstance(sample, CachedSample)
    if "input_source" in cfg.get("data", {}) and cached != (input_source(cfg, sample.subset) == "latent"):
        raise ValueError("Stage 2 sample and requested observation source disagree")
    if not isinstance(sample, CachedSample):
        metadata = rgb_mask(sample, cfg, plan, draw_seed)
    read_done = time.perf_counter()
    gt, frames, valid = read_ground_truth(sample)
    gt_done = time.perf_counter()
    if plan.total != valid:
        raise ValueError("Stage 2 plan does not match the sample's valid original timeline")
    ids, sigmas = plan.ids, plan.sigmas
    expected_source = "short" if sample.subset == "121f" else "long"
    if plan.source != expected_source:
        raise ValueError("Stage 2 plan source does not match the dataset subset")
    if plan.sample_key != f"{sample.subset}/{sample.id}":
        raise ValueError("Stage 2 plan key does not match the requested sample")
    if plan.source == "short" and valid != 16:
        raise ValueError("Short clips require exactly 16 latents")
    cache_latent_count = gt.shape[1]
    selected_gt = gt.index_select(1, torch.tensor(ids))
    if not torch.isfinite(selected_gt).all():
        raise ValueError(f"Non-finite Active target in {sample.id}")
    references = plan.references
    requested_ids = tuple(sorted(set(ids).union(*references.values())))
    observed = rgb = None
    crops = []
    if isinstance(sample, CachedSample):
        source_started = time.perf_counter()
        observed, metadata = load_observation(sample, plan.mask_slot, requested_ids)
        if metadata.get("slot") != plan.mask_slot:
            raise ValueError("Loaded observation slot does not match the Stage 2 plan")
    elif cfg.get("sampling", {}).get("strategy") == "disjoint_full":
        rgb = read_full_observation(sample, metadata, frames)
    else:
        crops = read_active_crops(
            sample.video,
            metadata,
            requested_ids,
            cache_latent_count,
            fixed_length=sample.subset == "121f",
        )
    source_finished = time.perf_counter()
    if metadata["frames"] != frames:
        source = metadata.get("source_cache_path", getattr(sample, "video", sample.id))
        raise ValueError(f"{source}: expected {frames} RGB frames, got {metadata['frames']}")
    features = read_text_features(sample)
    cache_done = time.perf_counter()
    source_cache_s = source_finished - source_started if cached else 0.0
    gt_text_s = (gt_done - read_done) + (cache_done - source_finished)
    dropped = not validation and random.Random("drop/" + draw_seed).random() < float(cfg.get("caption_dropout", 0.0))
    decoded_frames = sum(stop - first for first, stop in metadata.get("rgb_ranges", ()))
    x1, y1, x2, y2 = metadata["bbox_latent"]
    info = {
        "subset": sample.subset,
        "id": sample.id,
        "source": plan.source,
        "dataset_source": sample.source,
        "frames": frames,
        "valid": valid,
        "ids": ids,
        "global_ids": tuple(plan.global_ids),
        "sigmas": sigmas,
        "new": tuple(plan.new),
        "next_sigmas": plan.next_sigmas,
        "stride": int(plan.stride),
        "reference_policy": plan.reference_policy,
        "schedule_mode": plan.mode,
        "schedule_phase": plan.phase,
        "repeat": plan.repeat,
        "span_policy": plan.span_policy,
        "layout_depth": plan.layout_depth,
        "depth_remapped": plan.layout_depth != plan.timeline_depth,
        "insertion_interval": plan.insertion_interval,
        "moving": plan.moving,
        "schedule_timeline": {
            "total": plan.timeline_total,
            "start": plan.timeline_start,
            "layout_ids": plan.global_ids,
            "first_depth": plan.timeline_first_depth,
            "depth": plan.timeline_depth,
            "step": plan.timeline_step,
            "window_start": plan.timeline_window_start,
        },
        "reference_count": sum(map(len, references.values())),
        "context_references": {str(owner): values for owner, values in references.items()},
        "requested_ids": requested_ids,
        "selected_id_count": len(requested_ids),
        "active_id_count": len(ids),
        "decoded_rgb_frames": metadata.get("decoded_frames", decoded_frames),
        "kept_rgb_frames": decoded_frames,
        "rgb_ranges": tuple(metadata.get("rgb_ranges", ())),
        "bank_box": (y1, x1, y2, x2),
        "canvas_size": (24, 24),
        "mask_type": metadata["mask_type"],
        "generation_ratio": metadata["actual_generation_ratio"],
        "mask_slot": plan.mask_slot,
        "source_cache_path": metadata.get("source_cache_path"),
        "source_cache_identity": metadata.get("source_cache_identity"),
        "dropped": dropped,
        "mask_s": 0.0 if cached else read_done - tick,
        "read_s": gt_text_s + source_cache_s + (read_done - tick if cached else 0.0),
        "decode_s": 0.0 if cached else source_finished - gt_done,
        "source_cache_s": source_cache_s,
        "cache_text_s": gt_text_s,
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
        observed,
        rgb,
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
    """Encode the chosen source when needed and pack the observations at the clock's original IDs."""
    tick = timestamp(model.device, profile)
    if decoded.observed is None:
        if decoded.rgb is None:
            observed = encode_active_crops(model, decoded.crops, decoded.metadata)
        else:
            indices = torch.tensor(decoded.requested_ids, device=model.device)
            observed = encode_full_observation(model, decoded.rgb).index_select(1, indices)
            frames = decoded.info["frames"]
            decoded.metadata["vae_input_frames"] = frames + (1 - frames) % model.scale_factors.time
        encoded = timestamp(model.device, profile)
        vae_s = encoded - tick
        source_transfer_s = 0.0
    else:
        observed = decoded.observed.to(model.device, non_blocking=True)
        encoded = timestamp(model.device, profile)
        vae_s = 0.0
        source_transfer_s = encoded - tick
    ids = tuple(decoded.plan.ids)
    if observed.shape[1] != len(decoded.requested_ids):
        raise ValueError("Packed observation count does not match the requested original IDs")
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
    observation_context = ContextInput.from_references(
        bank,
        decoded.plan.global_ids,
        decoded.references,
        policy=decoded.plan.reference_policy,
        active_gap=decoded.plan.stride,
    )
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
    )
    finished = timestamp(model.device, profile)
    decoded.info.update(
        original_ids=bank.original_ids,
        context_ids=tuple(sorted({frame for values in decoded.references.values() for frame in values})),
        id_to_offset=bank.id_to_offset,
        context_active_count=0 if observation_context is None else observation_context.valid_count,
        vae_input_frames=decoded.metadata.get("vae_input_frames", 0),
        vae_s=vae_s,
        source_transfer_s=source_transfer_s,
        packing_s=finished - encoded,
    )
    return Example(window, target, context, context_mask, decoded.plan, decoded.info)
