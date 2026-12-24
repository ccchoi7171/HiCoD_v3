"""Pack a Stage 1 example in original time order without external memory."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import torch
from torch import Tensor

from hicod.denoising import training_pair
from hicod.dit import JointInput, predict_joint
from hicod.memory import ObservationMemoryBank
from models.ltx import LTXVideo
from training.data import read_ground_truth, read_text_features
from training.index import Sample
from training.input_source import input_source
from training.objective import joint_loss, sample_noise, training_context
from training.observation import (
    STRIDE,
    ActiveCrop,
    encode_active_crops,
    read_active_crops,
)
from training.runtime import timestamp
from training.stage1.noise import sample_noise_state
from training.stage1.sampling import (
    observation_slot,
    sample_active,
    sample_draw_mask,
    sample_long_plan,
)
from training.stage2.source_cache import CachedSample, load_observation


@dataclass
class Example:
    bank: ObservationMemoryBank
    ids: tuple[int, ...]
    gt: Tensor
    noise: Tensor
    text: tuple[Tensor, Tensor]
    seed: str
    info: dict

    def pair(self, model: LTXVideo, cfg: dict, mode: str | None = None) -> tuple[JointInput, Tensor]:
        if len(self.ids) != 16 or self.ids[0] < 0 or self.ids[1] <= self.ids[0]:
            raise ValueError("Expected 16 chronological Active IDs")
        stride = self.ids[1] - self.ids[0]
        if any(frame != self.ids[0] + i * stride for i, frame in enumerate(self.ids)):
            raise ValueError("Stage 1 requires constant temporal stride")
        state = sample_noise_state(random.Random(f"schedule/{self.seed}"), cfg["schedule"], mode=mode)
        levels = torch.tensor(state.sigmas, dtype=torch.float32)
        sigmas = levels.tolist()
        if not all(0 < sigma <= 1 for sigma in sigmas):
            raise ValueError("Stage 1 training requires strictly positive Active sigmas up to 1")
        self.info.update(
            mode=state.mode,
            sigmas=sigmas,
            sigma_gap=max(sigmas) - min(sigmas),
            progress=state.progress,
            loss_frame_count=len(sigmas),
        )
        return training_pair(model, self.bank, self.gt, self.ids, levels, self.noise, active_only=True)


@dataclass
class Decoded:
    """CPU inputs for a single draw. Never submit model operations to the reader."""

    gt: Tensor
    features: dict[str, Tensor]
    crops: list[ActiveCrop]
    metadata: dict
    seed: str
    info: dict
    observed: Tensor | None = None


@torch.no_grad()
def read_draw(sample: Sample | CachedSample, cfg: dict, *, epoch: int, repeat: int) -> Decoded:
    """Use epoch -1 for validation. Each random stream is local to a replayable draw."""
    tick = time.perf_counter()
    if isinstance(sample, CachedSample) != (input_source(cfg, sample.subset) == "latent"):
        raise ValueError(f"{sample.subset}/{sample.id}: Stage 1 sample and requested observation source disagree")
    sample.assert_unchanged()
    base_seed = f"{cfg['seed']}/{epoch}/{sample.subset}/{sample.id}"
    seed = f"{base_seed}/{repeat}"
    long = sample.subset == "longvideos"
    gt, frames, valid = read_ground_truth(sample)
    k, minimum = cfg["active_count"], cfg["long_min_stride"]
    if long:
        repeats = cfg["long_repeats"] if epoch >= 0 else 1
        ids = sample_long_plan(base_seed, valid, k, minimum=minimum, repeats=repeats)[repeat]
    else:
        ids = sample_active(random.Random(f"time/{seed}"), valid, k, long=False)
    selected = gt.index_select(1, torch.tensor(ids))
    if not torch.isfinite(selected).all():
        raise ValueError(f"{sample.latent}: nonfinite GT at {ids}")
    features = read_text_features(sample)
    if isinstance(sample, CachedSample):
        draws_per_epoch = cfg["long_repeats"] if long else 1
        slot = observation_slot(epoch, repeat, draws_per_epoch)
        read = time.perf_counter()
        observed, meta = load_observation(sample, slot, ids)
        crops = []
    else:
        meta = sample_draw_mask(base_seed, repeat, cfg["spatial_mask"], distinct_repeats=long and epoch >= 0)
        meta["sample_id"] = sample.id
        read = time.perf_counter()
        crops = read_active_crops(sample.video, meta, ids, gt.shape[1], fixed_length=not long)
        observed = None
    if meta["frames"] != frames:
        raise ValueError(f"{sample.subset}/{sample.id}: expected {frames} RGB frames, got {meta['frames']}")
    decoded = time.perf_counter()
    drop = epoch >= 0 and random.Random("drop/" + seed).random() < cfg["caption_dropout"]
    info = {
        "subset": sample.subset,
        "id": sample.id,
        "source": sample.source,
        "repeat": repeat,
        "frames": frames,
        "valid": valid,
        "ids": ids,
        "stride": ids[1] - ids[0],
        "mask_type": meta["mask_type"],
        "bbox": meta["bbox_latent"],
        "area": meta["actual_generation_ratio"],
        "target_area": meta.get("target_generation_ratio"),
        "dropped": drop,
        "decoded_rgb_frames": meta.get("decoded_frames", 0),
    }
    if observed is not None:
        info.update(
            mask_slot=meta["slot"],
            source_cache_path=meta["source_cache_path"],
            source_cache_identity=meta["source_cache_identity"],
            source_cache_s=decoded - read,
        )
    info.update(
        read_s=read - tick,
        decode_s=decoded - read if observed is None else 0.0,
        rgb_ranges=meta.get("rgb_ranges", []),
    )
    return Decoded(selected, features, crops, meta, seed, info, observed)


@torch.no_grad()
def prepare(
    model: LTXVideo,
    draw: Decoded,
    *,
    empty_prompt: tuple[Tensor, Tensor] | None,
    profile: bool = False,
) -> Example:
    """Encode only after CPU selection, keeping the frozen modules on the model thread."""
    meta, info = draw.metadata, draw.info
    tick = timestamp(model.device, profile)
    if draw.observed is None:
        observed = encode_active_crops(model, draw.crops, meta)
    else:
        observed = draw.observed.to(model.device, non_blocking=True)
    encoded = timestamp(model.device, profile)
    x, y, right, bottom = meta["bbox_latent"]
    bank = ObservationMemoryBank(
        observed,
        1 + (len(info["ids"]) - 1) * STRIDE,
        meta["fps"],
        (24, 24),
        (y, x, bottom, right),
        model.scale_factors,
        storage_device=model.device,
    )
    if info["dropped"] and empty_prompt is None:
        raise ValueError("Missing precomputed empty prompt for caption dropout")
    text = training_context(model, draw.features, drop_caption=info["dropped"], empty_prompt=empty_prompt)
    generator = torch.Generator(device=model.device).manual_seed(random.Random("epsilon/" + draw.seed).getrandbits(63))
    noise = sample_noise((1, *draw.gt.shape), generator)
    gt = draw.gt.to(model.device)
    if profile:
        info.update(
            vae_s=encoded - tick if draw.observed is None else 0.0,
            conditioning_s=timestamp(model.device, profile) - encoded,
            vae_input_frames=meta.get("vae_input_frames", 0),
        )
        if draw.observed is not None:
            info["source_transfer_s"] = encoded - tick
    return Example(bank, info["ids"], gt, noise, text, draw.seed, info)


def forward_loss(model: LTXVideo, example: Example, cfg: dict) -> Tensor:
    window, target = example.pair(model, cfg)
    prediction = predict_joint(model, window, *example.text, prompt_sigma=cfg["prompt_sigma"])
    return joint_loss(window, prediction, target)
