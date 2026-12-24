"""Read and verify matching observation, latent and text records for both stages."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import av
import torch
from torch import Tensor

from training.index import Sample
from training.masking import sample_mask
from training.observation import STRIDE, read_active_crops

if TYPE_CHECKING:
    from training.stage2.source_cache import CachedSample


def read_conditions(path: Path, sample_id: str) -> dict[str, Tensor]:
    """Load unbatched, pre-connector text features from a matched PT."""
    record = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(record, dict):
        raise TypeError(f"{sample_id}: expected a text cache record")
    result = {key: value for key, value in record.items() if isinstance(value, Tensor)}
    if "video_prompt_embeds" not in result or "prompt_attention_mask" not in result:
        raise ValueError(f"{sample_id}: missing cached video text features or attention mask")
    video = result["video_prompt_embeds"]
    mask = result["prompt_attention_mask"]
    if video.ndim != 2 or mask.ndim != 1 or video.shape[0] != mask.shape[0]:
        raise ValueError(f"{sample_id}: text embedding and attention mask shapes do not match")
    if "audio_prompt_embeds" in result and result["audio_prompt_embeds"].shape[0] != mask.shape[0]:
        raise ValueError(f"{sample_id}: audio text embedding and attention mask shapes do not match")
    return result


def frame_count(sample: Sample | CachedSample) -> int:
    if sample.frames is not None:
        return sample.frames
    # Cached originals always carry their frame count in the manifest.
    with av.open(str(sample.video)) as container:
        frames = container.streams.video[0].frames
    if frames < 1:
        raise ValueError(f"{sample.subset}/{sample.id}: missing RGB frame count")
    return frames


def read_ground_truth(sample: Sample | CachedSample) -> tuple[Tensor, int, int]:
    record = torch.load(sample.latent, mmap=True, weights_only=True, map_location="cpu")
    gt = record.get("latents") if isinstance(record, dict) else None
    frames = frame_count(sample)
    valid = 1 + (frames - 1) // STRIDE
    if (
        not isinstance(gt, Tensor)
        or gt.dtype != torch.bfloat16
        or gt.shape != (128, record.get("num_frames"), 24, 24)
        or (record.get("height"), record.get("width"), record.get("fps")) != (24, 24, 24)
        or gt.shape[1] not in (valid, 1 + (frames - 1 + STRIDE - 1) // STRIDE)
    ):
        raise ValueError(f"{sample.latent}: expected BF16 [128,T,24,24] for {frames} RGB frames at 24 fps")
    return gt, frames, valid


def read_text_features(sample: Sample | CachedSample) -> dict[str, Tensor]:
    caption_path = getattr(sample, "caption", None)
    if caption_path is not None:
        caption = json.loads(caption_path.read_text()).get("combined_caption_english")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"{caption_path}: missing combined_caption_english")
    features = read_conditions(sample.condition, sample.id)
    mask = features["prompt_attention_mask"]
    if (
        mask.shape != (1024,)
        or mask.dtype != torch.int64
        or mask[-1] != 1
        or mask[0] < 0
        or (mask[1:] < mask[:-1]).any()
    ):
        raise ValueError(f"{sample.condition}: expected a nonempty left-padded binary mask")
    for name, width in (("video_prompt_embeds", 4096), ("audio_prompt_embeds", 2048)):
        x = features.get(name)
        if x is None or x.shape != (1024, width) or x.dtype != torch.bfloat16 or not torch.isfinite(x).all():
            raise ValueError(f"{sample.condition}: expected finite BF16 {name} [1024,{width}]")
    return features


def inspect_contents(samples: list[Sample], cfg: dict, *, selected: bool) -> list[dict]:
    """Bound the payload audit independently of the full metadata inventory."""
    probes = []
    for subset in ("121f", "longvideos"):
        rows = [s for s in samples if s.subset == subset and s.split != "test"]
        random.Random(f"audit/{cfg['seed']}/{subset}").shuffle(rows)
        if selected:
            probes.extend(rows)
            continue
        probes.extend(rows[:5])
        if subset == "longvideos" and len(rows) > 5:
            # Without a catalog, only MP4 headers are needed to find the length boundaries.
            with ThreadPoolExecutor(max_workers=4) as readers:
                lengths = dict(zip(rows, readers.map(frame_count, rows), strict=True))
            rows.sort(key=lengths.__getitem__)
            probes.extend((rows[0], rows[-1]))
            for candidate in (
                next((s for s in rows if lengths[s] == 2880), None),
                next((s for s in rows if (lengths[s] - 1) % STRIDE == 0), None),
            ):
                if candidate is not None:
                    probes.append(candidate)
    result = []
    for sample in dict.fromkeys(probes):
        sample.assert_unchanged()
        gt, frames, valid = read_ground_truth(sample)
        if not torch.isfinite(gt[:, :valid]).all():
            raise ValueError(f"{sample.latent}: nonfinite valid GT")
        text = read_text_features(sample)
        meta = sample_mask(random.Random(sample.id), cfg["spatial_mask"])
        meta["sample_id"] = sample.id
        read_active_crops(sample.video, meta, (0,), gt.shape[1], fixed_length=sample.subset == "121f")
        if meta["frames"] != frames:
            raise ValueError(f"{sample.video}: expected {frames} RGB frames, got {meta['frames']}")
        result.append(
            {
                "key": f"{sample.subset}/{sample.id}",
                "frames": frames,
                "fps": meta["fps"],
                "gt": list(gt.shape),
                "valid": valid,
                "rgb_tail": (frames - 1) % STRIDE,
                "text_tokens": int(text["prompt_attention_mask"].sum()),
            }
        )
    return result
