"""Immutable full-timeline observation caches for Stage 2 training."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from training.index import _assign, _groups, _metadata, _project, _stamp
from training.masking import DIRECTIONS

CACHE_SCHEMAS = {"paired_full": 1, "disjoint_full": 2}
_SLOT_INDICES = {1: (0, 1), 2: (0, 1, 2)}
_HEX256 = re.compile(r"[0-9a-f]{64}")
STRIDE = 8  # LTX-2.5 causal VAE temporal scale; kept import-light for cache inventory checks.


@dataclass(frozen=True)
class ObservationSlot:
    index: int
    path: Path
    identity: str
    bbox_latent: tuple[int, int, int, int]
    mask_type: str
    actual_generation_ratio: float
    stamp: tuple[int, int, int, int] = field(repr=False)
    bundle_root: Path | None = field(default=None, repr=False)

    @property
    def relative_path(self) -> str:
        return self.path.relative_to(self.bundle_root or _project(".")).as_posix()

    def signature(self) -> tuple:
        return (
            self.index,
            self.relative_path,
            self.identity,
            self.bbox_latent,
            self.mask_type,
            self.actual_generation_ratio,
            self.stamp[:2],
        )


@dataclass(frozen=True)
class CachedSample:
    """One Long original with shared GT/text and full cropped observation timelines."""

    subset: str
    id: str
    source: str
    group: str
    split: str
    latent: Path
    condition: Path
    frames: int
    slots: tuple[ObservationSlot, ...]
    stamps: tuple[tuple[int, int, int, int], ...] = field(repr=False)
    schema: int = 1
    caption: None = field(default=None, init=False, repr=False)
    video: None = field(default=None, init=False, repr=False)

    def snapshot(self) -> tuple[tuple, ...]:
        paths = (self.latent, self.condition)
        base = tuple(
            (path.relative_to(_project(".")).as_posix(), stamp[0], stamp[1])
            for path, stamp in zip(paths, self.stamps[:2], strict=True)
        )
        return (*base, *(slot.signature() for slot in self.slots))

    def assert_unchanged(self) -> None:
        paths = (self.latent, self.condition, *(slot.path for slot in self.slots))
        for path, expected in zip(paths, self.stamps, strict=True):
            if _stamp(path) != expected:
                raise ValueError(f"{self.subset}/{self.id}: cached input changed after indexing: {path}")


def _relative_path(value: object, *, field_name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected a project-relative {field_name} path")
    return _project(value)


def source_manifest_path(value: object, strategy: str) -> Path:
    """Schema 2 bundles may live on an explicitly mounted external data volume."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty source manifest path")
    if strategy == "disjoint_full" and Path(value).is_absolute():
        return Path(value).resolve()
    return _project(value)


def _box(value: object) -> tuple[int, int, int, int]:
    if not isinstance(value, list) or len(value) != 4 or any(type(v) is not int for v in value):
        raise ValueError("bbox_latent must be an integer xyxy list")
    x1, y1, x2, y2 = value
    if not 0 <= x1 < x2 <= 24 or not 0 <= y1 < y2 <= 24:
        raise ValueError("bbox_latent must lie inside the 24x24 latent canvas")
    return x1, y1, x2, y2


def _generation_ratio(box: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    return 1.0 - (x2 - x1) * (y2 - y1) / (24 * 24)


def _validate_cache(path: Path, schema: int, sample_id: str, slot: int, identity: str, frames: int, box) -> Tensor:
    record = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    remainder = (frames - 1) % STRIDE
    valid = 1 + (frames - 1) // STRIDE
    padded = valid if remainder == 0 else valid + 1
    required = {
        "schema": schema,
        "sample_id": sample_id,
        "slot": slot,
        "identity": identity,
        "source_frames": frames,
        "fps": 24,
        "canvas_size": [24, 24],
        "bbox_latent": list(box),
    }
    if not isinstance(record, dict) or any(record.get(key) != value for key, value in required.items()):
        raise ValueError(f"{path}: source cache identity or timeline metadata mismatch")
    value = record.get("latents")
    x1, y1, x2, y2 = box
    expected = {(128, length, y2 - y1, x2 - x1) for length in (valid, padded)}
    if not isinstance(value, Tensor) or value.dtype != torch.bfloat16 or tuple(value.shape) not in expected:
        raise ValueError(f"{path}: expected a full BF16 observation timeline in {sorted(expected)}")
    if not value.is_contiguous():
        raise ValueError(f"{path}: source cache tensor must be contiguous")
    if record.get("valid_latent_frames", valid) != valid:
        raise ValueError(f"{path}: valid_latent_frames disagrees with the real source timeline")
    return value


def _validate_mask(
    sample_id: str,
    box: tuple[int, int, int, int],
    mask_type: str,
    ratio: float,
    cfg: dict,
) -> None:
    if not isinstance(cfg, dict):
        raise TypeError("Cached Stage 2 requires spatial_mask settings")
    rules = cfg.get("all_directions") if mask_type == "All Directions" else cfg
    if not isinstance(rules, dict) or not isinstance(rules.get("generation_ratio"), (list, tuple)):
        raise TypeError("Cached Stage 2 requires spatial generation-ratio settings")
    bounds = rules["generation_ratio"]
    if len(bounds) != 2 or not float(bounds[0]) <= ratio <= float(bounds[1]):
        raise ValueError(f"{sample_id}: cached observation lies outside the configured generation range")
    minimum_px = rules.get("min_margin_px", 32)
    if type(minimum_px) is not int or minimum_px <= 0 or minimum_px % 32:
        raise ValueError("spatial min_margin_px must be a positive multiple of 32")
    x1, y1, x2, y2 = box
    margins = {"Left": x1, "Right": 24 - x2, "Top": y1, "Bottom": 24 - y2}
    sides = set(DIRECTIONS[:4] if mask_type == "All Directions" else mask_type.split("-"))
    minimum = minimum_px // 32
    if any((margin >= minimum) != (side in sides) for side, margin in margins.items()):
        raise ValueError(f"{sample_id}: {mask_type} label disagrees with the observation box")


def _slot(row: dict, sample_id: str, frames: int, mask_cfg: dict, schema: int, root: Path) -> ObservationSlot:
    expected = {
        "index",
        "path",
        "identity",
        "bbox_latent",
        "bbox_pixel",
        "mask_type",
        "actual_generation_ratio",
    }
    if not isinstance(row, dict) or set(row) != expected:
        raise ValueError(f"{sample_id}: invalid observation slot fields")
    index = row["index"]
    if type(index) is not int or index not in _SLOT_INDICES[schema]:
        raise ValueError(f"{sample_id}: observation slot must be one of {_SLOT_INDICES[schema]}")
    identity = row["identity"]
    if not isinstance(identity, str) or _HEX256.fullmatch(identity) is None:
        raise ValueError(f"{sample_id}: observation identity must be a lowercase SHA-256")
    box = _box(row["bbox_latent"])
    if row["bbox_pixel"] != [value * 32 for value in box]:
        raise ValueError(f"{sample_id}: pixel and latent boxes disagree")
    mask_type = row["mask_type"]
    if mask_type not in DIRECTIONS:
        raise ValueError(f"{sample_id}: unknown spatial mask {mask_type!r}")
    ratio = row["actual_generation_ratio"]
    expected_ratio = _generation_ratio(box)
    if type(ratio) not in (float, int) or not math.isclose(float(ratio), expected_ratio, abs_tol=1e-12):
        raise ValueError(f"{sample_id}: generation ratio disagrees with observation box")
    _validate_mask(sample_id, box, mask_type, expected_ratio, mask_cfg)
    relative = row["path"]
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError(f"{sample_id}: expected a relative source cache path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{sample_id}: source cache path escapes its root: {relative}")
    stamp = _stamp(path)
    _validate_cache(path, schema, sample_id, index, identity, frames, box)
    return ObservationSlot(index, path, identity, box, mask_type, expected_ratio, stamp, root if schema == 2 else None)


def load_observation(sample: CachedSample, slot: int, ids: tuple[int, ...]) -> tuple[Tensor, dict]:
    """Gather original latent IDs from one full observation timeline without touching RGB."""
    if type(slot) is not int or slot not in range(len(sample.slots)):
        raise ValueError(f"Observation slot must lie in [0,{len(sample.slots)})")
    if not ids or ids != tuple(sorted(set(ids))) or any(type(i) is not int for i in ids):
        raise ValueError("Observation IDs must be a nonempty increasing integer tuple")
    valid = 1 + (sample.frames - 1) // STRIDE
    if ids[0] < 0 or ids[-1] >= valid:
        raise ValueError(f"{sample.id}: observation IDs must lie in [0,{valid})")
    source = sample.slots[slot]
    timeline = _validate_cache(
        source.path, sample.schema, sample.id, slot, source.identity, sample.frames, source.bbox_latent
    )
    selected = timeline.index_select(1, torch.tensor(ids)).contiguous()
    if not torch.isfinite(selected).all():
        raise ValueError(f"{source.path}: selected observation contains nonfinite values")
    x1, y1, x2, y2 = source.bbox_latent
    generation_mask = torch.ones((24, 24), dtype=torch.bool)
    generation_mask[y1:y2, x1:x2] = False
    metadata = {
        "sample_id": sample.id,
        "frames": sample.frames,
        "fps": 24,
        "canvas_size": [768, 768],
        "bbox_latent": [x1, y1, x2, y2],
        "bbox_pixel": [coordinate * 32 for coordinate in source.bbox_latent],
        "mask_type": source.mask_type,
        "actual_generation_ratio": source.actual_generation_ratio,
        "slot": slot,
        "source_cache_path": source.relative_path,
        "source_cache_identity": source.identity,
        "stored_latent_frames": timeline.shape[1],
        "generation_mask": generation_mask,
    }
    return selected, metadata


def _read_manifest(path: Path, schema: int) -> dict[tuple[str, str], dict]:
    rows = {}
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or type(row.get("schema")) is not int or row["schema"] != schema:
                raise ValueError(f"{path}:{number}: expected source cache schema {schema}")
            subset, sample_id = row.get("subset"), row.get("id")
            if subset != "longvideos" or not isinstance(sample_id, str) or re.fullmatch(r"[\w.-]+", sample_id) is None:
                raise ValueError(f"{path}:{number}: invalid Long ID {subset}/{sample_id}")
            key = subset, sample_id
            if key in rows:
                raise ValueError(f"{path}:{number}: duplicate source original {sample_id}")
            rows[key] = row
    return rows


def _build_sample(
    key: tuple[str, str],
    row: dict,
    data: dict,
    mask_cfg: dict,
    group_rows: dict,
    groups: dict,
    assignments: dict,
    slot_root: Path,
):
    subset, sample_id = key
    allowed = {
        "schema",
        "subset",
        "id",
        "source",
        "group",
        "num_frames",
        "latent",
        "condition",
        "slots",
    }
    if set(row) - allowed:
        raise ValueError(f"{sample_id}: unexpected source manifest fields {sorted(set(row) - allowed)}")
    frames = row.get("num_frames")
    if type(frames) is not int or 1 + (frames - 1) // STRIDE <= 16:
        raise ValueError(f"{sample_id}: invalid RGB frame count")
    latent_value = row.get("latent") or f"{data['latents']}/longvideos/{sample_id}.pt"
    condition_value = row.get("condition") or f"{data['conditions']}/longvideos/{sample_id}.pt"
    latent = _relative_path(latent_value, field_name="GT")
    condition = _relative_path(condition_value, field_name="text cache")
    base_stamps = (_stamp(latent), _stamp(condition))
    slot_rows = row.get("slots")
    schema = row["schema"]
    indices = _SLOT_INDICES[schema]
    if not isinstance(slot_rows, list) or len(slot_rows) != len(indices):
        raise ValueError(f"{sample_id}: exactly {len(indices)} full observation slots are required")
    slots = tuple(
        sorted(
            (_slot(value, sample_id, frames, mask_cfg, schema, slot_root) for value in slot_rows),
            key=lambda value: value.index,
        )
    )
    if (
        tuple(value.index for value in slots) != indices
        or len({value.identity for value in slots}) != len(indices)
        or len({value.bbox_latent for value in slots}) != len(indices)
    ):
        raise ValueError(f"{sample_id}: slots {indices} must contain distinct observation masks and identities")
    split = assignments.get(groups[key], "train")
    source = group_rows[key]["source"]
    stamps = (*base_stamps, *(value.stamp for value in slots))
    return CachedSample(
        subset,
        sample_id,
        source,
        groups[key],
        split,
        latent,
        condition,
        frames,
        slots,
        stamps,
        schema,
    )


def build_cached_index(
    cfg: dict,
    *,
    partial: bool = False,
    selected: list[str] | None = None,
) -> tuple[list[CachedSample], dict]:
    """Build a Long-only Stage 2 index from the sampling policy's source manifest."""
    data = cfg.get("data", {})
    manifest_value = data.get("source_manifest")
    if not manifest_value:
        raise ValueError("Cached Stage 2 training requires data.source_manifest")
    strategy = cfg.get("sampling", {}).get("strategy")
    if strategy not in CACHE_SCHEMAS:
        raise ValueError("A source manifest requires a cached Stage 2 sampling strategy")
    schema = CACHE_SCHEMAS[strategy]
    manifest = source_manifest_path(manifest_value, strategy)
    slot_root = manifest.parent if schema == 2 else _project(".")
    rows = _read_manifest(manifest, schema)
    if selected is not None and not partial:
        raise ValueError("selected cached samples require partial verification")
    chosen = set(rows)
    if selected is not None:
        names = {tuple(name.split("/", 1)) for name in selected}
        if not names or len(names) != len(selected) or any(key not in rows for key in names):
            raise ValueError("Selected cached samples must be unique known longvideos/<id> entries")
        chosen = names
    expected = data.get("expected", {}).get("longvideos") if data.get("expected") is not None else None
    problems = []
    if selected is None and expected is not None and len(rows) != expected:
        problems.append(f"longvideos: expected {expected} IDs, found {len(rows)}")

    split_rows = {key: dict(row) for key, row in rows.items()}
    if catalog_path := data.get("manifest"):
        catalog = _metadata(catalog_path)
        for key, row in split_rows.items():
            if key not in catalog:
                raise ValueError(f"{catalog_path}: missing cached source original {key[0]}/{key[1]}")
            metadata = catalog[key]
            if metadata.get("num_frames") not in (None, row["num_frames"]):
                raise ValueError(f"{key[0]}/{key[1]}: source and dataset manifests disagree on timeline")
            row.update(metadata)
    if override_path := data.get("groups"):
        overrides = _metadata(override_path)
        for key, metadata in overrides.items():
            if key[0] != "longvideos":
                continue
            if key not in split_rows or not metadata.get("group"):
                raise ValueError(f"{override_path}: expected a known cached Long ID and group for {key}")
            split_rows[key].update(metadata)
    groups, fallback = _groups(split_rows)
    assignments = _assign(data, cfg.get("seed", 1729), split_rows, groups, stratify=True)

    def build(key):
        try:
            return _build_sample(
                key,
                rows[key],
                data,
                cfg.get("spatial_mask"),
                split_rows,
                groups,
                assignments,
                slot_root,
            )
        except Exception as exc:  # noqa: BLE001 - partial audits must report arbitrary corrupt cache records
            return exc

    with ThreadPoolExecutor(max_workers=16) as pool:
        built = dict(zip(sorted(chosen), pool.map(build, sorted(chosen)), strict=True))
    samples, members = [], []
    digest = hashlib.sha256()
    for key in sorted(chosen):
        value = built[key]
        if isinstance(value, Exception):
            problems.append(f"{key[0]}/{key[1]}: {value}")
            continue
        samples.append(value)
        member = [value.subset, value.id, value.group, value.split]
        members.append(member)
        digest.update(json.dumps((member, value.source, value.frames, value.snapshot())).encode())
    if problems and (not partial or selected is not None):
        raise ValueError("Stage 2 cached inventory incomplete: " + " | ".join(problems[:12]))
    splits = {name: sum(sample.split == name for sample in samples) for name in ("train", "validation", "test")}
    sources: dict[str, dict[str, int]] = defaultdict(lambda: {name: 0 for name in splits})
    for sample in samples:
        sources[sample.source][sample.split] += 1
    report = {
        "fingerprint": digest.hexdigest(),
        "partial": partial,
        **({"selected": sorted(selected)} if selected is not None else {}),
        "counts": {
            "longvideos": {
                "inventory": len(rows),
                "complete": len(samples),
                "pending": len(chosen) - len(samples),
                "source_slots": len(samples) * len(_SLOT_INDICES[schema]),
            }
        },
        "problems": problems,
        "splits": {"longvideos": splits},
        "usable_splits": {"longvideos": splits.copy()},
        "sources": dict(sources),
        "groups": len({sample.group for sample in samples}),
        "unresolved_source_ids": dict(fallback),
        "members": members,
        "source_manifest": (
            manifest.as_posix() if Path(manifest_value).is_absolute() else manifest.relative_to(_project(".")).as_posix()
        ),
    }
    return samples, report


def inspect_cached_contents(samples: list[CachedSample], cfg: dict, *, selected: bool = False) -> list[dict]:
    """Probe GT, text and every source slot without decoding any RGB."""
    import random

    from training.data import read_ground_truth, read_text_features

    rows = [sample for sample in samples if sample.split != "test"]
    random.Random(f"audit/{cfg['seed']}/longvideos/cached").shuffle(rows)
    probes = list(rows if selected else rows[:5])
    if not selected and len(rows) > 5:
        ordered = sorted(rows, key=lambda sample: sample.frames)
        probes.extend((ordered[0], ordered[-1]))
        for candidate in (
            next((sample for sample in ordered if sample.frames == 2880), None),
            next(
                (sample for sample in ordered if (sample.frames - 1) % STRIDE == 0),
                None,
            ),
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
        slot_reports = []
        for slot in range(len(sample.slots)):
            ids = tuple(sorted({0, valid - 1}))
            selected_latents, metadata = load_observation(sample, slot, ids)
            slot_reports.append(
                {
                    "slot": slot,
                    "identity": metadata["source_cache_identity"],
                    "path": metadata["source_cache_path"],
                    "bbox_latent": metadata["bbox_latent"],
                    "mask_type": metadata["mask_type"],
                    "probed_ids": list(ids),
                    "probe": list(selected_latents.shape),
                    "stored_latent_frames": metadata["stored_latent_frames"],
                }
            )
        result.append(
            {
                "key": f"{sample.subset}/{sample.id}",
                "frames": frames,
                "fps": 24,
                "gt": list(gt.shape),
                "valid": valid,
                "rgb_tail": (frames - 1) % STRIDE,
                "text_tokens": int(text["prompt_attention_mask"].sum()),
                "slots": slot_reports,
            }
        )
    return result
