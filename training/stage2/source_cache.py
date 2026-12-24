"""Read full-timeline RGB observation caches for Short and Long training inputs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from training.index import (
    Sample,
    _assign,
    _group_label,
    _groups,
    _metadata,
    _project,
    _stamp,
    build_index,
)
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
    """One original with shared GT/text and full cropped observation timelines."""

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
        raise TypeError("Cached observations require spatial_mask settings")
    rules = cfg.get("all_directions") if mask_type == "All Directions" else cfg
    if not isinstance(rules, dict) or not isinstance(rules.get("generation_ratio"), (list, tuple)):
        raise TypeError("Cached observations require spatial generation-ratio settings")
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


def _read_manifest(path: Path, schema: int, subset: str) -> dict[tuple[str, str], dict]:
    rows = {}
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or type(row.get("schema")) is not int or row["schema"] != schema:
                raise ValueError(f"{path}:{number}: expected source cache schema {schema}")
            sample_id = row.get("id")
            if row.get("subset") != subset or not isinstance(sample_id, str) or not re.fullmatch(r"[\w.-]+", sample_id):
                raise ValueError(f"{path}:{number}: expected {subset} observation ID, found {row.get('subset')}/{sample_id}")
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
    if type(frames) is not int or frames < 1:
        raise ValueError(f"{sample_id}: invalid RGB frame count")
    if subset == "121f" and frames != 121:
        raise ValueError(f"{sample_id}: Short observations require exactly 121 RGB frames")
    if subset == "longvideos" and 1 + (frames - 1) // STRIDE <= 16:
        raise ValueError(f"{sample_id}: Long observations require over 16 real latent frames")
    if group_rows[key].get("num_frames") not in (None, frames):
        raise ValueError(f"{sample_id}: cached source and catalog disagree on the RGB timeline")
    latent_value = row.get("latent") or f"{data['latents']}/{subset}/{sample_id}.pt"
    condition_value = row.get("condition") or f"{data['conditions']}/{subset}/{sample_id}.pt"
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


@dataclass(frozen=True)
class ObservationBundle:
    """One manifest and its shard root. Splits are assigned on the joint source catalog."""

    subset: str
    schema: int
    path: Path
    rows: dict[tuple[str, str], dict]

    @classmethod
    def open(cls, subset: str, schema: int, path: Path) -> ObservationBundle:
        return cls(subset, schema, path, _read_manifest(path, schema, subset))

    def add_metadata(self, rows: dict, *, catalog: str | None) -> None:
        for key, entry in self.rows.items():
            if catalog and key not in rows:
                raise ValueError(f"{catalog}: missing cached source original {key[0]}/{key[1]}")
            metadata = rows[key]
            if metadata.get("num_frames") not in (None, entry.get("num_frames")):
                raise ValueError(f"{key[0]}/{key[1]}: source and dataset manifests disagree on timeline")
            metadata["num_frames"] = entry.get("num_frames")
            # Common catalog/group assignments take precedence, including their aliases.
            if not (metadata.get("source") or metadata.get("dataset")) and entry.get("source"):
                metadata["source"] = entry["source"]
            if not _group_label(metadata) and entry.get("group"):
                metadata["group"] = entry["group"]

    def read_samples(self, cfg, keys, rows, groups, assignments) -> tuple[dict, list[str]]:
        root = self.path.parent if self.schema == 2 else _project(".")

        def read(key):
            try:
                return _build_sample(
                    key, self.rows[key], cfg["data"], cfg["spatial_mask"], rows, groups, assignments, root
                )
            except Exception as error:  # noqa: BLE001 - partial audits report all broken serialized records.
                return error

        keys = sorted(keys)
        result, errors = {}, []
        with ThreadPoolExecutor(max_workers=16) as pool:
            for key, value in zip(keys, pool.map(read, keys), strict=True):
                if isinstance(value, Exception):
                    errors.append(f"{key[0]}/{key[1]}: {value}")
                else:
                    result[key] = value
        return result, errors

    def inventory(self, cfg, rows, groups, assignments, *, chosen: set[str] | None, expected: int | None):
        keys = {key for key in rows if key[0] == self.subset}
        selected = keys if chosen is None else {(self.subset, sid) for sid in chosen}
        usable, errors = self.read_samples(cfg, selected & self.rows.keys(), rows, groups, assignments)
        missing = selected - self.rows.keys()
        if missing:
            errors.append(f"{self.subset}: {len(missing)} missing cached originals, e.g. {sorted(missing)[:3]}")
        if chosen is not None and errors:
            raise ValueError("Invalid selected cached sample: " + " | ".join(errors[:12]))
        unlisted = 0
        if expected is not None and len(keys) != expected:
            unlisted = max(0, expected - len(keys))
            errors.append(f"{self.subset}: expected {expected} IDs, found {len(keys)}")
        audit = {
            "inventory": len(keys),
            "complete": len(usable),
            "pending": len(selected) - len(usable) + (unlisted if chosen is None else 0),
            "source_slots": len(usable) * len(_SLOT_INDICES[self.schema]),
        }
        if chosen is not None:
            audit.update(checked=len(selected), unchecked=len(keys - selected))
        return usable, audit, errors


def build_stage1_source_index(
    cfg: dict, *, partial: bool = False, selected: list[str] | None = None,
) -> tuple[list[Sample | CachedSample], dict]:
    """Use the same Stage 1 catalog, groups and split before selecting the physical input per subset."""
    from training.input_source import (
        check_input_sources,
        input_source,
        source_manifest_for,
    )

    check_input_sources(cfg)
    bundles = {
        subset: ObservationBundle.open(
            subset, 2, source_manifest_path(source_manifest_for(cfg, subset), "disjoint_full")
        )
        for subset in ("121f", "longvideos") if input_source(cfg, subset) == "latent"
    }
    return build_index(cfg, partial=partial, selected=selected, observation_bundles=bundles)


def _stage2_cache_fingerprint(samples: list[CachedSample]) -> str:
    """Keep the index identity stored in existing Stage 2 optimizer checkpoints."""
    digest = hashlib.sha256()
    for sample in samples:
        member = [sample.subset, sample.id, sample.group, sample.split]
        digest.update(json.dumps((member, sample.source, sample.frames, sample.snapshot())).encode())
    return digest.hexdigest()


def build_cached_index(
    cfg: dict,
    *,
    partial: bool = False,
    selected: list[str] | None = None,
) -> tuple[list[CachedSample], dict]:
    """Build a Long-only Stage 2 index from the sampling policy's source manifest."""
    data = cfg.get("data", {})
    manifest_value = data.get("source_manifest")
    if not manifest_value and "input_source" in data:
        from training.input_source import input_source, source_manifest_for

        if input_source(cfg, "longvideos") == "latent":
            manifest_value = source_manifest_for(cfg, "longvideos")
    if not manifest_value:
        raise ValueError("Cached Stage 2 training requires data.source_manifest")
    strategy = cfg.get("sampling", {}).get("strategy")
    if strategy not in CACHE_SCHEMAS:
        raise ValueError("A source manifest requires a cached Stage 2 sampling strategy")
    schema = CACHE_SCHEMAS[strategy]
    manifest = source_manifest_path(manifest_value, strategy)
    bundle = ObservationBundle.open("longvideos", schema, manifest)
    location = (
        manifest.as_posix() if Path(manifest_value).is_absolute() else manifest.relative_to(_project(".")).as_posix()
    )
    if schema == 2 and "input_source" in data:
        # Explicit RGB/latent switching uses the same catalog, duplicate groups
        # and holdout population. A Short can reserve a related Long without
        # requiring its RGB or observation tensors to be mounted for Stage 2.
        indexed, report = build_index(
            cfg, partial=partial, selected=selected, subsets=("longvideos",), observation_bundles={"longvideos": bundle}
        )
        # The only requested subset is backed by the observation bundle above.
        samples = cast(list[CachedSample], indexed)
        report.update(fingerprint=_stage2_cache_fingerprint(samples), source_manifest=location)
        return samples, report

    # Archived runs assigned splits solely on Long cache rows, even when their
    # shared catalog also listed Shorts. Replaying those optimizer states uses
    # that original population and stratification.
    rows = bundle.rows
    if selected is not None and not partial:
        raise ValueError("selected cached samples require partial verification")
    chosen = set(rows)
    if selected is not None:
        names = {(subset, sid) for subset, _, sid in (name.partition("/") for name in selected)}
        if not names or len(names) != len(selected) or not names <= rows.keys():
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

    built, errors = bundle.read_samples(cfg, chosen, split_rows, groups, assignments)
    problems.extend(errors)
    samples = list(built.values())
    members = [[s.subset, s.id, s.group, s.split] for s in samples]
    if problems and (not partial or selected is not None):
        raise ValueError("Stage 2 cached inventory incomplete: " + " | ".join(problems[:12]))
    splits = {name: sum(sample.split == name for sample in samples) for name in ("train", "validation", "test")}
    sources: dict[str, dict[str, int]] = defaultdict(lambda: {name: 0 for name in splits})
    for sample in samples:
        sources[sample.source][sample.split] += 1
    report = {
        "fingerprint": _stage2_cache_fingerprint(samples),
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
        "source_manifest": location,
    }
    return samples, report


def inspect_cached_contents(samples: list[CachedSample], cfg: dict, *, selected: bool = False) -> list[dict]:
    """Probe GT, text and every source slot without decoding any RGB."""
    import random

    from training.data import read_ground_truth, read_text_features

    probes = []
    for subset in ("121f", "longvideos"):
        rows = [sample for sample in samples if sample.subset == subset and sample.split != "test"]
        random.Random(f"audit/{cfg['seed']}/{subset}/cached").shuffle(rows)
        probes.extend(rows if selected else rows[:5])
        if subset == "longvideos" and not selected and len(rows) > 5:
            ordered = sorted(rows, key=lambda sample: sample.frames)
            probes.extend((ordered[0], ordered[-1]))
            for candidate in (
                next((sample for sample in ordered if sample.frames == 2880), None),
                next((sample for sample in ordered if (sample.frames - 1) % STRIDE == 0), None),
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


def inspect_stage1_source_contents(samples: list[Sample | CachedSample], cfg: dict, *, selected: bool) -> list[dict]:
    """Run each content probe on the same source representation used by its training draws."""
    from training.data import inspect_contents

    rgb = [sample for sample in samples if isinstance(sample, Sample)]
    cached = [sample for sample in samples if isinstance(sample, CachedSample)]
    return inspect_contents(rgb, cfg, selected=selected) + inspect_cached_contents(cached, cfg, selected=selected)
