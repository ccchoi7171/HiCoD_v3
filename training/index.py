"""CPU-only quartet inventory. Split the source catalog before filtering pending cache files."""

from __future__ import annotations

import hashlib
import json
import random
import re
import stat
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, overload

if TYPE_CHECKING:
    from training.stage2.source_cache import CachedSample, ObservationBundle

_ROOT = Path(__file__).resolve().parents[1]
_EXPECTED = {"121f": 20_000, "longvideos": 3_000}
_FILES = {
    "video": ("videos", "dataset/videos", ".mp4"),
    "caption": ("captions", "dataset/captions", ".json"),
    "latent": ("latents", "cache/videos", ".pt"),
    "condition": ("conditions", "cache/captions", ".pt"),
}
_Key = tuple[str, str]
_Stamp = tuple[int, int, int, int]
_SampleT = TypeVar("_SampleT", bound="Sample | CachedSample")


def _stamp(path: Path) -> _Stamp:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"not a regular file: {path}")
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino


@dataclass(frozen=True)
class Sample:
    subset: str
    id: str
    source: str
    group: str
    split: str
    video: Path
    caption: Path
    latent: Path
    condition: Path
    frames: int | None
    stamps: tuple[_Stamp, ...] = field(default=(), repr=False)

    def snapshot(self) -> tuple[tuple[str, int, int], ...]:
        """Persist relative names, sizes and mtimes. Inodes and ctimes belong to the live host."""
        return tuple(
            (getattr(self, role).relative_to(_ROOT).as_posix(), size, mtime)
            for role, (size, mtime, _, _) in zip(_FILES, self.stamps, strict=True)
        )

    def assert_unchanged(self) -> None:
        """Check only this quartet at read time, without re-indexing or reading payloads."""
        for role, stamp in zip(_FILES, self.stamps, strict=True):
            path = getattr(self, role)
            if _stamp(path) != stamp:
                raise ValueError(f"{self.subset}/{self.id}: {role} changed after indexing: {path}")


def _project(value: str | Path) -> Path:
    # Stay CPU-only here: models.ltx.project_path also imports the LTX model stack.
    path = (_ROOT / value).resolve()
    if Path(value).is_absolute() or not path.is_relative_to(_ROOT):
        raise ValueError(f"Use a path relative to the HiCoD root: {value}")
    return path


def _paths(data: dict, subset: str) -> dict[str, Path]:
    paths = {r: Path(data.get(k, default)) / subset for r, (k, default, _) in _FILES.items()}
    resolved = {role: _project(path) for role, path in paths.items()}
    if len(set(resolved.values())) != len(_FILES):
        raise ValueError(f"{subset}: each artifact requires a distinct directory")
    return resolved


def _inspect(path: Path) -> _Stamp | None:
    try:
        return _stamp(path)
    except (OSError, ValueError):
        return None


def _temporary(name: str) -> bool:
    return name.startswith(".") or bool(re.search(r"\.(?:tmp|temp|part|partial|incomplete)(\.|$)", name))


def _scan(
    directory: Path, suffix: str, pool: ThreadPoolExecutor, selected: set[str] | None
) -> tuple[dict, set[str], dict]:
    """Keep incomplete names, non-regular files and duplicate IDs out of usable rows."""
    errors: dict[str, set[str]] = {k: set() for k in ("temporary", "invalid", "duplicates", "empty")}
    ids: set[str] = set()
    paths = []
    if selected is None and not directory.is_dir():
        errors["invalid"].add(directory.relative_to(_ROOT).as_posix())
        return {}, set(), errors
    entries = directory.iterdir() if selected is None else (directory / (sid + suffix) for sid in sorted(selected))
    for path in entries:
        if path.name == ".gitkeep":
            continue
        if _temporary(path.name):
            errors["temporary"].add(path.name)
            continue
        if path.suffix.lower() == suffix:
            if path.stem in ids:
                errors["duplicates"].add(path.stem)
            ids.add(path.stem)
        if path.suffix != suffix:
            errors["invalid"].add(path.name)
            continue
        paths.append(path)
    found = {}
    for path, stamp in zip(paths, pool.map(_inspect, paths), strict=True):
        if stamp is None:
            errors["invalid"].add(path.name)
        elif not stamp[0]:
            errors["empty"].add(path.stem)
        elif path.stem not in errors["duplicates"]:
            found[path.stem] = stamp
    return found, {path.stem for path in paths}, errors


def _metadata(path: str | Path) -> dict[_Key, dict]:
    rows = {}
    with _project(path).open() as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            subset = row.get("subset", row.get("split"))
            sid = row.get("id", row.get("sample_id"))
            if subset not in _EXPECTED or not isinstance(sid, str) or not re.fullmatch(r"[\w.-]+", sid):
                raise ValueError(f"{path}:{number}: invalid subset/id {subset}/{sid}")
            key = (subset, sid)
            if key in rows:
                raise ValueError(f"{path}:{number}: duplicate ID {subset}/{sid}")
            frames = row.get("num_frames")
            if frames is not None and (type(frames) is not int or frames <= 0 or (subset == "121f" and frames != 121)):
                raise ValueError(f"{subset}/{sid}: invalid RGB frame count {frames}")
            rows[key] = row
    return rows


def _group_label(row: dict):
    return row.get("group") or row.get("source_video_id") or row.get("source_group_id") or row.get("source_id")


def _groups(rows: dict[_Key, dict]) -> tuple[dict[_Key, str], Counter]:
    """Join clips of a source and transitive exact duplicates across both subsets."""
    labels = {}
    parents: dict[str, str] = {}
    seen: dict[tuple, str] = {}
    fallback: Counter = Counter()

    def root(label: str) -> str:
        while label != parents[label]:
            parents[label] = parents[parents[label]]
            label = parents[label]
        return label

    for key in sorted(rows):
        subset, sid = key
        row = rows[key]
        # The production filenames carry the source even when the preparation tree is absent.
        pattern = r"([\w-]{11})_\d+_\d+to\d+" if subset == "121f" else r"([\w-]{11})_\d+_\d+"
        match = re.fullmatch(pattern, sid)
        source = row.get("source") or row.get("dataset")
        if not source and match:
            source = "OpenVidHD" if subset == "121f" else "Sekai2"
        if (
            not source
            and subset == "121f"
            and re.fullmatch(r"[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}", sid, re.IGNORECASE)
        ):
            source = "SpatialVID-HQ"
        row["source"] = source or subset
        label = _group_label(row)
        if not label:
            label = match[1] if match else f"{subset}/{sid}"
            if not match:
                fallback[row["source"]] += 1
        labels[key] = label = str(label)
        parents.setdefault(label, label)
        for field_name in ("rgb_sha256", "gt_sha256", "pixel_md5", "source_relpath", "duplicate_group_id"):
            if value := row.get(field_name):
                other = seen.setdefault((field_name, value), label)
                parents[root(label)] = root(other)
    return {key: root(label) for key, label in labels.items()}, fallback


def _assign(data: dict, seed: int, rows: dict, groups: dict, *, stratify: bool) -> dict[str, str]:
    fraction = data.get("validation_fraction", 0.0)
    if not 0 <= fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    assignments: dict[str, str] = {}
    for split in ("test", "validation"):
        if path := data.get(f"{split}_ids"):
            for name in _project(path).read_text().splitlines():
                if not name.strip():
                    continue
                key = tuple(name.strip().split("/"))
                if key not in groups:
                    raise ValueError(f"{path}: unknown {split} ID {name}")
                group = groups[key]
                if assignments.setdefault(group, split) != split:
                    raise ValueError(f"{name}: source group {group} occurs in validation and test")
    if not data.get("validation_ids") and fraction:
        if not stratify:
            # Without a complete source catalog, a growing directory must not reshuffle existing groups.
            for group in set(groups.values()) - assignments.keys():
                score = hashlib.sha256(f"{seed}/{group}".encode()).digest()[:8]
                if int.from_bytes(score, "big") < fraction * 2**64:
                    assignments[group] = "validation"
            return assignments
        strata: dict[str, Counter] = defaultdict(Counter)
        members: dict[str, Counter] = defaultdict(Counter)
        for key, group in groups.items():
            if group not in assignments:
                source = rows[key]["source"]
                strata[source][group] += 1
                members[group][source] += 1
        remaining = {s: round(counts.total() * fraction) for s, counts in strata.items()}
        for source, counts in sorted(strata.items()):
            for group in sorted(counts, key=lambda g: hashlib.sha256(f"{seed}/{source}/{g}".encode()).digest()):
                if remaining[source] <= 0:
                    break
                if group in assignments or any(n > remaining[s] for s, n in members[group].items()):
                    continue
                assignments[group] = "validation"
                for s, n in members[group].items():
                    remaining[s] -= n
    return assignments


def _scan_rgb_subset(data, expected, subset, rows, chosen, pool, problems):
    """Snapshot the usable RGB quartets and update their shared source catalog."""
    manifest = data.get("manifest")
    paths = _paths(data, subset)
    files, present, errors = {}, {}, {}
    for role, directory in paths.items():
        files[role], present[role], errors[role] = _scan(directory, _FILES[role][2], pool, chosen)
        if chosen is not None and (bad := chosen - files[role].keys()):
            raise ValueError(
                f"{subset}/{min(bad)}: selected {role} is missing, empty or invalid "
                f"(manifest: {manifest or 'inferred from filenames'})"
            )
    if not manifest and chosen is None:
        for sid in set().union(*present.values()):
            rows[subset, sid] = {}
    catalog = {sid for s, sid in rows if s == subset}
    ids = catalog if chosen is None else chosen
    usable = ids.intersection(*(set(f) for f in files.values()))
    # A completely absent quartet has no discoverable ID without a manifest.
    unlisted = max(0, expected[subset] - len(catalog)) if expected is not None and chosen is None else 0
    audit: dict = {
        "inventory": len(catalog),
        "complete": len(usable),
        "pending": len(ids - usable) + unlisted,
        "files": {role: len(f) for role, f in present.items()},
    }
    if chosen is not None:
        audit.update(checked=len(chosen), unchecked=len(catalog - chosen))
    if expected is not None and len(catalog) != expected[subset]:
        problems.append(f"{subset}: expected {expected[subset]} IDs, found {len(catalog)}")
    for role, issues in errors.items():
        issues.update(missing=ids - present[role], extras=present[role] - ids)
        for cause, names in issues.items():
            audit.setdefault(cause, {})[role] = len(names)
            if names:
                problems.append(f"{subset}/{role}: {cause} {len(names)}, e.g. {sorted(names)[:3]}")
        audit["missing"][role] += unlisted
    complete = {}
    for sid in usable:
        paths_for_id = [directory / (sid + _FILES[r][2]) for r, directory in paths.items()]
        complete[subset, sid] = (paths_for_id, tuple(files[r][sid] for r in paths))
    return audit, complete


@overload
def build_index(
    cfg: dict,
    *,
    partial: bool = ...,
    selected: list[str] | None = ...,
    subsets: tuple[str, ...] = ...,
    observation_bundles: None = ...,
) -> tuple[list[Sample], dict]: ...


@overload
def build_index(
    cfg: dict,
    *,
    partial: bool = ...,
    selected: list[str] | None = ...,
    subsets: tuple[str, ...] = ...,
    observation_bundles: dict[str, ObservationBundle],
) -> tuple[list[Sample | CachedSample], dict]: ...


def build_index(
    cfg: dict,
    *,
    partial: bool = False,
    selected: list[str] | None = None,
    subsets: tuple[str, ...] = ("121f", "longvideos"),
    observation_bundles: dict[str, ObservationBundle] | None = None,
) -> tuple[Sequence[Sample | CachedSample], dict]:
    """Assign splits on one source catalog, then choose RGB quartets or cached observations per subset."""
    if not subsets or len(subsets) != len(set(subsets)) or not set(subsets) <= _EXPECTED.keys():
        raise ValueError("Expected unique known dataset subsets")
    bundles = observation_bundles or {}
    if not bundles.keys() <= set(subsets):
        raise ValueError("Unexpected observation bundle for an inactive subset")
    data = cfg.get("data", {})
    expected = data.get("expected", _EXPECTED)
    manifest = data.get("manifest")
    rows = _metadata(manifest) if manifest else {}
    if not manifest:
        for bundle in bundles.values():
            rows.update({key: {} for key in bundle.rows})
    selection: dict[str, set[str]] = defaultdict(set)
    if selected is not None:
        if not partial:
            raise ValueError("selected samples require partial verification")
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("selected must contain unique subset/id keys")
        if not manifest:
            # Splits depend on the full source population even for a named probe.
            for subset in subsets:
                if subset in bundles:
                    continue
                for role, directory in _paths(data, subset).items():
                    for path in directory.glob("*" + _FILES[role][2]):
                        if not _temporary(path.name):
                            rows[subset, path.stem] = {}
        for name in selected:
            subset, _, sid = name.partition("/")
            if subset not in subsets or (subset, sid) not in rows:
                raise ValueError(f"unknown selected ID {name} in source catalog")
            selection[subset].add(sid)
    problems: list[str] = []
    counts: dict[str, dict] = {}
    complete: dict[_Key, tuple] = {}
    digest = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=16) as pool:
        for subset in subsets:
            chosen = selection[subset] if selected is not None else None
            if subset in bundles:
                counts[subset] = {"inventory": sum(key[0] == subset for key in rows)}
            else:
                counts[subset], rgb = _scan_rgb_subset(data, expected, subset, rows, chosen, pool, problems)
                complete.update(rgb)

    if override := data.get("groups"):
        for key, row in _metadata(override).items():
            if key[0] not in subsets and key not in rows:
                continue
            if key not in rows or not row.get("group"):
                raise ValueError(f"{override}: expected a known ID and group for {key}")
            rows[key].update(row)
    for bundle in bundles.values():
        bundle.add_metadata(rows, catalog=manifest)
    groups, fallback = _groups(rows)
    full = expected is not None and all(counts[s]["inventory"] == expected[s] for s in subsets)
    stratify = bool(manifest) or (full and all(row["source"] != s for (s, _), row in rows.items()))
    assignments = _assign(data, cfg.get("seed", 1729), rows, groups, stratify=stratify)
    cached: dict[_Key, CachedSample] = {}
    for subset, bundle in bundles.items():
        chosen = selection[subset] if selected is not None else None
        values, audit, issues = bundle.inventory(
            cfg, rows, groups, assignments, chosen=chosen, expected=None if expected is None else expected[subset]
        )
        counts[subset] = audit
        problems.extend(issues)
        cached.update(values)
    members = []
    samples: list[Sample | CachedSample] = []
    splits = {s: {"train": 0, "validation": 0, "test": 0} for s in subsets}
    usable_splits = {s: d.copy() for s, d in splits.items()}
    sources: dict[str, Counter] = defaultdict(Counter)
    for key in sorted(rows):
        subset, sid = key
        if subset not in counts:
            continue
        row, group = rows[key], groups[key]
        source = row["source"]
        split = assignments.get(group, "train")
        members.append([subset, sid, group, split])
        splits[subset][split] += 1
        sources[source][split] += 1
        # Ignore preparation-host paths. Only identity, split and relevant metadata travel.
        frames = row.get("num_frames", 121 if subset == "121f" else None)
        hashes = [row.get(name) for name in ("rgb_sha256", "gt_sha256", "pixel_md5")]
        digest.update(json.dumps((members[-1], source, frames, hashes)).encode())
        sample: Sample | CachedSample
        if key in complete:
            paths_for_id, stamps = complete[key]
            video, caption, latent, condition = paths_for_id
            sample = Sample(subset, sid, source, group, split, video, caption, latent, condition, frames, stamps)
        elif key in cached:
            sample = cached[key]
        else:
            continue
        samples.append(sample)
        digest.update(json.dumps(sample.snapshot()).encode())
        usable_splits[subset][split] += 1
    if not members:
        problems.append("no source IDs found")
    if problems and not partial:
        stage = "Stage 2" if cfg.get("stage") == "stage2" else "Stage 1"
        raise ValueError(f"{stage} inventory incomplete: " + " | ".join(problems))
    return samples, {
        "fingerprint": digest.hexdigest(),
        "partial": partial,
        **({"selected": sorted(selected)} if selected is not None else {}),
        "counts": counts,
        "problems": problems,
        "splits": splits,
        "usable_splits": usable_splits,
        "sources": dict(sources),
        "groups": len(set(groups.values())),
        "unresolved_source_ids": dict(fallback),
        "members": members,
    }


def select_subset(samples: Sequence[_SampleT], split: str, limit: int, seed: int) -> list[_SampleT]:
    rows = []
    for subset in ("121f", "longvideos"):
        group = [s for s in samples if s.subset == subset and s.split == split]
        random.Random(f"{seed}/{split}/{subset}").shuffle(group)
        rows.extend(group[:limit] if limit else group)
    return rows


def training_subset(samples: Sequence[_SampleT], cfg: dict) -> list[_SampleT]:
    """Choose a stable per-subset pool before epoch shuffling and resampling."""
    # Stage 1 preserves catalog order before its per-epoch shuffle.
    if cfg["stage"] == "stage1" and not cfg["short_limit"] and not cfg["long_limit"]:
        return [sample for sample in samples if sample.split == "train"]
    rows = []
    for subset, key in (("121f", "short_limit"), ("longvideos", "long_limit")):
        group = [sample for sample in samples if sample.subset == subset and sample.split == "train"]
        group.sort(key=lambda sample: sample.id)
        random.Random(f"{cfg['seed']}/train/{subset}").shuffle(group)
        limit = cfg[key]
        rows.extend(group[:limit] if limit else group)
    return rows


def checkpoint_data(data: dict) -> dict:
    """Keep the data contract of mixed-noise and OACA optimizer snapshots."""
    # Both state formats include this fixed field even when using the active dataset.
    return {**data, "staging_root": "cache/caption768-v1"}
