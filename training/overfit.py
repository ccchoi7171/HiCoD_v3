"""Prepare and run the isolated Stage 1 memorization experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import yaml

from models.ltx import project_path
from training.stage1.index import Sample, build_index

COUNTS = {"121f": 75, "longvideos": 25}
VALIDATION_COUNT = 3
DEFAULT = "outputs/stage1_overfit75_25"


def _experiment(value: str) -> Path:
    path = project_path(value)
    if path.parent != project_path("outputs") or path.name in {
        "stage1",
        "stage2",
        "checkpoints",
        "v2",
    }:
        raise ValueError("Use a separate experiment directory directly under outputs/")
    return path


def select_originals(samples: list[Sample], seed: int) -> list[Sample]:
    """Select train-only clips, with distinct known parent groups across both subsets."""

    def order(sample: Sample) -> bytes:
        return hashlib.sha256(f"{seed}/overfit100/{sample.subset}/{sample.group}/{sample.id}".encode()).digest()

    selected = []
    used: set[str] = set()
    for subset, count in COUNTS.items():
        remaining = count
        for sample in sorted((s for s in samples if s.subset == subset and s.split == "train"), key=order):
            if sample.group not in used:
                selected.append(sample)
                used.add(sample.group)
                remaining -= 1
                if not remaining:
                    break
        if remaining:
            raise ValueError(f"Need {count} distinct train groups from {subset}")
    return selected


def validation_seed(sample: Sample, cfg: dict) -> str:
    return f"{cfg['seed']}/-1/{sample.subset}/{sample.id}/0"


def training_mask(sample: Sample, cfg: dict, *, epoch: int, repeat: int = 0) -> dict:
    """Replay the per-original sequence so prefetch and resume cannot repeat a crop."""
    from training.stage1.sampling import sample_draw_mask

    repeats = cfg["long_repeats"] if cfg["stage"] == "stage1" and sample.subset == "longvideos" else 1
    if epoch < 0 or not 0 <= repeat < repeats:
        raise ValueError("Invalid training mask visit")
    seed = f"{cfg['seed']}/{cfg['stage']}/{sample.subset}/{sample.id}"
    return sample_draw_mask(seed, epoch * repeats + repeat, cfg["spatial_mask"], distinct_repeats=True)


def _config(stage: str, root: str, manifest: str) -> dict:
    cfg = yaml.safe_load(project_path(f"configs/{stage}.yaml").read_text())
    cfg.update(
        output_dir=f"{root}/{stage}",
        overfit_manifest=manifest,
        render_validation=True,
        render_on_error="skip",
        render_timeout=600,
        epochs=10,
        log_every=1,
        validation_limit=VALIDATION_COUNT,
        validate_every_epochs=1,
    )
    cfg["data"].update(
        expected=COUNTS,
        manifest=manifest,
        groups=None,
        validation_fraction=0.0,
        validation_ids=None,
        test_ids=None,
    )
    if stage != "stage1":
        raise ValueError("The fixed overfit preset is Stage 1 only")
    return cfg


def prepare(value: str = DEFAULT) -> dict:
    experiment = _experiment(value)
    if experiment.exists():
        raise ValueError(f"Refusing to overwrite {value}")
    cfg = yaml.safe_load(project_path("configs/stage1.yaml").read_text())
    samples, report = build_index(cfg)
    return _prepare(experiment, select_originals(samples, cfg["seed"]), report["fingerprint"])


def _prepare(experiment: Path, selected: list[Sample], production_fingerprint: str) -> dict:
    root = experiment.relative_to(project_path(".")).as_posix()
    if (
        experiment != _experiment(root)
        or any(s.split != "train" for s in selected)
        or Counter(s.subset for s in selected) != COUNTS
        or len({s.group for s in selected}) != len(selected)
    ):
        raise ValueError("Expected distinct training groups from the production split")
    held = [s for s in selected if s.subset == "121f"][:VALIDATION_COUNT]
    rows = []
    for s in selected:
        s.assert_unchanged()
        rows.append(
            {
                "subset": s.subset,
                "id": s.id,
                "group": s.group,
                "source": s.source,
                "num_frames": s.frames,
                "validation": s in held,
                "snapshot": s.snapshot(),
            }
        )
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    name = f"manifest-{hashlib.sha256(payload).hexdigest()}.jsonl"
    experiment.mkdir(parents=True, exist_ok=False)
    (experiment / name).write_bytes(payload)
    (experiment / "configs").mkdir()
    cfg = _config("stage1", root, f"{root}/{name}")
    (experiment / "configs/stage1.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    result = check(root)
    result["production_fingerprint"] = production_fingerprint
    (experiment / "selection.json").write_text(json.dumps(result, indent=2))
    return result


def experiment_index(cfg: dict) -> tuple[list[Sample], dict]:
    """Resolve just the frozen train quartets. Only this path reuses training identities for evaluation."""
    path = project_path(cfg["overfit_manifest"])
    root = path.parent.relative_to(project_path(".")).as_posix()
    directory = _experiment(root)
    stage = cfg["stage"]
    if stage != "stage1":
        raise ValueError("The fixed overfit manifest is reserved for Stage 1")
    if (
        project_path(cfg["output_dir"]) != directory / stage
        or cfg["data"] != _config(stage, root, cfg["overfit_manifest"])["data"]
        or cfg.get("short_limit")
        or cfg.get("long_limit")
        or cfg["validation_limit"] != VALIDATION_COUNT
    ):
        raise ValueError("Do not redirect or subset the fixed overfit experiment")
    if cfg.get("resume") and project_path(cfg["resume"]).parent != directory / stage:
        raise ValueError("Resume must belong to this experiment and stage")
    if cfg.get("stage1_adapter") and project_path(cfg["stage1_adapter"]) != directory / "stage1/best.safetensors":
        raise ValueError("Use this experiment's Stage 1 Best")
    payload = path.read_bytes()
    if path.name != f"manifest-{hashlib.sha256(payload).hexdigest()}.jsonl":
        raise ValueError("The experiment manifest has changed")
    rows = [json.loads(line) for line in payload.splitlines()]
    keys = [f"{r['subset']}/{r['id']}" for r in rows]
    samples, report = build_index(cfg, partial=True, selected=keys)
    by_key = {f"{s.subset}/{s.id}": s for s in samples}
    if (
        report["problems"]
        or len(samples) != sum(COUNTS.values())
        or report["groups"] != len(samples)
        or any(s.split != "train" for s in samples)
        or Counter(s.subset for s in samples) != COUNTS
    ):
        raise ValueError("Incomplete training roster in the overfit manifest")
    validation = []
    for key, row in zip(keys, rows, strict=True):
        sample = by_key[key]
        if [list(stamp) for stamp in sample.snapshot()] != row["snapshot"]:
            raise ValueError(f"Overfit files changed after preparation for {key}")
        if row["validation"]:
            validation.append(replace(sample, split="validation"))
    if len(validation) != VALIDATION_COUNT or any(s.subset != "121f" for s in validation):
        raise ValueError("Expected the fixed Short validation subset")
    report.update(
        partial=False,
        overfit_validation_reuses_train=True,
        overfit_validation=[s.id for s in validation],
    )
    return [*samples, *validation], report


def check(value: str = DEFAULT) -> dict:
    directory = _experiment(value)
    one = yaml.safe_load((directory / "configs/stage1.yaml").read_text())
    if project_path(one["overfit_manifest"]).parent != directory:
        raise ValueError("Experiment points at a foreign manifest")
    samples, report = experiment_index(one)
    return {
        "experiment": value,
        "manifest": one["overfit_manifest"],
        "fingerprint": report["fingerprint"],
        "counts": COUNTS,
        "validation": report["overfit_validation"],
        "train": [f"{s.subset}/{s.id}" for s in samples if s.split == "train"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("prepare", "check", "stage1"))
    parser.add_argument("--experiment", default=DEFAULT)
    args, extra = parser.parse_known_args()
    if args.action in ("prepare", "check"):
        if extra:
            parser.error("prepare and check only accept --experiment")
        print(
            json.dumps(
                prepare(args.experiment) if args.action == "prepare" else check(args.experiment),
                indent=2,
            )
        )
    else:
        import os
        import sys

        root = _experiment(args.experiment).relative_to(project_path(".")).as_posix()
        if any(s.split("=")[0] in ("--stage", "--config") for s in extra):
            parser.error("The experiment chooses its own stage and config")
        os.execv(
            sys.executable,
            [
                sys.executable,
                str(project_path("train.py")),
                "--stage",
                args.action,
                "--config",
                f"{root}/configs/{args.action}.yaml",
                *extra,
            ],
        )


if __name__ == "__main__":
    main()
