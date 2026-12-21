"""Isolated 100-original training and memorization metrics."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import yaml

from models import ltx
from training import overfit
from training.stage1 import index


def _sample(subset: str, number: int, split: str = "train"):
    path = Path(".")
    return index.Sample(
        subset,
        str(number),
        subset,
        f"group{number}",
        split,
        path,
        path,
        path,
        path,
        121,
    )


class OverfitTest(unittest.TestCase):
    def test_default_is_stage1_only(self):
        self.assertEqual(overfit.DEFAULT, "outputs/stage1_overfit75_25")

    def test_train_only_deterministic_and_unique_across_subsets(self):
        pool = [_sample("121f", i) for i in range(100)] + [_sample("longvideos", i) for i in range(60, 140)]
        pool.extend((_sample("121f", 501, "validation"), _sample("longvideos", 502, "test")))
        selected = overfit.select_originals(pool, 1729)
        self.assertEqual(selected, overfit.select_originals(pool[::-1], 1729))
        self.assertEqual(sum(s.subset == "121f" for s in selected), 75)
        self.assertEqual(sum(s.subset == "longvideos" for s in selected), 25)
        self.assertEqual({s.split for s in selected}, {"train"})
        self.assertEqual(len({s.group for s in selected}), 100)
        with self.assertRaisesRegex(ValueError, "distinct train groups"):
            overfit.select_originals([replace(s, group="parent") for s in pool], 1729)

    def test_production_directories_are_rejected(self):
        for unsafe in (
            ".",
            "dataset",
            "outputs",
            "outputs/stage1",
            "outputs/stage2",
            "outputs/checkpoints",
            "outputs/v2",
        ):
            with self.assertRaises(ValueError):
                overfit._experiment(unsafe)

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        (self.root / "configs").mkdir()
        (self.root / "outputs").mkdir()
        shutil.copy(ltx.ROOT / "configs/stage1.yaml", self.root / "configs")
        self.enterContext(patch.object(ltx, "ROOT", self.root))
        self.enterContext(patch.object(index, "_ROOT", self.root))

    def prepare_fixture(self):
        self.enterContext(patch.object(overfit, "COUNTS", {"121f": 3, "longvideos": 1}))
        cfg = yaml.safe_load((self.root / "configs/stage1.yaml").read_text())
        cfg["data"].update(expected=overfit.COUNTS, validation_fraction=0.0)
        for role in ("videos", "captions", "latents", "conditions"):
            for subset, count in overfit.COUNTS.items():
                directory = self.root / cfg["data"][role] / subset
                directory.mkdir(parents=True)
                for i in range(count):
                    ext = {"videos": "mp4", "captions": "json"}.get(role, "pt")
                    (directory / f"x{i}.{ext}").write_bytes(b"test")
        samples, report = index.build_index(cfg)
        return overfit._prepare(overfit._experiment(overfit.DEFAULT), samples, report["fingerprint"])

    def config(self, stage):
        return yaml.safe_load((self.root / overfit.DEFAULT / f"configs/{stage}.yaml").read_text())

    def test_content_addressed_manifest_without_copying(self):
        result = self.prepare_fixture()
        self.assertEqual(result["counts"], {"121f": 3, "longvideos": 1})
        self.assertFalse((self.root / overfit.DEFAULT / "dataset").exists())
        self.assertFalse((self.root / overfit.DEFAULT / "cache").exists())
        with self.assertRaisesRegex(ValueError, "overwrite"):
            overfit.prepare()
        path = self.root / result["manifest"]
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "manifest has changed"):
            overfit.check()

    def test_only_three_short_train_originals_reused_for_validation(self):
        result = self.prepare_fixture()
        cfg = self.config("stage1")
        samples, report = overfit.experiment_index(cfg)
        self.assertEqual(len(samples), 7)
        self.assertEqual([x.id for x in samples[4:]], result["validation"])
        self.assertTrue(all(x.split == "validation" and x.subset == "121f" for x in samples[4:]))
        self.assertEqual([x.video for x in samples[:3]], [x.video for x in samples[4:]])
        self.assertEqual(len(report["members"]), 4)
        self.assertTrue(report["overfit_validation_reuses_train"])
        self.assertEqual((cfg["render_on_error"], cfg["render_timeout"]), ("skip", 600))
        self.assertEqual(overfit.experiment_index(self.config("stage1")), (samples, report))
        self.assertFalse((self.root / overfit.DEFAULT / "configs/stage2.yaml").exists())

    def test_refuses_modified_quartet_or_foreign_output_resume(self):
        self.prepare_fixture()
        for key, value in (
            ("output_dir", "outputs/stage1"),
            ("resume", "outputs/stage1/last.safetensors"),
            ("short_limit", 1),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                overfit.experiment_index({**self.config("stage1"), key: value})
        (self.root / "cache/videos/121f/x0.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed after preparation"):
            overfit.check()

    def test_distinct_geometries_replay_in_arbitrary_order(self):
        self.prepare_fixture()
        cfg = self.config("stage1")
        repeats = 3
        sample = _sample("longvideos", 3)

        def geometry(i, sample=sample, cfg=cfg, repeats=repeats):
            return tuple(overfit.training_mask(sample, cfg, epoch=i // repeats, repeat=i % repeats)["bbox_pixel"])

        visits = range(10 * repeats)
        first = [geometry(i) for i in visits]
        self.assertEqual(len(set(first)), len(visits))
        self.assertEqual(first[::-1], [geometry(i) for i in reversed(visits)])


if __name__ == "__main__":
    unittest.main()
