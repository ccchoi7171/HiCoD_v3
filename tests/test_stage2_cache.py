"""Disk-backed contracts for full-timeline Stage 2 observation caches."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

import models.ltx
import training.index
from training.stage2.active import read_draw
from training.stage2.runner import run
from training.stage2.sampling import SamplerConfig, disjoint_plans, plan_sample
from training.stage2.source_cache import (
    CachedSample,
    build_cached_index,
    build_stage1_source_index,
    inspect_cached_contents,
    inspect_stage1_source_contents,
    load_observation,
)


class PairedSourceCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        for name in ("gt/longvideos", "text/longvideos", "observations"):
            (self.root / name).mkdir(parents=True)
        self.sample_id = "synthetic_0001"
        self.frames = 130
        self.valid = 17
        self.padded = 18
        self._write_shared_records()
        self._write_sources()
        project = Path(__file__).parents[1]
        self.cfg = yaml.safe_load((project / "configs/stage2.yaml").read_text())
        self.cfg["sampling"]["strategy"] = "paired_full"
        (self.root / "configs").mkdir()
        inference_text = (project / "configs/inference.yaml").read_text()
        (self.root / "configs/inference.yaml").write_text(inference_text)
        self.hierarchical = yaml.safe_load(inference_text)["hierarchical"]
        self.cfg["data"].update(
            {
                "latents": "gt",
                "conditions": "text",
                "source_manifest": "observations/manifest.jsonl",
                "expected": {"121f": 0, "longvideos": 1},
                "manifest": None,
                "groups": None,
                "validation_fraction": 0.0,
                "validation_ids": None,
                "test_ids": None,
            }
        )
        self.cfg["output_dir"] = "outputs/stage2"
        self.roots = (
            patch.object(training.index, "_ROOT", self.root),
            patch.object(models.ltx, "ROOT", self.root),
        )
        for item in self.roots:
            item.start()

    def tearDown(self) -> None:
        for item in reversed(self.roots):
            item.stop()
        self.temporary.cleanup()

    def _write_shared_records(self, subset: str = "longvideos") -> None:
        for stem in ("gt", "text"):
            (self.root / stem / subset).mkdir(exist_ok=True)
        torch.save(
            {
                "latents": torch.zeros(128, self.padded, 24, 24, dtype=torch.bfloat16),
                "num_frames": self.padded,
                "height": 24,
                "width": 24,
                "fps": 24,
            },
            self.root / f"gt/{subset}/{self.sample_id}.pt",
        )
        torch.save(
            {
                "video_prompt_embeds": torch.zeros(1024, 4096, dtype=torch.bfloat16),
                "audio_prompt_embeds": torch.zeros(1024, 2048, dtype=torch.bfloat16),
                "prompt_attention_mask": torch.ones(1024, dtype=torch.int64),
            },
            self.root / f"text/{subset}/{self.sample_id}.pt",
        )

    def _write_sources(self, schema: int = 1, directory: Path | None = None, subset: str = "longvideos") -> Path:
        directory = directory or self.root / "observations"
        timeline = (
            torch.arange(self.valid, dtype=torch.bfloat16)[None, :, None, None].expand(128, -1, 24, 12).contiguous()
        )
        slots = []
        variants = (
            ([0, 0, 12, 24], "Right", "a" * 64, timeline),
            (
                [12, 0, 24, 24],
                "Left",
                "b" * 64,
                torch.cat((timeline, timeline[:, -1:]), dim=1) if self.valid != self.padded else timeline,
            ),
        )
        if schema == 2:
            variants += (([0, 0, 24, 12], "Bottom", "c" * 64, timeline.transpose(2, 3).contiguous()),)
        for slot, (box, mask_type, identity, latent) in enumerate(variants):
            path = directory / f"{self.sample_id}-{slot}.pt"
            torch.save(
                {
                    "schema": schema,
                    "sample_id": self.sample_id,
                    "slot": slot,
                    "identity": identity,
                    "source_frames": self.frames,
                    "fps": 24,
                    "canvas_size": [24, 24],
                    "bbox_latent": box,
                    "latents": latent,
                },
                path,
            )
            slots.append(
                {
                    "index": slot,
                    "path": path.relative_to(directory if schema == 2 else self.root).as_posix(),
                    "identity": identity,
                    "bbox_latent": box,
                    "bbox_pixel": [coordinate * 32 for coordinate in box],
                    "mask_type": mask_type,
                    "actual_generation_ratio": 0.5,
                }
            )
        row = {
            "schema": schema,
            "subset": subset,
            "id": self.sample_id,
            "source": "synthetic",
            "group": "source-video",
            "num_frames": self.frames,
            "slots": slots,
        }
        manifest = directory / "manifest.jsonl"
        manifest.write_text(json.dumps(row) + "\n")
        return manifest

    def _external_triplet(self) -> Path:
        mount = Path(self.enterContext(tempfile.TemporaryDirectory()))
        directory = mount / "triplets"
        directory.mkdir()
        manifest = self._write_sources(2, directory)
        self.cfg["sampling"]["strategy"] = "disjoint_full"
        self.cfg["data"]["source_manifest"] = str(manifest)
        return manifest

    def test_external_three_mask_bundle_relocates_without_changing_its_fingerprint(self) -> None:
        manifest = self._external_triplet()
        samples, inventory = build_cached_index(self.cfg)
        archived = {**self.cfg, "data": dict(self.cfg["data"])}
        archived["data"].pop("input_source")
        legacy_samples, legacy_report = build_cached_index(archived)
        self.assertEqual(inventory["fingerprint"], legacy_report["fingerprint"])
        self.assertEqual(samples, legacy_samples)
        self.assertEqual((samples[0].source, samples[0].group, samples[0].split), ("synthetic", "source-video", "train"))
        self.assertEqual(inventory["counts"]["longvideos"]["source_slots"], 3)
        self.assertEqual(samples[0].latent.parent, self.root / "gt/longvideos")
        self.assertEqual(samples[0].condition.parent, self.root / "text/longvideos")
        for i, (height, width) in enumerate(((24, 12), (24, 12), (12, 24))):
            gathered, meta = load_observation(samples[0], i, (0, 4, 16))
            self.assertEqual(gathered.shape, (128, 3, height, width))
            self.assertEqual(gathered[0, :, 0, 0].tolist(), [0, 4, 16])
            self.assertEqual(meta["source_cache_path"], f"{self.sample_id}-{i}.pt")
        with self.assertRaisesRegex(ValueError, "Observation slot"):
            load_observation(samples[0], 3, (0,))
        audit = inspect_cached_contents(samples, self.cfg)
        self.assertEqual([row["slot"] for row in audit[0]["slots"]], [0, 1, 2])
        relocated = manifest.parent.with_name("new-mount")
        manifest.parent.rename(relocated)
        self.cfg["data"]["source_manifest"] = str(relocated / manifest.name)
        self.assertEqual(build_cached_index(self.cfg)[1]["fingerprint"], inventory["fingerprint"])

    def test_three_distinct_slots_and_bundle_relative_paths_required(self) -> None:
        manifest = self._external_triplet()
        original = json.loads(manifest.read_text())
        mutations = (
            (lambda row: row["slots"].pop(), "exactly 3"),
            (lambda row: row["slots"].__setitem__(2, row["slots"][0]), "distinct"),
            (lambda row: row["slots"][2].update(path=str(manifest.parent / row["slots"][2]["path"])), "relative"),
            (lambda row: row["slots"][2].update(path="../outside.pt"), "escapes"),
            (lambda row: row["slots"][2].update(path="outside-link.pt"), "escapes"),
            (lambda row: row.update(latent=str(self.root / "gt/longvideos" / f"{self.sample_id}.pt")), "relative"),
        )
        (manifest.parent / "outside-link.pt").symlink_to(self.root / f"gt/longvideos/{self.sample_id}.pt")
        for change, message in mutations:
            with self.subTest(message=message):
                row = json.loads(json.dumps(original))
                change(row)
                manifest.write_text(json.dumps(row) + "\n")
                with self.assertRaisesRegex(ValueError, message):
                    build_cached_index(self.cfg)

    def test_training_draw_gathers_third_mask_active_and_memory_on_original_timeline(self) -> None:
        self.frames, self.valid, self.padded = 2874, 360, 361
        self._write_shared_records()
        self._external_triplet()
        sample = build_cached_index(self.cfg)[0][0]
        sampler = SamplerConfig.from_run(dict(self.cfg, hierarchical=self.hierarchical))
        plans = disjoint_plans(f"longvideos/{sample.id}", self.valid, sampler, seed=91, epoch=0)
        self.assertEqual(sorted(plan.mask_slot for plan in plans), [0, 0, 1, 1, 2, 2])
        plan = next(plan for plan in plans if plan.mask_slot == 2)
        with patch("training.stage2.active.read_active_crops", side_effect=AssertionError("decoded RGB")):
            draw = read_draw(sample, self.cfg, plan, seed=91)
        expected = tuple(sorted(set(plan.ids).union(*plan.references.values())))
        self.assertEqual(draw.requested_ids, expected)
        self.assertEqual(draw.observed.shape, (128, len(expected), 12, 24))
        tagged_ids = torch.arange(self.valid, dtype=torch.bfloat16)[list(expected)]
        torch.testing.assert_close(draw.observed[0, :, 0, 0], tagged_ids)

    def test_cache_schema_agrees_with_the_selected_sampler_and_tensor_record(self) -> None:
        self.cfg["sampling"]["strategy"] = "disjoint_full"
        with self.assertRaisesRegex(ValueError, "expected source cache schema 2"):
            build_cached_index(self.cfg)
        manifest = self._external_triplet()
        row = json.loads(manifest.read_text())
        path = manifest.parent / row["slots"][2]["path"]
        record = torch.load(path, weights_only=True)
        record["schema"] = 1
        torch.save(record, path)
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            build_cached_index(self.cfg)

    def test_trimmed_and_padded_storage_produce_identical_draw_inputs(self) -> None:
        samples, _ = build_cached_index(self.cfg)
        sample = samples[0]
        first, first_meta = load_observation(sample, 0, (0, 4, 16))
        second, second_meta = load_observation(sample, 1, (0, 4, 16))
        torch.testing.assert_close(first, second)
        self.assertEqual(
            (first_meta["stored_latent_frames"], second_meta["stored_latent_frames"]),
            (17, 18),
        )
        with self.assertRaisesRegex(ValueError, r"\[0,17\)"):
            load_observation(sample, 1, (17,))

        sampler = SamplerConfig.from_run(dict(self.cfg, hierarchical=self.hierarchical))
        plan = plan_sample(
            f"longvideos/{self.sample_id}",
            self.valid,
            "long",
            sampler,
            seed=91,
            epoch=0,
            repeat=0,
        )
        trimmed = read_draw(sample, self.cfg, dataclasses.replace(plan, mask_slot=0), seed=91)
        padded = read_draw(sample, self.cfg, dataclasses.replace(plan, mask_slot=1), seed=91)
        self.assertEqual(trimmed.requested_ids, padded.requested_ids)
        torch.testing.assert_close(trimmed.observed, padded.observed)

    def test_check_data_reports_shared_gt_text_and_both_slots(self) -> None:
        samples, _ = build_cached_index(self.cfg)
        audit = inspect_cached_contents(samples, self.cfg)
        self.assertEqual([row["stored_latent_frames"] for row in audit[0]["slots"]], [17, 18])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            run(self.cfg, check_data=True)
        events = [json.loads(line) for line in output.getvalue().splitlines() if line.startswith("{")]
        content = next(row for row in events if row["event"] == "content_check")
        self.assertEqual(content["inspected"], 1)
        self.assertEqual(content["samples"][0]["valid"], self.valid)

    def test_schema_one_retains_the_saved_dataset_fingerprint(self) -> None:
        samples, report = build_cached_index(self.cfg)
        sample = samples[0]
        files = [
            (path.relative_to(self.root).as_posix(), path.stat().st_size, path.stat().st_mtime_ns)
            for path in (sample.latent, sample.condition)
        ]
        slots = [
            (
                i, f"observations/{self.sample_id}-{i}.pt", slot.identity, slot.bbox_latent, slot.mask_type,
                slot.actual_generation_ratio, (slot.path.stat().st_size, slot.path.stat().st_mtime_ns),
            )
            for i, slot in enumerate(sample.slots)
        ]
        member = [sample.subset, sample.id, sample.group, sample.split]
        legacy_payload = json.dumps((member, sample.source, sample.frames, [*files, *slots])).encode()
        self.assertEqual(report["fingerprint"], hashlib.sha256(legacy_payload).hexdigest())

    def test_named_partial_rejects_sparse_or_mislabeled_source(self) -> None:
        path = self.root / f"observations/{self.sample_id}-0.pt"
        record = torch.load(path, weights_only=True)
        record["latents"] = record["latents"][:, :-1]
        torch.save(record, path)
        with self.assertRaisesRegex(ValueError, "inventory incomplete"):
            build_cached_index(
                self.cfg,
                partial=True,
                selected=[f"longvideos/{self.sample_id}"],
            )

    def test_stage1_mixed_and_cached_sources_keep_global_splits_and_named_probes(self) -> None:
        long_id = self.sample_id
        long_manifest = self._external_triplet()
        self.sample_id = "short_clip"
        self.frames, self.valid, self.padded = 121, 16, 16
        self._write_shared_records("121f")
        short_bundle = Path(self.enterContext(tempfile.TemporaryDirectory()))
        short_manifest = self._write_sources(2, short_bundle, "121f")
        for directory, suffix in (("videos", ".mp4"), ("captions", ".json")):
            path = self.root / "dataset" / directory / "longvideos" / (long_id + suffix)
            path.parent.mkdir(parents=True)
            path.write_bytes(b"fixture")

        cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/stage1.yaml").read_text())
        cfg["data"].update(
            latents="gt", conditions="text", expected={"121f": 1, "longvideos": 1},
            input_source={"121f": "latent", "longvideos": "rgb"},
            source_manifests={"121f": str(short_manifest), "longvideos": str(long_manifest)},
            manifest="catalog.jsonl", validation_ids="validation.txt",
        )
        # Only the Short is listed as held out. A transitive duplicate in the raw Long
        # population must receive the same split, including in a single named probe.
        catalog = [
            {"subset": "121f", "id": self.sample_id, "num_frames": 121, "group": "a", "duplicate_group_id": "shared"},
            {"subset": "longvideos", "id": long_id, "num_frames": 130, "group": "b", "duplicate_group_id": "shared"},
        ]
        (self.root / "catalog.jsonl").write_text("".join(json.dumps(row) + "\n" for row in catalog))
        (self.root / "validation.txt").write_text(f"121f/{self.sample_id}\n")
        samples, report = build_stage1_source_index(cfg)
        self.assertEqual([s.split for s in samples], ["validation", "validation"])
        self.assertIsInstance(samples[0], CachedSample)
        self.assertIsInstance(samples[1], training.index.Sample)
        self.assertEqual(report["counts"]["121f"]["source_slots"], 3)
        self.assertFalse((self.root / "dataset/videos/121f").exists())
        named, partial = build_stage1_source_index(cfg, partial=True, selected=[f"longvideos/{long_id}"])
        self.assertEqual(partial["members"], report["members"])
        self.assertEqual([s.split for s in named], ["validation"])
        self.assertEqual(partial["counts"]["121f"]["unchecked"], 1)
        probe = inspect_stage1_source_contents([samples[0]], cfg, selected=True)[0]
        self.assertEqual((probe["frames"], probe["valid"], len(probe["slots"])), (121, 16, 3))

        # Both caches are sufficient when no RGB is available for either subset.
        for path in (samples[1].video, samples[1].caption):
            path.unlink()
        cfg["data"]["input_source"]["longvideos"] = "latent"
        cached, report_cached = build_stage1_source_index(cfg)
        self.assertTrue(all(isinstance(s, CachedSample) for s in cached))
        self.assertEqual(report_cached["members"], report["members"])
        self.assertNotEqual(report_cached["fingerprint"], report["fingerprint"])
        (short_bundle / f"{self.sample_id}-2.pt").unlink()
        with self.assertRaisesRegex(ValueError, "missing|No such file"):
            build_stage1_source_index(cfg)
        valid, summary = build_stage1_source_index(cfg, partial=True)
        self.assertEqual([s.id for s in valid], [long_id])
        self.assertEqual(summary["counts"]["121f"]["pending"], 1)
        self.assertEqual(summary["members"], report["members"])
        with self.assertRaisesRegex(ValueError, "Invalid selected cached sample"):
            build_stage1_source_index(cfg, partial=True, selected=[f"121f/{self.sample_id}"])

    def test_long_rgb_inventory_and_matching_schema_two_fallback(self) -> None:
        for root, suffix in (("dataset/videos", ".mp4"), ("dataset/captions", ".json")):
            directory = self.root / root / "longvideos"
            directory.mkdir(parents=True)
            (directory / f"{self.sample_id}{suffix}").write_text("RGB quartet")
        samples, report = training.index.build_index(self.cfg, subsets=("longvideos",))
        self.assertEqual([s.subset for s in samples], ["longvideos"])
        self.assertEqual(set(report["counts"]), {"longvideos"})
        self.assertFalse((self.root / "dataset/videos/121f").exists())
        self.cfg["sampling"]["strategy"] = "disjoint_full"
        self.cfg["data"].update(input_source={"longvideos": "latent"}, source_manifest=None)
        directory = self.root / "cache/observations"
        directory.mkdir(parents=True)
        self._write_sources(2, directory)
        cached, _ = build_cached_index(self.cfg)
        self.assertEqual([s.subset for s in cached], ["longvideos"])

    def test_stage2_common_catalog_labels_override_cache_labels(self) -> None:
        self._external_triplet()
        for stem, suffix in (("dataset/videos", ".mp4"), ("dataset/captions", ".json")):
            directory = self.root / stem / "longvideos"
            directory.mkdir(parents=True)
            (directory / (self.sample_id + suffix)).write_text("RGB quartet")
        # These aliases are recognized by the shared catalog's source-group assignment.
        catalog = {"subset": "longvideos", "id": self.sample_id, "dataset": "common", "source_video_id": "common-group"}
        (self.root / "catalog.jsonl").write_text(json.dumps(catalog) + "\n")
        self.cfg["data"]["manifest"] = "catalog.jsonl"
        rgb, _ = training.index.build_index(self.cfg, subsets=("longvideos",))
        cached, _ = build_cached_index(self.cfg)
        self.assertEqual((rgb[0].source, rgb[0].group), ("common", "common-group"))
        self.assertEqual((cached[0].source, cached[0].group), (rgb[0].source, rgb[0].group))

    def test_stage2_source_switch_shares_catalog_splits_and_rejects_unknown_ids(self) -> None:
        # The same two originals can be read as RGB quartets or schema-2 observation caches.
        # Match the standard producer, which leaves group inference to the common catalog.
        manifest = self._external_triplet()
        keys = [self.sample_id, "synthetic_0002"]
        first = json.loads(manifest.read_text())
        self.sample_id = keys[1]
        self._write_shared_records()
        self._write_sources(2, manifest.parent)
        rows = [first, json.loads(manifest.read_text())]
        for row in rows:
            row.pop("source")
            row.pop("group")
            for stem, suffix in (("dataset/videos", ".mp4"), ("dataset/captions", ".json")):
                target = self.root / stem / "longvideos" / (row["id"] + suffix)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("RGB quartet")
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.cfg["data"].update(expected={"121f": 1, "longvideos": 2}, validation_fraction=0.5)

        def members(cached, **kwargs):
            data = dict(self.cfg["data"], input_source={"longvideos": "latent" if cached else "rgb"})
            cfg = {**self.cfg, "data": data}
            if cached:
                return build_cached_index(cfg, **kwargs)[1]["members"]
            return training.index.build_index(cfg, subsets=("longvideos",), **kwargs)[1]["members"]

        with self.subTest(catalog="discovered", fraction=0.5):
            self.assertEqual(members(False), members(True))
        labels = [
            {"subset": "longvideos", "id": keys[0], "group": "first", "source": "Sekai2"},
            {"subset": "longvideos", "id": keys[1], "group": "second", "source": "Sekai2"},
        ]
        (self.root / "groups.jsonl").write_text("".join(json.dumps(row) + "\n" for row in labels))
        self.cfg["data"]["groups"] = "groups.jsonl"
        with self.subTest(catalog="group overrides", fraction=0.5):
            self.assertEqual(members(False), members(True))
            self.assertEqual(sum(row[-1] == "validation" for row in members(True)), 1)
        catalog = [
            {"subset": "121f", "id": "held_short", "num_frames": 121, "group": "shared"},
            {"subset": "longvideos", "id": keys[0], "group": "shared"},
            {"subset": "longvideos", "id": keys[1], "group": "another"},
        ]
        (self.root / "catalog.jsonl").write_text("".join(json.dumps(row) + "\n" for row in catalog))
        self.cfg["data"].update(manifest="catalog.jsonl", groups=None, validation_fraction=0.0, validation_ids="validation.txt")
        ids = self.root / "validation.txt"
        for identifier in ("121f/held_short", f"longvideos/{keys[0]}"):
            with self.subTest(validation_id=identifier):
                ids.write_text(identifier + "\n")
                expected = [["longvideos", keys[0], "shared", "validation"], ["longvideos", keys[1], "another", "train"]]
                self.assertEqual(members(False), expected)
                self.assertEqual(members(True), expected)
                probe = {"partial": True, "selected": [f"longvideos/{keys[1]}"]}
                self.assertEqual(members(False, **probe), expected)
                self.assertEqual(members(True, **probe), expected)
        for identifier in ("121f/unknown", "longvideos/unknown"):
            ids.write_text(identifier + "\n")
            for cached in (False, True):
                with self.subTest(unknown=identifier, latent=cached), self.assertRaisesRegex(ValueError, "unknown validation ID"):
                    members(cached)


if __name__ == "__main__":
    unittest.main()
