"""Check the Stage 1 training input boundary for RGB and cached observation crops."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import yaml

from tests.fixtures import make_model
from training.index import Sample
from training.stage1 import active
from training.stage1.sampling import simulate
from training.stage2.source_cache import CachedSample, ObservationSlot


class Stage1SourceTest(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load(Path("configs/stage1.yaml").read_text())
        self.cfg["caption_dropout"] = 0.0
        self.box = (0, 0, 12, 12)
        self.meta = {
            "frames": 121,
            "fps": 24,
            "canvas_size": [768, 768],
            "bbox_latent": list(self.box),
            "bbox_pixel": [v * 32 for v in self.box],
            "actual_generation_ratio": 0.75,
            "target_generation_ratio": 0.75,
            "mask_type": "Bottom-Right",
        }

    def test_simulation_counts_cached_slot_reuse_and_preserves_rgb_noise_draws(self):
        repeats = self.cfg["long_repeats"]
        count = 3 * (20 + 3 * repeats)
        raw = simulate(self.cfg, count)
        cfg = {**self.cfg, "data": {"input_source": {"121f": "latent", "longvideos": "latent"}}}
        cached = simulate(cfg, count)
        self.assertNotIn("cached_mask_slots", raw)
        self.assertEqual(raw["long_repeat_duplicate_masks"], 0)
        self.assertEqual(cached["long_repeat_duplicate_masks"], 9 * max(0, repeats - 3))
        self.assertEqual(cached["cached_mask_slots"]["121f"], {0: 20, 1: 20, 2: 20})
        self.assertEqual(cached["cached_mask_slots"]["longvideos"], dict.fromkeys(range(3), 3 * repeats))
        for key in ("modes", "temporal", "sigma_counts"):
            self.assertEqual(raw[key], cached[key])

    def test_physical_input_type_must_match_config(self):
        for record, mode in ((Sample, "latent"), (CachedSample, "rgb")):
            cfg = {**self.cfg, "data": {"input_source": {"121f": mode}}}
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "observation source disagree"):
                active.read_draw(Mock(spec=record, subset="121f", id="clip"), cfg, epoch=0, repeat=0)

    def test_epochs_rotate_three_slots_validation_uses_zero_and_long_reads_original_ids(self):
        for subset, frames in (("121f", 121), ("longvideos", 2880)):
            cfg = {**self.cfg, "data": {"input_source": {subset: "latent"}}}
            sample = Mock(spec=CachedSample, subset=subset, id="clip", source="fixture", slots=tuple(range(3)))
            valid = 1 + (frames - 1) // 8
            gt = torch.arange(valid).reshape(1, valid, 1, 1)

            def load(_, slot, ids, *, frames=frames, gt=gt):
                meta = {
                    **self.meta,
                    "frames": frames,
                    "slot": slot,
                    "source_cache_path": str(slot),
                    "source_cache_identity": f"slot-{slot}",
                }
                return gt[:, list(ids)] + 1000 * (1 + slot), meta

            with (
                self.subTest(subset=subset),
                patch.object(active, "read_ground_truth", return_value=(gt, frames, valid)),
                patch.object(active, "read_text_features", return_value={}),
                patch.object(active, "load_observation", side_effect=load) as fetch,
                patch.object(active, "read_active_crops", side_effect=AssertionError("decoded cached RGB")),
                patch.object(active, "sample_draw_mask", side_effect=AssertionError("replaced cached geometry")),
            ):
                draws = [(0, 0), (1, 0), (2, 0), (3, 0), (-1, 0), (1, 0)]
                if subset == "longvideos":
                    draws.append((1, 3))
                for epoch, repeat in draws:
                    repeats = cfg["long_repeats"] if subset == "longvideos" else 1
                    slot = 0 if epoch < 0 else (epoch * repeats + repeat) % 3
                    draw = active.read_draw(sample, cfg, epoch=epoch, repeat=repeat)
                    ids = draw.info["ids"]
                    fetch.assert_called_with(sample, slot, ids)
                    self.assertEqual(draw.info["mask_slot"], slot)
                    self.assertEqual(draw.info["decode_s"], 0.0)
                    self.assertEqual(draw.crops, [])
                    self.assertEqual(draw.gt.flatten().tolist(), list(ids))
                    self.assertEqual((draw.observed - draw.gt).unique().tolist(), [1000 * (1 + slot)])
                    if subset == "longvideos":
                        self.assertGreaterEqual(ids[1] - ids[0], 2)

    @torch.no_grad()
    def test_materialized_short_slot_matches_rgb_packed_tokens_rope_sigma_and_fm_targets(self):
        model = make_model(blocks=1)
        gt = torch.randn(128, 16, 24, 24).to(torch.bfloat16)
        observed = torch.randn(128, 16, 12, 12).to(torch.bfloat16)
        text = (torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long))
        base = {"subset": "121f", "id": "clip", "source": "fixture", "frames": 121}
        raw = Mock(spec=Sample, **base, video=Path("synthetic.mp4"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "slot0.pt"
            identity = "1" * 64
            torch.save(
                {
                    "schema": 2,
                    "sample_id": "clip",
                    "slot": 0,
                    "identity": identity,
                    "source_frames": 121,
                    "fps": 24,
                    "canvas_size": [24, 24],
                    "bbox_latent": list(self.box),
                    "latents": observed,
                },
                path,
            )
            slot = ObservationSlot(0, path, identity, self.box, "Bottom-Right", 0.75, (0, 0, 0, 0), root)
            cached = Mock(spec=CachedSample, **base, schema=2, slots=(slot,) * 3)
            with (
                patch.object(active, "read_ground_truth", return_value=(gt, 121, 16)),
                patch.object(active, "read_text_features", return_value={}),
                patch.object(active, "training_context", return_value=text),
            ):
                with (
                    patch.object(active, "sample_draw_mask", return_value={**self.meta, "rgb_ranges": [(0, 121)]}),
                    patch.object(active, "read_active_crops", return_value=[]),
                    patch.object(active, "encode_active_crops", return_value=observed),
                ):
                    rgb = active.read_draw(raw, self.cfg, epoch=0, repeat=0)
                    original = active.prepare(model, rgb, empty_prompt=None)
                with (
                    patch.object(active, "read_active_crops", side_effect=AssertionError("decoded cached RGB")),
                    patch.object(active, "encode_active_crops", side_effect=AssertionError("re-encoded cached RGB")),
                ):
                    cfg = {**self.cfg, "data": {"input_source": {"121f": "latent"}}}
                    stored = active.read_draw(cached, cfg, epoch=0, repeat=0)
                    replay = active.prepare(model, stored, empty_prompt=None, profile=True)
                self.assertEqual(replay.info["vae_input_frames"], 0)
                self.assertEqual(replay.info["vae_s"], 0.0)
                self.assertEqual(original.seed, replay.seed)
                self.assertEqual(original.ids, replay.ids)
                torch.testing.assert_close(original.noise, replay.noise, rtol=0, atol=0)
                a, v1 = original.pair(model, self.cfg)
                b, v2 = replay.pair(model, cfg)
                for field in ("tokens", "positions", "generation_mask", "sigmas"):
                    torch.testing.assert_close(getattr(a, field), getattr(b, field), rtol=0, atol=0)
                torch.testing.assert_close(v1, v2, rtol=0, atol=0)
