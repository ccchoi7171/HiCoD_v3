"""The modern RGB and latent paths replay the same Stage 2 conditioning."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import yaml

from tests.fixtures import make_model
from training.index import Sample
from training.stage2 import runner
from training.stage2.active import prepare, read_draw
from training.stage2.cache_observations import encode_crop, make_slots
from training.stage2.config import checked_config
from training.stage2.sampling import SamplerConfig, plan_sample
from training.stage2.source_cache import CachedSample, ObservationSlot


class Stage2InputModeTest(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load(Path("configs/stage2.yaml").read_text())

    def test_disjoint_rgb_index_needs_only_longs_and_no_cache(self):
        self.config["data"]["input_source"] = {"longvideos": "rgb"}
        cfg = checked_config(self.config)
        with (
            patch.object(runner, "build_index", return_value=([], {"members": []})) as index,
            patch.object(runner, "build_cached_index", side_effect=AssertionError("opened source manifest")),
            patch.object(runner, "inspect_contents", return_value=[]),
            redirect_stdout(io.StringIO()),
        ):
            runner.run(cfg, check_data=True)
        self.assertEqual(index.call_args.kwargs["subsets"], ("longvideos",))
        self.assertEqual(cfg["sampling"], self.config["sampling"])
        cached = checked_config({**self.config, "data": {**cfg["data"], "input_source": {"longvideos": "latent"}}})
        report = {"members": [], "fingerprint": "same"}
        self.assertNotEqual(runner._signature(cached, report), runner._signature(cfg, report))

    def test_rgb_and_saved_latents_match_at_an_internal_window(self):
        cfg = checked_config(self.config)
        sampler = SamplerConfig.from_run(cfg)
        frames = 130
        valid = 1 + (frames - 1) // 8
        sample_id = "synthetic"
        plan = plan_sample("longvideos/" + sample_id, valid, "long", sampler, seed=cfg["seed"], epoch=-1)
        # Place the requested frames near the end so the live encoder needs earlier RGB.
        plan = replace(plan, ids=(12, 14, 16), global_ids=tuple(range(0, valid, 2)), mask_slot=2,
                       sigmas=(0.5, 0.7, 1.0), next_sigmas=(0.4, 0.6, 0.9), moving=(True,) * 3,
                       new=(False, False, True), stride=2, timeline_depth=1, layout_depth=1,
                       timeline_start=0, timeline_total=valid)
        raw = Mock(spec=Sample, subset="longvideos", id=sample_id, source="synthetic", video=Path("clip.mp4"))
        cache = Mock(spec=CachedSample, subset=raw.subset, id=sample_id, source=raw.source, frames=frames, schema=2)
        source = {"sample_id": sample_id, "frames": frames, "stamps": {}}
        row = make_slots(source, cfg["spatial_mask"], cfg["seed"], "synthetic-vae")[plan.mask_slot]
        # Broadcasting leaves the synthetic full RGB movie unallocated.
        rgb = torch.arange(frames, dtype=torch.uint8)[:, None, None, None].expand(-1, 768, 768, 3)
        x, y, right, bottom = row["bbox_pixel"]
        model = make_model()
        gt = torch.zeros(128, valid, 24, 24, dtype=torch.bfloat16)
        text = torch.zeros(1, 1, 64), torch.ones(1, 1, dtype=torch.long)

        def encode(video, *, tiling_config):
            self.assertEqual((tiling_config.frames.tile_size, tiling_config.frames.overlap), (128, 40))
            self.assertEqual(video.shape[2], 137)
            history = video[:, :1, :, ::32, ::32].float().cumsum(dim=2)[:, :, ::8]
            return history.bfloat16().expand(-1, 128, -1, -1, -1)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(model, "encode_video", side_effect=encode) as encoder,
            patch("training.stage2.active.read_source_rgb", return_value=rgb[:, y:bottom, x:right]) as decoder,
            patch("training.stage2.active.read_active_crops", side_effect=AssertionError("sparse legacy RGB encoder")),
            patch("training.stage2.active.training_context", return_value=text),
            patch("training.stage2.active.read_ground_truth", return_value=(gt, frames, valid)),
            patch("training.stage2.active.read_text_features", return_value={}),
        ):
            original = encode_crop(model, rgb, row["bbox_pixel"])
            root = Path(directory)
            path = root / "slot.pt"
            torch.save({
                "schema": 2, "sample_id": sample_id, "slot": plan.mask_slot, "identity": row["identity"],
                "source_frames": frames, "fps": 24, "canvas_size": [24, 24],
                "bbox_latent": row["bbox_latent"], "latents": original,
            }, path)
            slot = ObservationSlot(plan.mask_slot, path, row["identity"], tuple(row["bbox_latent"]),
                                   row["mask_type"], row["actual_generation_ratio"], (), root)
            cache.slots = (None, None, slot)
            rgb_cfg = {**cfg, "data": {**cfg["data"], "input_source": {"longvideos": "rgb"}}}
            live_draw = read_draw(raw, rgb_cfg, plan, plan.seed, validation=True)
            cached_draw = read_draw(cache, cfg, plan, plan.seed, validation=True)
            decoder.assert_called_once_with(raw.video, frames, row["bbox_pixel"])
            self.assertEqual(live_draw.metadata["bbox_latent"], cached_draw.metadata["bbox_latent"])
            self.assertEqual(live_draw.requested_ids, tuple(range(10, 17)))
            live = prepare(model, live_draw, rgb_cfg, None)
            saved = prepare(model, cached_draw, cfg, None)
            self.assertEqual(encoder.call_count, 2)
            for key in ("tokens", "positions", "generation_mask", "sigmas"):
                torch.testing.assert_close(getattr(live.window, key), getattr(saved.window, key), atol=0, rtol=0)
            torch.testing.assert_close(live.target, saved.target, atol=0, rtol=0)
            bank = live.window.observation_context.bank
            torch.testing.assert_close(bank.latent, saved.window.observation_context.bank.latent, atol=0, rtol=0)
            self.assertEqual(bank.original_ids, live_draw.requested_ids)
            self.assertEqual((live.info["vae_input_frames"], saved.info["vae_input_frames"]), (137, 0))
            weight = torch.nn.Parameter(torch.ones(128, dtype=bank.latent.dtype))
            (weight * bank.latent[:, 0, 0, 0]).sum().backward()
            self.assertGreater(weight.grad.norm().item(), 0)
