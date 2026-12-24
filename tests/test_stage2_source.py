"""Stage 2 cached-source inputs stay aligned with the native observation bank."""

import unittest
from unittest.mock import Mock, patch

import torch

from hicod.context import build_context
from hicod.dit import predict_joint, prepare_joint_input
from hicod.memory import ObservationMemoryBank, select_memory
from hicod.oaca import install_oaca
from tests.fixtures import make_model, oaca_config
from training.index import Sample
from training.stage2.active import Decoded, prepare, read_draw
from training.stage2.sampling import Stage2Plan
from training.stage2.source_cache import CachedSample


class Stage2SourceTest(unittest.TestCase):
    @staticmethod
    def _decoded(gt, observed):
        ids = (4, 5, 6)
        references = select_memory(ids, ids, num_frames=9, policy="next_active", active_gap=1)
        requested = tuple(sorted(set(ids).union(*references.values())))
        plan = Mock(
            spec=Stage2Plan,
            ids=ids,
            global_ids=ids,
            stride=1,
            reference_policy="next_active",
            sigmas=(1.0, 0.7, 0.4),
            next_sigmas=(29 / 30, 20 / 30, 11 / 30),
            moving=(True, True, True),
            new=(True, False, False),
            mask_slot=1,
        )
        return Decoded(
            sample=Mock(spec=Sample),
            gt=gt,
            features={},
            crops=[],
            metadata={
                "sample_id": "synthetic",
                "frames": 65,
                "fps": 24,
                "canvas_size": (128, 128),
                "bbox_pixel": (32, 0, 96, 96),
                "bbox_latent": (1, 0, 3, 3),
                "mask_type": "Left-Right",
                "actual_generation_ratio": 0.625,
                "source_cache_path": "slot-1.pt",
                "source_cache_identity": "fixture",
            },
            plan=plan,
            seed="cached-source",
            requested_ids=requested,
            references=references,
            info={
                "frames": 65,
                "valid": 9,
                "canvas_size": (4, 4),
                "bank_box": (0, 1, 3, 3),
                "dropped": False,
            },
            observed=observed,
        )

    @torch.no_grad()
    def test_cached_observation_bypasses_vae_and_keeps_gt_private(self):
        model = make_model(blocks=1)
        observed = torch.randn(8, 5, 3, 2)
        gt = torch.randn(8, 3, 4, 4)
        text = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)

        def run(target):
            decoded = self._decoded(target, observed)
            with (
                patch(
                    "training.stage2.active.encode_active_crops",
                    side_effect=AssertionError("VAE called"),
                ),
                patch("training.stage2.active.training_context", return_value=text),
            ):
                return prepare(model, decoded, {"oaca": {"reference_policy": "next_active"}}, None)

        baseline = run(gt)
        changed = run(gt + 10)
        self.assertEqual(baseline.info["vae_s"], 0.0)
        self.assertEqual(baseline.info["vae_input_frames"], 0)
        self.assertIn("source_transfer_s", baseline.info)
        self.assertEqual(baseline.window.observation_context.bank.original_ids, (3, 4, 5, 6, 7))
        torch.testing.assert_close(
            baseline.window.observation_context.bank.latent,
            observed,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            baseline.window.observation_context.bank.latent,
            changed.window.observation_context.bank.latent,
            rtol=0,
            atol=0,
        )
        self.assertFalse(torch.equal(baseline.window.tokens, changed.window.tokens))
        self.assertFalse(torch.equal(baseline.target, changed.target))

    @torch.no_grad()
    def test_cached_training_window_matches_dense_inference_with_qkv_enabled(self):
        model = make_model(blocks=1)
        cfg = oaca_config("qkv", reference_policy="next_active")
        block = install_oaca(model.transformer.get_base_model(), cfg).eval().blocks[0]
        block.gate.fill_(0.4)
        block.key.weight.normal_(std=0.1)

        observation = torch.randn(8, 9, 3, 2)
        gt = torch.randn(8, 3, 4, 4)
        epsilon = torch.randn_like(gt[None])
        text = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)
        draw = self._decoded(gt, observation[:, 3:8].contiguous())
        global_ids = tuple(range(9))
        draw.plan.global_ids = global_ids
        ids = draw.plan.ids
        with (
            patch("training.stage2.active.sample_noise", return_value=epsilon),
            patch("training.stage2.active.training_context", return_value=text),
        ):
            train_window = prepare(model, draw, {"oaca": cfg}, None).window

        bank = ObservationMemoryBank(observation, 65, 24, (4, 4), (0, 1, 3, 3))
        context = build_context(bank, global_ids, global_ids, policy="next_active", active_gap=1)
        sigma = torch.tensor(draw.plan.sigmas)
        levels = sigma.view(1, 1, -1, 1, 1)
        mixed = (1 - levels) * gt[None] + levels * epsilon
        infer_window = prepare_joint_input(model, bank, mixed, ids, sigma, observation_context=context.window(4, 7))
        self.assertEqual(train_window.observation_context.rows, infer_window.observation_context.rows)
        for field in ("tokens", "positions", "generation_mask", "sigmas"):
            torch.testing.assert_close(getattr(train_window, field), getattr(infer_window, field), rtol=0, atol=0)
        expected = predict_joint(model, infer_window, *text, prompt_sigma=0.5)
        actual = predict_joint(model, train_window, *text, prompt_sigma=0.5)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        disabled = predict_joint(model, train_window, *text, prompt_sigma=0.5, disable_oaca=True)
        self.assertFalse(torch.equal(actual, disabled))

    @torch.no_grad()
    def test_cached_draw_uses_original_d0_ids_and_saved_mask_slot(self):
        ids = (10, 11, 12)
        references = select_memory(ids, ids, num_frames=65, policy="next_active", active_gap=1)
        requested = tuple(sorted(set(ids).union(*references.values())))
        plan = Mock(
            spec=Stage2Plan,
            sample_key="longvideos/synthetic",
            source="long",
            total=65,
            global_ids=ids,
            ids=ids,
            sigmas=(1.0, 0.5, 0.0),
            next_sigmas=(0.9, 0.4, 0.0),
            new=(True, False, False),
            stride=1,
            mode="scheduled",
            moving=(True, True, True),
            insertion_interval=8,
            phase="joint",
            timeline_total=65,
            timeline_first_depth=2,
            timeline_depth=0,
            timeline_step=20,
            timeline_start=0,
            timeline_window_start=10,
            layout_depth=0,
            repeat=5,
            span_policy="d0_late",
            reference_policy="next_active",
            mask_slot=1,
            references=references,
        )
        sample = Mock(
            spec=CachedSample,
            subset="longvideos",
            id="synthetic",
            source="fixture",
            frames=513,
        )
        gt = torch.arange(66, dtype=torch.bfloat16).reshape(1, 66, 1, 1)
        observed = torch.randn(8, len(requested), 3, 2, dtype=torch.bfloat16)
        metadata = {
            "sample_id": "synthetic",
            "frames": 513,
            "fps": 24,
            "canvas_size": [768, 768],
            "bbox_latent": [1, 0, 3, 3],
            "bbox_pixel": [32, 0, 96, 96],
            "mask_type": "Left-Right",
            "actual_generation_ratio": 0.625,
            "slot": 1,
            "source_cache_path": "cache/source/slot-1.pt",
            "source_cache_identity": "fixture",
        }
        cfg = {
            "seed": 1729,
            "caption_dropout": 0.0,
            "oaca": {"reference_policy": "next_active"},
            "spatial_mask": {},
        }
        with (
            patch("training.stage2.active.read_ground_truth", return_value=(gt, 513, 65)),
            patch("training.stage2.active.read_text_features", return_value={}),
            patch(
                "training.stage2.active.load_observation",
                return_value=(observed, metadata),
            ) as load,
            patch(
                "training.stage2.active.sample_mask",
                side_effect=AssertionError("mask RNG used"),
            ),
            patch(
                "training.stage2.active.read_active_crops",
                side_effect=AssertionError("RGB decoded"),
            ),
        ):
            decoded = read_draw(sample, cfg, plan, 99)

        sample.assert_unchanged.assert_called_once_with()
        load.assert_called_once_with(sample, 1, requested)
        self.assertEqual(requested, (9, 10, 11, 12, 13))
        self.assertEqual(decoded.requested_ids, requested)
        self.assertIs(decoded.observed, observed)
        self.assertEqual(decoded.crops, [])
        torch.testing.assert_close(decoded.gt.flatten(), torch.tensor(ids, dtype=torch.bfloat16))
        self.assertEqual(decoded.info["mask_slot"], 1)
        self.assertEqual(decoded.info["source_cache_path"], "cache/source/slot-1.pt")
        self.assertEqual(decoded.info["mask_s"], 0.0)
        self.assertEqual(decoded.info["decode_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
