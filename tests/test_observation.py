"""Trace synthetic RGB through the real crop, bank, mask and conditioning code."""

import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from hicod.context import build_context, pack_memory
from hicod.memory import select_memory
from hicod.oaca import install_oaca
from tests.fixtures import make_model, oaca_config, predict
from training.index import Sample
from training.observation import read_active_crops
from training.stage2.active import Decoded, prepare
from training.stage2.sampling import Stage2Plan


def _encode(video, *, tiling_config):
    # A deterministic stand-in for the VAE. It can only see the supplied pixels.
    pooled = F.avg_pool3d(video[:, :, ::8], (1, 32, 32))
    return pooled[:, [0, 1, 2, 0, 1, 2, 0, 1]]


def _prepare(model, rgb, gt, text, *, ids=tuple(range(0, 31, 2)), gap=2, policy="midpoint"):
    total = 1 + (len(rgb) - 1) // 8
    refs = select_memory(ids, ids, num_frames=total, policy=policy, active_gap=gap)
    packed = tuple(sorted(set(ids).union(*refs.values())))
    metadata = {
        "sample_id": "synthetic",
        "canvas_size": (128, 128),
        "bbox_pixel": (32, 0, 96, 128),
        "bbox_latent": (1, 0, 3, 4),
    }
    stream = SimpleNamespace(
        codec_context=SimpleNamespace(width=128, height=128),
        frames=len(rgb),
        average_rate=24,
        start_time=0,
        time_base=Fraction(1, 24),
    )
    with patch("training.observation.av.open") as video:
        container = video.return_value.__enter__.return_value
        container.streams.video = [stream]
        container.decode.return_value = (
            SimpleNamespace(pts=i, to_ndarray=lambda format, frame=frame: frame.numpy()) for i, frame in enumerate(rgb)
        )
        crops = read_active_crops(Path("synthetic.mp4"), metadata, packed, total, fixed_length=False)
    # At sigma=1 the generated state is pure noise. Perturbing GT must still
    # change the target while leaving every conditioning input fixed.
    decoded = Decoded(
        sample=Mock(spec=Sample),
        gt=gt,
        features={},
        crops=crops,
        metadata=metadata,
        plan=Mock(
            spec=Stage2Plan,
            ids=ids,
            global_ids=ids,
            stride=gap,
            reference_policy=policy,
            sigmas=(1.0,) * len(ids),
            next_sigmas=(0.9,) * len(ids),
            moving=(True,) * len(ids),
            new=(False,) * len(ids),
        ),
        seed="observation-isolation",
        requested_ids=packed,
        references=refs,
        info={
            "frames": len(rgb),
            "valid": total,
            "canvas_size": (4, 4),
            "bank_box": (0, 1, 4, 3),
            "dropped": False,
        },
    )
    with (
        patch.object(model, "encode_video", side_effect=_encode),
        patch("training.stage2.active.training_context", return_value=text),
    ):
        return prepare(model, decoded, {"oaca": {"reference_policy": policy}}, None)


class ObservationTest(unittest.TestCase):
    @torch.no_grad()
    def test_d0_adjacent_actives_expose_only_the_clean_rgb_crop(self):
        model = make_model(blocks=1)
        module = install_oaca(
            model.transformer.get_base_model(), oaca_config("qkv", reference_policy="next_active")
        ).eval()
        module.blocks[0].gate.fill_(0.4)
        module.blocks[0].key.weight.normal_(std=0.1)
        rgb = torch.randint(256, (17, 128, 128, 3), dtype=torch.uint8)
        gt = torch.randn(8, 3, 4, 4)
        text = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)

        def prepare_case(video, target):
            example = _prepare(model, video, target, text, ids=(0, 1, 2), gap=1, policy="next_active")
            packed = pack_memory(example.window, module.config.spatial_pool)
            prediction = predict(model, (example.window, example.target, *text))
            return example, packed, prediction

        example, packed, prediction = prepare_case(rgb, gt)
        bank = example.window.observation_context.bank
        self.assertEqual(packed.lengths, (16, 24, 16))
        # Slots 8:16 belong to owner 0, but hold the uncompressed observed crop of Active 1.
        torch.testing.assert_close(packed.tokens[0, 8:16], bank.frame(1).flatten(1).T, rtol=0, atol=0)
        hidden = rgb.clone()
        hidden[:, :, :32] = 255
        hidden[:, :, 96:] = 0
        private = gt.clone()
        private[..., (0, 3)] += 10
        changed, changed_memory, changed_prediction = prepare_case(hidden, private)
        self.assertFalse(torch.equal(example.target, changed.target))
        torch.testing.assert_close(example.window.tokens, changed.window.tokens, rtol=0, atol=0)
        torch.testing.assert_close(packed.tokens, changed_memory.tokens, rtol=0, atol=0)
        torch.testing.assert_close(prediction, changed_prediction, rtol=0, atol=0)
        visible = rgb.clone()
        visible[8, :, 32:96] = 255
        _, new_memory, _ = prepare_case(visible, gt)
        torch.testing.assert_close(new_memory.tokens[:, :8], packed.tokens[:, :8], rtol=0, atol=0)
        self.assertFalse(torch.equal(new_memory.tokens[:, 8:16], packed.tokens[:, 8:16]))

    @torch.no_grad()
    def test_no_gt_leakage(self):
        """Private GT and hidden RGB changes must never enter the observation bank."""
        model = make_model()
        rgb = torch.randint(256, (241, 128, 128, 3), dtype=torch.uint8)
        gt = torch.randn(8, 16, 4, 4)
        text = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)
        baseline = _prepare(model, rgb, gt, text)
        window = baseline.window
        bank = window.observation_context.bank
        self.assertEqual(bank.original_ids, tuple(range(31)))
        self.assertEqual(bank.latent.size(1), 31)
        self.assertEqual(window.observation_context.rows[1].times, (-0.5, 0, 0.5))
        ids = tuple(window.active_ranges)
        context = build_context(bank, ids, ids)
        assert context is not None
        self.assertEqual(window.observation_context.rows, context.rows)
        mask = window.generation_mask.view(16, 4, 4)
        self.assertTrue(mask[..., (0, 3)].all())
        self.assertFalse(mask[..., 1:3].any())
        self.assertEqual(baseline.target[~window.generation_mask].count_nonzero(), 0)

        assert model.transformer is not None
        oaca = install_oaca(model.transformer.get_base_model(), oaca_config()).eval()
        for block in oaca.blocks:
            block.gate.fill_(0.2)
        packed_memory = pack_memory(window, oaca.config.spatial_pool)
        self.assertEqual(len(packed_memory.lengths), len(ids))
        self.assertTrue(all(packed_memory.lengths))
        output = predict(model, (window, baseline.target, *text))

        changed_gt = gt.clone()
        changed_gt[..., (0, 3)] += 9
        hidden = rgb.clone()
        hidden[:, :, :32] = 0
        hidden[:, :, 96:] = 255
        for change, private_rgb, private_gt in (
            ("GT", rgb, changed_gt),
            ("RGB", hidden, gt),
        ):
            with self.subTest(change=change):
                changed = _prepare(model, private_rgb, private_gt, text)
                torch.testing.assert_close(
                    bank.latent,
                    changed.window.observation_context.bank.latent,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(window.tokens, changed.window.tokens, rtol=0, atol=0)
                changed_memory = pack_memory(changed.window, oaca.config.spatial_pool)
                torch.testing.assert_close(packed_memory.tokens, changed_memory.tokens, rtol=0, atol=0)
                torch.testing.assert_close(packed_memory.positions, changed_memory.positions, rtol=0, atol=0)
                self.assertEqual(torch.equal(baseline.target, changed.target), change == "RGB")
                torch.testing.assert_close(
                    output,
                    predict(model, (changed.window, changed.target, *text)),
                    rtol=0,
                    atol=0,
                )

        # Positive control. Change M1 only, leaving the Active tokens unchanged.
        rgb[8, :, 32:96] = 255
        visible = _prepare(model, rgb, gt, text)
        self.assertTrue(torch.equal(window.tokens, visible.window.tokens))
        self.assertFalse(torch.equal(bank.frame(1), visible.window.observation_context.bank.frame(1)))
        self.assertFalse(torch.equal(output, predict(model, (visible.window, visible.target, *text))))
