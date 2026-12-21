"""Training catalog and numerical guards for Stage 1."""

import random
import unittest
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from hicod.denoising import step_active, training_pair
from hicod.memory import ObservationMemoryBank
from models.ltx import adapter_weights
from tests.fixtures import make_model, predict
from training.index import _assign
from training.objective import joint_loss
from training.stage1.active import Example, forward_loss
from training.stage1.noise import sample_noise_state
from training.stage1.sampling import sample_long_plan


class Stage1Test(unittest.TestCase):
    def test_continuous_noise_modes_and_midpoint_ages(self):
        settings = yaml.safe_load(Path("configs/stage1.yaml").read_text())["schedule"]
        self.assertEqual(settings["mode_probabilities"], {"hierarchical": 0.5, "uniform": 0.4, "independent": 0.1})
        for mode in settings["mode_probabilities"]:
            rng = random.Random(1729)
            levels: set[float] = set()
            depths: set[int] = set()
            for _ in range(512):
                state = sample_noise_state(rng, settings, mode=mode)
                self.assertEqual(state.mode, mode)
                self.assertEqual(len(state.sigmas), 16)
                self.assertTrue(all(0 < sigma <= 1 for sigma in state.sigmas))
                levels.update(state.sigmas)
                if mode == "uniform":
                    self.assertEqual(len(set(state.sigmas)), 1)
                elif mode == "independent":
                    self.assertGreater(len(set(state.sigmas)), 1)
                else:
                    ages = state.progress
                    depths.add(len(ages))
                    self.assertTrue(0 <= ages[-1] < ages[0] < 1)
                    for older, newer in pairwise(ages):
                        self.assertAlmostEqual(older - newer, ages[0] - ages[1])
                    # Each insertion alternates new midpoints with the previous grid.
                    grid = state.sigmas
                    for _ in ages[1:]:
                        parity = grid.index(max(grid)) % 2
                        self.assertEqual(grid[parity::2], (max(grid),) * (len(grid) // 2))
                        older_grid = grid[1 - parity :: 2]
                        self.assertLess(max(older_grid), max(grid))
                        grid = older_grid
                    self.assertEqual(len(set(grid)), 1)
            self.assertGreater(len(levels), 30)
            self.assertLess(min(levels), 0.5)
            if mode != "independent":
                self.assertEqual(max(levels), 1.0)
            if mode == "hierarchical":
                self.assertEqual(depths, {2, 3, 4, 5})

    def test_every_generated_frame_contributes_to_stage1_gradients(self):
        cfg = yaml.safe_load(Path("configs/stage1.yaml").read_text())
        model = make_model()
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)
        example = Example(
            bank=ObservationMemoryBank(torch.randn(8, 16, 2, 2), 121, 24, (3, 4), (0, 1, 2, 3)),
            ids=tuple(range(16)),
            gt=torch.randn(8, 16, 3, 4),
            noise=torch.randn(1, 8, 16, 3, 4),
            text=(torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)),
            seed="stage1/gradient",
            info={},
        )
        modes = tuple(cfg["schedule"]["mode_probabilities"])
        for mode in modes:
            with self.subTest(mode=mode):
                cfg["schedule"]["mode_probabilities"] = {key: float(key == mode) for key in modes}
                model.zero_grad(set_to_none=True)
                with patch("training.stage1.active.joint_loss", wraps=joint_loss) as measured:
                    loss = forward_loss(model, example, cfg)
                self.assertEqual(example.info["mode"], mode)
                window, velocity, target = measured.call_args.args[:3]
                generated = window.generation_mask
                self.assertTrue(generated.reshape(16, -1).any(dim=1).all())
                torch.testing.assert_close(loss, (velocity[generated] - target[generated]).square().mean())
                velocity.retain_grad()
                loss.backward()
                self.assertTrue(torch.equal(velocity.grad.abs().sum(-1) > 0, generated))
                grads = [p.grad for p in model.parameters() if p.requires_grad]
                self.assertTrue(any(g is not None and g.norm() > 0 for g in grads))
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))

    def test_long_plan_distributes_five_replayable_draws(self):
        seed = "1729/0/longvideos/example"
        first = sample_long_plan(seed, 360, 16, minimum=2, repeats=5)
        self.assertEqual(first, sample_long_plan(seed, 360, 16, minimum=2, repeats=5))
        self.assertNotEqual(first, sample_long_plan("1729/1/longvideos/example", 360, 16, minimum=2, repeats=5))
        self.assertEqual(len(first), 5)
        self.assertEqual(len({ids[0] for ids in first}), 5)
        self.assertGreater(len({ids[1] - ids[0] for ids in first}), 1)
        for ids in first:
            stride = ids[1] - ids[0]
            self.assertGreaterEqual(stride, 2)
            self.assertEqual(ids, tuple(ids[0] + index * stride for index in range(16)))
            self.assertLess(ids[-1], 360)

        # With only one valid stride there can still be five distinct starts.
        short = sample_long_plan(seed, 35, 16, minimum=2, repeats=5)
        self.assertEqual({ids[0] for ids in short}, set(range(5)))
        minimal = sample_long_plan(seed, 31, 16, minimum=2, repeats=5)
        self.assertEqual({ids[0] for ids in minimal}, {0})
        self.assertEqual({ids[1] - ids[0] for ids in minimal}, {2})

    def test_single_long_draw_preserves_validation_replay(self):
        seed = "1729/-1/longvideos/example"
        expected = tuple(197 + 7 * i for i in range(16))  # Before the multi-draw sampler change.
        self.assertEqual(sample_long_plan(seed, 360, 16, minimum=2, repeats=1), (expected,))

    def test_no_implicit_validation_split(self):
        rows = {(subset, str(i)): {"source": subset} for subset in ("121f", "longvideos") for i in range(200)}
        groups = {key: "/".join(key) for key in rows}
        for stage in ("stage1", "stage2"):
            config = yaml.safe_load(Path(f"configs/{stage}.yaml").read_text())
            for stratify in (True, False):
                with self.subTest(stage=stage, stratify=stratify):
                    self.assertEqual(_assign(config["data"], config["seed"], rows, groups, stratify=stratify), {})
                    self.assertEqual(_assign({}, config["seed"], rows, groups, stratify=stratify), {})

    @torch.no_grad()
    def test_reference_velocity_and_mixed_noise(self):
        model = make_model()
        bank = ObservationMemoryBank(torch.randn(8, 4, 3, 2), 25, 24, (4, 4), (0, 1, 3, 3))
        clean = torch.randn(8, 4, 4, 4)
        sigmas = torch.tensor([1.0, 0.6, 0.2, 0.3])
        noise = torch.randn_like(clean[None])
        window, target = training_pair(model, bank, clean, (7, 12, 17, 22), sigmas, noise, active_only=True)
        case = (window, target, torch.randn(1, 5, 64), torch.ones(1, 5, dtype=torch.long))
        velocity = predict(model, case)

        # CPU FP32 reference from the frozen Stage 1 implementation at 063b8c0.
        self.assertAlmostEqual(joint_loss(window, velocity, target).item(), 2.3356268405914307, delta=2e-6)
        self.assertAlmostEqual(velocity.sum().item(), -3.4132347106933594, delta=2e-5)
        self.assertEqual(len(adapter_weights(model.transformer)), 32)
        assert model.transformer is not None
        self.assertFalse(hasattr(model.transformer.get_base_model(), "hicod_oaca"))
        generated = window.generation_mask
        levels = sigmas.view(1, 1, 4, 1, 1)
        mixed = model.patchify((1 - levels) * clean[None] + levels * noise)
        torch.testing.assert_close(window.tokens[generated], mixed[generated], rtol=0, atol=0)
        torch.testing.assert_close(target[generated], model.patchify(noise - clean[None])[generated])
        self.assertEqual(velocity[~generated].count_nonzero(), 0)
        updated = step_active(model, window, velocity, torch.tensor([0.9, 0.5, 0.2, 0.1]))
        torch.testing.assert_close(updated[0, :, :, :3, 1:3], bank.latent, atol=0, rtol=0)
        # The third Active is waiting while the other three advance.
        torch.testing.assert_close(model.patchify(updated)[:, 32:48], window.tokens[:, 32:48], atol=0, rtol=0)

    @torch.no_grad()
    def test_rope_and_joint_velocity_depend_only_on_active_rank(self):
        model = make_model()
        bank = ObservationMemoryBank(torch.randn(8, 3, 2, 2), 17, 24, (3, 4), (0, 1, 2, 3))
        clean = torch.randn(8, 3, 3, 4)
        noise = torch.randn_like(clean[None])
        text, mask = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)
        expected = torch.tensor([[0, 1], [1, 9], [9, 17]], dtype=torch.float32) / 24
        outputs = []
        for ids in ((0, 1, 2), (24, 32, 40), (20, 24, 32)):
            window, target = training_pair(
                model, bank, clean, ids, torch.tensor([1.0, 0.6, 0.3]), noise, active_only=True
            )
            torch.testing.assert_close(window.positions[0, 0].view(3, 12, 2), expected[:, None].expand(3, 12, 2))
            flags = window.keyframes_mask.view(3, -1)
            self.assertTrue(flags[0].all() and not flags[1:].any())
            outputs.append(predict(model, (window, target, text, mask)))
        for result in outputs[1:]:
            torch.testing.assert_close(result, outputs[0], rtol=0, atol=0)
