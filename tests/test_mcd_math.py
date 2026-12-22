"""Independent FP64 direction, reduction, eligibility and backward checks."""

import math
import unittest
from types import SimpleNamespace

import torch

from training.losses.common import active_validity, memory_token_mask
from training.losses.mcd import memory_correction_loss

TAU = 0.01


def reference(full, center, target, owners, batch, slots, tau, scale):
    """Scalar arithmetic, explicit membership, no tensor reduction or autograd."""
    predicted, teacher, labels = (x.detach().tolist() for x in (full, center, target))
    gradients = [[0.0] * full.size(1) for _ in owners]
    loss = 0.0
    for sample in range(batch):
        groups = {}
        for i, slot in enumerate(owners):
            if slot // slots == sample:
                groups.setdefault(slot, []).append(i)
        for rows in groups.values():
            count = len(rows) * full.size(1)
            residual = [labels[i][j] - teacher[i][j] for i in rows for j in range(full.size(1))]
            correction = [predicted[i][j] - teacher[i][j] for i in rows for j in range(full.size(1))]
            dot = math.fsum(r * d for r, d in zip(residual, correction, strict=True)) / count
            a = math.sqrt(math.fsum(d**2 for d in correction) / count + tau**2)
            weight = 1 / (batch * len(groups))
            loss -= weight * dot / (scale * a)
            for k, (r, d) in enumerate(zip(residual, correction, strict=True)):
                gradients[rows[k // full.size(1)]][k % full.size(1)] = (
                    -weight * (r - dot * d / a**2) / (count * scale * a)
                )
    return loss, full.new_tensor(gradients).reshape_as(full)


class MCDMathTest(unittest.TestCase):
    def test_directions_zero_optimum_antiparallel_orthogonal_no_residual_and_overshoot(
        self,
    ):
        # Cases A–G. (1,-1) has unit RMS, so the optimum has a known residual gradient.
        for name, d, r in (
            ("zero", (0, 0), (1, -1)),
            ("exact", (1, -1), (1, -1)),
            ("wrong", (-1, 1), (1, -1)),
            ("orthogonal", (1, 1), (1, -1)),
            ("no_residual", (1, -1), (0, 0)),
            ("both_zero", (0, 0), (0, 0)),
            ("double", (2, -2), (1, -1)),
            ("overshoot", (3, -3), (1, -1)),
            *((f"tiny_{v}", (v, -v), (1, -1)) for v in (1e-12, 1e-8, 1e-6)),
        ):
            with self.subTest(case=name):
                full = torch.tensor([d], dtype=torch.float64, requires_grad=True)
                center = torch.zeros_like(full, requires_grad=True)
                target = torch.tensor([r], dtype=torch.float64, requires_grad=True)
                result = memory_correction_loss(
                    full,
                    center,
                    target,
                    torch.tensor([0]),
                    owners_per_sample=1,
                    tau=TAU,
                    residual_scale=1.0,
                )
                g, cg, tg = torch.autograd.grad(result.loss, (full, center, target), allow_unused=True)
                expected, derivative = reference(full, center, target, [0], 1, 1, TAU, 1)
                self.assertAlmostEqual(result.loss.item(), expected, places=13)
                torch.testing.assert_close(g, derivative, rtol=1e-10, atol=1e-14)
                self.assertIsNone(cg)
                self.assertIsNone(tg)
                self.assertTrue(torch.isfinite(g).all())
                stats = result.stats
                self.assertAlmostEqual(stats["center_minus_full"], stats["correction_gain"], places=13)
                fm_grad = 2 * (full - target) / full.numel()
                if name == "zero":
                    self.assertEqual(result.loss, 0)
                    weights = (0.001, 0.002, 0.005, 0.01, 0.02)
                    for weight, fraction in zip(weights, (0.05, 0.1, 0.25, 0.5, 1), strict=True):
                        self.assertAlmostEqual(float(weight * g.norm() / fm_grad.detach().norm()), fraction)
                elif name == "exact":
                    self.assertEqual(stats["full_fm"], 0)
                    self.assertAlmostEqual(g.norm().item(), TAU**2 / (math.sqrt(2) * (1 + TAU**2) ** 1.5))
                elif name == "wrong":
                    self.assertGreater(result.loss, 0)
                elif name == "orthogonal":
                    self.assertEqual(result.loss, 0)
                    self.assertGreater((-g * target.detach()).sum(), 0)
                elif name in ("no_residual", "both_zero"):
                    self.assertEqual(result.loss, 0)
                    self.assertEqual(g.count_nonzero(), 0)
                elif name in ("double", "overshoot"):
                    self.assertLess(result.loss, 0)
                    self.assertLess((fm_grad * g).sum(), 0)
                    self.assertLessEqual(stats["center_minus_full"], 0)
                undefined = name in ("zero", "both_zero", "no_residual")
                self.assertEqual(stats["correction_cosine"] is None, undefined)
                self.assertEqual(stats["correction_cosine_count"], int(not undefined))

    def test_variable_owner_sizes_samples_empty_slots_and_gradcheck(self):
        # Cases H and J. Owners 4 and 6 belong to sample 1. Sample 2 is empty.
        # Rows are deliberately interleaved. Per-token averaging gives a different objective.
        owners = torch.tensor([0, 4, 2, 0, 6, 6, 0, 0, 6])
        gen = torch.Generator().manual_seed(946)
        full, center, target = (torch.randn(9, 3, dtype=torch.float64, generator=gen) for _ in range(3))
        full.requires_grad_()
        kwargs = {
            "owners_per_sample": 4,
            "batch_size": 3,
            "tau": 0.07,
            "residual_scale": 1.7,
        }
        result = memory_correction_loss(full, center, target, owners, **kwargs)
        expected, derivative = reference(full, center, target, owners.tolist(), 3, 4, 0.07, 1.7)
        self.assertAlmostEqual(result.loss.item(), expected, places=13)
        torch.testing.assert_close(
            torch.autograd.grad(result.loss, full)[0],
            derivative,
            rtol=1e-12,
            atol=1e-13,
        )
        stats = result.stats
        self.assertEqual(stats["valid_memory_tokens"], 9)
        self.assertEqual(stats["valid_memory_actives"], 4)
        self.assertEqual(stats["correction_cosine_count"], 4)
        self.assertAlmostEqual(stats["center_minus_full"], stats["correction_gain"], places=13)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x: memory_correction_loss(x, center, target, owners, **kwargs).loss,
                full,
            )
        )
        # Each channel/token can be repeated without changing the scale or owner weights.
        for repeated in ("rows", "channels"):
            axis = int(repeated == "channels")
            new = [v.repeat_interleave(2, dim=axis) for v in (full, center, target)]
            o = owners.repeat_interleave(2) if repeated == "rows" else owners
            doubled = memory_correction_loss(*new, o, **kwargs)
            torch.testing.assert_close(doubled.loss, result.loss, rtol=0, atol=1e-15)

    def test_mask_sigma_moving_owner_and_padding_are_removed_before_arithmetic(self):
        # Case I. Includes sentinel NaNs in every excluded region and outside the Active canvas.
        ids = (2, 5, 9, 17, 24)
        window = SimpleNamespace(
            active_ranges={k: (2 * i, 2 * i + 2) for i, k in enumerate(ids)},
            active_count=10,
            generation_mask=torch.tensor([[True, False, True, True, True, True, True, True, False, True, True]]),
            sigmas=torch.tensor([1.0, 0.0, 0.5, 0.2, 0.8]),
            observation_context=SimpleNamespace(references={2: (1,), 5: (4,), 9: (8,), 17: (), 24: (23,)}),
        )
        _, valid = active_validity(window, torch.tensor([True, True, False, True, True]))
        mask = memory_token_mask(window, valid)
        selected = mask.flatten().nonzero(as_tuple=True)[0]
        self.assertEqual(selected.tolist(), [0, 9])
        full = torch.full((11, 2), torch.nan)
        full[selected] = torch.tensor([[1.0, 2.0], [2.0, -1.0]])
        full.requires_grad_()
        center = torch.full_like(full, torch.nan)
        center[selected] = 0.0
        target = torch.full_like(full, torch.nan)
        target[selected] = 0.75
        result = memory_correction_loss(
            full[selected],
            center[selected],
            target[selected],
            selected // 2,
            owners_per_sample=len(ids),
            tau=TAU,
            residual_scale=1.0,
        )
        grad = torch.autograd.grad(result.loss, full)[0]
        self.assertTrue(torch.isfinite(result.loss))
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual(grad.ne(0).any(1).nonzero(as_tuple=True)[0].tolist(), selected.tolist())

    def test_precision_promoted_before_subtraction_and_empty_sample(self):
        # Adding one to a large magnitude such as 256 is lost in BF16 arithmetic.
        full = torch.tensor([[1.0, -1.0]], dtype=torch.bfloat16, requires_grad=True)
        center = torch.full_like(full, -256.0)
        target = torch.tensor([[4.0, 8.0]], dtype=torch.bfloat16)
        kwargs = {"owners_per_sample": 1, "tau": TAU, "residual_scale": 1.0}
        result = memory_correction_loss(full, center, target, torch.tensor([0]), **kwargs)
        f32 = memory_correction_loss(full.float(), center.float(), target.float(), torch.tensor([0]), **kwargs)
        self.assertEqual(result.loss.dtype, torch.float32)
        torch.testing.assert_close(result.loss, f32.loss, rtol=0, atol=0)
        expected_energy = (full.float() - center.float()).square().mean().item()
        self.assertEqual(result.stats["correction_energy"], expected_energy)
        self.assertNotEqual((full - center).float().square().mean().item(), expected_energy)
        empty = memory_correction_loss(full[:0], center[:0], target[:0], torch.empty(0, dtype=torch.long), **kwargs)
        self.assertEqual(empty.loss, 0)
        self.assertEqual(torch.autograd.grad(empty.loss, full)[0].count_nonzero(), 0)
        self.assertIsNone(empty.stats["full_fm"])
        self.assertEqual(empty.stats["valid_memory_actives"], 0)


if __name__ == "__main__":
    unittest.main()
