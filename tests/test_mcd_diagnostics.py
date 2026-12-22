"""Compare the five-weight sweep to explicit gradients and the native L2 clip."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hicod.oaca import install_oaca, parameter_groups
from tests.fixtures import make_model, oaca_config
from tests.test_mrs import _example
from training.losses.diagnostics import MCD_WEIGHTS, diagnose_mcd_gradients
from training.stage2 import runner
from training.stage2.optimization import PHASE_CONTEXT, PHASE_JOINT, configure_phase
from training.stage2.validation import predict_loss


def _setup(phase, *, opened=False):
    model = make_model(blocks=3)
    base = model.transformer.get_base_model()
    cfg = oaca_config("qkv", reference_policy="next_active")
    oaca = install_oaca(base, cfg)
    if opened:
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(229)
            for block in oaca.blocks:
                block.gate.fill_(0.4)
                block.key.weight.normal_(std=0.1)
                for branch in block.context.values():
                    branch.B.weight.normal_(std=0.05)
    groups = parameter_groups(base)
    configure_phase(groups, phase)
    model.train()
    return model, base, cfg, groups


def _native_probe(phase, *, opened, seed):
    model, base, cfg, groups = _setup(phase, opened=opened)
    base._enable_gradient_checkpointing = True
    torch.manual_seed(seed)
    example = _example(model, ids=(0, 2, 4), policy="next_active", active_gap=2)
    result, _ = predict_loss(
        model,
        example,
        {
            "hierarchical": {"prompt_sigma": 0.5},
            "oaca": cfg,
            "loss": {"type": "masked_flow_matching", "mode": "fm_mcd", "mcd_weight": 0.005},
        },
        profile=False,
    )
    report = diagnose_mcd_gradients(result.fm, result.mcd, base, groups, max_norm=1.0)
    return result.stats, report


def _clipped(values, max_norm):
    parameters = [torch.nn.Parameter(torch.zeros_like(value)) for value in values]
    for parameter, value in zip(parameters, values, strict=True):
        parameter.grad = value.clone()
    torch.nn.utils.clip_grad_norm_(parameters, max_norm)
    return torch.stack([parameter.grad for parameter in parameters])


class MCDDiagnosticsTest(unittest.TestCase):
    def test_streamed_sweep_matches_direct_gradients_and_pytorch_clip(self):
        _, base, _, groups = _setup(PHASE_JOINT)
        a, b, _ = base.hicod_oaca.blocks
        parameters = [a.gate, a.context["v"].B.weight, b.key.weight, groups["cooperative"][0], a.context["q"].A.weight]
        leaves = torch.stack([p.reshape(-1)[0] for p in parameters])
        f = torch.tensor([1.0, 3.0, -1.5, 2.0, 0.0])
        unmasked = torch.tensor([-70.0, 23.0, 7.0, 111.0, 0.0])
        m = unmasked.clone()
        m[3] = 0  # The real derivative exists on Cooperative, but the route excludes it.
        cases = {
            "all": [0, 1, 2, 3, 4],
            "oaca": [0, 1, 2, 4],
            "block/0/memory_value": [0, 1],
            "cooperative": [3],
            "block/1/joint_memory_k": [2],
            "context_q": [4],
        }
        for max_norm in (1.0, 100.0):
            with self.subTest(max_norm=max_norm), patch("torch.autograd.backward", wraps=torch.autograd.backward) as bw:
                report = diagnose_mcd_gradients(
                    (leaves * f).sum(), (leaves * unmasked).sum(), base, groups, max_norm=max_norm
                )
                self.assertEqual(bw.call_count, 2)
                self.assertEqual(report["weights"], list(MCD_WEIGHTS))
                self.assertTrue(all(p.grad is None for params in groups.values() for p in params))
                self.assertEqual(report["groups"]["context_q"]["mcd_connected"], 1)
                self.assertEqual(report["groups"]["context_q"]["mcd_zero"], 1)
                self.assertEqual(report["groups"]["cooperative"]["mcd_routed"], 0)
                f_clip = _clipped(f, max_norm)
                for weight in MCD_WEIGHTS:
                    combined = f + weight * m
                    combined_clip = _clipped(combined, max_norm)
                    for group, selected in cases.items():
                        row = report["groups"][group]["weights"][str(weight)]
                        self.assertAlmostEqual(row["combined_norm"], combined[selected].norm().item(), places=5)
                        self.assertAlmostEqual(
                            row["combined_clipped_norm"], combined_clip[selected].norm().item(), places=5
                        )
                        self.assertAlmostEqual(row["fm_only_clipped_norm"], f_clip[selected].norm().item(), places=5)
                        delta = (combined_clip - f_clip)[selected].norm().item()
                        self.assertAlmostEqual(row["clipped_change_from_fm_only_norm"], delta, places=5)
                        if f[selected].norm().item() and combined[selected].norm().item():
                            direction = torch.nn.functional.cosine_similarity(
                                f[selected].double(), combined[selected].double(), dim=0
                            )
                            self.assertAlmostEqual(row["combined_fm_cosine"], direction.item(), places=6)
                            self.assertAlmostEqual(
                                row["combined_fm_angle_degrees"],
                                math.degrees(math.acos(direction.clamp(-1, 1).item())),
                                places=4,
                            )
                        else:
                            self.assertIsNone(row["weighted_mcd_over_fm"])
                            self.assertIsNone(row["combined_fm_angle_degrees"])
                # Build a fresh graph for the second independent dry run.
                leaves = torch.stack([p.reshape(-1)[0] for p in parameters])

    def test_native_probe_initial_zero_and_open_gradients_are_distinguished(self):
        _, closed = _native_probe(PHASE_CONTEXT, opened=False, seed=42)
        residual = closed["groups"]["oaca"]
        self.assertAlmostEqual(residual["weights"]["0.005"]["weighted_mcd_over_fm"], 0.25, places=5)
        self.assertGreater(closed["groups"]["cooperative"]["frozen_tensors"], 0)
        self.assertGreater(closed["groups"]["joint_memory_q"]["mcd_connected"], 0)
        self.assertEqual(
            closed["groups"]["joint_memory_q"]["mcd_connected"], closed["groups"]["joint_memory_q"]["mcd_zero"]
        )
        _, opened = _native_probe(PHASE_JOINT, opened=True, seed=42)
        for block in (0, 1, 2):
            for name in (
                "context_q",
                "context_k",
                "context_v",
                "joint_memory_q",
                "joint_memory_k",
                "memory_value",
                "gate",
            ):
                self.assertGreater(opened["groups"][f"block/{block}/{name}"]["mcd_norm"], 0.0)
        self.assertEqual(opened["groups"]["cooperative"]["mcd_norm"], 0.0)
        self.assertGreater(opened["groups"]["cooperative"]["fm_norm"], 0.0)

    def test_refuses_pending_accumulation_without_overwriting_it(self):
        _, base, _, groups = _setup(PHASE_JOINT)
        parameter = groups["gate"][0]
        parameter.grad = torch.ones_like(parameter)
        with self.assertRaisesRegex(ValueError, "pending gradient"):
            diagnose_mcd_gradients(parameter.square(), parameter.sin(), base, groups, max_norm=1.0)
        self.assertEqual(parameter.grad.item(), 1.0)

    def test_dry_run_emits_native_measurements_or_explicit_skip(self):
        model, _, oaca, groups = _setup(PHASE_JOINT, opened=True)
        cfg = {
            "max_grad_norm": 1.0,
            "hierarchical": {"prompt_sigma": 0.5},
            "oaca": oaca,
            "loss": {"type": "masked_flow_matching", "mode": "fm_mcd"},
        }
        cases = (
            ((0, 2, 4), (0.4, 1.0, 0.2), 2),
            ((0, 2, 4), (0.0, 0.0, 0.0), 0),
            ((0,), (0.4,), 0),
        )
        for ids, sigmas, expected_passes in cases:
            example = _example(model, ids, sigmas, (True,) * len(ids), policy="next_active", active_gap=2)
            draw = SimpleNamespace(id="fixture"), example.plan
            with (
                patch.object(runner, "read_draw"),
                patch.object(runner, "prepare", return_value=example),
                patch.object(runner, "record_event") as event,
            ):
                self.assertEqual(
                    runner._diagnose_mcd_draw(model, groups, cfg, draw, None, PHASE_JOINT), bool(expected_passes)
                )
            row = event.call_args.kwargs
            self.assertEqual(
                (row["event"], row["reverse_passes"], row["optimizer_steps"]),
                ("mcd_gradient_diagnostic", expected_passes, 0),
            )
            self.assertTrue(all(p.grad is None for params in groups.values() for p in params))
            if expected_passes:
                self.assertEqual(row["weights"], list(MCD_WEIGHTS))
