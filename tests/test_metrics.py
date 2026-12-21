"""Telemetry contracts for the shared-backbone Stage 2 architecture."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from torch import nn

from training import monitor
from training.metrics import _probe_group, _probes, update_metrics
from training.render import _summary


class _Pair(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.A = nn.Linear(2, 2, bias=False)
        self.B = nn.Linear(2, 2, bias=False)


class _Target(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lora_B = nn.ModuleDict({"default": nn.Linear(2, 2, bias=False)})


class _Stage2Model(nn.Module):
    device = torch.device("cpu")

    def __init__(self) -> None:
        super().__init__()
        self.stage2_spec = {"architecture": "hicod_oaca_shared"}
        self.attn1 = nn.Module()
        self.attn1.to_q = _Target()
        self.hicod_oaca = nn.Module()
        block = nn.Module()
        block.context = nn.ModuleDict({"to_q": _Pair(), "to_v": _Pair()})
        block.gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
        block.query = nn.Linear(2, 2, bias=False)
        block.key = nn.Linear(2, 2, bias=False)
        self.hicod_oaca.blocks = nn.ModuleList([block])


class MetricsTest(unittest.TestCase):
    def test_probe_groups_match_the_new_optimizer_roles(self) -> None:
        self.assertEqual(_probe_group("base.hicod_oaca.blocks.0.context.to_q.B.weight", stage2=True), "context")
        self.assertEqual(_probe_group("base.hicod_oaca.blocks.0.gate", stage2=True), "gate")
        self.assertEqual(_probe_group("base.hicod_oaca.blocks.0.key.weight", stage2=True), "score")
        self.assertEqual(_probe_group("base.attn1.to_q.lora_B.default.weight", stage2=True), "cooperative")
        self.assertEqual(_probe_group("base.attn1.to_q.lora_B.default.weight"), "lora")

    def test_update_measurement_is_bounded_and_allows_an_unused_group(self) -> None:
        model = _Stage2Model()
        probes = _probes(model)
        groups = {_probe_group(name, stage2=True) for name in probes}
        self.assertEqual(groups, {"cooperative", "context", "gate", "score"})
        self.assertEqual(sum(".context." in name for name in probes), 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        with update_metrics(optimizer, model, True) as result:
            used = [parameter for name, parameter in model.named_parameters() if not name.endswith(".gate")]
            sum(parameter.sum() for parameter in used).backward()
            optimizer.step()
        self.assertNotIn("gate", result["parameter_delta_groups"])
        self.assertEqual(result["parameter_delta_groups"]["context"]["probes"], 2)
        self.assertEqual(result["parameter_delta_groups"]["cooperative"]["changed"], 1)
        self.assertEqual(result["parameter_delta_groups"]["score"]["changed"], 1)

    def test_render_summary_uses_generated_pixels_only_and_reports_psnr(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            rows = [
                {"generated_rgb_mse": 0.25, "generated_pixels_per_frame": 1, "frames": 1},
                {"generated_rgb_mse": 0.01, "generated_pixels_per_frame": 3, "frames": 3},
            ]
            report = _summary(Path(temporary), {}, 0, "stop", rows, [], 0.0, None, None)
        expected_mse = (0.25 + 9 * 0.01) / 10
        self.assertAlmostEqual(report["generated_rgb_mse"], expected_mse)
        self.assertAlmostEqual(report["generated_rgb_psnr"], -10 * math.log10(expected_mse))
        self.assertEqual(report["generated_rgb_values"], 30)
        self.assertAlmostEqual(report["mean_generated_rgb_mse"], 0.13)

    def test_monitor_exposes_new_groups_phase_signals_and_render_psnr(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "outputs/v3/stage2/v_only"
            run.mkdir(parents=True)
            config = {
                "stage": "stage2",
                "epochs": 1,
                "batch_size": 1,
                "gradient_accumulation_steps": 1,
                "validate_every_epochs": 1,
                "save_every_samples": 100,
                "render_validation": True,
                "oaca": {"mode": "v_only"},
            }
            (run / "config.yaml").write_text(yaml.safe_dump(config))
            records = [
                {"event": "setup", "config": config, "samples_per_epoch": 2},
                {
                    "event": "train",
                    "step": 1,
                    "completed_samples": 1,
                    "effective_batch": 1,
                    "consumed_draws": 1,
                    "phase": "context_warmup",
                    "updated": True,
                    "lr": [1e-4, 1e-4, 1e-4],
                    "next_lr": [9e-5, 9e-5, 9e-5],
                    "group_grad_norms": {"context": 0.2, "gate": 0.3, "score": 0.4},
                    "parameter_delta_groups": {"gate": {"probes": 1, "changed": 1, "norm": 0.01}},
                    "samples": [{"oaca_signals": {"delta_v_ratio": 0.1}, "losses": {"loss_fm": 2.0}}],
                },
                {
                    "event": "render",
                    "epoch": 1,
                    "samples": [{"generated_rgb_psnr": 27.5}],
                    "seconds": 1.0,
                },
            ]
            (run / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
            with patch.object(monitor, "ROOT", root):
                report = monitor._stage_summary(run, "stage2")
        self.assertEqual(set(report["gradients"]), {"cooperative", "context", "gate", "score"})
        self.assertEqual(report["gradients"]["context"]["latest"], 0.2)
        self.assertEqual(report["oaca"]["phase"], "context_warmup")
        self.assertEqual(report["oaca"]["observed_group_updates"]["context"], 1)
        self.assertEqual(report["oaca"]["observed_group_updates"]["cooperative"], 0)
        self.assertEqual(report["learning_rate"], [1e-4, 1e-4, 1e-4])
        self.assertEqual(report["next_learning_rate"], [9e-5, 9e-5, 9e-5])
        self.assertEqual(report["oaca"]["latest_signals"], {"delta_v_ratio": 0.1})
        self.assertEqual(report["renders"]["generated_rgb_psnr"]["latest"], 27.5)


if __name__ == "__main__":
    unittest.main()
