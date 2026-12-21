"""CPU tests for LoRA and Stage 2 optimizer-update telemetry."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from training.metrics import _probe_group, _probes, update_metrics


class _Leaf(nn.Module):
    def __init__(self, name: str) -> None:
        super().__init__()
        if name == "raw":
            self.raw = nn.Parameter(torch.ones(()))
        else:
            setattr(self, name, nn.Linear(2, 2, bias=False))


class _Model(nn.Module):
    device = torch.device("cpu")

    def __init__(self) -> None:
        super().__init__()
        self.hicod_oaca = nn.Module()
        self.hicod_oaca.encoder = _Leaf("input")
        block = nn.Module()
        block.key = nn.Linear(2, 2, bias=False)
        block.value = nn.Linear(2, 2, bias=False)
        block.readout = nn.Module()
        block.readout.out = nn.Linear(2, 2, bias=False)
        self.hicod_oaca.blocks = nn.ModuleList([block])


class MetricsTest(unittest.TestCase):
    def test_probe_group_keeps_v1_utility_and_oaca_distinct(self) -> None:
        self.assertEqual(_probe_group("base.hicod_utilities.0.output.weight"), "utility")
        self.assertEqual(_probe_group("base.hicod_oaca.blocks.0.key.weight"), "oaca")
        self.assertEqual(_probe_group("base.attn1.to_q.lora_B.default.weight"), "lora")

    def test_oaca_optimizer_update_is_measured_by_group(self) -> None:
        model = _Model()
        probes = _probes(model)
        self.assertEqual(len(probes), 4)
        optimizer = torch.optim.SGD([{"name": "oaca", "params": list(model.parameters()), "lr": 0.1}])
        with update_metrics(optimizer, model, True) as result:
            sum(parameter.sum() for parameter in model.parameters()).backward()
            optimizer.step()
        self.assertEqual(result["parameter_delta_groups"]["oaca"]["probes"], 4)
        self.assertEqual(result["parameter_delta_groups"]["oaca"]["changed"], 4)
        self.assertGreater(result["parameter_delta_groups"]["oaca"]["norm"], 0)


if __name__ == "__main__":
    unittest.main()
