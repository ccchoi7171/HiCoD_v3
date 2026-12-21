"""OACA inference selection and token-budget contracts."""

from __future__ import annotations

import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

from hicod.memory import ObservationMemoryBank
from hicod.oaca import install_oaca
from inference import hierarchical
from inference.budget import token_budget
from inference.hierarchical import JointConfig
from inference.pipeline import resolve_joint
from models.ltx import project_path


class OACAInferenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = yaml.safe_load(project_path("configs/inference.yaml").read_text())
        self.config["pipeline"] = "hierarchical"
        self.joint = JointConfig(**self.config["hierarchical"])
        self.spec = {
            "architecture": "hicod_oaca",
            "version": 1,
            "hierarchical": asdict(self.joint),
            "oaca": {"mode": "qkv"},
        }
        self.legacy = {
            "version": 3,
            "hierarchical": {
                key: value
                for key, value in asdict(self.joint).items()
                if key not in ("schedule_version", "waiting_step")
            },
        }

    def test_stage1_and_oaca_use_the_equal_cycle_schedule(self) -> None:
        self.assertEqual(resolve_joint(self.config, None), self.joint)
        self.assertEqual(resolve_joint(self.config, self.spec), self.joint)
        changed = {
            **self.config,
            "waiting_override": 27,
            "hierarchical": {**self.config["hierarchical"], "insertion_interval": 0},
        }
        self.assertEqual(
            resolve_joint(changed, self.spec),
            replace(self.joint, insertion_interval=0, waiting_step=27),
        )

    def test_removed_memory_cli_cannot_be_abbreviated(self) -> None:
        for option in ("--memory-policy", "--memory-po"):
            result = subprocess.run(
                [sys.executable, "infer.py", option, "off"],
                cwd=project_path("."),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("unrecognized arguments", result.stderr)

    def test_saved_mode_is_restored_and_explicit_mismatch_fails(self) -> None:
        self.assertEqual(resolve_joint(self.config, self.spec), self.joint)
        self.assertEqual(resolve_joint({**self.config, "oaca_mode": "qkv"}, self.spec), self.joint)
        with self.assertRaisesRegex(ValueError, "does not match"):
            resolve_joint({**self.config, "oaca_mode": "v_only"}, self.spec)
        for key, value in (
            ("oaca_mode", "v_only"),
            ("oaca", {"mode": "v_only"}),
            ("disable_oaca", True),
            ("oaca_cache", False),
            ("stage1_adapter", "outputs/moved.safetensors"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "OACA"):
                resolve_joint({**self.config, key: value}, None)
        for changed in (
            {**self.config, "memory_policy": "off"},
            {**self.config, "hierarchical": {**self.config["hierarchical"], "memory_compression": "v2"}},
        ):
            with self.assertRaisesRegex(ValueError, "Removed V2"):
                resolve_joint(changed, self.spec)

    def test_explicit_yaml_architecture_must_match_the_checkpoint(self) -> None:
        self.spec["oaca"]["encoder_dim"] = 256
        self.assertEqual(resolve_joint({**self.config, "oaca": {"encoder_dim": 256}}, self.spec), self.joint)
        for requested in ({"mode": "v_only"}, {"encoder_dim": 128}, {"unknown": 1}, "qkv"):
            with self.subTest(requested=requested), self.assertRaisesRegex(ValueError, "OACA"):
                resolve_joint({**self.config, "oaca": requested, "oaca_mode": "qkv"}, self.spec)

    def test_legacy_v1_remains_separate(self) -> None:
        legacy = resolve_joint(self.config, self.legacy)
        self.assertEqual(legacy.schedule_version, "legacy")
        self.assertEqual(legacy.insertion_interval, self.legacy["hierarchical"]["insertion_interval"])
        with self.assertRaisesRegex(ValueError, "Waiting"):
            resolve_joint({**self.config, "waiting_override": 22}, self.legacy)
        with self.assertRaisesRegex(ValueError, "hierarchical"):
            resolve_joint({**self.config, "pipeline": "baseline"}, self.spec)

    def test_budget_counts_context_readout_without_sequence_expansion(self) -> None:
        result = token_budget(self.joint)
        self.assertEqual((result["padded_frames"], result["latents"]), (2881, 361))
        self.assertEqual((result["canvas_tokens"], result["observation_tokens"]), (576, 324))
        self.assertEqual(result["forwards"], 2280)
        rows = result["depths"]
        self.assertEqual([row["windows"] for row in rows], [1, 2, 4, 8, 15, 30])
        self.assertTrue(
            all(row["peak_window"]["joint_pairs"] == row["peak_window"]["active"] ** 2 for row in rows)
        )
        self.assertGreater(sum(row["context_tokens"] for row in rows[:-1]), 0)
        self.assertEqual(rows[-1]["context_tokens"], 0)

    def test_short_input_and_zero_interval_bypass_empty_context(self) -> None:
        for frames, interval, calls in ((121, 8, 30), (129, 0, 60)):
            budget = token_budget(replace(self.joint, insertion_interval=interval), frames=frames, prompts=1)
            self.assertEqual(budget["forwards"], calls)
            self.assertTrue(all(row["context_tokens"] == 0 or row["steps"] == 0 for row in budget["depths"]))

    def test_hierarchy_rebuilds_context_and_uses_one_bounded_cache(self) -> None:
        from tests.test_utility_ltx import _model

        model, _ = _model()
        model.stage2_spec = {"architecture": "hicod_oaca", "version": 1}
        bank = ObservationMemoryBank(torch.randn(8, 18, 2, 2), 137, 24, (3, 4), (0, 1, 2, 3))
        text = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)
        guider = SimpleNamespace(do_unconditional_generation=lambda: False, calculate=lambda value, *args: value)
        config = JointConfig(4, 4, 0, 1, 2, "linear", "linear_velocity", 0.5)
        windows, caches = [], []

        def predict(_model, window, *_args, **kwargs):
            windows.append(window)
            caches.append(kwargs["oaca_cache"])
            return torch.zeros_like(window.tokens[:, : window.active_count])

        with patch.object(hierarchical, "predict_joint", predict), redirect_stdout(StringIO()):
            hierarchical._denoise_common(
                model,
                bank,
                *text,
                guider,
                torch.Generator().manual_seed(5),
                config,
                v2=False,
            )
        conditioned = [window for window in windows if window.observation_context is not None]
        self.assertTrue(conditioned)
        self.assertTrue(all(window.memory is None for window in windows))
        self.assertTrue(all(cache is caches[0] and cache is not None for cache in caches))
        self.assertTrue(
            all(
                owner not in references
                for window in conditioned
                for owner, references in window.observation_context.references.items()
            )
        )
        windows.clear()
        caches.clear()
        with patch.object(hierarchical, "predict_joint", predict), redirect_stdout(StringIO()):
            hierarchical._denoise_common(
                model,
                bank,
                *text,
                guider,
                torch.Generator().manual_seed(5),
                config,
                v2=False,
                disable_oaca=True,
            )
        self.assertTrue(all(window.observation_context is None for window in windows))
        self.assertTrue(all(cache is None for cache in caches))

    def test_both_modes_run_hierarchy_and_cache_is_exact(self) -> None:
        from tests.test_utility_ltx import _model

        bank = ObservationMemoryBank(torch.randn(8, 18, 2, 2), 137, 24, (3, 4), (0, 1, 2, 3))
        text = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)
        guider = SimpleNamespace(do_unconditional_generation=lambda: False, calculate=lambda value, *args: value)
        config = JointConfig(4, 4, 0, 1, 2, "linear", "linear_velocity", 0.5)
        oaca = {
            "encoder_dim": 8,
            "encoder_heads": 2,
            "encoder_layers": 1,
            "spatial_window": [2, 2],
            "readout_dim": 8,
            "context_head_dim": 4,
        }

        for mode in ("v_only", "qkv"):
            model, _ = _model()
            module = install_oaca(model.transformer.get_base_model(), {**oaca, "mode": mode})
            with torch.no_grad():
                for block in module.blocks:
                    block.value.weight.normal_(std=0.03)
                    if mode == "qkv":
                        block.key.weight.normal_(std=0.03)
            model.stage2_spec = {"architecture": "hicod_oaca", "version": 1}
            model.eval()

            def run(*, cache: bool, disabled: bool = False, _model=model):
                stats = {}
                with redirect_stdout(StringIO()):
                    output = hierarchical._denoise_common(
                        _model,
                        bank,
                        *text,
                        guider,
                        torch.Generator().manual_seed(19),
                        config,
                        v2=False,
                        disable_oaca=disabled,
                        use_oaca_cache=cache,
                        stats=stats,
                    )
                return output, stats

            cached, cached_stats = run(cache=True)
            uncached, uncached_stats = run(cache=False)
            native, native_stats = run(cache=False, disabled=True)
            torch.testing.assert_close(cached, uncached, rtol=0, atol=0)
            self.assertFalse(torch.allclose(cached, native, rtol=0, atol=3e-7))
            self.assertTrue(cached_stats["oaca_cache_enabled"])
            self.assertFalse(uncached_stats["oaca_cache_enabled"])
            self.assertGreater(cached_stats["oaca_windows"], 0)
            self.assertGreater(cached_stats["oaca_bypass_windows"], 0)
            self.assertEqual(native_stats["oaca_windows"], 0)
            self.assertIsNotNone(cached_stats["oaca_first"])
            values = next(iter(cached_stats["oaca_first"].values()))
            self.assertIn("delta_v_rms", values)
            self.assertEqual("context_score_rms" in values, mode == "qkv")


if __name__ == "__main__":
    unittest.main()
