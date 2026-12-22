"""Public CLI contracts that must stay side-effect free in verification modes."""

from __future__ import annotations

import argparse
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import yaml

import infer
import train
from inference.spatial import SpatialBlendingConfig


class CLITest(unittest.TestCase):
    def test_long_repeats_routes_to_each_stage_policy(self) -> None:
        captured: dict[str, Any] = {}

        def run(config, **flags):
            captured.update(config=config, flags=flags)

        for stage, repeats in (("stage1", 2), ("stage1", 6), ("stage2", 5)):
            with self.subTest(stage=stage, repeats=repeats):
                captured.clear()
                module: Any = types.ModuleType(f"training.{stage}.runner")
                module.run = run
                with (
                    patch.object(
                        sys,
                        "argv",
                        ["train.py", "--stage", stage, "--simulate", "1", "--long-repeats", str(repeats)],
                    ),
                    patch.dict(sys.modules, {f"training.{stage}.runner": module}),
                ):
                    train.main()
                if stage == "stage1":
                    self.assertEqual(captured["config"]["long_repeats"], repeats)
                else:
                    self.assertNotIn("long_repeats", captured["config"])
                    self.assertEqual(captured["config"]["sampling"]["long_repeats"], repeats)

    def test_stage2_rejects_removed_short_sampling_and_invalid_repeats(self) -> None:
        for option in (("--short-per-long", "0.1"), ("--long-repeats", "2"), ("--long-repeats", "6")):
            with (
                self.subTest(option=option),
                patch.object(sys, "argv", ["train.py", "--stage", "stage2", "--simulate", "1", *option]),
                self.assertRaises(SystemExit),
            ):
                train.main()

    def test_inference_rejects_removed_waiting_option(self):
        with (
            patch.object(sys, "argv", ["infer.py", "--waiting-step", "24"]),
            patch.object(argparse.ArgumentParser, "error", side_effect=ValueError) as error,
            self.assertRaises(ValueError),
        ):
            infer.main()
        self.assertIn("unrecognized arguments: --waiting-step", error.call_args.args[0])

    def test_spatial_blending_cli_overrides_only_enabled(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "input.mp4").touch()
        config = yaml.safe_load(Path("configs/inference.yaml").read_text())
        self.assertEqual(SpatialBlendingConfig(**config.pop("spatial_blending")), SpatialBlendingConfig())
        for enabled, flags, expected in (
            (None, [], True),
            (None, ["--no-spatial-blending"], False),
            (False, [], False),
            (False, ["--spatial-blending"], True),
            (True, ["--no-spatial-blending"], False),
        ):
            settings = dict(config)
            if enabled is not None:
                settings["spatial_blending"] = {"enabled": enabled, "overlap_width": 20}
            (root / "custom.yaml").write_text(yaml.safe_dump(settings))
            with (
                self.subTest(enabled=enabled, flags=flags),
                patch.object(sys, "argv", ["infer.py", "--config", "custom.yaml", "--input", "input.mp4", *flags]),
                patch.object(infer, "project_path", side_effect=root.joinpath),
                patch.object(infer, "run", return_value={}) as run,
                patch("builtins.print"),
            ):
                infer.main()
                resolved = SpatialBlendingConfig(**run.call_args.args[0].get("spatial_blending", {}))
                self.assertIs(resolved.enabled, expected)
                self.assertEqual(resolved.overlap_width, 32 if enabled is None else 20)

    def test_dry_run_requires_long_context_without_changing_validation(self) -> None:
        from training.stage2.config import checked_config
        from training.stage2.runner import _dry_run_probes
        from training.stage2.validation import cases_for

        sample = Mock(subset="longvideos", id="x")
        cfg = checked_config(yaml.safe_load(Path("configs/stage2.yaml").read_text()))
        with patch("training.stage2.validation.descriptor", return_value=("long/x", 17, "long")):
            probe = cases_for(sample, cfg)[0]
            self.assertTrue(probe.has_context)
            self.assertEqual(probe, cases_for(sample, cfg)[0])
            self.assertEqual(cases_for(sample, cfg, validation=True)[0].epoch, -1)
        with patch("training.stage2.validation.descriptor", return_value=("long/x", 16, "long")):
            with self.assertRaisesRegex(ValueError, "needs a Long sample"):
                _dry_run_probes([sample], cfg, selected=False)
            self.assertFalse(cases_for(sample, cfg, validation=True)[0].has_context)
        second = Mock(subset="longvideos", id="y")
        with patch(
            "training.stage2.validation.descriptor", side_effect=[("long/x", 16, "long"), ("long/y", 40, "long")]
        ):
            probes = _dry_run_probes([sample, second], cfg, selected=False)
            self.assertEqual(len(probes), 1)
            self.assertIs(probes[0][0], second)
            self.assertTrue(probes[0][1].has_context)

    def test_simulation_rejects_out_of_range_memory_depth(self):
        with (
            patch.object(
                sys, "argv", ["train.py", "--stage", "stage2", "--simulate", "1", "--memory-query-blocks", "49"]
            ),
            self.assertRaisesRegex(ValueError, "1..48"),
        ):
            train.main()

    def test_memory_query_block_parser(self) -> None:
        self.assertEqual(train.parse_memory_blocks("all"), "all")
        self.assertEqual(train.parse_memory_blocks("5"), 5)
        self.assertEqual(infer.parse_memory_blocks("all"), "all")
        self.assertEqual(infer.parse_memory_blocks("5"), 5)
        for value in ("0", "-1", "none"):
            with (
                self.subTest(value=value),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                train.parse_memory_blocks(value)
            with self.assertRaises(argparse.ArgumentTypeError):
                infer.parse_memory_blocks(value)

    def test_stage2_simulation_routes_mode_and_memory_override_without_training(
        self,
    ) -> None:
        captured: dict[str, Any] = {}

        def run(config, **flags):
            captured.update(config=config, flags=flags)

        arguments = [
            "train.py",
            "--stage",
            "stage2",
            "--simulate",
            "4",
            "--oaca-mode",
            "qkv",
            "--memory-query-blocks",
            "5",
        ]
        fake_runner: Any = types.ModuleType("training.stage2.runner")
        fake_runner.run = run
        with (
            patch.object(sys, "argv", arguments),
            patch.dict(sys.modules, {"training.stage2.runner": fake_runner}),
        ):
            train.main()
        self.assertEqual(captured["config"]["oaca"]["mode"], "qkv")
        self.assertEqual(captured["config"]["oaca"]["memory_query_blocks"], 5)
        self.assertEqual(captured["flags"]["simulate_count"], 4)
        self.assertFalse(captured["flags"]["dry_run"])

    def test_stage2_only_options_are_rejected_by_stage1(self) -> None:
        arguments = [
            "train.py",
            "--stage",
            "stage1",
            "--simulate",
            "1",
            "--memory-query-blocks",
            "all",
        ]
        with patch.object(sys, "argv", arguments), self.assertRaises(SystemExit):
            train.main()

    def test_original_stage1_requires_validate_resume_and_excludes_adapted_ablation(
        self,
    ) -> None:
        for extra in ((), ("--validate",), ("--validate", "--disable-oaca")):
            arguments = [
                "train.py",
                "--stage",
                "stage2",
                "--original-stage1",
                *extra,
            ]
            with (
                self.subTest(extra=extra),
                patch.object(sys, "argv", arguments),
                self.assertRaises(SystemExit),
            ):
                train.main()

    def test_original_stage1_is_forwarded_only_for_validated_stage2_resume(
        self,
    ) -> None:
        captured: dict[str, Any] = {}
        stage2 = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        inference = yaml.safe_load(Path("configs/inference.yaml").read_text())
        spec = {
            "oaca": stage2["oaca"],
            "hierarchical": inference["hierarchical"],
        }

        def run(config, **flags):
            captured.update(config=config, flags=flags)

        fake_runner: Any = types.ModuleType("training.stage2.runner")
        fake_runner.run = run
        arguments = [
            "train.py",
            "--stage",
            "stage2",
            "--validate",
            "--resume",
            "outputs/fixture.safetensors",
            "--original-stage1",
        ]
        with (
            patch.object(sys, "argv", arguments),
            patch.object(train, "_resume_spec", return_value=spec),
            patch.dict(sys.modules, {"training.stage2.runner": fake_runner}),
        ):
            train.main()
        self.assertTrue(captured["flags"]["original_stage1"])
        self.assertTrue(captured["flags"]["validate"])
        self.assertEqual(captured["config"]["resume"], "outputs/fixture.safetensors")


if __name__ == "__main__":
    unittest.main()
