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
from hicod.oaca import OACAConfig
from inference.spatial import SpatialBlendingConfig


class CLITest(unittest.TestCase):
    def test_stage2_mrs_weight_selects_the_training_objective(self):
        for args, saved, mode, weight, policy in (
            ([], None, "qkv", 0.1, "next_active"),
            (["--mrs-weight", "0"], None, "qkv", 0.0, "next_active"),
            (["--oaca-mode", "v_only"], None, "v_only", 0.0, "next_active"),
            (["--memory-reference-policy", "midpoint"], None, "qkv", 0.1, "midpoint"),
            (["--resume", "legacy.safetensors"], {"mode": "qkv"}, "qkv", 0.0, "midpoint"),
            (["--resume", "mrs.safetensors"], {"mode": "qkv", "mrs_weight": 0.2}, "qkv", 0.2, "midpoint"),
            (["--resume", "next.safetensors"], {"mode": "qkv", "mrs_weight": 0.1}, "qkv", 0.1, "next_active"),
        ):
            spec = None
            if saved:
                spec = {
                    "oaca": OACAConfig(mode=saved["mode"], reference_policy=policy).to_dict(),
                    "hierarchical": yaml.safe_load(Path("configs/inference.yaml").read_text())["hierarchical"],
                    **{k: v for k, v in saved.items() if k == "mrs_weight"},
                }
            with (
                self.subTest(args=args),
                patch.object(sys, "argv", ["train.py", "--stage", "stage2", "--simulate", "1", *args]),
                patch.object(train, "_resume_spec", return_value=spec),
                patch("training.stage2.runner.run") as run,
            ):
                train.main()
            cfg = run.call_args.args[0]
            self.assertEqual((cfg["oaca"]["mode"], cfg["loss"]["mrs_weight"]), (mode, weight))
            self.assertEqual(cfg["oaca"].get("reference_policy", "midpoint"), policy)
            suffix = ("_mrs" if weight else "") + ("_next_active" if policy == "next_active" else "")
            self.assertEqual(cfg["output_dir"], f"outputs/v3/stage2/{mode}{suffix}")

    def test_reference_policy_requires_a_matching_checkpoint_and_stage2(self):
        saved = {"oaca": OACAConfig(mode="qkv").to_dict(), "hierarchical": {}}
        for stage, args in (
            ("stage1", []),
            ("stage2", ["--resume", "legacy.safetensors"]),
        ):
            arguments = ["train.py", "--stage", stage, *args, "--memory-reference-policy", "next_active"]
            with (
                self.subTest(stage=stage),
                patch.object(sys, "argv", arguments),
                patch.object(train, "_resume_spec", return_value=saved),
                self.assertRaises(SystemExit),
            ):
                train.main()

    def test_inference_cli_forwards_explicit_policy_to_checkpoint_validation(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = yaml.safe_load(Path("configs/inference.yaml").read_text())
        cfg.update(input="synthetic.mp4", checkpoint="synthetic.safetensors", output="out.mp4")
        (root / "input.yaml").write_text(yaml.safe_dump(cfg))
        for key in ("input", "checkpoint"):
            (root / cfg[key]).touch()
        for policy in ("midpoint", "next_active"):
            args = ["infer.py", "--config", "input.yaml", "--memory-reference-policy", policy]
            with (
                self.subTest(policy=policy),
                patch.object(sys, "argv", args),
                patch.object(infer, "project_path", side_effect=root.joinpath),
                patch.object(infer, "run", return_value={}) as run,
                patch("builtins.print"),
            ):
                infer.main()
            self.assertEqual(run.call_args.args[0]["memory_reference_policy"], policy)

    def test_resume_with_an_archived_yaml_uses_explicit_cli_and_saved_memory_contract(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        custom = root / "archived.yaml"
        actual_path = train.project_path

        def resolve(path):
            return custom if path == custom.name else actual_path(path)

        saved = {
            "oaca": OACAConfig(mode="qkv", reference_policy="next_active").to_dict(),
            "hierarchical": yaml.safe_load(Path("configs/inference.yaml").read_text())["hierarchical"],
            "mrs_weight": 0.1,
        }
        for mode, yaml_policy, flags, compatible in (
            ("v_only", None, ["--oaca-mode", "qkv", "--memory-reference-policy", "next_active"], True),
            ("qkv", None, [], True),
            ("qkv", "midpoint", [], False),
        ):
            cfg = yaml.safe_load(Path("configs/stage2.yaml").read_text())
            cfg["oaca"] = OACAConfig(mode=mode).to_dict()  # historical explicit 1 / 2 / 4 kernels
            if yaml_policy:
                cfg["oaca"]["reference_policy"] = yaml_policy
            custom.write_text(yaml.safe_dump(cfg))
            args = ["train.py", "--stage", "stage2", "--resume", "saved.safetensors", "--config", custom.name, *flags]
            with (
                self.subTest(mode=mode, yaml_policy=yaml_policy),
                patch.object(sys, "argv", args),
                patch.object(train, "project_path", side_effect=resolve),
                patch.object(train, "_resume_spec", return_value=saved),
                patch("training.stage2.runner.run") as run,
            ):
                if compatible:
                    train.main()
                    self.assertEqual(run.call_args.args[0]["oaca"], saved["oaca"])
                else:
                    with (
                        patch.object(argparse.ArgumentParser, "error", side_effect=ValueError) as error,
                        self.assertRaises(ValueError),
                    ):
                        train.main()
                    self.assertIn("policy", error.call_args.args[0])
                    run.assert_not_called()

    def test_invalid_or_stage1_mrs_option(self):
        for stage, value in (("stage1", "0.1"), ("stage2", "nan"), ("stage2", "inf"), ("stage2", "-1")):
            with (
                self.subTest(stage=stage, value=value),
                patch.object(sys, "argv", ["train.py", "--stage", stage, "--simulate", "1", "--mrs-weight", value]),
                self.assertRaises(SystemExit),
            ):
                train.main()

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
        raw = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        with patch("training.stage2.validation.descriptor", return_value=("long/x", 16, "long")):
            new = checked_config(raw)
            for validation in (False, True):
                case = cases_for(sample, new, validation=validation)[0]
                self.assertEqual((case.layout_depth, case.reference_policy), (0, "next_active"))
                self.assertTrue(case.has_context)
        raw["oaca"] = OACAConfig.from_dict(raw["oaca"], reference_policy="midpoint").to_dict()
        cfg = checked_config(raw)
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
