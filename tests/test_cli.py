"""Public CLI contracts that must stay side-effect free in verification modes."""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import yaml

import infer
import train
from hicod.oaca import OACAConfig
from inference.spatial import SpatialBlendingConfig
from training.index import checkpoint_data
from training.input_source import (
    check_input_sources,
    input_source,
    signature_data,
    source_manifest_for,
)
from training.losses.factory import resolve_loss


class CLITest(unittest.TestCase):
    def test_stage2_modes_default_and_replay_legacy_mrs_weight(self):
        for args, saved, mode, objective, weight, policy in (
            ([], None, "qkv", "fm_mcd", 0.005, "next_active"),
            (["--mrs-weight", "0"], None, "qkv", "fm", 0.0, "next_active"),
            (["--mrs-weight", "0.2"], None, "qkv", "fm_mrs", 0.2, "next_active"),
            (["--oaca-mode", "v_only"], None, "v_only", "fm_mcd", 0.005, "next_active"),
            (["--loss-mode", "fm_mrs"], None, "qkv", "fm_mrs", 0.1, "next_active"),
            (["--memory-reference-policy", "midpoint"], None, "qkv", "fm_mcd", 0.005, "midpoint"),
            (["--loss-mode", "fm_mcd", "--mcd-weight", "0"], None, "qkv", "fm_mcd", 0.0, "next_active"),
            (["--resume", "legacy.safetensors"], {}, "qkv", "fm", 0.0, "midpoint"),
            (["--resume", "mrs.safetensors"], {"mrs_weight": 0.2}, "qkv", "fm_mrs", 0.2, "midpoint"),
            (["--resume", "next.safetensors"], {"mrs_weight": 0.1}, "qkv", "fm_mrs", 0.1, "next_active"),
        ):
            spec = None
            if saved is not None:
                spec = {
                    "oaca": OACAConfig(mode=mode, reference_policy=policy).to_dict(),
                    "hierarchical": yaml.safe_load(Path("configs/inference.yaml").read_text())["hierarchical"],
                    "loss": resolve_loss({"type": "masked_flow_matching", **saved}),
                }
            with (
                self.subTest(args=args),
                patch.object(sys, "argv", ["train.py", "--stage", "stage2", "--simulate", "1", *args]),
                patch.object(train, "_resume_spec", return_value=spec),
                patch("training.stage2.runner.run") as run,
            ):
                train.main()
            cfg = run.call_args.args[0]
            loss = resolve_loss(cfg["loss"])
            self.assertEqual(
                (cfg["oaca"]["mode"], loss.mode, loss.mrs_weight + loss.mcd_weight), (mode, objective, weight)
            )
            self.assertEqual(cfg["oaca"].get("reference_policy", "midpoint"), policy)
            suffix = {"fm": "", "fm_mcd": "_mcd", "fm_mrs": "_mrs"}[objective]
            suffix += "_next_active" if policy == "next_active" else ""
            self.assertEqual(cfg["output_dir"], f"outputs/v3/stage2/{mode}{suffix}")

    def test_reference_policy_requires_a_matching_checkpoint_and_stage2(self):
        saved = {"oaca": OACAConfig(mode="qkv").to_dict(), "hierarchical": {}, "loss": None}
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
            "loss": resolve_loss({"type": "masked_flow_matching", "mrs_weight": 0.1}),
        }
        # Real pre-light adapters stored the four fixed kernels explicitly.
        saved["oaca"]["spatial_pool"] = [
            {"max_distance": limit, "kernel": k} for limit, k in ((1, 1), (4, 2), (16, 4), (None, 8))
        ]
        for mode, yaml_policy, flags, compatible in (
            ("v_only", None, ["--oaca-mode", "qkv", "--memory-reference-policy", "next_active"], True),
            ("qkv", None, [], True),
            ("qkv", "midpoint", [], False),
        ):
            cfg = yaml.safe_load(Path("configs/stage2.yaml").read_text())
            cfg["loss"] = {"type": "masked_flow_matching", "mrs_weight": 0.1}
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

    def test_mcd_options_validate_mode_scope_and_finite_values_before_dispatch(self):
        for args in (
            ["--loss-mode", "fm", "--mcd-weight", "0"],
            ["--loss-mode", "fm_mcd", "--mrs-weight", "0"],
            ["--loss-mode", "fm_mrs", "--mcd-tau", "0.1"],
            ["--loss-mode", "fm_mrs", "--mrs-weight", "0"],
            ["--mcd-weight", "-1"],
            ["--mcd-weight", "nan"],
            ["--mcd-tau", "inf"],
            ["--mcd-tau", "0"],
            ["--mcd-residual-scale", "-inf"],
            ["--mcd-residual-scale", "0"],
            ["--loss-mode", "fm", "--diagnose-mcd-gradients", "context_warmup", "--dry-run"],
            ["--diagnose-mcd-gradients", "joint_finetuning"],
            ["--resume", "a.safetensors", "--init-stage2-adapter", "b.safetensors"],
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()),
                patch.object(sys, "argv", ["train.py", "--stage", "stage2", *args]),
                patch("training.stage2.runner.run") as run,
                self.assertRaises(SystemExit),
            ):
                train.main()
            run.assert_not_called()
        for option in (
            ["--loss-mode", "fm"], ["--mcd-weight", "0.005"], ["--diagnose-mcd-gradients", "joint_finetuning"]
        ):
            with (
                self.subTest(option=option),
                redirect_stderr(io.StringIO()),
                patch.object(sys, "argv", ["train.py", "--stage", "stage1", *option]),
                self.assertRaises(SystemExit),
            ):
                train.main()

    def test_new_objective_can_use_portable_weights_only_with_a_new_training_cursor(self):
        archived = resolve_loss({"type": "masked_flow_matching", "mrs_weight": 0.1})
        spec = {
            "oaca": OACAConfig(mode="qkv").to_dict(),
            "hierarchical": yaml.safe_load(Path("configs/inference.yaml").read_text())["hierarchical"],
            "loss": archived,
        }
        args = ["train.py", "--stage", "stage2", "--loss-mode", "fm_mcd"]
        with (
            redirect_stderr(io.StringIO()),
            patch.object(train, "_resume_spec", return_value=spec),
            patch.object(sys, "argv", [*args, "--resume", "mrs.safetensors"]),
            self.assertRaises(SystemExit),
        ):
            train.main()
        with (
            patch.object(train, "_resume_spec", return_value=spec),
            patch.object(sys, "argv", [
                *args, "--init-stage2-adapter", "mrs.safetensors", "--dry-run",
                "--diagnose-mcd-gradients", "context_warmup", "--mcd-tau", "0.02",
            ]),
            patch("training.stage2.runner.run") as run,
        ):
            train.main()
        cfg = run.call_args.args[0]
        self.assertIsNone(cfg["resume"])
        self.assertEqual(cfg["init_stage2_adapter"], "mrs.safetensors")
        self.assertEqual(cfg["loss"]["mcd_tau"], 0.02)
        self.assertEqual(run.call_args.kwargs["diagnose_mcd_gradients"], "context_warmup")

    def test_resuming_a_weights_initialized_run_drops_the_previous_donor_and_draw_cap(self):
        custom = Path(self.enterContext(tempfile.TemporaryDirectory())) / "initialized.yaml"
        cfg = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        cfg["init_stage2_adapter"] = "original-donor.safetensors"
        cfg["stop_after_draws"] = 8000
        custom.write_text(yaml.safe_dump(cfg))
        original_resolve = train.project_path
        spec = {
            "oaca": OACAConfig.from_dict(cfg["oaca"]).to_dict(),
            "hierarchical": yaml.safe_load(Path("configs/inference.yaml").read_text())["hierarchical"],
            "loss": resolve_loss(cfg["loss"]),
        }
        with (
            patch.object(train, "project_path", side_effect=lambda p: custom if p == custom.name else original_resolve(p)),
            patch.object(train, "_resume_spec", return_value=spec) as lookup,
            patch.object(sys, "argv", ["train.py", "--stage", "stage2", "--config", custom.name, "--resume", "last.safetensors"]),
            patch("training.stage2.runner.run") as run,
        ):
            train.main()
        selected = run.call_args.args[0]
        self.assertEqual(selected["resume"], "last.safetensors")
        self.assertIsNone(selected.get("init_stage2_adapter"))
        self.assertNotIn("stop_after_draws", selected)
        self.assertEqual(lookup.call_args.args[0], selected["resume"])

    def test_default_stage2_dispatch_uses_portable_disjoint_six_draw_plan(self) -> None:
        module: Any = types.ModuleType("training.stage2.runner")
        module.run = Mock()
        with (
            patch.object(sys, "argv", ["train.py", "--stage", "stage2", "--simulate", "1"]),
            patch.dict(sys.modules, {"training.stage2.runner": module}),
        ):
            train.main()
        cfg = module.run.call_args.args[0]
        self.assertEqual(cfg["data"]["source_manifest"], "cache/observations/manifest.jsonl")
        self.assertEqual(input_source(cfg, "longvideos"), "latent")
        self.assertEqual(
            (cfg["sampling"]["strategy"], cfg["sampling"]["long_repeats"], cfg["sampling"]["joint_d0_fraction"]),
            ("disjoint_full", 6, 0.0),
        )
        self.assertEqual(cfg["epochs"], 1)

    def test_short_and_long_input_sources_override_each_subset(self) -> None:
        for stage, flags, expected in (
            ("stage1", [], ("rgb", "rgb")),
            ("stage1", ["--short-input-source", "latent"], ("latent", "rgb")),
            ("stage1", ["--long-input-source", "latent"], ("rgb", "latent")),
            ("stage1", ["--input-source", "latent", "--long-input-source", "rgb"], ("latent", "rgb")),
            ("stage1", ["--short-source-manifest", "/nas/short/manifest.jsonl",
                        "--long-source-manifest", "/nas/long/manifest.jsonl"], ("latent", "latent")),
            ("stage2", ["--input-source", "rgb"], ("rgb", "rgb")),
            ("stage2", ["--long-source-manifest", "/nas/long/manifest.jsonl"], ("rgb", "latent")),
        ):
            module: Any = types.ModuleType(f"training.{stage}.runner")
            module.run = Mock()
            with (
                self.subTest(stage=stage, flags=flags),
                patch.object(sys, "argv", ["train.py", "--stage", stage, "--simulate", "1", *flags]),
                patch.dict(sys.modules, {module.__name__: module}),
            ):
                train.main()
                cfg = module.run.call_args.args[0]
                self.assertEqual(tuple(input_source(cfg, s) for s in ("121f", "longvideos")), expected)
                for label, subset in (("short", "121f"), ("long", "longvideos")):
                    if (flag := f"--{label}-source-manifest") in flags:
                        self.assertEqual(source_manifest_for(cfg, subset), flags[flags.index(flag) + 1])

    def test_rejects_conflicting_source_flags_and_invalid_subset_maps(self):
        for stage, flags in (
            ("stage2", ["--short-input-source", "latent"]),
            ("stage2", ["--short-source-manifest", "short.jsonl"]),
            ("stage2", ["--source-manifest", "a.jsonl", "--long-source-manifest", "b.jsonl"]),
            ("stage1", ["--short-input-source", "rgb", "--short-source-manifest", "a.jsonl"]),
            ("stage1", ["--short-source-manifest", "../outside.jsonl"]),
        ):
            with (
                self.subTest(stage=stage, flags=flags),
                patch.object(sys, "argv", ["train.py", "--stage", stage, "--simulate", "1", *flags]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                train.main()
        for stage, data in (
            ("stage1", {"input_source": "latent"}),
            ("stage1", {"input_source": {"longvideos": "raw"}}),
            ("stage1", {"source_manifests": {"short": "short.jsonl"}}),
            ("stage1", {"source_manifests": {"121f": ""}}),
            ("stage2", {"input_source": {"121f": "latent"}}),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                check_input_sources({"stage": stage, "data": data})

    def test_source_resume_signatures_bind_effective_modes_and_preserve_legacy_data(self):
        cfg = yaml.safe_load(Path("configs/stage1.yaml").read_text())
        original = {k: v for k, v in cfg["data"].items() if k not in ("input_source", "source_manifests")}
        self.assertEqual(signature_data(cfg), checkpoint_data(original))
        cfg["data"]["input_source"]["121f"] = "latent"
        self.assertEqual(signature_data(cfg), dict(checkpoint_data(original), input_source={"121f": "latent"}))
        before_move = signature_data(cfg)
        cfg["data"]["source_manifests"]["121f"] = "/mnt/moved/manifest.jsonl"
        self.assertEqual(signature_data(cfg), before_move)

        cfg = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        original = dict(cfg["data"])
        original.pop("input_source")
        old_signature = dict(checkpoint_data(original), source_manifest="schema2/manifest")
        self.assertEqual(signature_data(cfg), old_signature)
        cfg["data"]["input_source"]["longvideos"] = "rgb"
        self.assertNotEqual(signature_data(cfg), old_signature)
        cfg["data"].pop("input_source")
        cfg["sampling"]["strategy"] = "paired_full"
        self.assertEqual(signature_data(cfg), checkpoint_data(original))
        cfg["sampling"].pop("strategy")
        cfg["data"].pop("source_manifest")
        self.assertEqual(input_source(cfg, "longvideos"), "rgb")
        self.assertEqual(signature_data(cfg), checkpoint_data(cfg["data"]))

    def test_stage2_manifest_can_address_a_mounted_schema_two_bundle(self) -> None:
        module: Any = types.ModuleType("training.stage2.runner")
        module.run = Mock()
        for path in ("cache/custom/observations.jsonl", "/tmp/external-cache/manifest.jsonl"):
            with (
                self.subTest(path=path),
                patch.object(sys, "argv", [
                    "train.py", "--stage", "stage2", "--simulate", "1", "--source-manifest", path,
                ]),
                patch.dict(sys.modules, {"training.stage2.runner": module}),
            ):
                train.main()
            self.assertEqual(module.run.call_args.args[0]["data"]["source_manifest"], path)
        for stage, path in (("stage1", "cache/observations.jsonl"), ("stage2", "../observations.jsonl")):
            with (
                self.subTest(stage=stage, path=path),
                redirect_stderr(io.StringIO()),
                patch.object(sys, "argv", [
                    "train.py", "--stage", stage, "--simulate", "1", "--source-manifest", path,
                ]),
                self.assertRaises(SystemExit),
            ):
                train.main()

    def test_long_repeats_routes_to_stage1_and_legacy_stage2_only(self) -> None:
        captured: dict[str, Any] = {}

        def run(config, **flags):
            captured.update(config=config, flags=flags)

        legacy = Path(self.enterContext(tempfile.TemporaryDirectory())) / "legacy-stage2.yaml"
        legacy_cfg = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        legacy_cfg["sampling"].pop("strategy")
        legacy_cfg["sampling"].update(long_repeats=4, joint_d0_fraction=0.1)
        legacy_cfg["data"].pop("source_manifest")
        legacy_cfg["data"].pop("input_source")
        legacy.write_text(yaml.safe_dump(legacy_cfg))
        actual_path = train.project_path

        for stage, repeats in (("stage1", 2), ("stage1", 6), ("stage2", 5)):
            with self.subTest(stage=stage, repeats=repeats):
                captured.clear()
                module: Any = types.ModuleType(f"training.{stage}.runner")
                module.run = run
                argv = ["train.py", "--stage", stage, "--simulate", "1", "--long-repeats", str(repeats)]
                if stage == "stage2":
                    argv.extend(("--config", legacy.name))
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(
                        train, "project_path",
                        side_effect=lambda p: legacy if p == legacy.name else actual_path(p),
                    ),
                    patch.dict(sys.modules, {f"training.{stage}.runner": module}),
                ):
                    train.main()
                if stage == "stage1":
                    self.assertEqual(captured["config"]["long_repeats"], repeats)
                else:
                    self.assertNotIn("long_repeats", captured["config"])
                    self.assertEqual(captured["config"]["sampling"]["long_repeats"], repeats)

    def test_stage2_rejects_removed_short_sampling_and_paired_repeat_override(self) -> None:
        for option in (
            ("--short-per-long", "0.1"),
            ("--long-repeats", "2"),
            ("--long-repeats", "5"),
            ("--long-repeats", "6"),
        ):
            with (
                self.subTest(option=option),
                patch.object(sys, "argv", ["train.py", "--stage", "stage2", "--simulate", "1", *option]),
                self.assertRaises(SystemExit),
            ):
                train.main()

    def test_checked_config_keeps_archived_rgb_contract_explicit(self) -> None:
        from training.stage2.config import checked_config

        archived = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        archived["data"].pop("source_manifest")
        archived["data"].pop("input_source")
        archived["sampling"].pop("strategy")
        archived["sampling"].update(long_repeats=4, joint_d0_fraction=0.1)
        original_data = dict(archived["data"])
        original_sampling = yaml.safe_load(yaml.safe_dump(archived["sampling"]))
        cfg = checked_config(archived)
        self.assertEqual(cfg["data"], original_data)
        self.assertEqual(cfg["sampling"], original_sampling)

    def test_checked_config_rejects_mismatched_source_and_sampler_contracts(self) -> None:
        from training.stage2.config import checked_config

        cached = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        cached["data"].pop("source_manifest")
        cached["data"].pop("input_source")
        for strategy in ("paired_full", "disjoint_full"):
            cached["sampling"]["strategy"] = strategy
            with (
                self.subTest(strategy=strategy),
                self.assertRaisesRegex(ValueError, f"{strategy} sampling requires data.source_manifest"),
            ):
                checked_config(cached)
        cached["sampling"]["strategy"] = "paired_full"
        cached["data"]["source_manifest"] = "/tmp/legacy/manifest.jsonl"
        with self.assertRaisesRegex(ValueError, "relative"):
            checked_config(cached)

        legacy_with_cache = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        legacy_with_cache["data"].pop("input_source")
        legacy_with_cache["sampling"].pop("strategy")
        legacy_with_cache["sampling"].update(long_repeats=4, joint_d0_fraction=0.1)
        with self.assertRaisesRegex(ValueError, "data.source_manifest requires"):
            checked_config(legacy_with_cache)

    def test_disjoint_plan_runs_once_and_can_stop_on_a_requested_prefix(self) -> None:
        from training.stage2.config import checked_config

        raw = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        self.assertNotIn("stop_after_draws", checked_config(raw))
        with self.assertRaisesRegex(ValueError, "requires one epoch"):
            checked_config(dict(raw, epochs=2))
        for invalid in (0, -3, False, 1.5):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "positive integer"):
                checked_config(dict(raw, stop_after_draws=invalid))
        with (
            patch.object(sys, "argv", ["train.py", "--stage", "stage2", "--stop-after-draws", "12345"]),
            patch("training.stage2.runner.run") as run,
        ):
            train.main()
        self.assertEqual(checked_config(run.call_args.args[0])["stop_after_draws"], 12345)
        for stage, flags in (("stage1", ()), ("stage2", ("--simulate", "5")), ("stage2", ("--check-data",))):
            with (
                self.subTest(stage=stage, flags=flags),
                patch.object(sys, "argv", ["train.py", "--stage", stage, *flags, "--stop-after-draws", "500"]),
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit),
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
        raw["sampling"]["strategy"] = "paired_full"
        with patch("training.stage2.validation.descriptor", return_value=("long/x", 16, "long")):
            new = checked_config(raw)
            for validation in (False, True):
                case = cases_for(sample, new, validation=validation)[0]
                self.assertEqual((case.layout_depth, case.reference_policy), (0, "next_active"))
                self.assertTrue(case.has_context)
        raw["data"].pop("source_manifest")
        raw["data"].pop("input_source")
        raw["sampling"].pop("strategy")
        raw["sampling"].update(long_repeats=4, joint_d0_fraction=0.1)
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
            "loss": None,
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
