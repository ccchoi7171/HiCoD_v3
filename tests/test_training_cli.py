"""CLI override contracts for Stage 1 and Stage 2 training."""

from __future__ import annotations

import sys
import unittest
from copy import deepcopy
from unittest.mock import patch

import yaml

import train
from models.ltx import project_path
from training.stage2.config import checked_config


def _run(stage: str, *arguments: str) -> tuple[dict, dict]:
    captured = {}

    def run(config, **flags):
        captured["config"] = deepcopy(config)
        captured["flags"] = flags

    target = f"training.{stage}.runner.run"
    with (
        patch(target, side_effect=run),
        patch.object(sys, "argv", ["train.py", "--stage", stage, *arguments]),
    ):
        train.main()
    return captured["config"], captured["flags"]


class TrainingCliTest(unittest.TestCase):
    def test_oaca_rejects_legacy_stage2_and_wrong_stage_flags(self) -> None:
        cfg, _ = _run("stage2", "--simulate", "2")
        cfg["sampling"].pop("schedule")
        cfg["sampling"]["insertion_probability"] = 0.2
        with self.assertRaisesRegex(ValueError, "sampling.schedule"):
            checked_config(cfg)
        legacy = deepcopy(cfg)
        legacy["fusion"] = {"mode": "cafn"}
        with self.assertRaisesRegex(ValueError, "unexpected.*fusion"):
            checked_config(legacy)
        with self.assertRaises(SystemExit):
            _run("stage1", "--oaca-mode", "qkv")

    def test_stage1_defaults_remain_in_yaml(self) -> None:
        expected = yaml.safe_load(project_path("configs/stage1.yaml").read_text())
        actual, _ = _run("stage1", "--simulate", "10")
        self.assertEqual(actual, expected)

    def test_stage1_shared_and_lora_overrides_are_nested_correctly(self) -> None:
        cfg, flags = _run(
            "stage1",
            "--dry-run",
            "--epochs",
            "20",
            "--learning-rate",
            "2e-4",
            "--min-learning-rate",
            "2e-5",
            "--batch-size",
            "1",
            "--gradient-accumulation-steps",
            "8",
            "--no-gradient-checkpointing",
            "--save-every-samples",
            "250",
            "--validate-every-epochs",
            "2",
            "--validation-limit",
            "3",
            "--short-limit",
            "75",
            "--long-limit",
            "25",
            "--long-repeats",
            "4",
            "--seed",
            "99",
            "--output-dir",
            "outputs/custom",
            "--render-on-error",
            "skip",
            "--render-timeout",
            "45",
            "--lora-rank",
            "48",
            "--lora-alpha",
            "24",
            "--self-rank",
            "32",
            "--self-alpha",
            "16",
            "--cross-rank",
            "40",
            "--cross-alpha",
            "20",
            "--adaln-rank",
            "24",
            "--adaln-alpha",
            "12",
            "--ffn-rank",
            "16",
            "--ffn-alpha",
            "8",
            "--lora-dropout",
            "0.1",
        )
        self.assertTrue(flags["dry_run"])
        self.assertEqual(
            {
                key: cfg[key]
                for key in (
                    "epochs",
                    "learning_rate",
                    "final_learning_rate",
                    "batch_size",
                    "gradient_accumulation_steps",
                )
            },
            {
                "epochs": 20,
                "learning_rate": 2e-4,
                "final_learning_rate": 2e-5,
                "batch_size": 1,
                "gradient_accumulation_steps": 8,
            },
        )
        self.assertEqual(
            (cfg["short_limit"], cfg["long_limit"], cfg["validation_limit"]),
            (75, 25, 3),
        )
        self.assertFalse(cfg["gradient_checkpointing"])
        self.assertEqual((cfg["render_on_error"], cfg["render_timeout"]), ("skip", 45))
        self.assertEqual(cfg["lora"]["self_rank"], 32)
        self.assertEqual(cfg["lora"]["text_rank"], 40)
        self.assertNotIn("cross_rank", cfg["lora"])
        self.assertEqual(cfg["lora"]["ffn_alpha"], 8)

    def test_stage2_ratio_mode_and_adapter_overrides(self) -> None:
        cfg, flags = _run(
            "stage2",
            "--simulate",
            "10",
            "--short-per-long",
            "3",
            "--oaca-mode",
            "qkv",
            "--no-oaca-ablation",
            "--stage1-adapter",
            "outputs/start/best.safetensors",
            "--min-learning-rate",
            "1e-6",
        )
        self.assertEqual(cfg["sampling"]["short_per_long"], 3)
        self.assertEqual(cfg["oaca"]["mode"], "qkv")
        self.assertEqual(cfg["output_dir"], "outputs/v3/stage2/qkv")
        self.assertFalse(cfg["validation"]["oaca_ablation"])
        self.assertEqual(cfg["stage1_adapter"], "outputs/start/best.safetensors")
        self.assertEqual(cfg["final_learning_rate"], 1e-6)
        self.assertFalse(flags["disable_oaca"])

    def test_missing_mode_defaults_to_value_only_and_conflicting_qkv_is_rejected(self) -> None:
        raw = yaml.safe_load(project_path("configs/stage2.yaml").read_text())
        del raw["oaca"]["mode"]
        with patch.object(train.yaml, "safe_load", return_value=raw):
            cfg, _ = _run("stage2", "--dry-run")
        self.assertEqual(cfg["oaca"]["mode"], "v_only")
        self.assertEqual(cfg["output_dir"], "outputs/v3/stage2/v_only")
        spec = {"oaca": cfg["oaca"], "architecture": "hicod_oaca"}
        with patch.object(train, "_resume_spec", return_value=spec), self.assertRaises(SystemExit):
            _run("stage2", "--validate", "--resume", "outputs/x.safetensors", "--oaca-mode", "qkv")

    def test_render_policy_defaults_and_positive_timeout(self) -> None:
        for stage in ("stage1", "stage2"):
            with self.subTest(stage=stage):
                cfg, _ = _run(stage, "--simulate", "10")
                self.assertEqual(cfg["render_on_error"], "stop")
                self.assertEqual(cfg["render_timeout"], 600)
        with self.assertRaises(SystemExit):
            _run("stage1", "--simulate", "10", "--render-timeout", "0")

    def test_stage2_rejects_legacy_overfit_preset(self) -> None:
        legacy = yaml.safe_load(project_path("configs/stage2.yaml").read_text())
        legacy["overfit_manifest"] = "outputs/overfit75_25/manifest-fixed.jsonl"
        with self.assertRaisesRegex(ValueError, "unexpected.*overfit_manifest"):
            checked_config(legacy)

    def test_stage2_render_policy_config_is_strict(self) -> None:
        cfg = yaml.safe_load(project_path("configs/stage2.yaml").read_text())
        for key, value in (("render_on_error", "continue"), ("render_timeout", 0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                checked_config({**cfg, key: value})

    def test_stage1_render_policy_config_is_strict(self) -> None:
        cfg = yaml.safe_load(project_path("configs/stage1.yaml").read_text())
        for key, value in (("render_on_error", "continue"), ("render_timeout", False)):
            with (
                self.subTest(key=key),
                patch.object(train.yaml, "safe_load", return_value={**cfg, key: value}),
                self.assertRaises(SystemExit),
            ):
                _run("stage1", "--simulate", "10")

    def test_stage2_resume_replaces_configured_initial_adapter(self) -> None:
        saved = yaml.safe_load(project_path("configs/stage2.yaml").read_text())
        saved["oaca"]["mode"] = "qkv"
        spec = {
            "architecture": "hicod_oaca",
            "oaca": saved["oaca"],
            "hierarchical": yaml.safe_load(project_path("configs/inference.yaml").read_text())["hierarchical"],
        }
        with patch.object(train, "_resume_spec", return_value=spec):
            cfg, _ = _run(
                "stage2",
                "--resume",
                "outputs/v3/stage2/qkv/last.safetensors",
                "--stage1-adapter",
                "outputs/moved/stage1.safetensors",
                "--simulate",
                "10",
            )
        self.assertEqual(cfg["oaca"]["mode"], "qkv")
        self.assertEqual(cfg["output_dir"], "outputs/v3/stage2/qkv")
        self.assertEqual(cfg["stage1_adapter"], "outputs/moved/stage1.safetensors")
        self.assertEqual(cfg["resume"], "outputs/v3/stage2/qkv/last.safetensors")

        with (
            patch.object(train, "_resume_spec", return_value=spec),
            self.assertRaises(SystemExit),
        ):
            _run(
                "stage2",
                "--resume",
                "outputs/x.safetensors",
                "--oaca-mode",
                "v_only",
                "--simulate",
                "1",
            )

    def test_disable_oaca_is_validation_only(self) -> None:
        with self.assertRaises(SystemExit):
            _run("stage2", "--dry-run", "--disable-oaca")
        _, flags = _run("stage2", "--validate", "--disable-oaca")
        self.assertTrue(flags["disable_oaca"])


if __name__ == "__main__":
    unittest.main()
