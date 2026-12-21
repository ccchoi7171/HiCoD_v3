"""Checks for the fresh, unattended two-stage experiment and its failure gates."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from safetensors.torch import save_file

from training import monitor, sequence
from training.metrics import save_config, update_metrics


class SequenceTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)
        self.root = self.base / "outputs" / "fixture"
        self.root.mkdir(parents=True)
        self.enterContext(patch.object(monitor, "ROOT", self.base))

    def test_failure_never_starts_stage2_or_restarts(self):
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0", WORLD_SIZE="1"),
            patch.object(sequence.overfit, "_experiment", return_value=self.root),
            patch.object(sequence, "_selection", return_value={}),
            patch.object(
                monitor,
                "resource_snapshot",
                return_value={"gpu": {"name": "H100", "memory_used_mib": 0}},
            ),
            patch.object(sequence, "_run") as train,
            patch.object(sequence, "_completed", side_effect=RuntimeError("checkpoint mismatch")),
        ):
            with self.assertRaisesRegex(RuntimeError, "checkpoint mismatch"):
                sequence.run("outputs/fixture")
            train.assert_called_once_with(
                self.root,
                "stage1",
                resume=False,
                render_on_error=None,
                render_timeout=None,
            )
            self.assertEqual(json.loads((self.root / "status.json").read_text())["status"], "failed")
            with self.assertRaises(FileExistsError):
                sequence.run("outputs/fixture")
            train.assert_called_once()

    def test_complete_run_requires_matching_last_and_best(self):
        root = self.root
        out = root / "stage1"
        cfg = {
            "epochs": 2,
            "batch_size": 1,
            "gradient_accumulation_steps": 2,
            "long_repeats": 1,
            "render_validation": True,
            "save_every_samples": 5000,
            "validate_every_epochs": 1,
        }
        (root / "configs").mkdir()
        (root / "configs/stage1.yaml").write_text(yaml.safe_dump(cfg))
        records = [
            {
                "event": "setup",
                "config": cfg,
                "samples_per_epoch": 2,
                "total_updates": 2,
                "updates_per_epoch": 1,
            }
        ]
        for epoch in range(3):
            videos = out / "validation" / f"epoch_{epoch:03d}"
            videos.mkdir(parents=True)
            (videos / "summary.json").write_text(json.dumps({"epoch": epoch, "samples": [{"id": "a"}]}))
            (videos / "a.mp4").write_bytes(b"test")
            records += [
                {"event": "validation", "epoch": epoch, "loss": 1.0},
                {"event": "render", "epoch": epoch},
            ]
            if epoch:
                records += [
                    {
                        "event": "train",
                        "step": epoch,
                        "completed_samples": epoch * 2,
                        "loss": 1.0,
                        "effective_batch": 2,
                    },
                    {
                        "event": "checkpoint",
                        "epoch": epoch,
                        "completed_samples": epoch * 2,
                    },
                ]
                name = f"epoch_{epoch:03d}"
                alias = "best" if epoch == 1 else "last"
                meta = {"run_id": name, "step": str(epoch)}
                save_file({"test": torch.ones(1)}, out / f"{name}.safetensors", metadata=meta)
                state = {
                    "step": epoch,
                    "run_id": name,
                    "data": {"stage": "stage1", "index": "abc"},
                    "optimizer": {"state": {0: torch.ones(1)}},
                    "stage1": {
                        "epoch": epoch,
                        "next_sample": 0,
                        "completed_samples": epoch * 2,
                        "history": [[2, 0.1], [4, 0.2]][:epoch],
                        "best": 0.1,
                        "scheduler": {"last_epoch": epoch},
                    },
                }
                torch.save(state, out / f"{name}.pt")
                for ext in ("pt", "safetensors"):
                    (out / f"{alias}.{ext}").hardlink_to(out / f"{name}.{ext}")
        (out / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
        selected = {
            "fingerprint": "abc",
            "counts": {"121f": 1, "longvideos": 1},
            "validation": ["a"],
        }
        sequence._completed(root, "stage1", selected)
        (out / "best.safetensors").unlink()
        (out / "best.safetensors").hardlink_to(out / "last.safetensors")
        with self.assertRaisesRegex(RuntimeError, "Inconsistent checkpoint"):
            sequence._completed(root, "stage1", selected)
        (out / "best.pt").unlink()
        (out / "best.pt").hardlink_to(out / "last.pt")
        with self.assertRaisesRegex(RuntimeError, "Best does not match"):
            sequence._completed(root, "stage1", selected)

    def test_only_explicitly_skipped_renders_can_be_missing(self):
        output = self.root / "stage1"
        directory = output / "validation/epoch_001"
        directory.mkdir(parents=True)
        (directory / "a.mp4").write_bytes(b"video")
        report = {
            "epoch": 1,
            "samples": [{"id": "a"}],
            "policy": "skip",
            "skipped": [{"id": "b", "reason": "SIGBUS"}],
        }
        summary = directory / "summary.json"
        summary.write_text(json.dumps(report))
        sequence._check_render(output, 1, ["a", "b"])
        invalid_reports: list[dict] = [
            {"policy": "stop"},
            {"stopped": True},
            {"skipped": []},
            {"skipped": [{"id": "b"}]},
            {"samples": [{"id": "b"}]},
        ]
        for invalid in invalid_reports:
            summary.write_text(json.dumps({**report, **invalid}))
            with self.assertRaisesRegex(RuntimeError, "inconsistent"):
                sequence._check_render(output, 1, ["a", "b"])
        summary.write_text(json.dumps(report))
        (directory / "a.mp4").unlink()
        with self.assertRaisesRegex(RuntimeError, "inconsistent"):
            sequence._check_render(output, 1, ["a", "b"])

    def test_explicit_resume_rechecks_stage1_before_advancing(self):
        (self.root / "configs").mkdir()
        (self.root / "configs/stage1.yaml").write_text("epochs: 10\n")
        status = self.root / "status.json"
        status.write_text(json.dumps({"status": "failed", "stage": "stage1"}))
        calls = []
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0", WORLD_SIZE="1"),
            patch.object(sequence.overfit, "_experiment", return_value=self.root),
            patch.object(sequence, "_selection", return_value={"fingerprint": "abc"}),
            patch.object(
                monitor,
                "resource_snapshot",
                return_value={"gpu": {"name": "H100", "memory_used_mib": 0}},
            ),
            patch.object(sequence, "_checkpoint", return_value={"epoch": 2}),
            patch.object(
                sequence,
                "_run",
                side_effect=lambda root, stage, **kw: calls.append((stage, kw["resume"])),
            ),
            patch.object(
                sequence,
                "_completed",
                side_effect=lambda root, stage, selected: calls.append((stage, "checked")),
            ),
        ):
            sequence.run("outputs/fixture", resume=True)
            self.assertEqual(calls, [("stage1", True), ("stage1", "checked")])
            with self.assertRaisesRegex(ValueError, "interrupted"):
                sequence.run("outputs/fixture", resume=True)

    def test_resumed_command_appends_log_and_forwards_policy(self):
        log = self.root / "stage1.console.log"
        log.write_text("prior run\n")
        with (
            patch.object(sequence, "project_path", return_value=self.base),
            patch.object(sequence.subprocess, "Popen") as launch,
        ):
            launch.return_value.__enter__.return_value.returncode = 0
            sequence._run(
                self.root,
                "stage1",
                resume=True,
                render_on_error="skip",
                render_timeout=60,
            )
        command = launch.call_args.args[0]
        self.assertEqual(
            command[-6:],
            [
                "--resume",
                "outputs/fixture/stage1/last.safetensors",
                "--render-on-error",
                "skip",
                "--render-timeout",
                "60",
            ],
        )
        self.assertEqual(log.read_text(), "prior run\n")

    def test_actual_parameter_change_and_hook_cleanup(self):
        model = torch.nn.Module()
        model.device = torch.device("cpu")
        model.attn1 = torch.nn.Module()
        model.attn1.to_q = torch.nn.Module()
        model.attn1.to_q.lora_B = torch.nn.Linear(1, 1, bias=False)
        weight = model.attn1.to_q.lora_B.weight
        opt = torch.optim.SGD(model.parameters(), lr=0.25)
        weight.grad = torch.ones_like(weight)
        with update_metrics(opt, model, True) as metrics:
            opt.step()
        self.assertAlmostEqual(metrics["parameter_delta_norms"]["attn1.to_q"], 0.25)
        weight.grad.zero_()
        opt.step()
        with (
            self.assertRaisesRegex(RuntimeError, "No measured parameter update"),
            update_metrics(opt, model, True),
        ):
            opt.step()
        opt.step()

    def test_resume_does_not_overwrite_initial_config(self):
        save_config(self.root, {"seed": 1})
        save_config(self.root, {"seed": 2})
        self.assertEqual(yaml.safe_load((self.root / "config.yaml").read_text()), {"seed": 1})
        self.assertEqual(yaml.safe_load((self.root / "config.resume.yaml").read_text()), {"seed": 2})


if __name__ == "__main__":
    unittest.main()
