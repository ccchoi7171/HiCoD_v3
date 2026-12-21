"""CPU contracts for the read-only experiment monitor."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training import monitor


def _write(path: Path, rows: list[dict], suffix: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + suffix)


class MonitorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "outputs/experiment").mkdir(parents=True)
        (self.root / "outputs/experiment/estimate.json").write_text(
            json.dumps(
                {
                    stage: {
                        "sample_seconds": 8.0,
                        "validation_seconds": 30.0,
                        "render_seconds": 5.0,
                        "checkpoint_seconds": 2.0,
                    }
                    for stage in ("stage1", "stage2")
                }
            )
        )
        root_patch = patch.object(monitor, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def test_rejects_absolute_and_escaping_experiment_paths(self) -> None:
        for value in (
            str(self.root / "outputs/experiment"),
            "outputs/../outside",
            "outputs",
        ):
            with self.assertRaises(ValueError):
                monitor._experiment(value)
        self.assertEqual(monitor._experiment("outputs/experiment"), self.root / "outputs/experiment")

    def test_partial_logs_produce_progress_cost_and_eta_summary(self) -> None:
        experiment = self.root / "outputs/experiment"
        _write(
            experiment / "stage1/train.jsonl",
            [
                {
                    "event": "setup",
                    "config": {
                        "epochs": 10,
                        "batch_size": 1,
                        "gradient_accumulation_steps": 4,
                        "validate_every_epochs": 1,
                        "save_every_samples": 5000,
                        "overfit_manifest": "manifest.jsonl",
                        "render_validation": True,
                    },
                    "samples_per_epoch": 150,
                },
                {
                    "event": "train",
                    "step": 1,
                    "completed_samples": 4,
                    "effective_batch": 4,
                    "loss": 2.0,
                    "seconds": 20.0,
                    "optimizer_s": 0.2,
                    "peak_allocated_gib": 51.0,
                    "group_grad_norms": {"lora": 0.5, "oaca": 0.25},
                    "utility_first_update": {"delta_norm": 0.01},
                    "oaca_first_update": {"delta_norm": 0.02},
                    "samples": [
                        {
                            "subset": "121f",
                            "stride": 1,
                            "read_s": 1.0,
                            "vae_s": 2.0,
                            "forward_s": 3.0,
                            "backward_s": 4.0,
                            "decoded_rgb_frames": 121,
                            "vae_input_frames": 121,
                        },
                        {
                            "subset": "longvideos",
                            "stride": 6,
                            "read_s": 2.0,
                            "vae_s": 7.0,
                            "forward_s": 4.0,
                            "backward_s": 9.0,
                            "decoded_rgb_frames": 961,
                            "vae_input_frames": 1982,
                            "utility_signals": {"attention_bias": {"abs_mean": 0.001}},
                            "oaca_signals": {"delta_v_rms": 0.25},
                            "losses": {"loss_fm": 1.0},
                        },
                    ],
                },
                {
                    "event": "validation",
                    "epoch": 1,
                    "completed_samples": 150,
                    "loss": 1.5,
                    "validation_s": 30.0,
                },
            ],
            suffix='{"event":',
        )
        result = monitor.summarize(experiment)
        stage = result["stages"]["stage1"]
        self.assertEqual(result["status"], "stage1")
        self.assertEqual(stage["samples"], {"completed": 150, "per_epoch": 150, "total": 1500})
        self.assertEqual(
            stage["updates"],
            {"completed": 1, "logged": 1, "per_epoch": 38, "total": 380},
        )
        self.assertEqual(stage["effective_batch"]["configured"], 4)
        self.assertEqual(stage["eta"]["sample_seconds"], 5.0)
        self.assertEqual(stage["eta"]["source"], "current_run")
        self.assertEqual(stage["eta"]["seconds"], 7125.0)
        self.assertEqual(
            stage["eta"]["remaining"],
            {"samples": 1350, "validations": 10, "renders": 11, "checkpoints": 10},
        )
        self.assertEqual(stage["eta"]["estimated_epoch_seconds"], 787.0)
        self.assertEqual(stage["loss"]["latest"], 2.0)
        self.assertEqual(stage["validation"]["latest"], {"epoch": 1, "key": "loss", "value": 1.5})
        self.assertEqual(stage["costs"]["by_source"]["short"]["vae_s"]["mean"], 2.0)
        self.assertEqual(stage["costs"]["by_stride"]["6"]["vae_input_frames"]["mean"], 1982.0)
        self.assertEqual(stage["gpu_memory_gib"]["peak_allocated_gib"], 51.0)
        self.assertEqual(stage["utility"]["first_update"], {"delta_norm": 0.01})
        self.assertEqual(stage["utility"]["latest_signals"]["attention_bias"]["abs_mean"], 0.001)
        self.assertEqual(stage["gradients"]["oaca"]["latest"], 0.25)
        self.assertEqual(stage["oaca"]["first_update"], {"delta_norm": 0.02})
        self.assertEqual(stage["oaca"]["latest_signals"], {"delta_v_rms": 0.25})
        self.assertEqual(stage["stability"], {"failures": [], "nonfinite_records": 0})
        self.assertEqual(stage["invalid_or_partial_records"], 1)
        self.assertEqual(result["stages"]["stage2"]["status"], "pending")

    def test_watch_writes_resource_log_and_atomic_summary_until_pid_exits(self) -> None:
        experiment = self.root / "outputs/experiment"
        snapshots = iter(
            (
                {
                    "process_alive": True,
                    "cpu_rss_gib": 1.0,
                    "gpu": {"memory_used_mib": 10.0},
                },
                {
                    "process_alive": False,
                    "cpu_rss_gib": 0.0,
                    "gpu": {"memory_used_mib": 0.0},
                },
            )
        )
        sleeps: list[float] = []
        monitor.watch(
            experiment,
            123,
            0,
            0.01,
            snapshot=lambda _pid, _gpu: next(snapshots),
            sleep=sleeps.append,
        )
        resource_rows = [json.loads(line) for line in (experiment / "monitor/resources.jsonl").read_text().splitlines()]
        summary = json.loads((experiment / "monitor/summary.json").read_text())
        self.assertEqual([row["process_alive"] for row in resource_rows], [True, False])
        self.assertFalse(summary["resource"]["current"]["process_alive"])
        self.assertEqual(summary["resource"]["cpu_rss_gib"]["max"], 1.0)
        self.assertEqual(summary["resource"]["gpu"]["memory_used_mib"]["max"], 10.0)
        self.assertEqual(sleeps, [0.01])
        self.assertFalse(any(path.name.startswith(".summary") for path in (experiment / "monitor").iterdir()))

    def test_resource_snapshot_sums_supervisor_and_descendant_rss(self) -> None:
        with (
            patch.object(monitor, "_process_tree", return_value=([10, 11, 12], 3 * 2**30, True)),
            patch.object(monitor, "_gpu", return_value={"memory_used_mib": 1024.0}),
        ):
            result = monitor.resource_snapshot(10, 0)
        self.assertEqual(result["processes"], [10, 11, 12])
        self.assertEqual(result["cpu_rss_gib"], 3.0)
        self.assertTrue(result["process_alive"])

    def test_record_appends_snapshot_and_publishes_summary(self) -> None:
        experiment = self.root / "outputs/experiment"
        resource = {
            "process_alive": True,
            "cpu_rss_gib": 2.0,
            "gpu": {"memory_used_mib": 20.0},
        }
        monitor.record(experiment, resource)
        rows = [json.loads(line) for line in (experiment / "monitor/resources.jsonl").read_text().splitlines()]
        summary = json.loads((experiment / "monitor/summary.json").read_text())
        self.assertEqual(rows, [resource])
        self.assertEqual(summary["resource"]["current"], resource)
        self.assertEqual(summary["resource"]["cpu_rss_gib"]["max"], 2.0)

    def test_current_runner_duration_keys_override_seed_estimates(self) -> None:
        experiment = self.root / "outputs/experiment"
        _write(
            experiment / "stage1/train.jsonl",
            [
                {"event": "setup", "samples_per_epoch": 150, "config": {"epochs": 10}},
                {"event": "validation", "epoch": 1, "validation_s": 12.0},
                {"event": "render", "epoch": 1, "seconds": 3.0},
                {"event": "checkpoint", "epoch": 1, "checkpoint_s": 4.0},
            ],
        )
        durations = monitor.summarize(experiment)["stages"]["stage1"]["eta"]["durations"]
        self.assertEqual(durations["validation_seconds"], 12.0)
        self.assertEqual(durations["render_seconds"], 3.0)
        self.assertEqual(durations["checkpoint_seconds"], 4.0)

    def test_render_summary_exposes_oaca_architecture_and_inference_diagnostics(
        self,
    ) -> None:
        experiment = self.root / "outputs/experiment"
        spec = {"architecture": "hicod_oaca", "version": 1, "oaca": {"mode": "v_only"}}
        stats = {"maximum_total_tokens": 123, "oaca": {"0": {"delta_v_rms": 0.1}}}
        _write(
            experiment / "stage2/train.jsonl",
            [
                {"event": "setup", "samples_per_epoch": 1, "config": {"epochs": 1}},
                {
                    "event": "render",
                    "epoch": 0,
                    "samples": [{"id": "a", "stage2_spec": spec, "inference_stats": stats}],
                },
            ],
        )
        renders = monitor.summarize(experiment)["stages"]["stage2"]["renders"]
        self.assertEqual(renders["inference_samples"], 1)
        self.assertEqual(renders["latest_stage2_spec"], spec)
        self.assertEqual(renders["latest_inference_stats"], stats)

    def test_resume_discards_superseded_steps_and_their_measurements(self) -> None:
        experiment = self.root / "outputs/experiment"
        config = {"epochs": 3, "batch_size": 1, "gradient_accumulation_steps": 2}
        _write(
            experiment / "stage1/train.jsonl",
            [
                {
                    "event": "setup",
                    "resumed_step": 0,
                    "samples_per_epoch": 4,
                    "config": config,
                },
                {
                    "event": "train",
                    "step": 1,
                    "completed_samples": 2,
                    "effective_batch": 2,
                    "seconds": 2,
                    "loss": 1,
                },
                {
                    "event": "train",
                    "step": 2,
                    "completed_samples": 4,
                    "effective_batch": 2,
                    "seconds": 2,
                    "loss": 2,
                },
                {"event": "checkpoint", "step": 4, "epoch": 2, "completed_samples": 8},
                {
                    "event": "validation",
                    "step": 4,
                    "epoch": 2,
                    "completed_samples": 8,
                    "loss": 2,
                },
                {
                    "event": "render",
                    "epoch": 2,
                    "samples": [{"id": "kept"}],
                    "seconds": 1,
                },
                {
                    "event": "train",
                    "step": 5,
                    "completed_samples": 10,
                    "effective_batch": 2,
                    "seconds": 200,
                    "loss": 99,
                },
                {
                    "event": "train",
                    "step": 6,
                    "completed_samples": 12,
                    "effective_batch": 2,
                    "seconds": 200,
                    "loss": 99,
                },
                {
                    "event": "setup",
                    "resumed_step": 4,
                    "samples_per_epoch": 4,
                    "config": config,
                },
                {
                    "event": "train",
                    "step": 5,
                    "completed_samples": 10,
                    "effective_batch": 2,
                    "seconds": 4,
                    "loss": 3,
                },
            ],
        )
        stage = monitor.summarize(experiment)["stages"]["stage1"]
        self.assertEqual(stage["samples"]["completed"], 10)
        self.assertEqual(stage["updates"]["completed"], 5)
        self.assertEqual(stage["updates"]["logged"], 3)
        self.assertEqual(stage["loss"]["max"], 3.0)
        self.assertEqual(stage["eta"]["sample_seconds"], 8 / 6)
        self.assertEqual(stage["superseded_records"], 3)
        self.assertEqual(stage["renders"]["successful_samples"], 1)

    def test_completion_requires_checkpoint_validation_and_render_in_either_order(
        self,
    ) -> None:
        experiment = self.root / "outputs/experiment"
        config = {
            "epochs": 1,
            "batch_size": 1,
            "gradient_accumulation_steps": 2,
            "render_validation": True,
        }
        setup = {
            "event": "setup",
            "resumed_step": 0,
            "samples_per_epoch": 4,
            "config": config,
        }
        checkpoint = {
            "event": "checkpoint",
            "step": 2,
            "epoch": 1,
            "completed_samples": 4,
        }
        validation = {
            "event": "validation",
            "step": 2,
            "epoch": 1,
            "completed_samples": 4,
            "loss": 1,
        }
        skipped = {"id": "skip", "reason": "ffmpeg", "signal": 7, "returncode": -7}
        render = {
            "event": "render",
            "epoch": 1,
            "samples": [{"id": "success"}],
            "skipped": [skipped],
            "seconds": 1,
        }
        for index, ordered in enumerate(([checkpoint, validation, render], [validation, render, checkpoint])):
            with self.subTest(order=index):
                _write(experiment / "stage1/train.jsonl", [setup, *ordered])
                stage = monitor.summarize(experiment)["stages"]["stage1"]
                self.assertEqual(stage["status"], "completed")
                self.assertEqual(
                    stage["completion"],
                    {
                        "checkpoint": True,
                        "validation": True,
                        "render": True,
                        "ready": True,
                    },
                )
                self.assertEqual(stage["renders"]["successful_samples"], 1)
                self.assertEqual(stage["renders"]["skipped_samples"], 1)
                self.assertEqual(stage["renders"]["latest_skipped"], skipped)

        _write(experiment / "stage1/train.jsonl", [setup, checkpoint])
        stage = monitor.summarize(experiment)["stages"]["stage1"]
        self.assertEqual(stage["status"], "running")
        self.assertFalse(stage["completion"]["validation"])
        self.assertFalse(stage["completion"]["render"])
        self.assertFalse(stage["completion"]["ready"])

    def test_resume_pending_phase_removes_only_same_step_postprocessing(self) -> None:
        experiment = self.root / "outputs/experiment"
        config = {
            "epochs": 3,
            "batch_size": 1,
            "gradient_accumulation_steps": 2,
            "render_validation": True,
        }
        prefix = [
            {
                "event": "setup",
                "resumed_step": 0,
                "samples_per_epoch": 4,
                "config": config,
            },
            {"event": "checkpoint", "step": 2, "epoch": 1, "completed_samples": 4},
            {
                "event": "validation",
                "step": 2,
                "epoch": 1,
                "completed_samples": 4,
                "loss": 1,
            },
            {"event": "render", "epoch": 1, "samples": [{"id": "epoch1"}]},
            {"event": "checkpoint", "step": 4, "epoch": 2, "completed_samples": 8},
            {
                "event": "validation",
                "step": 4,
                "epoch": 2,
                "completed_samples": 8,
                "loss": 2,
            },
            {"event": "render", "epoch": 2, "samples": [{"id": "epoch2"}]},
        ]
        for pending_validation, expected_validations in ((True, 1), (False, 2)):
            with self.subTest(pending_validation=pending_validation):
                _write(
                    experiment / "stage1/train.jsonl",
                    [
                        *prefix,
                        {
                            "event": "setup",
                            "resumed_step": 4,
                            "pending_validation": pending_validation,
                            "pending_render": not pending_validation,
                            "samples_per_epoch": 4,
                            "config": config,
                        },
                    ],
                )
                stage = monitor.summarize(experiment)["stages"]["stage1"]
                self.assertEqual(stage["validation"]["count"], expected_validations)
                self.assertEqual(stage["renders"]["count"], 1)
                self.assertEqual(stage["renders"]["successful_samples"], 1)
                self.assertEqual(stage["renders"]["skipped_samples"], 0)

    def test_supervisor_failure_overrides_pending_logs_and_is_preserved(self) -> None:
        experiment = self.root / "outputs/experiment"
        status = {
            "status": "failed",
            "stage": "stage1",
            "pid": 9,
            "error": "startup checkpoint mismatch",
        }
        (experiment / "status.json").write_text(json.dumps(status))
        result = monitor.summarize(experiment)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["supervisor"], status)
        self.assertEqual(
            result["stages"]["stage1"]["eta"]["source"],
            "outputs/experiment/estimate.json",
        )

    def test_estimate_is_optional_and_does_not_search_other_outputs(self) -> None:
        experiment = self.root / "outputs/experiment"
        (experiment / "estimate.json").unlink()
        other = self.root / "outputs/verify_mixed_elsewhere/art"
        other.mkdir(parents=True)
        (other / "stage1.json").write_text(json.dumps({"seconds": 1, "effective_batch": 1}))
        result = monitor.summarize(experiment)
        self.assertEqual(result["stages"]["stage1"]["eta"]["source"], "unavailable")
        self.assertIsNone(result["eta_seconds"])


if __name__ == "__main__":
    unittest.main()
