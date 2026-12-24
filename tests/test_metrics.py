"""Telemetry contracts for the shared-backbone Stage 2 architecture."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import yaml
from ltx_core.types import VIDEO_SCALE_FACTORS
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

    def test_cached_validation_render_uses_its_fixed_mask_and_original_timeline(self):
        from training import render
        from training.stage2.source_cache import CachedSample

        sample = Mock(spec=CachedSample, subset="longvideos", id="clip")
        model = Mock(device=torch.device("cpu"), scale_factors=VIDEO_SCALE_FACTORS)
        cached = torch.rand(8, 17, 4, 3)
        metadata = {"bbox_latent": (3, 4, 6, 8), "canvas_size": (768, 768), "fps": 24}
        with (
            patch("training.stage2.validation.cases_for", return_value=[Mock(mask_slot=1)]),
            patch.object(render, "read_ground_truth", return_value=(torch.empty(0, 18), 132, 17)),
            patch.object(render, "read_text_features", return_value={}),
            patch.object(render, "training_context", return_value=(None, None)),
            patch.object(render, "load_observation", return_value=(cached, metadata)) as lookup,
            patch.object(render, "read_active_crops", side_effect=AssertionError("decoded RGB for conditioning")),
            patch.object(render, "encode_active_crops", side_effect=AssertionError("re-encoded cached source")),
        ):
            draw = render._stage2_render_draw(sample, {})
            example = render._prepare_stage2_render(model, sample, draw)
        lookup.assert_called_once_with(sample, 1, tuple(range(17)))
        self.assertEqual(example.bank.box, (4, 3, 8, 6))
        self.assertEqual(example.bank.observed_frames, 17)
        torch.testing.assert_close(example.bank.latent, cached, rtol=0, atol=0)

    def test_full_rgb_stage2_render_reuses_training_mask_and_whole_time_encoder(self):
        from training import render
        from training.index import Sample
        from training.masking import observation_slot_mask

        cfg = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        sample = Mock(spec=Sample, subset="longvideos", id="clip", video=Path("clip.mp4"))
        plan = Mock(mask_slot=2, seed=223)
        model = Mock(device=torch.device("cpu"), scale_factors=VIDEO_SCALE_FACTORS)
        expected = observation_slot_mask(sample.subset, sample.id, plan.mask_slot, cfg["seed"], cfg["spatial_mask"])
        x1, y1, x2, y2 = expected["bbox_latent"]
        observed = torch.rand(8, 17, y2 - y1, x2 - x1)
        rgb = torch.empty(0, dtype=torch.uint8)

        def read_pixels(source, metadata, frames):
            self.assertIs(source, sample)
            self.assertEqual(metadata["bbox_latent"], expected["bbox_latent"])
            self.assertEqual(frames, 132)
            metadata.update(frames=frames, fps=24)
            return rgb

        with (
            patch("training.stage2.validation.cases_for", return_value=[plan]),
            patch.object(render, "read_ground_truth", return_value=(torch.empty(0, 18), 132, 17)),
            patch.object(render, "read_text_features", return_value={}),
            patch.object(render, "training_context", return_value=(None, None)),
            patch.object(render, "read_full_observation", side_effect=read_pixels),
            patch.object(render, "encode_full_observation", return_value=observed) as encode,
            patch.object(render, "read_active_crops", side_effect=AssertionError("used legacy RGB crops")),
        ):
            draw = render._stage2_render_draw(sample, cfg)
            example = render._prepare_stage2_render(model, sample, draw)
        encode.assert_called_once_with(model, rgb)
        self.assertEqual(example.bank.box, (y1, x1, y2, x2))
        self.assertEqual(example.bank.original_ids, tuple(range(17)))
        torch.testing.assert_close(example.bank.latent, observed, rtol=0, atol=0)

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

    def test_monitor_reports_qkv_mrs_from_the_root_and_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiment = root / "outputs/v3"
            run = experiment / "stage2/qkv_mrs"
            run.mkdir(parents=True)
            cfg = {"stage": "stage2", "epochs": 1, "oaca": {"mode": "qkv"}, "loss": {"mrs_weight": 0.1}}
            records = [
                {"event": "setup", "samples_per_epoch": 2, "validation_after_samples": [], "config": cfg},
                {
                    "event": "train",
                    "updated": True,
                    "step": 1,
                    "completed_samples": 2,
                    "effective_batch": 2,
                    "loss": 1.7,
                    "group_grad_norms": {"mrs": 0.25},
                    "samples": [
                        {"losses": {"trainable": 1, "loss_fm": 1, "loss_train": 1.4, "mrs_valid_tokens": 7, "mrs": 4}},
                        {"losses": {"trainable": 1, "loss_fm": 2, "loss_train": 2, "mrs_valid_tokens": 0, "mrs": None}},
                        {"losses": {"trainable": 0, "loss_fm": 9, "loss_train": 9, "mrs_valid_tokens": 3, "mrs": 9}},
                    ],
                },
                {"event": "checkpoint", "step": 1, "completed_samples": 2},
            ]
            (run / "train.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
            with patch.object(monitor, "ROOT", root):
                rooted = monitor.summarize(experiment)
                direct = monitor.summarize(run)
                custom = root / "outputs/my-run"
                custom.mkdir()
                (custom / "config.yaml").write_text(yaml.safe_dump(cfg))
                self.assertEqual(set(monitor.summarize(custom)["runs"]), {"stage2/qkv_mrs"})
        self.assertEqual(rooted["runs"], direct["runs"])
        self.assertEqual(set(rooted["runs"]), {"stage2/qkv_mrs"})
        self.assertEqual(rooted["status"], "completed")
        report = rooted["runs"]["stage2/qkv_mrs"]
        self.assertEqual(report["mode"], "qkv")
        self.assertEqual(report["mrs_weight"], 0.1)
        self.assertEqual(report["gradients"]["mrs"]["latest"], 0.25)
        self.assertEqual(report["oaca"]["observed_group_updates"]["mrs"], 1)
        self.assertEqual(report["loss"]["latest"], 1.7)
        self.assertEqual(report["fm_loss_per_sample"]["mean"], 1.5)
        self.assertEqual(report["total_loss_per_sample"]["mean"], 1.7)
        self.assertEqual(report["mrs_loss_per_sample"]["count"], 1)
        self.assertEqual(report["mrs_loss_per_sample"]["mean"], 4.0)
        self.assertEqual(report["mrs_loss_per_sample"]["valid_tokens"], 7)

    def test_monitor_distinguishes_mcd_from_fm_and_keeps_eligible_paired_losses(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        experiment = root / "outputs/compare"
        run = experiment / "stage2/qkv_mcd_next_active"
        run.mkdir(parents=True)
        config = {
            "stage": "stage2",
            "epochs": 1,
            "oaca": {"mode": "qkv", "reference_policy": "next_active"},
            "loss": {"mode": "fm_mcd", "mcd_weight": 0.005, "mcd_tau": 0.01, "mcd_residual_scale": 1.0},
        }
        records = [
            {"event": "setup", "config": config, "samples_per_epoch": 2},
            {
                "event": "train", "step": 1, "effective_batch": 2, "completed_samples": 2,
                "samples": [
                    {"losses": {"trainable": 1, "loss_fm": 1.25, "loss_total": 1.2475, "loss_mcd": -0.5,
                                "center_fm": 1.1, "full_fm": 0.9, "center_minus_full": 0.2}},
                    {"losses": {"trainable": 1, "loss_fm": 2, "loss_total": 2, "loss_mcd": 0, "full_fm": None}},
                ],
            },
        ]
        with patch.object(monitor, "ROOT", root):
            self.assertEqual(monitor._run_identity(run)[0], "stage2/qkv_mcd_next_active")
            (run / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
            report = monitor.summarize(experiment)["runs"]["stage2/qkv_mcd_next_active"]
            self.assertEqual(report, monitor.summarize(run)["runs"]["stage2/qkv_mcd_next_active"])
        self.assertEqual(report["loss_mode"], "fm_mcd")
        self.assertEqual(report["mcd_weight"], 0.005)
        self.assertEqual(report["mcd_loss_per_sample"]["mean"], -0.5)
        self.assertEqual(report["paired_memory_per_sample"]["full_fm"]["count"], 1)
        self.assertEqual(report["paired_memory_per_sample"]["full_fm"]["mean"], 0.9)
        self.assertEqual(report["fm_loss_per_sample"]["mean"], 1.625)
        self.assertAlmostEqual(report["total_loss_per_sample"]["mean"], 1.62375)
        self.assertNotIn("mrs", report["gradients"])

    def test_completed_legacy_experiment_keeps_its_three_planned_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiment = root / "outputs/legacy"
            planned = {"stage1", "stage2/v_only", "stage2/qkv"}
            for label in planned:
                run = experiment / label
                run.mkdir(parents=True)
                stage, _, mode = label.partition("/")
                cfg = {"stage": stage, "epochs": 1}
                if mode:
                    cfg["oaca"] = {"mode": mode}
                records = [
                    {"event": "setup", "samples_per_epoch": 1, "validation_after_samples": [], "config": cfg},
                    {"event": "checkpoint", "step": 1, "completed_samples": 1},
                ]
                (run / "train.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
            with patch.object(monitor, "ROOT", root):
                rooted = monitor.summarize(experiment)
                direct = monitor.summarize(experiment / "stage2/qkv")
        self.assertEqual(set(rooted["runs"]), planned)
        self.assertEqual(rooted["status"], "completed")
        self.assertEqual(set(direct["runs"]), {"stage2/qkv"})
        self.assertNotIn("mrs", direct["runs"]["stage2/qkv"]["gradients"])
        self.assertNotIn("mrs_loss_per_sample", direct["runs"]["stage2/qkv"])

    def test_monitor_discovers_next_active_fm_and_mrs_runs_with_their_saved_policy(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        experiment = root / "outputs/compare"
        for name, mode, weight in (("qkv_mrs_next_active", "qkv", 0.1), ("v_only_next_active", "v_only", 0.0)):
            run = experiment / "stage2" / name
            run.mkdir(parents=True)
            cfg = {
                "stage": "stage2",
                "epochs": 1,
                "oaca": {"mode": mode, "reference_policy": "next_active"},
                "loss": {"type": "masked_flow_matching", "mrs_weight": weight},
            }
            losses = {"trainable": 1, "loss_fm": 1.0, "loss_train": 1.0 + 2 * weight}
            if weight:
                losses.update(mrs=2.0, mrs_valid_tokens=4)
            records = [
                {"event": "setup", "config": cfg, "samples_per_epoch": 1, "validation_after_samples": []},
                {
                    "event": "train",
                    "updated": True,
                    "step": 1,
                    "completed_samples": 1,
                    "effective_batch": 1,
                    "samples": [{"losses": losses}],
                    "group_grad_norms": {"mrs": 0.25} if weight else {},
                },
                {"event": "checkpoint", "step": 1, "completed_samples": 1},
            ]
            (run / "train.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
        with patch.object(monitor, "ROOT", root):
            rooted = monitor.summarize(experiment)["runs"]
            self.assertEqual(set(rooted), {"stage2/qkv_mrs_next_active", "stage2/v_only_next_active"})
            for key, summary in rooted.items():
                direct = monitor.summarize(experiment / key)["runs"]
                self.assertEqual(direct, {key: summary})
                self.assertEqual(summary["reference_policy"], "next_active")
            fm = rooted["stage2/v_only_next_active"]
            mrs = rooted["stage2/qkv_mrs_next_active"]
            self.assertEqual((fm["mode"], mrs["mode"]), ("v_only", "qkv"))
            self.assertNotIn("mrs_loss_per_sample", fm)
            self.assertEqual(mrs["mrs_weight"], 0.1)
            self.assertEqual(mrs["mrs_loss_per_sample"]["mean"], 2.0)
            self.assertEqual(mrs["mrs_loss_per_sample"]["valid_tokens"], 4)
            self.assertEqual(mrs["gradients"]["mrs"]["latest"], 0.25)


if __name__ == "__main__":
    unittest.main()
