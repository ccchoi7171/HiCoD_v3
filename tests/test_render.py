"""CPU contracts for process-isolated validation rendering."""

from __future__ import annotations

import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from ltx_core.types import VIDEO_SCALE_FACTORS

from training.render import (
    RenderChildError,
    _ChildFailure,
    _decode_in_child,
    _failure,
    _pixel_mask,
    _prepare_stage2_render,
    _stage2_render_draw,
    render_validation,
)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.scale_factors = VIDEO_SCALE_FACTORS
        self.oaca_marker = torch.nn.Linear(1, 1)


class RenderValidationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.model = _Model().train()
        self.metadata = {
            "generation_mask": torch.ones((24, 24), dtype=torch.bool),
            "mask_type": "All Directions",
            "actual_generation_ratio": 1.0,
            "bbox_pixel": [0, 0, 32, 32],
        }
        bank = SimpleNamespace(box=(0, 0, 1, 1), latent=torch.zeros((1, 1, 1, 1)), num_frames=1)
        self.example = SimpleNamespace(bank=bank, text=(torch.empty(1), torch.empty(1)))

    def _sample(self, identifier: str, subset: str = "121f"):
        video = self.root / f"{identifier}.mp4"
        video.touch()
        return SimpleNamespace(subset=subset, split="validation", id=identifier, video=video)

    def _config(self, **values):
        return {
            "seed": 7,
            "base_config": "configs/base.yaml",
            "device": "cpu",
            "precision": "fp32",
            "sampling": {"active_count": 16},
            "hierarchical": _hierarchy(),
            **values,
        }

    def _run(self, samples, side_effect, *, prepare_effect=None, epoch=2, **config):
        seen = []

        def read(_sample, settings, *, epoch, repeat):
            seen.append((settings["active_count"], epoch, repeat))
            return SimpleNamespace(metadata=self.metadata)

        def stage2_draw(sample, _settings):
            seen.append(("stage2_draw", sample.subset))
            return SimpleNamespace(metadata=self.metadata)

        def denoise(_model, _bank, *_args, **_kwargs):
            generator = _args[-2]
            seen.append(generator.initial_seed())
            _kwargs["stats"].update({"maximum_total_tokens": 123})
            return torch.zeros((1, 1, 1, 1, 1))

        def prepare_stage2(_model, sample, _draw):
            seen.append(("stage2", sample.subset))
            return self.example

        def resolve(value):
            if value == ".":
                return self.root
            path = Path(value)
            return path if path.is_absolute() else self.root / path

        prepare_patch = (
            patch("training.render.prepare", return_value=self.example)
            if prepare_effect is None
            else patch("training.render.prepare", side_effect=prepare_effect)
        )
        with (
            patch("training.render.read_draw", side_effect=read),
            patch("training.render._stage2_render_draw", side_effect=stage2_draw),
            prepare_patch,
            patch("training.render._prepare_stage2_render", side_effect=prepare_stage2),
            patch("training.render.denoise_joint", side_effect=denoise),
            patch("training.render._decode_in_child", side_effect=side_effect),
            patch("training.render.cleanup_accelerator_memory"),
            patch("training.render.project_path", side_effect=resolve),
        ):
            return render_validation(self.model, samples, self._config(**config), self.root, epoch), seen

    def test_pixel_mask_expands_exact_latent_cells(self):
        mask = torch.zeros((24, 24), dtype=torch.bool)
        mask[1, 2] = True
        expanded = _pixel_mask(mask, (32, 32), (768, 768))
        self.assertEqual(expanded.sum().item(), 32 * 32)
        self.assertTrue(expanded[32:64, 64:96].all())
        with self.assertRaisesRegex(ValueError, "align"):
            _pixel_mask(mask, (32, 32), (512, 768))

    def test_partial_success_records_sigbus_and_continues(self):
        samples = [self._sample(value) for value in ("a", "b", "c")]
        success = lambda identifier: {
            "status": "ok",
            "id": identifier,
            "output": f"outputs/{identifier}.mp4",
            "frames": 121,
            "fps": 24.0,
            "generated_pixels_per_frame": 1,
            "generated_rgb_mse": 0.25,
            "generated_rgb_psnr": 6.0,
            "max_observed_rgb_error": 0.0,
        }
        failure = _failure("b", "bus error", returncode=-7)
        report, seen = self._run(
            samples,
            [success("a"), failure, success("c")],
            overfit_manifest="outputs/run/manifest.json",
            _validation_id="fixed-three",
        )
        self.assertTrue(self.model.training)
        self.assertEqual([row["id"] for row in report["samples"]], ["a", "c"])
        self.assertEqual(report["skipped"][0]["signal"], "SIGBUS")
        self.assertEqual(report["policy"], "skip")
        self.assertFalse(report["stopped"])
        self.assertIsNone(report["stop_reason"])
        self.assertEqual(report["validation_id"], "fixed-three")
        self.assertEqual(report["mean_generated_rgb_mse"], 0.25)
        self.assertEqual(len(seen), 6)
        stored = json.loads((self.root / "validation/epoch_002/summary.json").read_text())
        self.assertEqual(stored["skipped"][0]["returncode"], -7)

    def test_fixed_draw_seed_and_parent_rng_are_epoch_independent(self):
        sample = self._sample("a")
        child = {
            "status": "ok",
            "id": "a",
            "output": "outputs/a.mp4",
            "frames": 121,
            "fps": 24.0,
            "generated_pixels_per_frame": 1,
            "generated_rgb_mse": 0.25,
            "generated_rgb_psnr": 6.0,
            "max_observed_rgb_error": 0.0,
        }
        python_outer = random.getstate()
        torch_outer = torch.random.get_rng_state()
        self.addCleanup(random.setstate, python_outer)
        self.addCleanup(torch.random.set_rng_state, torch_outer)
        random.seed(1234)
        torch.manual_seed(5678)
        python_before = random.getstate()
        torch_before = torch.random.get_rng_state().clone()
        first, first_seen = self._run([sample], [child], epoch=2)
        self.assertEqual(random.getstate(), python_before)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_before))
        second, second_seen = self._run([sample], [child], epoch=3)
        self.assertEqual(first["samples"][0]["seed"], second["samples"][0]["seed"])
        self.assertEqual(first_seen[0], (16, -1, 0))
        self.assertEqual(second_seen[0], (16, -1, 0))
        self.assertEqual(random.getstate(), python_before)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_before))

    def test_oaca_architecture_and_inference_stats_are_persisted(self):
        spec = {
            "architecture": "hicod_oaca",
            "version": 1,
            "base": {"backbone": "test"},
            "hierarchical": _hierarchy(),
            "stage1": {"path": "outputs/v2/stage1/best.safetensors", "sha256": "0" * 64},
            "oaca": {"mode": "v_only"},
        }
        self.model.stage2_spec = spec
        self.model.eval()
        self.model.oaca_marker.train()
        child = {
            "status": "ok",
            "id": "a",
            "output": "outputs/a.mp4",
            "frames": 121,
            "fps": 24.0,
            "generated_pixels_per_frame": 1,
            "generated_rgb_mse": 0.25,
            "generated_rgb_psnr": 6.0,
            "max_observed_rgb_error": 0.0,
        }
        report, seen = self._run(
            [self._sample("a"), self._sample("long", "longvideos")],
            [child, {**child, "id": "long"}],
            stage="stage2",
        )
        self.assertEqual(report["stage2_spec"], spec)
        self.assertEqual(report["samples"][0]["stage2_spec"], spec)
        self.assertEqual(report["samples"][0]["inference_stats"], {"maximum_total_tokens": 123})
        self.assertEqual(
            [value for value in seen if isinstance(value, tuple) and value[0] == "stage2"],
            [("stage2", "121f"), ("stage2", "longvideos")],
        )
        self.assertFalse(any(isinstance(value, tuple) and value[:1] == (16,) for value in seen))
        self.assertFalse(self.model.training)
        self.assertTrue(self.model.oaca_marker.training)
        stored = json.loads((self.root / "validation/epoch_002/a.json").read_text())
        self.assertEqual(stored["stage2_spec"]["architecture"], "hicod_oaca")

    def test_stage2_preparation_encodes_every_original_id_without_gt(self):
        metadata = {
            "bbox_latent": [0, 0, 1, 1],
            "bbox_pixel": [0, 0, 32, 32],
            "sample_id": "long",
            "fps": 24,
            "canvas_size": [768, 768],
        }
        draw = SimpleNamespace(
            metadata=metadata,
            info={"valid": 20, "frames": 153, "cache_latent_count": 20},
            features={"cached": torch.ones(1)},
        )
        sample = self._sample("long", "longvideos")
        observed = torch.zeros((1, 20, 1, 1))
        text = (torch.ones(1), torch.ones(1, dtype=torch.long))
        with (
            patch("training.render.read_active_crops", return_value=[object()]) as read,
            patch("training.render.encode_active_crops", return_value=observed),
            patch("training.render.training_context", return_value=text) as context,
        ):
            example = _prepare_stage2_render(self.model, sample, draw)
        read.assert_called_once_with(sample.video, metadata, tuple(range(20)), 20, fixed_length=False)
        context.assert_called_once_with(self.model, draw.features, drop_caption=False, empty_prompt=None)
        self.assertEqual(example.bank.num_frames, 20)
        self.assertEqual(example.bank.original_ids, tuple(range(20)))
        self.assertIs(example.text, text)

    def test_stage2_draw_replays_validation_seed_and_cache_timeline(self):
        sample = SimpleNamespace(
            subset="longvideos",
            id="long",
            assert_unchanged=lambda: None,
        )
        plan = SimpleNamespace(seed=99)
        mask = {"bbox_latent": [0, 0, 1, 1]}
        features = {"cached": torch.ones(1)}
        cached = torch.empty((128, 21, 24, 24), dtype=torch.bfloat16)

        def fixed_mask(rng, _config):
            expected = random.Random("mask/7/99/longvideos/long/1")
            self.assertEqual(rng.random(), expected.random())
            return mask

        with (
            patch("training.render.cases_for", return_value=[plan]),
            patch("training.render.sample_mask", side_effect=fixed_mask),
            patch("training.render._read_gt", return_value=(cached, 160, 20)) as read_gt,
            patch("training.render._read_text", return_value=features),
        ):
            draw = _stage2_render_draw(sample, {"seed": 7, "spatial_mask": {}})
        read_gt.assert_called_once_with(sample)
        self.assertEqual(draw.info, {"valid": 20, "frames": 160, "cache_latent_count": 21})
        self.assertEqual(draw.metadata["sample_id"], "long")
        self.assertIs(draw.features, features)

    def test_all_timeouts_return_none_mean_and_clean_jobs(self):
        samples = [self._sample(value) for value in ("a", "b")]
        failures = [
            _failure(value, "VAE decode exceeded 1 seconds", timed_out=True, returncode=-15) for value in ("a", "b")
        ]
        report, _ = self._run(
            samples,
            failures,
            overfit_manifest="outputs/run/manifest.json",
            render_timeout=1,
        )
        self.assertEqual(report["samples"], [])
        self.assertEqual(len(report["skipped"]), 2)
        self.assertIsNone(report["mean_generated_rgb_mse"])
        self.assertFalse(any((self.root / ".render_jobs").iterdir()))

    def test_stop_policy_writes_summary_then_raises(self):
        sample = self._sample("a")
        with self.assertRaises(RenderChildError):
            self._run(
                [sample],
                _failure("a", "decoder error", returncode=1),
                render_on_error="stop",
            )
        stored = json.loads((self.root / "validation/epoch_002/summary.json").read_text())
        self.assertEqual(stored["policy"], "stop")
        self.assertTrue(stored["stopped"])
        self.assertEqual(stored["stop_reason"]["id"], "a")
        self.assertEqual(stored["samples"], [])
        self.assertEqual(stored["skipped"][0]["id"], "a")

    def test_critical_failure_is_never_skipped(self):
        sample = self._sample("a")
        error = _failure("a", "CUDA out of memory", returncode=1, exception_type="OutOfMemoryError")
        with self.assertRaises(RenderChildError):
            self._run([sample], error, overfit_manifest="outputs/run/manifest.json")
        stored = json.loads((self.root / "validation/epoch_002/summary.json").read_text())
        self.assertEqual(stored["policy"], "skip")
        self.assertTrue(stored["stopped"])
        self.assertEqual(stored["stop_reason"]["exception_type"], "OutOfMemoryError")
        self.assertEqual(stored["skipped"][0]["exception_type"], "OutOfMemoryError")

    def test_generic_parent_failure_skips_only_that_video(self):
        samples = [self._sample(value) for value in ("a", "b")]
        child = {
            "status": "ok",
            "id": "b",
            "output": "outputs/b.mp4",
            "frames": 121,
            "fps": 24.0,
            "generated_pixels_per_frame": 1,
            "generated_rgb_mse": 0.25,
            "generated_rgb_psnr": 6.0,
            "max_observed_rgb_error": 0.0,
        }
        report, _ = self._run(
            samples,
            [child],
            prepare_effect=[ValueError("bad cached example"), self.example],
            overfit_manifest="outputs/run/manifest.json",
        )
        self.assertEqual([row["id"] for row in report["samples"]], ["b"])
        self.assertEqual(report["skipped"][0]["id"], "a")
        self.assertEqual(report["skipped"][0]["exception_type"], "ValueError")
        self.assertFalse(report["stopped"])

    def test_failure_classification(self):
        bus = _failure("a", "bus", returncode=-7)
        self.assertFalse(bus.critical)
        self.assertEqual(bus.row["signal"], "SIGBUS")
        timeout = _failure("a", "timeout", timed_out=True)
        self.assertFalse(timeout.critical)
        self.assertTrue(timeout.row["timed_out"])
        terminated = _failure("a", "terminated", returncode=-15)
        self.assertTrue(terminated.critical)
        numeric = _failure("a", "non-finite RGB", exception_type="FloatingPointError")
        self.assertTrue(numeric.critical)
        self.assertFalse(_failure("a", "banana.mp4 could not be decoded").critical)
        self.assertTrue(_failure("a", "NaN in output").critical)
        self.assertTrue(_failure("a", "No space left on device").critical)

    def test_child_signal_is_preserved_and_unreported_exit_stops(self):
        for code in (-7, 1):
            workspace = self.root / f"child_{code}"
            workspace.mkdir()
            process = SimpleNamespace(communicate=lambda **_kwargs: ("", "decoder"), returncode=code)
            with (
                patch("training.render.subprocess.Popen", return_value=process) as launch,
                self.assertRaises(_ChildFailure) as raised,
            ):
                _decode_in_child({"id": "a"}, workspace, 1)
            self.assertEqual(raised.exception.row["returncode"], code)
            self.assertEqual(raised.exception.critical, code > 0)
            if code < 0:
                self.assertEqual(raised.exception.row["signal"], "SIGBUS")
            environment = launch.call_args.kwargs["env"]
            self.assertEqual({environment[k] for k in ("TMP", "TEMP", "TMPDIR")}, {str(workspace / "tmp")})

    def test_child_timeout_is_classified_after_process_cleanup(self):
        workspace = self.root / "child"
        workspace.mkdir()
        process = SimpleNamespace(
            communicate=lambda **_kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("decoder", 1)),
            returncode=-15,
        )
        with (
            patch("training.render.subprocess.Popen", return_value=process),
            patch("training.render._terminate_group") as terminate,
            self.assertRaises(_ChildFailure) as raised,
        ):
            _decode_in_child({"id": "a"}, workspace, 1)
        terminate.assert_called_once_with(process)
        self.assertTrue(raised.exception.row["timed_out"])
        self.assertFalse(raised.exception.critical)
        self.assertTrue((workspace / "tmp").is_dir())

    def test_rejects_non_short_or_empty_validation(self):
        with self.assertRaisesRegex(ValueError, "Short"):
            render_validation(self.model, [], self._config(), self.root, 0)
        sample = SimpleNamespace(subset="longvideos", split="validation")
        with self.assertRaisesRegex(ValueError, "Short"):
            render_validation(self.model, [sample], self._config(), self.root, 0)


def _hierarchy():
    return {
        "max_active_frames": 16,
        "window_size": 16,
        "window_overlap": 4,
        "insertion_interval": 8,
        "denoising_steps": 30,
        "noise_schedule": "linear",
        "blending": "linear_velocity",
        "prompt_sigma": 0.5,
    }


if __name__ == "__main__":
    unittest.main()
