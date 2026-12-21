"""Exercise both epoch loops through the real checkpoint files and optimizer restore."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

from training import sequence, trainer
from training.stage1 import runner as stage1
from training.stage2 import runner as stage2
from training.validation import checkpoint_progress


class ValidationRecoveryTests(unittest.TestCase):
    def test_stage1_final_epoch_restarts_only_unfinished_validation(self):
        self._interrupted_epoch(stage1)

    def test_stage2_final_epoch_restarts_only_unfinished_validation(self):
        self._interrupted_epoch(stage2)

    def _interrupted_epoch(self, runner):
        name = "stage1" if runner is stage1 else "stage2"
        cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / f"configs/{name}.yaml").read_text())
        cfg.update(epochs=1, batch_size=2, gradient_accumulation_steps=1, render_validation=True, device="cpu")
        if runner is stage2:
            cfg["sampling"]["short_per_long"] = 1.0
            base = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/base.yaml").read_text())["model"]
            hierarchical = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/inference.yaml").read_text())[
                "hierarchical"
            ]
        report = {"fingerprint": "tiny", "members": []}
        parameter = torch.nn.Parameter(torch.ones(1))
        model = SimpleNamespace(
            device=torch.device("cpu"),
            load_transformer=lambda: SimpleNamespace(
                get_base_model=lambda: SimpleNamespace(hicod_oaca=torch.nn.Linear(1, 1, bias=False))
            ),
            strategy_config=SimpleNamespace(lora=SimpleNamespace(model_dump_json=lambda: "{}")),
            stage2_spec=(
                {
                    "architecture": "hicod_oaca",
                    "version": 1,
                    "base": {key: base[key] for key in ("backbone", "revision", "patch_size", "model_path")},
                    "hierarchical": hierarchical,
                    "oaca": cfg["oaca"],
                    "stage1": {"path": "outputs/v2/stage1/best.safetensors", "sha256": "0" * 64},
                }
                if runner is stage2
                else None
            ),
        )
        calls = []

        def update(*args, **_kwargs):
            optimizer = args[2] if runner is stage1 else args[5]
            parameter.square().backward()
            optimizer.step()
            calls.append("update")
            return {
                "loss": 1.0,
                "grad_norm": 2.0,
                "samples": [],
                "effective_batch": 2,
                "skipped_draws": 0,
                "updated": True,
            }

        def train():
            if runner is stage1:
                samples = [SimpleNamespace(subset="121f")] * 2
                runner._train(cfg, model, [parameter], None, samples, [], report, output)
            else:
                index = {("long/0", 100, "long"): object(), ("short/0", 16, "short"): object()}
                runner._train(model, {"oaca": [parameter]}, cfg, index, [], report, None, output)

        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            output = Path(directory)
            last = output / "last.safetensors"
            best = output / "best.safetensors"
            stack.enter_context(patch.object(trainer, "adapter_weights", return_value={"probe": parameter}))
            stack.enter_context(patch.object(trainer, "stage2_metadata"))
            stack.enter_context(patch.object(runner, "validation_spec", return_value={"fixed": True}))
            stack.enter_context(patch.object(runner, "_step" if runner is stage1 else "_group", side_effect=update))
            evaluation = stack.enter_context(patch.object(runner, "evaluate", side_effect=RuntimeError("FM failed")))
            render = stack.enter_context(patch("training.render.render_validation", side_effect=RuntimeError("decode")))
            with self.assertRaisesRegex(RuntimeError, "FM failed"):
                train()
            self.assertFalse(best.exists())
            render.assert_not_called()
            self.assertTrue((output / "epoch_001.pt").is_file())
            self.assertTrue((output / "epoch_001.safetensors").is_file())
            self.assertTrue(last.is_file())
            snapshot = torch.load(last.with_suffix(".pt"), weights_only=True)
            self.assertTrue(snapshot["optimizer"]["state"])
            self.assertTrue(checkpoint_progress(last, snapshot)["pending_validation"])
            before = last.stat().st_mtime_ns, last.with_suffix(".pt").stat().st_mtime_ns
            # A stale result for the same epoch cannot supply this checkpoint's score.
            metrics = output / "validation/epoch_001/metrics.json"
            metrics.parent.mkdir(parents=True)
            metrics.write_text(json.dumps({"run_id": "old"}))
            self.assertTrue(checkpoint_progress(last, snapshot)["pending_validation"])
            cfg.update(resume="last.safetensors", render_timeout=120)
            original = runner.project_path
            stack.enter_context(
                patch.object(runner, "project_path", side_effect=lambda p: last if p == cfg["resume"] else original(p))
            )
            evaluation.side_effect = None
            evaluation.return_value = {"loss": 0.25} if runner is stage1 else {"score": 0.25, "fm": 0.5}
            with self.assertRaisesRegex(RuntimeError, "decode"):
                train()
            self.assertTrue(best.is_file())
            pending = sequence._checkpoint(best, name, "tiny")
            self.assertTrue(pending["pending_render"])
            self.assertEqual(pending["history"], [[2, 0.25]])
            self.assertEqual(pending["best"], 0.25)
            self.assertNotIn("pending_validation", pending)
            cfg["render_on_error"] = "skip"
            render.side_effect = None
            render.return_value = {"epoch": 1, "samples": [], "skipped": [{"id": "one", "reason": "SIGBUS"}]}
            train()
            self.assertEqual(calls, ["update"])
            self.assertEqual(evaluation.call_count, 2)
            self.assertEqual(render.call_count, 2)
            self.assertEqual(render.call_args.args[2]["_validation_id"], snapshot["run_id"])
            self.assertEqual(before, (last.stat().st_mtime_ns, last.with_suffix(".pt").stat().st_mtime_ns))
            for path in (last, best, output / "epoch_001.safetensors"):
                complete = sequence._checkpoint(path, name, "tiny")
                self.assertEqual(complete["history"], [[2, 0.25]])
                self.assertNotIn("validation_id", complete)
                self.assertNotIn("pending_render", complete)
            with self.assertRaisesRegex(ValueError, "budget exhausted"):
                train()

    def test_matching_receipt_rejects_nonfinite_score_and_wrong_step(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            path = out / "last.safetensors"
            state: dict = {
                "epoch": 1,
                "next_sample": 0,
                "completed_samples": 2,
                "best": None,
                "history": [],
                "pending_validation": True,
            }
            snapshot = {"run_id": "a", "data": {"stage": "stage1"}, "step": 1, "stage1": state}
            metrics = out / "validation/epoch_001/metrics.json"
            metrics.parent.mkdir(parents=True)
            result = {"run_id": "a", "epoch": 1, "step": 1, "completed_samples": 2, "render_pending": False}
            metrics.write_text(json.dumps(dict(result, value=float("nan"))))
            with self.assertRaises(FloatingPointError):
                checkpoint_progress(path, snapshot)
            metrics.write_text(json.dumps(dict(result, step=2, value=0.0)))
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                checkpoint_progress(path, snapshot)
            self.assertEqual(state["history"], [])


if __name__ == "__main__":
    unittest.main()
