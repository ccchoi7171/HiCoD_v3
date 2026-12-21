"""Portable OACA checkpoint contracts on a tiny frozen Stage 1 model."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
from pathlib import Path
from unittest import TestCase

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from models import ltx
from tests.test_mixed_lora import LORA, _fixture, _optimizer, _runtime
from training.stage2.long_clip import load_adapter
from training.trainer import resume, save_checkpoint

OACA = {
    "mode": "v_only",
    "encoder_dim": 16,
    "encoder_heads": 2,
    "encoder_layers": 1,
    "spatial_window": [2, 2],
    "readout_dim": 16,
    "context_head_dim": 4,
}
HIERARCHY = {
    "max_active_frames": 2,
    "window_size": 2,
    "window_overlap": 0,
    "insertion_interval": 1,
    "denoising_steps": 30,
    "noise_schedule": "linear",
    "blending": "linear_velocity",
    "prompt_sigma": 0.5,
    "schedule_version": "v2",
    "waiting_step": 30,
}
DATA_SPEC = {"stage": "stage2", "fixture": "oaca"}


class OACACheckpointTest(TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="oaca-checkpoint-")
        self.root = Path(self.temporary.name)
        _fixture(self.root)
        self.runtime = _runtime(self.root)
        self.runtime.__enter__()

    def tearDown(self) -> None:
        self.runtime.__exit__(None, None, None)
        self.temporary.cleanup()

    def model(self) -> ltx.LTXVideo:
        return ltx.LTXVideo("configs/base.yaml", device="cpu", precision="fp32", lora=LORA)

    def stage1(self, name: str = "stage1") -> Path:
        model = self.model()
        model.load_transformer(train_lora=True)
        path = self.root / f"{name}.safetensors"
        save_checkpoint(path, model, _optimizer(model), 2, torch.device("cpu"), {"stage": "stage1"})
        return path

    def stage2(self, mode: str = "v_only") -> tuple[Path, dict[str, torch.Tensor]]:
        stage1 = self.stage1()
        model = self.model()
        config = {**OACA, "mode": mode}
        net = load_adapter(
            model,
            stage1_adapter=stage1.name,
            oaca=config,
            hierarchical=HIERARCHY,
        )
        oaca = net.get_base_model().hicod_oaca
        optimizer = torch.optim.AdamW([{"name": "oaca", "params": list(oaca.parameters()), "lr": 1e-3}])
        loss = sum(parameter.square().mean() for parameter in oaca.parameters())
        loss.backward()
        optimizer.step()
        path = self.root / f"{mode}.safetensors"
        save_checkpoint(
            path,
            model,
            optimizer,
            3,
            torch.device("cpu"),
            DATA_SPEC,
            stage_state={"epoch": 1, "next_sample": 0, "validation": {"score": 0.5}},
        )
        return path, {name: value.clone() for name, value in oaca.state_dict().items()}

    def test_modes_save_only_oaca_and_restore_exactly(self) -> None:
        for mode in ("v_only", "qkv"):
            checkpoint, expected = self.stage2(mode)
            with safe_open(checkpoint, framework="pt") as stream:
                metadata = stream.metadata() or {}
                spec = ltx.stage2_metadata(metadata)
                self.assertEqual(spec["architecture"], "hicod_oaca")
                self.assertEqual(spec["oaca"]["mode"], mode)
                self.assertNotIn("hicod_lora", metadata)
            self.assertTrue(all(name.startswith("oaca.") for name in load_file(checkpoint)))
            loaded = self.model()
            net = load_adapter(loaded, resume=checkpoint.name, oaca=None, hierarchical=HIERARCHY)
            actual = net.get_base_model().hicod_oaca
            self.assertEqual(loaded.stage2_spec, spec)
            self.assertTrue(all(parameter.requires_grad for parameter in actual.parameters()))
            for name, value in actual.state_dict().items():
                torch.testing.assert_close(value, expected[name], rtol=0, atol=0)

            optimizer = torch.optim.AdamW([{"name": "oaca", "params": list(actual.parameters()), "lr": 1e-3}])
            state: dict = {}
            self.assertEqual(
                resume(checkpoint, optimizer, torch.device("cpu"), DATA_SPEC, stage_state=state),
                3,
            )
            self.assertTrue(optimizer.state)
            self.assertEqual(state["validation"]["score"], 0.5)

    def test_baseline_lora_is_not_stage1(self) -> None:
        model = ltx.LTXVideo("configs/base.yaml", device="cpu", precision="fp32")
        model.load_transformer(train_lora=True)
        path = self.root / "baseline.safetensors"
        save_checkpoint(path, model, _optimizer(model), 0, model.device, {"stage": "baseline"})
        with self.assertRaisesRegex(TypeError, "mixed video Stage 1"):
            load_adapter(self.model(), stage1_adapter=path.name, oaca=OACA, hierarchical=HIERARCHY)

    def test_mode_stage1_and_optimizer_mismatches_fail_before_apply(self) -> None:
        checkpoint, _ = self.stage2()
        with self.assertRaisesRegex(ValueError, "not a Stage 2 checkpoint"):
            load_adapter(
                self.model(),
                stage1_adapter=checkpoint.name,
                oaca=OACA,
                hierarchical=HIERARCHY,
            )
        mismatch = {**OACA, "mode": "qkv"}
        with self.assertRaisesRegex(ValueError, "mode or structure"):
            load_adapter(self.model(), resume=checkpoint.name, oaca=mismatch, hierarchical=HIERARCHY)

        damaged = self.stage1("relocated")
        with self.assertRaisesRegex(ValueError, "content does not match"):
            load_adapter(self.model(), resume=checkpoint.name, stage1_adapter=damaged.name)

        loaded = self.model()
        module = load_adapter(loaded, resume=checkpoint.name).get_base_model().hicod_oaca
        optimizer = torch.optim.AdamW(
            [
                {"name": "oaca", "params": list(module.parameters())[:-1], "lr": 1e-3},
                {"name": "extra", "params": [list(module.parameters())[-1]], "lr": 1e-3},
            ]
        )
        with self.assertRaisesRegex(ValueError, "parameter groups"):
            resume(checkpoint, optimizer, torch.device("cpu"), DATA_SPEC)
        self.assertFalse(optimizer.state)

    def test_relocated_stage1_path_is_persisted_without_changing_digest(self) -> None:
        checkpoint, _ = self.stage2()
        relocated = self.root / "moved-stage1.safetensors"
        shutil.copyfile(self.root / "stage1.safetensors", relocated)
        loaded = self.model()
        module = (
            load_adapter(
                loaded,
                resume=checkpoint.name,
                stage1_adapter=relocated.name,
            )
            .get_base_model()
            .hicod_oaca
        )
        with safe_open(checkpoint, framework="pt") as stream:
            original = ltx.stage2_metadata(stream.metadata() or {})
        self.assertEqual(loaded.stage2_spec["stage1"]["path"], relocated.name)
        self.assertEqual(loaded.stage2_spec["stage1"]["sha256"], original["stage1"]["sha256"])
        optimizer = torch.optim.AdamW([{"name": "oaca", "params": list(module.parameters()), "lr": 1e-3}])
        updated = self.root / "updated-path.safetensors"
        save_checkpoint(updated, loaded, optimizer, 4, torch.device("cpu"), DATA_SPEC)
        with safe_open(updated, framework="pt") as stream:
            saved = ltx.stage2_metadata(stream.metadata() or {})
        self.assertEqual(saved["stage1"], loaded.stage2_spec["stage1"])

    def test_corrupt_optimizer_state_is_rejected_before_apply(self) -> None:
        checkpoint, _ = self.stage2()
        loaded = self.model()
        module = load_adapter(loaded, resume=checkpoint.name).get_base_model().hicod_oaca
        optimizer = torch.optim.AdamW([{"name": "oaca", "params": list(module.parameters()), "lr": 1e-3}])
        state_path = checkpoint.with_suffix(".pt")
        original = torch.load(state_path, map_location="cpu", weights_only=True)

        bad_shape = copy.deepcopy(original)
        entry = next(values for values in bad_shape["optimizer"]["state"].values() if "exp_avg" in values)
        entry["exp_avg"] = entry["exp_avg"].flatten()[:1]
        torch.save(bad_shape, state_path)
        with self.assertRaisesRegex(ValueError, "moment shape"):
            resume(checkpoint, optimizer, torch.device("cpu"), DATA_SPEC)
        self.assertFalse(optimizer.state)

        unknown = copy.deepcopy(original)
        unknown["optimizer"]["state"][10**9] = {}
        torch.save(unknown, state_path)
        with self.assertRaisesRegex(ValueError, "unknown parameter"):
            resume(checkpoint, optimizer, torch.device("cpu"), DATA_SPEC)
        self.assertFalse(optimizer.state)

        nonfinite = copy.deepcopy(original)
        tensor = next(values["exp_avg"] for values in nonfinite["optimizer"]["state"].values() if "exp_avg" in values)
        tensor.flatten()[0] = torch.nan
        torch.save(nonfinite, state_path)
        with self.assertRaisesRegex(ValueError, "invalid tensor"):
            resume(checkpoint, optimizer, torch.device("cpu"), DATA_SPEC)
        self.assertFalse(optimizer.state)

        mismatch = copy.deepcopy(original)
        mismatch["run_id"] += "-other"
        torch.save(mismatch, state_path)
        with self.assertRaisesRegex(ValueError, "matching pair"):
            resume(checkpoint, optimizer, torch.device("cpu"), DATA_SPEC)
        self.assertFalse(optimizer.state)

    def test_missing_and_misshaped_oaca_weights_are_rejected(self) -> None:
        checkpoint, _ = self.stage2()
        with safe_open(checkpoint, framework="pt") as stream:
            metadata = stream.metadata() or {}
        original = load_file(checkpoint)
        missing = dict(original)
        missing.pop(next(iter(missing)))
        missing_path = self.root / "missing.safetensors"
        save_file(missing, missing_path, metadata=metadata)
        with self.assertRaisesRegex(ValueError, "missing, unexpected, or invalid"):
            load_adapter(self.model(), resume=missing_path.name)

        wrong = dict(original)
        key = next(iter(wrong))
        wrong[key] = wrong[key].flatten()[:1]
        wrong_path = self.root / "wrong-shape.safetensors"
        save_file(wrong, wrong_path, metadata=metadata)
        with self.assertRaisesRegex(ValueError, "missing, unexpected, or invalid"):
            load_adapter(self.model(), resume=wrong_path.name)

    def test_v2_and_corrupt_oaca_metadata_are_rejected(self) -> None:
        v2 = {
            "version": 4,
            "base": self.model().base_identity,
            "hierarchical": {},
            "compression": "v2",
            "fusion": {},
        }
        with self.assertRaisesRegex(ValueError, "V2 fusion checkpoints are not supported"):
            ltx.stage2_metadata({"hicod_stage2": json.dumps(v2), "hicod_lora": "present"})
        checkpoint, _ = self.stage2()
        with safe_open(checkpoint, framework="pt") as stream:
            spec = json.loads((stream.metadata() or {})["hicod_stage2"])
        spec["unexpected"] = True
        with self.assertRaisesRegex(ValueError, "schema"):
            ltx.stage2_metadata({"hicod_stage2": json.dumps(spec)})


if __name__ == "__main__":
    import unittest

    unittest.main()
