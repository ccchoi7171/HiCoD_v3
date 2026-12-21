"""Portable Stage 1 and OACA checkpoint contracts on a tiny CPU model."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from hicod.oaca import parameter_groups
from models import ltx
from models.checkpoint import load_adapter, load_original, stage2_weights
from models.lora import MixedVideoLoRA, read_adapter_lora
from models.ltx import adapter_weights
from tests.fixtures import oaca_config, tiny_backbone
from training.stage1 import runner as stage1
from training.stage2.optimization import (
    PHASE_CONTEXT,
    PHASE_JOINT,
    build_optimizer,
    configure_phase,
)
from training.trainer import resume, save_checkpoint

STAGE2_DATA = {"stage": "stage2", "fixture": "checkpoint", "index": "fixture-split"}


def _optimizer(parameters) -> torch.optim.Optimizer:
    return torch.optim.AdamW([{"name": "oaca", "params": list(parameters), "lr": 1e-3}])


def _stage2_optimizer(base, phase: str = PHASE_JOINT):
    groups = parameter_groups(base)
    configure_phase(groups, phase)
    optimizer, _ = build_optimizer(
        groups,
        {
            "learning_rate": 1e-3,
            "final_learning_rate": 1e-3,
            "cooperative_lora": {"lr_scale": 0.1},
            "value_gate_learning_rate": 1e-3,
            "weight_decay": 0.01,
        },
        total_updates=3,
    )
    return groups, optimizer


def _step(optimizer: torch.optim.Optimizer) -> None:
    loss = sum(parameter.square().mean() for group in optimizer.param_groups for parameter in group["params"])
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


class CheckpointTest(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(472)
        self.lora = yaml.safe_load(Path("configs/stage1.yaml").read_text())["lora"]
        self.hierarchy = yaml.safe_load(Path("configs/inference.yaml").read_text())["hierarchical"]
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="hicod-v3-checkpoint-")))
        (self.root / "configs").mkdir()
        (self.root / "models").mkdir()
        for name in ("transformer.safetensors", "vae.safetensors", "text.safetensors"):
            save_file({"fixture": torch.ones(1)}, self.root / "models" / name)
        config = yaml.safe_load(Path("configs/base.yaml").read_text())
        config["model"].update(
            backbone="tiny",
            revision="fixture",
            precision="fp32",
            device="cpu",
            model_path="models/transformer.safetensors",
            video_vae_path="models/vae.safetensors",
            text_encoder_path="models/text.safetensors",
        )
        config["training_strategy"]["optimizer"]["gradient_checkpointing"] = False
        (self.root / "configs/base.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        self.enterContext(patch.object(ltx, "ROOT", self.root))
        self.enterContext(patch.object(ltx, "create_shell"))
        self.enterContext(patch.object(ltx, "select_destinations"))
        builder = self.enterContext(patch.object(ltx, "SimpleBuilder"))
        builder.return_value.with_sd_ops.return_value.build.side_effect = lambda *_args, **_kwargs: tiny_backbone(
            channels=128
        )
        self.stage1_path = self._save_stage1()

    def _assert_optimizer_equal(self, optimizer, expected):
        actual = optimizer.state_dict()
        self.assertEqual(actual["param_groups"], expected["param_groups"])
        self.assertTrue(actual["state"])
        torch.testing.assert_close(actual["state"], expected["state"], rtol=0, atol=0)

    def _model(self) -> ltx.LTXVideo:
        return ltx.LTXVideo("configs/base.yaml", device="cpu", precision="fp32", lora=self.lora)

    def _save_stage1(self) -> Path:
        model = self._model()
        model.load_transformer(train_lora=True)
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=1e-3,
        )
        _step(optimizer)
        path = self.root / "stage1.safetensors"
        save_checkpoint(path, model, optimizer, 2, torch.device("cpu"), {"stage": "stage1"})
        return path

    def _save_stage2(self, mode: str) -> tuple[Path, dict[str, torch.Tensor], dict, torch.Tensor]:
        model = self._model()
        base = load_adapter(
            model,
            stage1_adapter=self.stage1_path.name,
            oaca=oaca_config(mode),
            hierarchical=self.hierarchy,
        ).get_base_model()
        _, optimizer = _stage2_optimizer(base)
        _step(optimizer)
        path = self.root / f"{mode}.safetensors"
        rng = torch.get_rng_state().clone()
        save_checkpoint(
            path,
            model,
            optimizer,
            3,
            torch.device("cpu"),
            STAGE2_DATA,
            stage_state={"epoch": 1, "next_sample": 7, "validation": {"score": 0.5}},
        )
        return path, load_file(path), optimizer.state_dict(), rng

    def test_stage1_without_validation_saves_last_and_resumes(self) -> None:
        cfg = yaml.safe_load(Path("configs/stage1.yaml").read_text())
        cfg.update(epochs=2, device="cpu", precision="fp32")
        samples = [SimpleNamespace(subset="121f"), SimpleNamespace(subset="longvideos")]
        report = {
            "fingerprint": "fixture",
            "members": [["121f", "a", "a", "train"], ["longvideos", "b", "b", "train"]],
        }

        def update(model, params, optimizer, *args):
            _step(optimizer)
            return {"loss": 1.0}

        def run(name, checkpoint=None):
            output = self.root / name
            output.mkdir()
            model = self._model()
            model.load_transformer(train_lora=True, adapter_path=checkpoint)
            params = [p for p in model.parameters() if p.requires_grad]
            options = dict(cfg, output_dir=name, resume=checkpoint)
            with (
                redirect_stdout(io.StringIO()),
                patch.object(stage1, "_step", side_effect=update),
                patch.object(stage1, "evaluate") as evaluate,
            ):
                stage1._train(options, model, params, None, samples, [], report, output)
                evaluate.assert_not_called()
            events = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
            self.assertEqual(events[0]["validation_after_samples"], [])
            self.assertEqual(
                events[-1]["completed_samples"],
                cfg["epochs"] * (1 + cfg["long_repeats"]),
            )
            self.assertFalse(any(output.glob("best.*")))
            self.assertFalse((output / "validation").exists())
            state = torch.load(output / "last.pt", weights_only=True)["stage1"]
            self.assertFalse(state.get("pending_validation"))
            with safe_open(output / "last.safetensors", framework="pt") as stream:
                self.assertNotIn("hicod_validation", stream.metadata() or {})
            return load_file(output / "last.safetensors")

        expected = run("original")
        actual = run("resumed", "original/epoch_001.safetensors")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        cfg["schedule"]["mode_probabilities"].update(hierarchical=0.4, uniform=0.5)
        with self.assertRaisesRegex(ValueError, "changed since checkpoint"):
            run("changed-policy", "original/epoch_001.safetensors")

    def test_stage1_mixed_lora_save_load_and_resume(self) -> None:
        with safe_open(self.stage1_path, framework="pt") as stream:
            metadata = stream.metadata() or {}
            self.assertIsInstance(read_adapter_lora(metadata["hicod_lora"]), MixedVideoLoRA)
            self.assertNotIn("hicod_stage2", metadata)
        expected = load_file(self.stage1_path)
        self.assertTrue(expected)
        snapshot = torch.load(self.stage1_path.with_suffix(".pt"), map_location="cpu", weights_only=True)
        model = self._model()
        net = model.load_transformer(train_lora=True, adapter_path=self.stage1_path.name)
        actual = {name: value.cpu() for name, value in adapter_weights(net).items()}
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=1e-3,
        )
        torch.manual_seed(9876)
        self.assertEqual(
            resume(self.stage1_path, optimizer, torch.device("cpu"), {"stage": "stage1"}),
            2,
        )
        self._assert_optimizer_equal(optimizer, snapshot["optimizer"])
        torch.testing.assert_close(torch.get_rng_state(), snapshot["rng"], rtol=0, atol=0)

    def test_both_oaca_modes_save_load_and_resume_exactly(self) -> None:
        for mode in ("v_only", "qkv"):
            with self.subTest(mode=mode):
                checkpoint, weights, optimizer_state, rng = self._save_stage2(mode)
                with safe_open(checkpoint, framework="pt") as stream:
                    metadata = stream.metadata() or {}
                    spec = ltx.stage2_metadata(metadata)
                assert spec is not None
                self.assertEqual(spec["architecture"], "hicod_oaca_shared")
                self.assertEqual(spec["version"], 3)
                self.assertEqual(spec["context_time"], "active_interval")
                self.assertEqual(spec["oaca"]["mode"], mode)
                self.assertNotIn("waiting_step", spec["hierarchical"])
                legacy = json.loads(metadata["hicod_stage2"])
                legacy["hierarchical"]["waiting_step"] = 24
                with self.assertRaisesRegex(ValueError, "waiting_step"):
                    ltx.stage2_metadata({**metadata, "hicod_stage2": json.dumps(legacy)})
                saved = load_file(checkpoint)
                self.assertTrue(any(name.startswith("cooperative.") for name in saved))
                self.assertTrue(any(name.startswith("oaca.") for name in saved))

                model = self._model()
                net = load_adapter(model, resume=checkpoint.name)
                torch.testing.assert_close(stage2_weights(model), weights, rtol=0, atol=0)
                _, optimizer = _stage2_optimizer(net.get_base_model())
                restored: dict[str, object] = {}
                torch.manual_seed(9876)
                self.assertEqual(
                    resume(
                        checkpoint,
                        optimizer,
                        torch.device("cpu"),
                        STAGE2_DATA,
                        stage_state=restored,
                    ),
                    3,
                )
                self._assert_optimizer_equal(optimizer, optimizer_state)
                torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
                self.assertEqual(restored["next_sample"], 7)

    def test_portable_resume_does_not_require_the_stage1_source(self) -> None:
        checkpoint, weights, _, _ = self._save_stage2("v_only")
        self.stage1_path.rename(self.stage1_path.with_suffix(".removed"))
        model = self._model()
        load_adapter(model, resume=checkpoint.name, trainable=False)
        torch.testing.assert_close(stage2_weights(model), weights, rtol=0, atol=0)
        self.assertFalse(any(parameter.requires_grad for parameter in model.parameters()))

    def test_original_stage1_comparison_uses_recorded_source_only(self) -> None:
        checkpoint, _, _, _ = self._save_stage2("v_only")
        with safe_open(checkpoint, framework="pt") as stream:
            spec = ltx.stage2_metadata(stream.metadata() or {})
        assert spec is not None
        model = self._model()
        net = load_original(model, spec)
        self.assertIsNone(model.stage2_spec)
        self.assertFalse(hasattr(net.get_base_model(), "hicod_oaca"))
        self.assertFalse(any(parameter.requires_grad for parameter in net.parameters()))

        damaged = {**spec, "base": {**spec["base"], "revision": "wrong"}}
        with self.assertRaisesRegex(ValueError, "backbone differ"):
            load_original(self._model(), damaged)

    def test_context_warmup_sparse_optimizer_state_resumes(self) -> None:
        model = self._model()
        base = load_adapter(
            model,
            stage1_adapter=self.stage1_path.name,
            oaca=oaca_config("v_only"),
            hierarchical=self.hierarchy,
        ).get_base_model()
        groups, optimizer = _stage2_optimizer(base, PHASE_CONTEXT)
        _step(optimizer)
        self.assertTrue(optimizer.state)
        self.assertTrue(all(parameter not in optimizer.state for parameter in groups["cooperative"]))
        path = self.root / "warmup.safetensors"
        save_checkpoint(
            path,
            model,
            optimizer,
            1,
            torch.device("cpu"),
            STAGE2_DATA,
            stage_state={"epoch": 0, "next_sample": 1},
        )
        expected = optimizer.state_dict()

        restored_model = self._model()
        restored_base = load_adapter(restored_model, resume=path.name).get_base_model()
        _, restored_optimizer = _stage2_optimizer(restored_base, PHASE_CONTEXT)
        resume(path, restored_optimizer, torch.device("cpu"), STAGE2_DATA)
        self._assert_optimizer_equal(restored_optimizer, expected)

    def test_pending_validation_recovery_records_only_eligible_long_scores(self):
        from training.stage2.runner import _validation_value
        from training.validation import checkpoint_progress, validate_checkpoint

        for value in (None, 0.125):
            output = self.root / str(value)
            output.mkdir()
            state = {
                "epoch": 1,
                "next_sample": 0,
                "completed_samples": 10,
                "pending_validation": True,
                "history": [],
                "best": None,
            }
            snapshot = {"stage2": state, "data": STAGE2_DATA, "step": 3, "run_id": "fixture"}
            path = output / "last.safetensors"
            pending = checkpoint_progress(path, snapshot)
            self.assertEqual(pending["validation_id"], "fixture")
            publish = Mock()
            validate_checkpoint(
                self._model(),
                [],
                {},
                output,
                pending,
                3,
                evaluate=Mock(return_value={"score": value}),
                record=Mock(),
                publish=publish,
                score=_validation_value,
            )
            recovered = checkpoint_progress(path, snapshot)
            self.assertNotIn("pending_validation", recovered)
            self.assertNotIn("validation_id", recovered)
            self.assertEqual(recovered["best"], value)
            self.assertEqual(recovered["history"], [] if value is None else [[10, value]])
            if value is None:
                publish.assert_not_called()
            else:
                publish.assert_called_once_with(path, output / "best.safetensors")

    def test_stage2_resume_checks_fingerprints_before_loading_optimizer(self) -> None:
        path, _, _, _ = self._save_stage2("v_only")
        with safe_open(path, framework="pt") as stream:
            metadata = stream.metadata() or {}
        for field in ("settings_fingerprint", "split_fingerprint"):
            spec = json.loads(metadata["hicod_stage2"])
            spec[field] = "0" * 64
            damaged = path.with_name(field + ".safetensors")
            save_file(load_file(path), damaged, metadata={**metadata, "hicod_stage2": json.dumps(spec)})
            damaged.with_suffix(".pt").hardlink_to(path.with_suffix(".pt"))
            optimizer = _optimizer([torch.nn.Parameter(torch.ones(1))])
            with self.assertRaisesRegex(ValueError, "fingerprint differs"):
                resume(damaged, optimizer, torch.device("cpu"), STAGE2_DATA)
            self.assertFalse(optimizer.state)

    def test_mismatched_pair_and_repeated_install_are_rejected(self):
        a, _, _, _ = self._save_stage2("v_only")
        snapshot = torch.load(a.with_suffix(".pt"), weights_only=True)
        snapshot["run_id"] = "another-run"
        torch.save(snapshot, a.with_suffix(".pt"))
        model = self._model()
        net = load_adapter(model, resume=a.name)
        _, optimizer = _stage2_optimizer(net.get_base_model())
        with self.assertRaisesRegex(ValueError, "matching pair"):
            resume(a, optimizer, torch.device("cpu"), STAGE2_DATA)
        with self.assertRaisesRegex(RuntimeError, "first Transformer load"):
            load_adapter(model, resume=a.name)

    def test_stage2_structure_and_tensor_contract_is_strict(self) -> None:
        checkpoint, _, _, _ = self._save_stage2("v_only")
        with safe_open(checkpoint, framework="pt") as stream:
            metadata = stream.metadata() or {}
        saved = load_file(checkpoint)

        for field, value in (
            ("mode", "qkv"),
            ("memory_query_blocks", 1),
        ):
            requested = oaca_config("v_only")
            requested[field] = value
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "differs from the checkpoint"),
            ):
                load_adapter(self._model(), resume=checkpoint.name, oaca=requested)
        requested = oaca_config("v_only")
        requested["context_lora"] = {**requested["context_lora"], "rank": 2}
        with self.assertRaisesRegex(ValueError, "differs from the checkpoint"):
            load_adapter(self._model(), resume=checkpoint.name, oaca=requested)

        cooperative_key = next(name for name in saved if name.startswith("cooperative."))
        wrong_dtype = self.root / "wrong-dtype.safetensors"
        save_file({**saved, cooperative_key: saved[cooperative_key].half()}, wrong_dtype, metadata=metadata)
        with self.assertRaisesRegex(ValueError, "Cooperative LoRA"):
            load_adapter(self._model(), resume=wrong_dtype.name)

        key = next(name for name in saved if name.startswith("oaca."))
        missing = self.root / "missing.safetensors"
        save_file(
            {name: value for name, value in saved.items() if name != key},
            missing,
            metadata=metadata,
        )
        with self.assertRaisesRegex(ValueError, "missing or unexpected"):
            load_adapter(self._model(), resume=missing.name)

        wrong_shape = dict(saved)
        wrong_shape[key] = wrong_shape[key].flatten()[:-1]
        shaped = self.root / "wrong-shape.safetensors"
        save_file(wrong_shape, shaped, metadata=metadata)
        with self.assertRaisesRegex(ValueError, "Invalid OACA tensor"):
            load_adapter(self._model(), resume=shaped.name)

        wrong_base = json.loads(metadata["hicod_stage2"])
        wrong_base["base"]["revision"] = "another-revision"
        mismatched = self.root / "wrong-base.safetensors"
        save_file(
            saved,
            mismatched,
            metadata={**metadata, "hicod_stage2": json.dumps(wrong_base)},
        )
        with self.assertRaisesRegex(ValueError, "same LTX backbone"):
            load_adapter(self._model(), resume=mismatched.name)

        spec = json.loads(metadata["hicod_stage2"])
        spec["trainable_manifest"].append(dict(spec["trainable_manifest"][0]))
        duplicate = self.root / "duplicate.safetensors"
        save_file(saved, duplicate, metadata={**metadata, "hicod_stage2": json.dumps(spec)})
        with self.assertRaisesRegex(ValueError, "manifest"):
            load_adapter(self._model(), resume=duplicate.name)

    def test_old_architecture_and_broken_stage1_identity_are_rejected(self) -> None:
        checkpoint, _, _, _ = self._save_stage2("v_only")
        with safe_open(checkpoint, framework="pt") as stream:
            metadata = stream.metadata() or {}
        legacy_spec = json.loads(metadata["hicod_stage2"])
        legacy_spec["architecture"] = "hicod_oaca"
        legacy_spec["version"] = 2
        for key in ("cooperative_lora", "stage1_origin", "trainable_manifest"):
            legacy_spec.pop(key)
        legacy_spec["stage1"] = {"path": self.stage1_path.name, "sha256": "0" * 64}
        legacy = self.root / "seconds.safetensors"
        save_file(
            load_file(checkpoint),
            legacy,
            metadata={**metadata, "hicod_stage2": json.dumps(legacy_spec)},
        )
        with self.assertRaisesRegex(ValueError, "former OACA encoder/readout"):
            load_adapter(self._model(), resume=legacy.name)

        # The legacy state must fail before the missing optimizer file is opened.
        with self.assertRaisesRegex(ValueError, "former OACA encoder/readout"):
            resume(
                legacy,
                _optimizer([torch.nn.Parameter(torch.ones(1))]),
                torch.device("cpu"),
                STAGE2_DATA,
            )

        with safe_open(self.stage1_path, framework="pt") as stream:
            stage1_metadata = stream.metadata() or {}
        damaged_weights = load_file(self.stage1_path)
        key = next(iter(damaged_weights))
        damaged_weights[key] = damaged_weights[key].clone()
        damaged_weights[key].flatten()[0].add_(1)
        damaged = self.root / "damaged-stage1.safetensors"
        save_file(damaged_weights, damaged, metadata=stage1_metadata)
        with self.assertRaisesRegex(ValueError, "content does not match"):
            load_adapter(self._model(), resume=checkpoint.name, stage1_adapter=damaged.name)

    def test_real_flow_replay_across_repeats_warmup_tail_and_epoch_resume(self):
        """Repeated Long plans replay exactly across partial and epoch checkpoints."""
        from ltx_core.types import VIDEO_SCALE_FACTORS

        from hicod.context import build_context
        from hicod.denoising import training_pair
        from hicod.memory import ObservationMemoryBank
        from training.stage2 import runner
        from training.stage2.active import Example

        cfg = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        cfg.update(
            base_config="configs/base.yaml",
            device="cpu",
            precision="fp32",
            hierarchical=self.hierarchy,
            context_warmup_updates=1,
            seed=42,
            epochs=2,
            gradient_accumulation_steps=2,
            final_learning_rate=1e-5,
            cpu_prefetch=False,
            log_every=1,
            save_every_samples=2,
        )
        cfg["sampling"]["long_repeats"] = 3
        population = {(f"longvideos/{i}", 129, "long"): i for i in range(3)}
        consumed = []

        def example(model, plan, *_args, **_kwargs):
            consumed.append(
                (
                    plan.epoch,
                    plan.sample_key,
                    plan.repeat,
                    plan.timeline_start,
                    plan.timeline_total,
                    plan.timeline_depth,
                    plan.ids,
                    plan.sigmas,
                    plan.has_context,
                )
            )
            generator = torch.Generator().manual_seed(plan.seed)

            def noise(*shape):
                return torch.randn(*shape, generator=generator)

            ids = plan.ids
            bank = ObservationMemoryBank(
                noise(128, plan.total, 2, 1),
                8 * (plan.total - 1) + 1,
                24,
                (2, 2),
                (0, 0, 2, 1),
                original_ids=tuple(range(plan.total)),
                total_frames=plan.total,
            )
            source = build_context(bank, plan.global_ids, ids)
            gt = noise(128, len(ids), 2, 2)
            window, target = training_pair(
                model,
                bank,
                gt,
                ids,
                torch.tensor(plan.sigmas),
                noise(1, *gt.shape),
                active_only=True,
                observation_context=source,
            )
            return Example(window, target, noise(1, 4, 64), torch.ones(1, 4, dtype=torch.long), plan, {})

        def run(name, checkpoint=None):
            consumed.clear()
            torch.manual_seed(471)
            model = self._model()
            model.scale_factors = VIDEO_SCALE_FACTORS
            settings = dict(cfg, output_dir=name, resume=checkpoint)
            base = load_adapter(
                model,
                stage1_adapter=self.stage1_path.name if checkpoint is None else None,
                resume=checkpoint,
                oaca=settings["oaca"],
                hierarchical=self.hierarchy,
            ).get_base_model()
            base.train()
            base.set_gradient_checkpointing(True)
            output = self.root / name
            output.mkdir()
            with (
                patch.object(runner, "read_draw", side_effect=lambda _, __, plan, ___: plan),
                patch.object(runner, "prepare", side_effect=example),
                redirect_stdout(io.StringIO()),
            ):
                runner._train(
                    model,
                    parameter_groups(base),
                    settings,
                    population,
                    [],
                    {"members": {}, "fingerprint": "synthetic"},
                    None,
                    output,
                )
            pair = torch.load(output / "last.pt", weights_only=True)
            self.assertEqual(pair["step"], 10)
            self.assertEqual(pair["stage2"]["completed_samples"], 18)
            self.assertEqual(pair["stage2"]["skipped_draws"], 0)
            self.assertEqual(pair["stage2"]["group_updates"]["cooperative"], 9)
            self.assertEqual(pair["stage2"]["scheduler"]["last_epoch"], 10)
            return (load_file(output / "last.safetensors"), pair["optimizer"], pair["rng"])

        for mode in ("v_only", "qkv"):
            with self.subTest(mode=mode):
                cfg["oaca"] = oaca_config(mode)
                cfg["oaca"]["context_lora"]["dropout"] = 0.1
                baseline = run(mode)
                sequence = list(consumed)
                self.assertEqual(len(sequence), 18)
                for epoch in range(2):
                    rows = [row for row in sequence if row[0] == epoch]
                    self.assertEqual(len(rows), 9)
                    self.assertEqual(Counter(row[1] for row in rows), Counter({f"longvideos/{i}": 3 for i in range(3)}))
                    self.assertEqual(Counter(row[2] for row in rows), Counter({0: 3, 1: 3, 2: 3}))
                    self.assertEqual(sum(row[5] == 0 for row in rows), 1)
                self.assertTrue(all(row[8] for row in sequence[:2]))
                for cursor, checkpoint in (
                    (4, f"{mode}/sample_000000004.safetensors"),
                    (9, f"{mode}/epoch_001.safetensors"),
                ):
                    resumed = run(f"{mode}-{cursor}", checkpoint)
                    self.assertEqual(sequence[cursor:], consumed)
                    self.assertEqual(resumed[1]["param_groups"], baseline[1]["param_groups"])
                    for current, original in zip(resumed, baseline, strict=True):
                        if isinstance(current, dict) and "param_groups" in current:
                            current, original = current["state"], original["state"]
                        torch.testing.assert_close(current, original, rtol=0, atol=0)
