"""CPU contracts for the video-only mixed-rank LoRA adapter."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from ltx_core.model.transformer.model import LTXModel, LTXModelType
from ltx_core.types import VIDEO_SCALE_FACTORS
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from models import ltx
from models.lora import ADALN, ATTENTION, FFN, MixedVideoLoRA, read_adapter_lora
from training.trainer import resume, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
LORA = {
    "rank": 128,
    "alpha": 128,
    "dropout": 0.0,
    "text_rank": 64,
    "text_alpha": 64,
    "ffn_rank": 128,
    "ffn_alpha": 128,
}
CUSTOM_LORA = {
    "rank": 48,
    "alpha": 24,
    "dropout": 0.1,
    "self_rank": 32,
    "self_alpha": 16,
    "cross_rank": 40,
    "cross_alpha": 20,
    "adaln_rank": 24,
    "adaln_alpha": 12,
    "ffn_rank": 16,
    "ffn_alpha": 8,
}


def _tiny_transformer(*_args, **_kwargs) -> LTXModel:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4927)
        model = LTXModel(
            model_type=LTXModelType.VideoOnly,
            num_attention_heads=2,
            attention_head_dim=32,
            in_channels=128,
            out_channels=128,
            num_layers=1,
            cross_attention_dim=64,
            apply_gated_attention=True,
            cross_attention_adaln=True,
            use_keyframes_abs_pos_embedding=True,
            double_precision_rope=True,
        )
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "scale_shift_table" in name:
                    parameter.normal_(0.0, 0.02)
        return model


def _fixture(root: Path) -> None:
    (root / "configs").mkdir()
    (root / "models").mkdir()
    for name in ("transformer.safetensors", "vae.safetensors", "text.safetensors"):
        save_file({"fixture": torch.ones(1)}, root / "models" / name)
    config = yaml.safe_load((ROOT / "configs/base.yaml").read_text())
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
    (root / "configs/base.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def _runtime(root: Path) -> ExitStack:
    stack = ExitStack()
    stack.enter_context(patch.object(ltx, "ROOT", root))
    stack.enter_context(patch.object(ltx, "create_shell"))
    stack.enter_context(patch.object(ltx, "select_destinations"))
    builder = stack.enter_context(patch.object(ltx, "SimpleBuilder"))
    builder.return_value.with_sd_ops.return_value.build.side_effect = _tiny_transformer
    stack.enter_context(patch.object(ltx.LTXVideo, "scale_factors", property(lambda _self: VIDEO_SCALE_FACTORS)))
    return stack


def _optimizer(model: ltx.LTXVideo) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1e-3,
    )


class MixedVideoLoRATest(unittest.TestCase):
    def setUp(self) -> None:
        temporary_root = Path(os.environ.get("TMPDIR", ROOT / "outputs"))
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="mixed-lora-", dir=temporary_root)
        self.root = Path(self.temporary.name)
        _fixture(self.root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _model(self) -> ltx.LTXVideo:
        return ltx.LTXVideo("configs/base.yaml", device="cpu", precision="fp32", lora=LORA)

    def _stage1(self) -> Path:
        model = self._model()
        net = model.load_transformer(train_lora=True)
        with torch.no_grad():
            for index, parameter in enumerate(p for p in net.parameters() if p.requires_grad):
                parameter.fill_(0.0001 * (index + 1))
        path = self.root / "stage1.safetensors"
        save_checkpoint(path, model, _optimizer(model), 3, torch.device("cpu"), {"stage": "stage1"})
        return path

    def test_stage1_pair_reloads_without_installing_context(self) -> None:
        with _runtime(self.root):
            checkpoint = self._stage1()
            with safe_open(checkpoint, framework="pt") as stream:
                metadata = stream.metadata()
            self.assertEqual(set(metadata), {"step", "run_id", "hicod_lora"})
            self.assertEqual(read_adapter_lora(metadata["hicod_lora"]), MixedVideoLoRA.from_settings(LORA))
            model = self._model()
            net = model.load_transformer(train_lora=True, adapter_path=checkpoint.name)
            self.assertEqual(resume(checkpoint, _optimizer(model), model.device, {"stage": "stage1"}), 3)
            self.assertIsNone(model.stage2_spec)
            self.assertFalse(hasattr(net.get_base_model(), "hicod_oaca"))
            torch.testing.assert_close(ltx.adapter_weights(net), load_file(checkpoint), rtol=0, atol=0)

    def test_attaches_expected_video_modules_with_per_module_rank_and_alpha(
        self,
    ) -> None:
        with _runtime(self.root):
            net = self._model().load_transformer(train_lora=True)
            base = net.get_base_model()
            actual = {name for name, module in base.named_modules() if hasattr(module, "lora_A")}
            expected = {ADALN} | {f"transformer_blocks.0.{name}" for name in (*ATTENTION, *FFN)}
            self.assertEqual(actual, expected)
            for name in expected:
                layer = base.get_submodule(name)
                wanted = 64 if ".attn2." in f".{name}." else 128
                self.assertEqual((layer.r["default"], layer.lora_alpha["default"]), (wanted, wanted))

    def test_rejects_ambiguous_text_and_legacy_cross_overrides(self) -> None:
        settings = {**LORA, "cross_rank": 32}
        with self.assertRaisesRegex(ValueError, "legacy alias"):
            MixedVideoLoRA.from_settings(settings)

    def test_custom_rank_and_alpha_overrides_apply_to_each_module_family(self) -> None:
        with _runtime(self.root):
            model = ltx.LTXVideo("configs/base.yaml", device="cpu", precision="fp32", lora=CUSTOM_LORA)
            base = model.load_transformer(train_lora=True).get_base_model()
            expected = {
                "attn1": (32, 16),
                "attn2": (40, 20),
                "adaln_single": (24, 12),
                "ff": (16, 8),
            }
            for name, module in base.named_modules():
                if hasattr(module, "lora_A"):
                    group = next(key for key in expected if f".{key}." in f".{name}.")
                    self.assertEqual(
                        (module.r["default"], module.lora_alpha["default"]),
                        expected[group],
                    )
            encoded = model.strategy_config.lora.model_dump_json()
            self.assertEqual(read_adapter_lora(encoded), MixedVideoLoRA.from_settings(CUSTOM_LORA))

    def test_keeps_non_adapter_backbone_and_excluded_conditioning_frozen(self) -> None:
        with _runtime(self.root):
            net = self._model().load_transformer(train_lora=True)
            base = net.get_base_model()
            trainable = {name for name, parameter in base.named_parameters() if parameter.requires_grad}
            self.assertTrue(trainable)
            self.assertTrue(all(".lora_" in name for name in trainable))
            self.assertFalse(any("prompt_adaln_single" in name for name in trainable))
            self.assertFalse(any("adaln_single.emb" in name for name in trainable))
            self.assertFalse(any("scale_shift_table" in name for name in trainable))
            self.assertTrue(all(not parameter.requires_grad for parameter in base.parameters() if parameter.ndim == 1))

    def test_rejects_incomplete_mixed_rank_metadata(self) -> None:
        encoded = json.loads(MixedVideoLoRA.from_settings(LORA).model_dump_json())
        encoded["rank_pattern"].pop(next(iter(encoded["rank_pattern"])))
        with self.assertRaisesRegex(ValueError, "Incomplete or incompatible"):
            read_adapter_lora(json.dumps(encoded))

    def test_rejects_mismatched_mixed_alpha_metadata(self) -> None:
        encoded = json.loads(MixedVideoLoRA.from_settings(LORA).model_dump_json())
        encoded["alpha_pattern"][next(iter(encoded["alpha_pattern"]))] = 128
        with self.assertRaisesRegex(ValueError, "Incomplete or incompatible"):
            read_adapter_lora(json.dumps(encoded))

    def test_legacy_scalar_adapter_remains_readable_only_for_inference_in_mixed_runs(
        self,
    ) -> None:
        with _runtime(self.root):
            model = ltx.LTXVideo(
                "configs/base.yaml",
                device="cpu",
                precision="fp32",
                lora={"rank": 128, "alpha": 128},
            )
            model.load_transformer(train_lora=True)
            path = self.root / "legacy.safetensors"
            save_checkpoint(
                path,
                model,
                _optimizer(model),
                1,
                torch.device("cpu"),
                {"stage": "stage1"},
            )
            inference = ltx.LTXVideo("configs/base.yaml", device="cpu", precision="fp32")
            inference.load_transformer(adapter_path=path.name)
            self.assertTrue(all(not p.requires_grad for p in inference.parameters()))

    def test_v2_fusion_metadata_is_explicitly_rejected(self) -> None:
        spec = {
            "version": 4,
            "base": self._model().base_identity,
            "hierarchical": {},
            "compression": "v2",
            "fusion": {},
        }
        metadata = {"hicod_stage2": json.dumps(spec), "hicod_lora": "present"}
        with self.assertRaisesRegex(ValueError, "V2 fusion checkpoints are not supported"):
            ltx.stage2_metadata(metadata)


if __name__ == "__main__":
    unittest.main(verbosity=2)
