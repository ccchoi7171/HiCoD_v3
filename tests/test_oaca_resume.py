"""Replay a real OACA optimizer group in a fresh tiny LTX instance."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from safetensors.torch import load_file

from hicod.context import build_context
from hicod.denoising import training_pair
from hicod.memory import ObservationMemoryBank
from models.ltx import LTXVideo
from tests.test_mixed_lora import LORA, _fixture, _optimizer, _runtime
from tests.test_oaca_checkpoint import OACA
from training.stage2 import runner
from training.stage2.active import Example
from training.stage2.config import checked_config
from training.trainer import save_checkpoint


def _example(model, plan, *_args, **_kwargs):
    # Deliberately consume global RNG here to detect a missing RNG restore.
    bank = ObservationMemoryBank(
        torch.randn(128, plan.total, 2, 1),
        8 * (plan.total - 1) + 1,
        24,
        (2, 2),
        (0, 0, 2, 1),
        original_ids=tuple(range(plan.total)),
        total_frames=plan.total,
    )
    target = torch.randn(128, 16, 2, 2)
    w, y = training_pair(
        model,
        bank,
        target,
        plan.ids,
        torch.tensor(plan.sigmas),
        torch.randn(1, *target.shape),
        active_only=True,
        local_time=True,
        observation_context=build_context(bank, plan.ids, plan.ids),
    )
    return Example(
        w,
        y,
        torch.randn(1, 4, 64),
        torch.ones(1, 4, dtype=torch.long),
        plan,
        {
            "source": plan.source,
            "sample_key": plan.sample_key,
            "ids": plan.ids,
            "stride": plan.stride,
            "sigmas": plan.sigmas,
        },
    )


@pytest.mark.parametrize("mode", ["v_only", "qkv"])
def test_resume_replays_next_draw_and_update(tmp_path, mode):
    _fixture(tmp_path)
    cfg = checked_config(yaml.safe_load(Path("configs/stage2.yaml").read_text()))
    cfg.update(
        device="cpu",
        precision="fp32",
        oaca={**OACA, "mode": mode},
        epochs=1,
        log_every=1,
        stage1_adapter="stage1.safetensors",
        gradient_accumulation_steps=1,
        save_every_samples=1,
        cpu_prefetch=False,
        caption_dropout=0.0,
    )
    samples = {(f"longvideos/{i}", 31, "long"): object() for i in range(2)}
    report = {"members": [], "fingerprint": "test"}

    def run(folder, checkpoint=None):
        out = tmp_path / folder
        out.mkdir()
        options = {**cfg, "resume": checkpoint, "output_dir": folder}
        if checkpoint:
            options["stage1_adapter"] = None
        model, groups, empty = runner._model(options, validation=False)
        runner._train(model, groups, options, samples, [], report, empty, out)
        records = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
        return [r for r in records if r["event"] == "train"], load_file(out / "best.safetensors")

    with (
        _runtime(tmp_path),
        patch.object(runner, "read_draw", side_effect=lambda sample, cfg, plan, seed: plan),
        patch.object(runner, "prepare", side_effect=_example),
        patch.object(runner, "evaluate", return_value={"score": 0.5}),
    ):
        stage1 = LTXVideo("configs/base.yaml", device="cpu", precision="fp32", lora=LORA)
        stage1.load_transformer(train_lora=True)
        save_checkpoint(
            tmp_path / "stage1.safetensors", stage1, _optimizer(stage1), 0, stage1.device, {"stage": "stage1"}
        )
        full, expected = run("full")
        resumed, actual = run("replayed", "full/sample_000000001.safetensors")
        assert len(full) == 2 and len(resumed) == 1
        assert full[1]["samples"][0]["sample_key"] == resumed[0]["samples"][0]["sample_key"]
        assert full[1]["samples"][0]["ids"] == resumed[0]["samples"][0]["ids"]
        assert full[1]["step"] == resumed[0]["step"] == 2
        assert full[1]["loss"] == resumed[0]["loss"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
