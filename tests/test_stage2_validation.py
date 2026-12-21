"""CPU contracts for OACA Stage 2 validation."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from training.stage2.objective import OACALossResult
from training.stage2.validation import (
    _active_mask,
    evaluate,
    predict_loss,
    validation_spec,
)


def _loss(value: float, trainable: bool = True) -> OACALossResult:
    scalar = torch.tensor(value)
    return OACALossResult(scalar, scalar, scalar, scalar * 0, trainable, {"fm_unweighted": value})


def test_waiting_and_zero_sigma_are_never_supervised() -> None:
    plan = SimpleNamespace(sigmas=(0.0, 0.2, 0.3), moving=(False, False, True), ids=(0, 1, 2))
    example = SimpleNamespace(plan=plan, target=torch.empty(1))
    assert _active_mask(example).tolist() == [False, False, True]


def test_validation_policy_binds_oaca_and_loss_but_not_ablation() -> None:
    sample = SimpleNamespace(
        subset="121f", id="a", group="g", source="s", frames=121, snapshot=lambda: {"sha256": "a"}
    )
    cfg = {
        "seed": 7,
        "precision": "bf16",
        "spatial_mask": {},
        "hierarchical": {"prompt_sigma": 0.5},
        "sampling": {},
        "oaca": {"mode": "v_only"},
        "loss": {"boundary_extra": 0.25},
        "validation": {"oaca_ablation": True},
        "resume": None,
    }
    saved = validation_spec(cfg, [sample])

    class Open:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def metadata(self):
            return {"hicod_validation": json.dumps(saved)}

    cfg["resume"] = "outputs/v3/stage2/v_only/last.safetensors"
    with patch("training.stage2.validation.project_path", return_value=SimpleNamespace()), patch(
        "training.stage2.validation.safe_open", return_value=Open()
    ):
        cfg["validation"]["oaca_ablation"] = False
        validation_spec(cfg, [sample])
        changed = {**cfg, "oaca": {"mode": "qkv"}}
        try:
            validation_spec(changed, [sample])
        except ValueError as error:
            assert "Different validation" in str(error)
        else:
            raise AssertionError("validation accepted a changed OACA architecture")


def test_prediction_records_oaca_signals_and_native_bypass_is_not_trainable() -> None:
    local = SimpleNamespace(valid_count=1)
    window = SimpleNamespace(observation_context=local, generation_mask=torch.ones(1, 2, dtype=torch.bool))
    plan = SimpleNamespace(ids=(0, 1), sigmas=(0.5, 1.0), moving=(True, True), new=(False, True))
    example = SimpleNamespace(
        window=window,
        target=torch.zeros(1, 2, 1),
        context=torch.empty(0),
        context_mask=torch.empty(0),
        plan=plan,
        info={},
    )
    cfg = {
        "hierarchical": {"prompt_sigma": 0.5},
        "oaca": {"mode": "qkv"},
        "loss": {},
    }

    def predict(*_args, **kwargs):
        if kwargs["oaca_stats"] is not None:
            kwargs["oaca_stats"][0] = {"delta_v_rms": torch.tensor(0.2), "context_score_rms": torch.tensor(0.3)}
        return torch.ones(1, 2, 1)

    with patch("training.stage2.validation.predict_joint", side_effect=predict), patch(
        "training.stage2.validation.oaca_loss", return_value=_loss(1.0)
    ):
        result, _ = predict_loss(SimpleNamespace(device=torch.device("cpu")), example, cfg, profile=True)
        bypass, _ = predict_loss(
            SimpleNamespace(device=torch.device("cpu")), example, cfg, profile=False, disable_oaca=True
        )
    assert result.trainable
    assert not bypass.trainable
    assert example.info["oaca"]["blocks"][0]["delta_v_rms"] == pytest.approx(0.2)


def test_evaluate_reports_identical_input_oaca_ablation() -> None:
    sample = SimpleNamespace(id="long")
    plan = SimpleNamespace(seed=22, source="long")
    model = SimpleNamespace(device=torch.device("cpu"), training=True)
    model.modules = lambda: [model]
    model.eval = lambda: setattr(model, "training", False)
    model.train = lambda mode=True: setattr(model, "training", mode)
    cfg = {"seed": 7, "oaca": {"mode": "v_only"}, "validation": {"oaca_ablation": True}}

    def prediction(_model, ex, _cfg, *, profile, disable_oaca=False):
        value = 3.5 if disable_oaca else 3.0
        ex.info.update(
            losses={"loss_train": value, "loss_fm": value},
            frame_fm=[value] * 16,
            new_frames=8,
            existing_frames=8,
            moving_frames=16,
            paused_frames=0,
            new_fm=value,
            existing_fm=value,
            moving_fm=value,
            paused_fm=None,
            oaca_applicable=True,
        )
        if profile:
            ex.info["oaca"] = {"enabled": not disable_oaca, "blocks": {}}
        return _loss(value), torch.full((1, 2, 1), value)

    state = random.getstate()
    with (
        patch("training.stage2.validation.cases_for", return_value=[plan]),
        patch("training.stage2.validation.read_draw", return_value=SimpleNamespace(plan=plan)),
        patch(
            "training.stage2.validation.prepare",
            return_value=SimpleNamespace(
                window=SimpleNamespace(observation_context=SimpleNamespace(valid_count=1)),
                info={"source": "long", "stride": 4, "sigmas": (0.1,) * 16, "context_active_count": 12},
                plan=plan,
            ),
        ),
        patch("training.stage2.validation.predict_loss", side_effect=prediction),
    ):
        result = evaluate(model, [sample], cfg)
    assert state == random.getstate()
    assert model.training
    assert result["oaca_ablation"]["samples"] == 1
    assert result["oaca_ablation"]["fm_delta"] == -0.5
    assert result["oaca"]["applicable_samples"] == 1
    assert result["oaca"]["enabled_samples"] == 1
    assert result["oaca"]["bypass_ratio"] == 0.0
    assert result["oaca"]["fm"] == 3.0
    assert result["oaca"]["valid_active_count"] == 12
