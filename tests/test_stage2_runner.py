"""CPU contracts for OACA Stage 2 execution and accumulation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch

from training.stage2 import runner
from training.stage2.objective import OACALossResult


def _result(parameter: torch.Tensor, *, trainable: bool, value: float = 2.0) -> OACALossResult:
    loss = parameter * value if trainable else parameter.detach() * 0 + value
    return OACALossResult(loss, loss, loss, loss * 0, trainable, {"fm_unweighted": float(value)})


def test_sampler_does_not_rewrite_source_policy() -> None:
    cfg = {"sampling": {"active_count": 16, "short_per_long": 0.25, "insertion_probability": 0.2}}
    assert runner._sampler(cfg).short_per_long == 0.25


def test_relocated_stage1_resume_uses_the_saved_stage2_split() -> None:
    cfg = {"stage1_adapter": "outputs/moved.safetensors", "resume": "outputs/new/last.safetensors"}
    with patch.object(runner, "safe_open") as open_adapter:
        runner._check_stage1_validation_members(cfg, [], training_members=[])
        open_adapter.assert_not_called()


def test_group_uses_actual_trainable_denominator_and_skips_optimizer_state() -> None:
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    groups = {"oaca": [parameter]}
    cfg = {"cpu_prefetch": False, "max_grad_norm": 100.0}
    model = SimpleNamespace(device=torch.device("cpu"))
    optimizer = torch.optim.SGD(groups["oaca"], lr=0.1)
    plans = [SimpleNamespace(seed=i, sample_key=f"long/{i}") for i in range(3)]
    draws = [(object(), plan) for plan in plans]
    outcomes = iter(
        (
            _result(parameter, trainable=False),
            _result(parameter, trainable=True, value=3),
            _result(parameter, trainable=True, value=5),
        )
    )
    with (
        patch.object(runner, "read_draw", side_effect=lambda *_args: object()),
        patch.object(runner, "prepare", return_value=SimpleNamespace(info={})),
        patch.object(runner, "predict_loss", side_effect=lambda *_args, **_kwargs: (next(outcomes), None)),
        patch.object(runner, "peak", return_value={}),
    ):
        result = runner._group(model, groups, cfg, draws, None, optimizer, profile=False)
    assert result["consumed_draws"] == 3
    assert result["effective_batch"] == 2
    assert result["skipped_draws"] == 1
    assert result["updated"]
    assert result["loss"] == 4.0
    torch.testing.assert_close(parameter, torch.tensor(0.6))


def test_group_with_only_bypass_draws_does_not_step() -> None:
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    groups = {"oaca": [parameter]}
    cfg = {"cpu_prefetch": False, "max_grad_norm": 1.0}
    model = SimpleNamespace(device=torch.device("cpu"))
    optimizer = torch.optim.AdamW(groups["oaca"], lr=0.1)
    plan = SimpleNamespace(seed=1, sample_key="short/a")
    with (
        patch.object(runner, "read_draw", return_value=object()),
        patch.object(runner, "prepare", return_value=SimpleNamespace(info={})),
        patch.object(runner, "predict_loss", return_value=(_result(parameter, trainable=False), None)),
        patch.object(runner, "peak", return_value={}),
    ):
        result = runner._group(model, groups, cfg, [(object(), plan)], None, optimizer, profile=False)
    assert not result["updated"]
    assert not optimizer.state
    assert parameter.grad is None
    torch.testing.assert_close(parameter, torch.tensor(1.0))


def test_signature_tracks_v3_and_allows_only_operational_changes() -> None:
    cfg = {
        "stage1_adapter": "outputs/v2/stage1/best.safetensors",
        "resume": None,
        "device": "cpu",
        "output_dir": "outputs/v3/stage2/v_only",
        "save_every_samples": 10,
        "log_every": 2,
        "cpu_prefetch": False,
        "render_on_error": "stop",
        "render_timeout": 60,
        "validation": {"oaca_ablation": True},
        "base_config": "configs/base.yaml",
        "oaca": {"mode": "v_only"},
    }
    signature = runner._signature(cfg, {"fingerprint": "x", "members": []})
    assert signature["version"] == 1
    assert signature["config"] == {"base_config": "configs/base.yaml", "oaca": {"mode": "v_only"}}


def test_oaca_off_is_restricted_to_verification() -> None:
    with patch.object(runner, "checked_config", side_effect=lambda cfg: cfg):
        try:
            runner.run({"resume": None, "stage1_adapter": None}, disable_oaca=True)
        except ValueError as error:
            assert "restricted" in str(error)
        else:
            raise AssertionError("training accepted OACA OFF")


def test_resume_mid_epoch_preserves_prior_trainable_draws_for_bypass_tail() -> None:
    state = {"epoch": 2, "next_sample": 8, "epoch_trainable_draws": 3}
    assert runner._epoch_trainable(state, 2) == 3
    assert runner._epoch_trainable(state, 3) == 0
    try:
        runner._epoch_trainable({"epoch": 2, "epoch_trainable_draws": -1}, 2)
    except ValueError as error:
        assert "cursor" in str(error)
    else:
        raise AssertionError("negative trainable-draw cursor was accepted")


def test_model_groups_only_fp32_oaca_parameters_for_both_modes() -> None:
    class Block(torch.nn.Module):
        def __init__(self, qkv: bool):
            super().__init__()
            self.readout = torch.nn.Linear(2, 2)
            self.value = torch.nn.Linear(2, 2, bias=False)
            if qkv:
                self.query = torch.nn.Linear(2, 2, bias=False)
                self.key = torch.nn.Linear(2, 2, bias=False)

    class OACA(torch.nn.Module):
        def __init__(self, qkv: bool):
            super().__init__()
            self.encoder = torch.nn.Linear(2, 2)
            self.blocks = torch.nn.ModuleList([Block(qkv), Block(qkv)])

    class Base(torch.nn.Module):
        def __init__(self, qkv: bool):
            super().__init__()
            self.frozen = torch.nn.Parameter(torch.ones(1))
            self.hicod_oaca = OACA(qkv)
            self._enable_gradient_checkpointing = False

        def set_gradient_checkpointing(self, enabled):
            self._enable_gradient_checkpointing = enabled

    class Net(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def get_base_model(self):
            return self.base

    class Video(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.net = Net(base)
            self.device = torch.device("cpu")

    for mode in ("v_only", "qkv"):
        video = Video(Base(mode == "qkv"))
        cfg = {
            "device": "cpu",
            "seed": 1,
            "base_config": "configs/base.yaml",
            "precision": "fp32",
            "caption_dropout": 0,
            "stage1_adapter": "stage1.safetensors",
            "resume": None,
            "oaca": {"mode": mode},
            "hierarchical": {},
            "gradient_checkpointing": True,
        }
        with (
            patch.object(runner, "LTXVideo", return_value=video),
            patch.object(runner, "load_adapter", return_value=video.net),
            patch.object(runner, "timestamp", return_value=0.0),
            patch.object(runner, "_record"),
        ):
            model, groups, _ = runner._model(cfg, validation=False)
        expected = {"encoder", "readout", "value"} | ({"query", "key"} if mode == "qkv" else set())
        assert set(groups) == expected
        assert all(parameter.dtype == torch.float32 for values in groups.values() for parameter in values)
        assert not model.net.base.frozen.requires_grad
        assert not model.net.base.training
        assert model.net.base.hicod_oaca.training
