"""Direct numerical tests for the OACA Stage 2 objective."""

from types import SimpleNamespace

import torch

from training.objective import joint_loss
from training.stage2.objective import oaca_loss, validate_oaca_loss


def _window() -> SimpleNamespace:
    ids = (10, 14, 22)
    cells = 6
    ranges = {frame: (index * cells, (index + 1) * cells) for index, frame in enumerate(ids)}
    generated_frame = torch.tensor([False, True, True, False, True, True])
    generated = generated_frame.repeat(len(ids))[None]
    return SimpleNamespace(
        tokens=torch.linspace(-1, 1, len(ids) * cells * 2).reshape(1, len(ids) * cells, 2),
        active_count=len(ids) * cells,
        active_ranges=ranges,
        sigmas=torch.tensor([0.25, 0.5, 0.75]),
        generation_mask=generated,
        canvas_shape=torch.Size((1, 2, len(ids), 2, 3)),
        observation_context=SimpleNamespace(valid_count=3),
    )


def test_zero_weights_match_existing_masked_fm_and_restore_clean_exactly() -> None:
    window = _window()
    torch.manual_seed(13)
    target = torch.randn_like(window.tokens)
    prediction = target + torch.randn_like(target) * 0.2
    cfg = {"boundary_extra": 0.0, "boundary_width": 1, "temporal_weight": 0.0}
    result = oaca_loss(window, prediction, target, None, cfg)
    native = joint_loss(window, prediction, target)
    torch.testing.assert_close(result.total, native)
    torch.testing.assert_close(result.fm, native)
    assert result.trainable and result.stats["valid_tokens"] == 12

    clean, noise = torch.randn_like(target), torch.randn_like(target)
    sigmas = window.sigmas.repeat_interleave(6)[None, :, None]
    noisy = (1 - sigmas) * clean + sigmas * noise
    recovered = noisy - sigmas * (noise - clean)
    torch.testing.assert_close(recovered, clean, rtol=1e-6, atol=1e-7)
    exact = oaca_loss(window, target, target, None, {**cfg, "temporal_weight": 0.05})
    assert exact.relation.item() == 0 and exact.total.item() == 0


def test_boundary_weight_and_temporal_relation_match_direct_equations() -> None:
    window = _window()
    target = torch.zeros_like(window.tokens)
    prediction = torch.zeros_like(target)
    prediction[:, 1, :] = 2
    prediction[:, 6:12, :] = 1
    cfg = {"boundary_extra": 0.25, "boundary_width": 1, "temporal_weight": 0.05}
    result = oaca_loss(window, prediction, target, None, cfg)

    generated = window.generation_mask
    boundary = torch.tensor([False, True, False, False, True, False]).repeat(3)[None] & generated
    error = prediction.square().mean(-1)
    weights = generated.float() + boundary.float() * 0.25
    expected_fm = (error * weights).sum() / weights.sum()
    torch.testing.assert_close(result.weighted_fm, expected_fm)

    clean = window.tokens - prediction * window.sigmas.repeat_interleave(6)[None, :, None]
    true = window.tokens
    pair_losses = []
    pair_weights = []
    for left, right, delta in (
        (slice(0, 6), slice(6, 12), 4),
        (slice(6, 12), slice(12, 18), 8),
    ):
        mask = generated[:, left] & generated[:, right]
        pair_losses.append(
            (((clean[:, right] - clean[:, left]) - (true[:, right] - true[:, left])).square().mean(-1)[mask]).mean()
        )
        pair_weights.append(1 / delta)
    expected_relation = sum(loss * weight for loss, weight in zip(pair_losses, pair_weights, strict=True)) / sum(
        pair_weights
    )
    torch.testing.assert_close(result.relation, expected_relation)
    torch.testing.assert_close(result.total, expected_fm + 0.05 * expected_relation)
    assert result.stats["boundary_tokens"] == int(boundary.sum())
    assert result.stats["valid_pairs"] == 2
    assert result.stats["temporal_gap_min"] == 4
    assert result.stats["temporal_gap_max"] == 8
    assert result.stats["temporal_gap_mean"] == 6


def test_waiting_and_empty_targets_are_excluded_without_nan_or_fake_update() -> None:
    window = _window()
    target = torch.randn_like(window.tokens)
    prediction = torch.randn_like(target, requires_grad=True)
    cfg = {"boundary_extra": 0.25, "boundary_width": 1, "temporal_weight": 0.05}
    partial = oaca_loss(window, prediction, target, torch.tensor([True, False, True]), cfg)
    assert partial.trainable and partial.stats["valid_frames"] == 2
    assert partial.stats["valid_pairs"] == 1
    assert partial.stats["temporal_gap_mean"] == 12

    window.observation_context = None
    bypass = oaca_loss(window, prediction, target, torch.ones(3, dtype=torch.bool), cfg)
    assert not bypass.trainable and bypass.stats["trainable"] == 0
    window.observation_context = SimpleNamespace(valid_count=3)

    empty = oaca_loss(window, prediction, target, torch.zeros(3, dtype=torch.bool), cfg)
    assert not empty.trainable
    assert empty.stats["valid_tokens"] == empty.stats["valid_pairs"] == 0
    assert torch.isfinite(empty.total) and empty.total.item() == 0
    empty.total.backward()
    assert prediction.grad is not None and prediction.grad.count_nonzero() == 0


def test_loss_config_is_strict() -> None:
    validate_oaca_loss({"boundary_extra": 0.25, "boundary_width": 1, "temporal_weight": 0.05})
    for bad in (
        {"boundary_extra": 0.25, "boundary_width": 1},
        {"boundary_extra": -1, "boundary_width": 1, "temporal_weight": 0.05},
        {"boundary_extra": 0.25, "boundary_width": 1.5, "temporal_weight": 0.05},
    ):
        try:
            validate_oaca_loss(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid loss configuration: {bad}")
