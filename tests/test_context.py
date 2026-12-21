"""Ownership and shared Temporal Focal encoder tests for OACA."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import torch

from hicod.context import ContextEncoder, ContextInput, _FocalBlock, build_context
from hicod.memory import ObservationMemoryBank
from hicod.oaca import OACAConfig


def _bank(ids=tuple(range(49)), *, height=5, width=6):
    torch.manual_seed(71)
    latent = torch.randn(4, len(ids), height, width)
    return ObservationMemoryBank(
        latent,
        1 + 8 * 48,
        24,
        (8, 10),
        (1, 2, 1 + height, 2 + width),
        original_ids=ids,
        total_frames=49,
    )


def _config(layers=2):
    return OACAConfig(
        encoder_dim=16,
        encoder_heads=4,
        encoder_layers=layers,
        spatial_window=(2, 3),
        readout_dim=16,
        context_head_dim=4,
    )


def test_ownership_uses_global_layout_and_shares_midpoints() -> None:
    bank = _bank()
    source = build_context(bank, (16, 24, 32, 40, 48), (24, 32, 40))
    assert source is not None
    assert source.references == {
        24: (20, 21, 22, 23, 25, 26, 27, 28),
        32: (28, 29, 30, 31, 33, 34, 35, 36),
        40: (36, 37, 38, 39, 41, 42, 43, 44),
    }
    assert source.valid_count == 3
    assert all(owner not in refs for owner, refs in source.references.items())
    local = build_context(bank, (24, 32, 40), (24, 32, 40))
    assert local is not None
    assert local.references[24] == (25, 26, 27, 28)
    assert local.references[40] == (36, 37, 38, 39)


def test_d0_bypasses_and_packed_bank_contract_is_strict() -> None:
    bank = _bank()
    assert build_context(bank, tuple(range(49)), tuple(range(49))) is None
    packed = _bank(ids=(0, 2, 4))
    try:
        build_context(packed, (0, 2, 4), (0, 2, 4))
    except ValueError as error:
        assert "encoded" in str(error)
    else:
        raise AssertionError("Missing packed reference observations were accepted")


def test_d5_context_lengths_and_irregular_window_edges():
    # Synthetic long fixture. The local Long split has fewer than 481 latents.
    bank = ObservationMemoryBank(torch.randn(4, 481, 1, 2), 3841, 24, (2, 3), (1, 0, 2, 2))
    active = tuple(range(0, 481, 32))
    source = build_context(bank, active, active)
    assert source.references[0] == tuple(range(1, 17))
    assert source.references[480] == tuple(range(464, 480))
    assert source.references[256] == (*range(240, 256), *range(257, 273))
    encoded = ContextEncoder(4, _config(layers=1))(source)
    assert [row.size(1) for row in encoded] == [34, *([66] * 14), 34]
    # The final shorter interval is still shared by overlapping windows.
    irregular = (0, 32, 64, 69, 71)
    first = build_context(bank, irregular, irregular[:3])
    last = build_context(bank, irregular, irregular[2:])
    assert first.references[64] == last.references[64] == (*range(48, 64), 65, 66)
    assert last.references[69] == (67, 68, 70)
    assert last.references[71] == (70,)


def test_encoder_preserves_every_space_time_token_and_gradients() -> None:
    bank = _bank(ids=(0, 1, 2, 3, 4), height=3, width=5)
    source = ContextInput(bank, {0: (1, 2), 2: (), 4: (2, 3)})
    encoder = ContextEncoder(4, _config())
    encoded = encoder(source)
    assert len(encoded) == 3 and encoded[1] is None
    assert encoded[0] is not None and encoded[0].shape == (1, 3 * 3 * 5, 16)
    assert encoded[2] is not None and encoded[2].shape == (1, 3 * 3 * 5, 16)
    sum(value.square().mean() for value in encoded if value is not None).backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in encoder.parameters()
    )


def test_focal_padding_is_masked_and_causal_time_centers_are_exact() -> None:
    block = _FocalBlock(8, 2, (2, 3))
    values = torch.randn(1, 2, 3, 5, 8)
    native = torch.nn.functional.scaled_dot_product_attention
    masks = []

    def capture(*args, **kwargs):
        masks.append(kwargs["attn_mask"].detach())
        return native(*args, **kwargs)

    with patch("hicod.context.F.scaled_dot_product_attention", side_effect=capture):
        output = block(values)
    assert output.shape == values.shape and torch.isfinite(output).all()
    # 3x5 pads to 4x6, leaving nine invalid cells per time step across four
    # windows. The per-time pooled keys are always valid.
    assert len(masks) == 1
    assert masks[0].isneginf().sum().item() == 2 * 9
    pad = torch.nn.functional.pad

    def altered_padding(tensor, padding):
        # Replace padded feature cells, while retaining the original validity map.
        return pad(tensor, padding, value=123.0 if tensor.size(-1) == 8 else 0.0)

    with patch("hicod.context.F.pad", side_effect=altered_padding):
        torch.testing.assert_close(block(values), output, atol=0, rtol=0)
    bank = _bank(ids=(0, 1, 2))
    assert ContextEncoder._time_center(0, bank) == 0.5 / 24
    assert ContextEncoder._time_center(1, bank) == 5 / 24
    assert ContextEncoder._time_center(2, bank) == 13 / 24


def test_gradient_checkpointing_matches_forward_and_backward() -> None:
    bank = _bank(ids=(0, 1, 2), height=3, width=5)
    source = ContextInput(bank, {0: (1, 2)})
    torch.manual_seed(17)
    plain = ContextEncoder(4, _config(layers=2)).train()
    checkpointed = ContextEncoder(4, _config(layers=2)).train()
    checkpointed.load_state_dict(plain.state_dict())
    checkpointed.gradient_checkpointing = True
    out_plain = plain(source)[0]
    out_checkpoint = checkpointed(source)[0]
    assert out_plain is not None and out_checkpoint is not None
    torch.testing.assert_close(out_plain, out_checkpoint, rtol=0, atol=0)
    out_plain.square().mean().backward()
    out_checkpoint.square().mean().backward()
    for left, right in zip(plain.parameters(), checkpointed.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, rtol=2e-5, atol=2e-7)


def test_time_order_and_distant_spatial_observations_affect_context_without_cross_active_leak() -> None:
    bank = _bank(ids=(0, 1, 2, 3, 4), height=4, width=4)
    source = ContextInput(bank, {1: (0, 2), 3: (2, 4)})
    torch.manual_seed(9)
    encoder = ContextEncoder(4, _config(layers=1)).eval()
    baseline = encoder(source)

    changed = bank.latent.clone()
    # Change frame 0 at the spatial corner opposite several local queries.
    changed[:, bank.id_to_offset[0], -1, -1].add_(7)
    altered = encoder(replace(source, bank=replace(bank, latent=changed)))
    assert baseline[0] is not None and altered[0] is not None
    assert baseline[1] is not None and altered[1] is not None
    assert not torch.equal(baseline[0], altered[0])
    # Inspect a center token outside the changed corner's spatial window.
    assert not torch.equal(baseline[0][:, 16], altered[0][:, 16])
    # Frame 0 is private to Active 1 and must never leak into Active 3.
    torch.testing.assert_close(baseline[1], altered[1], rtol=0, atol=0)

    reversed_source = ContextInput(bank, {1: (0, 2)})
    reversed_bank = replace(bank, latent=bank.latent.index_select(1, torch.tensor([2, 1, 0, 3, 4])))
    # Reassigning observations to original IDs changes temporal content while
    # leaving shape and owner fixed; signed time embeddings keep the result distinct.
    assert not torch.equal(
        encoder(reversed_source)[0],
        encoder(replace(reversed_source, bank=reversed_bank))[0],
    )


def test_context_input_rejects_center_duplicate_and_unordered_references() -> None:
    bank = _bank(ids=(0, 1, 2))
    for references in ({1: (0, 1)}, {1: (2, 0)}, {2: (), 0: ()}):
        try:
            ContextInput(bank, references)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid references were accepted: {references}")
    immutable = ContextInput(bank, {1: (0, 2)})
    try:
        immutable.references[1] = ()
    except TypeError:
        pass
    else:
        raise AssertionError("Context ownership remained mutable")
