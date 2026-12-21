"""Independent attention math and end-to-end tests on real, small LTX video blocks."""

from unittest.mock import patch

import pytest
import torch
from ltx_core.model.transformer.attention import PytorchAttention
from ltx_core.types import VIDEO_SCALE_FACTORS
from peft import LoraConfig, get_peft_model

from hicod.attention import oaca_attention
from hicod.context import build_context
from hicod.denoising import step_active, training_pair
from hicod.dit import predict_joint
from hicod.memory import ObservationMemoryBank
from hicod.oaca import ContextCache, OACAConfig, _score_rms, install_oaca
from models.ltx import LTXVideo, adapter_weights
from tests.test_utility_ltx import _tiny_backbone
from training.objective import joint_loss


def _make(dtype=torch.float32):
    torch.manual_seed(4379)
    m = LTXVideo(device="cpu", precision="bf16" if dtype == torch.bfloat16 else "fp32")
    m.scale_factors = VIDEO_SCALE_FACTORS
    m.transformer = get_peft_model(
        _tiny_backbone(2).to(dtype),
        LoraConfig(r=4, lora_alpha=4, target_modules=m._strategy["lora"]["target_modules"]),
    )
    m.requires_grad_(False).eval()
    for name, p in m.named_parameters():
        if "lora_B" in name:
            p.normal_(std=0.08)
    return m


def test_stage1_reference_before_oaca():
    m = _make()
    bank = ObservationMemoryBank(torch.randn(8, 4, 3, 2), 25, 24, (4, 4), (0, 1, 3, 3))
    gt = torch.randn(8, 4, 4, 4)
    sigmas = torch.tensor([1.0, 0.6, 0.2, 0.3])
    w, y = training_pair(m, bank, gt, (7, 12, 17, 22), sigmas, torch.randn(1, *gt.shape), active_only=True)
    out = predict_joint(m, w, torch.randn(1, 5, 64), torch.ones(1, 5, dtype=torch.long), prompt_sigma=0.5)
    # Measured on the unmodified d73c980 fixture with the pinned LTX 1.6.3 SDPA implementation.
    assert joint_loss(w, out, y).item() == pytest.approx(2.3356268405914307, abs=2e-6)
    assert out.sum().item() == pytest.approx(-3.41323471, abs=2e-5)
    assert torch.equal(w.sigmas, sigmas)
    assert not out[~w.generation_mask].count_nonzero()
    updated = step_active(m, w, out, torch.tensor([0.9, 0.5, 0.2, 0.1]))
    assert torch.equal(updated[0, :, :, :3, 1:3], bank.latent)
    assert torch.equal(m.patchify(updated)[:, 32:48], w.tokens[:, 32:48])
    assert len(adapter_weights(m.transformer)) == 32
    assert not hasattr(m.transformer.get_base_model(), "hicod_oaca")


def _config(mode="v_only"):
    return OACAConfig(
        mode=mode,
        encoder_dim=16,
        encoder_heads=2,
        encoder_layers=2,
        spatial_window=(2, 2),
        readout_dim=16,
        context_head_dim=4,
    ).to_dict()


def _case(m, ids=(24, 32, 40)):
    bank = ObservationMemoryBank(
        torch.randn(8, 49, 3, 2), 385, 24, (4, 4), (0, 1, 3, 3), original_ids=tuple(range(49)), total_frames=49
    )
    source = build_context(bank, ids, ids)
    gt = torch.randn(8, 3, 4, 4)
    sigmas = torch.tensor([0.4, 1.0, 0.2])
    noise = torch.randn(1, *gt.shape)
    window, target = training_pair(
        m, bank, gt, ids, sigmas, noise, active_only=True, local_time=True, observation_context=source
    )
    return window, target, torch.randn(1, 5, 64), torch.ones(1, 5, dtype=torch.long)


def _predict(m, case, **kwargs):
    window, _, text, mask = case
    return predict_joint(m, window, text, mask, prompt_sigma=0.5, **kwargs)


def _heads(t):
    return t.unflatten(-1, (2, -1)).transpose(1, 2)


def _attention(q, k, v, delta, bias=None):
    sdpa = PytorchAttention()
    return oaca_attention(q, k, v, 2, bias, delta=delta, native=sdpa, masked=sdpa)


@pytest.mark.parametrize("mode", ["v_only", "qkv"])
@torch.no_grad()
def test_missing_owner_still_receives_other_sources(mode):
    m = _make()
    window = _case(m, ids=(0, 1, 5))[0]
    module = install_oaca(m.transformer.get_base_model(), _config(mode)).eval()
    anchors = module.anchors(window, torch.float32, None)
    assert anchors.encoded[0] is None
    block = module.blocks[0]
    block.value.weight.normal_(std=0.1)
    if mode == "qkv":
        block.key.weight.normal_(std=0.1)
    delta, score = block(torch.randn(1, 48, 64), anchors)
    for projection in (delta, *(score or ())):
        assert not projection[:, :16].count_nonzero()
        assert projection[:, 16:].count_nonzero()
    # Uniform native logits. Zero context queries keep row 0 uniform in QKV too.
    h = torch.zeros_like(delta)
    out = oaca_attention(h, h, h, block.heads, delta=delta, context_qk=score, native=PytorchAttention(), masked=None)
    torch.testing.assert_close(out[:, :16], delta.mean(1, keepdim=True).expand(-1, 16, -1))
    assert out[:, :16].count_nonzero()


def test_v_only_source_row_and_mask_gradient():
    torch.manual_seed(82)
    inputs = [torch.randn(1, 6, 8, requires_grad=True) for _ in range(4)]
    q, k, v, delta = inputs
    bias = torch.randn(1, 1, 6, 6) * 0.05
    bias[..., -1] = -torch.inf
    scores = _heads(q) @ _heads(k).transpose(-1, -2) / 2
    a = (scores + bias).softmax(dim=-1)
    expected = (a @ _heads(v + delta)).transpose(1, 2).flatten(2)
    actual = _attention(*inputs, bias)
    torch.testing.assert_close(expected, actual)
    probe = torch.randn_like(expected)
    for g, ref in zip(
        torch.autograd.grad(actual, inputs, probe), torch.autograd.grad(expected, inputs, probe), strict=True
    ):
        torch.testing.assert_close(g, ref, rtol=2e-5, atol=2e-6)
    change = torch.zeros_like(delta)
    change[:, :2] = 0.8
    changed = _attention(q, k, v, delta + change, bias)
    # Two tokens per Active. Only L24 changes. Check the row of L32.
    diff = _heads(changed - actual)[:, :, 2:4]
    torch.testing.assert_close(diff, a[:, :, 2:4, :2] @ _heads(change)[:, :, :2])
    assert diff.norm() > 0
    assert not _attention(*inputs, torch.zeros(6, 6, dtype=torch.bool)).count_nonzero()


@pytest.mark.parametrize("values", [False, True])
def test_qkv_joint_scores_and_gradients(values):
    torch.manual_seed(50)
    inputs = [torch.randn(2, 6, dim, requires_grad=True) for dim in (8, 8, 8, 8, 6, 6)]
    q, k, v, delta, qr, kr = inputs
    bias = torch.randn(2, 6, 6) * 0.4
    bias[:, :, -1] = -torch.inf
    sh = _heads(q) @ _heads(k).transpose(-1, -2) / 2
    sr = _heads(qr) @ _heads(kr).transpose(-1, -2) / 3**0.5
    torch.testing.assert_close(_score_rms(qr, kr, 2), sr.square().mean().sqrt())
    a = (sh + sr + bias[:, None]).softmax(-1)
    dv = delta * int(values)
    expected = (a @ _heads(v + delta * int(values))).transpose(1, 2).flatten(2)
    actual = oaca_attention(q, k, v, 2, bias, delta=dv, native=None, masked=None, context_qk=(qr, kr))
    torch.testing.assert_close(expected, actual)
    probe = torch.randn_like(expected)
    for grad, ref in zip(
        torch.autograd.grad(actual, inputs, probe), torch.autograd.grad(expected, inputs, probe), strict=True
    ):
        torch.testing.assert_close(grad, ref, rtol=2e-5, atol=2e-6)
    assert not torch.allclose(actual, _attention(q, k, v, dv, bias))
    empty = oaca_attention(
        q, k, v, 2, torch.zeros(6, 6, dtype=torch.bool), delta=dv, native=None, masked=None, context_qk=(qr, kr)
    )
    assert torch.isfinite(empty).all() and not empty.count_nonzero()


@pytest.mark.parametrize("mode", ["v_only", "qkv"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_equivalence_and_two_updates(dtype, mode):
    m = _make(dtype)
    case = _case(m)
    w, y = case[:2]
    base = m.transformer.get_base_model()
    native = _predict(m, case, disable_oaca=True)
    handlers = [(b.attn1.attention_function, b.attn1.masked_attention_function) for b in base.transformer_blocks]
    frozen = {name: p.detach().clone() for name, p in m.named_parameters()}
    base.set_gradient_checkpointing(True)
    oaca = install_oaca(base, _config(mode))
    # PEFT re-enables LoRA gradients when leaving disable_adapter(). Keep
    # the comparison backbone separate from the frozen optimizer fixture.
    without_lora = _make(dtype)
    with torch.no_grad(), without_lora.transformer.disable_adapter():
        assert not torch.equal(_predict(without_lora, case, disable_oaca=True), native)
    if mode == "v_only":
        assert all(not hasattr(b, "query") and not hasattr(b, "key") for b in oaca.blocks)
    else:
        assert all(b.query.weight.count_nonzero() and not b.key.weight.count_nonzero() for b in oaca.blocks)
    assert {id(p) for p in m.parameters() if p.requires_grad} == {id(p) for p in oaca.parameters()}
    opt = torch.optim.AdamW(oaca.parameters(), lr=1e-3)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        stats = {}
        actual = _predict(m, case, oaca_stats=stats)
        if not step:
            tolerance = 0 if mode == "v_only" else (2e-6 if dtype == torch.float32 else 0.02)
            torch.testing.assert_close(actual, native, atol=tolerance, rtol=0)
            assert all(not s["delta_v_rms"] and not s.get("context_score_rms", 0) for s in stats.values())
        else:
            assert all(s["delta_v_rms"] > 0 for s in stats.values())
            assert (actual - native).abs().max() > 0
        loss = joint_loss(w, actual, y)
        loss.backward()
        assert all(b.value.weight.grad.norm() > 0 for b in oaca.blocks)
        if mode == "qkv":
            assert all(b.key.weight.grad.norm() > 0 for b in oaca.blocks)
            if step:
                assert all(b.query.weight.grad.norm() > 0 for b in oaca.blocks)
                assert all(s["context_score_rms"] > 0 for s in stats.values())
        if step:
            assert all(
                p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0
                for p in oaca.encoder.parameters()
                if p.ndim > 1
            )
            assert all(b.readout.hidden.weight.grad.norm() > 0 for b in oaca.blocks)
        opt.step()
    assert all(torch.equal(frozen[n], p) and p.grad is None for n, p in m.named_parameters() if n in frozen)
    with patch.object(oaca.encoder, "forward", side_effect=AssertionError("empty/disabled context")):
        torch.testing.assert_close(_predict(m, case, disable_oaca=True), native, rtol=0, atol=0)
        dense = _case(m, (1, 2, 3))
        assert dense[0].observation_context is None
        assert torch.equal(_predict(m, dense), _predict(m, dense, disable_oaca=True))
    assert handlers == [
        (b.attn1.attention_function, b.attn1.masked_attention_function) for b in base.transformer_blocks
    ]


@pytest.mark.parametrize("mode", ["v_only", "qkv"])
@torch.no_grad()
def test_observation_only_and_cache_identity(mode):
    m = _make()
    case = _case(m)
    w, _, text, mask = case
    source = w.observation_context
    base = m.transformer.get_base_model()
    module = install_oaca(base, _config(mode)).eval()
    for b in module.blocks:
        b.value.weight.normal_(std=0.1)
        if mode == "qkv":
            b.key.weight.normal_(std=0.1)
    cache = ContextCache()
    with patch.object(module.encoder, "forward", wraps=module.encoder.forward) as spy:
        first = _predict(m, case, oaca_cache=cache)
        assert torch.equal(_predict(m, case, oaca_cache=cache), first)
        assert spy.call_count == 1
        assert torch.equal(_predict(m, case), first)
        assert spy.call_count == 2
        source.bank.latent[:, 25].add_(1.0)
        assert not torch.equal(_predict(m, case, oaca_cache=cache), first)
        assert spy.call_count == 3
        module.encoder.requires_grad_(False)
        next(module.encoder.parameters()).add_(0.02)
        _predict(m, case, oaca_cache=cache)
        assert spy.call_count == 4
        cache.clear()
        _predict(m, case, oaca_cache=cache)
        assert spy.call_count == 5
    hidden = torch.randn(1, 48, 64)
    anchors = module.anchors(w, torch.float32, None)
    assert not anchors.observed[w.generation_mask].count_nonzero()
    assert torch.equal(anchors.positions[..., -1].bool(), ~w.generation_mask)
    before = module.blocks[0].readout(hidden, anchors)
    source.bank.latent[:, 25].add_(3.0)
    after = module.blocks[0].readout(hidden, module.anchors(w, torch.float32, None))
    assert not torch.equal(before[:, :16], after[:, :16])
    assert torch.equal(before[:, 16:], after[:, 16:])
    # Holding z and text fixed, replace clean GT anywhere outside the observed crop.
    gt = torch.randn(8, 3, 4, 4)
    noise = torch.randn(1, *gt.shape)

    def from_gt(clean):
        window, target = training_pair(
            m,
            source.bank,
            clean,
            tuple(w.active_ranges),
            torch.ones(3),
            noise,
            active_only=True,
            local_time=True,
            observation_context=source,
        )
        return window, target, text, mask

    a = from_gt(gt)
    gt[..., 0] += 9
    b = from_gt(gt)
    assert torch.equal(a[0].tokens, b[0].tokens) and not torch.equal(a[1], b[1])
    assert torch.equal(_predict(m, a), _predict(m, b))
    assert not torch.equal(_predict(m, a), _predict(m, a, disable_oaca=True))
