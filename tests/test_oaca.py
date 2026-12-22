"""Joint attention against an explicit two-head reference and the native DiT."""

import unittest
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import torch
from ltx_core.model.transformer.attention import PytorchAttention

from hicod import oaca
from hicod.attention import oaca_attention
from hicod.oaca import install_oaca
from tests.fixtures import joint_case, make_model, oaca_config, predict


def _heads(tensor):
    return tensor.unflatten(-1, (2, -1)).transpose(1, 2)


class OACATest(unittest.TestCase):
    @torch.no_grad()
    def test_zero_initialization(self):
        """Compare to Stage 1 before installing OACA, with a live, nonempty context."""
        layouts = (("midpoint", (24, 32, 40), 8), ("next_active", (0, 1, 2), 1))
        for mode, (policy, ids, gap) in product(("v_only", "qkv"), layouts):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(mode=mode, dtype=dtype, policy=policy):
                    model = make_model(dtype)
                    case = joint_case(model, ids, policy=policy, active_gap=gap)
                    window = case[0]
                    self.assertEqual(window.observation_context.valid_count, 3)
                    native = predict(model, (replace(window, observation_context=None), *case[1:]))
                    self.assertGreater(native.abs().max().item(), 0)
                    assert model.transformer is not None
                    cfg = oaca_config(mode, reference_policy=policy)
                    oaca = install_oaca(model.transformer.get_base_model(), cfg).eval()
                    stats: dict[int, dict[str, torch.Tensor]] = {}
                    actual = predict(model, case, oaca_stats=stats)
                    self.assertEqual(len(stats), len(oaca.blocks))
                    for index, block in enumerate(oaca.blocks):
                        self.assertEqual(block.gate.count_nonzero(), 0)
                        self.assertEqual(stats[index]["delta_v_rms"], 0)
                        if mode == "qkv":
                            self.assertEqual(block.key.weight.count_nonzero(), 0)
                            self.assertGreater(block.query.weight.count_nonzero(), 0)
                            self.assertEqual(stats[index]["context_score_rms"], 0)
                    # QKV uses a wider fused SDPA kernel, which can round differently.
                    atol = 0 if mode == "v_only" else (2e-6 if dtype == torch.float32 else 0.02)
                    torch.testing.assert_close(actual, native, rtol=0, atol=atol)
                    torch.testing.assert_close(predict(model, case, disable_oaca=True), native, rtol=0, atol=0)

    def test_joint_softmax_and_backward(self):
        torch.manual_seed(82)
        for mode in ("v_only", "qkv"):
            with self.subTest(mode=mode):
                # Native head width 4, context head width 3. Each score has its own scale.
                widths = (8, 8, 8, 8) + ((6, 6) if mode == "qkv" else ())
                inputs = [torch.randn(2, 6, width, requires_grad=True) for width in widths]
                q, k, v, delta, *context = inputs
                bias = torch.randn(2, 1, 6, 6) * 0.05
                bias[..., -1] = -torch.inf
                scores = _heads(q) @ _heads(k).transpose(-1, -2) / 4**0.5
                if context:
                    qr, kr = context
                    scores = scores + _heads(qr) @ _heads(kr).transpose(-1, -2) / 3**0.5
                expected = ((scores + bias).softmax(-1) @ _heads(v + delta)).transpose(1, 2).flatten(2)
                sdpa = PytorchAttention()
                actual = oaca_attention(
                    q, k, v, 2, bias, delta=delta, native=sdpa, masked=sdpa, context_qk=tuple(context) or None
                )
                torch.testing.assert_close(actual, expected)
                probe = torch.randn_like(actual)
                received = torch.autograd.grad(actual, inputs, probe)
                reference = torch.autograd.grad(expected, inputs, probe)
                for grad, ref in zip(received, reference, strict=True):
                    torch.testing.assert_close(grad, ref, rtol=2e-5, atol=2e-6)

    @torch.no_grad()
    def test_unequal_context_rows_and_source_value_delivery(self):
        """Inspect the inputs and output of the joint kernel before the head gates."""
        for mode in ("v_only", "qkv"):
            with self.subTest(mode=mode):
                model = make_model()
                case = joint_case(model, ids=(0, 1, 5))
                assert model.transformer is not None
                base = model.transformer.get_base_model()
                module = install_oaca(base, oaca_config(mode)).eval()
                block = module.blocks[0]
                block.gate.fill_(0.4)
                if mode == "qkv":
                    block.key.weight.normal_(std=0.1)
                with patch.object(oaca, "oaca_attention", wraps=oaca_attention) as attention:
                    predict(model, case)
                args, kwargs = attention.call_args_list[0]
                q, k, _v, heads, mask = args
                self.assertEqual(heads, 2)
                self.assertEqual(q.shape, (1, 48, 64))
                self.assertEqual(k.shape, q.shape)
                self.assertIsNone(mask)
                delta, score = kwargs["delta"], kwargs["context_qk"]
                for projection in (delta, *(score or ())):
                    self.assertEqual(projection[:, :16].count_nonzero(), 0)
                    self.assertGreater(projection[:, 16:].count_nonzero(), 0)
                # Nonuniform native attention. Change just one source value.
                delta.zero_()
                delta[:, 31] = 1
                on = oaca_attention(*args, **kwargs)
                off = oaca_attention(*args, **{**kwargs, "delta": torch.zeros_like(delta)})
                logits = _heads(q) @ _heads(k).transpose(-1, -2) / 32**0.5
                if score:
                    logits += _heads(score[0]) @ _heads(score[1]).transpose(-1, -2) / 4**0.5
                expected = logits.softmax(-1) @ _heads(delta)
                torch.testing.assert_close(_heads(on - off), expected, atol=1e-6, rtol=1e-5)
                self.assertTrue((_heads(on - off)[:, :, :16] > 0).all())

    @torch.no_grad()
    def test_r_accumulates_and_only_local_sources_change_before_joint(self):
        for count in (1, 2, "all"):
            with self.subTest(memory_query_blocks=count):
                model = make_model(blocks=3)
                case = joint_case(model, ids=(20, 28, 36))
                window = case[0]
                source = window.observation_context
                assert model.transformer is not None and source is not None
                base = model.transformer.get_base_model()
                cfg = {**oaca_config(), "memory_query_blocks": count}
                module = install_oaca(base, cfg).eval()
                for block in module.blocks:
                    block.gate.fill_(0.5)
                reads = (True, count != 1, count == "all")
                self.assertEqual(tuple("k" in block.context for block in module.blocks), reads)
                with patch.object(oaca, "_local_read", wraps=oaca._local_read) as read:
                    history: list = []
                    for block in module.blocks:
                        block.register_forward_hook(lambda _, args, out, history=history: history.append((args, out)))
                    baseline = predict(model, case)
                    x, r, memory, _ = history[0][0]
                    self.assertNotEqual(x.x.data_ptr(), r.data_ptr())
                    torch.testing.assert_close(x.x, r, atol=0, rtol=0)
                    self.assertEqual(r.shape, (1, 48, 64))
                    self.assertEqual(memory.x.shape[1], sum(memory.lengths))
                    self.assertEqual(tuple(args[-1] is not None for args, _ in read.call_args_list), reads)
                    self.assertIs(history[1][0][1], history[0][1][1])
                    self.assertFalse(torch.equal(history[1][0][1], r))
                    self.assertFalse(torch.equal(history[1][0][1], history[1][0][0].x))
                # Frame 27 belongs only to owner 28. H and both other local reads are fixed.
                source.bank.frame(27).add_(3)
                changed = predict(model, case)
                a = history[0][1][1].chunk(3, 1)
                b = history[len(module.blocks)][1][1].chunk(3, 1)
                self.assertEqual([torch.equal(i, j) for i, j in zip(a, b, strict=True)], [True, False, True])
                self.assertFalse(torch.equal(baseline, changed))
                # The current, final R FFN feeds this very block's Joint Attention.
                module.blocks[-1].context["ff_out"].B.weight.normal_(std=0.1)
                self.assertFalse(torch.equal(changed, predict(model, case)))

    @torch.no_grad()
    def test_dense_window_bypasses_context_with_adapted_cooperative_weights(self):
        for mode in ("v_only", "qkv"):
            model = make_model()
            case = joint_case(model, ids=(27, 28, 29))
            assert model.transformer is not None
            base = model.transformer.get_base_model()
            original = predict(model, case)
            module = install_oaca(base, oaca_config(mode)).eval()
            for block in module.blocks:
                block.gate.fill_(0.7)
            base.transformer_blocks[0].attn1.to_v.lora_B.default.weight.add_(0.1)
            with patch.object(module, "prepare", side_effect=AssertionError("D0 prepared R or M")):
                off = predict(model, case, disable_oaca=True)
                on = predict(model, case)
            self.assertFalse(torch.equal(original, off))
            torch.testing.assert_close(on, off, rtol=0, atol=0)

    @torch.no_grad()
    def test_context_changes_values_without_changing_active_logits(self):
        model = make_model()
        case = joint_case(model)
        assert model.transformer is not None
        block = install_oaca(model.transformer.get_base_model(), oaca_config()).eval().blocks[0]
        block.gate.fill_(0.4)
        with patch.object(oaca, "oaca_attention", wraps=oaca_attention) as attention:
            predict(model, case)
            for branch in block.context.values():
                branch.B.weight.normal_(std=0.05)
            predict(model, case)
        before, after = attention.call_args_list[::2]
        for original, perturbed in zip(before.args[:3], after.args[:3], strict=True):
            torch.testing.assert_close(original, perturbed, atol=0, rtol=0)
        self.assertIsNone(after.kwargs["context_qk"])
        self.assertFalse(torch.equal(before.kwargs["delta"], after.kwargs["delta"]))

    @torch.no_grad()
    def test_cache_keys_and_custom_grid_bypass(self):
        from hicod.context import build_context
        from hicod.dit import prepare_joint_input
        from hicod.memory import ObservationMemoryBank

        model = make_model()
        assert model.transformer is not None
        base = model.transformer.get_base_model()
        module = install_oaca(base, oaca_config()).eval()
        cache = oaca.ContextCache()
        cfg = module.config
        bank = ObservationMemoryBank(torch.randn(8, 9, 2, 2), 65, 24, (4, 4), (0, 0, 2, 2))

        def make_window(b, ids=(0, 4, 8)):
            return prepare_joint_input(
                model,
                b,
                torch.rand(1, 8, len(ids), 4, 4),
                ids,
                torch.rand(len(ids)),
                observation_context=build_context(b, ids, ids),
            )

        def get(w):
            return cache.get(base, w, cfg, w.tokens.dtype)

        window = make_window(bank)
        memory = get(window)
        another_step = make_window(bank)
        with patch.object(torch, "equal", side_effect=AssertionError("cache hit synchronized the grid")):
            self.assertIs(memory, get(another_step))
        for changed in (
            make_window(replace(bank, latent=bank.latent + 1)),
            make_window(replace(bank, box=(1, 1, 3, 3))),
            make_window(bank, (0, 2, 4, 6, 8)),
            replace(window, positions=window.positions + 1),
            replace(window, keyframes_mask=window.keyframes_mask.clone().zero_()),
            replace(window, generation_mask=~window.generation_mask),
        ):
            self.assertIsNot(get(changed), memory)
        with torch.enable_grad():
            self.assertIsNot(get(window), memory)
        base.patchify_proj.weight.add_(0.01)
        self.assertIsNot(get(window), memory)
        projected = get(window)
        bank.frame(1).add_(2)
        self.assertIsNot(get(window), projected)

    def test_nonzero_score_projection_gradients(self):
        model = make_model()
        case = joint_case(model)
        assert model.transformer is not None
        module = install_oaca(model.transformer.get_base_model(), oaca_config("qkv"))
        block = module.blocks[0]
        torch.nn.init.normal_(block.key.weight, std=0.2)
        z = torch.randn(1, 7, 64, requires_grad=True)
        q, k, v, delta = (torch.randn_like(z, requires_grad=True) for _ in range(4))
        qc, kc = block.query(z), block.key(z)
        bias = torch.randn(1, 7, 7) * 0.18
        bias[..., -2:] = -torch.inf
        sdpa = PytorchAttention()
        output = oaca_attention(q, k, v, 2, bias, delta=delta, context_qk=(qc, kc), native=sdpa, masked=sdpa)
        logits = _heads(q) @ _heads(k).transpose(-2, -1) / 32**0.5
        logits = logits + _heads(qc) @ _heads(kc).transpose(-2, -1) / 4**0.5 + bias[:, None]
        reference = (logits.softmax(-1) @ _heads(v + delta)).transpose(1, 2).flatten(2)
        torch.testing.assert_close(output, reference, rtol=1e-4, atol=1e-5)
        inputs = (q, k, v, delta, z, block.query.weight, block.key.weight)
        probe = torch.randn_like(output)
        actual = torch.autograd.grad(output, inputs, probe, retain_graph=True)
        expected = torch.autograd.grad(reference, inputs, probe)
        for x, y in zip(actual, expected, strict=True):
            torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-4)
        self.assertGreater(predict(model, case).abs().sum(), 0)
