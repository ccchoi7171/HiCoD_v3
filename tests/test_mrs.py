"""Counterfactual memory supervision on small, real multi-head QKV video blocks."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from hicod import oaca
from hicod.context import ContextInput
from hicod.denoising import training_pair
from hicod.dit import predict_joint
from hicod.memory import ObservationMemoryBank, select_memory
from tests.fixtures import make_model, oaca_config
from training.stage2 import validation
from training.stage2.active import Example
from training.stage2.objective import oaca_loss
from training.stage2.optimization import group_gradient_norms, install_mrs_projection


def _model(*, dtype=torch.float32, dropout=0.0, opened=False, reference_policy="midpoint"):
    model = make_model(dtype, blocks=2)
    base = model.transformer.get_base_model()
    settings = oaca_config("qkv", reference_policy=reference_policy)
    settings["context_lora"]["dropout"] = dropout
    module = oaca.install_oaca(base, settings)
    if dropout:
        for layer in base.modules():
            if hasattr(layer, "lora_dropout") and "default" in layer.lora_dropout:
                layer.lora_dropout["default"] = nn.Dropout(dropout)
    if opened:
        with torch.no_grad():
            for block in module.blocks:
                block.gate.fill_(0.4)
                block.key.weight.normal_(std=0.1)
                for branch in block.context.values():
                    branch.B.weight.normal_(std=0.05)
    install_mrs_projection(model, base)
    model.train()
    return model, base, module


def _example(
    model, ids=(0, 1, 5), sigmas=(0.4, 1.0, 0.2), moving=(True, True, True), *, policy="midpoint", active_gap=None
):
    total = ids[-1] + 1
    refs = select_memory(ids, ids, num_frames=total, policy=policy, active_gap=active_gap)
    packed = tuple(sorted(set(ids).union(*refs.values())))
    bank = ObservationMemoryBank(
        torch.randn(8, len(packed), 3, 2), 1 + 8 * (total - 1), 24, (4, 4), (0, 1, 3, 3),
        original_ids=packed, total_frames=total,
    )
    gt = torch.randn(8, len(ids), 4, 4)
    window, target = training_pair(
        model, bank, gt, ids, torch.tensor(sigmas), torch.randn_like(gt[None]), active_only=True,
        observation_context=ContextInput.from_references(bank, ids, refs, policy=policy, active_gap=active_gap),
    )
    plan = SimpleNamespace(ids=ids, sigmas=sigmas, moving=moving, new=(False,) * len(ids), seed=35)
    return Example(window, target, torch.randn(1, 5, 64), torch.ones(1, 5, dtype=torch.long), plan, {})


def _predict(model, example, **kwargs):
    return predict_joint(model, example.window, example.context, example.context_mask, prompt_sigma=0.5, **kwargs)


def _config(weight):
    return {
        "hierarchical": {"prompt_sigma": 0.5},
        "oaca": {"mode": "qkv"},
        "loss": {"type": "masked_flow_matching", "mrs_weight": weight},
    }


def _loss(model, example, weight, **kwargs):
    return validation.predict_loss(model, example, _config(weight), profile=False, **kwargs)


def _reference_read(q, k, v, memory_kv, slices, heads):
    """One explicit softmax per owner over its own H and the specified real memory slots."""
    def split(t):
        return t.unflatten(-1, (heads, -1)).transpose(1, 2)

    outputs = []
    for qr, kh, vh, slots in zip(*(t.chunk(len(slices), dim=1) for t in (q, k, v)), slices, strict=True):
        keys = split(torch.cat((kh, memory_kv[0][:, slots]), dim=1))
        values = split(torch.cat((vh, memory_kv[1][:, slots]), dim=1))
        scores = split(qr) @ keys.transpose(-1, -2) / keys.shape[-1] ** 0.5
        outputs.append((scores.softmax(-1) @ values).transpose(1, 2).flatten(2))
    return torch.cat(outputs, dim=1)


class MRSTest(unittest.TestCase):
    def test_d0_uses_adjacent_clean_active_crops_and_backpropagates_mrs(self):
        model, _, module = _model(opened=True, reference_policy="next_active")
        example = _example(model, ids=(0, 1, 2), policy="next_active", active_gap=1)
        self.assertEqual(dict(example.window.observation_context.references), {0: (1,), 1: (0, 2), 2: (1,)})
        with (
            patch.object(oaca, "_local_read", wraps=oaca._local_read) as local,
            patch.object(oaca, "oaca_attention", wraps=oaca.oaca_attention) as joint,
        ):
            result, prediction = _loss(model, example, 0.1)
        # Each observed crop has 6 cells. Center teacher reads across both blocks,
        # followed by the Full student's paired first read and its second block.
        self.assertEqual(
            [call.args[4] for call in local.call_args_list],
            [(6, 6, 6), (6, 6, 6), (12, 18, 12), (6, 6, 6), (12, 18, 12)],
        )
        full, center = local.call_args_list[2:4]
        slots = (slice(0, 6), slice(18, 24), slice(36, 42))
        for kv, center_kv in zip(full.args[5], center.args[5], strict=True):
            torch.testing.assert_close(torch.cat([kv[:, span] for span in slots], 1), center_kv, rtol=0, atol=0)
        self.assertEqual(joint.call_count, 4)
        for call in joint.call_args_list:
            q, k = call.kwargs["context_qk"]
            self.assertGreater(q.norm() * k.norm(), 0)
            self.assertGreater(call.kwargs["delta"].norm(), 0)
        self.assertEqual(result.stats["mrs_valid_tokens"], 30)  # 3 owners × 10 generated cells
        torch.testing.assert_close(result.total, result.fm + 0.1 * result.mrs)
        cold, _, initialized = _model(reference_policy="next_active")
        cold_result, _ = _loss(cold, example, 0.1)
        states = (("opened", module.blocks, result.mrs), ("initial", initialized.blocks, cold_result.mrs))
        for state, blocks, mrs in states:
            with self.subTest(state=state):
                projections = [blocks[0].context[key].B.weight for key in ("q", "k", "v")]
                for key, grad in zip(("q", "k", "v"), torch.autograd.grad(mrs, projections), strict=True):
                    self.assertTrue(torch.isfinite(grad).all(), key)
                    self.assertGreater(grad.norm(), 0, key)

        with torch.no_grad():
            self.assertFalse(torch.equal(prediction, _predict(model, example, disable_oaca=True)))
            self.assertFalse(torch.equal(prediction, _predict(model, example, center_only=True)))
            with patch.object(validation, "predict_joint", wraps=predict_joint) as forwards:
                unweighted, fm_prediction = _loss(model, example, 0.0)
            self.assertEqual(forwards.call_count, 1)
            self.assertIsNone(unweighted.mrs)
            torch.testing.assert_close(fm_prediction, prediction, rtol=0, atol=0)
            solitary = _example(model, (0,), (1.0,), (True,), policy="next_active", active_gap=1)
            with (
                patch.object(validation, "predict_joint", wraps=predict_joint) as forwards,
                patch.object(model.mrs_projection, "forward", side_effect=AssertionError("no real neighbor")),
            ):
                skipped, _ = _loss(model, solitary, 0.1)
            self.assertEqual(forwards.call_count, 1)
            self.assertIsNone(skipped.mrs)
            self.assertIsNone(solitary.window.observation_context)

    @torch.no_grad()
    def test_center_is_h_plus_own_crop_and_only_the_first_read_is_supervised(self):
        model, base, module = _model(opened=True)
        example = _example(model)
        source = example.window.observation_context
        self.assertEqual(dict(source.references), {0: (), 1: (2, 3), 5: (3, 4)})
        reads, streams, capture = [], [], []
        original = oaca._local_read

        def read(*args):
            output = original(*args)
            reads.append((args, output))
            return output

        def initial_streams(_, args):
            streams.append((args[0].x, args[1], args[3]))

        with (
            module.blocks[0].register_forward_pre_hook(initial_streams),
            patch.object(oaca, "_local_read", side_effect=read),
        ):
            full = _predict(model, example, mrs_capture=capture)
            center = _predict(model, example, center_only=True)

        self.assertEqual(len(reads), 5)
        read_order = [base.transformer_blocks[i].attn1 for i in (0, 0, 1, 0, 1)]
        self.assertEqual([args[0] for args, _ in reads], read_order)
        self.assertEqual(len(streams), 2)
        torch.testing.assert_close(streams[0], streams[1], rtol=0, atol=0)
        h, r, owner_index = streams[0]
        torch.testing.assert_close(owner_index, torch.arange(16, 48))
        torch.testing.assert_close(r, h.index_select(1, owner_index), rtol=0, atol=0)
        (inputs, u_full), (center_inputs, u_center) = reads[:2]
        attention, q, kh, vh, lengths, memory_kv = inputs
        for shared, reused in zip((q, kh, vh), center_inputs[1:4], strict=True):
            self.assertIs(shared, reused)
        # Offset crop has 6 cells at distance 0/1 and 4 pooled tiles at distance 2.
        # Owner 1 has its center first (0..5), owner 5 last (26..31).
        self.assertEqual(lengths, (16, 16))
        self.assertEqual(center_inputs[4], (6, 6))
        full_slots = (slice(0, 16), slice(16, 32))
        center_slots = (slice(0, 6), slice(26, 32))
        for packed, selected in zip(memory_kv, center_inputs[5], strict=True):
            torch.testing.assert_close(selected, torch.cat([packed[:, s] for s in center_slots], 1), rtol=0, atol=0)
        for actual, slots in ((u_full, full_slots), (u_center, center_slots)):
            expected = _reference_read(q, kh, vh, memory_kv, slots, attention.heads)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)
        torch.testing.assert_close(reads[3][1], u_center, rtol=0, atol=0)
        self.assertEqual(len(capture), 1)
        torch.testing.assert_close(capture[0], (u_full - u_center, owner_index), rtol=0, atol=0)

        def read_h_only(attn, q, k, v, lengths, _memory):
            return original(attn, q, k, v, lengths, None)

        off = _predict(model, example, disable_oaca=True)
        with patch.object(oaca, "_local_read", side_effect=read_h_only):
            r_only = _predict(model, example)
        self.assertFalse(torch.equal(center, off))
        self.assertFalse(torch.equal(center, r_only))
        source.bank.frame(2).add_(10)
        torch.testing.assert_close(_predict(model, example, center_only=True), center, rtol=0, atol=0)
        self.assertFalse(torch.equal(_predict(model, example), full))

    def test_residual_matches_velocity_at_each_valid_generated_owner_token(self):
        model, _, _ = _model(dtype=torch.bfloat16, opened=True)
        # Owner 0 has no refs, 1 has sigma zero, 5 is held, and 9 moves with external refs.
        example = _example(model, (0, 1, 5, 9), (0.5, 0.0, 0.35, 0.8), (True, True, False, True))
        window = example.window
        fm_mask = window.generation_mask.clone()
        fm_mask[:, 16:48] = False
        mem_mask = fm_mask.clone()
        mem_mask[:, :48] = False
        example.target = example.target.masked_fill(~fm_mask[..., None], torch.nan).requires_grad_()
        calls, captures, centers = [], [], []

        def trace(predictor, input_window, text, text_mask, **kwargs):
            self.assertIs(predictor, model)
            self.assertIs(input_window, window)
            self.assertIs(text, example.context)
            self.assertIs(text_mask, example.context_mask)
            self.assertEqual(kwargs["prompt_sigma"], 0.5)
            is_center = kwargs.get("center_only", False)
            calls.append((is_center, torch.is_grad_enabled()))
            velocity = predict_joint(predictor, input_window, text, text_mask, **kwargs)
            if is_center:
                self.assertFalse(velocity.requires_grad)
                velocity = velocity.masked_fill(~mem_mask[..., None], torch.nan)
                centers.append(velocity)
            else:
                captures.extend(kwargs["mrs_capture"])
            return velocity

        with (
            patch.object(validation, "predict_joint", side_effect=trace),
            patch.object(model.mrs_projection, "forward", wraps=model.mrs_projection.forward) as projection,
        ):
            result, velocity = _loss(model, example, 0.1)
        self.assertEqual(calls, [(True, False), (False, True)])
        self.assertEqual(projection.call_count, 1)
        self.assertEqual(len(captures), 1)
        delta, index = captures[0]
        self.assertEqual(delta.shape, (1, 48, 64))
        torch.testing.assert_close(index, torch.arange(16, 64))
        (tokens,) = mem_mask[0].nonzero(as_tuple=True)
        prediction = F.linear(delta[0, tokens - 16], model.mrs_projection.weight)
        residual = (example.target[0, tokens] - centers[0][0, tokens]).detach()
        self.assertEqual(prediction.shape, (10, 8))
        fm = (velocity[fm_mask].float() - example.target[fm_mask].float()).square().mean()
        mrs = (prediction - residual).square().mean()
        torch.testing.assert_close(result.fm, fm)
        torch.testing.assert_close(result.mrs, mrs)
        self.assertEqual(result.mrs.dtype, torch.float32)
        torch.testing.assert_close(result.total, fm + 0.1 * mrs)
        self.assertEqual(result.stats["mrs_valid_tokens"], len(tokens))
        self.assertIsNone(torch.autograd.grad(result.mrs, example.target, allow_unused=True)[0])
        with (
            model.mrs_projection.register_forward_hook(lambda _, args, out: out[..., :1]),
            self.assertRaises(ValueError),
        ):
            _loss(model, example, 0.1)

    def test_mrs_only_gradients_reach_both_local_outputs_before_gate_and_score(self):
        model, base, module = _model()
        example = _example(model, ids=(0, 4, 8))
        groups = {**oaca.parameter_groups(base), "mrs": list(model.mrs_projection.parameters())}
        head = model.mrs_projection
        self.assertIsNone(head.bias)
        self.assertEqual(tuple(head.weight.shape), (8, 64))
        self.assertEqual(head(torch.zeros(1, 7, 64)).count_nonzero(), 0)
        self.assertEqual(
            {id(p) for p in model.parameters() if p.requires_grad},
            {id(p) for name in ("context", "gate", "score", "mrs") for p in groups[name]},
        )
        local_outputs = []
        original = oaca._local_read

        def read(attn, *args):
            value = original(attn, *args)
            if torch.is_grad_enabled() and attn is base.transformer_blocks[0].attn1:
                local_outputs.append(value)
            return value

        snapshots = []
        for checkpointed in (False, True):
            with self.subTest(checkpointed=checkpointed):
                model.zero_grad(set_to_none=True)
                base.set_gradient_checkpointing(checkpointed)
                local_outputs.clear()
                with patch.object(oaca, "_local_read", side_effect=read):
                    result, velocity = _loss(model, example, 0.1)
                    self.assertEqual(len(local_outputs), 2)
                    g_full, g_center = torch.autograd.grad(result.mrs, local_outputs, retain_graph=True)
                    self.assertGreater(g_full.norm(), 0)
                    torch.testing.assert_close(g_full, -g_center, rtol=0, atol=0)
                    result.fm.backward(retain_graph=True)
                    fm_norms = group_gradient_norms(groups)
                    model.zero_grad(set_to_none=True)
                    result.mrs.backward()
                mrs_norms = group_gradient_norms(groups)
                self.assertEqual(fm_norms["mrs"], 0)
                for name in ("gate", "score"):
                    self.assertGreater(fm_norms[name], 0)
                    self.assertTrue(all(p.grad is None for p in groups[name]))
                self.assertGreater(mrs_norms["mrs"], 0)
                self.assertGreater(mrs_norms["context"], 0)
                for key in ("q", "k", "v"):
                    grad = module.blocks[0].context[key].B.weight.grad
                    self.assertTrue(torch.isfinite(grad).all(), key)
                    self.assertGreater(grad.norm(), 0, key)
                self.assertTrue(all(p.grad is None for p in module.blocks[1].parameters()))
                grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
                snapshots.append((velocity.detach(), result.mrs.detach(), g_full, fm_norms, mrs_norms, grads))
        torch.testing.assert_close(*snapshots, rtol=0, atol=0)

    def test_dropout_pairs_shared_slots_and_preserves_the_single_full_forward_rng(self):
        model, base, module = _model(dropout=0.35, opened=True)
        base.set_gradient_checkpointing(True)
        example = _example(model)
        before = torch.get_rng_state()
        baseline = _predict(model, example)
        after = torch.get_rng_state()
        self.assertFalse(torch.equal(before, after))
        torch.set_rng_state(before)
        dropout_masks = {False: [], True: []}
        first_reads = {False: [], True: []}
        original = oaca._local_read

        def read(attn, *args):
            result = original(attn, *args)
            if attn is base.transformer_blocks[0].attn1:
                first_reads[torch.is_grad_enabled()].append((args[:3], args[-1], result))
            return result

        def record_mask(_, args, result):
            dropout_masks[torch.is_grad_enabled()].append((args[0].detach(), result.detach().ne(0)))

        with (
            patch.object(oaca, "_local_read", side_effect=read),
            module.blocks[1].context["q"].dropout.register_forward_hook(record_mask),
            base.transformer_blocks[1].attn1.to_q.lora_dropout["default"].register_forward_hook(record_mask),
        ):
            result, full = _loss(model, example, 0.1)
        torch.testing.assert_close(full, baseline, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), after, rtol=0, atol=0)
        self.assertEqual(len(first_reads[False]), 1)
        self.assertEqual(len(first_reads[True]), 2)
        torch.testing.assert_close(first_reads[False][0], first_reads[True][1], rtol=0, atol=0)
        self.assertEqual(len(dropout_masks[False]), 3)
        for (a, amask), (b, bmask) in zip(dropout_masks[False], dropout_masks[True], strict=True):
            shared = a.ne(0) & b.ne(0)
            self.assertTrue((~amask & shared).any())
            self.assertTrue((amask & shared).any())
            torch.testing.assert_close(amask[shared], bmask[shared])
        result.total.backward()
        torch.testing.assert_close(torch.get_rng_state(), after, rtol=0, atol=0)

    def test_fm_only_and_ineligible_draws_run_one_forward_and_skip_projection(self):
        model, base, _ = _model(opened=True)
        for p in oaca.parameter_groups(base)["cooperative"]:
            p.requires_grad_(True)
        sparse = _example(model)
        held = _example(model, moving=(True, False, False))
        zero_sigma = _example(model, sigmas=(0.7, 0.0, 0.0))
        dense = _example(model, ids=(0, 1, 2))
        no_generation = torch.zeros_like(sparse.window.generation_mask)
        empty = replace(sparse, window=replace(sparse.window, generation_mask=no_generation))
        for name, example, weight, disable in (
            ("weight_zero", sparse, 0.0, False),
            ("D0", dense, 0.1, False),
            ("held", held, 0.1, False),
            ("zero_sigmas", zero_sigma, 0.1, False),
            ("empty", empty, 0.1, False),
            ("ablation", sparse, 0.1, True),
        ):
            with self.subTest(case=name):
                legacy = _predict(model, example, disable_oaca=disable)
                fm = oaca_loss(
                    example.window, legacy, example.target, torch.tensor(example.plan.moving),
                    {"type": "masked_flow_matching"},
                )
                with (
                    patch.object(validation, "predict_joint", wraps=predict_joint) as forwards,
                    patch.object(model.mrs_projection, "forward", side_effect=AssertionError("unused projection")),
                ):
                    result, velocity = _loss(model, example, weight, disable_oaca=disable)
                self.assertEqual(forwards.call_count, 1)
                self.assertFalse(forwards.call_args.kwargs.get("center_only", False))
                self.assertIsNone(forwards.call_args.kwargs.get("mrs_capture"))
                torch.testing.assert_close(legacy, velocity, rtol=0, atol=0)
                torch.testing.assert_close(fm.total, result.total, rtol=0, atol=0)
                self.assertIsNone(result.mrs)
                if name in ("weight_zero", "D0"):
                    params = tuple(p for p in model.parameters() if p.requires_grad)
                    actual = torch.autograd.grad(result.total, params, allow_unused=True)
                    expected = torch.autograd.grad(fm.total, params, allow_unused=True)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_portable_validation_and_training_validation_share_the_same_fm_score(self):
        model, _, _ = _model(opened=True)
        example = _example(model, ids=(0, 4, 8))
        example.info.update(source="long", stride=4, sigmas=example.plan.sigmas, context_active_count=3)
        cfg = {**_config(0.1), "seed": 35, "validation": {"oaca_ablation": False}}
        reports = []
        with (
            patch.object(validation, "cases_for", return_value=[example.plan]),
            patch.object(validation, "read_draw"),
            patch.object(validation, "prepare", side_effect=lambda *a, **k: replace(example, info=dict(example.info))),
        ):
            for with_head in (True, False):
                if not with_head:
                    del model.mrs_projection
                with patch.object(validation, "predict_joint", wraps=predict_joint) as forwards:
                    reports.append(validation.evaluate(model, [object()], cfg))
                self.assertEqual(forwards.call_count, 2 if with_head else 1)
        training, portable = reports
        self.assertEqual(training["score_policy"], "long_context_masked_flow_matching")
        self.assertEqual(training["score"], portable["score"])
        self.assertEqual(training["score"], training["fm"])
        self.assertEqual(portable["score"], portable["loss"])
        self.assertGreater(training["loss"], training["fm"])
        self.assertEqual(training["mrs"]["valid_tokens"], 30)
        self.assertEqual(portable["mrs"]["valid_tokens"], 0)
        self.assertEqual(portable["mrs"]["effective_weight"], 0)
