"""MCD on the native small LTX blocks, including the two physical memory views."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torch import nn

from hicod import oaca
from hicod.context import ContextInput
from hicod.dit import predict_joint
from tests.fixtures import make_model, oaca_config
from tests.test_mrs import _example, _predict
from training.stage2 import validation
from training.stage2.optimization import PHASE_JOINT, configure_phase


def mcd_model(mode="qkv", policy="midpoint", *, opened=True, dtype=torch.float32, dropout=0.0):
    model = make_model(dtype, blocks=2)
    base = model.transformer.get_base_model()
    config = oaca_config(mode, reference_policy=policy)
    config["context_lora"]["dropout"] = dropout
    module = oaca.install_oaca(base, config)
    if dropout:
        for layer in base.modules():
            if hasattr(layer, "lora_dropout") and "default" in layer.lora_dropout:
                layer.lora_dropout["default"] = nn.Dropout(dropout)
    if opened:
        with torch.no_grad():
            for block in module.blocks:
                block.gate.fill_(0.4)
                if mode == "qkv":
                    block.key.weight.normal_(std=0.1)
                for branch in block.context.values():
                    branch.B.weight.normal_(std=0.05)
    return model.train(), base, module


def mcd_config(mode="qkv", policy="midpoint", weight=0.005):
    return {
        "hierarchical": {"prompt_sigma": 0.5},
        "oaca": {"mode": mode, "reference_policy": policy},
        "loss": {
            "type": "masked_flow_matching",
            "mode": "fm_mcd",
            "mcd_weight": weight,
            "mcd_tau": 0.01,
            "mcd_residual_scale": 1.0,
        },
    }


def reference_losses(example, full, center):
    """Reduce by original frame ID, independent of production token indexing."""
    fm_errors = []
    center_errors, full_errors, directions = [], [], []
    for frame, sigma, moving in zip(example.plan.ids, example.plan.sigmas, example.plan.moving, strict=True):
        start, end = example.window.active_ranges[frame]
        mask = example.window.generation_mask[0, start:end]
        if not moving or sigma <= 0 or not mask.any():
            continue
        v = full[0, start:end][mask].float()
        target = example.target[0, start:end][mask].float()
        fm_errors.append((v - target).square().flatten())
        if center is None or not example.window.observation_context.references[frame]:
            continue
        c = center[0, start:end][mask].float().detach()
        d, r = v - c, target.detach() - c
        directions.append(-(d * r).mean() / (d.square().mean() + 0.01**2).sqrt())
        center_errors.append(r.square().mean())
        full_errors.append((v - target).square().mean())
    fm = torch.cat(fm_errors).mean() if fm_errors else full.new_zeros(())
    if not directions:
        return fm, None, None, None
    return fm, torch.stack(directions).mean(), torch.stack(center_errors).mean(), torch.stack(full_errors).mean()


class MCDModelTests(unittest.TestCase):
    def test_center_uses_same_inputs_r_dropout_and_physical_center_without_a_paired_mrs_read(self):
        model, base, module = mcd_model(dropout=0.3)
        base.set_gradient_checkpointing(True)
        example = _example(model, ids=(0, 1, 5))
        # Unequal numbers of generated cells expose an accidental global token mean.
        mask = example.window.generation_mask.clone()
        mask[0, 23:32] = False
        example.window = replace(example.window, generation_mask=mask)
        expected_rng = torch.get_rng_state()
        reference_full = _predict(model, example)
        after = torch.get_rng_state()
        torch.set_rng_state(expected_rng)
        forwards, reads, streams = [], [], []

        def forward(network, window, text, text_mask, **kwargs):
            self.assertIs(network, model)
            self.assertIs(window, example.window)
            self.assertIs(text, example.context)
            self.assertIs(text_mask, example.context_mask)
            self.assertEqual(kwargs["prompt_sigma"], 0.5)
            self.assertFalse(kwargs.get("disable_oaca", False))
            self.assertIsNone(kwargs.get("mrs_capture"))
            value = predict_joint(network, window, text, text_mask, **kwargs)
            forwards.append((kwargs.get("center_only", False), torch.is_grad_enabled(), value))
            return value

        local_read = oaca._local_read

        def read(attn, q, k, v, lengths, kv):
            reads.append((attn, q, k, v, lengths, kv))
            return local_read(attn, q, k, v, lengths, kv)

        def streams_at_entry(_, args):
            state, r, memory, index = args
            streams.append((state.x, r, index, memory.pe, state.positional_embeddings))

        with (
            patch.object(validation, "predict_joint", side_effect=forward),
            patch.object(oaca, "_local_read", side_effect=read),
            module.blocks[0].register_forward_pre_hook(streams_at_entry),
        ):
            result, full = validation.predict_loss(model, example, mcd_config(), profile=False)
        self.assertEqual([(center, grad) for center, grad, _ in forwards], [(True, False), (False, True)])
        self.assertFalse(hasattr(model, "mrs_projection"))
        self.assertIsNone(result.mrs)
        self.assertFalse(forwards[0][2].requires_grad)
        torch.testing.assert_close(streams[0], streams[1], atol=0, rtol=0)
        h, r, index, *_ = streams[0]
        torch.testing.assert_close(index, torch.arange(16, 48))
        torch.testing.assert_close(r, h.index_select(1, index), atol=0, rtol=0)
        self.assertEqual([call[4] for call in reads], [(6, 6), (6, 6), (16, 16), (16, 16)])
        self.assertEqual([read[0] for read in reads], [base.transformer_blocks[i].attn1 for i in (0, 1, 0, 1)])
        center, normal = reads[0], reads[2]
        torch.testing.assert_close(center[1:4], normal[1:4], atol=0, rtol=0)
        for kv_center, kv_full in zip(center[5], normal[5], strict=True):
            own_crops = torch.cat((kv_full[:, :6], kv_full[:, 26:32]), dim=1)
            torch.testing.assert_close(kv_center, own_crops, atol=0, rtol=0)
        torch.testing.assert_close(full, reference_full, atol=0, rtol=0)
        torch.testing.assert_close(torch.get_rng_state(), after, atol=0, rtol=0)
        fm, mcd, ec, ef = reference_losses(example, full, forwards[0][2])
        torch.testing.assert_close(result.fm, fm)
        torch.testing.assert_close(result.mcd, mcd, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(result.total, fm + 0.005 * mcd)
        self.assertAlmostEqual(result.stats["center_fm"], ec.item(), places=5)
        self.assertAlmostEqual(result.stats["full_fm"], ef.item(), places=5)
        result.total.backward()  # Context-only phase with checkpointed blocks.
        torch.testing.assert_close(torch.get_rng_state(), after, atol=0, rtol=0)

    def test_actual_depth_reference_maps_determine_whether_teacher_runs(self):
        for mode, policy in (("qkv", "next_active"), ("v_only", "midpoint")):
            model, _, _ = mcd_model(mode, policy)
            for depth in range(6):
                with self.subTest(mode=mode, policy=policy, depth=depth), torch.no_grad():
                    gap = 2**depth
                    example = _example(model, ids=(0, gap, 2 * gap), policy=policy, active_gap=gap)
                    with patch.object(validation, "predict_joint", wraps=predict_joint) as forwards:
                        result, full = validation.predict_loss(model, example, mcd_config(mode, policy), profile=False)
                    eligible = depth > 0 or policy == "next_active"
                    self.assertEqual(forwards.call_count, 2 if eligible else 1)
                    if not eligible:
                        self.assertIsNone(result.mcd)
                        continue
                    center = _predict(model, example, center_only=True)
                    fm, mcd, ec, ef = reference_losses(example, full, center)
                    torch.testing.assert_close(result.fm, fm)
                    torch.testing.assert_close(result.mcd, mcd, atol=2e-6, rtol=2e-5)
                    self.assertAlmostEqual(result.stats["center_minus_full"], (ec - ef).item(), places=5)
                    self.assertAlmostEqual(
                        result.stats["center_minus_full"],
                        2 * result.stats["correction_residual_dot"] - result.stats["correction_energy"],
                        places=5,
                    )

    def test_weight_zero_and_ineligible_states_are_exact_fm(self):
        for mode, policy in (("v_only", "next_active"), ("qkv", "midpoint")):
            model, base, _ = mcd_model(mode, policy)
            configure_phase(oaca.parameter_groups(base), PHASE_JOINT)
            parameters = tuple(p for p in model.parameters() if p.requires_grad)
            example = _example(model, ids=(0, 3, 6), policy=policy, active_gap=2)
            observed = replace(
                example,
                window=replace(example.window, generation_mask=torch.zeros_like(example.window.generation_mask)),
            )
            kwargs = {"policy": policy, "active_gap": 2}
            a_single_frame = _example(model, (0,), (1.0,), (True,), **kwargs)
            stopped = _example(model, (0, 3, 6), (0.2, 0, 0.7), (False, True, False), **kwargs)
            for name, ex, weight, disable in (
                ("zero_weight", example, 0.0, False),
                ("oaca_off", example, 0.005, True),
                ("no_surround", a_single_frame, 0.005, False),
                ("zero_or_held", stopped, 0.005, False),
                ("no_generated", observed, 0.005, False),
            ):
                with self.subTest(mode=mode, draw=name):
                    cfg = mcd_config(mode, policy, weight)
                    fm_cfg = {**cfg, "loss": {"type": "masked_flow_matching", "mode": "fm"}}
                    fm, baseline = validation.predict_loss(model, ex, fm_cfg, profile=False, disable_oaca=disable)
                    with patch.object(validation, "predict_joint", wraps=predict_joint) as calls:
                        result, velocity = validation.predict_loss(model, ex, cfg, profile=False, disable_oaca=disable)
                    self.assertEqual(calls.call_count, 1)
                    self.assertFalse(calls.call_args.kwargs.get("center_only", False))
                    self.assertIsNone(calls.call_args.kwargs.get("mrs_capture"))
                    self.assertIsNone(result.mcd)
                    torch.testing.assert_close(velocity, baseline, rtol=0, atol=0)
                    torch.testing.assert_close(result.total, fm.total, rtol=0, atol=0)
                    if result.total.requires_grad:
                        actual = torch.autograd.grad(result.total, parameters, allow_unused=True)
                        expected = torch.autograd.grad(fm.total, parameters, allow_unused=True)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_only_generated_moving_unpadded_memory_owners_enter_the_direction(self):
        model, _, _ = mcd_model(policy="next_active")
        ids = (0, 1, 2, 3, 4)
        ex = _example(
            model, ids, (0.0, 0.38, 0.4, 0.0, 0.8), (True, True, False, True, True), policy="next_active", active_gap=1
        )
        context = ex.window.observation_context
        # A padded fifth latent may be on the joint canvas yet has no real observation center.
        bank = replace(context.bank, rgb_frames=32)
        source = ContextInput.from_references(bank, ids, context.references, policy="next_active", active_gap=1)
        ex.window = replace(ex.window, observation_context=source)
        self.assertEqual(source.references[4], ())
        self.assertEqual(source.references[1], (0, 2))
        generation = ex.window.generation_mask[0].reshape(5, -1)
        fm_mask = (generation & torch.tensor([False, True, False, False, True])[:, None]).reshape(1, -1, 1)
        measured = (generation & torch.tensor([False, True, False, False, False])[:, None]).reshape(1, -1, 1)
        ex.target = ex.target.masked_fill(~fm_mask, torch.nan).requires_grad_()
        centers = []

        def poison_unselected(*args, **kwargs):
            vel = predict_joint(*args, **kwargs)
            if kwargs.get("center_only"):
                vel = vel.masked_fill(~measured, torch.nan)
                centers.append(vel)
            return vel

        with patch.object(validation, "predict_joint", side_effect=poison_unselected):
            result, full = validation.predict_loss(model, ex, mcd_config(policy="next_active"), profile=False)
        fm, mcd, ec, ef = reference_losses(ex, full, centers[0])
        self.assertEqual(result.stats["valid_memory_actives"], 1)
        self.assertEqual(result.stats["valid_memory_tokens"], measured.sum().item())
        self.assertEqual(result.stats["valid_tokens"], fm_mask.sum().item())
        torch.testing.assert_close(result.fm, fm)
        torch.testing.assert_close(result.mcd, mcd)
        self.assertAlmostEqual(result.stats["center_minus_full"], (ec - ef).item(), places=5)
        self.assertIsNone(torch.autograd.grad(result.mcd, ex.target, allow_unused=True)[0])

    def test_portable_validation_keeps_full_long_context_fm_as_the_selection_score(self):
        model, _, _ = mcd_model()
        context = _example(model)
        native = _example(model, ids=(0, 1, 2))
        for ex in (context, native):
            ex.info.update(source="long", stride=2, sigmas=ex.plan.sigmas)
        cfg = {**mcd_config(), "seed": 35, "validation": {"oaca_ablation": False}}
        with (
            patch.object(validation, "cases_for", side_effect=lambda ex, *_, **k: [ex.plan]),
            patch.object(validation, "read_draw", side_effect=lambda ex, *_, **k: ex),
            patch.object(validation, "prepare", side_effect=lambda model, ex, *_, **k: replace(ex, info=dict(ex.info))),
            patch.object(validation, "predict_joint", wraps=predict_joint) as forwards,
        ):
            report = validation.evaluate(model, [context, native], cfg)
        self.assertEqual(forwards.call_count, 3)
        self.assertEqual(report["paired_samples"], 1)
        paired = report["samples"][0]["losses"]
        self.assertEqual(report["score_policy"], "long_context_masked_flow_matching")
        self.assertEqual(report["score"], paired["loss_fm"])
        self.assertNotEqual(report["score"], paired["loss_total"])
        self.assertEqual(report["center_fm"], paired["center_fm"])
        self.assertEqual(report["full_fm"], paired["full_fm"])
        self.assertIsNone(report["samples"][1]["losses"]["full_fm"])

    def test_native_init_zero_gradients_remain_connected_and_open_gate_exposes_local_memory(self):
        for mode in ("qkv", "v_only"):
            for opened in (False, True):
                with self.subTest(mode=mode, opened=opened):
                    model, _, module = mcd_model(mode, "next_active", opened=opened)
                    example = _example(model, ids=(0, 1, 2), policy="next_active", active_gap=1)
                    result, _ = validation.predict_loss(model, example, mcd_config(mode, "next_active"), profile=False)
                    self.assertTrue(torch.isfinite(result.mcd))
                    if not opened:
                        self.assertEqual(result.mcd.item(), 0.0)
                    for block in module.blocks:
                        probes = {name: block.context[name].B.weight for name in ("q", "k", "v")}
                        probes["gate"] = block.gate
                        if mode == "qkv":
                            probes.update(query=block.query.weight, key=block.key.weight)
                        grads = torch.autograd.grad(result.mcd, tuple(probes.values()), retain_graph=True)
                        for name, grad in zip(probes, grads, strict=True):
                            self.assertTrue(torch.isfinite(grad).all(), name)
                            if opened or name in ("gate", "key"):
                                self.assertGreater(grad.norm().item(), 0, name)
                            else:
                                self.assertEqual(grad.norm().item(), 0, name)
