"""Verify Stage 2 selective gradients at accumulation, global clip and Gloo boundaries."""

import tempfile
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hicod.oaca import parameter_groups
from tests.test_mcd_model import mcd_config, mcd_model, reference_losses
from tests.test_mrs import _example, _predict
from training.stage2 import optimization, runner, validation
from training.stage2.optimization import PHASE_CONTEXT, PHASE_JOINT


def _reference_gradient(model, groups, examples, weight=0.005):
    """Ask autograd for both unrouted derivatives and combine only designated leaves."""
    cooperative = {id(p) for p in groups["cooperative"]}
    named = {name: p for name, p in model.named_parameters() if p.requires_grad}
    sums = {}
    blocked_aux_squared = 0.0
    for ex in examples:
        center = None
        if ex.window.observation_context is not None:
            with torch.no_grad():
                center = _predict(model, ex, center_only=True)
        velocity = _predict(model, ex)
        fm, aux, *_ = reference_losses(ex, velocity, center)
        g_f = torch.autograd.grad(fm, tuple(named.values()), allow_unused=True, retain_graph=aux is not None)
        g_m = (
            (None,) * len(named) if aux is None else torch.autograd.grad(aux, tuple(named.values()), allow_unused=True)
        )
        for (name, p), f, m in zip(named.items(), g_f, g_m, strict=True):
            if m is not None and id(p) in cooperative:
                blocked_aux_squared += m.double().square().sum().item()
                m = None
            if f is not None or m is not None:
                sums[name] = sums.get(name, 0) + (0 if f is None else f) + (0 if m is None else weight * m)
    return sums, blocked_aux_squared


def _reference_clip(sums, count, max_norm):
    means = {name: value / count for name, value in sums.items()}
    norm = torch.stack([value.double().norm() for value in means.values()]).norm().item()
    factor = min(1.0, max_norm / (norm + 1e-6))
    return norm, {name: g * factor for name, g in means.items()}


def _observed_gradients(model):
    return {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}


def _gloo_examples(model):
    torch.manual_seed(1079)
    context = _example(model, ids=(0, 4, 8))
    native = _example(model, ids=(0, 1, 2))
    return context, native


def _gloo_rank(rank, directory):
    torch.set_num_threads(1)
    rendezvous = Path(directory) / "store"
    dist.init_process_group(
        "gloo", init_method=rendezvous.as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=40)
    )
    try:
        model, base, _ = mcd_model()
        groups = parameter_groups(base)
        optimization.configure_phase(groups, PHASE_JOINT)
        ex = _gloo_examples(model)[rank]
        result, _ = validation.predict_loss(model, ex, mcd_config(), profile=False)
        optimization.backward_stage2(result, groups, phase=PHASE_JOINT, mcd_weight=0.005)
        update = optimization.finish_update(
            groups, None, local_count=1, local_loss_sum=result.total.item(), max_norm=0.03, device=model.device
        )
        torch.save((update, _observed_gradients(model)), Path(directory) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


class MCDRoutingTests(unittest.TestCase):
    def test_four_draws_match_independent_selective_gradients_before_and_after_clipping(self):
        for phase in (PHASE_CONTEXT, PHASE_JOINT):
            with self.subTest(phase=phase):
                model, base, _ = mcd_model()
                groups = parameter_groups(base)
                optimization.configure_phase(groups, phase)
                exs = [
                    _example(model, ids=(0, 2, 6), sigmas=(0.087, 0.479, 0.951), moving=(True, draw != 1, draw != 2))
                    for draw in range(4)
                ]
                sums, blocked_aux_squared = _reference_gradient(model, groups, exs)
                if phase == PHASE_JOINT:
                    # A naive total.backward() really would add auxiliary gradients to Cooperative LoRA.
                    self.assertGreater(blocked_aux_squared, 0.0)
                raw = {}

                def at_finish(*args, raw=raw, model=model, **kwargs):
                    raw.update(_observed_gradients(model))
                    return optimization.finish_update(*args, **kwargs)

                cfg = {**mcd_config(), "max_grad_norm": 0.03, "cpu_prefetch": False}
                with (
                    patch.object(runner, "read_draw", side_effect=lambda ex, *_: ex),
                    patch.object(runner, "prepare", side_effect=lambda _m, ex, *args, **kwargs: ex),
                    patch.object(runner, "finish_update", side_effect=at_finish),
                ):
                    update = runner._group(
                        model,
                        groups,
                        cfg,
                        [(ex, ex.plan) for ex in exs],
                        None,
                        None,
                        phase=phase,
                        profile=False,
                    )
                self.assertEqual(update["effective_batch"], 4)
                self.assertEqual(update["skipped_draws"], 0)
                self.assertFalse(update["updated"])  # no optimizer step on these synthetic weights
                torch.testing.assert_close(raw, sums, rtol=1e-4, atol=4e-6)
                norm, clipped = _reference_clip(sums, 4, cfg["max_grad_norm"])
                self.assertGreater(norm, cfg["max_grad_norm"])
                self.assertAlmostEqual(update["grad_norm"], norm, delta=1e-4 * norm)
                torch.testing.assert_close(_observed_gradients(model), clipped, rtol=1e-4, atol=1e-7)

    def test_isolated_mcd_vjp_reaches_oaca_leaves_without_allocating_cooperative_gradients(self):
        model, base, _ = mcd_model()
        groups = parameter_groups(base)
        optimization.configure_phase(groups, PHASE_JOINT)
        ex = _example(model)
        result, _ = validation.predict_loss(model, ex, mcd_config(), profile=False)
        oaca_leaves = [p for role in ("context", "gate", "score") for p in groups[role]]
        expected = torch.autograd.grad(result.mcd, oaca_leaves, retain_graph=True)
        # Substitute a scalar FM leaf so only the production MCD VJP can reach model parameters.
        fm_probe = torch.zeros((), requires_grad=True)
        aux_only = replace(result, fm=fm_probe, total=fm_probe + 0.005 * result.mcd)
        optimization.backward_stage2(aux_only, groups, phase=PHASE_JOINT, mcd_weight=0.005)
        self.assertTrue(all(p.grad is None for p in groups["cooperative"]))
        for p, g in zip(oaca_leaves, expected, strict=True):
            torch.testing.assert_close(p.grad, 0.005 * g, rtol=2e-4, atol=1e-7)

    def test_bf16_dropout_and_checkpoint_replay_preserve_the_routed_gradient(self):
        model, base, _ = mcd_model(dtype=torch.bfloat16, dropout=0.2)
        groups = parameter_groups(base)
        optimization.configure_phase(groups, PHASE_JOINT)
        example = _example(model)
        initial_rng = torch.get_rng_state()
        observed = []
        for checkpointing in (False, True):
            base.set_gradient_checkpointing(checkpointing)
            torch.set_rng_state(initial_rng)
            model.zero_grad(set_to_none=True)
            result, velocity = validation.predict_loss(model, example, mcd_config(), profile=False)
            self.assertEqual(result.fm.dtype, torch.float32)
            self.assertEqual(result.mcd.dtype, torch.float32)
            rng_after_forward = torch.get_rng_state()
            optimization.backward_stage2(result, groups, phase=PHASE_JOINT, mcd_weight=0.005)
            torch.testing.assert_close(torch.get_rng_state(), rng_after_forward, atol=0, rtol=0)
            grads = _observed_gradients(model)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads.values()))
            observed.append((velocity.detach(), result.mcd.detach(), result.fm.detach(), grads))
        torch.testing.assert_close(observed[0], observed[1], rtol=0, atol=0)

    def test_two_gloo_ranks_with_different_memory_eligibility_match_single_global_clip(self):
        model, base, _ = mcd_model()
        groups = parameter_groups(base)
        optimization.configure_phase(groups, PHASE_JOINT)
        examples = _gloo_examples(model)
        self.assertIsNone(examples[1].window.observation_context)
        sums, _ = _reference_gradient(model, groups, examples)
        norm, expected = _reference_clip(sums, 2, 0.03)
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_gloo_rank, args=(directory,), nprocs=2, join=True)
            for rank in range(2):
                update, grads = torch.load(Path(directory) / f"rank{rank}.pt", weights_only=True)
                self.assertEqual(update["effective_batch"], 2)
                self.assertAlmostEqual(update["grad_norm"], norm, delta=1e-4 * norm)
                torch.testing.assert_close(grads, expected, rtol=1e-4, atol=1e-7)
