"""Stage 2 phase, sparse-gradient and distributed update contracts."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from training.stage2.optimization import (
    PHASE_CONTEXT,
    PHASE_JOINT,
    build_optimizer,
    configure_phase,
    finish_update,
    phase_for_update,
)
from training.stage2.runner import _group, _training_session, _validation_value


def _groups():
    return {
        "cooperative": [torch.nn.Parameter(torch.tensor([1.0]))],
        "context": [torch.nn.Parameter(torch.tensor([2.0]))],
        "gate": [torch.nn.Parameter(torch.tensor([0.0]))],
    }


def _config():
    return {
        "learning_rate": 0.1,
        "final_learning_rate": 0.01,
        "value_gate_learning_rate": 0.2,
        "cooperative_lora": {"lr_scale": 0.1},
        "weight_decay": 0.5,
    }


def _distributed_update(rank: int, path: str, queue) -> None:
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        groups = _groups()
        groups["mrs"] = [torch.nn.Parameter(torch.ones(1, 1))]
        configure_phase(groups, PHASE_JOINT)
        optimizer, _ = build_optimizer(groups, _config(), total_updates=2)
        optimizer.zero_grad(set_to_none=True)
        if rank == 0:
            (groups["cooperative"][0].sum() * groups["mrs"][0].sum()).backward()
        result = finish_update(
            groups,
            optimizer,
            local_loss_sum=1.0 if rank == 0 else 0.0,
            local_count=1 if rank == 0 else 0,
            max_norm=10.0,
            device=torch.device("cpu"),
        )
        trained_head = groups["mrs"][0].item()
        optimizer.zero_grad(set_to_none=True)
        if rank == 1:
            groups["cooperative"][0].sum().backward()
        finish_update(
            groups,
            optimizer,
            local_loss_sum=groups["cooperative"][0].item() if rank == 1 else 0.0,
            local_count=int(rank == 1),
            max_norm=10.0,
            device=torch.device("cpu"),
        )
        root = Path(path).parent
        output = root / "outputs" / "stage2"
        with (
            patch(
                "training.runtime.project_path",
                side_effect=lambda value: root / Path(value),
            ),
            _training_session({"device": "cpu", "resume": None}, output, writable=True),
        ):
            claimed = (output / ".stage2.lock").is_file()
        queue.put(
            (
                rank,
                groups["cooperative"][0].item(),
                result["effective_batch"],
                result["loss"],
                claimed,
                {
                    "after_mrs": trained_head,
                    "after_native": groups["mrs"][0].item(),
                    "adam_step": optimizer.state[groups["mrs"][0]]["step"].item(),
                },
            )
        )
    finally:
        dist.destroy_process_group()


class Stage2OptimizerTests(unittest.TestCase):
    def test_phase_counts_only_successful_updates(self):
        self.assertEqual(phase_for_update(0, 2), PHASE_CONTEXT)
        self.assertEqual(phase_for_update(1, 2), PHASE_CONTEXT)
        self.assertEqual(phase_for_update(2, 2), PHASE_JOINT)
        self.assertEqual(phase_for_update(0, 0), PHASE_JOINT)

    def test_missing_long_context_score_does_not_create_a_best(self):
        self.assertIsNone(_validation_value({"score": None}))
        self.assertEqual(_validation_value({"score": 0.125}), 0.125)
        with self.assertRaises(FloatingPointError):
            _validation_value({"score": float("nan")})

    def test_group_learning_rates_and_gate_decay(self):
        optimizer, scheduler = build_optimizer(_groups(), _config(), total_updates=10)
        groups = {group["name"]: group for group in optimizer.param_groups}
        self.assertEqual(set(groups), {"cooperative", "context", "gate"})
        self.assertAlmostEqual(groups["cooperative"]["lr"], 0.01)
        self.assertAlmostEqual(groups["context"]["lr"], 0.1)
        self.assertAlmostEqual(groups["gate"]["lr"], 0.2)
        self.assertEqual(groups["gate"]["weight_decay"], 0)
        optimizer.zero_grad(set_to_none=True)
        optimizer.step()
        scheduler.step()
        self.assertLess(groups["context"]["lr"], 0.1)

    def test_warmup_freezes_cooperative_then_joint_updates_it(self):
        groups = _groups()
        optimizer, _ = build_optimizer(groups, _config(), total_updates=3)
        configure_phase(groups, PHASE_CONTEXT)
        before = groups["cooperative"][0].detach().clone()
        loss = groups["context"][0].square().sum() + (groups["gate"][0] - 1).square().sum()
        loss.backward()
        result = finish_update(
            groups,
            optimizer,
            local_loss_sum=loss.item(),
            local_count=1,
            max_norm=10,
            device=torch.device("cpu"),
        )
        self.assertTrue(result["updated"])
        torch.testing.assert_close(groups["cooperative"][0], before, rtol=0, atol=0)
        self.assertNotIn(groups["cooperative"][0], optimizer.state)

        optimizer.zero_grad(set_to_none=True)
        configure_phase(groups, PHASE_JOINT)
        groups["cooperative"][0].square().sum().backward()
        finish_update(
            groups,
            optimizer,
            local_loss_sum=1,
            local_count=1,
            max_norm=10,
            device=torch.device("cpu"),
        )
        self.assertFalse(torch.equal(groups["cooperative"][0], before))

    def test_native_only_joint_update_does_not_decay_context(self):
        groups = _groups()
        optimizer, _ = build_optimizer(groups, _config(), total_updates=2)
        configure_phase(groups, PHASE_JOINT)
        context = groups["context"][0].detach().clone()
        groups["cooperative"][0].square().sum().backward()
        finish_update(
            groups,
            optimizer,
            local_loss_sum=1,
            local_count=1,
            max_norm=10,
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(groups["context"][0], context, rtol=0, atol=0)
        self.assertNotIn(groups["context"][0], optimizer.state)

    def test_all_skipped_preserves_optimizer_and_parameters(self):
        groups = _groups()
        optimizer, scheduler = build_optimizer(groups, _config(), total_updates=2)
        configure_phase(groups, PHASE_CONTEXT)
        before = {name: [value.detach().clone() for value in values] for name, values in groups.items()}
        result = finish_update(
            groups,
            optimizer,
            local_loss_sum=0,
            local_count=0,
            max_norm=10,
            device=torch.device("cpu"),
        )
        self.assertFalse(result["updated"])
        self.assertEqual(scheduler.last_epoch, 0)
        self.assertFalse(optimizer.state)
        for name, values in groups.items():
            for actual, expected in zip(values, before[name], strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_runner_uses_context_draws_in_warmup_and_native_draws_in_joint(self):
        groups = _groups()
        optimizer, _ = build_optimizer(groups, _config(), total_updates=3)
        plans = [
            (None, SimpleNamespace(seed="a", sample_key="a", context=True)),
            (None, SimpleNamespace(seed="b", sample_key="b", context=False)),
        ]

        def prediction(_model, example, _cfg, **_kwargs):
            cooperative = groups["cooperative"][0].square().sum()
            context = groups["context"][0].square().sum()
            total = cooperative + (context if example.context else 0)
            has_supervision = True
            result = SimpleNamespace(
                total=total,
                trainable=has_supervision and total.requires_grad,
                has_supervision=has_supervision,
                has_context=example.context,
            )
            return result, torch.zeros(1)

        @contextmanager
        def metrics(*_args, **_kwargs):
            yield {}

        cfg = {"cpu_prefetch": False, "max_grad_norm": 10, "loss": {"type": "masked_flow_matching"}}
        model = SimpleNamespace(device=torch.device("cpu"))
        with (
            patch(
                "training.stage2.runner.read_draw",
                side_effect=lambda _sample, _cfg, plan, _seed: plan,
            ),
            patch(
                "training.stage2.runner.prepare",
                side_effect=lambda _model, decoded, *_args, **_kwargs: SimpleNamespace(
                    context=decoded.context, info={}
                ),
            ),
            patch("training.stage2.runner.predict_loss", side_effect=prediction),
            patch("training.metrics.update_metrics", side_effect=metrics),
        ):
            warmup = _group(
                model,
                groups,
                cfg,
                plans,
                None,
                optimizer,
                phase=PHASE_CONTEXT,
                profile=False,
            )
            self.assertEqual(warmup["effective_batch"], 1)
            self.assertEqual(warmup["skipped_draws"], 1)
            optimizer.zero_grad(set_to_none=True)
            joint = _group(
                model,
                groups,
                cfg,
                plans[1:],
                None,
                optimizer,
                phase=PHASE_JOINT,
                profile=False,
            )
            self.assertEqual(joint["effective_batch"], 1)
            self.assertEqual(joint["skipped_draws"], 0)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo unavailable")
    def test_one_rank_may_have_no_valid_draw(self):
        context = mp.get_context("spawn")
        queue = context.SimpleQueue()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "rendezvous")
            processes = [context.Process(target=_distributed_update, args=(rank, path, queue)) for rank in range(2)]
            for process in processes:
                process.start()
            for process in processes:
                process.join(30)
                self.assertEqual(process.exitcode, 0)
            rows = sorted(queue.get() for _ in processes)
        self.assertEqual([row[2] for row in rows], [1, 1])
        self.assertEqual([row[3] for row in rows], [1.0, 1.0])
        self.assertEqual([row[4] for row in rows], [True, True])
        self.assertAlmostEqual(rows[0][1], rows[1][1], places=7)
        self.assertEqual(rows[0][5], rows[1][5])
        head = rows[0][5]
        self.assertLess(head["after_mrs"], 1.0)
        self.assertEqual(head["after_mrs"], head["after_native"])
        self.assertEqual(head["adam_step"], 1)


if __name__ == "__main__":
    unittest.main()
