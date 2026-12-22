"""Inference-aligned Stage 2 sampling and the single FM objective."""

import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import torch
import yaml

from hicod.context import build_context
from hicod.memory import ObservationMemoryBank
from hicod.schedule import (
    active_ids,
    initial_depth,
    joint_timeline_point,
    window_ranges,
)
from training.index import Sample
from training.stage2 import active
from training.stage2.active import Example
from training.stage2.objective import oaca_loss, validate_oaca_loss
from training.stage2.sampling import (
    SamplerConfig,
    Stage2Plan,
    epoch_plans,
    plan_sample,
    simulate,
)
from training.stage2.validation import _metrics, validation_spec


def config(mode="scheduled"):
    return SamplerConfig.from_dict(
        {
            "active_count": 16,
            "long_repeats": 4,
            "joint_d0_fraction": 0.10,
            "schedule": {
                "initial_step_probability": 0.0,
                "depth_remap_probability": 0.0,
                "mode_probabilities": {
                    "scheduled": float(mode == "scheduled"),
                    "uniform": float(mode == "uniform"),
                    "independent": float(mode == "independent"),
                },
            },
        },
        {
            "max_active_frames": 16,
            "window_size": 16,
            "window_overlap": 4,
            "insertion_interval": 8,
            "denoising_steps": 30,
            "noise_schedule": "linear",
            "blending": "linear_velocity",
            "prompt_sigma": 0.5,
            "schedule_version": "v2",
        },
    )


class SamplingTest(unittest.TestCase):
    def test_policy_keeps_order_clock_and_d0_quota_when_depth_remaps(self):
        samples = [(f"long/{i}", 257 + i, "long") for i in range(14)]
        original = replace(config(), depth_remap_probability=1.0)
        policies = (original, replace(original, reference_policy="next_active"))
        plans = [
            epoch_plans(samples, cfg, seed=91, epoch=1, accum=4, warmup_updates=5, coverage={}) for cfg in policies
        ]
        midpoint, expanded = plans
        self.assertGreater(sum(p.layout_depth != p.timeline_depth for p in expanded), 0)
        self.assertGreater(sum(p.layout_depth == 0 for p in expanded), 0)
        for old, new in zip(midpoint, expanded, strict=True):
            self.assertEqual(old, replace(new, reference_policy="midpoint"))
            self.assertTrue(new.has_context)
            for owner, refs in new.references.items():
                ids = tuple(range(max(0, owner - new.stride), min(new.total - 1, owner + new.stride) + 1))
                self.assertEqual(refs, tuple(i for i in ids if i != owner))

    def test_decode_requests_real_observed_crop_union_for_sparse_train_and_validation_owners(self):
        cfg = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        cfg["hierarchical"] = config().hierarchy.oaca_settings()
        sampler = SamplerConfig.from_run(cfg)
        sample = Mock(spec=Sample, subset="longvideos", id="x", source="synthetic", video=Path("synthetic.mp4"))
        plan = plan_sample("longvideos/x", 65, "long", sampler, seed=17, epoch=1, native=True)
        # Drop every second H and keep the same scheduled noise for each retained owner.
        per_owner = ("ids", "sigmas", "next_sigmas", "moving", "new")
        keep = slice(plan.moving.index(True) % 2, None, 2)
        sparse = replace(plan, **{name: getattr(plan, name)[keep] for name in per_owner})
        self.assertEqual(sparse.stride, 1)
        frames = 514
        gt = torch.arange(66, dtype=torch.float32).reshape(1, 66, 1, 1)  # includes a padded cache slot

        def read(_path, metadata, _requested, _count, *, fixed_length):
            self.assertFalse(fixed_length)
            metadata.update(frames=frames, rgb_ranges=[])
            return []

        expected = {
            owner: tuple(i for i in (owner - 1, owner + 1) if 0 <= i < sparse.total) for owner in sparse.ids
        }
        requested = tuple(sorted(set(sparse.ids).union(*expected.values())))
        for validation in (False, True):
            with (
                self.subTest(validation=validation),
                patch.object(active, "read_ground_truth", return_value=(gt, frames, 65)),
                patch.object(active, "read_active_crops", side_effect=read) as crops,
                patch.object(active, "read_text_features", return_value={}),
            ):
                decoded = active.read_draw(sample, cfg, sparse, 17, validation=validation)
                self.assertEqual(decoded.references, expected)
                self.assertEqual(decoded.requested_ids, requested)
                self.assertEqual(crops.call_args.args[2:], (requested, 66))
                self.assertEqual(decoded.gt.flatten().tolist(), list(sparse.ids))

    def test_long_only_repeats_cover_both_span_policies_and_exact_joint_quota(self):
        samples = [(f"long/{i}", 189 + i, "long") for i in range(40)] + [("short/ignored", 16, "short")]
        for repeats in (3, 4, 5):
            cfg = replace(config(), long_repeats=repeats)
            plans = epoch_plans(samples, cfg, coverage={}, seed=91, epoch=0, accum=4, warmup_updates=5)
            self.assertEqual(
                plans, epoch_plans(samples[::-1], cfg, coverage={}, seed=91, epoch=0, accum=4, warmup_updates=5)
            )
            self.assertEqual(len(plans), 40 * repeats)
            self.assertEqual(len({p.seed for p in plans}), len(plans))
            self.assertEqual(len({(p.sample_key, p.repeat) for p in plans}), len(plans))
            self.assertEqual(Counter(p.span_policy for p in plans)["uniform"], 40 * (repeats // 2))
            self.assertTrue(all(p.has_context for p in plans[:20]))
            self.assertEqual(sum(not p.has_context for p in plans[20:]), (len(plans) - 20) // 10)
            for p in plans:
                self.assertEqual(p.source, "long")
                self.assertTrue(17 <= p.timeline_total <= p.total)
                if p.span_policy == "long_range":
                    self.assertGreaterEqual(p.timeline_total, 0.75 * p.total)
                    self.assertEqual(p.timeline_first_depth, initial_depth(p.total, 16))
                self.assertEqual(p.layout_depth == 0, not p.has_context)

    def test_warmup_across_partial_epoch_and_ineligible_originals(self):
        cfg = replace(config(), long_repeats=3, joint_d0_fraction=1.0)
        samples = [(f"long/{i}", 69, "long") for i in range(3)]
        coverage: dict[str, int] = {}
        first = epoch_plans(samples, cfg, coverage=coverage, epoch=0, seed=3, accum=4, warmup_updates=4)
        second = epoch_plans(samples, cfg, coverage=coverage, epoch=1, seed=3, accum=4, warmup_updates=4)
        self.assertTrue(all(p.has_context for p in first))
        self.assertEqual([p.has_context for p in second], [True] * 4 + [False] * 5)
        for bad in ([("short", 16, "short")], [("long", 16, "long")], samples * 2):
            with self.assertRaises(ValueError):
                epoch_plans(bad, cfg, coverage={}, epoch=0, seed=3, accum=4, warmup_updates=4)

    def test_start_uses_least_seen_moving_targets_without_changing_span(self):
        cfg = config()
        coverage: dict[str, int] = {}
        inspected: set[int] = set()
        for epoch in range(3):
            plans = epoch_plans(
                [("long/x", 360, "long")], cfg, seed=123, epoch=epoch, accum=4, warmup_updates=100, coverage=coverage
            )
            for p in plans:
                offsets = [i - p.timeline_start for i, moving in zip(p.ids, p.moving, strict=True) if moving]
                overlaps = [sum(start + i in inspected for i in offsets) for start in range(361 - p.timeline_total)]
                self.assertEqual(overlaps[p.timeline_start], min(overlaps))
                inspected.update(p.timeline_start + i for i in offsets)
            self.assertEqual(coverage["long/x"].bit_count(), len(inspected))
        self.assertGreater(len(inspected), 100)

    def test_remap_keeps_exact_clock_and_recomputes_memory_from_physical_ids(self):
        cfg = replace(config(), depth_remap_probability=1.0)
        bank = ObservationMemoryBank(torch.randn(8, 361, 2, 2), 2881, 24, (3, 4), (0, 1, 2, 3))
        changes = 0
        for seed in range(80):
            p = plan_sample("long/x", 361, "long", cfg, seed=seed, epoch=1)
            if p.layout_depth == p.timeline_depth:
                continue
            changes += 1
            self.assertGreater(min(p.timeline_depth, p.layout_depth, p.timeline_step), 0)
            point = joint_timeline_point(
                p.timeline_total, p.timeline_step, max_active=16, schedule=cfg.hierarchy.schedule()
            )
            section = slice(p.timeline_window_start, p.timeline_window_start + len(p.ids))
            self.assertEqual(point.depth, p.timeline_depth)
            self.assertEqual(p.sigmas, point.sigmas[section])
            self.assertEqual(p.next_sigmas, point.next_sigmas[section])
            self.assertEqual(p.moving, point.moving[section])
            self.assertEqual(p.new, tuple(b == point.step for b in point.birth_steps[section]))
            self.assertEqual(
                p.global_ids, tuple(p.timeline_start + i for i in active_ids(p.timeline_total, p.layout_depth))
            )
            self.assertIn(p.ids, [p.global_ids[a:b] for a, b in window_ranges(len(p.global_ids), 16, 4)])
            ctx = build_context(bank, p.global_ids, p.ids)
            assert ctx is not None
            for row in ctx.rows:
                self.assertTrue(all(abs(i - row.owner) <= p.stride // 2 for i in row.references))
                self.assertFalse(set(row.references).intersection(p.global_ids))
                self.assertTrue(all(gap in (None, p.stride) for gap in (row.left_gap, row.right_gap)))
        self.assertGreater(changes, 10)

    def test_initial_step_is_pure_noise_with_real_context_and_no_remap(self):
        cfg = replace(config(), initial_step_probability=1.0, depth_remap_probability=1.0)
        for seed in range(20):
            p = plan_sample("long/x", 360, "long", cfg, seed=seed, epoch=0)
            self.assertEqual(p.timeline_step, 0)
            self.assertEqual(p.layout_depth, p.timeline_first_depth)
            self.assertEqual(set(p.sigmas), {1.0})
            self.assertEqual(set(p.next_sigmas), {29 / 30})
            self.assertTrue(p.has_context and all(p.moving) and all(p.new))
            native = plan_sample("long/x", 360, "long", cfg, seed=seed, epoch=0, native=True)
            self.assertEqual(native.timeline_depth, 0)
            self.assertFalse(native.has_context)
            val = plan_sample("long/x", 360, "long", cfg, seed=seed, epoch=-1)
            self.assertEqual(val.timeline_depth, val.layout_depth)
            self.assertEqual(val, plan_sample("long/x", 360, "long", config(), seed=seed, epoch=-1))

    def test_fixed_validation_ignores_training_only_sampling_controls(self):
        cfg = yaml.safe_load(Path("configs/stage2.yaml").read_text())
        cfg["hierarchical"] = config().hierarchy.oaca_settings()
        baseline = validation_spec(cfg, [])
        cfg["sampling"].update(long_repeats=5, joint_d0_fraction=0.0)
        cfg["sampling"]["schedule"].update(initial_step_probability=0.5, depth_remap_probability=0.0)
        self.assertEqual(validation_spec(cfg, []), baseline)
        cfg["sampling"]["schedule"]["mode_probabilities"].update(scheduled=0.6, uniform=0.3)
        self.assertNotEqual(validation_spec(cfg, []), baseline)

    def test_shipped_policy_and_probabilities(self):
        raw = yaml.safe_load(Path("configs/stage2.yaml").read_text())["sampling"]
        hierarchy = config().hierarchy
        cfg = SamplerConfig.from_dict(raw, hierarchy)
        self.assertEqual((cfg.long_repeats, cfg.joint_d0_fraction), (4, 0.10))
        self.assertEqual(cfg.mode_probabilities, {"scheduled": 0.8, "uniform": 0.1, "independent": 0.1})
        self.assertEqual((cfg.initial_step_probability, cfg.depth_remap_probability), (0.1, 0.1))
        for override in (
            {"long_repeats": 2},
            {"long_repeats": True},
            {"joint_d0_fraction": -0.1},
            {"schedule": {**raw["schedule"], "initial_step_probability": float("nan")}},
            {"schedule": {**raw["schedule"], "depth_remap_probability": 1.1}},
        ):
            with self.assertRaises(ValueError):
                SamplerConfig.from_dict({**raw, **override}, hierarchy)

    def test_real_timeline_replay_and_deep_variable_layout(self):
        seen: dict[int, Stage2Plan] = {}
        for seed in range(300):
            plan = plan_sample("long/x", 361, "long", config(), seed=seed, epoch=0)
            seen.setdefault(plan.timeline_depth, plan)
        self.assertIn(5, seen)
        coarse = seen[5]
        self.assertEqual(
            coarse.global_ids,
            tuple(
                range(
                    coarse.timeline_start,
                    coarse.timeline_start + coarse.timeline_total,
                    32,
                )
            ),
        )
        self.assertEqual(coarse.ids, coarse.global_ids)
        self.assertLessEqual(len(coarse.ids), 16)
        self.assertEqual(coarse.stride, 32)
        self.assertTrue(coarse.has_context)
        self.assertEqual(
            plan_sample("long/x", 361, "long", config(), seed=1729, epoch=3),
            plan_sample("long/x", 361, "long", config(), seed=1729, epoch=3),
        )

    def test_noise_modes_keep_timeline_layout(self):
        plans = [
            plan_sample("long/y", 189, "long", config(mode), seed=1729, epoch=2)
            for mode in ("scheduled", "uniform", "independent")
        ]
        self.assertEqual(
            len({(p.global_ids, p.ids, p.timeline_depth, p.timeline_step) for p in plans}),
            1,
        )
        self.assertEqual(len(set(plans[1].sigmas) - {0.0}), 1)
        self.assertGreater(len(set(plans[2].sigmas) - {0.0}), 1)

    def test_finished_actives_stay_at_zero_across_all_noise_modes(self):
        configs = [config(mode) for mode in ("scheduled", "uniform", "independent")]
        seen_ages = set()
        for seed in range(80):
            plans = [
                plan_sample("long/y", 481, "long", cfg, seed=seed, epoch=2, native=seed % 2 == 0) for cfg in configs
            ]
            scheduled = plans[0]
            self.assertIn(scheduled.phase, ("insertion", "joint"))
            for i, frame in enumerate(scheduled.ids):
                local = frame - scheduled.timeline_start
                depth = scheduled.timeline_first_depth
                while local % (1 << depth):
                    depth -= 1
                age = scheduled.timeline_step - 8 * (scheduled.timeline_first_depth - depth)
                seen_ages.add(age)
                self.assertEqual(scheduled.sigmas[i], max(30 - age, 0) / 30)
                self.assertEqual(scheduled.next_sigmas[i], max(29 - age, 0) / 30)
                for plan in plans:
                    self.assertEqual(plan.moving[i], age < 30)
                    if age >= 30:
                        self.assertEqual((plan.sigmas[i], plan.next_sigmas[i]), (0.0, 0.0))
                    else:
                        self.assertAlmostEqual(plan.sigmas[i] - plan.next_sigmas[i], 1 / 30)
        self.assertTrue({24, 25, 29, 30, 31} <= seen_ages)

    def test_simulation_reports_training_coverage(self):
        report = simulate(config(), 120, seed=1729)
        self.assertEqual(report["count"], 120)
        self.assertEqual(report["joint_d0"], 12)
        self.assertEqual(report["reference_available"], 108)
        self.assertEqual(report["skip_reasons"], {})
        warm = simulate(config(), 100, seed=1729, accum=4, warmup_updates=100)
        self.assertEqual((warm["warmup_draws"], warm["reference_available"], warm["joint_d0"]), (100, 100, 0))
        self.assertEqual(report["coverage_depths"], [0, 1, 2, 3, 4, 5])
        self.assertEqual(report["coverage_examples"]["5"]["gap"], 32)
        self.assertGreater(report["reference_available"], 0)
        self.assertGreater(report["completed"], 0)
        self.assertTrue(report["memory_tokens"])

    def test_validation_only_scores_unfinished_frames(self):
        example = SimpleNamespace(
            window=SimpleNamespace(generation_mask=torch.tensor([[True, False, True, False]])),
            target=torch.zeros(1, 4, 1),
            plan=SimpleNamespace(ids=(0, 1), new=(False, False), moving=(False, True)),
        )
        velocity = torch.tensor([[[100.0], [0.0], [2.0], [100.0]]])
        stats = _metrics(cast(Example, example), velocity)
        self.assertEqual(stats["frame_fm"], [None, 4.0])
        self.assertEqual(stats["completed_frames"], 1)
        self.assertIsNone(stats["completed_fm"])
        self.assertEqual(stats["existing_fm"], 4.0)
        self.assertEqual(stats["moving_fm"], 4.0)

    def test_single_masked_flow_matching_reference(self):
        generated = torch.tensor([[True, False, True, True, True, True]])
        context = SimpleNamespace(valid_count=1)
        window = SimpleNamespace(
            active_ranges={4: (0, 2), 8: (2, 4), 12: (4, 6)},
            active_count=6,
            sigmas=torch.tensor([0.5, 0.0, 1.0]),
            generation_mask=generated,
            tokens=torch.zeros(1, 6, 2),
            observation_context=context,
        )
        velocity = torch.tensor(
            [
                [
                    [1.0, 3.0],
                    [float("nan"), float("nan")],
                    [2.0, 4.0],
                    [5.0, 1.0],
                    [float("nan"), float("nan")],
                    [float("nan"), float("nan")],
                ]
            ],
            requires_grad=True,
        )
        target = torch.zeros_like(velocity)
        result = oaca_loss(
            window,
            velocity,
            target,
            torch.tensor([True, True, False]),
            {"type": "masked_flow_matching"},
        )
        # Only token 0 is generated, moving and sigma-positive.
        expected = torch.tensor((1**2 + 3**2) / 2)
        torch.testing.assert_close(result.total, expected)
        self.assertTrue(result.has_supervision and result.has_context and result.trainable)
        result.total.backward()
        self.assertEqual(velocity.grad[0, 1].count_nonzero(), 0)
        self.assertEqual(velocity.grad[0, 4:].count_nonzero(), 0)

    def test_empty_supervision_is_graph_zero(self):
        window = SimpleNamespace(
            active_ranges={0: (0, 1)},
            active_count=1,
            sigmas=torch.zeros(1),
            generation_mask=torch.ones(1, 1, dtype=torch.bool),
            tokens=torch.zeros(1, 1, 1),
            observation_context=SimpleNamespace(valid_count=1),
        )
        velocity = torch.ones(1, 1, 1, requires_grad=True)
        result = oaca_loss(
            window,
            velocity,
            torch.zeros_like(velocity),
            torch.tensor([True]),
            {"type": "masked_flow_matching"},
        )
        self.assertFalse(result.has_supervision)
        self.assertEqual(result.total, 0)
        self.assertFalse(result.total.requires_grad)
        with self.assertRaises(ValueError):
            validate_oaca_loss({"boundary_extra": 0.25})


if __name__ == "__main__":
    unittest.main()
