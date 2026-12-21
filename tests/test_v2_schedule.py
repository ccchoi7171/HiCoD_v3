"""CPU contracts for the V2 equal-cycle schedule and training-state sampler."""

from __future__ import annotations

import random
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hicod.memory import ObservationMemoryBank
from hicod.schedule import (
    TrainingScheduleConfig,
    V2Schedule,
    initial_depth,
    sample_training_state,
    v2_timeline_point,
)
from inference import hierarchical
from inference.hierarchical import JointConfig
from training.stage2.sampling import SamplerConfig, plan_sample

SETTINGS = {
    "cycle_steps": 30,
    "insertion_intervals": [3, 6, 8, 9, 12, 15, 18, 21, 24, 27, 30],
    "waiting_steps": [12, 15, 18, 21, 24, 27, 30],
    "mode_probabilities": {"scheduled": 0.5, "uniform": 0.3, "independent": 0.2},
}


class V2ScheduleTest(unittest.TestCase):
    def test_each_latent_receives_exactly_thirty_updates(self) -> None:
        for interval, waiting in ((0, 30), (8, 24), (30, 12), (30, 30)):
            schedule = V2Schedule(30, interval, waiting)
            first = 4
            for frame in range(33):
                birth = schedule.birth_step(frame, first)
                updates = sum(schedule.moving(step, birth, first) for step in range(birth, schedule.end_step(first)))
                self.assertEqual(updates, 30)
                self.assertEqual(schedule.sigma(birth, birth, first), 1.0)
                self.assertEqual(schedule.sigma(schedule.end_step(first), birth, first), 0.0)

    def test_waiting_is_exact_and_noop_gaps_are_visible(self) -> None:
        schedule = V2Schedule(30, 30, 12)
        first = 2
        birth = 0
        self.assertEqual(schedule.sigma_units(12, birth, first), 18)
        self.assertFalse(schedule.moving(12, birth, first))
        self.assertFalse(schedule.moving(29, birth, first))
        self.assertTrue(schedule.moving(schedule.final_start(first), birth, first))

    def test_zero_interval_activates_every_frame_at_once(self) -> None:
        schedule = V2Schedule(30, 0, 24)
        for step in range(30):
            point = v2_timeline_point(481, step, max_active=16, schedule=schedule)
            self.assertEqual(point.depth, 0)
            self.assertEqual(len(point.ids), 481)
            self.assertTrue(all(birth == 0 for birth in point.birth_steps))

    def test_training_states_replay_and_preserve_real_ids(self) -> None:
        config = TrainingScheduleConfig.from_dict(SETTINGS)
        ids = tuple(7 + 6 * index for index in range(16))
        for mode in ("scheduled", "uniform", "independent"):
            first = sample_training_state(random.Random(91), 16, config, ids=ids, mode=mode)
            replay = sample_training_state(random.Random(91), ids, config, mode=mode)
            self.assertEqual(first, replay)
            self.assertEqual(first.ids, ids)
            self.assertTrue(any(first.moving))
            self.assertEqual(sum(first.new), 8)
            self.assertTrue(all(0 <= sigma <= 1 for sigma in first.sigmas))

    def test_scheduled_draws_cover_multiple_hierarchies_and_offsets(self) -> None:
        config = TrainingScheduleConfig.from_dict(
            {**SETTINGS, "mode_probabilities": {"scheduled": 1.0, "uniform": 0.0, "independent": 0.0}}
        )
        states = [sample_training_state(random.Random(seed), 16, config) for seed in range(200)]
        self.assertGreater(len({(state.insertion_interval, state.waiting_step) for state in states}), 20)
        self.assertTrue({"insertion", "waiting", "final"}.issubset({state.phase for state in states}))
        self.assertTrue(all(any(state.moving) and sum(state.new) == 8 for state in states))
        for state in states:
            self.assertEqual(initial_depth(state.timeline_total, 16), state.timeline_first_depth)
            point = v2_timeline_point(
                state.timeline_total,
                state.timeline_step,
                max_active=16,
                schedule=V2Schedule(30, state.insertion_interval, state.waiting_step),
            )
            start = point.ids.index(state.timeline_ids[0])
            self.assertEqual(point.depth, 0)
            self.assertEqual(point.ids[start : start + 16], state.timeline_ids)

    def test_long_memory_phase_replays_an_exact_internal_window(self) -> None:
        config = TrainingScheduleConfig.from_dict(
            {**SETTINGS, "mode_probabilities": {"scheduled": 1.0, "uniform": 0.0, "independent": 0.0}}
        )
        for seed in range(100):
            state = sample_training_state(random.Random(seed), 16, config, mode="scheduled", memory_phase=True)
            schedule = V2Schedule(30, state.insertion_interval, state.waiting_step)
            point = v2_timeline_point(state.timeline_total, state.timeline_step, max_active=16, schedule=schedule)
            self.assertEqual(point.depth, 1)
            start = point.ids.index(state.timeline_ids[0])
            self.assertEqual(point.ids[start : start + 16], state.timeline_ids)
            self.assertEqual(tuple(point.sigmas[start : start + 16]), state.sigmas)
            self.assertEqual(tuple(point.moving[start : start + 16]), state.moving)
            self.assertEqual(start % 12, 0)
            phase_start = (state.timeline_first_depth - 1) * state.insertion_interval
            self.assertLess(state.timeline_step - phase_start, min(state.insertion_interval, state.waiting_step))
            self.assertEqual(state.phase, "memory")

    def test_joint_config_keeps_legacy_and_v2_boundaries_distinct(self) -> None:
        legacy = JointConfig(16, 16, 4, 40, 8, "linear", "linear_velocity", 0.5)
        self.assertEqual(legacy.schedule_version, "legacy")
        v2 = JointConfig(16, 16, 4, 0, 30, "linear", "linear_velocity", 0.5, "v2", 30)
        self.assertEqual(v2.insertion_interval, 0)
        with self.assertRaisesRegex(ValueError, "at most 16"):
            JointConfig(32, 32, 4, 8, 30, "linear", "linear_velocity", 0.5, "v2", 24)

    def test_stage2_uses_shared_schedule_without_legacy_knob(self) -> None:
        config = SamplerConfig.from_dict({"active_count": 16, "short_per_long": 0.25, "schedule": SETTINGS})
        plan = plan_sample("long/v2", 481, "long", config, seed=17, epoch=0)
        self.assertIn(plan.mode, ("scheduled", "uniform", "independent"))
        self.assertEqual(len(plan.moving), 16)
        self.assertTrue(any(plan.moving))
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            SamplerConfig.from_dict(
                {
                    "active_count": 16,
                    "short_per_long": 0.25,
                    "insertion_probability": 0.2,
                    "schedule": SETTINGS,
                }
            )

    def test_initial_noise_is_id_stable_across_insertion_ablation(self) -> None:
        from tests.test_utility_ltx import _model

        model, _ = _model()
        bank = ObservationMemoryBank(torch.randn(8, 18, 2, 2, dtype=torch.bfloat16), 137, 24, (3, 4), (0, 1, 2, 3))
        text = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)
        guider = SimpleNamespace(do_unconditional_generation=lambda: False, calculate=lambda value, *args: value)

        def predict(_model, window, *_args, **_kwargs):
            return torch.zeros_like(window.tokens[:, : window.active_count])

        def run(interval: int, waiting: int = 24):
            config = JointConfig(4, 4, 0, interval, 30, "linear", "linear_velocity", 0.5, "v2", waiting)
            stats: dict[str, object] = {}
            with patch.object(hierarchical, "predict_joint", predict), redirect_stdout(StringIO()):
                output = hierarchical.denoise_joint(
                    model,
                    bank,
                    *text,
                    guider,
                    torch.Generator().manual_seed(71),
                    config,
                    stats=stats,
                )
            return output, stats

        simultaneous, zero_stats = run(0)
        inserted, inserted_stats = run(8)
        torch.testing.assert_close(simultaneous, inserted, rtol=0, atol=0)
        self.assertEqual(zero_stats["global_denoising_steps"], 30)
        self.assertGreater(inserted_stats["global_denoising_steps"], 30)
        _, waiting_stats = run(30, 12)
        self.assertGreater(waiting_stats["skipped_waiting_steps"], 0)


if __name__ == "__main__":
    unittest.main()
