"""Fast contracts for midpoint insertion and uninterrupted per-latent denoising."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import torch
import yaml
from ltx_core.components.schedulers import LTX2Scheduler
from ltx_trainer.media_utils import read_video, save_video

from hicod.context import pack_memory
from hicod.denoising import step_active
from hicod.memory import ObservationMemoryBank
from hicod.oaca import install_oaca
from hicod.schedule import (
    JointConfig,
    JointSchedule,
    initial_depth,
    joint_timeline_point,
    window_ranges,
)
from inference.budget import main as budget_main
from inference.budget import token_budget
from inference.hierarchical import denoise_joint, window_weights
from inference.pipeline import resolve_joint
from inference.spatial import plan_spatial, restore_frame
from inference.video import read_observation, write_result
from tests.fixtures import make_model, oaca_config


class InferenceTest(unittest.TestCase):
    def test_inference_budget_cli_keeps_the_v_only_default_and_explicit_overrides(self):
        geometry = ["--frames", "129", "--canvas", "256", "128", "--observation", "128", "128", "--prompts", "1"]
        training_config = ["--stage2-config", "configs/stage2.yaml", "--memory-reference-policy", "midpoint"]
        for args, mode, forwards, pairs in (
            ([], "v_only", 2280, 9_377_180_614_656),
            (["--stage", "stage2"], "v_only", 2280, 9_377_180_614_656),
            (geometry, "v_only", 68, 454_656_000),
            ([*geometry, "--stage", "stage1"], None, 68, 446_201_856),
            ([*geometry, "--oaca-mode", "qkv"], "qkv", 68, 486_506_496),
            ([*geometry, *training_config], "qkv", 68, 486_506_496),
            ([*geometry, *training_config, "--oaca-mode", "v_only"], "v_only", 68, 454_656_000),
        ):
            report = StringIO()
            with self.subTest(args=args), patch("sys.argv", ["inference.budget", *args]), redirect_stdout(report):
                budget_main()
                budget = json.loads(report.getvalue())
                self.assertEqual(budget["oaca_mode"], mode)
                self.assertEqual(budget["forwards"], forwards)
                self.assertEqual(budget["attention_pairs_per_head_all_blocks"], pairs)

    def test_stage2_structure_and_budget_use_the_saved_oaca_contract(self) -> None:
        inference = yaml.safe_load(Path("configs/inference.yaml").read_text())
        saved = {**yaml.safe_load(Path("configs/stage2.yaml").read_text())["oaca"], "mode": "v_only"}
        hierarchy = JointConfig(**inference["hierarchical"]).oaca_settings()
        spec = {
            "architecture": "hicod_oaca_shared",
            "oaca": saved,
            "hierarchical": hierarchy,
        }
        joint = resolve_joint(inference, spec)
        self.assertEqual(joint.oaca_settings(), hierarchy)
        with self.assertRaisesRegex(ValueError, "mode"):
            resolve_joint({**inference, "oaca_mode": "qkv"}, spec)
        with self.assertRaisesRegex(ValueError, "memory_query_blocks"):
            resolve_joint({**inference, "memory_query_blocks": 1}, spec)
        for policy in ("midpoint", "next_active"):
            cfg = oaca_config("v_only", reference_policy=policy)
            saved_policy = {**spec, "oaca": cfg}
            selected = {**inference, "memory_reference_policy": policy}
            self.assertEqual(resolve_joint(selected, saved_policy).oaca_settings(), hierarchy)
            other = "midpoint" if policy == "next_active" else "next_active"
            with self.assertRaisesRegex(ValueError, "policy"):
                resolve_joint({**selected, "memory_reference_policy": other}, saved_policy)
            with self.assertRaises(ValueError):
                resolve_joint(selected, None)
        original = resolve_joint({**inference, "original_stage1": True}, spec)
        self.assertEqual(original.oaca_settings(), hierarchy)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            resolve_joint({**inference, "original_stage1": True, "disable_oaca": True}, spec)

        custom_clock = {**hierarchy, "insertion_interval": 7}
        custom_spec = {**spec, "hierarchical": custom_clock}
        restored = resolve_joint(inference, custom_spec)
        self.assertEqual((restored.insertion_interval, restored.noise_schedule), (7, "linear"))
        overridden = resolve_joint(
            {
                **inference,
                "hierarchical": {**inference["hierarchical"], "insertion_interval": 9},
                "hierarchical_overrides": ["insertion_interval"],
            },
            custom_spec,
        )
        self.assertEqual((overridden.insertion_interval, overridden.noise_schedule), (9, "linear"))

        v_only = {**saved, "memory_query_blocks": 1}
        qkv = {**v_only, "mode": "qkv"}

        def budget(oaca):
            return token_budget(
                joint,
                frames=129,
                canvas=(256, 128),
                observation=(128, 128),
                prompts=1,
                max_canvas_tokens=32,
                direction="left",
                video_blocks=2,
                oaca=oaca,
            )

        v_budget = budget(v_only)
        q_budget = budget(qkv)
        self.assertEqual((v_budget["video_blocks"], v_budget["memory_query_blocks"]), (2, 1))
        for v_depth, q_depth in zip(v_budget["depths"], q_budget["depths"], strict=True):
            peak = q_depth["peak_window"]
            extra = peak["active"] ** 2 if peak["eligible_owners"] else 0
            self.assertEqual(peak["qkv_score_pairs"], 2 * extra)
            if q_depth["windows"] == 1:
                self.assertEqual(
                    q_depth["pairs_all_blocks"] - v_depth["pairs_all_blocks"],
                    2 * extra * q_depth["steps"],
                )

    def test_stage1_uses_the_ltx_curve_from_each_birth_without_waiting(self):
        cfg = yaml.safe_load(Path("configs/inference.yaml").read_text())
        joint = resolve_joint(cfg, None)
        self.assertEqual((joint.noise_schedule, joint.insertion_interval), ("ltx", 8))
        with self.assertRaisesRegex(ValueError, "Unexpected inference settings"):
            resolve_joint({**cfg, "waiting_override": 24}, None)
        with self.assertRaisesRegex(ValueError, "OACA"):
            joint.oaca_settings()

        expected = LTX2Scheduler().execute(steps=30).tolist()
        expected[0] = 1.0
        for interval in (0, 8, 12, 30):
            settings = {**cfg["hierarchical"], "insertion_interval": interval}
            resolved = resolve_joint({**cfg, "hierarchical": settings}, None)
            clock = resolved.schedule()
            first = initial_depth(121, 16)
            for frame in (0, 4, 2, 1):
                start = clock.birth_step(frame, first)
                levels = [clock.sigma(t, start, first) for t in range(start, clock.end_step(first) + 1)]
                self.assertEqual(levels[:31], expected)
                self.assertTrue(all(level == 0 for level in levels[31:]))
                self.assertTrue(all(clock.moving(t, start, first) for t in range(start, start + 30)))

    def test_scaled_video_uses_original_rgb_for_the_requested_output(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source, target = root / "input.mp4", root / "output.mp4"
        rgb = torch.zeros(2, 3, 108, 192)
        rgb[0, :, :, 72:84] = 1
        rgb[1, :, :, 110:128] = 1
        save_video(rgb, source, fps=24, video_format="FCHW")
        cfg = {
            "canvas_height": 109,
            "canvas_width": 255,
            "max_canvas_tokens": 8,
            "outpaint_direction": "right",
        }
        inputs, _, size, plan = read_observation(source, cfg, (32, 32))
        self.assertEqual(plan.observation, size)
        self.assertEqual(inputs.shape[-2:], plan.working_observation)
        self.assertNotEqual(plan.working_observation, size)
        # Blacked-out working pixels must never replace the original observation.
        write_result(
            torch.zeros(2, 3, *plan.working_canvas),
            plan,
            input_path=source,
            output_path=target,
            fps=24,
            observations=torch.zeros_like(inputs),
        )
        result, fps = read_video(target)
        self.assertEqual(result.shape, (2, 3, 109, 255))
        self.assertEqual(fps, 24)
        self.assertLess((result[:, :, :108, :192] - rgb).abs().mean().item(), 0.02)
        self.assertLess(result[:, :, :, 199:].abs().mean().item(), 0.02)

    def test_spatial_budget_preserves_aligned_geometry_and_bounds_large_canvases(
        self,
    ) -> None:
        native = plan_spatial(canvas=(576, 1280), observation=(576, 1024), direction="right")
        self.assertEqual(native.working_canvas, (576, 1280))
        self.assertEqual(native.box, (0, 0, 18, 32))
        self.assertEqual(native.grid, (18, 40))
        for canvas, crop in (
            ((2160, 3840), (1080, 1920)),
            ((3840, 2160), (1920, 1080)),
        ):
            with self.subTest(canvas=canvas):
                plan = plan_spatial(canvas=canvas, observation=crop, direction="center")
                self.assertEqual(plan.grid[0] * plan.grid[1], 720)
                self.assertEqual(plan.working_observation, tuple(n // 2 for n in plan.working_canvas))
                self.assertEqual(plan.position, (canvas[1] // 4, canvas[0] // 4))

    def test_irregular_output_preserves_every_margin_and_exact_observation(
        self,
    ) -> None:
        plan = plan_spatial(
            canvas=(93, 157),
            observation=(90, 151),
            position=[1, 2],
            max_canvas_tokens=12,
        )
        y1, x1, y2, x2 = plan.box
        self.assertTrue(0 < y1 < y2 < plan.grid[0] and 0 < x1 < x2 < plan.grid[1])
        self.assertLessEqual(plan.grid[0] * plan.grid[1], 12)
        decoded = torch.zeros(3, *plan.working_canvas)
        decoded[:, y1 * 32 : y2 * 32, x1 * 32 : x2 * 32] = 1
        result = restore_frame(decoded, plan)
        self.assertEqual(result.shape, (3, 93, 157))
        mask = torch.zeros_like(result, dtype=torch.bool)
        mask[:, 2:92, 1:152] = True
        torch.testing.assert_close(result, mask.float())
        source = torch.rand(3, 90, 151)
        composite = restore_frame(decoded, plan, source)
        torch.testing.assert_close(composite[:, 2:92, 1:152], source, rtol=0, atol=0)
        self.assertEqual(composite[~mask].count_nonzero(), 0)
        with self.assertRaises(ValueError):
            plan_spatial(
                canvas=(93, 157),
                observation=(90, 151),
                position=[1, 2],
                max_canvas_tokens=8,
            )
        with self.assertRaises(ValueError):
            plan_spatial(canvas=(93, 157), observation=(90, 151), position=[7, 2])

    def test_midpoints_enter_at_the_next_depth(self) -> None:
        schedule = JointSchedule(30, insertion_interval=1, noise_schedule="linear")
        self.assertEqual(initial_depth(5, 4), 1)

        coarse = joint_timeline_point(5, 0, max_active=4, schedule=schedule)
        refined = joint_timeline_point(5, 1, max_active=4, schedule=schedule)

        self.assertEqual(coarse.ids, (0, 2, 4))
        self.assertEqual(refined.ids, (0, 1, 2, 3, 4))
        self.assertEqual(refined.birth_steps, (0, 1, 0, 1, 0))
        self.assertEqual(refined.sigmas, (29 / 30, 1.0, 29 / 30, 1.0, 29 / 30))
        self.assertTrue(all(refined.moving))

    def test_stage2_runs_thirty_consecutive_linear_updates_from_every_birth(self) -> None:
        hierarchy = yaml.safe_load(Path("configs/inference.yaml").read_text())["hierarchical"]
        self.assertNotIn("waiting_step", hierarchy)
        self.assertEqual(hierarchy["insertion_interval"], 8)
        first = initial_depth(481, 16)
        self.assertEqual(first, 5)
        for interval in (0, 1, 8, 30):
            schedule = JointConfig(**{**hierarchy, "insertion_interval": interval}).schedule()
            end = first * interval + 30
            self.assertEqual(schedule.end_step(first), end)
            for group, frame in enumerate((0, 16, 8, 4, 2, 1)):
                birth = group * interval
                self.assertEqual(schedule.birth_step(frame, first), birth)
                levels = [schedule.sigma(t, birth, first) for t in range(birth, end + 1)]
                self.assertEqual(levels[:31], [i / 30 for i in range(30, -1, -1)])
                self.assertTrue(all(level == 0 for level in levels[31:]))
                updates = [t for t in range(birth, end) if schedule.moving(t, birth, first)]
                self.assertEqual(updates, list(range(birth, birth + 30)))

    def test_overlap_weights_form_a_partition_of_unity(self) -> None:
        ranges = window_ranges(7, 4, 2)
        self.assertEqual(ranges, [(0, 4), (2, 6), (4, 7)])
        total = torch.zeros(7)
        for start, stop in ranges:
            total[start:stop] += window_weights(start, stop, 7, 2)
        torch.testing.assert_close(total, torch.ones(7), rtol=0, atol=0)

    def test_public_sampler_converges_with_overlapping_windows(self) -> None:
        torch.manual_seed(1907)
        model = make_model()
        bank = ObservationMemoryBank(
            torch.randn(8, 5, 2, 2),
            33,
            24,
            (3, 4),
            (0, 1, 2, 3),
        )
        config = JointConfig(
            max_active_frames=4,
            window_size=4,
            window_overlap=2,
            insertion_interval=1,
            denoising_steps=30,
            noise_schedule="linear",
            blending="linear_velocity",
            prompt_sigma=0.5,
        ).for_stage1()
        guider = SimpleNamespace(
            do_unconditional_generation=lambda: False,
            calculate=lambda positive, *_args: positive,
        )
        stats: dict[str, object] = {}

        with redirect_stdout(StringIO()):
            result = denoise_joint(
                model,
                bank,
                torch.randn(1, 4, 64),
                torch.ones(1, 4, dtype=torch.long),
                guider,
                torch.Generator().manual_seed(811),
                config,
                stats=stats,
            )

        self.assertEqual(result.shape, (1, 8, 5, 3, 4))
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result[0, :, :, :2, 1:3], bank.latent, rtol=0, atol=0)
        self.assertEqual(stats["initial_depth"], 1)
        self.assertEqual(stats["global_denoising_steps"], 31)
        self.assertEqual(stats["executed_joint_steps"], 31)
        self.assertEqual(stats["window_prediction_calls"], 61)
        self.assertEqual(stats["oaca_windows"], 0)

    def test_oaca_static_cache_is_exact_and_does_not_add_dit_forwards(self) -> None:
        torch.manual_seed(371)
        model = make_model()
        assert model.transformer is not None
        module = install_oaca(model.transformer.get_base_model(), oaca_config("v_only")).eval()
        for block in module.blocks:
            block.gate.data.fill_(0.2)
        model.stage2_spec = {"architecture": "hicod_oaca_shared"}
        bank = ObservationMemoryBank(torch.randn(8, 5, 2, 2), 33, 24, (3, 4), (0, 1, 2, 3))
        config = JointConfig(
            max_active_frames=4,
            window_size=4,
            window_overlap=2,
            insertion_interval=8,
            denoising_steps=30,
            noise_schedule="linear",
            blending="linear_velocity",
            prompt_sigma=0.5,
        )
        guider = SimpleNamespace(
            do_unconditional_generation=lambda: True,
            calculate=lambda positive, negative, *_args: positive * 1.5 - 0.5 * negative,
        )
        text = torch.randn(2, 4, 64)
        mask = torch.ones(2, 4, dtype=torch.long)

        outputs = []
        reports = []
        for cached in (True, False):
            report: dict[str, object] = {}
            base = model.transformer.get_base_model()
            with (
                redirect_stdout(StringIO()),
                patch.object(base, "_process_output", wraps=base._process_output) as outputs_spy,
                patch("hicod.oaca.pack_memory", wraps=pack_memory) as pack,
                patch("inference.hierarchical.step_active", wraps=step_active) as euler,
            ):
                outputs.append(
                    denoise_joint(
                        model,
                        bank,
                        text,
                        mask,
                        guider,
                        torch.Generator().manual_seed(971),
                        config,
                        use_oaca_cache=cached,
                        stats=report,
                    )
                )
            self.assertEqual(outputs_spy.call_count, report["dit_forward_calls"])
            self.assertEqual(outputs_spy.call_count, 2 * cast(int, report["window_prediction_calls"]))
            self.assertEqual(pack.call_count, 1 if cached else 2 * cast(int, report["oaca_windows"]))
            self.assertEqual(euler.call_count, 38)
            for t, call in enumerate(euler.call_args_list):
                _, window, _, following = call.args
                births = [0, 0, 0] if t < 8 else [0, 8, 0, 8, 0]
                self.assertEqual(
                    window.sigmas.tolist(), torch.tensor([max(30 + b - t, 0) / 30 for b in births]).tolist()
                )
                self.assertEqual(following.tolist(), torch.tensor([max(29 + b - t, 0) / 30 for b in births]).tolist())
                if t >= 30:
                    # Earlier frames stay in attention and never move again, even in overlaps.
                    torch.testing.assert_close(
                        model.unpatchify(window.tokens, window.canvas_shape)[:, :, ::2],
                        outputs[-1][:, :, ::2],
                        rtol=0,
                        atol=0,
                    )
            reports.append(report)
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
        self.assertTrue(reports[0]["oaca_cache_enabled"])
        self.assertFalse(reports[1]["oaca_cache_enabled"])
        self.assertEqual(reports[0]["dit_forward_calls"], reports[1]["dit_forward_calls"])
        self.assertGreater(cast(int, reports[0]["oaca_windows"]), 0)

    def test_next_active_qkv_cache_and_budget_agree_on_d0_and_exclude_rgb_padding(self):
        model = make_model(blocks=1)
        cfg = oaca_config("qkv", reference_policy="next_active")
        module = install_oaca(model.transformer.get_base_model(), cfg).eval()
        with torch.no_grad():
            module.blocks[0].gate.fill_(0.4)
            module.blocks[0].key.weight.normal_(std=0.1)
        model.stage2_spec = {"architecture": "hicod_oaca_shared", "oaca": cfg}
        # Four real RGB-stride endpoints (0..24) plus a VAE alignment slot.
        bank = ObservationMemoryBank(torch.randn(8, 5, 2, 2), 26, 24, (2, 4), (0, 1, 2, 3))
        config = JointConfig(
            max_active_frames=4,
            window_size=4,
            window_overlap=2,
            insertion_interval=1,
            denoising_steps=30,
            noise_schedule="linear",
            blending="linear_velocity",
            prompt_sigma=0.5,
        )
        budget = token_budget(
            config, frames=26, canvas=(128, 64), observation=(64, 64), prompts=1, video_blocks=1, oaca=cfg
        )
        coarse, fine = budget["depths"]
        self.assertEqual((coarse["depth"], coarse["references"]), (1, 5))
        # Windows [0,1,2,3] and [2,3,4] share two real Active owners at D0.
        self.assertEqual((fine["depth"], fine["windows"], fine["references"], fine["memory_tokens"]), (0, 2, 9, 60))
        self.assertEqual(fine["peak_window"]["eligible_owners"], 4)
        self.assertGreater(fine["peak_window"]["qkv_score_pairs"], 0)
        guider = SimpleNamespace(do_unconditional_generation=lambda: False, calculate=lambda positive, *_: positive)
        text, mask = torch.randn(1, 2, 64), torch.ones(1, 2, dtype=torch.long)
        outputs = []
        for cached, disabled, expected_packs in ((True, False, 3), (False, False, budget["forwards"]), (True, True, 0)):
            stats = {}
            with redirect_stdout(StringIO()), patch("hicod.oaca.pack_memory", wraps=pack_memory) as pack:
                output = denoise_joint(
                    model, bank, text, mask, guider, torch.Generator().manual_seed(289), config,
                    use_oaca_cache=cached, disable_oaca=disabled, stats=stats,
                )
                outputs.append(output)
            self.assertEqual(stats["complete_observation_latents"], 4)
            self.assertEqual(stats["memory_reference_policy"], "next_active")
            self.assertEqual(stats["dit_forward_calls"], budget["forwards"])
            self.assertEqual(stats["oaca_windows"], 0 if disabled else budget["forwards"])
            self.assertEqual(stats["oaca_reference_count_by_depth"], {"1": 0, "0": 0} if disabled else {"1": 5, "0": 9})
            self.assertEqual(pack.call_count, expected_packs)
            torch.testing.assert_close(outputs[-1][0, :, :, :, 1:3], bank.latent, atol=0, rtol=0)
        torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
        self.assertFalse(torch.equal(outputs[0], outputs[2]))
