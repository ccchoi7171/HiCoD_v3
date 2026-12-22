"""Check RGB compositing on the output grid before lossy video encoding."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import torch
import torch.nn.functional as F

from inference.spatial import BoundaryBlend, SpatialBlendingConfig, plan_spatial, restore_frame
from inference.video import write_result


class SpatialBlendingTest(unittest.TestCase):
    def test_four_bands_match_two_full_pyramids(self) -> None:
        # Independent FP64 reference with full 2D filters, no strips or difference pyramid.
        h, w = 77, 83
        plan = plan_spatial(canvas=(768, 768), observation=(h, w))
        blend = BoundaryBlend.for_plan(plan, SpatialBlendingConfig())
        assert blend is not None
        original, generated = torch.rand(2, 3, h, w, generator=torch.Generator().manual_seed(31)).unbind()
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        distance = torch.minimum(torch.minimum(y, h - 1 - y), torch.minimum(x, w - 1 - x)).double()
        taps = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float64) / 16
        kernel = torch.outer(taps, taps).view(1, 1, 5, 5)
        fine = torch.stack((original, generated)).double().reshape(6, 1, h, w)
        reference = torch.zeros_like(original, dtype=torch.float64)
        for width in (4, 8, 16, 32):
            if width < 32:
                step = width // 4
                coarse = F.conv2d(F.pad(fine, (2 * step,) * 4, mode="replicate"), kernel, dilation=step)
                level = fine - coarse
                fine = coarse
            else:
                level = fine
            a, b = level.reshape(2, 3, h, w)
            t = (distance / width).clamp(max=1)
            mask = 3 * t**2 - 2 * t**3
            reference += mask * a + (1 - mask) * b
        result = blend.apply(generated, original)
        torch.testing.assert_close(result, reference.clamp(0, 1).float(), atol=4e-7, rtol=0)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(((result >= 0) & (result <= 1)).all())

    def test_only_inner_edges_touching_generated_pixels_change(self) -> None:
        for direction, size in (
            ("right", (193, 133)),
            ("left", (193, 133)),
            ("top", (125, 255)),
            ("bottom", (125, 255)),
            ("center", (125, 133)),
            ("right", (125, 133)),
        ):
            with self.subTest(direction=direction, size=size):
                plan = plan_spatial(canvas=(193, 255), observation=size, direction=direction, max_canvas_tokens=12)
                blend = BoundaryBlend.for_plan(plan, SpatialBlendingConfig())
                assert blend is not None
                self.assertEqual(blend.width, 8)
                frame = torch.rand(3, *plan.working_canvas)
                original = torch.rand(3, *size)
                generated = restore_frame(frame, plan)
                result = restore_frame(frame, plan, original, blend=blend)
                self.assertEqual(result.shape, (3, 193, 255))
                x, y = plan.position
                h, w = size
                observed = torch.zeros(plan.canvas, dtype=torch.bool)
                observed[y : y + h, x : x + w] = True
                # Dilate only actual exterior pixels. Padding outside the canvas is ignored.
                nearby = F.max_pool2d((~observed).float()[None], 17, stride=1, padding=8)[0].bool()
                mask = observed & nearby
                hard = generated.clone()
                hard[:, y : y + h, x : x + w] = original
                self.assertTrue(torch.equal(restore_frame(frame, plan, original), hard))
                self.assertTrue(torch.equal(result[:, ~mask], hard[:, ~mask]))
                self.assertFalse(torch.equal(result[:, mask], hard[:, mask]))
                self.assertTrue(torch.equal(restore_frame(frame, plan, blend=blend), generated))

    def test_constant_colors_no_padding_bleed_or_extra_seam(self) -> None:
        plan = plan_spatial(canvas=(768, 768), observation=(768, 96), direction="right")
        blend = BoundaryBlend.for_plan(plan, SpatialBlendingConfig())
        assert blend is not None
        original = torch.full((3, 768, 96), 0.75)
        generated = torch.full_like(original, 0.25)
        self.assertTrue(torch.equal(blend.apply(original, original), original))
        result = blend.apply(generated, original)
        self.assertTrue(torch.equal(result[:, :, :-32], original[:, :, :-32]))
        self.assertTrue((result[:, :, -1] == 0.25).all())
        self.assertTrue((result[:, :, -17] == 0.5).all())
        self.assertTrue((result.diff(dim=2) <= 0).all())
        self.assertTrue(torch.equal(result, result[:, :1].expand_as(result)))

    def test_width_scales_and_leaves_a_real_core(self) -> None:
        for canvas, size, width in (
            ((576, 1280), (576, 1024), 24),
            ((1536, 1536), (257, 259), 64),
            ((769, 771), (71, 5), 2),
            ((768, 768), (50, 1), 0),
            ((768, 768), (768, 768), 0),
            ((11, 33), (9, 17), 0),
        ):
            with self.subTest(canvas=canvas, size=size):
                plan = plan_spatial(canvas=canvas, observation=size)
                blend = BoundaryBlend.for_plan(plan, SpatialBlendingConfig())
                self.assertEqual(blend.width if blend else 0, width)
                if blend is not None:
                    original = torch.ones(3, *size)
                    result = blend.apply(torch.zeros_like(original), original)
                    self.assertTrue((result[:, size[0] // 2, size[1] // 2] == 1).all())

    def test_writer_reuses_masks_and_can_bypass_both_composites(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plan = plan_spatial(canvas=(96, 160), observation=(96, 96), direction="right")
        frames = torch.zeros(3, 3, *plan.canvas)
        source = torch.full((3, 3, *plan.observation), 255, dtype=torch.uint8)
        results: list[torch.Tensor] = []

        def capture(*args, **kwargs):
            restored = restore_frame(*args, **kwargs)
            results.append(restored)
            return restored

        for observations, enabled, edge, core in ((source, True, 0, 1), (source, False, 1, 1), (None, True, 0, 0)):
            results.clear()
            with patch("inference.video.restore_frame", side_effect=capture) as restore:
                write_result(
                    frames,
                    plan,
                    input_path=root / "unused.mp4",
                    output_path=root / "out.mp4",
                    fps=24,
                    observations=observations,
                    spatial_blending=SpatialBlendingConfig(enabled=enabled),
                )
            masks = [call.kwargs["blend"] for call in restore.call_args_list]
            self.assertEqual(len(masks), 3)
            self.assertTrue(all(mask is masks[0] for mask in masks))
            self.assertEqual(masks[0] is not None, enabled and observations is not None)
            self.assertTrue(all(torch.equal(frame, results[0]) for frame in results))
            self.assertTrue((results[0][:, :, 95] == edge).all())
            self.assertTrue((results[0][:, :, 0] == core).all())
            self.assertEqual(frames.count_nonzero(), 0)
            with av.open(str(root / "out.mp4")) as container:
                self.assertEqual([(f.height, f.width) for f in container.decode(video=0)], [plan.canvas] * 3)
