"""CPU regressions for selective Stage 2 Observation Memory and bounded I/O."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch

from hicod.memory import (
    ObservationMemoryBank,
    build_observation_memory,
    select_memory,
    spatial_kernel,
)
from training.stage2.active import read_draw


def _plan(source: str, total: int, stride: int):
    ids = tuple(range(0, 16 * stride, stride))
    new = tuple(bool(i % 2) for i in range(16))
    return SimpleNamespace(
        sample_key=f"{'121f' if source == 'short' else 'longvideos'}/sample",
        source=source,
        total=total,
        ids=ids,
        global_ids=ids,
        sigmas=tuple(0.5 if flag else 0.25 for flag in new),
        new=new,
        q=0.5,
        stride=stride,
        seed=11,
    )


class MemorySelectionTest(TestCase):
    def test_sparse_selection_preserves_nearest_random_intermediate_and_midpoint(self) -> None:
        active = (0, 32, 64)
        first = select_memory(active, active, num_frames=80, sparse=True, rng=random.Random(7))
        replay = select_memory(active, active, num_frames=80, sparse=True, rng=random.Random(7))
        changed = select_memory(active, active, num_frames=80, sparse=True, rng=random.Random(8))
        self.assertEqual(first, replay)
        self.assertNotEqual(first, changed)
        self.assertEqual(set(first[0]) & set(active), set())
        self.assertEqual(set(first[32]) & set(active), set())
        self.assertEqual({16, 31, 33, 48}.issubset(first[32]), True)
        left = [frame for frame in first[32] if frame < 32]
        right = [frame for frame in first[32] if frame > 32]
        self.assertLessEqual(len(left), 3)
        self.assertLessEqual(len(right), 3)
        self.assertEqual(len([frame for frame in left if 16 < frame < 31]), 1)
        self.assertEqual(len([frame for frame in right if 33 < frame < 48]), 1)
        self.assertIn(16, first[0])  # Shared next insertion keeps existing ownership.

    def test_short_intervals_deduplicate_collapsed_roles(self) -> None:
        refs = select_memory((0, 2, 4), (0, 2, 4), num_frames=5, sparse=True, rng=random.Random(3))
        self.assertEqual(refs, {0: (1,), 2: (1, 3), 4: (3,)})

    def test_full_memory_remains_dense(self) -> None:
        refs = select_memory((0, 8, 16), (0, 8, 16), num_frames=17)
        self.assertEqual(refs[0], (1, 2, 3, 4))
        self.assertEqual(refs[8], (4, 5, 6, 7, 9, 10, 11, 12))
        self.assertEqual(refs[16], (12, 13, 14, 15))

    def test_preselected_references_are_packed_without_resampling(self) -> None:
        active = (0, 8, 16)
        refs = select_memory(active, active, num_frames=17, sparse=True, rng=random.Random(19))
        requested = tuple(sorted(set(active).union(*map(set, refs.values()))))
        latent = torch.arange(4 * len(requested) * 8 * 8, dtype=torch.float32).reshape(4, len(requested), 8, 8)
        bank = ObservationMemoryBank(
            latent,
            129,
            24,
            (8, 8),
            (0, 0, 8, 8),
            original_ids=requested,
            total_frames=17,
        )
        memory = build_observation_memory(bank, None, active, active, "cpu", references=refs)
        self.assertEqual(memory.frame_indices, tuple(sorted(set().union(*map(set, refs.values())))))
        self.assertEqual(tuple(memory.reference_map), active)
        self.assertEqual(memory.kernel_sizes, tuple(spatial_kernel(value) for value in memory.distances))
        with self.assertRaisesRegex(ValueError, "ownership"):
            bad = {**refs, 0: refs[0] + (15,)}
            build_observation_memory(bank, None, active, active, "cpu", references=bad)

    def test_v2_compression_is_removed_from_new_execution(self) -> None:
        with self.assertRaisesRegex(ValueError, "removed V2"):
            spatial_kernel(4, "v2")


class ActiveReadTest(TestCase):
    @staticmethod
    def _sample(subset: str):
        return SimpleNamespace(
            subset=subset,
            id="sample",
            source="catalog",
            video=Path("video.mp4"),
            latent=Path("latent.pt"),
            condition=Path("condition.pt"),
            caption=Path("caption.json"),
            assert_unchanged=lambda: None,
        )

    @staticmethod
    def _mask(_rng, _cfg):
        return {
            "bbox_latent": (0, 0, 12, 24),
            "mask_type": "Left",
            "actual_generation_ratio": 0.5,
        }

    @staticmethod
    def _crops(_path, metadata, ids, latent_count, *, fixed_length):
        metadata.update(frames=121 if fixed_length else 633, fps=24, rgb_ranges=((0, 1),), decoded_frames=1)
        metadata["captured_ids"] = ids
        metadata["captured_latent_count"] = latent_count
        return []

    def test_short_reads_only_active_gt_and_has_no_memory(self) -> None:
        full = torch.zeros(128, 16, 24, 24, dtype=torch.bfloat16)
        cfg = {"seed": 3, "spatial_mask": {}, "caption_dropout": 0.0}
        with (
            patch("training.stage2.active._read_gt", return_value=(full, 121, 16)),
            patch("training.stage2.active._read_text", return_value={}),
            patch("training.stage2.active.sample_mask", side_effect=self._mask),
            patch("training.stage2.active.read_active_crops", side_effect=self._crops),
        ):
            decoded = read_draw(self._sample("121f"), cfg, _plan("short", 16, 1), 4)
        self.assertEqual(decoded.gt.shape, (128, 16, 24, 24))
        self.assertEqual(decoded.references, {owner: () for owner in range(16)})
        self.assertEqual(decoded.requested_ids, tuple(range(16)))
        self.assertEqual(decoded.info["reference_count"], 0)

    def test_long_mmap_view_gathers_only_sixteen_gt_latents(self) -> None:
        full = torch.zeros(128, 80, 24, 24, dtype=torch.bfloat16)
        cfg = {"seed": 3, "spatial_mask": {}, "caption_dropout": 0.0}
        with (
            patch("training.stage2.active._read_gt", return_value=(full, 633, 80)),
            patch("training.stage2.active._read_text", return_value={}),
            patch("training.stage2.active.sample_mask", side_effect=self._mask),
            patch("training.stage2.active.read_active_crops", side_effect=self._crops),
        ):
            decoded = read_draw(self._sample("longvideos"), cfg, _plan("long", 80, 4), 4)
        self.assertEqual(decoded.gt.shape, (128, 16, 24, 24))
        self.assertEqual(decoded.metadata["captured_latent_count"], 80)
        self.assertEqual(decoded.metadata["captured_ids"], decoded.requested_ids)
        self.assertGreater(len(decoded.requested_ids), 16)
        self.assertLess(len(decoded.requested_ids), 80)
        memory_ids = set().union(*map(set, decoded.references.values()))
        self.assertFalse(memory_ids & set(decoded.plan.ids))

    def test_plan_cannot_be_applied_to_another_original_or_odd_long_stride(self) -> None:
        full = torch.zeros(128, 80, 24, 24, dtype=torch.bfloat16)
        cfg = {"seed": 3, "spatial_mask": {}, "caption_dropout": 0.0}
        wrong_key = _plan("long", 80, 4)
        wrong_key.sample_key = "longvideos/another"
        odd_stride = _plan("long", 80, 3)
        with (
            patch("training.stage2.active._read_gt", return_value=(full, 633, 80)),
            patch("training.stage2.active.sample_mask", side_effect=self._mask),
        ):
            with self.assertRaisesRegex(ValueError, "key"):
                read_draw(self._sample("longvideos"), cfg, wrong_key, 4)
            with self.assertRaisesRegex(ValueError, "even"):
                read_draw(self._sample("longvideos"), cfg, odd_stride, 4)


if __name__ == "__main__":
    main(verbosity=2)
