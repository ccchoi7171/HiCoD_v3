"""Time-preserving observation pooling and native coordinate packing."""

import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hicod.context import ContextInput, pack_memory, packed_count
from hicod.memory import ObservationMemoryBank
from hicod.oaca import OACAConfig

POOL: list[dict] = [
    {"max_distance": 1, "kernel": 1},
    {"max_distance": 4, "kernel": 2},
    {"max_distance": None, "kernel": 4},
]


def _window(bank, owners, references, **policy):
    source = ContextInput.from_references(bank, owners, references, **policy)
    assert source is not None
    height, width = bank.canvas_size
    cells = height * width
    positions = torch.empty(1, 3, len(owners) * cells, 2)
    for i in range(len(owners)):
        for y in range(height):
            for x in range(width):
                token = i * cells + y * width + x
                positions[0, 0, token] = torch.tensor((i * 2.0, i * 2.0 + 1.0))
                positions[0, 1, token] = torch.tensor((y * 32.0, (y + 1) * 32.0))
                positions[0, 2, token] = torch.tensor((x * 32.0, (x + 1) * 32.0))
    keyframes = torch.zeros((1, len(owners) * cells, 1))
    keyframes[:, :cells] = 1
    return SimpleNamespace(
        observation_context=source,
        tokens=torch.empty(1, len(owners) * cells, bank.latent.shape[0]),
        positions=positions,
        keyframes_mask=keyframes,
        canvas_shape=torch.Size((1, bank.latent.shape[0], len(owners), height, width)),
        active_ranges={owner: (i * cells, (i + 1) * cells) for i, owner in enumerate(owners)},
    )


class ContextTest(unittest.TestCase):
    def test_next_active_pooled_token_multipliers_all_depths(self):
        pool = OACAConfig(reference_policy="next_active").spatial_pool
        # An aligned 32x32 crop is exactly divisible by every D0-D5 kernel (M = 1024).
        bank = ObservationMemoryBank(torch.zeros(1, 65, 32, 32), 513, 24, (32, 32), (0, 0, 32, 32))
        for depth, expected in enumerate((3072, 3584, 4224, 4640, 4872, 4994)):
            gap = 1 << depth
            ids = tuple(range(32 - gap, 32 + gap + 1))
            window = _window(bank, (32,), {32: tuple(i for i in ids if i != 32)}, policy="next_active", active_gap=gap)
            with self.subTest(depth=depth):
                self.assertEqual(pack_memory(window, pool).lengths, (expected,))
                self.assertEqual(packed_count(bank.box, 32, ids, pool), expected)

    def test_next_active_partial_and_oversized_tiles_match_valid_cells_at_each_time(self):
        pool = OACAConfig(reference_policy="next_active").spatial_pool
        bands = ((1, 1), (3, 2), (7, 4), (15, 8), (31, 16), (32, 32))
        for box in ((3, 5, 12, 16), (7, 7, 9, 9), (31, 31, 33, 33), (3, 4, 4, 5)):
            y1, x1, y2, x2 = box
            spatial = torch.arange((y2 - y1) * (x2 - x1)).reshape(y2 - y1, x2 - x1)
            latent = torch.arange(65).view(1, 65, 1, 1) * 1000 + spatial
            bank = ObservationMemoryBank(latent.float(), 513, 24, (y2, x2), box)
            ids = tuple(range(65))
            window = _window(bank, (32,), {32: tuple(i for i in ids if i != 32)}, policy="next_active", active_gap=32)
            expected = []
            for frame in ids:
                distance = abs(frame - 32)
                kernel = next(size for limit, size in bands if distance <= limit)
                # Explicitly enumerate valid canvas cells; no padding or pooling routine.
                tiles = defaultdict(list)
                for y in range(y1, y2):
                    for x in range(x1, x2):
                        tiles[y // kernel, x // kernel].append(1000 * frame + int(spatial[y - y1, x - x1]))
                expected.extend(sum(values) / len(values) for _, values in sorted(tiles.items()))
            with self.subTest(box=box):
                packed = pack_memory(window, pool)
                self.assertEqual(packed.lengths, (len(expected),))
                self.assertEqual(packed_count(box, 32, ids, pool), len(expected))
                torch.testing.assert_close(packed.tokens[0, :, 0], torch.tensor(expected), atol=0, rtol=0)

    def test_distant_observations_continue_dyadic_pooling_without_large_padding(self):
        pool = OACAConfig(reference_policy="next_active").spatial_pool
        for distance, expected in ((63, 64), (64, 16), (127, 16), (128, 4)):
            with self.subTest(distance=distance):
                self.assertEqual(packed_count((0, 0, 256, 256), 0, (0, distance), pool), 256**2 + expected)

        # Only these two observation IDs are resident, even at this physical separation.
        far = 1 << 18
        bank = ObservationMemoryBank(
            torch.arange(8).reshape(1, 2, 2, 2).float(), 8 * far + 1, 24, (4, 4), (1, 1, 3, 3),
            original_ids=(0, far), total_frames=far + 1,
        )
        window = _window(bank, (0,), {0: (far,)}, policy="next_active", active_gap=far)
        original_pad = torch.nn.functional.pad

        def bounded_pad(tensor, padding, *args, **kwargs):
            self.assertLessEqual(max(padding), 4, "the padded extent must remain proportional to the crop")
            return original_pad(tensor, padding, *args, **kwargs)

        with patch("hicod.context.F.pad", side_effect=bounded_pad):
            packed = pack_memory(window, pool)
        self.assertEqual(packed.lengths, (5,))
        torch.testing.assert_close(packed.tokens[0, :, 0], torch.tensor([0, 1, 2, 3, 5.5]))
        self.assertEqual(packed_count(bank.box, 0, (0, far), pool), 5)

    def test_reference_token_counts(self):
        box = (0, 0, 24, 12)
        for gap, expected in ((8, 1296), (16, 1440), (32, 1728)):
            with self.subTest(gap=gap):
                ids = tuple(range(gap // 2, gap + gap // 2 + 1))
                bank = ObservationMemoryBank(torch.ones(1, 2 * gap + 1, 24, 12), 16 * gap + 1, 24, (24, 24), box)
                window = _window(bank, (0, gap, 2 * gap), {0: (), gap: tuple(i for i in ids if i != gap), 2 * gap: ()})
                packed = pack_memory(window, POOL)
                self.assertEqual(packed_count(box, gap, ids, POOL), expected)
                self.assertEqual(packed.lengths, (0, expected, 0))
                self.assertEqual(packed.tokens.size(1), expected)

    def test_unaligned_partial_cells_preserve_valid_mean(self):
        bank = ObservationMemoryBank(
            torch.arange(22 * 22, dtype=torch.float32).view(1, 1, 22, 22).expand(-1, 13, -1, -1),
            97,
            24,
            (25, 25),
            (1, 2, 23, 24),
        )
        window = _window(bank, (0, 12), {0: (6,), 12: ()})
        packed = pack_memory(window, POOL)
        self.assertEqual(packed.lengths, (520, 0))
        expected = bank.latent[0, 0, 0:3, 0:2].mean()
        torch.testing.assert_close(packed.tokens[0, 484, 0], expected)
        self.assertTrue(torch.isfinite(packed.tokens).all())

    def test_owner_order_coordinates_and_keyframes(self):
        latent = torch.empty(1, 9, 2, 2)
        for frame in range(9):
            latent[:, frame].fill_(frame)
        bank = ObservationMemoryBank(latent, 65, 24, (2, 2), (0, 0, 2, 2))
        window = _window(bank, (0, 4, 8), {0: (1, 2), 4: (2, 3, 5, 6), 8: (6, 7)})
        packed = pack_memory(window, POOL)
        self.assertEqual(packed.lengths, (9, 14, 9))
        self.assertEqual([packed.tokens[0, i, 0].item() for i in (0, 4, 8)], [0, 1, 2])
        offset = packed.lengths[0]
        torch.testing.assert_close(packed.positions[0, 0, offset], torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(packed.positions[0, 0, offset + 13], torch.tensor([3.0, 4.0]))
        self.assertEqual(packed.keyframes_mask.count_nonzero(), 4)
        self.assertTrue(packed.keyframes_mask[0, 0:4].all())
        self.assertFalse(packed.keyframes_mask[0, 4:].any())

    def test_missing_cells_do_not_renormalize_time(self):
        full = ObservationMemoryBank(torch.randn(2, 9, 1, 1), 65, 24, (1, 1), (0, 0, 1, 1))
        packed_bank = ObservationMemoryBank(
            full.latent[:, (0, 2, 4, 6, 8)],
            65,
            24,
            (1, 1),
            (0, 0, 1, 1),
            original_ids=(0, 2, 4, 6, 8),
            total_frames=9,
        )
        window = _window(packed_bank, (0, 4, 8), {0: (1, 2), 4: (2, 3, 5, 6), 8: (6, 7)})
        packed = pack_memory(window, POOL)
        self.assertEqual(packed.lengths, (2, 3, 2))
        offset = packed.lengths[0]
        torch.testing.assert_close(packed.positions[0, 0, offset], torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(packed.positions[0, 0, offset + 2], torch.tensor([3.0, 4.0]))

    def test_single_owner_window_extends_first_causal_step(self):
        bank = ObservationMemoryBank(torch.randn(1, 9, 1, 1), 65, 24, (1, 1), (0, 0, 1, 1))
        source = ContextInput.from_references(bank, (0, 4, 8), {4: (2, 6)})
        assert source is not None
        window = SimpleNamespace(
            observation_context=source,
            tokens=torch.empty(1, 1, 1),
            positions=torch.tensor([[[[0.0, 1 / 24]], [[0.0, 32.0]], [[0.0, 32.0]]]]),
            keyframes_mask=torch.ones(1, 1, 1),
            canvas_shape=torch.Size((1, 1, 1, 1, 1)),
            active_ranges={4: (0, 1)},
        )
        packed = pack_memory(window, POOL)
        torch.testing.assert_close(packed.positions[0, 0, 0], torch.tensor([-1 / 48, -3 / 24]))
        torch.testing.assert_close(packed.positions[0, 0, 2], torch.tensor([1 / 48, 5 / 24]))


if __name__ == "__main__":
    unittest.main()
