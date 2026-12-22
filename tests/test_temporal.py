"""Global ownership, relative time and hierarchy transition contracts."""

import unittest
from dataclasses import replace

import torch

from hicod.context import build_context, pack_memory
from hicod.dit import prepare_joint_input
from hicod.memory import ObservationMemoryBank
from hicod.oaca import OACAConfig
from tests.fixtures import make_model, oaca_config


def _bank(count=65):
    latent = torch.randn(2, count, 1, 1)
    latent[0, :, 0, 0] = torch.arange(count)
    return ObservationMemoryBank(latent, 1 + 8 * (count - 1), 24, (1, 1), (0, 0, 1, 1))


class TemporalTest(unittest.TestCase):
    def test_next_active_uses_both_physical_endpoints_at_every_depth(self):
        bank = _bank(97)
        for depth in range(6):
            gap = 1 << depth
            layout = tuple(range(0, 97, gap))
            with self.subTest(depth=depth):
                source = build_context(bank, layout, (0, 32, 96), policy="next_active", active_gap=gap)
                old = build_context(bank, layout, (0, 32, 96), policy="midpoint")
                self.assertEqual(source.valid_count, 3)
                for row in source.rows:
                    ids = tuple(range(max(0, row.owner - gap), min(96, row.owner + gap) + 1))
                    self.assertEqual(row.ids, ids)
                    self.assertEqual(row.references, tuple(i for i in ids if i != row.owner))
                    self.assertEqual(row.times, tuple((i - row.owner) / gap for i in ids))
                    if old is not None:
                        old_row = next(r for r in old.rows if r.owner == row.owner)
                        self.assertTrue(set(zip(old_row.ids, old_row.times)) <= set(zip(row.ids, row.times)))
                interior = source.rows[1]
                self.assertEqual((interior.times[0], interior.times[-1]), (-1.0, 1.0))

    def test_next_active_preserves_sparse_ids_and_ignores_sample_array_spacing(self):
        bank = _bank(41)
        present = (7, 8, 11, 12, 16, 17, 20, 21, 23, 24, 28, 32)
        packed = replace(bank, latent=bank.latent[:, present], original_ids=present, total_frames=41)
        options = {"policy": "next_active", "active_gap": 4}
        layout = (12, 16, 20, 24, 28)
        owners = (12, 20, 28)
        source = build_context(packed, layout, owners, **options)
        self.assertEqual(
            [row.ids for row in source.rows],
            [(8, 11, 12, 16), (16, 17, 20, 21, 23, 24), (24, 28, 32)],
        )
        self.assertEqual(source.rows[1].times, (-1.0, -0.75, 0.0, 0.25, 0.75, 1.0))
        # The physical depth stride is still four even when only every second
        # layout Active was selected or a sliding window sees a single owner.
        subset = build_context(packed, owners, owners, **options)
        self.assertEqual(subset.rows, source.rows)
        overlap = build_context(packed, layout, (20,), **options)
        self.assertEqual(overlap.rows[0], source.window(1, 2).rows[0])
        for gap in (None, 0, False):
            with self.subTest(missing_physical_gap=gap), self.assertRaises(ValueError):
                build_context(packed, owners, owners, policy="next_active", active_gap=gap)

    def test_new_rope_endpoints_reach_adjacent_native_h_and_old_positions_are_exact(self):
        model = make_model(blocks=1)
        ids = (0, 4, 8)
        bank = ObservationMemoryBank(torch.randn(8, 9, 1, 1), 65, 24, (1, 1), (0, 0, 1, 1))
        tokens = torch.randn(1, 8, len(ids), 1, 1)
        packed = {}
        for policy in ("midpoint", "next_active"):
            source = build_context(bank, ids, ids, policy=policy, active_gap=4)
            window = prepare_joint_input(model, bank, tokens, ids, torch.ones(len(ids)), observation_context=source)
            packed_memory = pack_memory(window, OACAConfig(reference_policy=policy).spatial_pool)
            row = source.rows[1]
            start = packed_memory.lengths[0]
            packed[policy] = {
                frame: packed_memory.positions[:, :, start + i] for i, frame in enumerate(row.ids)
            }
        for frame, old in packed["midpoint"].items():
            torch.testing.assert_close(packed["next_active"][frame], old, atol=0, rtol=0)
        for slot, frame in enumerate(ids):
            torch.testing.assert_close(packed["next_active"][frame], window.positions[:, :, slot])

    def test_next_active_never_uses_a_tail_latent_created_only_by_rgb_padding(self):
        bank = ObservationMemoryBank(torch.randn(8, 4, 1, 1), 18, 24, (1, 1), (0, 0, 1, 1))
        ids = (0, 1, 2, 3)
        source = build_context(bank, ids, ids, policy="next_active", active_gap=1)
        self.assertEqual([row.ids for row in source.rows], [(0, 1), (0, 1, 2), (1, 2), ()])
        self.assertEqual(source.valid_count, 3)
        self.assertIsNone(source.window(3, 4))

    def test_depth_transition(self):
        """Rebuild packed memory from the current global hierarchy at every depth."""
        model = make_model()
        bank = ObservationMemoryBank(torch.randn(8, 13, 1, 1), 97, 24, (1, 1), (0, 0, 1, 1))
        bank.latent[0, :, 0, 0] = torch.arange(13)
        pool = OACAConfig.from_dict(oaca_config()).spatial_pool
        observed = []
        for ids in ((0, 4, 8, 12), tuple(range(0, 13, 2))):
            source = build_context(bank, ids, ids)
            assert source is not None
            window = prepare_joint_input(
                model,
                bank,
                torch.randn(1, 8, len(ids), 1, 1),
                ids,
                torch.ones(len(ids)),
                observation_context=source,
            )
            packed = pack_memory(window, pool)
            owner = ids.index(4)
            start = sum(packed.lengths[:owner])
            stop = start + packed.lengths[owner]
            observed.append((packed.tokens[0, start:stop, 0].tolist(), source.rows[owner].times))
        self.assertEqual(observed[0], ([2, 3, 4, 5, 6], (-0.5, -0.25, 0, 0.25, 0.5)))
        self.assertEqual(observed[1], ([3, 4, 5], (-0.5, 0, 0.5)))
        self.assertIsNone(build_context(bank, tuple(range(13)), tuple(range(13))))

    def test_symmetric_and_shared_midpoint_coordinates(self):
        bank = _bank()
        source = build_context(bank, (20, 28, 36), (20, 28, 36))
        assert source is not None
        left, center, right = source.rows
        self.assertEqual(center.ids, tuple(range(24, 33)))
        self.assertEqual(center.times, tuple((frame - 28) / 8 for frame in range(24, 33)))
        self.assertEqual(left.ids[-1], center.ids[0])
        self.assertEqual(right.ids[0], center.ids[-1])
        self.assertEqual((left.times[-1], center.times[0]), (0.5, -0.5))

    def test_wide_asymmetric_and_odd_intervals(self):
        bank = _bank()
        wide = build_context(bank, (12, 28, 44), (28,))
        assert wide is not None
        row = wide.rows[0]
        self.assertEqual(row.ids, tuple(range(20, 37)))
        self.assertEqual(row.times[row.ids.index(24)], -0.25)
        self.assertEqual(row.times[row.ids.index(32)], 0.25)

        asymmetric = build_context(bank, (20, 28, 44), (28,))
        assert asymmetric is not None
        row = asymmetric.rows[0]
        self.assertEqual(row.ids, tuple(range(24, 37)))
        self.assertEqual(row.times[0], -0.5)
        self.assertEqual(row.times[-1], 0.5)

        odd = build_context(bank, (20, 27, 36), (27,))
        assert odd is not None
        row = odd.rows[0]
        self.assertEqual(row.ids, tuple(range(24, 32)))
        self.assertEqual(row.times[0], -3 / 7)
        self.assertEqual(row.times[-1], 4 / 9)
        self.assertNotIn(31.5, row.ids)

    def test_boundaries_dense_layout_and_missing_observations(self):
        bank = _bank()
        dense = build_context(bank, (27, 28, 29), (28,))
        self.assertIsNone(dense)
        single = build_context(bank, (28,), (28,))
        self.assertIsNone(single)

        edges = build_context(bank, (20, 28, 36), (20, 36))
        assert edges is not None
        self.assertEqual(edges.rows[0].ids, (20, 21, 22, 23, 24))
        self.assertEqual(edges.rows[1].ids, (32, 33, 34, 35, 36))

        present = (20, 23, 24, 26, 27, 28, 31, 32, 36)
        packed = replace(bank, latent=bank.latent[:, present], original_ids=present, total_frames=65)
        missing = build_context(packed, (20, 28, 36), (28,))
        assert missing is not None
        self.assertEqual(missing.rows[0].ids, (24, 26, 27, 28, 31, 32))
        self.assertEqual(missing.rows[0].times, (-0.5, -0.25, -0.125, 0, 0.375, 0.5))

    def test_overlap_uses_global_layout_and_depth_rebuilds(self):
        bank = _bank()
        global_ids = tuple(range(0, 33, 4))
        first = build_context(bank, global_ids, global_ids[:5])
        second = build_context(bank, global_ids, global_ids[3:8])
        assert first is not None and second is not None
        # Owner 12 is present in both windows. Its ownership comes from the
        # complete layout, so neither window boundary can change it.
        self.assertEqual(first.rows[3], second.rows[0])

        coarse = build_context(bank, (0, 8, 16, 24, 32), (8, 16, 24))
        fine = build_context(bank, global_ids, (8, 12, 16, 20, 24))
        assert coarse is not None and fine is not None
        coarse_16 = next(row for row in coarse.rows if row.owner == 16)
        fine_16 = next(row for row in fine.rows if row.owner == 16)
        self.assertEqual(coarse_16.ids, tuple(range(12, 21)))
        self.assertEqual(fine_16.ids, (14, 15, 16, 17, 18))
        self.assertNotEqual(coarse_16.times, fine_16.times)


if __name__ == "__main__":
    unittest.main()
