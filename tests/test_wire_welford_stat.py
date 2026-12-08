import math
import unittest

from paper_pulp_feats.wire_welford_stat import (
    WelfordAccumulator,
    WireWelfordStatService,
    merge_accumulators,
    safe_z_score,
    two_pass_reference,
)


class TestWireWelfordStat(unittest.TestCase):
    def test_large_constant_offset_and_zero_variance(self) -> None:
        offset = 1.0e7
        values = [offset + 1e-4, offset + 2e-4, offset + 3e-4, offset + 4e-4]
        acc = WelfordAccumulator(eps=1e-8)
        acc.update_many(values)
        self.assertGreaterEqual(acc.population_variance, 0.0)
        self.assertFalse(math.isnan(acc.std_safe))

        const_acc = WelfordAccumulator(eps=1e-8)
        const_acc.update_many([offset, offset, offset, offset])
        self.assertEqual(const_acc.population_variance, 0.0)
        self.assertAlmostEqual(const_acc.std_safe, 1e-4, places=12)
        self.assertEqual(const_acc.normalize(offset), 0.0)
        self.assertEqual(safe_z_score(offset, offset, 0.0, eps=1e-8), 0.0)

    def test_matches_two_pass_fp64_reference(self) -> None:
        values = [1e6 + 0.0012, 1e6 - 0.0008, 1e6 + 0.0025, 1e6 - 0.0019, 1e6 + 0.0003]
        acc = WelfordAccumulator()
        acc.update_many(values)
        ref_mean, ref_var = two_pass_reference(values)
        self.assertLess(abs(acc.mean - ref_mean), 1e-9)
        self.assertLess(abs(acc.population_variance - ref_var), 1e-9)

    def test_chan_parallel_merge_matches_single_pass(self) -> None:
        all_vals = [-28.1, -29.4, -31.0, -27.5, -30.2, -28.8, -29.9]
        full = WelfordAccumulator()
        full.update_many(all_vals)

        left = WelfordAccumulator()
        left.update_many(all_vals[:3])
        right = WelfordAccumulator()
        right.update_many(all_vals[3:])
        merged = merge_accumulators(left, right)

        self.assertEqual(merged.count, full.count)
        self.assertLess(abs(merged.mean - full.mean), 1e-12)
        self.assertLess(abs(merged.population_variance - full.population_variance), 1e-12)

    def test_empty_and_single_element_streams_safe(self) -> None:
        empty = WelfordAccumulator()
        self.assertEqual(empty.population_variance, 0.0)
        self.assertEqual(empty.sample_variance, 0.0)
        self.assertEqual(empty.normalize(5.0), 0.0)

        single = WelfordAccumulator()
        single.update(-29.5)
        self.assertEqual(single.population_variance, 0.0)
        self.assertEqual(single.sample_variance, 0.0)
        self.assertEqual(single.normalize(-29.5), 0.0)

    def test_non_finite_value_raises_value_error(self) -> None:
        acc = WelfordAccumulator()
        with self.assertRaises(ValueError):
            acc.update(float("nan"))
        with self.assertRaises(ValueError):
            acc.update(float("inf"))

    def test_stream_service_computes_z_features_and_volatility(self) -> None:
        svc = WireWelfordStatService(eps=1e-8)
        events = [
            {
                "reel_id": "R1",
                "event_ts": "2026-11-18T08:00:00Z",
                "headbox_consistency_pct": 0.85,
                "vacuum_box_kpa": -29.0,
                "nip_line_pressure_kn_m": 68.0,
                "sheet_dryness_pct": 43.0,
                "wire_speed_m_min": 890.0,
            },
            {
                "reel_id": "R1",
                "event_ts": "2026-11-18T08:01:00Z",
                "headbox_consistency_pct": 0.85,
                "vacuum_box_kpa": -31.0,
                "nip_line_pressure_kn_m": 68.0,
                "sheet_dryness_pct": 43.0,
                "wire_speed_m_min": 890.0,
            },
        ]
        res = svc.summarize_stream(events)
        self.assertTrue(res.summaries["headbox_consistency_pct"].zero_variance_flag)
        self.assertFalse(res.summaries["vacuum_box_kpa"].zero_variance_flag)
        self.assertGreater(res.dewatering_volatility_index, 0.0)
        self.assertEqual(res.normalized_events[0]["z_features"]["headbox_consistency_pct_z"], 0.0)


if __name__ == "__main__":
    unittest.main()
