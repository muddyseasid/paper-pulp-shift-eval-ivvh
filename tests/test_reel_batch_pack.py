import unittest

from paper_pulp_feats.reel_batch_pack import (
    PACKED_CHANNELS,
    ReelBatchPackService,
    pack_and_infer_batch,
    verify_batch_invariance,
)


def _frame(consistency: float, vacuum: float, nip: float, dryness: float, speed: float, **extra) -> dict:
    row = {
        "headbox_consistency_pct": consistency,
        "vacuum_box_kpa": vacuum,
        "nip_line_pressure_kn_m": nip,
        "sheet_dryness_pct": dryness,
        "wire_speed_m_min": speed,
    }
    row.update(extra)
    return row


class TestReelBatchPack(unittest.TestCase):
    def test_batch_invariance_under_mixed_padding(self) -> None:
        sequences = [
            ("REEL-SHORT", [_frame(0.84, -29.0, 68.0, 43.0, 890.0)]),
            (
                "REEL-LONG",
                [
                    _frame(0.88, -26.5, 64.0, 41.2, 910.0),
                    _frame(0.89, -25.8, 63.5, 40.9, 915.0),
                    _frame(0.90, -25.0, 63.0, 40.5, 920.0),
                    _frame(0.87, -26.0, 64.5, 41.0, 912.0),
                ],
            ),
        ]
        check = verify_batch_invariance(sequences, tolerance=1e-6)
        self.assertTrue(check["passed"])
        self.assertLess(check["max_abs_diff"], 1e-6)

    def test_batch_invariance_with_missing_channel_frames(self) -> None:
        sequences = [
            (
                "REEL-A",
                [
                    _frame(0.85, -28.0, 66.0, 42.5, 880.0),
                    {"headbox_consistency_pct": 0.85, "vacuum_box_kpa": None, "nip_line_pressure_kn_m": 66.0, "sheet_dryness_pct": 42.5, "wire_speed_m_min": 880.0},
                ],
            ),
            (
                "REEL-B",
                [
                    _frame(0.80, -31.0, 70.0, 44.0, 850.0),
                    _frame(0.81, -30.5, 69.5, 43.8, 855.0),
                    _frame(0.82, -30.0, 69.0, 43.5, 860.0),
                ],
            ),
        ]
        check = verify_batch_invariance(sequences, tolerance=1e-6)
        self.assertTrue(check["passed"])
        batch_vecs = {v.reel_id: v for v in pack_and_infer_batch(sequences, pad_to_len=12)}
        self.assertEqual(batch_vecs["REEL-A"].valid_steps, 1)
        self.assertEqual(batch_vecs["REEL-A"].padded_steps, 11)

    def test_explicit_valid_mask_zero_excluded(self) -> None:
        frames = [
            _frame(0.85, -28.0, 66.0, 42.5, 880.0, valid_mask=1),
            _frame(9.99, -99.0, 290.0, 99.0, 2400.0, valid_mask=0),
        ]
        vec = pack_and_infer_batch([("REEL-MASK", frames)])[0]
        self.assertEqual(vec.valid_steps, 1)
        self.assertAlmostEqual(vec.channel_means["headbox_consistency_pct"], 0.85, places=9)

    def test_all_masked_reel_returns_safe_status(self) -> None:
        frames = [_frame(0.85, -28.0, 66.0, 42.5, 880.0, valid_mask=0)]
        vec = pack_and_infer_batch([("REEL-EMPTY", frames)])[0]
        self.assertEqual(vec.status, "EMPTY_REEL_ALL_MASKED")
        self.assertEqual(vec.valid_steps, 0)
        self.assertEqual(vec.break_risk_prob, 0.5)

    def test_batch_eight_matches_single_reel_outputs(self) -> None:
        sequences = []
        for idx in range(8):
            seq_len = (idx % 4) + 1
            frames = [
                _frame(0.80 + idx * 0.01, -28.0 - step, 65.0 + idx, 42.0 - step * 0.2, 870.0 + idx * 10)
                for step in range(seq_len)
            ]
            sequences.append((f"REEL-B{idx}", frames))
        check = verify_batch_invariance(sequences, tolerance=1e-6)
        self.assertEqual(check["reels_checked"], 8)
        self.assertTrue(check["passed"])
        self.assertLess(check["max_abs_diff"], 1e-6)

    def test_independent_reel_isolation_prevents_cross_contamination(self) -> None:
        svc = ReelBatchPackService()
        target_ev = {"reel_id": "TARGET", **_frame(0.84, -29.0, 68.0, 43.0, 890.0)}
        extreme_other = [
            {"reel_id": "EXTREME", **_frame(4.5, -80.0, 250.0, 12.0, 2100.0)} for _ in range(5)
        ]
        single_rep = svc.pack_events([target_ev])
        mixed_rep = svc.pack_events([target_ev] + extreme_other, pad_to_len=10)
        v_single = single_rep.reel_vectors[0]
        v_mixed = next(v for v in mixed_rep.reel_vectors if v.reel_id == "TARGET")
        for ch in PACKED_CHANNELS:
            self.assertLess(abs(v_single.channel_means[ch] - v_mixed.channel_means[ch]), 1e-12)
        self.assertLess(abs(v_single.break_risk_prob - v_mixed.break_risk_prob), 1e-12)


if __name__ == "__main__":
    unittest.main()
