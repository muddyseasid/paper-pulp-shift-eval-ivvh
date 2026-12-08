import copy
import unittest

from paper_pulp_feats.pulp_stream_guard import guard_pulp_stream


def _make_event(
    reel_id: str,
    event_ts: str,
    consistency: float = 0.85,
    vacuum: float = -29.0,
    nip: float = 68.0,
    dryness: float = 43.0,
    speed: float = 890.0,
    **extra,
) -> dict:
    base = {
        "reel_id": reel_id,
        "machine_id": "PM-03",
        "grade": "KRAFT_LINER_140",
        "shift_id": "SHIFT_A",
        "event_ts": event_ts,
        "headbox_consistency_pct": consistency,
        "vacuum_box_kpa": vacuum,
        "nip_line_pressure_kn_m": nip,
        "sheet_dryness_pct": dryness,
        "wire_speed_m_min": speed,
    }
    base.update(extra)
    return base


class TestPulpStreamGuard(unittest.TestCase):
    def test_causal_cutoff_rejects_future_events(self) -> None:
        events = [
            _make_event("R1", "2026-11-18T08:29:00Z"),
            _make_event("R1", "2026-11-18T08:30:00Z"),
            _make_event("R1", "2026-11-18T08:30:01Z"),
        ]
        guarded = guard_pulp_stream(events, "2026-11-18T08:30:00Z")
        self.assertEqual(guarded.summary_counts["accepted"], 2)
        self.assertEqual(guarded.summary_counts["future_events_dropped"], 1)
        self.assertEqual([e.event_ts for e in guarded.events], ["2026-11-18T08:29:00Z", "2026-11-18T08:30:00Z"])

    def test_future_event_and_label_leakage_isolated(self) -> None:
        events = [
            _make_event(
                "R1",
                "2026-11-18T08:25:00Z",
                sheet_break_label=1,
                future_break_within_15m=1,
                lab_reel_burst_kpa=405.0,
                label_ts="2026-11-18T08:45:00Z",
            )
        ]
        guarded = guard_pulp_stream(events, "2026-11-18T08:30:00Z")
        self.assertEqual(guarded.summary_counts["accepted"], 1)
        self.assertEqual(guarded.summary_counts["future_labels_stripped"], 1)
        d = guarded.events[0].to_dict()
        self.assertNotIn("sheet_break_label", d)
        self.assertNotIn("future_break_within_15m", d)
        self.assertNotIn("lab_reel_burst_kpa", d)
        self.assertEqual(guarded.quarantined[0].reason_code, "QUARANTINE_FUTURE_LABEL")

    def test_modifying_future_events_preserves_history(self) -> None:
        history = [_make_event("R1", "2026-11-18T08:20:00Z", vacuum=-30.0)]
        stream_a = history + [_make_event("R1", "2026-11-18T08:35:00Z", vacuum=-10.0, sheet_break_label=1)]
        stream_b = copy.deepcopy(history) + [
            _make_event("R1", "2026-11-18T08:35:00Z", vacuum=-45.0, sheet_break_label=0),
            _make_event("R2", "2026-11-18T08:40:00Z", dryness=20.0),
        ]
        res_a = guard_pulp_stream(stream_a, "2026-11-18T08:30:00Z")
        res_b = guard_pulp_stream(stream_b, "2026-11-18T08:30:00Z")
        self.assertEqual(res_a.events, res_b.events)

    def test_timezone_offset_normalized_to_utc(self) -> None:
        # 16:28+08:00 == 08:28Z (accepted), 16:31+08:00 == 08:31Z (rejected)
        events = [
            _make_event("R1", "2026-11-18T16:28:00+08:00"),
            _make_event("R1", "2026-11-18T16:31:00+08:00"),
        ]
        guarded = guard_pulp_stream(events, "2026-11-18T08:30:00Z")
        self.assertEqual(len(guarded.events), 1)
        self.assertEqual(guarded.events[0].event_ts, "2026-11-18T16:28:00+08:00")

    def test_out_of_bounds_and_nan_sensors_quarantined(self) -> None:
        events = [
            _make_event("R1", "2026-11-18T08:20:00Z", consistency=-0.2),
            _make_event("R2", "2026-11-18T08:21:00Z", dryness=float("nan")),
            _make_event("R3", "2026-11-18T08:22:00Z"),
        ]
        guarded = guard_pulp_stream(events, "2026-11-18T08:30:00Z")
        self.assertEqual(guarded.summary_counts["accepted"], 1)
        self.assertEqual(guarded.summary_counts["invalid_bounds_dropped"], 2)
        self.assertEqual(guarded.events[0].reel_id, "R3")

    def test_duplicate_reel_timestamp_deduplicated(self) -> None:
        events = [
            _make_event("R1", "2026-11-18T08:20:00Z", dryness=42.0),
            _make_event("R1", "2026-11-18T16:20:00+08:00", dryness=43.0),
        ]
        guarded = guard_pulp_stream(events, "2026-11-18T08:30:00Z")
        self.assertEqual(len(guarded.events), 1)
        self.assertEqual(guarded.summary_counts["duplicates_dropped"], 1)


if __name__ == "__main__":
    unittest.main()
