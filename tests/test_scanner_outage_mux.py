import unittest

from paper_pulp_feats.scanner_outage_mux import (
    OutageMuxCache,
    ScannerOutageMuxService,
    TIER_CREW_GRADE_BASELINE,
    TIER_RECENT_VALID_SCAN,
    TIER_SPEED_TIER_SAFE_DEFAULT,
)


def _contract() -> dict:
    return {
        "max_scan_age_sec": 180,
        "default_target_grammage_gsm": 140.0,
        "default_target_moisture_pct": 7.2,
        "speed_tier_defaults": [
            {"tier_id": "LOW_SPEED", "min_speed_m_min": 0.0, "max_speed_m_min": 700.0, "grammage_gsm": 142.0, "moisture_pct": 7.4},
            {"tier_id": "MID_SPEED", "min_speed_m_min": 700.0, "max_speed_m_min": 1050.0, "grammage_gsm": 115.0, "moisture_pct": 7.1},
            {"tier_id": "HIGH_SPEED", "min_speed_m_min": 1050.0, "max_speed_m_min": 3000.0, "grammage_gsm": 68.0, "moisture_pct": 6.8},
        ],
    }


class TestScannerOutageMux(unittest.TestCase):
    def test_tier1_recent_valid_scan_preferred(self) -> None:
        svc = ScannerOutageMuxService(cache=OutageMuxCache("h1"))
        req = {
            "reel_id": "R1",
            "machine_id": "PM-03",
            "shift_id": "SHIFT_A",
            "grade": "KRAFT_LINER_140",
            "wire_speed_m_min": 890.0,
            "decision_ts": "2026-11-18T08:30:00Z",
        }
        scans = [
            {"scan_id": "S_OLD", "machine_id": "PM-03", "scan_ts": "2026-11-18T08:28:00Z", "scanner_grammage_gsm": 139.0, "scanner_moisture_pct": 7.3, "quality_ok": True},
            {"scan_id": "S_NEW", "machine_id": "PM-03", "scan_ts": "2026-11-18T08:29:10Z", "scanner_grammage_gsm": 141.2, "scanner_moisture_pct": 7.1, "quality_ok": True},
        ]
        baselines = [
            {"baseline_id": "BL1", "machine_id": "PM-03", "shift_id": "SHIFT_A", "grade": "KRAFT_LINER_140", "grammage_gsm": 140.0, "moisture_pct": 7.2, "sample_count": 30}
        ]
        decision = svc.resolve_outage(req, scans, baselines, _contract(), config_hash="h1")
        self.assertEqual(decision.winning_tier, "RECENT_VALID_SCAN")
        self.assertEqual(decision.winning_priority, TIER_RECENT_VALID_SCAN)
        self.assertEqual(decision.winning_source_id, "S_NEW")

    def test_tier2_crew_grade_baseline_when_scans_stale_or_bad(self) -> None:
        svc = ScannerOutageMuxService(cache=OutageMuxCache("h1"))
        req = {
            "reel_id": "R2",
            "machine_id": "PM-03",
            "shift_id": "SHIFT_A",
            "grade": "KRAFT_LINER_140",
            "wire_speed_m_min": 890.0,
            "decision_ts": "2026-11-18T08:30:00Z",
        }
        scans = [
            {"scan_id": "S_BAD", "machine_id": "PM-03", "scan_ts": "2026-11-18T08:29:40Z", "scanner_grammage_gsm": 141.0, "scanner_moisture_pct": 7.0, "quality_ok": False},
            {"scan_id": "S_STALE", "machine_id": "PM-03", "scan_ts": "2026-11-18T08:25:00Z", "scanner_grammage_gsm": 139.0, "scanner_moisture_pct": 7.3, "quality_ok": True},
        ]
        baselines = [
            {"baseline_id": "BL_MATCH", "machine_id": "PM-03", "shift_id": "SHIFT_A", "grade": "KRAFT_LINER_140", "grammage_gsm": 140.4, "moisture_pct": 7.25, "sample_count": 48},
        ]
        decision = svc.resolve_outage(req, scans, baselines, _contract(), config_hash="h1")
        self.assertEqual(decision.winning_tier, "CREW_GRADE_BASELINE")
        self.assertEqual(decision.winning_priority, TIER_CREW_GRADE_BASELINE)
        self.assertEqual(decision.winning_source_id, "BL_MATCH")

    def test_tier3_speed_tier_safe_default_when_no_baseline(self) -> None:
        svc = ScannerOutageMuxService(cache=OutageMuxCache("h1"))
        req = {
            "reel_id": "R3",
            "machine_id": "PM-07",
            "shift_id": "SHIFT_B",
            "grade": "UNKNOWN_GRADE",
            "wire_speed_m_min": 1150.0,
            "decision_ts": "2026-11-18T08:30:00Z",
        }
        decision = svc.resolve_outage(req, [], [], _contract(), config_hash="h1")
        self.assertEqual(decision.winning_tier, "SPEED_TIER_SAFE_DEFAULT")
        self.assertEqual(decision.winning_priority, TIER_SPEED_TIER_SAFE_DEFAULT)
        self.assertEqual(decision.winning_source_id, "HIGH_SPEED")
        self.assertEqual(decision.grammage_gsm, 68.0)

    def test_order_independent_priority_arbitration(self) -> None:
        svc = ScannerOutageMuxService(cache=OutageMuxCache("h1"))
        req = {
            "reel_id": "R4",
            "machine_id": "PM-03",
            "shift_id": "SHIFT_A",
            "grade": "KRAFT_LINER_140",
            "wire_speed_m_min": 890.0,
            "decision_ts": "2026-11-18T08:30:00Z",
        }
        scans = [
            {"scan_id": "S_1", "machine_id": "PM-03", "scan_ts": "2026-11-18T08:28:10Z", "scanner_grammage_gsm": 139.0, "scanner_moisture_pct": 7.3, "quality_ok": True},
            {"scan_id": "S_2", "machine_id": "PM-03", "scan_ts": "2026-11-18T08:29:15Z", "scanner_grammage_gsm": 141.5, "scanner_moisture_pct": 7.1, "quality_ok": True},
        ]
        baselines = [
            {"baseline_id": "BL_A", "machine_id": "PM-03", "shift_id": "SHIFT_A", "grade": "KRAFT_LINER_140", "grammage_gsm": 140.0, "moisture_pct": 7.2, "sample_count": 20},
            {"baseline_id": "BL_B", "machine_id": "PM-03", "shift_id": "SHIFT_A", "grade": "KRAFT_LINER_140", "grammage_gsm": 140.4, "moisture_pct": 7.25, "sample_count": 50},
        ]
        d1 = svc.resolve_outage(req, scans, baselines, _contract(), config_hash="h1")
        d2 = svc.resolve_outage(req, list(reversed(scans)), list(reversed(baselines)), _contract(), config_hash="h1")
        self.assertEqual(d1.winning_source_id, d2.winning_source_id)
        self.assertEqual(d1.grammage_gsm, d2.grammage_gsm)
        self.assertEqual(d1.moisture_pct, d2.moisture_pct)

    def test_future_scan_rejected_from_tier1(self) -> None:
        svc = ScannerOutageMuxService(cache=OutageMuxCache("h1"))
        req = {
            "reel_id": "R5",
            "machine_id": "PM-03",
            "shift_id": "SHIFT_A",
            "grade": "KRAFT_LINER_140",
            "wire_speed_m_min": 890.0,
            "decision_ts": "2026-11-18T08:30:00Z",
        }
        scans = [
            {"scan_id": "S_FUTURE", "machine_id": "PM-03", "scan_ts": "2026-11-18T08:31:00Z", "scanner_grammage_gsm": 150.0, "scanner_moisture_pct": 8.0, "quality_ok": True},
        ]
        decision = svc.resolve_outage(req, scans, [], _contract(), config_hash="h1")
        self.assertEqual(decision.winning_tier, "SPEED_TIER_SAFE_DEFAULT")

    def test_config_hash_invalidation_clears_outage_cache(self) -> None:
        svc = ScannerOutageMuxService(cache=OutageMuxCache("h1"))
        req = {"reel_id": "R6", "machine_id": "PM-09", "wire_speed_m_min": 650.0, "decision_ts": "2026-11-18T08:30:00Z"}
        c1 = _contract()
        d1 = svc.resolve_outage(req, [], [], c1, config_hash="h1")
        self.assertFalse(d1.cache_hit)
        self.assertTrue(svc.resolve_outage(req, [], [], c1, config_hash="h1").cache_hit)

        evicted = svc.invalidate_cache("h2", reason="tier_update")
        self.assertEqual(evicted, 1)
        c2 = _contract()
        c2["speed_tier_defaults"][0]["grammage_gsm"] = 148.0
        d2 = svc.resolve_outage(req, [], [], c2, config_hash="h2")
        self.assertFalse(d2.cache_hit)
        self.assertEqual(d2.grammage_gsm, 148.0)


if __name__ == "__main__":
    unittest.main()
