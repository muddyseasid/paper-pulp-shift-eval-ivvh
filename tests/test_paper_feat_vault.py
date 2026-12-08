import tempfile
import unittest
from pathlib import Path

from paper_pulp_feats.grammage_schema_bridge import GrammageSchemaBridgeService, SchemaBridgeCache
from paper_pulp_feats.mill_feat_audit import AuditSummaryCache, MillFeatAuditService
from paper_pulp_feats.paper_feat_vault import PaperFeatVaultService, StaleVersionError
from paper_pulp_feats.pulp_wal_db import PulpWalDatabase
from paper_pulp_feats.scanner_outage_mux import OutageMuxCache, ScannerOutageMuxService


def _seed_contract(target_gsm: float = 140.0) -> dict:
    return {
        "version": 1,
        "schema_generation": "v2_dewatering_operator",
        "max_scan_age_sec": 180,
        "default_target_grammage_gsm": target_gsm,
        "default_target_moisture_pct": 7.2,
        "dag_nodes": [
            {"name": "vacuum_drainage_factor", "depends_on": [], "operator": "vacuum_drainage", "params": {"min_consistency": 0.05}},
        ],
        "speed_tier_defaults": [
            {"tier_id": "MID_SPEED", "min_speed_m_min": 0.0, "max_speed_m_min": 3000.0, "grammage_gsm": target_gsm, "moisture_pct": 7.2},
        ],
    }


class TestPaperFeatVault(unittest.TestCase):
    def _build_vault(self, tmp_dir: str) -> tuple[PaperFeatVaultService, GrammageSchemaBridgeService, ScannerOutageMuxService, MillFeatAuditService]:
        db = PulpWalDatabase(Path(tmp_dir) / "vault.sqlite3")
        bridge = GrammageSchemaBridgeService(cache=SchemaBridgeCache())
        outage = ScannerOutageMuxService(cache=OutageMuxCache())
        audit = MillFeatAuditService(db=db, cache=AuditSummaryCache())
        vault = PaperFeatVaultService(
            db,
            bridge_service=bridge,
            outage_service=outage,
            audit_service=audit,
        )
        vault.bootstrap(_seed_contract(140.0))
        return vault, bridge, outage, audit

    def test_bootstrap_initializes_version_one_in_wal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault, _, _, _ = self._build_vault(tmp)
            state = vault.get_state()
            self.assertEqual(state.active_version, 1)
            self.assertEqual(len(state.versions), 1)
            self.assertEqual(len(state.config_hash), 64)

    def test_optimistic_publish_advances_version_and_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault, _, _, _ = self._build_vault(tmp)
            v1_hash = vault.get_state().config_hash
            res = vault.publish_contract(
                expected_version=1,
                new_contract=_seed_contract(155.0),
                author="chief_operator",
                reason="heavy_grade_shift",
            )
            self.assertEqual(res.record.version, 2)
            self.assertNotEqual(res.record.config_hash, v1_hash)
            self.assertEqual(vault.get_state().active_version, 2)

    def test_stale_version_publish_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault, _, _, _ = self._build_vault(tmp)
            vault.publish_contract(expected_version=1, new_contract=_seed_contract(150.0), author="op_a")
            with self.assertRaises(StaleVersionError) as ctx:
                vault.publish_contract(expected_version=1, new_contract=_seed_contract(160.0), author="op_b")
            self.assertEqual(ctx.exception.expected_version, 1)
            self.assertEqual(ctx.exception.actual_version, 2)
            self.assertEqual(vault.get_state().active_contract["default_target_grammage_gsm"], 150.0)

    def test_stale_version_rollback_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault, _, _, _ = self._build_vault(tmp)
            vault.publish_contract(expected_version=1, new_contract=_seed_contract(150.0))
            with self.assertRaises(StaleVersionError):
                vault.rollback_contract(expected_version=1, target_version=1)

    def test_publish_broadcasts_invalidation_to_three_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault, bridge, outage, audit = self._build_vault(tmp)
            state1 = vault.get_state()
            bridge.bridge_frame({"reel_id": "R1"}, state1.active_contract, config_hash=state1.config_hash)
            outage.resolve_outage({"reel_id": "R1", "wire_speed_m_min": 800.0, "decision_ts": "2026-11-18T08:30:00Z"}, [], [], state1.active_contract, config_hash=state1.config_hash)
            audit.verify_and_summarize(config_hash=state1.config_hash)

            res = vault.publish_contract(expected_version=1, new_contract=_seed_contract(165.0))
            new_hash = res.record.config_hash
            self.assertEqual(bridge.cache.active_config_hash, new_hash)
            self.assertEqual(outage.cache.active_config_hash, new_hash)
            self.assertEqual(audit.cache.active_config_hash, new_hash)
            self.assertEqual(res.evicted_counts["grammage_schema_bridge"], 1)
            self.assertEqual(res.evicted_counts["scanner_outage_mux"], 1)
            self.assertEqual(res.evicted_counts["mill_feat_audit"], 1)

    def test_rollback_restores_previous_contract_and_broadcasts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault, bridge, outage, audit = self._build_vault(tmp)
            v1_hash = vault.get_state().config_hash
            vault.publish_contract(expected_version=1, new_contract=_seed_contract(170.0))
            rb = vault.rollback_contract(expected_version=2, target_version=1, reason="revert_bad_grade")
            self.assertEqual(rb.record.version, 1)
            self.assertEqual(rb.record.config_hash, v1_hash)
            self.assertEqual(bridge.cache.active_config_hash, v1_hash)
            self.assertEqual(outage.cache.active_config_hash, v1_hash)
            self.assertEqual(audit.cache.active_config_hash, v1_hash)


if __name__ == "__main__":
    unittest.main()
