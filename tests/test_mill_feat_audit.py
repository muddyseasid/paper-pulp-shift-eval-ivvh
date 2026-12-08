import json
import tempfile
import unittest
from pathlib import Path

from paper_pulp_feats.mill_feat_audit import (
    AuditSummaryCache,
    MillFeatAuditService,
    verify_hash_chain,
)
from paper_pulp_feats.pulp_wal_db import PulpWalDatabase


class TestMillFeatAudit(unittest.TestCase):
    def test_hash_chain_append_and_verify_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = PulpWalDatabase(Path(tmp) / "audit.sqlite3")
            svc = MillFeatAuditService(db=db, cache=AuditSummaryCache("h1"))
            svc.record_event("EXTRACT", "shift_lead", "h1", {"reel": "R1"})
            svc.record_event("FALLBACK", "shift_lead", "h1", {"tier": "CREW_GRADE_BASELINE"})
            summary = svc.verify_and_summarize(config_hash="h1")
            self.assertTrue(summary["verification"]["valid"])
            self.assertEqual(summary["verification"]["total_entries"], 2)

    def test_hash_chain_detects_payload_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = PulpWalDatabase(Path(tmp) / "audit.sqlite3")
            svc = MillFeatAuditService(db=db)
            svc.record_event("EXTRACT", "shift_lead", "h1", {"reel": "R1"})
            svc.record_event("PUBLISH", "engineer", "h2", {"version": 2})

            with db.immediate_tx() as conn:
                conn.execute(
                    "UPDATE audit_chain_entries SET payload_json = ? WHERE seq = 1;",
                    ('{"reel":"TAMPERED"}',),
                )
            entries = svc.load_entries()
            res = verify_hash_chain(entries)
            self.assertFalse(res.valid)
            self.assertEqual(res.broken_seq, 1)

    def test_hash_chain_detects_broken_prev_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = PulpWalDatabase(Path(tmp) / "audit.sqlite3")
            svc = MillFeatAuditService(db=db)
            svc.record_event("E1", "op", "h1", {"step": 1})
            svc.record_event("E2", "op", "h1", {"step": 2})

            with db.immediate_tx() as conn:
                conn.execute("UPDATE audit_chain_entries SET prev_hash = ? WHERE seq = 2;", ("f" * 64,))
            res = verify_hash_chain(svc.load_entries())
            self.assertFalse(res.valid)
            self.assertEqual(res.broken_seq, 2)

    def test_atomic_export_and_unwritable_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = PulpWalDatabase(Path(tmp) / "audit.sqlite3")
            svc = MillFeatAuditService(db=db)
            svc.record_event("DEMO", "op", "h1", {"ok": True})

            good_path = Path(tmp) / "exports" / "chain.json"
            ok_out = svc.export_chain(good_path, config_hash="h1")
            self.assertFalse(ok_out.degraded)
            self.assertEqual(ok_out.reason_code, "EXPORT_OK")
            self.assertTrue(good_path.is_file())
            loaded = json.loads(good_path.read_text(encoding="utf-8"))
            self.assertTrue(loaded["verification"]["valid"])

            bad_path = Path("/dev/null/blocked_dir/chain.json")
            fallback_dir = Path(tmp) / "fallback_exports"
            fb_out = svc.export_chain(bad_path, config_hash="h1", fallback_dir=fallback_dir)
            self.assertTrue(fb_out.degraded)
            self.assertEqual(fb_out.reason_code, "AUDIT_EXPORT_PATH_FALLBACK")
            self.assertTrue(Path(fb_out.exported_path).is_file())

    def test_summary_cache_invalidated_on_config_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = PulpWalDatabase(Path(tmp) / "audit.sqlite3")
            svc = MillFeatAuditService(db=db, cache=AuditSummaryCache("h1"))
            svc.record_event("E1", "op", "h1", {"v": 1})
            s1 = svc.verify_and_summarize(config_hash="h1")
            s2 = svc.verify_and_summarize(config_hash="h1")
            self.assertFalse(s1["cache_hit"])
            self.assertTrue(s2["cache_hit"])

            svc.invalidate_cache("h2", reason="contract_publish")
            s3 = svc.verify_and_summarize(config_hash="h2")
            self.assertFalse(s3["cache_hit"])
            self.assertEqual(s3["config_hash"], "h2")

    def test_audit_service_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "persist.sqlite3"
            svc1 = MillFeatAuditService(db=PulpWalDatabase(db_file))
            svc1.record_event("BOOT", "sys", "h1", {"v": 1})

            svc2 = MillFeatAuditService(db=PulpWalDatabase(db_file))
            summary = svc2.verify_and_summarize(config_hash="h1")
            self.assertEqual(summary["verification"]["total_entries"], 1)
            self.assertTrue(summary["verification"]["valid"])


if __name__ == "__main__":
    unittest.main()
