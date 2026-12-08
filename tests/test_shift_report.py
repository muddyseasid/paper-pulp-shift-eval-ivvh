"""Tests for the shift paper-break report pairing, release gates, and version lifecycle."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from paper_pulp_feats.cli import main as cli_main
from paper_pulp_feats.mill_feat_audit import AuditSummaryCache, MillFeatAuditService, verify_hash_chain
from paper_pulp_feats.pulp_wal_db import PulpWalDatabase
from paper_pulp_feats.server import create_server
from paper_pulp_feats.shift_report import (
    InMemoryShiftReportPublisher,
    ShiftBreakReportService,
    ShiftReleasePolicy,
    ShiftReportNotAuditedError,
    ShiftReportPublishFailedError,
    ShiftReportInputError,
    build_shift_report,
    pair_shift_records,
    wilson_interval,
)
from paper_pulp_feats.shift_report.errors import StaleReportPointerError
from paper_pulp_feats.pulp_workflow import PulpFeatureWorkspace, default_project_root

SHIFT_KEY = "PM-03|SHIFT_A|2026-12-08"


def _pred(reel: str, prob: float, *, shift: str = "SHIFT_A", grade: str = "KRAFT_LINER_140") -> dict:
    return {"reel_id": reel, "shift_id": shift, "grade": grade, "pred_prob": prob}


def _insp(reel: str, label: int, *, shift: str = "SHIFT_A", result: str | None = None) -> dict:
    rec = {"reel_id": reel, "shift_id": shift, "label": label}
    if result is not None:
        rec["inspection_result"] = result
    return rec


def _scenario_doc() -> dict:
    return json.loads(
        (default_project_root() / "sample_data" / "shift_break_report.json").read_text(encoding="utf-8")
    )


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestPairingContract(unittest.TestCase):
    def test_pairs_only_same_shift_and_same_reel(self) -> None:
        pairing = pair_shift_records(
            shift_key=SHIFT_KEY,
            target_shift_id="SHIFT_A",
            predictions=[
                _pred("R1", 0.9),
                _pred("R2", 0.1),
                _pred("R3", 0.2, shift="SHIFT_B"),
            ],
            inspections=[
                _insp("R1", 1),
                _insp("R2", 0),
                _insp("R3", 1, shift="SHIFT_B"),
                _insp("R9", 0),  # orphan in target shift
            ],
            prob_threshold=0.5,
        )
        self.assertEqual({p.reel_id for p in pairing.pairs}, {"R1", "R2"})
        self.assertEqual(pairing.pairs[0].verdict, "TP")
        self.assertEqual(pairing.pairs[1].verdict, "TN")
        # Same reel id but different shift must not pair with SHIFT_A.
        self.assertEqual([p.reel_id for p in pairing.pending_inspections], [])
        excluded_kinds = {(e.reel_id, e.shift_id, e.kind) for e in pairing.excluded_other_shift}
        self.assertIn(("R3", "SHIFT_B", "prediction"), excluded_kinds)
        self.assertIn(("R3", "SHIFT_B", "inspection"), excluded_kinds)
        self.assertEqual([o.reel_id for o in pairing.orphan_inspections], ["R9"])

    def test_missing_inspection_is_pending_and_never_negative(self) -> None:
        pairing = pair_shift_records(
            shift_key=SHIFT_KEY,
            target_shift_id="SHIFT_A",
            predictions=[_pred("R1", 0.05), _pred("R2", 0.95)],
            inspections=[_insp("R2", 1)],
            prob_threshold=0.5,
        )
        self.assertEqual(len(pairing.pairs), 1)
        pending = pairing.pending_inspections
        self.assertEqual([p.reel_id for p in pending], ["R1"])
        self.assertEqual(pending[0].reason_code, "MISSING_INSPECTION")
        # The low-score outstanding reel must not become a TN in metrics.
        report = build_shift_report(
            shift_key=SHIFT_KEY,
            machine_id="PM-03",
            shift_id="SHIFT_A",
            shift_date="2026-12-08",
            predictions=[_pred("R1", 0.05), _pred("R2", 0.95)],
            inspections=[_insp("R2", 1)],
            prob_threshold=0.5,
        )
        ev = report["paired_evaluation"]
        self.assertEqual(ev["total_samples"], 1)
        self.assertEqual(ev["tn"], 0)
        self.assertEqual(ev["tp"], 1)
        self.assertEqual(report["coverage"]["coverage_ratio"], 0.5)
        self.assertEqual(report["maturity"], "INTERIM")

    def test_pending_result_token_keeps_reel_off_negative_counts(self) -> None:
        pairing = pair_shift_records(
            shift_key=SHIFT_KEY,
            target_shift_id="SHIFT_A",
            predictions=[_pred("R1", 0.9)],
            inspections=[{"reel_id": "R1", "shift_id": "SHIFT_A", "inspection_result": "待回检"}],
            prob_threshold=0.5,
        )
        self.assertEqual(pairing.pairs, ())
        self.assertEqual(pairing.pending_inspections[0].reason_code, "INSPECTION_RESULT_PENDING")

    def test_chinese_and_boolean_labels_resolve(self) -> None:
        from paper_pulp_feats.shift_report.pairing import resolve_inspection_label

        self.assertEqual(resolve_inspection_label({"label": "断纸确认"})[0], 1)
        self.assertEqual(resolve_inspection_label({"inspection_result": "无断纸"})[0], 0)
        self.assertEqual(resolve_inspection_label({"break_confirmed": True})[0], 1)
        self.assertIsNone(resolve_inspection_label({"inspection_result": "PENDING"})[0])
        with self.assertRaises(ShiftReportInputError):
            resolve_inspection_label({"inspection_result": "UNKNOWN_VERDICT_X"})

    def test_missing_reel_id_is_rejected(self) -> None:
        with self.assertRaises(ShiftReportInputError):
            pair_shift_records(
                shift_key=SHIFT_KEY,
                target_shift_id="SHIFT_A",
                predictions=[{"pred_prob": 0.9}],
                inspections=[],
                prob_threshold=0.5,
            )

    def test_wilson_interval_bounds_and_empty(self) -> None:
        low, high = wilson_interval(2, 3)
        self.assertIsNotNone(low)
        self.assertIsNotNone(high)
        self.assertLess(low, 2 / 3)
        self.assertGreater(high, 2 / 3)
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(high, 1.0)
        self.assertEqual(wilson_interval(0, 0), (None, None))


class TestScenarioReportDecisions(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = _scenario_doc()
        self.policy = ShiftReleasePolicy.from_dict(self.doc["release_policy"])

    def _build(self, phase: str) -> dict:
        inspections = list(self.doc["inspections"])
        if phase == "final":
            inspections += list(self.doc["late_inspections"])
        return build_shift_report(
            shift_key=SHIFT_KEY,
            machine_id=self.doc["machine_id"],
            shift_id=self.doc["shift_id"],
            shift_date=self.doc["shift_date"],
            predictions=self.doc["predictions"],
            inspections=inspections,
            prob_threshold=self.doc["prob_threshold"],
            policy=self.policy,
            generated_at="2026-12-08T18:30:00Z",
        )

    def test_handover_report_publishes_facts_but_holds_threshold_basis(self) -> None:
        rep = self._build("handover")
        self.assertEqual(rep["maturity"], "INTERIM")
        self.assertEqual(rep["counts"]["paired_total"], 9)
        self.assertEqual(rep["counts"]["pending_inspection_total"], 5)
        self.assertEqual(rep["coverage"]["coverage_ratio"], round(9 / 14, 8))

        ev = rep["paired_evaluation"]
        self.assertEqual((ev["tp"], ev["fp"], ev["tn"], ev["fn"]), (2, 2, 4, 1))
        self.assertAlmostEqual(ev["recall"], 2 / 3, places=6)
        # The one early-confirmed miss is immediately actionable.
        self.assertEqual([r["reel_id"][-2:] for r in rep["confirmed_missed_breaks"]], ["03"])
        pending_ids = [p["reel_id"][-2:] for p in rep["pairing"]["pending_inspections"]]
        self.assertEqual(pending_ids, ["10", "11", "12", "13", "14"])

        states = {d["key"]: d for d in rep["release_decisions"]}
        self.assertEqual(states["verified_missed_breaks"]["state"], "CLEARED")
        self.assertEqual(states["pending_inspection_worklist"]["state"], "CLEARED")
        self.assertEqual(states["interim_recall_metric"]["state"], "CLEARED_PROVISIONAL")
        self.assertEqual(states["threshold_adjustment_basis"]["state"], "HELD")
        review = rep["threshold_review"]
        self.assertEqual(review["verdict"], "HOLD_PENDING_INSPECTION")
        self.assertFalse(review["eligible_as_threshold_basis"])
        self.assertIn("PENDING_INSPECTIONS_REMAINING", review["gate_failures"])
        # Selection-bias warning is present while inspections are incomplete.
        self.assertIn("EARLY_RETURN_SELECTION_BIAS", [h["code"] for h in review["advisory_hints"]])
        # The handover recall CI is wide because only 3 verified breaks exist.
        self.assertLess(rep["recall_uncertainty"]["recall_wilson_lower"], 0.3)

    def test_final_report_revises_recall_down_and_clears_threshold_basis(self) -> None:
        rep = self._build("final")
        self.assertEqual(rep["maturity"], "FINAL")
        self.assertEqual(rep["counts"]["paired_total"], 14)
        self.assertEqual(rep["counts"]["pending_inspection_total"], 0)
        self.assertEqual(rep["counts"]["unmatched_inspection_total"], 1)

        ev = rep["paired_evaluation"]
        self.assertEqual((ev["tp"], ev["fp"], ev["tn"], ev["fn"]), (2, 3, 5, 4))
        self.assertAlmostEqual(ev["recall"], 1 / 3, places=6)
        # Late arrivals revealed three additional misses the early subset hid.
        self.assertEqual(
            sorted(r["reel_id"][-2:] for r in rep["confirmed_missed_breaks"]),
            ["03", "10", "11", "12"],
        )
        review = rep["threshold_review"]
        self.assertEqual(review["verdict"], "READY_FINAL")
        self.assertTrue(review["eligible_as_threshold_basis"])
        self.assertEqual(review["gate_failures"], [])
        # Reel 12 at 0.47 is the near-threshold miss a lowering could recover.
        near = review["near_threshold_missed_reels"]
        self.assertEqual(len(near), 1)
        self.assertTrue(near[0]["reel_id"].endswith("-12"))
        self.assertAlmostEqual(near[0]["gap_to_threshold"], 0.03, places=8)
        states = {d["key"]: d["state"] for d in rep["release_decisions"]}
        self.assertEqual(states["threshold_adjustment_basis"], "CLEARED")
        self.assertEqual(states["pending_inspection_worklist"], "NOT_PRESENT")
        self.assertEqual(states["unmatched_inspection_list"], "CLEARED")

    def test_interim_threshold_basis_can_be_provisionally_cleared_with_permissive_policy(self) -> None:
        policy = ShiftReleasePolicy(
            min_paired_reels=2,
            min_verified_breaks=2,
            min_coverage_for_interim=0.5,
            allow_interim_threshold_basis=True,
        )
        rep = build_shift_report(
            shift_key="K|S|D",
            machine_id="K",
            shift_id="S",
            shift_date="D",
            predictions=[_pred("R1", 0.9, shift="S"), _pred("R2", 0.8, shift="S"), _pred("R3", 0.1, shift="S")],
            inspections=[_insp("R1", 1, shift="S"), _insp("R2", 1, shift="S")],
            prob_threshold=0.5,
            policy=policy,
        )
        decision = next(d for d in rep["release_decisions"] if d["key"] == "threshold_adjustment_basis")
        self.assertEqual(decision["state"], "CLEARED_PROVISIONAL")
        self.assertEqual(rep["threshold_review"]["verdict"], "READY_INTERIM")

    def test_final_but_too_few_breaks_holds_threshold_basis(self) -> None:
        policy = ShiftReleasePolicy(min_paired_reels=5, min_verified_breaks=3)
        rep = build_shift_report(
            shift_key="K|S|D",
            machine_id="K",
            shift_id="S",
            shift_date="D",
            predictions=[_pred("R1", 0.9, shift="S"), _pred("R2", 0.1, shift="S"), _pred("R3", 0.1, shift="S")],
            inspections=[_insp("R1", 1, shift="S"), _insp("R2", 0, shift="S"), _insp("R3", 0, shift="S")],
            prob_threshold=0.5,
            policy=policy,
        )
        review = rep["threshold_review"]
        self.assertEqual(review["verdict"], "INSUFFICIENT_VERIFIED_SAMPLE")
        self.assertFalse(review["eligible_as_threshold_basis"])
        self.assertIn("VERIFIED_BREAKS_BELOW_MIN", review["gate_failures"])

    def test_no_verified_breaks_makes_recall_unevaluable(self) -> None:
        rep = build_shift_report(
            shift_key="K|S|D",
            machine_id="K",
            shift_id="S",
            shift_date="D",
            predictions=[_pred("R1", 0.9, shift="S"), _pred("R2", 0.1, shift="S")],
            inspections=[_insp("R1", 0, shift="S"), _insp("R2", 0, shift="S")],
            prob_threshold=0.5,
        )
        self.assertIsNone(rep["paired_evaluation"]["recall"])
        self.assertEqual(rep["threshold_review"]["verdict"], "NOT_EVALUABLE_NO_VERIFIED_BREAKS")


class TestReportVersionLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db = PulpWalDatabase(self.tmp / "shift.sqlite3")
        self.audit = MillFeatAuditService(db=self.db, cache=AuditSummaryCache())
        self.publisher = InMemoryShiftReportPublisher()
        self.svc = ShiftBreakReportService(
            self.db, audit_service=self.audit, publisher=self.publisher
        )
        self.doc = _scenario_doc()
        self.policy = ShiftReleasePolicy.from_dict(self.doc["release_policy"])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _handover_kwargs(self) -> dict:
        return dict(
            shift_id=self.doc["shift_id"],
            predictions=self.doc["predictions"],
            inspections=self.doc["inspections"],
            shift_date=self.doc["shift_date"],
            machine_id=self.doc["machine_id"],
            prob_threshold=self.doc["prob_threshold"],
            policy=self.policy,
        )

    def _final_inspections(self) -> list[dict]:
        return list(self.doc["inspections"]) + list(self.doc["late_inspections"])

    def test_compute_retry_is_idempotent_and_late_data_advances_version(self) -> None:
        v1 = self.svc.compute_shift_report(**self._handover_kwargs())
        self.assertEqual(v1.version, 1)
        self.assertEqual(v1.lifecycle_status, "COMPUTED")
        self.assertFalse(v1.idempotent_replay)

        v1_retry = self.svc.compute_shift_report(**self._handover_kwargs())
        self.assertEqual(v1_retry.version, 1)
        self.assertTrue(v1_retry.idempotent_replay)
        self.assertEqual(len(self.svc.list_versions(SHIFT_KEY)), 1)

        v2 = self.svc.compute_shift_report(**{**self._handover_kwargs(), "inspections": self._final_inspections()})
        self.assertEqual(v2.version, 2)
        self.assertFalse(v2.idempotent_replay)
        self.assertEqual([v.version for v in self.svc.list_versions(SHIFT_KEY)], [1, 2])

        v2_retry = self.svc.compute_shift_report(
            **{**self._handover_kwargs(), "inspections": self._final_inspections()}
        )
        self.assertEqual(v2_retry.version, 2)
        self.assertTrue(v2_retry.idempotent_replay)
        self.assertEqual(len(self.svc.list_versions(SHIFT_KEY)), 2)

    def test_audit_then_publish_and_failed_publish_keeps_previous(self) -> None:
        v1 = self.svc.compute_shift_report(**self._handover_kwargs())
        a1 = self.svc.audit_shift_report(shift_key=SHIFT_KEY, version=1)
        self.assertEqual(a1.lifecycle_status, "AUDITED")
        self.assertIsNotNone(a1.audit_seq)
        # Auditing the same version again does not append another chain entry.
        a1_retry = self.svc.audit_shift_report(shift_key=SHIFT_KEY, version=1)
        self.assertTrue(a1_retry.idempotent_replay)
        entries_after_audit = self.audit.load_entries()
        self.assertEqual(len(entries_after_audit), 1)

        p1 = self.svc.publish_shift_report(shift_key=SHIFT_KEY, version=1, actor="shift_lead")
        self.assertEqual(p1.record.lifecycle_status, "PUBLISHED")
        self.assertIsNone(p1.previous_published_version)
        self.assertEqual(self.svc.store.get_published_version(SHIFT_KEY), 1)
        self.assertEqual(len(self.audit.load_entries()), 2)

        # Late inspections -> new version; publish before audit is refused.
        v2 = self.svc.compute_shift_report(
            **{**self._handover_kwargs(), "inspections": self._final_inspections()}
        )
        with self.assertRaises(ShiftReportNotAuditedError):
            self.svc.publish_shift_report(shift_key=SHIFT_KEY, version=2)
        self.assertEqual(self.svc.store.get_published_version(SHIFT_KEY), 1)

        a2 = self.svc.audit_shift_report(shift_key=SHIFT_KEY, version=2)
        self.assertEqual(a2.audit_seq, 3)

        # Outward publisher failure must not move the pointer.
        self.publisher.fail = True
        with self.assertRaises(ShiftReportPublishFailedError) as ctx:
            self.svc.publish_shift_report(shift_key=SHIFT_KEY, version=2)
        self.assertEqual(ctx.exception.previous_published_version, 1)
        self.assertEqual(self.svc.store.get_published_version(SHIFT_KEY), 1)
        published = self.svc.get_published_report(SHIFT_KEY)
        self.assertIsNotNone(published)
        self.assertEqual(published.version, 1)
        self.assertEqual(published.lifecycle_status, "PUBLISHED")
        v2_row = self.svc.get_report_version(SHIFT_KEY, 2)
        self.assertEqual(v2_row.lifecycle_status, "AUDITED")
        # The failed attempt appended no PUBLISHED audit event.
        chain = self.audit.load_entries()
        self.assertEqual(len(chain), 3)
        self.assertTrue(verify_hash_chain(chain).valid)

        # Retry publish with a healthy sink: v2 goes live, v1 becomes SUPERSEDED.
        self.publisher.fail = False
        p2 = self.svc.publish_shift_report(shift_key=SHIFT_KEY, version=2, actor="shift_lead")
        self.assertEqual(p2.record.version, 2)
        self.assertEqual(p2.record.lifecycle_status, "PUBLISHED")
        self.assertEqual(p2.previous_published_version, 1)
        self.assertEqual(self.svc.store.get_published_version(SHIFT_KEY), 2)
        self.assertEqual(self.svc.get_report_version(SHIFT_KEY, 1).lifecycle_status, "SUPERSEDED")
        chain = self.audit.load_entries()
        self.assertEqual(len(chain), 4)
        verification = verify_hash_chain(chain)
        self.assertTrue(verification.valid)
        self.assertEqual([e.event_type for e in chain], [
            "SHIFT_BREAK_REPORT_AUDITED",
            "SHIFT_REPORT_PUBLISHED",
            "SHIFT_BREAK_REPORT_AUDITED",
            "SHIFT_REPORT_PUBLISHED",
        ])
        # Re-publishing the active pointer is an idempotent replay.
        p2_retry = self.svc.publish_shift_report(shift_key=SHIFT_KEY, version=2)
        self.assertTrue(p2_retry.idempotent_replay)
        self.assertEqual(len(self.audit.load_entries()), 4)

    def test_optimistic_pointer_conflict_is_rejected(self) -> None:
        self.svc.compute_shift_report(**self._handover_kwargs())
        self.svc.audit_shift_report(shift_key=SHIFT_KEY, version=1)
        self.svc.publish_shift_report(shift_key=SHIFT_KEY, version=1)
        with self.assertRaises(StaleReportPointerError):
            self.svc.publish_shift_report(
                shift_key=SHIFT_KEY, version=1, expected_published_version=99
            )

    def test_issue_one_shot_and_state_snapshot(self) -> None:
        result = self.svc.issue_shift_report(**self._handover_kwargs())
        self.assertEqual(result.compute.version, 1)
        self.assertEqual(result.audit.lifecycle_status, "AUDITED")
        self.assertEqual(result.publish.record.lifecycle_status, "PUBLISHED")
        state = self.svc.get_state(SHIFT_KEY)
        self.assertEqual(state["published_version"], 1)
        self.assertEqual(state["published"]["version"], 1)
        self.assertEqual(len(state["versions"]), 1)
        # The in-memory sink received the published document.
        self.assertEqual(len(self.publisher.published), 1)
        self.assertEqual(self.publisher.calls, [(SHIFT_KEY, 1)])


class TestShiftReportCli(unittest.TestCase):
    def test_cli_handover_and_final_phases_create_versions(self) -> None:
        root = default_project_root()
        sample = root / "sample_data" / "shift_break_report.json"
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cli_shift.sqlite3"
            export_dir = Path(tmp) / "exports"

            buf1 = __import__("io").StringIO()
            with redirect_stdout(buf1):
                rc1 = cli_main([
                    "--db-path", str(db_path),
                    "--export-dir", str(export_dir),
                    "shift-report", "--input", str(sample), "--phase", "handover",
                ])
            self.assertEqual(rc1, 0)
            handover = json.loads(buf1.getvalue())
            self.assertEqual(handover["publish"]["record"]["version"], 1)
            self.assertEqual(
                handover["publish"]["record"]["report"]["threshold_review"]["verdict"],
                "HOLD_PENDING_INSPECTION",
            )

            buf2 = __import__("io").StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main([
                    "--db-path", str(db_path),
                    "--export-dir", str(export_dir),
                    "shift-report", "--input", str(sample), "--phase", "final",
                ])
            self.assertEqual(rc2, 0)
            final = json.loads(buf2.getvalue())
            self.assertEqual(final["compute"]["version"], 2)
            self.assertEqual(final["publish"]["previous_published_version"], 1)
            self.assertEqual(
                final["publish"]["record"]["report"]["threshold_review"]["verdict"],
                "READY_FINAL",
            )

            # Missing shift id in an empty doc style input returns rc=1.
            bad_input = Path(tmp) / "bad.json"
            bad_input.write_text(json.dumps({"predictions": [], "inspections": []}), encoding="utf-8")
            buf3 = __import__("io").StringIO()
            with redirect_stdout(buf3):
                rc3 = cli_main(["--db-path", str(db_path), "shift-report", "--input", str(bad_input)])
            self.assertEqual(rc3, 1)
            self.assertIn("shift_id", buf3.getvalue())


class TestShiftReportHttp(unittest.TestCase):
    def _start_server(self, tmp: str):
        ws = PulpFeatureWorkspace(
            db_path=Path(tmp) / "srv_shift.sqlite3",
            export_dir=Path(tmp) / "exports",
        )
        srv = create_server(host="127.0.0.1", port=0, workspace=ws)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        return srv, thread, ws, f"http://127.0.0.1:{srv.server_address[1]}"

    def test_routes_compute_audit_publish_state_and_error_codes(self) -> None:
        doc = _scenario_doc()
        with tempfile.TemporaryDirectory() as tmp:
            srv, thread, ws, base = self._start_server(tmp)
            try:
                paths = {r["path"] for r in _http_json(f"{base}/routes")[1]["routes"]}
                self.assertIn("/api/shift-report/compute", paths)
                self.assertIn("/api/shift-report/audit", paths)
                self.assertIn("/api/shift-report/publish", paths)
                self.assertIn("/api/shift-report/issue", paths)
                self.assertIn("/api/shift-report/state", paths)

                # Validation: missing shift_id.
                st, body = _http_json(f"{base}/api/shift-report/compute", "POST",
                                      {"predictions": [], "inspections": []})
                self.assertEqual(st, 400)
                self.assertEqual(body["code"], "MISSING_SHIFT_ID")

                # Validation: unknown policy field.
                st, body = _http_json(f"{base}/api/shift-report/compute", "POST", {
                    "shift_id": "SHIFT_A", "predictions": doc["predictions"],
                    "inspections": doc["inspections"],
                    "release_policy": {"not_a_gate": 1},
                })
                self.assertEqual(st, 400)
                self.assertEqual(body["code"], "SHIFT_REPORT_INVALID_INPUT")

                # One-shot handover issue.
                st, issued = _http_json(f"{base}/api/shift-report/issue", "POST", {
                    "machine_id": doc["machine_id"], "shift_id": doc["shift_id"],
                    "shift_date": doc["shift_date"], "prob_threshold": 0.5,
                    "release_policy": doc["release_policy"],
                    "predictions": doc["predictions"], "inspections": doc["inspections"],
                    "actor": "http_shift_lead",
                })
                self.assertEqual(st, 200, issued)
                self.assertEqual(issued["publish"]["record"]["version"], 1)
                self.assertEqual(issued["publish"]["record"]["lifecycle_status"], "PUBLISHED")
                key = issued["compute"]["shift_key"]

                # State endpoint reflects the published interim version.
                st, state = _http_json(f"{base}/api/shift-report/state?shift_key={key}")
                self.assertEqual(st, 200)
                self.assertEqual(state["published_version"], 1)
                self.assertEqual(
                    state["published"]["report"]["threshold_review"]["verdict"],
                    "HOLD_PENDING_INSPECTION",
                )

                # Publishing a nonexistent version -> 404.
                st, body = _http_json(f"{base}/api/shift-report/publish", "POST",
                                       {"shift_key": key, "version": 99})
                self.assertEqual(st, 404)
                self.assertEqual(body["code"], "SHIFT_REPORT_NOT_FOUND")

                # A freshly computed second shift cannot be published before audit -> 409.
                st, comp_b = _http_json(f"{base}/api/shift-report/compute", "POST", {
                    "machine_id": "PM-04", "shift_id": "SHIFT_B", "shift_date": "2026-12-08",
                    "predictions": [_pred("RB1", 0.9, shift="SHIFT_B")],
                    "inspections": [_insp("RB1", 1, shift="SHIFT_B")],
                })
                self.assertEqual(st, 200)
                key_b = comp_b["shift_key"]
                st, body = _http_json(f"{base}/api/shift-report/publish", "POST",
                                       {"shift_key": key_b, "version": 1})
                self.assertEqual(st, 409)
                self.assertEqual(body["code"], "SHIFT_REPORT_NOT_AUDITED")

                # Late final data for shift A -> v2, audited, then simulate publish failure.
                st, comp2 = _http_json(f"{base}/api/shift-report/compute", "POST", {
                    "machine_id": doc["machine_id"], "shift_id": doc["shift_id"],
                    "shift_date": doc["shift_date"], "prob_threshold": 0.5,
                    "release_policy": doc["release_policy"],
                    "predictions": doc["predictions"],
                    "inspections": doc["inspections"] + doc["late_inspections"],
                })
                self.assertEqual(st, 200)
                self.assertEqual(comp2["version"], 2)
                st, aud2 = _http_json(f"{base}/api/shift-report/audit", "POST",
                                      {"shift_key": key, "version": 2})
                self.assertEqual(st, 200)
                self.assertEqual(aud2["lifecycle_status"], "AUDITED")

                ws.shift_report_service.publisher = InMemoryShiftReportPublisher(fail=True)
                st, body = _http_json(f"{base}/api/shift-report/publish", "POST",
                                      {"shift_key": key, "version": 2})
                self.assertEqual(st, 502)
                self.assertEqual(body["code"], "SHIFT_REPORT_PUBLISH_FAILED")
                self.assertEqual(body["previous_published_version"], 1)

                st, state = _http_json(f"{base}/api/shift-report/state?shift_key={key}")
                self.assertEqual(state["published_version"], 1)

                # Retry with a healthy sink -> v2 published.
                ws.shift_report_service.publisher = InMemoryShiftReportPublisher()
                st, pub2 = _http_json(f"{base}/api/shift-report/publish", "POST",
                                       {"shift_key": key, "version": 2})
                self.assertEqual(st, 200, pub2)
                self.assertEqual(pub2["record"]["version"], 2)
                self.assertEqual(pub2["previous_published_version"], 1)
                st, state = _http_json(f"{base}/api/shift-report/state?shift_key={key}")
                self.assertEqual(state["published_version"], 2)
                self.assertTrue(state["published"]["report"]["threshold_review"]["eligible_as_threshold_basis"])
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
