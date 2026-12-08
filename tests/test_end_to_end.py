import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from paper_pulp_feats.cli import main as cli_main
from paper_pulp_feats.pulp_workflow import PulpFeatureWorkspace, default_project_root
from paper_pulp_feats.server import create_server


def _http_json(url: str, method: str = "GET", body: dict | bytes | None = None) -> tuple[int, dict]:
    data = None
    headers = {}
    if isinstance(body, dict):
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif isinstance(body, bytes):
        data = body
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestEndToEnd(unittest.TestCase):
    def test_cli_demo_and_degraded_succeed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cli_demo.sqlite3"
            export_dir = Path(tmp) / "exports"
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = cli_main(["--db-path", str(db_path), "--export-dir", str(export_dir), "demo"])
            self.assertEqual(rc1, 0)
            demo_out = json.loads(buf1.getvalue())
            self.assertTrue(demo_out["extraction"]["batch_pack"]["invariance_check"]["passed"])
            self.assertTrue(demo_out["audit_chain"]["verification"]["valid"])

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--db-path", str(db_path), "--export-dir", str(export_dir), "degraded"])
            self.assertEqual(rc2, 0)
            deg_out = json.loads(buf2.getvalue())
            self.assertTrue(deg_out["outage_order_invariant"])
            self.assertTrue(deg_out["audit_export_fallback"]["degraded"])
            self.assertIn("Feature dependency cycle", deg_out["dag_cycle_rejected"])

    def test_cli_extract_contract_and_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cli_sub.sqlite3"
            export_dir = Path(tmp) / "exports"
            root = default_project_root()

            buf_ext = io.StringIO()
            with redirect_stdout(buf_ext):
                rc = cli_main(
                    [
                        "--db-path",
                        str(db_path),
                        "extract",
                        "--input",
                        str(root / "sample_data" / "pulp_sensor_stream.json"),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(json.loads(buf_ext.getvalue())["guarded_stream"]["summary_counts"]["accepted"], 2)

            buf_state = io.StringIO()
            with redirect_stdout(buf_state):
                rc_state = cli_main(["--db-path", str(db_path), "contract", "state"])
            self.assertEqual(rc_state, 0)
            self.assertEqual(json.loads(buf_state.getvalue())["active_version"], 1)

            buf_probe = io.StringIO()
            with redirect_stdout(buf_probe):
                rc_probe = cli_main(
                    [
                        "--db-path",
                        str(db_path),
                        "--export-dir",
                        str(export_dir),
                        "probe",
                        "--input",
                        str(root / "sample_data" / "sheet_drift_eval.json"),
                    ]
                )
            self.assertEqual(rc_probe, 0)
            self.assertEqual(json.loads(buf_probe.getvalue())["overall"]["eval_status"], "OK")

    def _start_test_server(self, tmp_dir: str):
        ws = PulpFeatureWorkspace(
            db_path=Path(tmp_dir) / "srv.sqlite3",
            export_dir=Path(tmp_dir) / "exports",
        )
        srv = create_server(host="127.0.0.1", port=0, workspace=ws)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        port = srv.server_address[1]
        return srv, thread, f"http://127.0.0.1:{port}"

    def test_http_healthz_and_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv, thread, base_url = self._start_test_server(tmp)
            try:
                s1, body1 = _http_json(f"{base_url}/healthz")
                self.assertEqual(s1, 200)
                self.assertEqual(body1["status"], "ok")
                self.assertEqual(body1["active_version"], 1)

                s2, body2 = _http_json(f"{base_url}/routes")
                self.assertEqual(s2, 200)
                paths = {r["path"] for r in body2["routes"]}
                self.assertIn("/api/pulp/extract", paths)
                self.assertIn("/api/contract/publish", paths)
                self.assertIn("/api/audit/chain", paths)
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)

    def test_http_extract_bridge_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv, thread, base_url = self._start_test_server(tmp)
            try:
                root = default_project_root()
                stream_doc = json.loads((root / "sample_data" / "pulp_sensor_stream.json").read_text(encoding="utf-8"))
                outage_doc = json.loads((root / "sample_data" / "scanner_outage_cases.json").read_text(encoding="utf-8"))
                drift_doc = json.loads((root / "sample_data" / "sheet_drift_eval.json").read_text(encoding="utf-8"))

                st_ex, ex_body = _http_json(f"{base_url}/api/pulp/extract", method="POST", body=stream_doc)
                self.assertEqual(st_ex, 200)
                self.assertTrue(ex_body["batch_pack"]["invariance_check"]["passed"])

                st_br, br_body = _http_json(
                    f"{base_url}/api/pulp/bridge",
                    method="POST",
                    body={"frame": {"reel_id": "R1", "grammage_bucket": "HEAVY_125_200", "moisture_tier": "NOMINAL"}},
                )
                self.assertEqual(st_br, 200)
                self.assertIn("dewatering_stability_score", br_body["computed_features"])

                st_fb, fb_body = _http_json(
                    f"{base_url}/api/pulp/fallback",
                    method="POST",
                    body={
                        "request": outage_doc["cases"][1]["request"],
                        "recent_scans": outage_doc["cases"][1]["recent_scans"],
                        "crew_baselines": outage_doc["crew_baselines"],
                    },
                )
                self.assertEqual(st_fb, 200)
                self.assertEqual(fb_body["winning_tier"], "CREW_GRADE_BASELINE")

                st_dr, dr_body = _http_json(
                    f"{base_url}/api/eval/drift",
                    method="POST",
                    body={
                        "reference_features": drift_doc["reference_features"],
                        "current_features": drift_doc["current_features"],
                        "prediction_records": drift_doc["prediction_records"],
                    },
                )
                self.assertEqual(st_dr, 200)
                self.assertEqual(dr_body["overall"]["eval_status"], "OK")
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)

    def test_http_contract_publish_rollback_and_cache_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv, thread, base_url = self._start_test_server(tmp)
            try:
                st, state = _http_json(f"{base_url}/api/contract/state")
                self.assertEqual(st, 200)
                v1_contract = dict(state["active_contract"])
                v1_contract["default_target_grammage_gsm"] = 162.0

                st_pub, pub_body = _http_json(
                    f"{base_url}/api/contract/publish",
                    method="POST",
                    body={"expected_version": 1, "contract": v1_contract, "author": "http_test", "reason": "upgrade_v2"},
                )
                self.assertEqual(st_pub, 200)
                self.assertEqual(pub_body["record"]["version"], 2)

                st_rb, rb_body = _http_json(
                    f"{base_url}/api/contract/rollback",
                    method="POST",
                    body={"expected_version": 2, "target_version": 1, "author": "http_test", "reason": "revert"},
                )
                self.assertEqual(st_rb, 200)
                self.assertEqual(rb_body["record"]["version"], 1)

                st_au, au_body = _http_json(f"{base_url}/api/audit/chain")
                self.assertEqual(st_au, 200)
                self.assertTrue(au_body["verification"]["valid"])
                self.assertGreaterEqual(au_body["verification"]["total_entries"], 2)
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)

    def test_http_invalid_requests_return_400_and_stale_409(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv, thread, base_url = self._start_test_server(tmp)
            try:
                s_bad_json, _ = _http_json(f"{base_url}/api/pulp/extract", method="POST", body=b"{bad json")
                self.assertEqual(s_bad_json, 400)

                s_missing, _ = _http_json(f"{base_url}/api/pulp/extract", method="POST", body={"events": []})
                self.assertEqual(s_missing, 400)

                s_unknown, _ = _http_json(f"{base_url}/api/not_found", method="GET")
                self.assertEqual(s_unknown, 400)

                s_cycle, cyc_body = _http_json(
                    f"{base_url}/api/pulp/bridge",
                    method="POST",
                    body={
                        "frame": {"reel_id": "R1"},
                        "contract": {
                            "dag_nodes": [
                                {"name": "a", "depends_on": ["b"], "operator": "vacuum_drainage"},
                                {"name": "b", "depends_on": ["a"], "operator": "nip_impulse"},
                            ]
                        },
                    },
                )
                self.assertEqual(s_cycle, 400)
                self.assertEqual(cyc_body["code"], "FEATURE_DAG_CYCLE")

                _, state = _http_json(f"{base_url}/api/contract/state")
                new_c = dict(state["active_contract"])
                new_c["default_target_grammage_gsm"] = 152.0
                _http_json(f"{base_url}/api/contract/publish", method="POST", body={"expected_version": 1, "contract": new_c})

                s_stale, stale_body = _http_json(
                    f"{base_url}/api/contract/publish",
                    method="POST",
                    body={"expected_version": 1, "contract": new_c},
                )
                self.assertEqual(s_stale, 409)
                self.assertEqual(stale_body["code"], "STALE_CONTRACT_VERSION")
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
