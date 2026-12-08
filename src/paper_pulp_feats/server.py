"""Standard-library ThreadingHTTPServer JSON API for paper_pulp_feats."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from paper_pulp_feats.grammage_schema_bridge.dag_compiler import FeatureGraphCycleError
from paper_pulp_feats.paper_feat_vault.vault_store import StaleVersionError, VersionNotFoundError
from paper_pulp_feats.pulp_workflow import PulpFeatureWorkspace

ROUTE_MANIFEST: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active contract version"},
    {"method": "GET", "path": "/routes", "summary": "Available HTTP JSON API routes"},
    {"method": "POST", "path": "/api/pulp/extract", "summary": "Causal stream guard, Welford stats, and batch-invariant packing"},
    {"method": "POST", "path": "/api/pulp/bridge", "summary": "Multi-generation schema bridge and DAG evaluation"},
    {"method": "POST", "path": "/api/pulp/fallback", "summary": "Three-tier scanner outage priority arbitration"},
    {"method": "GET", "path": "/api/contract/state", "summary": "Active contract state, version log, and cache status"},
    {"method": "POST", "path": "/api/contract/publish", "summary": "Optimistic-locked contract publish and cache invalidation"},
    {"method": "POST", "path": "/api/contract/rollback", "summary": "Optimistic-locked contract rollback and cache invalidation"},
    {"method": "POST", "path": "/api/eval/drift", "summary": "Offline PSI drift and precision/recall bucket evaluation"},
    {"method": "GET", "path": "/api/audit/chain", "summary": "Verify and inspect SHA-256 audit hash chain"},
]


class PulpHttpError(Exception):
    """Structured HTTP error serialized to JSON."""

    def __init__(self, status: int, code: str, message: str, extra: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.extra = extra or {}


class PulpRequestHandler(BaseHTTPRequestHandler):
    """HTTP JSON handler delegating requests to PulpFeatureWorkspace."""

    server_version = "paper_pulp_feats/1.0"

    @property
    def workspace(self) -> PulpFeatureWorkspace:
        return self.server.workspace  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status_code: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise PulpHttpError(HTTPStatus.BAD_REQUEST, "MISSING_BODY", "Content-Length header is required")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_CONTENT_LENGTH", "Invalid Content-Length") from exc
        if length <= 0 or length > 8 * 1024 * 1024:
            raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_BODY_SIZE", "Request body must be non-empty and <= 8MB")
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_JSON", f"Malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_PAYLOAD_TYPE", "JSON root must be an object")
        return parsed

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/healthz":
                state = self.workspace.current_contract_state()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "paper_pulp_feats",
                        "active_version": state["active_version"],
                        "config_hash": state["config_hash"],
                    },
                )
                return

            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": ROUTE_MANIFEST})
                return

            if path == "/api/contract/state":
                self._send_json(HTTPStatus.OK, self.workspace.current_contract_state())
                return

            if path == "/api/audit/chain":
                self._send_json(HTTPStatus.OK, self.workspace.audit_chain_snapshot())
                return

            raise PulpHttpError(HTTPStatus.BAD_REQUEST, "UNKNOWN_ROUTE", f"Unsupported GET route: {path}")
        except PulpHttpError as exc:
            self._send_json(exc.status, {"error": exc.message, "code": exc.code, **exc.extra})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "REQUEST_ERROR"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()

            if path == "/api/pulp/extract":
                events = body.get("events")
                decision_ts = body.get("decision_ts")
                if not isinstance(events, list):
                    raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_EVENTS", "'events' must be a list")
                if not isinstance(decision_ts, str) or not decision_ts.strip():
                    raise PulpHttpError(HTTPStatus.BAD_REQUEST, "MISSING_DECISION_TS", "'decision_ts' is required")
                pad_to_len = body.get("pad_to_len")
                if pad_to_len is not None and (not isinstance(pad_to_len, int) or pad_to_len < 0):
                    raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_PAD_LEN", "'pad_to_len' must be >= 0 integer")
                drop_flagged = bool(body.get("drop_events_with_future_labels", False))
                res = self.workspace.extract_reel_features(
                    events,
                    decision_ts,
                    pad_to_len=pad_to_len,
                    drop_events_with_future_labels=drop_flagged,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/pulp/bridge":
                frame = body.get("frame")
                if not isinstance(frame, dict):
                    raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_FRAME", "'frame' object is required")
                override_contract = body.get("contract")
                if override_contract is not None and not isinstance(override_contract, dict):
                    raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_CONTRACT", "'contract' must be an object")
                res = self.workspace.bridge_frame(frame, override_contract=override_contract)
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/pulp/fallback":
                request_obj = body.get("request")
                if not isinstance(request_obj, dict):
                    raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_REQUEST", "'request' object is required")
                recent_scans = body.get("recent_scans", [])
                if not isinstance(recent_scans, list):
                    raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_SCANS", "'recent_scans' must be a list")
                crew_baselines = body.get("crew_baselines")
                if crew_baselines is not None and not isinstance(crew_baselines, list):
                    raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_BASELINES", "'crew_baselines' must be a list")
                res = self.workspace.resolve_scanner_outage(
                    request=request_obj,
                    recent_scans=recent_scans,
                    crew_baselines=crew_baselines,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/contract/publish":
                expected_ver = body.get("expected_version")
                new_contract = body.get("contract")
                if not isinstance(expected_ver, int):
                    raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_EXPECTED_VERSION", "'expected_version' integer required")
                if not isinstance(new_contract, dict):
                    raise PulpHttpError(HTTPStatus.BAD_REQUEST, "INVALID_CONTRACT", "'contract' object required")
                author = str(body.get("author", "api_operator"))
                reason = str(body.get("reason", "api_publish"))
                res = self.workspace.publish_contract(
                    expected_version=expected_ver,
                    new_contract=new_contract,
                    author=author,
                    reason=reason,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/contract/rollback":
                expected_ver = body.get("expected_version")
                target_ver = body.get("target_version")
                if not isinstance(expected_ver, int) or not isinstance(target_ver, int):
                    raise PulpHttpError(
                        HTTPStatus.BAD_REQUEST,
                        "INVALID_VERSION_ARGS",
                        "'expected_version' and 'target_version' integers required",
                    )
                author = str(body.get("author", "api_operator"))
                reason = str(body.get("reason", "api_rollback"))
                res = self.workspace.rollback_contract(
                    expected_version=expected_ver,
                    target_version=target_ver,
                    author=author,
                    reason=reason,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/eval/drift":
                ref_feats = body.get("reference_features")
                cur_feats = body.get("current_features")
                pred_records = body.get("prediction_records")
                if not isinstance(ref_feats, dict) or not isinstance(cur_feats, dict) or not isinstance(pred_records, list):
                    raise PulpHttpError(
                        HTTPStatus.BAD_REQUEST,
                        "INVALID_EVAL_PAYLOAD",
                        "'reference_features', 'current_features', and 'prediction_records' are required",
                    )
                prob_thresh = float(body.get("prob_threshold", 0.5))
                psi_thresh = body.get("psi_alert_threshold")
                res = self.workspace.evaluate_drift(
                    reference_features=ref_feats,
                    current_features=cur_feats,
                    prediction_records=pred_records,
                    prob_threshold=prob_thresh,
                    psi_alert_threshold=float(psi_thresh) if psi_thresh is not None else None,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            raise PulpHttpError(HTTPStatus.BAD_REQUEST, "UNKNOWN_ROUTE", f"Unsupported POST route: {path}")

        except PulpHttpError as exc:
            self._send_json(exc.status, {"error": exc.message, "code": exc.code, **exc.extra})
        except FeatureGraphCycleError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": str(exc), "code": "FEATURE_DAG_CYCLE", "cycle_path": exc.cycle_path},
            )
        except StaleVersionError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": str(exc),
                    "code": "STALE_CONTRACT_VERSION",
                    "expected_version": exc.expected_version,
                    "active_version": exc.actual_version,
                },
            )
        except VersionNotFoundError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "VERSION_NOT_FOUND"})
        except (ValueError, TypeError, KeyError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "INVALID_REQUEST"})


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    workspace: PulpFeatureWorkspace | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to a PulpFeatureWorkspace."""
    ws = workspace or PulpFeatureWorkspace()
    server = ThreadingHTTPServer((host, port), PulpRequestHandler)
    server.workspace = ws  # type: ignore[attr-defined]
    return server


def main() -> None:
    host = os.environ.get("PAPER_PULP_HOST", "0.0.0.0")
    port = int(os.environ.get("PAPER_PULP_PORT", "8000"))
    server = create_server(host=host, port=port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
