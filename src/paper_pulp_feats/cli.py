"""Structured CLI entrypoint for paper_pulp_feats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from paper_pulp_feats.paper_feat_vault.vault_store import StaleVersionError, VersionNotFoundError
from paper_pulp_feats.pulp_workflow import PulpFeatureWorkspace, default_project_root
from paper_pulp_feats.shift_report.errors import ShiftReportError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paper_pulp_feats.cli",
        description="Wet-end dewatering feature bridging and scanner outage fallback CLI",
    )
    parser.add_argument("--db-path", help="Override SQLite WAL database path")
    parser.add_argument("--contract-path", help="Override seed contract JSON path")
    parser.add_argument("--baseline-path", help="Override crew-grade baseline seed JSON path")
    parser.add_argument("--export-dir", help="Override audit export directory")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run normal end-to-end feature extraction, bridging, fallback, and audit")
    sub.add_parser("degraded", help="Run dirty/degraded scenarios and verify invariants")

    extract_p = sub.add_parser("extract", help="Filter telemetry stream and compute Welford + packed reel features")
    extract_p.add_argument(
        "--input",
        default=str(default_project_root() / "sample_data" / "pulp_sensor_stream.json"),
        help="Path to telemetry stream JSON",
    )
    extract_p.add_argument("--decision-ts", help="Override causal cutoff decision_ts ISO-8601 string")
    extract_p.add_argument("--pad-to-len", type=int, default=None, help="Optional explicit batch padding length")

    contract_p = sub.add_parser("contract", help="Inspect, publish, rollback, or bridge feature contracts")
    contract_sub = contract_p.add_subparsers(dest="contract_action", required=True)
    contract_sub.add_parser("state", help="Print active contract version and cache states")

    pub_p = contract_sub.add_parser("publish", help="Publish a new contract version with optimistic lock")
    pub_p.add_argument("--expected-version", type=int, required=True)
    pub_p.add_argument("--file", required=True, help="Path to new contract JSON")
    pub_p.add_argument("--author", default="cli_operator")
    pub_p.add_argument("--reason", default="cli_contract_publish")

    rb_p = contract_sub.add_parser("rollback", help="Roll back to a prior contract version")
    rb_p.add_argument("--expected-version", type=int, required=True)
    rb_p.add_argument("--target-version", type=int, required=True)
    rb_p.add_argument("--author", default="cli_operator")
    rb_p.add_argument("--reason", default="cli_contract_rollback")

    probe_p = sub.add_parser("probe", help="Evaluate feature PSI drift and sheet-break precision/recall")
    probe_p.add_argument(
        "--input",
        default=str(default_project_root() / "sample_data" / "sheet_drift_eval.json"),
        help="Path to drift evaluation JSON",
    )
    probe_p.add_argument("--prob-threshold", type=float, default=0.5)
    probe_p.add_argument("--psi-threshold", type=float, default=0.25)

    sr_p = sub.add_parser(
        "shift-report",
        help="Build the shift paper-break report with same-shift/same-reel pairing and release gates",
    )
    sr_p.add_argument(
        "--input",
        default=str(default_project_root() / "sample_data" / "shift_break_report.json"),
        help="Path to shift report JSON (predictions + inspections; optional late_inspections)",
    )
    sr_p.add_argument(
        "--phase",
        choices=["handover", "final"],
        default="handover",
        help="handover uses 'inspections'; final appends 'late_inspections'",
    )
    sr_p.add_argument("--shift-id", help="Override doc shift_id")
    sr_p.add_argument("--shift-date", help="Override doc shift_date")
    sr_p.add_argument("--machine-id", help="Override doc machine_id")
    sr_p.add_argument("--prob-threshold", type=float, default=None)
    sr_p.add_argument("--actor", default="cli_shift_lead")
    sr_p.add_argument(
        "--no-publish",
        action="store_true",
        help="Only compute and audit the version; do not advance the published pointer",
    )

    return parser


def _make_workspace(args: argparse.Namespace) -> PulpFeatureWorkspace:
    return PulpFeatureWorkspace(
        db_path=args.db_path,
        contract_path=args.contract_path,
        baseline_path=args.baseline_path,
        export_dir=args.export_dir,
    )


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    ws = _make_workspace(args)

    try:
        if args.command == "demo":
            _print_json(ws.run_demo_scenario())
            return 0

        if args.command == "degraded":
            _print_json(ws.run_degraded_scenario())
            return 0

        if args.command == "extract":
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
            events = raw.get("events", [])
            decision_ts = args.decision_ts or raw.get("decision_ts")
            if not decision_ts:
                raise ValueError("decision_ts must be provided via --decision-ts or input JSON")
            result = ws.extract_reel_features(events, decision_ts, pad_to_len=args.pad_to_len)
            _print_json(result)
            return 0

        if args.command == "contract":
            if args.contract_action == "state":
                _print_json(ws.current_contract_state())
                return 0
            if args.contract_action == "publish":
                new_contract = json.loads(Path(args.file).read_text(encoding="utf-8"))
                res = ws.publish_contract(
                    expected_version=args.expected_version,
                    new_contract=new_contract,
                    author=args.author,
                    reason=args.reason,
                )
                _print_json(res)
                return 0
            if args.contract_action == "rollback":
                res = ws.rollback_contract(
                    expected_version=args.expected_version,
                    target_version=args.target_version,
                    author=args.author,
                    reason=args.reason,
                )
                _print_json(res)
                return 0

        if args.command == "probe":
            doc = json.loads(Path(args.input).read_text(encoding="utf-8"))
            res = ws.evaluate_drift(
                reference_features=doc.get("reference_features", {}),
                current_features=doc.get("current_features", {}),
                prediction_records=doc.get("prediction_records", []),
                prob_threshold=args.prob_threshold,
                psi_alert_threshold=args.psi_threshold,
            )
            _print_json(res)
            return 0

        if args.command == "shift-report":
            doc = json.loads(Path(args.input).read_text(encoding="utf-8"))
            inspections = list(doc.get("inspections", []))
            if args.phase == "final":
                inspections = inspections + list(doc.get("late_inspections", []))
            shift_id = args.shift_id or doc.get("shift_id")
            if not shift_id:
                raise ValueError("shift_id must be provided in the input JSON or via --shift-id")
            prob_threshold = (
                args.prob_threshold
                if args.prob_threshold is not None
                else float(doc.get("prob_threshold", 0.5))
            )
            common = dict(
                shift_id=shift_id,
                predictions=doc.get("predictions", []),
                inspections=inspections,
                shift_date=args.shift_date or doc.get("shift_date"),
                machine_id=args.machine_id or doc.get("machine_id"),
                prob_threshold=prob_threshold,
                release_policy=doc.get("release_policy"),
                actor=args.actor,
            )
            if args.no_publish:
                computed = ws.compute_shift_report(**common)
                audited = ws.audit_shift_report(
                    shift_key=computed["shift_key"],
                    version=computed["version"],
                    actor=args.actor,
                )
                _print_json({"compute": computed, "audit": audited})
            else:
                _print_json(ws.issue_shift_report(**common))
            return 0

    except (ValueError, KeyError, FileNotFoundError, StaleVersionError, VersionNotFoundError, ShiftReportError) as exc:
        _print_json({"error": str(exc), "error_type": type(exc).__name__})
        return 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
