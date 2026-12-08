"""End-to-end orchestrator connecting all eight wet-end feature governance modules."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from paper_pulp_feats.grammage_schema_bridge.service import (
    GrammageSchemaBridgeService,
    SchemaBridgeCache,
)
from paper_pulp_feats.mill_feat_audit.service import (
    AuditSummaryCache,
    MillFeatAuditService,
)
from paper_pulp_feats.paper_feat_vault.service import PaperFeatVaultService
from paper_pulp_feats.pulp_stream_guard.service import PulpStreamGuardService
from paper_pulp_feats.pulp_wal_db import PulpWalDatabase
from paper_pulp_feats.reel_batch_pack.service import ReelBatchPackService
from paper_pulp_feats.scanner_outage_mux.service import (
    OutageMuxCache,
    ScannerOutageMuxService,
)
from paper_pulp_feats.sheet_drift_eval.service import SheetDriftEvalService
from paper_pulp_feats.shift_report.service import ShiftBreakReportService
from paper_pulp_feats.shift_report.pairing import ShiftReleasePolicy
from paper_pulp_feats.wire_welford_stat.service import WireWelfordStatService


def default_project_root() -> Path:
    """Locate project root directory from package location."""
    return Path(__file__).resolve().parents[2]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class PulpFeatureWorkspace:
    """Self-contained runtime workspace owning SQLite WAL DB, caches, and services."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        contract_path: str | Path | None = None,
        baseline_path: str | Path | None = None,
        export_dir: str | Path | None = None,
    ) -> None:
        root = default_project_root()
        self.project_root = root
        self.db_path = Path(
            db_path or os.environ.get("PAPER_PULP_DB_PATH") or (root / "data" / "paper_pulp_vault.sqlite3")
        )
        self.contract_path = Path(
            contract_path or os.environ.get("PAPER_PULP_CONTRACT_PATH") or (root / "configs" / "pulp_feature_contract.json")
        )
        self.baseline_path = Path(
            baseline_path or os.environ.get("PAPER_PULP_BASELINE_PATH") or (root / "configs" / "wire_baseline_seed.json")
        )
        self.export_dir = Path(
            export_dir or os.environ.get("PAPER_PULP_AUDIT_EXPORT_DIR") or (root / "exports")
        )

        self.db = PulpWalDatabase(self.db_path)
        self.stream_guard = PulpStreamGuardService()
        self.bridge_service = GrammageSchemaBridgeService(cache=SchemaBridgeCache())
        self.welford_service = WireWelfordStatService()
        self.outage_service = ScannerOutageMuxService(cache=OutageMuxCache())
        self.batch_service = ReelBatchPackService()
        self.audit_service = MillFeatAuditService(db=self.db, cache=AuditSummaryCache())
        self.vault_service = PaperFeatVaultService(
            self.db,
            bridge_service=self.bridge_service,
            outage_service=self.outage_service,
            audit_service=self.audit_service,
        )
        self.drift_service = SheetDriftEvalService()
        self.shift_report_service = ShiftBreakReportService(
            self.db,
            audit_service=self.audit_service,
            export_dir=self.export_dir,
        )

        seed_contract = _load_json(self.contract_path)
        self.baselines_seed: list[dict[str, Any]] = list(_load_json(self.baseline_path).get("baselines", []))
        self.vault_service.bootstrap(seed_contract)

    def current_contract_state(self) -> dict[str, Any]:
        """Return active contract version, config_hash, and cache telemetry."""
        state = self.vault_service.get_state()
        return {
            **state.to_dict(),
            "caches": {
                "grammage_schema_bridge": self.bridge_service.cache.stats(),
                "scanner_outage_mux": self.outage_service.cache.stats(),
                "mill_feat_audit": self.audit_service.cache.stats(),
            },
        }

    def extract_reel_features(
        self,
        raw_events: Sequence[Mapping[str, Any]],
        decision_ts: str,
        *,
        pad_to_len: int | None = None,
        drop_events_with_future_labels: bool = False,
    ) -> dict[str, Any]:
        """Run causal stream guard, Welford reduction, and batch-invariant reel packing."""
        guarded = self.stream_guard.guard_stream(
            raw_events,
            decision_ts,
            drop_events_with_future_labels=drop_events_with_future_labels,
        )
        event_dicts = [ev.to_dict() for ev in guarded.events]
        welford_stats = self.welford_service.summarize_stream(event_dicts)
        packed = self.batch_service.pack_events(
            event_dicts,
            pad_to_len=pad_to_len,
            verify_parity=True,
        )
        return {
            "decision_ts": decision_ts,
            "guarded_stream": guarded.to_dict(),
            "welford_stats": welford_stats.to_dict(),
            "batch_pack": packed.to_dict(),
        }

    def bridge_frame(self, raw_frame: Mapping[str, Any], override_contract: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Bridge a feature frame using either the active vault contract or a supplied contract."""
        state = self.vault_service.get_state()
        contract = dict(override_contract) if override_contract is not None else state.active_contract
        config_hash = None if override_contract is not None else state.config_hash
        bridged = self.bridge_service.bridge_frame(raw_frame, contract, config_hash=config_hash)
        return bridged.to_dict()

    def resolve_scanner_outage(
        self,
        request: Mapping[str, Any],
        recent_scans: Sequence[Mapping[str, Any]] = (),
        crew_baselines: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Resolve scanner outage fallback against active contract and baselines."""
        state = self.vault_service.get_state()
        baselines = list(crew_baselines) if crew_baselines is not None else self.baselines_seed
        decision = self.outage_service.resolve_outage(
            request=request,
            recent_scans=recent_scans,
            crew_baselines=baselines,
            contract=state.active_contract,
            config_hash=state.config_hash,
        )
        return decision.to_dict()

    def publish_contract(
        self,
        *,
        expected_version: int,
        new_contract: Mapping[str, Any],
        author: str = "mill_engineer",
        reason: str = "contract_upgrade",
    ) -> dict[str, Any]:
        """Validate DAG then atomically publish new contract version and invalidate caches."""
        from paper_pulp_feats.grammage_schema_bridge.dag_compiler import compile_feature_dag

        compile_feature_dag(new_contract.get("dag_nodes") or [])
        result = self.vault_service.publish_contract(
            expected_version=expected_version,
            new_contract=new_contract,
            author=author,
            reason=reason,
        )
        return result.to_dict()

    def rollback_contract(
        self,
        *,
        expected_version: int,
        target_version: int,
        author: str = "mill_engineer",
        reason: str = "rollback_to_stable",
    ) -> dict[str, Any]:
        """Optimistically roll back active contract version and invalidate caches."""
        result = self.vault_service.rollback_contract(
            expected_version=expected_version,
            target_version=target_version,
            author=author,
            reason=reason,
        )
        return result.to_dict()

    def evaluate_drift(
        self,
        reference_features: Mapping[str, Sequence[float]],
        current_features: Mapping[str, Sequence[float]],
        prediction_records: Sequence[Mapping[str, Any]],
        *,
        prob_threshold: float = 0.5,
        psi_alert_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run offline PSI drift and safe sheet-break evaluation."""
        state = self.vault_service.get_state()
        thresh = (
            psi_alert_threshold
            if psi_alert_threshold is not None
            else float(state.active_contract.get("psi_alert_threshold", 0.25))
        )
        report = self.drift_service.evaluate(
            reference_features=reference_features,
            current_features=current_features,
            prediction_records=prediction_records,
            prob_threshold=prob_threshold,
            psi_alert_threshold=thresh,
        )
        return report.to_dict()

    # ----------------------------------------------------------- shift reports
    @staticmethod
    def _release_policy(policy: Any) -> ShiftReleasePolicy | None:
        if policy is None or isinstance(policy, ShiftReleasePolicy):
            return policy
        if isinstance(policy, Mapping):
            return ShiftReleasePolicy.from_dict(policy)
        raise ValueError("release_policy must be an object")

    def compute_shift_report(
        self,
        *,
        shift_id: str,
        predictions: Sequence[Mapping[str, Any]],
        inspections: Sequence[Mapping[str, Any]],
        shift_date: str | None = None,
        machine_id: str | None = None,
        prob_threshold: float = 0.5,
        release_policy: Mapping[str, Any] | ShiftReleasePolicy | None = None,
        actor: str = "shift_report_operator",
    ) -> dict[str, Any]:
        """Pair same-shift/same-reel data, gate early conclusions, stage version."""
        record = self.shift_report_service.compute_shift_report(
            shift_id=shift_id,
            predictions=predictions,
            inspections=inspections,
            shift_date=shift_date,
            machine_id=machine_id,
            prob_threshold=prob_threshold,
            policy=self._release_policy(release_policy),
            actor=actor,
        )
        return record.to_dict()

    def audit_shift_report(
        self,
        *,
        shift_key: str,
        version: int,
        actor: str = "shift_report_auditor",
    ) -> dict[str, Any]:
        """Append a staged shift report version to the SHA-256 audit chain."""
        record = self.shift_report_service.audit_shift_report(
            shift_key=shift_key, version=version, actor=actor
        )
        return record.to_dict()

    def publish_shift_report(
        self,
        *,
        shift_key: str,
        version: int,
        actor: str = "shift_lead",
        expected_published_version: int | None = None,
    ) -> dict[str, Any]:
        """Publish an audited shift report version; failure keeps the previous."""
        result = self.shift_report_service.publish_shift_report(
            shift_key=shift_key,
            version=version,
            actor=actor,
            expected_published_version=expected_published_version,
        )
        return result.to_dict()

    def issue_shift_report(
        self,
        *,
        shift_id: str,
        predictions: Sequence[Mapping[str, Any]],
        inspections: Sequence[Mapping[str, Any]],
        shift_date: str | None = None,
        machine_id: str | None = None,
        prob_threshold: float = 0.5,
        release_policy: Mapping[str, Any] | ShiftReleasePolicy | None = None,
        actor: str = "shift_lead",
        expected_published_version: int | None = None,
    ) -> dict[str, Any]:
        """Run compute -> audit -> publish for one shift in a single call."""
        result = self.shift_report_service.issue_shift_report(
            shift_id=shift_id,
            predictions=predictions,
            inspections=inspections,
            shift_date=shift_date,
            machine_id=machine_id,
            prob_threshold=prob_threshold,
            policy=self._release_policy(release_policy),
            actor=actor,
            expected_published_version=expected_published_version,
        )
        return result.to_dict()

    def shift_report_state(
        self,
        *,
        shift_key: str | None = None,
        shift_id: str | None = None,
        shift_date: str | None = None,
        machine_id: str | None = None,
    ) -> dict[str, Any]:
        """Return the active published shift report and version history."""
        if not shift_key:
            if not shift_id:
                raise ValueError("shift_key or shift_id is required")
            from paper_pulp_feats.shift_report.pairing import build_shift_key

            shift_key = build_shift_key(
                machine_id=machine_id, shift_id=shift_id, shift_date=shift_date
            )
        return self.shift_report_service.get_state(shift_key)

    def audit_chain_snapshot(self, export_path: str | Path | None = None) -> dict[str, Any]:
        """Verify SHA-256 audit hash chain and optionally export JSON atomically."""
        state = self.vault_service.get_state()
        summary = self.audit_service.verify_and_summarize(config_hash=state.config_hash, db=self.db)
        if export_path is not None:
            outcome = self.audit_service.export_chain(
                export_path,
                config_hash=state.config_hash,
                fallback_dir=self.export_dir,
                db=self.db,
            )
            summary["export_outcome"] = outcome.to_dict()
        return summary

    def run_demo_scenario(self) -> dict[str, Any]:
        """Execute full end-to-end demo across sample_data files."""
        stream_doc = _load_json(self.project_root / "sample_data" / "pulp_sensor_stream.json")
        outage_doc = _load_json(self.project_root / "sample_data" / "scanner_outage_cases.json")
        drift_doc = _load_json(self.project_root / "sample_data" / "sheet_drift_eval.json")

        extract_res = self.extract_reel_features(
            stream_doc["events"],
            stream_doc["decision_ts"],
        )
        first_event = extract_res["guarded_stream"]["events"][0]
        bridged_res = self.bridge_frame(
            {
                **first_event,
                "schema_generation": "v1_grammage_bucket",
                "grammage_bucket": "HEAVY_125_200",
                "moisture_tier": "NOMINAL",
            }
        )
        outage_res = self.resolve_scanner_outage(
            request=outage_doc["cases"][0]["request"],
            recent_scans=outage_doc["cases"][0]["recent_scans"],
            crew_baselines=outage_doc["crew_baselines"],
        )
        drift_res = self.evaluate_drift(
            reference_features=drift_doc["reference_features"],
            current_features=drift_doc["current_features"],
            prediction_records=drift_doc["prediction_records"],
        )

        state = self.vault_service.get_state()
        self.audit_service.record_event(
            "DEMO_PIPELINE_RUN",
            actor="cli_demo",
            config_hash=state.config_hash,
            payload={
                "accepted_events": extract_res["guarded_stream"]["summary_counts"]["accepted"],
                "quarantined": len(extract_res["guarded_stream"]["quarantined"]),
                "outage_tier": outage_res["winning_tier"],
                "batch_invariance_passed": extract_res["batch_pack"]["invariance_check"]["passed"],
            },
            db=self.db,
        )
        audit_res = self.audit_chain_snapshot(export_path=self.export_dir / "demo_audit_chain.json")

        return {
            "contract_state": self.current_contract_state(),
            "extraction": extract_res,
            "bridged_sample": bridged_res,
            "scanner_fallback": outage_res,
            "drift_evaluation": drift_res,
            "audit_chain": audit_res,
        }

    def run_degraded_scenario(self) -> dict[str, Any]:
        """Exercise dirty/degraded edge cases across all modules and collect structured evidence."""
        from paper_pulp_feats.grammage_schema_bridge.dag_compiler import FeatureGraphCycleError, compile_feature_dag
        from paper_pulp_feats.paper_feat_vault.vault_store import StaleVersionError

        stream_doc = _load_json(self.project_root / "sample_data" / "pulp_sensor_stream.json")
        outage_doc = _load_json(self.project_root / "sample_data" / "scanner_outage_cases.json")
        drift_doc = _load_json(self.project_root / "sample_data" / "sheet_drift_eval.json")

        # 1. Causal cutoff + future label stripping
        extract_res = self.extract_reel_features(stream_doc["events"], stream_doc["decision_ts"])

        # 2. Cyclic DAG rejection
        cycle_error_msg = ""
        try:
            compile_feature_dag(
                [
                    {"name": "alpha_drain", "depends_on": ["beta_nip"], "operator": "vacuum_drainage"},
                    {"name": "beta_nip", "depends_on": ["alpha_drain"], "operator": "nip_impulse"},
                ]
            )
        except FeatureGraphCycleError as exc:
            cycle_error_msg = str(exc)

        # 3. Extreme constant offset + zero variance Welford
        offset_events = [
            {
                "reel_id": "REEL-CONST",
                "event_ts": "2026-11-18T08:00:00Z",
                "headbox_consistency_pct": 1.0e6 + 0.0001,
                "vacuum_box_kpa": -25.0,
                "nip_line_pressure_kn_m": 60.0,
                "sheet_dryness_pct": 42.0,
                "wire_speed_m_min": 800.0,
            },
            {
                "reel_id": "REEL-CONST",
                "event_ts": "2026-11-18T08:01:00Z",
                "headbox_consistency_pct": 1.0e6 + 0.0003,
                "vacuum_box_kpa": -25.0,
                "nip_line_pressure_kn_m": 60.0,
                "sheet_dryness_pct": 42.0,
                "wire_speed_m_min": 800.0,
            },
        ]
        welford_extreme = self.welford_service.summarize_stream(offset_events).to_dict()

        # 4. Scanner outage fallback order-independence
        outage_case = outage_doc["cases"][1]
        forward_decision = self.resolve_scanner_outage(
            request=outage_case["request"],
            recent_scans=outage_case["recent_scans"],
            crew_baselines=outage_doc["crew_baselines"],
        )
        reversed_decision = self.resolve_scanner_outage(
            request=outage_case["request"],
            recent_scans=list(reversed(outage_case["recent_scans"])),
            crew_baselines=list(reversed(outage_doc["crew_baselines"])),
        )

        # 5. Stale optimistic lock rejection
        state = self.vault_service.get_state()
        stale_error_msg = ""
        try:
            self.vault_service.publish_contract(
                expected_version=max(0, state.active_version - 1) if state.active_version > 1 else 999,
                new_contract=state.active_contract,
                author="stale_worker",
                reason="stale_overwrite_attempt",
            )
        except StaleVersionError as exc:
            stale_error_msg = str(exc)

        # 6. Empty positives / all-negative drift bucket evaluation
        drift_degraded = self.evaluate_drift(
            reference_features=drift_doc["reference_features"],
            current_features=drift_doc["degraded_current_features"],
            prediction_records=drift_doc["empty_positive_records"],
        )

        # 7. Unwritable audit export fallback
        unwritable_target = Path("/dev/null/nonexistent_dir/audit_export.json")
        export_fallback = self.audit_service.export_chain(
            unwritable_target,
            config_hash=state.config_hash,
            fallback_dir=self.export_dir,
            db=self.db,
        ).to_dict()

        return {
            "causal_quarantine_counts": extract_res["guarded_stream"]["summary_counts"],
            "batch_invariance": extract_res["batch_pack"]["invariance_check"],
            "dag_cycle_rejected": cycle_error_msg,
            "welford_extreme_summaries": {
                "headbox_consistency_pct": welford_extreme["summaries"]["headbox_consistency_pct"],
                "vacuum_box_kpa": welford_extreme["summaries"]["vacuum_box_kpa"],
            },
            "outage_order_invariant": (
                forward_decision["winning_source_id"] == reversed_decision["winning_source_id"]
                and forward_decision["grammage_gsm"] == reversed_decision["grammage_gsm"]
            ),
            "outage_winner": forward_decision["winning_tier"],
            "stale_version_rejected": stale_error_msg,
            "empty_positive_drift_eval": drift_degraded,
            "audit_export_fallback": export_fallback,
        }
