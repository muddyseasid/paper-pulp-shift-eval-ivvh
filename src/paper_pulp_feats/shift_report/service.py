"""Public service facade for shift paper-break reports.

Lifecycle per shift key:

``compute_shift_report``  -> content-addressed ``COMPUTED`` version (retry safe)
``audit_shift_report``    -> append SHA-256 chain entry, version becomes ``AUDITED``
``publish_shift_report`` -> outward publish then atomic pointer advance to ``PUBLISHED``

Late re-inspections change the input hash and therefore produce a new version;
identical retries reuse the existing version.  Publish is only allowed for
``AUDITED`` versions, and a failing outward publisher leaves the previous
published pointer untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from paper_pulp_feats.mill_feat_audit.service import (
    AuditSummaryCache,
    MillFeatAuditService,
)
from paper_pulp_feats.pulp_wal_db import PulpWalDatabase

from .pairing import (
    ShiftReleasePolicy,
    build_shift_key,
    build_shift_report,
    compute_input_hash,
    compute_report_digest,
)
from .publisher import JsonFileShiftReportPublisher, PublishReceipt, ShiftReportPublisher
from .store import (
    ShiftReportStore,
    ShiftReportVersionRecord,
)
from .errors import (
    ShiftReportInputError,
    ShiftReportPublishFailedError,
    ShiftReportNotAuditedError,
    StaleReportPointerError,
)


@dataclass(frozen=True)
class ShiftReportPublishResult:
    """Outcome of a publish attempt."""

    record: ShiftReportVersionRecord
    previous_published_version: int | None
    receipt: dict[str, Any] | None
    idempotent_replay: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "record": self.record.to_dict(),
            "previous_published_version": self.previous_published_version,
            "receipt": self.receipt,
            "idempotent_replay": self.idempotent_replay,
        }


@dataclass(frozen=True)
class ShiftReportIssueResult:
    """Compute -> audit -> publish one-shot result for CLI/API convenience."""

    compute: ShiftReportVersionRecord
    audit: ShiftReportVersionRecord
    publish: ShiftReportPublishResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "compute": self.compute.to_dict(),
            "audit": self.audit.to_dict(),
            "publish": self.publish.to_dict(),
        }


class ShiftBreakReportService:
    """Builds, audits and publishes per-shift paper-break evaluation reports."""

    def __init__(
        self,
        db: PulpWalDatabase,
        audit_service: MillFeatAuditService | None = None,
        *,
        publisher: ShiftReportPublisher | None = None,
        policy: ShiftReleasePolicy | None = None,
        export_dir: str | Path | None = None,
    ) -> None:
        self.db = db
        self.store = ShiftReportStore(db)
        self.audit_service = audit_service or MillFeatAuditService(
            db=db, cache=AuditSummaryCache()
        )
        self.audit_service.attach_db(db)
        self.policy = policy or ShiftReleasePolicy()
        if publisher is not None:
            self.publisher: ShiftReportPublisher = publisher
        else:
            base_dir = export_dir or (Path.home() / "paper_pulp_exports")
            self.publisher = JsonFileShiftReportPublisher(base_dir)

    # ------------------------------------------------------------------ compute
    def compute_shift_report(
        self,
        *,
        shift_id: str,
        predictions: Sequence[Mapping[str, Any]],
        inspections: Sequence[Mapping[str, Any]],
        shift_date: str | None = None,
        machine_id: str | None = None,
        prob_threshold: float = 0.5,
        policy: ShiftReleasePolicy | Mapping[str, Any] | None = None,
        actor: str = "shift_report_operator",
        generated_at: str | None = None,
    ) -> ShiftReportVersionRecord:
        """Pair, evaluate and stage a report version; identical inputs replay."""
        if not isinstance(shift_id, str) or not shift_id.strip():
            raise ShiftReportInputError(
                "'shift_id' is required and must be a non-empty string"
            )
        if not isinstance(predictions, (list, tuple)) or not isinstance(inspections, (list, tuple)):
            raise ShiftReportInputError(
                "'predictions' and 'inspections' must be lists of records"
            )
        threshold = float(prob_threshold)
        if not (0.0 <= threshold <= 1.0):
            raise ShiftReportInputError("'prob_threshold' must be within [0, 1]")
        release_policy = (
            policy
            if isinstance(policy, ShiftReleasePolicy)
            else ShiftReleasePolicy.from_dict(policy)
        )

        shift_key = build_shift_key(
            machine_id=machine_id,
            shift_id=shift_id.strip(),
            shift_date=shift_date,
        )
        report_body = build_shift_report(
            shift_key=shift_key,
            machine_id=machine_id,
            shift_id=shift_id.strip(),
            shift_date=shift_date,
            predictions=predictions,
            inspections=inspections,
            prob_threshold=threshold,
            policy=release_policy,
            generated_at=generated_at,
        )
        input_hash = compute_input_hash(
            shift_key=shift_key,
            prob_threshold=threshold,
            policy=release_policy,
            predictions=predictions,
            inspections=inspections,
        )
        report_digest = compute_report_digest(report_body)

        record, created = self.store.insert_computed(
            shift_key=shift_key,
            input_hash=input_hash,
            report=report_body,
            report_digest=report_digest,
            actor=actor,
        )
        if created:
            return record
        # Retry of the exact same payload: return the existing version untouched.
        return ShiftReportVersionRecord(
            **{**record.to_dict(), "idempotent_replay": True}
        )

    # -------------------------------------------------------------------- audit
    def audit_shift_report(
        self,
        *,
        shift_key: str,
        version: int,
        actor: str = "shift_report_auditor",
    ) -> ShiftReportVersionRecord:
        """Append the report version to the SHA-256 audit chain (idempotent)."""
        record = self.store.get_version(shift_key, int(version))
        if record.audit_seq is not None:
            return ShiftReportVersionRecord(
                **{**record.to_dict(), "idempotent_replay": True}
            )

        evaluation = record.report.get("paired_evaluation", {})
        threshold_review = record.report.get("threshold_review", {})
        early_release = record.report.get("early_release", {})
        payload = {
            "report_kind": "SHIFT_BREAK_REPORT",
            "schema_version": record.report.get("schema_version"),
            "shift_key": shift_key,
            "version": record.version,
            "input_hash": record.input_hash,
            "report_digest": record.report_digest,
            "maturity": record.report.get("maturity"),
            "counts": record.report.get("counts", {}),
            "paired_metrics": {
                key: evaluation.get(key)
                for key in ("tp", "fp", "tn", "fn", "precision", "recall", "eval_status")
            },
            "threshold_verdict": threshold_review.get("verdict"),
            "threshold_eligible": threshold_review.get("eligible_as_threshold_basis"),
            "publishable_now": early_release.get("publishable_now", []),
            "held_conclusions": early_release.get("held", []),
        }
        entry = self.audit_service.record_event(
            "SHIFT_BREAK_REPORT_AUDITED",
            actor=actor,
            config_hash=record.input_hash,
            payload=payload,
            db=self.db,
        )
        return self.store.mark_audited(
            shift_key=shift_key,
            version=record.version,
            audit_seq=entry.seq,
            audit_entry_hash=entry.entry_hash,
            event_type="SHIFT_BREAK_REPORT_AUDITED",
        )

    # ------------------------------------------------------------------ publish
    def publish_shift_report(
        self,
        *,
        shift_key: str,
        version: int,
        actor: str = "shift_lead",
        expected_published_version: int | None = None,
    ) -> ShiftReportPublishResult:
        """Publish an audited version; failed publication keeps the old pointer."""
        record = self.store.get_version(shift_key, int(version))
        pointer_before = self.store.get_published_version(shift_key)

        # Optimistic pointer conflict takes precedence over idempotent replay:
        # a caller carrying a stale expected pointer must be told so even when
        # it asks to re-publish the version that is currently active.
        if (
            expected_published_version is not None
            and expected_published_version != (pointer_before or 0)
        ):
            raise StaleReportPointerError(
                expected_version=expected_published_version,
                actual_version=pointer_before,
            )

        # Re-publishing the currently active pointer is an idempotent replay.
        if record.lifecycle_status == "PUBLISHED" and pointer_before == record.version:
            return ShiftReportPublishResult(
                record=ShiftReportVersionRecord(
                    **{**record.to_dict(), "idempotent_replay": True}
                ),
                previous_published_version=pointer_before,
                receipt=None,
                idempotent_replay=True,
            )

        if record.lifecycle_status not in ("AUDITED", "PUBLISHED"):
            raise ShiftReportNotAuditedError(
                f"Shift report {shift_key} v{record.version} has lifecycle status "
                f"{record.lifecycle_status}; it must enter the audit chain before publish",
                extra={
                    "shift_key": shift_key,
                    "version": record.version,
                    "lifecycle_status": record.lifecycle_status,
                    "audit_seq": record.audit_seq,
                },
            )

        document = record.to_dict()
        try:
            receipt: PublishReceipt = self.publisher.publish(
                document, shift_key=shift_key, version=record.version
            )
        except Exception as exc:  # noqa: BLE001 - any sink failure must retain old version
            raise ShiftReportPublishFailedError(
                f"Publication of shift report {shift_key} v{record.version} failed: {exc}",
                shift_key=shift_key,
                version=record.version,
                previous_published_version=pointer_before,
                cause=exc,
            ) from exc

        transition = self.store.advance_pointer(
            shift_key=shift_key,
            version=record.version,
            actor=actor,
            expected_published_version=expected_published_version,
        )
        self.audit_service.record_event(
            "SHIFT_REPORT_PUBLISHED",
            actor=actor,
            config_hash=record.input_hash,
            payload={
                "shift_key": shift_key,
                "version": record.version,
                "previous_published_version": transition.previous_published_version,
                "publisher": receipt.publisher,
                "artifact_paths": list(receipt.artifact_paths),
                "degraded": receipt.degraded,
            },
            db=self.db,
        )
        updated = self.store.get_version(shift_key, record.version)
        return ShiftReportPublishResult(
            record=updated,
            previous_published_version=transition.previous_published_version,
            receipt=receipt.to_dict(),
            idempotent_replay=False,
        )

    # ------------------------------------------------------------------- issue
    def issue_shift_report(
        self,
        *,
        shift_id: str,
        predictions: Sequence[Mapping[str, Any]],
        inspections: Sequence[Mapping[str, Any]],
        shift_date: str | None = None,
        machine_id: str | None = None,
        prob_threshold: float = 0.5,
        policy: ShiftReleasePolicy | Mapping[str, Any] | None = None,
        actor: str = "shift_lead",
        expected_published_version: int | None = None,
        generated_at: str | None = None,
    ) -> ShiftReportIssueResult:
        """Run compute -> audit -> publish as one orchestrated operation."""
        computed = self.compute_shift_report(
            shift_id=shift_id,
            predictions=predictions,
            inspections=inspections,
            shift_date=shift_date,
            machine_id=machine_id,
            prob_threshold=prob_threshold,
            policy=policy,
            actor=actor,
            generated_at=generated_at,
        )
        audited = self.audit_shift_report(
            shift_key=computed.shift_key,
            version=computed.version,
            actor=actor,
        )
        published = self.publish_shift_report(
            shift_key=computed.shift_key,
            version=computed.version,
            actor=actor,
            expected_published_version=expected_published_version,
        )
        return ShiftReportIssueResult(
            compute=computed,
            audit=audited,
            publish=published,
        )

    # -------------------------------------------------------------------- reads
    def get_report_version(
        self, shift_key: str, version: int
    ) -> ShiftReportVersionRecord:
        return self.store.get_version(shift_key, version)

    def list_versions(self, shift_key: str) -> tuple[ShiftReportVersionRecord, ...]:
        return self.store.list_versions(shift_key)

    def get_published_report(self, shift_key: str) -> ShiftReportVersionRecord | None:
        return self.store.get_published_record(shift_key)

    def get_state(self, shift_key: str) -> dict[str, Any]:
        """Return the active published envelope plus the full version history."""
        published = self.get_published_report(shift_key)
        versions = self.list_versions(shift_key)
        return {
            "shift_key": shift_key,
            "published_version": self.store.get_published_version(shift_key),
            "published": published.to_dict() if published is not None else None,
            "versions": [v.to_dict() for v in versions],
        }
