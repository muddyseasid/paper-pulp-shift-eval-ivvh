"""Public service facade and data contracts for pulp_stream_guard."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .temporal_filter import filter_causal_stream, parse_iso_utc_seconds


@dataclass(frozen=True)
class PulpTelemetryEvent:
    """Validated, causally safe wet-end pulp telemetry frame."""

    reel_id: str
    machine_id: str
    grade: str
    shift_id: str
    event_ts: str
    event_epoch: float
    headbox_consistency_pct: float
    vacuum_box_kpa: float
    nip_line_pressure_kn_m: float
    sheet_dryness_pct: float
    wire_speed_m_min: float
    scanner_grammage_gsm: float | None = None
    scanner_moisture_pct: float | None = None
    scanner_ok: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuarantinedRecord:
    """Audit record describing an isolated future event, leaked label, or invalid reading."""

    reel_id: str
    event_ts: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GuardedStreamBatch:
    """Result returned by PulpStreamGuardService after causal filtering."""

    decision_ts: str
    decision_epoch: float
    events: tuple[PulpTelemetryEvent, ...]
    quarantined: tuple[QuarantinedRecord, ...]
    summary_counts: dict[str, int]
    reel_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_ts": self.decision_ts,
            "decision_epoch": self.decision_epoch,
            "events": [ev.to_dict() for ev in self.events],
            "quarantined": [q.to_dict() for q in self.quarantined],
            "summary_counts": dict(self.summary_counts),
            "reel_ids": list(self.reel_ids),
        }


class PulpStreamGuardService:
    """Service enforcing event_ts <= decision_ts and zero post-inspection label leakage."""

    def guard_stream(
        self,
        raw_events: Sequence[Mapping[str, Any]],
        decision_ts: str,
        *,
        drop_events_with_future_labels: bool = False,
    ) -> GuardedStreamBatch:
        """Filter raw sensor stream and return causally valid events plus quarantine report."""
        decision_epoch = parse_iso_utc_seconds(decision_ts)
        accepted_dicts, raw_quarantine, counts = filter_causal_stream(
            raw_events,
            decision_ts,
            drop_events_with_future_labels=drop_events_with_future_labels,
        )
        events = tuple(PulpTelemetryEvent(**item) for item in accepted_dicts)
        quarantined = tuple(
            QuarantinedRecord(
                reel_id=q.reel_id,
                event_ts=q.event_ts,
                reason_code=q.reason_code,
                detail=q.detail,
            )
            for q in raw_quarantine
        )
        reel_ids = tuple(sorted({ev.reel_id for ev in events}))
        return GuardedStreamBatch(
            decision_ts=decision_ts,
            decision_epoch=decision_epoch,
            events=events,
            quarantined=quarantined,
            summary_counts=counts,
            reel_ids=reel_ids,
        )


def guard_pulp_stream(
    raw_events: Sequence[Mapping[str, Any]],
    decision_ts: str,
    *,
    drop_events_with_future_labels: bool = False,
) -> GuardedStreamBatch:
    """Convenience entrypoint to filter a pulp telemetry stream."""
    return PulpStreamGuardService().guard_stream(
        raw_events,
        decision_ts,
        drop_events_with_future_labels=drop_events_with_future_labels,
    )
