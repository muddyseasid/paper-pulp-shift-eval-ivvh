"""Causal cutoff filtering and post-inspection leakage stripping for wire telemetry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

FUTURE_LABEL_FIELDS: frozenset[str] = frozenset(
    {
        "sheet_break_label",
        "future_break_within_15m",
        "lab_reel_burst_kpa",
        "post_reel_tear_index",
        "post_inspection_grade",
        "quality_release_status",
        "label_ts",
    }
)

SENSOR_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "headbox_consistency_pct": (0.0, 10.0, False),
    "vacuum_box_kpa": (-100.0, 0.0, True),
    "nip_line_pressure_kn_m": (0.0, 300.0, True),
    "sheet_dryness_pct": (0.0, 100.0, False),
    "wire_speed_m_min": (0.0, 2500.0, False),
}


@dataclass(frozen=True)
class RawQuarantineItem:
    """Internal quarantine descriptor for rejected or scrubbed telemetry records."""

    reel_id: str
    event_ts: str
    reason_code: str
    detail: str


def parse_iso_utc_seconds(ts_text: str) -> float:
    """Parse ISO-8601 timestamp with Z or explicit offset into UTC epoch seconds."""
    if not isinstance(ts_text, str) or not ts_text.strip():
        raise ValueError("Timestamp must be a non-empty ISO-8601 string")
    normalized = ts_text.strip()
    if normalized.endswith("Z") or normalized.endswith("z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def _validate_sensor_value(name: str, raw_val: Any) -> tuple[bool, float, str]:
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return False, 0.0, f"{name} is not numeric"
    if not math.isfinite(val):
        return False, 0.0, f"{name} is non-finite"
    low, high, inclusive_low = SENSOR_BOUNDS[name]
    if inclusive_low:
        if val < low or val > high:
            return False, 0.0, f"{name}={val} out of [{low}, {high}]"
    else:
        if val <= low or val > high:
            return False, 0.0, f"{name}={val} out of ({low}, {high}]"
    return True, val, ""


def _detect_future_label_keys(raw_event: Mapping[str, Any], decision_epoch: float) -> list[str]:
    leaked: list[str] = []
    for key in sorted(raw_event.keys()):
        if key in FUTURE_LABEL_FIELDS or key.startswith("future_") or key.startswith("post_reel_"):
            if raw_event.get(key) is not None:
                leaked.append(key)
    nested_labels = raw_event.get("labels")
    if isinstance(nested_labels, Mapping) and nested_labels:
        leaked.append("labels")
    label_ts_raw = raw_event.get("label_ts")
    if isinstance(label_ts_raw, str) and label_ts_raw.strip():
        try:
            if parse_iso_utc_seconds(label_ts_raw) > decision_epoch and "label_ts" not in leaked:
                leaked.append("label_ts")
        except ValueError:
            if "label_ts" not in leaked:
                leaked.append("label_ts")
    return leaked


def _canonical_clean_record(
    raw_event: Mapping[str, Any],
    event_epoch: float,
    sensors: dict[str, float],
) -> dict[str, Any]:
    scanner_grammage = raw_event.get("scanner_grammage_gsm")
    scanner_moisture = raw_event.get("scanner_moisture_pct")
    grammage_val = float(scanner_grammage) if scanner_grammage is not None and math.isfinite(float(scanner_grammage)) else None
    moisture_val = float(scanner_moisture) if scanner_moisture is not None and math.isfinite(float(scanner_moisture)) else None
    scanner_ok = bool(raw_event.get("scanner_ok", grammage_val is not None and moisture_val is not None))
    return {
        "reel_id": str(raw_event["reel_id"]).strip(),
        "machine_id": str(raw_event.get("machine_id", "PM-03")).strip(),
        "grade": str(raw_event.get("grade", "KRAFT_LINER_140")).strip(),
        "shift_id": str(raw_event.get("shift_id", "SHIFT_A")).strip(),
        "event_ts": str(raw_event["event_ts"]).strip(),
        "event_epoch": event_epoch,
        "headbox_consistency_pct": sensors["headbox_consistency_pct"],
        "vacuum_box_kpa": sensors["vacuum_box_kpa"],
        "nip_line_pressure_kn_m": sensors["nip_line_pressure_kn_m"],
        "sheet_dryness_pct": sensors["sheet_dryness_pct"],
        "wire_speed_m_min": sensors["wire_speed_m_min"],
        "scanner_grammage_gsm": grammage_val,
        "scanner_moisture_pct": moisture_val,
        "scanner_ok": scanner_ok,
    }


def filter_causal_stream(
    raw_events: Sequence[Mapping[str, Any]],
    decision_ts: str,
    *,
    drop_events_with_future_labels: bool = False,
) -> tuple[list[dict[str, Any]], list[RawQuarantineItem], dict[str, int]]:
    """Filter raw sensor events strictly by event_ts <= decision_ts and strip future labels."""
    decision_epoch = parse_iso_utc_seconds(decision_ts)
    accepted: list[dict[str, Any]] = []
    quarantined: list[RawQuarantineItem] = []
    seen_keys: set[tuple[str, float]] = set()
    counts: dict[str, int] = {
        "total_input": len(raw_events),
        "accepted": 0,
        "future_events_dropped": 0,
        "future_labels_stripped": 0,
        "invalid_bounds_dropped": 0,
        "duplicates_dropped": 0,
    }

    for idx, raw_event in enumerate(raw_events):
        reel_id = str(raw_event.get("reel_id", f"UNKNOWN_{idx}")).strip() or f"UNKNOWN_{idx}"
        event_ts_raw = str(raw_event.get("event_ts", "")).strip()
        try:
            event_epoch = parse_iso_utc_seconds(event_ts_raw)
        except ValueError as exc:
            counts["invalid_bounds_dropped"] += 1
            quarantined.append(
                RawQuarantineItem(reel_id, event_ts_raw, "QUARANTINE_INVALID_BOUNDS", f"bad timestamp: {exc}")
            )
            continue

        if event_epoch > decision_epoch:
            counts["future_events_dropped"] += 1
            quarantined.append(
                RawQuarantineItem(
                    reel_id,
                    event_ts_raw,
                    "QUARANTINE_FUTURE_EVENT",
                    f"event_ts {event_ts_raw} exceeds decision_ts {decision_ts}",
                )
            )
            continue

        leaked_keys = _detect_future_label_keys(raw_event, decision_epoch)
        if leaked_keys:
            counts["future_labels_stripped"] += 1
            quarantined.append(
                RawQuarantineItem(
                    reel_id,
                    event_ts_raw,
                    "QUARANTINE_FUTURE_LABEL",
                    f"stripped post-decision label fields: {', '.join(leaked_keys)}",
                )
            )
            if drop_events_with_future_labels:
                continue

        sensors: dict[str, float] = {}
        bound_error = ""
        for field_name in SENSOR_BOUNDS:
            if field_name not in raw_event:
                bound_error = f"missing required sensor {field_name}"
                break
            ok, parsed_val, msg = _validate_sensor_value(field_name, raw_event[field_name])
            if not ok:
                bound_error = msg
                break
            sensors[field_name] = parsed_val

        if bound_error:
            counts["invalid_bounds_dropped"] += 1
            quarantined.append(
                RawQuarantineItem(reel_id, event_ts_raw, "QUARANTINE_INVALID_BOUNDS", bound_error)
            )
            continue

        dedup_key = (reel_id, event_epoch)
        if dedup_key in seen_keys:
            counts["duplicates_dropped"] += 1
            quarantined.append(
                RawQuarantineItem(
                    reel_id,
                    event_ts_raw,
                    "QUARANTINE_DUPLICATE_EVENT",
                    "duplicate (reel_id, event_epoch) telemetry frame",
                )
            )
            continue
        seen_keys.add(dedup_key)

        accepted.append(_canonical_clean_record(raw_event, event_epoch, sensors))

    accepted.sort(key=lambda item: (item["reel_id"], item["event_epoch"]))
    counts["accepted"] = len(accepted)
    return accepted, quarantined, counts
