"""Order-independent three-tier priority arbitration for scanner outage recovery."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

TIER_RECENT_VALID_SCAN = 100
TIER_CREW_GRADE_BASELINE = 200
TIER_SPEED_TIER_SAFE_DEFAULT = 300


@dataclass(frozen=True)
class CandidateSource:
    """Normalized fallback candidate evaluated during scanner outage arbitration."""

    source_id: str
    tier_name: str
    tier_priority: int
    grammage_gsm: float
    moisture_pct: float
    freshness_score: float
    eligible: bool
    rejection_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_utc_epoch(ts_text: str) -> float:
    cleaned = str(ts_text or "").strip()
    if not cleaned:
        raise ValueError("Empty timestamp")
    if cleaned.endswith("Z") or cleaned.endswith("z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def _is_valid_reading(grammage: Any, moisture: Any) -> bool:
    try:
        g = float(grammage)
        m = float(moisture)
    except (TypeError, ValueError):
        return False
    return math.isfinite(g) and math.isfinite(m) and 15.0 <= g <= 500.0 and 0.5 <= m <= 25.0


def _evaluate_recent_scans(
    recent_scans: Sequence[Mapping[str, Any]],
    machine_id: str,
    decision_epoch: float,
    max_scan_age_sec: float,
) -> list[CandidateSource]:
    candidates: list[CandidateSource] = []
    for idx, scan in enumerate(recent_scans):
        sid = str(scan.get("scan_id", f"SCAN-{idx}")).strip()
        scan_machine = str(scan.get("machine_id", "")).strip()
        quality_ok = bool(scan.get("quality_ok", False))
        grammage = scan.get("scanner_grammage_gsm", scan.get("grammage_gsm"))
        moisture = scan.get("scanner_moisture_pct", scan.get("moisture_pct"))

        reason = ""
        eligible = True
        freshness = -1e9
        if scan_machine != machine_id:
            eligible = False
            reason = f"machine_mismatch:{scan_machine}!={machine_id}"
        elif not quality_ok:
            eligible = False
            reason = "scanner_quality_flag_false"
        elif not _is_valid_reading(grammage, moisture):
            eligible = False
            reason = "invalid_scanner_reading"
        else:
            try:
                scan_epoch = _parse_utc_epoch(str(scan.get("scan_ts", "")))
            except ValueError:
                eligible = False
                reason = "invalid_scan_timestamp"
                scan_epoch = 0.0
            if eligible:
                age_sec = decision_epoch - scan_epoch
                if age_sec < 0.0:
                    eligible = False
                    reason = f"future_scan_rejected:age={age_sec:.1f}s"
                elif age_sec > max_scan_age_sec:
                    eligible = False
                    reason = f"scan_stale:age={age_sec:.1f}s>{max_scan_age_sec:.1f}s"
                else:
                    freshness = -age_sec

        candidates.append(
            CandidateSource(
                source_id=sid,
                tier_name="RECENT_VALID_SCAN",
                tier_priority=TIER_RECENT_VALID_SCAN,
                grammage_gsm=float(grammage) if _is_valid_reading(grammage, moisture) else 0.0,
                moisture_pct=float(moisture) if _is_valid_reading(grammage, moisture) else 0.0,
                freshness_score=freshness,
                eligible=eligible,
                rejection_reason=reason,
            )
        )
    return candidates


def _evaluate_crew_baselines(
    baselines: Sequence[Mapping[str, Any]],
    machine_id: str,
    shift_id: str,
    grade: str,
) -> list[CandidateSource]:
    candidates: list[CandidateSource] = []
    for idx, bl in enumerate(baselines):
        bid = str(bl.get("baseline_id", f"BL-{idx}")).strip()
        m_ok = str(bl.get("machine_id", "")).strip() == machine_id
        s_ok = str(bl.get("shift_id", "")).strip() == shift_id
        g_ok = str(bl.get("grade", "")).strip() == grade
        grammage = bl.get("grammage_gsm")
        moisture = bl.get("moisture_pct")
        sample_count = int(bl.get("sample_count", 0) or 0)

        eligible = True
        reason = ""
        if not (m_ok and s_ok and g_ok):
            eligible = False
            reason = "crew_grade_machine_mismatch"
        elif sample_count <= 0:
            eligible = False
            reason = "empty_baseline_samples"
        elif not _is_valid_reading(grammage, moisture):
            eligible = False
            reason = "invalid_baseline_values"

        candidates.append(
            CandidateSource(
                source_id=bid,
                tier_name="CREW_GRADE_BASELINE",
                tier_priority=TIER_CREW_GRADE_BASELINE,
                grammage_gsm=float(grammage) if _is_valid_reading(grammage, moisture) else 0.0,
                moisture_pct=float(moisture) if _is_valid_reading(grammage, moisture) else 0.0,
                freshness_score=float(sample_count),
                eligible=eligible,
                rejection_reason=reason,
            )
        )
    return candidates


def _evaluate_speed_tiers(
    speed_tiers: Sequence[Mapping[str, Any]],
    wire_speed_m_min: float,
) -> list[CandidateSource]:
    candidates: list[CandidateSource] = []
    for idx, tier in enumerate(speed_tiers):
        tid = str(tier.get("tier_id", f"SPEED-{idx}")).strip()
        min_s = float(tier.get("min_speed_m_min", 0.0))
        max_s = float(tier.get("max_speed_m_min", 3000.0))
        grammage = tier.get("grammage_gsm")
        moisture = tier.get("moisture_pct")
        eligible = (min_s <= wire_speed_m_min < max_s) and _is_valid_reading(grammage, moisture)
        reason = "" if eligible else f"speed_{wire_speed_m_min:.1f}_outside_[{min_s},{max_s})"
        candidates.append(
            CandidateSource(
                source_id=tid,
                tier_name="SPEED_TIER_SAFE_DEFAULT",
                tier_priority=TIER_SPEED_TIER_SAFE_DEFAULT,
                grammage_gsm=float(grammage) if _is_valid_reading(grammage, moisture) else 0.0,
                moisture_pct=float(moisture) if _is_valid_reading(grammage, moisture) else 0.0,
                freshness_score=-(max_s - min_s),
                eligible=eligible,
                rejection_reason=reason,
            )
        )
    return candidates


def arbitrate_scanner_fallback(
    request: Mapping[str, Any],
    recent_scans: Sequence[Mapping[str, Any]],
    crew_baselines: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any],
) -> tuple[CandidateSource, list[CandidateSource], str]:
    """Select highest-priority eligible fallback source deterministically regardless of input order."""
    machine_id = str(request.get("machine_id", "PM-03")).strip()
    shift_id = str(request.get("shift_id", "SHIFT_A")).strip()
    grade = str(request.get("grade", "KRAFT_LINER_140")).strip()
    wire_speed = float(request.get("wire_speed_m_min", 850.0))
    decision_ts = str(request.get("decision_ts", "2026-11-18T08:30:00Z"))
    decision_epoch = _parse_utc_epoch(decision_ts)
    max_scan_age_sec = float(contract.get("max_scan_age_sec", 180.0))
    speed_tiers = contract.get("speed_tier_defaults") or [
        {"tier_id": "SAFE_FALLBACK", "min_speed_m_min": 0.0, "max_speed_m_min": 3000.0, "grammage_gsm": 120.0, "moisture_pct": 7.2}
    ]

    all_candidates = (
        _evaluate_recent_scans(recent_scans, machine_id, decision_epoch, max_scan_age_sec)
        + _evaluate_crew_baselines(crew_baselines, machine_id, shift_id, grade)
        + _evaluate_speed_tiers(speed_tiers, wire_speed)
    )
    # Canonical sort ensures identical arbitration regardless of candidate list order.
    ordered = sorted(
        all_candidates,
        key=lambda c: (0 if c.eligible else 1, c.tier_priority, -c.freshness_score, c.source_id),
    )

    eligible_candidates = [c for c in ordered if c.eligible]
    if eligible_candidates:
        winner = eligible_candidates[0]
        status_code = f"FALLBACK_OK_{winner.tier_name}"
        return winner, ordered, status_code

    safe_grammage = float(contract.get("default_target_grammage_gsm", 140.0))
    safe_moisture = float(contract.get("default_target_moisture_pct", 7.2))
    emergency = CandidateSource(
        source_id="CONTRACT_GLOBAL_DEFAULT",
        tier_name="SPEED_TIER_SAFE_DEFAULT",
        tier_priority=TIER_SPEED_TIER_SAFE_DEFAULT + 50,
        grammage_gsm=safe_grammage,
        moisture_pct=safe_moisture,
        freshness_score=0.0,
        eligible=True,
        rejection_reason="",
    )
    return emergency, ordered, "FALLBACK_CONTRACT_DEFAULT"
