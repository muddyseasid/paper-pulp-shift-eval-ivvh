"""Same-shift/same-reel pairing, coverage-gated early-release decisions and report builder.

The shift report reuses the existing offline classification evaluator
(:class:`SheetDriftEvalService`) on *paired* records only.  The governing rules are:

1. A prediction and a re-inspection are paired only on the exact key
   ``(shift_id, reel_id)`` — same crew shift **and** same reel.
2. A prediction without a completed re-inspection is moved to
   ``pending_inspections`` and is **never** labelled as a no-break negative.
3. Conclusions are split into factual findings (safe to send at handover),
   provisional metrics (must carry coverage + uncertainty labeling) and
   decision-grade threshold basis (held until the release gates pass).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

from paper_pulp_feats.pulp_wal_db import canonical_json_bytes, utc_now_iso
from paper_pulp_feats.sheet_drift_eval.service import SheetDriftEvalService

from .errors import ShiftReportInputError

SHIFT_KEY_SEP = "|"

MATURITY_FINAL = "FINAL"
MATURITY_INTERIM = "INTERIM"
MATURITY_NO_PREDICTIONS = "NO_PREDICTIONS"

# Publication states for an individual conclusion.
STATE_CLEARED = "CLEARED"
STATE_CLEARED_PROVISIONAL = "CLEARED_PROVISIONAL"
STATE_HELD = "HELD"
STATE_NOT_PRESENT = "NOT_PRESENT"

TIER_FACT = "FACT"
TIER_WORKLIST = "WORKLIST"
TIER_INTERIM_METRIC = "INTERIM_METRIC"
TIER_DECISION_GATE = "DECISION_GATE"

# Threshold-basis verdicts.
VERDICT_READY_FINAL = "READY_FINAL"
VERDICT_READY_INTERIM = "READY_INTERIM"
VERDICT_HOLD_PENDING = "HOLD_PENDING_INSPECTION"
VERDICT_INSUFFICIENT_SAMPLE = "INSUFFICIENT_VERIFIED_SAMPLE"
VERDICT_NOT_EVALUABLE = "NOT_EVALUABLE_NO_VERIFIED_BREAKS"
VERDICT_NO_PREDICTIONS = "NO_PREDICTION_RECORDS"

_POSITIVE_RESULT_TOKENS = {
    "1",
    "true",
    "yes",
    "y",
    "break",
    "broken",
    "paper_break",
    "sheet_break",
    "break_confirmed",
    "confirmed_break",
    "break_found",
    "断纸",
    "断",
    "破裂",
    "断纸确认",
    "确认断纸",
    "有断纸",
    "是",
}
_NEGATIVE_RESULT_TOKENS = {
    "0",
    "false",
    "no",
    "n",
    "no_break",
    "no-break",
    "no break",
    "normal",
    "ok",
    "pass",
    "passed",
    "none",
    "clean",
    "无断纸",
    "未断纸",
    "正常",
    "合格",
    "否",
}
_PENDING_RESULT_TOKENS = {
    "",
    "pending",
    "pending_inspection",
    "inspection_pending",
    "waiting",
    "wait",
    "in_progress",
    "processing",
    "unknown",
    "unresolved",
    "待检",
    "待回检",
    "回检中",
    "待定",
    "未回检",
}

_WILSON_Z = {0.90: 1.6448536269514722, 0.95: 1.959963984540054, 0.99: 2.5758293035489004}


def build_shift_key(
    *,
    machine_id: str | None,
    shift_id: str,
    shift_date: str | None,
) -> str:
    """Build the stable per-shift report namespace key."""
    return SHIFT_KEY_SEP.join(
        [
            str(machine_id or "UNKNOWN_MACHINE").strip() or "UNKNOWN_MACHINE",
            str(shift_id).strip() or "UNKNOWN_SHIFT",
            str(shift_date or "UNKNOWN_DATE").strip() or "UNKNOWN_DATE",
        ]
    )


def compute_input_hash(
    *,
    shift_key: str,
    prob_threshold: float,
    policy: "ShiftReleasePolicy",
    predictions: Sequence[Mapping[str, Any]],
    inspections: Sequence[Mapping[str, Any]],
) -> str:
    """Content hash of everything that determines a report version.

    Identical retries (same payload, threshold and policy) map to the same
    hash and therefore reuse the existing version instead of minting a new one.
    """
    payload = {
        "schema": "shift_report_input_v1",
        "shift_key": shift_key,
        "prob_threshold": prob_threshold,
        "policy": policy.to_dict(),
        "predictions": list(predictions),
        "inspections": list(inspections),
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def compute_report_digest(report_body: Mapping[str, Any]) -> str:
    """SHA-256 digest over the canonical report body stored in the audit payload."""
    return hashlib.sha256(canonical_json_bytes(report_body)).hexdigest()


def wilson_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> tuple[float | None, float | None]:
    """Wilson score confidence interval for a binomial proportion (std-lib only)."""
    if trials <= 0:
        return None, None
    z = _WILSON_Z.get(round(confidence, 2), _WILSON_Z[0.95])
    phat = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (phat + z2 / (2.0 * trials)) / denom
    half = (z / denom) * math.sqrt(
        phat * (1.0 - phat) / trials + z2 / (4.0 * trials * trials)
    )
    return max(0.0, center - half), min(1.0, center + half)


@dataclass(frozen=True)
class ShiftReleasePolicy:
    """Deterministic gates deciding which report conclusions may be released first."""

    min_paired_reels: int = 8
    min_verified_breaks: int = 3
    min_coverage_for_interim: float = 0.60
    min_wilson_lower_recall_interim: float = 0.0
    allow_interim_threshold_basis: bool = False
    wilson_confidence: float = 0.95
    target_recall_hint: float = 0.90
    target_precision_hint: float = 0.60
    near_threshold_band: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "ShiftReleasePolicy":
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ShiftReportInputError("release_policy must be an object")
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = sorted(set(data) - known)
        if unknown:
            raise ShiftReportInputError(
                f"Unknown release_policy fields: {', '.join(unknown)}",
                extra={"unknown_fields": unknown},
            )
        values: dict[str, Any] = {}
        for name in known:
            if name in data:
                values[name] = data[name]
        for int_field in ("min_paired_reels", "min_verified_breaks"):
            if int_field in values:
                values[int_field] = int(values[int_field])
        for float_field in (
            "min_coverage_for_interim",
            "min_wilson_lower_recall_interim",
            "wilson_confidence",
            "target_recall_hint",
            "target_precision_hint",
            "near_threshold_band",
        ):
            if float_field in values and values[float_field] is not None:
                values[float_field] = float(values[float_field])
        for bool_field in ("allow_interim_threshold_basis",):
            if bool_field in values:
                values[bool_field] = bool(values[bool_field])
        return cls(**values)


@dataclass(frozen=True)
class PairRow:
    """One prediction joined to a completed same-shift/same-reel re-inspection."""

    reel_id: str
    shift_id: str
    grade: str | None
    pred_prob: float
    predicted_positive: bool
    label: int
    verdict: str
    inspection_result: str | None
    inspected_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PendingReel:
    """A predicted reel whose re-inspection is missing or not yet conclusive."""

    reel_id: str
    shift_id: str
    grade: str | None
    pred_prob: float
    predicted_positive: bool
    reason_code: str
    reason: str
    predicted_alert: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OrphanInspection:
    """A re-inspection with no matching prediction in this shift's feed."""

    reel_id: str
    shift_id: str
    grade: str | None
    label: int
    inspection_result: str | None
    inspected_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExcludedRecord:
    """Record carrying an explicit shift id different from the report shift."""

    reel_id: str
    shift_id: str
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairingResult:
    shift_key: str
    target_shift_id: str
    pairs: tuple[PairRow, ...]
    pending_inspections: tuple[PendingReel, ...]
    orphan_inspections: tuple[OrphanInspection, ...]
    excluded_other_shift: tuple[ExcludedRecord, ...]
    duplicate_prediction_keys: tuple[str, ...]
    duplicate_inspection_keys: tuple[str, ...]

    @property
    def prediction_in_scope(self) -> int:
        return len(self.pairs) + len(self.pending_inspections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pairs": [p.to_dict() for p in self.pairs],
            "pending_inspections": [p.to_dict() for p in self.pending_inspections],
            "unmatched_inspections": [o.to_dict() for o in self.orphan_inspections],
            "excluded_other_shift": [e.to_dict() for e in self.excluded_other_shift],
            "duplicate_prediction_keys": list(self.duplicate_prediction_keys),
            "duplicate_inspection_keys": list(self.duplicate_inspection_keys),
        }


@dataclass(frozen=True)
class ConclusionDecision:
    """One report conclusion with its immediate-release decision and gate evidence."""

    key: str
    title: str
    tier: str
    state: str
    reason_code: str
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_reel_id(record: Mapping[str, Any], kind: str, index: int) -> str:
    reel_id = str(record.get("reel_id") or record.get("reel_no") or "").strip()
    if not reel_id:
        raise ShiftReportInputError(
            f"{kind}[{index}] is missing non-empty 'reel_id'",
            extra={"record_index": index, "kind": kind},
        )
    return reel_id


def _effective_shift(record: Mapping[str, Any], target_shift_id: str) -> str:
    return str(record.get("shift_id") or record.get("crew_shift") or "").strip() or target_shift_id


def resolve_inspection_label(record: Mapping[str, Any]) -> tuple[int | None, str | None]:
    """Resolve a re-inspection record to ``(label, raw_result)``.

    Returns ``(None, raw)`` for records that exist but are still pending /
    inconclusive; such reels stay on the pending list instead of becoming
    implicit no-break negatives.  Unparseable conclusive values raise.
    """
    raw_result = None
    for key in ("inspection_result", "result", "conclusion", "break_result", "recheck_result"):
        if key in record and record[key] is not None:
            raw_result = str(record[key]).strip()
            break

    if "label" in record and record["label"] is not None:
        raw_label = record["label"]
        if isinstance(raw_label, bool):
            return (1 if raw_label else 0), raw_result
        if isinstance(raw_label, (int, float)):
            return (1 if int(raw_label) == 1 else 0), raw_result
        token = str(raw_label).strip().lower()
        if token in _POSITIVE_RESULT_TOKENS:
            return 1, raw_result or str(raw_label)
        if token in _NEGATIVE_RESULT_TOKENS:
            return 0, raw_result or str(raw_label)
        if token in _PENDING_RESULT_TOKENS:
            return None, raw_result or str(raw_label)
        raise ShiftReportInputError(
            f"Unsupported inspection label {raw_label!r}; expected 0/1 or a break/no-break token",
            extra={"raw_label": raw_label},
        )

    for key in ("break_confirmed", "is_break", "has_break", "sheet_break", "paper_break"):
        if key in record and record[key] is not None:
            value = record[key]
            if isinstance(value, bool):
                return (1 if value else 0), raw_result or key
            token = str(value).strip().lower()
            if token in _POSITIVE_RESULT_TOKENS or token in ("1", "true"):
                return 1, raw_result or str(value)
            if token in _NEGATIVE_RESULT_TOKENS or token in ("0", "false"):
                return 0, raw_result or str(value)

    if raw_result is not None:
        token = raw_result.strip().lower()
        if token in _POSITIVE_RESULT_TOKENS:
            return 1, raw_result
        if token in _NEGATIVE_RESULT_TOKENS:
            return 0, raw_result
        if token in _PENDING_RESULT_TOKENS:
            return None, raw_result
        raise ShiftReportInputError(
            f"Unsupported inspection result {raw_result!r}",
            extra={"raw_result": raw_result},
        )

    # A re-inspection row with no conclusion field yet is effectively outstanding.
    return None, None


def _pred_prob(record: Mapping[str, Any]) -> float:
    for key in ("pred_prob", "probability", "pred_score", "score", "break_prob"):
        if key in record and record[key] is not None:
            try:
                return min(1.0, max(0.0, float(record[key])))
            except (TypeError, ValueError) as exc:
                raise ShiftReportInputError(
                    f"Invalid prediction probability {record[key]!r} for reel {record.get('reel_id')!r}"
                ) from exc
    return 0.0


def pair_shift_records(
    *,
    shift_key: str,
    target_shift_id: str,
    predictions: Sequence[Mapping[str, Any]],
    inspections: Sequence[Mapping[str, Any]],
    prob_threshold: float,
) -> PairingResult:
    """Join predictions and re-inspections strictly by ``(shift_id, reel_id)``."""
    # Index in-scope re-inspections by the exact pairing key.  First occurrence
    # wins for duplicate feeds; the duplicate key is reported for governance.
    inspection_index: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_inspection_keys: list[str] = []
    excluded_inspections: list[ExcludedRecord] = []
    for idx, rec in enumerate(inspections):
        reel_id = _require_reel_id(rec, "inspections", idx)
        rec_shift = _effective_shift(rec, target_shift_id)
        if rec_shift != target_shift_id:
            excluded_inspections.append(ExcludedRecord(reel_id, rec_shift, "inspection"))
            continue
        key = (rec_shift, reel_id)
        if key in inspection_index:
            label = f"{rec_shift}{SHIFT_KEY_SEP}{reel_id}"
            if label not in duplicate_inspection_keys:
                duplicate_inspection_keys.append(label)
            continue
        label_value, raw_result = resolve_inspection_label(rec)
        inspection_index[key] = {
            "record": rec,
            "label": label_value,
            "raw_result": raw_result,
            "inspected_at": str(rec.get("inspected_at") or rec.get("label_ts") or "").strip() or None,
            "grade": str(rec.get("grade") or rec.get("bucket") or "").strip() or None,
        }

    pairs: list[PairRow] = []
    pending: list[PendingReel] = []
    orphan_inspections: list[OrphanInspection] = []
    excluded_predictions: list[ExcludedRecord] = []
    duplicate_prediction_keys: list[str] = []
    seen_pred_keys: set[tuple[str, str]] = set()

    for idx, rec in enumerate(predictions):
        reel_id = _require_reel_id(rec, "predictions", idx)
        rec_shift = _effective_shift(rec, target_shift_id)
        if rec_shift != target_shift_id:
            excluded_predictions.append(ExcludedRecord(reel_id, rec_shift, "prediction"))
            continue
        key = (rec_shift, reel_id)
        if key in seen_pred_keys:
            label = f"{rec_shift}{SHIFT_KEY_SEP}{reel_id}"
            if label not in duplicate_prediction_keys:
                duplicate_prediction_keys.append(label)
        seen_pred_keys.add(key)

        grade = str(rec.get("grade") or rec.get("bucket") or rec.get("paper_grade") or "").strip() or None
        prob = _pred_prob(rec)
        predicted_positive = prob >= prob_threshold
        inspection = inspection_index.get(key)

        if inspection is None:
            pending.append(
                PendingReel(
                    reel_id=reel_id,
                    shift_id=rec_shift,
                    grade=grade,
                    pred_prob=round(prob, 8),
                    predicted_positive=predicted_positive,
                    reason_code="MISSING_INSPECTION",
                    reason="该卷尚无同班同卷回检记录，按回检未齐处理，不计为无断纸",
                    predicted_alert=predicted_positive,
                )
            )
            continue

        if inspection["label"] is None:
            pending.append(
                PendingReel(
                    reel_id=reel_id,
                    shift_id=rec_shift,
                    grade=grade,
                    pred_prob=round(prob, 8),
                    predicted_positive=predicted_positive,
                    reason_code="INSPECTION_RESULT_PENDING",
                    reason="回检记录已到但结论待定，仍按缺回检处理，不计为无断纸",
                    predicted_alert=predicted_positive,
                )
            )
            continue

        label = int(inspection["label"])
        if label == 1 and predicted_positive:
            verdict = "TP"
        elif label == 0 and predicted_positive:
            verdict = "FP"
        elif label == 0 and not predicted_positive:
            verdict = "TN"
        else:
            verdict = "FN"
        pairs.append(
            PairRow(
                reel_id=reel_id,
                shift_id=rec_shift,
                grade=grade,
                pred_prob=round(prob, 8),
                predicted_positive=predicted_positive,
                label=label,
                verdict=verdict,
                inspection_result=inspection["raw_result"],
                inspected_at=inspection["inspected_at"],
            )
        )

    paired_keys = {(p.shift_id, p.reel_id) for p in pairs}
    pending_keys = {(p.shift_id, p.reel_id) for p in pending}
    for key, entry in inspection_index.items():
        if key in paired_keys or key in pending_keys:
            continue
        if entry["label"] is None:
            # Conclusive-less inspection rows are already represented via their
            # prediction when one exists; without a prediction they are orphans
            # with an unresolved result and are listed separately as well.
            orphan_inspections.append(
                OrphanInspection(
                    reel_id=key[1],
                    shift_id=key[0],
                    grade=entry["grade"],
                    label=0,
                    inspection_result=entry["raw_result"],
                    inspected_at=entry["inspected_at"],
                )
            )
        else:
            orphan_inspections.append(
                OrphanInspection(
                    reel_id=key[1],
                    shift_id=key[0],
                    grade=entry["grade"],
                    label=int(entry["label"]),
                    inspection_result=entry["raw_result"],
                    inspected_at=entry["inspected_at"],
                )
            )

    return PairingResult(
        shift_key=shift_key,
        target_shift_id=target_shift_id,
        pairs=tuple(pairs),
        pending_inspections=tuple(pending),
        orphan_inspections=tuple(orphan_inspections),
        excluded_other_shift=tuple(excluded_predictions + excluded_inspections),
        duplicate_prediction_keys=tuple(duplicate_prediction_keys),
        duplicate_inspection_keys=tuple(duplicate_inspection_keys),
    )


def _decision(
    *,
    key: str,
    title: str,
    tier: str,
    state: str,
    reason_code: str,
    reason: str,
    evidence: Mapping[str, Any] | None = None,
) -> ConclusionDecision:
    return ConclusionDecision(
        key=key,
        title=title,
        tier=tier,
        state=state,
        reason_code=reason_code,
        reason=reason,
        evidence=dict(evidence or {}),
    )


def _build_release_decisions(
    *,
    pairing: PairingResult,
    overall: Mapping[str, Any],
    policy: ShiftReleasePolicy,
    prob_threshold: float,
    coverage_ratio: float | None,
    recall_low: float | None,
    recall_high: float | None,
    maturity: str,
) -> tuple[list[ConclusionDecision], dict[str, Any]]:
    """Apply the deterministic early-release gate policy."""
    pairs = pairing.pairs
    pending = pairing.pending_inspections
    orphans = pairing.orphan_inspections
    tp = int(overall.get("tp", 0))
    fp = int(overall.get("fp", 0))
    tn = int(overall.get("tn", 0))
    fn = int(overall.get("fn", 0))
    pos_count = int(overall.get("positive_count", 0))
    recall = overall.get("recall")
    precision = overall.get("precision")

    fn_rows = [p for p in pairs if p.verdict == "FN"]
    tp_rows = [p for p in pairs if p.verdict == "TP"]
    fp_rows = [p for p in pairs if p.verdict == "FP"]

    decisions: list[ConclusionDecision] = []

    decisions.append(
        _decision(
            key="verified_missed_breaks",
            title="已确认漏报卷清单（回检=断纸 且 预警未触发）",
            tier=TIER_FACT,
            state=STATE_CLEARED if fn_rows else STATE_NOT_PRESENT,
            reason_code="VERIFIED_PAIR_FACT" if fn_rows else "NO_MISSED_BREAKS_VERIFIED",
            reason=(
                f"{len(fn_rows)} 卷经同班同卷回检确认断纸但预警未触发，属已核对事实，"
                "交班即可先发排查清单，不必等待其余回检。"
                if fn_rows
                else "当前已配对卷中没有已确认的漏报卷。"
            ),
            evidence={"fn_count": len(fn_rows), "reel_ids": [p.reel_id for p in fn_rows]},
        )
    )
    decisions.append(
        _decision(
            key="verified_alerted_breaks",
            title="已确认命中的断纸预警（TP）",
            tier=TIER_FACT,
            state=STATE_CLEARED if tp_rows else STATE_NOT_PRESENT,
            reason_code="VERIFIED_PAIR_FACT" if tp_rows else "NO_CONFIRMED_HITS",
            reason=(
                f"{len(tp_rows)} 卷预警与回检断纸结论一致，可立即用于断纸原因排查。"
                if tp_rows
                else "当前已配对卷中没有已确认命中的断纸预警。"
            ),
            evidence={"tp_count": len(tp_rows), "reel_ids": [p.reel_id for p in tp_rows]},
        )
    )
    decisions.append(
        _decision(
            key="confirmed_false_alarms",
            title="已确认误报卷（FP）",
            tier=TIER_FACT,
            state=STATE_CLEARED if fp_rows else STATE_NOT_PRESENT,
            reason_code="VERIFIED_PAIR_FACT" if fp_rows else "NO_CONFIRMED_FALSE_ALARMS",
            reason=(
                f"{len(fp_rows)} 卷预警触发但回检无断纸，可作为阈值/误报核对的已核对证据。"
                if fp_rows
                else "当前已配对卷中没有已确认误报。"
            ),
            evidence={"fp_count": len(fp_rows), "reel_ids": [p.reel_id for p in fp_rows]},
        )
    )
    decisions.append(
        _decision(
            key="verified_pair_detail",
            title="同班同卷配对明细（TP/FP/TN/FN 逐卷）",
            tier=TIER_FACT,
            state=STATE_CLEARED if pairs else STATE_NOT_PRESENT,
            reason_code="PAIRED_DETAIL_AVAILABLE" if pairs else "NO_COMPLETED_PAIRS",
            reason=(
                f"{len(pairs)} 个同班同卷预测-回检配对已核对，明细可随报告先发。"
                if pairs
                else "尚无完成配对的卷，暂无可发布的逐卷核对明细。"
            ),
            evidence={"paired_count": len(pairs)},
        )
    )
    decisions.append(
        _decision(
            key="pending_inspection_worklist",
            title="缺回检卷清单（单列，不计无断纸）",
            tier=TIER_WORKLIST,
            state=STATE_CLEARED if pending else STATE_NOT_PRESENT,
            reason_code="PENDING_WORKLIST_READY" if pending else "ALL_INSPECTIONS_RETURNED",
            reason=(
                f"{len(pending)} 卷缺少同班同卷回检或结论待定，单列给回检班组催办；"
                "这些卷不进入混淆矩阵，不得计为无断纸。"
                if pending
                else "本班预测卷回检已全部齐套。"
            ),
            evidence={
                "pending_count": len(pending),
                "reel_ids": [p.reel_id for p in pending],
                "missing": [p.reel_id for p in pending if p.reason_code == "MISSING_INSPECTION"],
                "pending_result": [
                    p.reel_id for p in pending if p.reason_code == "INSPECTION_RESULT_PENDING"
                ],
            },
        )
    )
    decisions.append(
        _decision(
            key="unmatched_inspection_list",
            title="有回检但无同班同卷预测的记录",
            tier=TIER_WORKLIST,
            state=STATE_CLEARED if orphans else STATE_NOT_PRESENT,
            reason_code="ORPHAN_INSPECTIONS_PRESENT" if orphans else "NO_ORPHAN_INSPECTIONS",
            reason=(
                f"{len(orphans)} 条回检找不到本班同卷预测，单列供数据链路核查，不参与召回率。"
                if orphans
                else "没有孤立回检记录。"
            ),
            evidence={"orphan_count": len(orphans), "reel_ids": [o.reel_id for o in orphans]},
        )
    )

    if recall is None:
        recall_state = STATE_HELD
        recall_code = "NO_VERIFIED_BREAKS_FOR_RECALL"
        recall_reason = (
            "已配对卷中没有回检确认的断纸正例，召回率无定义；"
            "此时不得用召回率作为阈值调整依据。"
        )
    elif maturity == MATURITY_INTERIM:
        recall_state = STATE_CLEARED_PROVISIONAL
        recall_code = "PROVISIONAL_PARTIAL_COVERAGE"
        recall_reason = (
            f"当前召回率为已配对 {len(pairs)} 卷上的临时值 "
            f"{recall:.4f}（Wilson 95% 下界 {recall_low:.4f}），覆盖 "
            f"{coverage_ratio:.2%}；先回检子集可能偏向正常卷，"
            "漏报可能被低估，必须随'临时'标注发布并在回检齐后重算。"
        )
    else:
        recall_state = STATE_CLEARED
        recall_code = "FINAL_RECALL_WITH_INTERVAL"
        recall_reason = (
            f"回检已齐，召回率 {recall:.4f}（Wilson 95% 区间 "
            f"[{recall_low:.4f}, {recall_high:.4f}]），可作为值班长核对阈值的指标。"
        )
    decisions.append(
        _decision(
            key="interim_recall_metric",
            title="配对口径召回率与不确定性区间（临时/最终）",
            tier=TIER_INTERIM_METRIC,
            state=recall_state,
            reason_code=recall_code,
            reason=recall_reason,
            evidence={
                "recall_point": recall,
                "recall_wilson_lower_95": recall_low,
                "recall_wilson_upper_95": recall_high,
                "precision_point": precision,
                "verified_breaks": pos_count,
                "coverage_ratio": coverage_ratio,
                "maturity": maturity,
            },
        )
    )

    # Decision-grade threshold basis gate.
    gate_evidence = {
        "maturity": maturity,
        "prob_threshold": prob_threshold,
        "coverage_ratio": coverage_ratio,
        "coverage_complete": len(pending) == 0 and maturity != MATURITY_NO_PREDICTIONS,
        "paired_reels": len(pairs),
        "min_paired_reels": policy.min_paired_reels,
        "verified_breaks": pos_count,
        "min_verified_breaks": policy.min_verified_breaks,
        "pending_inspections": len(pending),
        "recall_point": recall,
        "recall_wilson_lower_95": recall_low,
        "min_coverage_for_interim": policy.min_coverage_for_interim,
        "min_wilson_lower_recall_interim": policy.min_wilson_lower_recall_interim,
        "allow_interim_threshold_basis": policy.allow_interim_threshold_basis,
    }
    threshold_decision, threshold_review = _threshold_gate(
        pairing=pairing,
        overall=overall,
        policy=policy,
        prob_threshold=prob_threshold,
        coverage_ratio=coverage_ratio,
        recall_low=recall_low,
        recall_high=recall_high,
        maturity=maturity,
        gate_evidence=gate_evidence,
    )
    decisions.append(threshold_decision)

    publishable_now = [
        d.key for d in decisions if d.state in (STATE_CLEARED, STATE_CLEARED_PROVISIONAL)
    ]
    provisional = [d.key for d in decisions if d.state == STATE_CLEARED_PROVISIONAL]
    held = [d.key for d in decisions if d.state == STATE_HELD]
    not_present = [d.key for d in decisions if d.state == STATE_NOT_PRESENT]

    threshold_review["early_release"] = {
        "publishable_now": publishable_now,
        "publishable_with_provisional_label": provisional,
        "held": held,
        "not_present": not_present,
    }
    return decisions, threshold_review


def _threshold_gate(
    *,
    pairing: PairingResult,
    overall: Mapping[str, Any],
    policy: ShiftReleasePolicy,
    prob_threshold: float,
    coverage_ratio: float | None,
    recall_low: float | None,
    recall_high: float | None,
    maturity: str,
    gate_evidence: dict[str, Any],
) -> tuple[ConclusionDecision, dict[str, Any]]:
    tp = int(overall.get("tp", 0))
    fp = int(overall.get("fp", 0))
    fn = int(overall.get("fn", 0))
    tn = int(overall.get("tn", 0))
    pos_count = int(overall.get("positive_count", 0))
    pred_pos_count = int(overall.get("predicted_positive_count", 0))
    recall = overall.get("recall")
    precision = overall.get("precision")
    pending = pairing.pending_inspections

    # Confirmed misses whose score sits just below the reviewed threshold:
    # these are the reels a threshold lowering could plausibly recover.
    near_misses = [
        {
            "reel_id": p.reel_id,
            "grade": p.grade,
            "pred_prob": p.pred_prob,
            "gap_to_threshold": round(prob_threshold - p.pred_prob, 8),
        }
        for p in pairing.pairs
        if p.verdict == "FN"
        and p.pred_prob < prob_threshold
        and p.pred_prob >= prob_threshold - policy.near_threshold_band
    ]

    hints: list[dict[str, Any]] = []
    if maturity == MATURITY_INTERIM and pending:
        hints.append(
            {
                "code": "EARLY_RETURN_SELECTION_BIAS",
                "severity": "warning",
                "message": (
                    "回检未齐时已配对卷只是先回检子集，断纸/疑难卷回检往往更晚；"
                    "临时召回率可能高估、漏报被低估。Wilson 区间只刻画抽样不确定性，"
                    "不覆盖该选择偏差；缺回检卷已单列且未计为无断纸。"
                ),
            }
        )
    if recall is not None and recall < policy.target_recall_hint:
        hints.append(
            {
                "code": "RECALL_BELOW_TARGET",
                "severity": "info",
                "provisional": maturity == MATURITY_INTERIM,
                "message": (
                    f"召回率点估计 {recall:.1%} 低于参考目标 {policy.target_recall_hint:.0%}"
                    f"（{fn} 卷已确认断纸未预警）。值班长可在回检齐套后评估下调预警阈值；"
                    "报告只提供核对依据，不自动调整阈值。"
                ),
            }
        )
    if near_misses:
        ids = ", ".join(f"{m['reel_id']}({m['pred_prob']:.2f})" for m in near_misses)
        hints.append(
            {
                "code": "NEAR_THRESHOLD_MISSES",
                "severity": "info",
                "message": (
                    f"临界概率漏报卷：{ids}；其 pred_prob 距当前阈值不超过 "
                    f"{policy.near_threshold_band:.2f}，下调阈值可能覆盖，"
                    "但须以回检齐套后的重算结果为准。"
                ),
            }
        )
    if precision is not None and precision < policy.target_precision_hint and fp > 0:
        hints.append(
            {
                "code": "LOW_PRECISION_FALSE_ALARMS",
                "severity": "info",
                "provisional": maturity == MATURITY_INTERIM,
                "message": (
                    f"精确率 {precision:.1%} 低于参考 {policy.target_precision_hint:.0%}，"
                    f"已确认误报 {fp} 卷；调整阈值前应同时核对误报代价，避免下调阈值后误报放大。"
                ),
            }
        )

    review: dict[str, Any] = {
        "verdict": VERDICT_HOLD_PENDING,
        "eligible_as_threshold_basis": False,
        "maturity": maturity,
        "prob_threshold": prob_threshold,
        "recall_point": recall,
        "recall_wilson_lower_95": recall_low,
        "recall_wilson_upper_95": recall_high,
        "precision_point": precision,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "verified_breaks": pos_count,
        "predicted_positive_count": pred_pos_count,
        "coverage_ratio": coverage_ratio,
        "gate_failures": [],
        "near_threshold_missed_reels": near_misses,
        "advisory_hints": hints,
        "policy": policy.to_dict(),
    }

    if maturity == MATURITY_NO_PREDICTIONS:
        decision = _decision(
            key="threshold_adjustment_basis",
            title="召回率能否作为调整预警阈值的依据（决策级结论）",
            tier=TIER_DECISION_GATE,
            state=STATE_HELD,
            reason_code="NO_PREDICTION_RECORDS",
            reason="本班没有预测记录，无法评估召回率。",
            evidence=gate_evidence,
        )
        review["verdict"] = VERDICT_NO_PREDICTIONS
        return decision, review

    if recall is None:
        decision = _decision(
            key="threshold_adjustment_basis",
            title="召回率能否作为调整预警阈值的依据（决策级结论）",
            tier=TIER_DECISION_GATE,
            state=STATE_HELD,
            reason_code="NO_VERIFIED_BREAKS_FOR_RECALL",
            reason="已配对卷无回检确认断纸正例，召回率无定义，不能作为调阈值依据。",
            evidence=gate_evidence,
        )
        review["verdict"] = VERDICT_NOT_EVALUABLE
        review["gate_failures"].append("NO_VERIFIED_BREAKS")
        return decision, review

    sample_failures: list[str] = []
    if len(pairing.pairs) < policy.min_paired_reels:
        sample_failures.append("PAIRED_SAMPLE_BELOW_MIN")
    if pos_count < policy.min_verified_breaks:
        sample_failures.append("VERIFIED_BREAKS_BELOW_MIN")

    coverage_complete = len(pending) == 0
    if coverage_complete and not sample_failures:
        review["verdict"] = VERDICT_READY_FINAL
        review["eligible_as_threshold_basis"] = True
        decision = _decision(
            key="threshold_adjustment_basis",
            title="召回率能否作为调整预警阈值的依据（决策级结论）",
            tier=TIER_DECISION_GATE,
            state=STATE_CLEARED,
            reason_code="THRESHOLD_BASIS_READY_FINAL",
            reason=(
                f"回检全部齐套（覆盖 {coverage_ratio:.2%}），配对 {len(pairing.pairs)} 卷、"
                f"确认断纸 {pos_count} 卷均达下限；召回率 {recall:.4f}，"
                f"Wilson 95% 下界 {recall_low:.4f}。该召回率可交值班长作为"
                "调整预警阈值的核对依据；是否调阈值由值班长结合误报与排查资源决定。"
            ),
            evidence=gate_evidence,
        )
        return decision, review

    if not coverage_complete:
        interim_coverage_ok = (
            coverage_ratio is not None and coverage_ratio >= policy.min_coverage_for_interim
        )
        interim_bound_ok = recall_low is not None and recall_low >= policy.min_wilson_lower_recall_interim
        interim_ok = not sample_failures and interim_coverage_ok and interim_bound_ok
        if policy.allow_interim_threshold_basis and interim_ok:
            review["verdict"] = VERDICT_READY_INTERIM
            review["eligible_as_threshold_basis"] = True
            decision = _decision(
                key="threshold_adjustment_basis",
                title="召回率能否作为调整预警阈值的依据（决策级结论）",
                tier=TIER_DECISION_GATE,
                state=STATE_CLEARED_PROVISIONAL,
                reason_code="THRESHOLD_BASIS_READY_INTERIM",
                reason=(
                    "临时闸门全部通过，可先发'临时阈值核对意见'，但必须标注回检未齐；"
                    "晚到回检重算后须以新版审计发布结果为准。"
                ),
                evidence=gate_evidence,
            )
            return decision, review

        failures = ["PENDING_INSPECTIONS_REMAINING", *sample_failures]
        if not interim_coverage_ok:
            failures.append("COVERAGE_BELOW_INTERIM_MIN")
        if not interim_bound_ok:
            failures.append("WILSON_LOWER_BELOW_FLOOR")
        review["gate_failures"] = failures
        decision = _decision(
            key="threshold_adjustment_basis",
            title="召回率能否作为调整预警阈值的依据（决策级结论）",
            tier=TIER_DECISION_GATE,
            state=STATE_HELD,
            reason_code="THRESHOLD_BASIS_HOLD",
            reason=(
                "回检未齐且/或样本量不足，当前召回率是先回检子集上的临时值，"
                "不能作为调整预警阈值的正式依据；先发布已核对的漏报/命中/误报清单与"
                "缺回检催办单，待晚到回检齐套后重算、审计并发布新版。"
                f"未过闸门：{', '.join(failures)}。"
            ),
            evidence=gate_evidence,
        )
        review["verdict"] = VERDICT_HOLD_PENDING
        return decision, review

    review["gate_failures"] = sample_failures
    decision = _decision(
        key="threshold_adjustment_basis",
        title="召回率能否作为调整预警阈值的依据（决策级结论）",
        tier=TIER_DECISION_GATE,
        state=STATE_HELD,
        reason_code="THRESHOLD_BASIS_INSUFFICIENT_SAMPLE",
        reason=(
            f"回检虽已齐套，但配对样本 {len(pairing.pairs)} 卷或确认断纸 {pos_count} 卷"
            f"未达闸门下限（{policy.min_paired_reels}/{policy.min_verified_breaks}），"
            "召回率统计可靠性不足，建议累积更多班次后再用于阈值调整。"
        ),
        evidence=gate_evidence,
    )
    review["verdict"] = VERDICT_INSUFFICIENT_SAMPLE
    return decision, review


def build_shift_report(
    *,
    shift_key: str,
    machine_id: str | None,
    shift_id: str,
    shift_date: str | None,
    predictions: Sequence[Mapping[str, Any]],
    inspections: Sequence[Mapping[str, Any]],
    prob_threshold: float,
    policy: ShiftReleasePolicy | None = None,
    eval_service: SheetDriftEvalService | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the complete shift break report body from raw prediction/inspection feeds."""
    policy = policy or ShiftReleasePolicy()
    generated_at = generated_at or utc_now_iso()

    pairing = pair_shift_records(
        shift_key=shift_key,
        target_shift_id=str(shift_id).strip(),
        predictions=predictions,
        inspections=inspections,
        prob_threshold=prob_threshold,
    )

    paired_records = [
        {
            "reel_id": row.reel_id,
            "bucket": row.grade or "default",
            "grade": row.grade or "default",
            "label": row.label,
            "pred_prob": row.pred_prob,
        }
        for row in pairing.pairs
    ]
    evaluator = eval_service or SheetDriftEvalService()
    drift_report = evaluator.evaluate(
        reference_features={},
        current_features={},
        prediction_records=paired_records,
        prob_threshold=prob_threshold,
    )
    overall = drift_report.overall.to_dict()
    grade_buckets = [bucket.to_dict() for bucket in drift_report.buckets]

    pos_count = int(overall.get("positive_count", 0))
    pred_pos_count = int(overall.get("predicted_positive_count", 0))
    recall = overall.get("recall")
    precision = overall.get("precision")
    recall_low, recall_high = wilson_interval(
        int(overall.get("tp", 0)), pos_count, confidence=policy.wilson_confidence
    )
    precision_low, precision_high = wilson_interval(
        int(overall.get("tp", 0)), pred_pos_count, confidence=policy.wilson_confidence
    )

    prediction_in_scope = pairing.prediction_in_scope
    coverage_ratio: float | None = (
        len(pairing.pairs) / prediction_in_scope if prediction_in_scope > 0 else None
    )
    if prediction_in_scope == 0:
        maturity = MATURITY_NO_PREDICTIONS
    elif pairing.pending_inspections:
        maturity = MATURITY_INTERIM
    else:
        maturity = MATURITY_FINAL

    decisions, threshold_review = _build_release_decisions(
        pairing=pairing,
        overall=overall,
        policy=policy,
        prob_threshold=prob_threshold,
        coverage_ratio=coverage_ratio,
        recall_low=recall_low,
        recall_high=recall_high,
        maturity=maturity,
    )

    fn_rows = [p.to_dict() for p in pairing.pairs if p.verdict == "FN"]
    tp_rows = [p.to_dict() for p in pairing.pairs if p.verdict == "TP"]
    fp_rows = [p.to_dict() for p in pairing.pairs if p.verdict == "FP"]
    tn_ids = [p.reel_id for p in pairing.pairs if p.verdict == "TN"]

    report: dict[str, Any] = {
        "report_kind": "SHIFT_BREAK_REPORT",
        "schema_version": "shift_break_report_v1",
        "shift_key": shift_key,
        "machine_id": machine_id,
        "shift_id": str(shift_id).strip(),
        "shift_date": shift_date,
        "prob_threshold": prob_threshold,
        "generated_at": generated_at,
        "maturity": maturity,
        "counts": {
            "predictions_received": len(predictions),
            "inspections_received": len(inspections),
            "predictions_in_shift": prediction_in_scope,
            "paired_total": len(pairing.pairs),
            "pending_inspection_total": len(pairing.pending_inspections),
            "unmatched_inspection_total": len(pairing.orphan_inspections),
            "excluded_other_shift_total": len(pairing.excluded_other_shift),
            "duplicate_prediction_keys": len(pairing.duplicate_prediction_keys),
            "duplicate_inspection_keys": len(pairing.duplicate_inspection_keys),
        },
        "pairing": pairing.to_dict(),
        "confirmed_missed_breaks": fn_rows,
        "confirmed_alerted_breaks": tp_rows,
        "confirmed_false_alarms": fp_rows,
        "true_negative_reel_ids": tn_ids,
        "paired_evaluation": overall,
        "grade_buckets": grade_buckets,
        "recall_uncertainty": {
            "method": "wilson_score_interval",
            "confidence": policy.wilson_confidence,
            "recall_point": recall,
            "recall_wilson_lower": recall_low,
            "recall_wilson_upper": recall_high,
            "precision_point": precision,
            "precision_wilson_lower": precision_low,
            "precision_wilson_upper": precision_high,
            "verified_breaks": pos_count,
        },
        "coverage": {
            "paired": len(pairing.pairs),
            "predictions_in_shift": prediction_in_scope,
            "coverage_ratio": round(coverage_ratio, 8) if coverage_ratio is not None else None,
            "complete": len(pairing.pending_inspections) == 0 and prediction_in_scope > 0,
        },
        "release_policy": policy.to_dict(),
        "release_decisions": [d.to_dict() for d in decisions],
        "early_release": threshold_review.pop("early_release"),
        "threshold_review": threshold_review,
    }
    return report
