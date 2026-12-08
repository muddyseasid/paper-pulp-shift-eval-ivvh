"""Public service facade for offline sheet-break drift and classification evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .drift_metrics import (
    BucketEvalReport,
    FeaturePsiReport,
    compute_feature_psi,
    evaluate_classification_bucket,
)


@dataclass(frozen=True)
class SheetDriftEvalReport:
    """Combined feature PSI drift report and stratified bucket classification metrics."""

    overall: BucketEvalReport
    buckets: tuple[BucketEvalReport, ...]
    psi_reports: tuple[FeaturePsiReport, ...]
    any_drift_alert: bool
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall.to_dict(),
            "buckets": [b.to_dict() for b in self.buckets],
            "psi_reports": [p.to_dict() for p in self.psi_reports],
            "any_drift_alert": self.any_drift_alert,
            "status_code": self.status_code,
        }


class SheetDriftEvalService:
    """Evaluates PSI drift across features and safe Precision/Recall/PR-AUC across buckets."""

    def __init__(self, psi_alert_threshold: float = 0.25, prob_threshold: float = 0.5) -> None:
        self.psi_alert_threshold = psi_alert_threshold
        self.prob_threshold = prob_threshold

    def evaluate(
        self,
        reference_features: Mapping[str, Sequence[float]],
        current_features: Mapping[str, Sequence[float]],
        prediction_records: Sequence[Mapping[str, Any]],
        *,
        prob_threshold: float | None = None,
        psi_alert_threshold: float | None = None,
    ) -> SheetDriftEvalReport:
        """Compute per-feature PSI and per-bucket Precision/Recall/PR-AUC without 0/0 crashes."""
        p_thresh = self.prob_threshold if prob_threshold is None else prob_threshold
        psi_thresh = self.psi_alert_threshold if psi_alert_threshold is None else psi_alert_threshold

        all_feat_names = sorted(set(reference_features.keys()) | set(current_features.keys()))
        psi_reports: list[FeaturePsiReport] = []
        for fname in all_feat_names:
            psi_reports.append(
                compute_feature_psi(
                    fname,
                    reference_features.get(fname, ()),
                    current_features.get(fname, ()),
                    alert_threshold=psi_thresh,
                )
            )

        overall = evaluate_classification_bucket(
            "overall",
            prediction_records,
            prob_threshold=p_thresh,
        )

        by_bucket: dict[str, list[Mapping[str, Any]]] = {}
        for rec in prediction_records:
            bname = str(rec.get("bucket", rec.get("grade", "default"))).strip() or "default"
            by_bucket.setdefault(bname, []).append(rec)

        bucket_reports = tuple(
            evaluate_classification_bucket(bname, by_bucket[bname], prob_threshold=p_thresh)
            for bname in sorted(by_bucket.keys())
        )

        any_alert = any(r.alert_triggered for r in psi_reports)
        if overall.eval_status == "EMPTY_DATASET" and not psi_reports:
            status = "EMPTY_EVALUATION"
        elif any_alert:
            status = "DRIFT_ALERT"
        elif overall.eval_status != "OK":
            status = overall.eval_status
        else:
            status = "OK"

        return SheetDriftEvalReport(
            overall=overall,
            buckets=bucket_reports,
            psi_reports=tuple(psi_reports),
            any_drift_alert=any_alert,
            status_code=status,
        )


def evaluate_sheet_drift(
    reference_features: Mapping[str, Sequence[float]],
    current_features: Mapping[str, Sequence[float]],
    prediction_records: Sequence[Mapping[str, Any]],
    *,
    prob_threshold: float = 0.5,
    psi_alert_threshold: float = 0.25,
) -> SheetDriftEvalReport:
    """Convenience helper to run offline sheet drift and bucket metric evaluation."""
    return SheetDriftEvalService(
        psi_alert_threshold=psi_alert_threshold,
        prob_threshold=prob_threshold,
    ).evaluate(
        reference_features=reference_features,
        current_features=current_features,
        prediction_records=prediction_records,
    )
