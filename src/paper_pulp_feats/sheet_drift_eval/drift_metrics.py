"""PSI drift calculator and safe classification evaluator for imbalanced/empty buckets."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

DEFAULT_PSI_EPS = 1e-6


@dataclass(frozen=True)
class FeaturePsiReport:
    """Population Stability Index breakdown for one telemetry or derived feature."""

    feature_name: str
    psi_value: float
    alert_triggered: bool
    status_code: str
    bin_details: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BucketEvalReport:
    """Classification metrics for one evaluation slice with safe empty/all-negative guards."""

    bucket_name: str
    total_samples: int
    positive_count: int
    negative_count: int
    predicted_positive_count: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    pr_auc: float | None
    accuracy: float | None
    ece: float | None
    eval_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _quantile_edges(values: Sequence[float], num_bins: int) -> list[float]:
    sorted_vals = sorted(float(v) for v in values)
    n = len(sorted_vals)
    edges = [sorted_vals[0]]
    for b in range(1, num_bins):
        pos = (n - 1) * (b / num_bins)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - lo
        val = sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac
        edges.append(val)
    edges.append(sorted_vals[-1])
    return edges


def compute_feature_psi(
    feature_name: str,
    reference_values: Sequence[float],
    current_values: Sequence[float],
    *,
    num_bins: int = 5,
    alert_threshold: float = 0.25,
    eps: float = DEFAULT_PSI_EPS,
) -> FeaturePsiReport:
    """Compute PSI across quantile bins with safe floor smoothing and zero-span guards."""
    ref_clean = [float(v) for v in reference_values if math.isfinite(float(v))]
    cur_clean = [float(v) for v in current_values if math.isfinite(float(v))]

    if not ref_clean or not cur_clean:
        return FeaturePsiReport(
            feature_name=feature_name,
            psi_value=0.0,
            alert_triggered=False,
            status_code="EMPTY_DISTRIBUTION",
            bin_details=(),
        )

    ref_min, ref_max = min(ref_clean), max(ref_clean)
    if abs(ref_max - ref_min) <= 1e-12:
        # Constant reference feature: check if current samples moved away from constant.
        in_range = sum(1 for v in cur_clean if abs(v - ref_min) <= 1e-9)
        p_same = max(1.0, eps)
        q_same = max(in_range / len(cur_clean), eps)
        p_diff = eps
        q_diff = max((len(cur_clean) - in_range) / len(cur_clean), eps)
        psi_val = (q_same - p_same) * math.log(q_same / p_same) + (q_diff - p_diff) * math.log(q_diff / p_diff)
        psi_val = max(0.0, round(psi_val, 8))
        return FeaturePsiReport(
            feature_name=feature_name,
            psi_value=psi_val,
            alert_triggered=psi_val >= alert_threshold,
            status_code="ZERO_VARIANCE_COLLAPSE",
            bin_details=(
                {"bin": "constant_anchor", "ref_ratio": 1.0, "cur_ratio": round(in_range / len(cur_clean), 6)},
                {"bin": "out_of_anchor", "ref_ratio": 0.0, "cur_ratio": round((len(cur_clean) - in_range) / len(cur_clean), 6)},
            ),
        )

    raw_edges = _quantile_edges(ref_clean, max(2, num_bins))
    # Deduplicate overlapping quantile boundaries when ties exist.
    unique_edges: list[float] = [raw_edges[0]]
    for edge in raw_edges[1:]:
        if edge > unique_edges[-1] + 1e-12:
            unique_edges.append(edge)
    if len(unique_edges) < 2:
        unique_edges = [ref_min, ref_max]

    bin_count = len(unique_edges) - 1
    ref_counts = [0] * bin_count
    cur_counts = [0] * bin_count

    def _assign_bin(val: float) -> int:
        if val <= unique_edges[0]:
            return 0
        if val >= unique_edges[-1]:
            return bin_count - 1
        for idx in range(bin_count):
            if unique_edges[idx] <= val < unique_edges[idx + 1]:
                return idx
        return bin_count - 1

    for v in ref_clean:
        ref_counts[_assign_bin(v)] += 1
    for v in cur_clean:
        cur_counts[_assign_bin(v)] += 1

    psi_total = 0.0
    details: list[dict[str, Any]] = []
    for idx in range(bin_count):
        p_raw = ref_counts[idx] / len(ref_clean)
        q_raw = cur_counts[idx] / len(cur_clean)
        p_safe = max(p_raw, eps)
        q_safe = max(q_raw, eps)
        contrib = (q_safe - p_safe) * math.log(q_safe / p_safe)
        psi_total += contrib
        details.append(
            {
                "bin_index": idx,
                "lower": round(unique_edges[idx], 6),
                "upper": round(unique_edges[idx + 1], 6),
                "ref_count": ref_counts[idx],
                "cur_count": cur_counts[idx],
                "ref_ratio": round(p_raw, 6),
                "cur_ratio": round(q_raw, 6),
                "psi_contrib": round(contrib, 8),
            }
        )

    psi_rounded = max(0.0, round(psi_total, 8))
    status = "HIGH_DRIFT_ALERT" if psi_rounded >= alert_threshold else "OK"
    return FeaturePsiReport(
        feature_name=feature_name,
        psi_value=psi_rounded,
        alert_triggered=psi_rounded >= alert_threshold,
        status_code=status,
        bin_details=tuple(details),
    )


def _compute_pr_auc(y_true: Sequence[int], y_scores: Sequence[float]) -> float | None:
    total_pos = sum(1 for y in y_true if y == 1)
    if total_pos == 0:
        return None
    paired = sorted(zip(y_scores, y_true), key=lambda pair: -pair[0])
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    for _, label in paired:
        if label == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / total_pos
        precision = tp / (tp + fp)
        area += (recall - prev_recall) * precision
        prev_recall = recall
    return round(area, 8)


def _compute_ece(y_true: Sequence[int], y_scores: Sequence[float], num_bins: int = 5) -> float | None:
    if not y_true:
        return None
    n = len(y_true)
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        indices = [
            idx
            for idx, p in enumerate(y_scores)
            if (lo <= p < hi) or (b == num_bins - 1 and math.isclose(p, 1.0))
        ]
        if not indices:
            continue
        avg_conf = sum(y_scores[i] for i in indices) / len(indices)
        avg_acc = sum(y_true[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)
    return round(ece, 8)


def evaluate_classification_bucket(
    bucket_name: str,
    records: Sequence[Mapping[str, Any]],
    *,
    prob_threshold: float = 0.5,
) -> BucketEvalReport:
    """Evaluate precision, recall, F1, PR-AUC, and ECE safely on degenerate buckets."""
    if not records:
        return BucketEvalReport(
            bucket_name=bucket_name,
            total_samples=0,
            positive_count=0,
            negative_count=0,
            predicted_positive_count=0,
            tp=0,
            fp=0,
            tn=0,
            fn=0,
            precision=None,
            recall=None,
            f1=None,
            pr_auc=None,
            accuracy=None,
            ece=None,
            eval_status="EMPTY_DATASET",
        )

    y_true: list[int] = []
    y_scores: list[float] = []
    for rec in records:
        label = 1 if int(rec.get("label", 0)) == 1 else 0
        prob = min(1.0, max(0.0, float(rec.get("pred_prob", 0.0))))
        y_true.append(label)
        y_scores.append(prob)

    tp = fp = tn = fn = 0
    for label, prob in zip(y_true, y_scores):
        pred = 1 if prob >= prob_threshold else 0
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    pos_count = tp + fn
    neg_count = fp + tn
    pred_pos_count = tp + fp
    accuracy = round((tp + tn) / len(y_true), 8)
    ece = _compute_ece(y_true, y_scores)
    pr_auc = _compute_pr_auc(y_true, y_scores)

    precision: float | None = round(tp / pred_pos_count, 8) if pred_pos_count > 0 else None
    recall: float | None = round(tp / pos_count, 8) if pos_count > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0.0:
        f1: float | None = round(2.0 * precision * recall / (precision + recall), 8)
    elif pos_count == 0 or pred_pos_count == 0:
        f1 = None
    else:
        f1 = 0.0

    if pos_count == 0:
        status = "EMPTY_POSITIVES"
    elif pred_pos_count == 0:
        status = "NO_POSITIVE_PREDICTIONS"
    else:
        status = "OK"

    return BucketEvalReport(
        bucket_name=bucket_name,
        total_samples=len(y_true),
        positive_count=pos_count,
        negative_count=neg_count,
        predicted_positive_count=pred_pos_count,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        pr_auc=pr_auc,
        accuracy=accuracy,
        ece=ece,
        eval_status=status,
    )
