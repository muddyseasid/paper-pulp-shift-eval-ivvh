"""Public service facade for wire vacuum & dewatering Welford statistical reduction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .welford_kernel import DEFAULT_VARIANCE_EPS, WelfordAccumulator, merge_accumulators

TRACKED_WIRE_METRICS: tuple[str, ...] = (
    "headbox_consistency_pct",
    "vacuum_box_kpa",
    "nip_line_pressure_kn_m",
    "sheet_dryness_pct",
    "wire_speed_m_min",
)


@dataclass(frozen=True)
class WireMetricSummary:
    """Online statistical summary for one wet-end wire telemetry channel."""

    metric: str
    count: int
    mean: float
    population_variance: float
    sample_variance: float
    std_safe: float
    min_val: float | None
    max_val: float | None
    zero_variance_flag: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NormalizedWireFeatures:
    """Welford statistical snapshots and per-event Z-score normalized channels."""

    summaries: dict[str, WireMetricSummary]
    normalized_events: tuple[dict[str, Any], ...]
    dewatering_volatility_index: float
    eps: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "summaries": {k: v.to_dict() for k, v in self.summaries.items()},
            "normalized_events": [dict(item) for item in self.normalized_events],
            "dewatering_volatility_index": self.dewatering_volatility_index,
            "eps": self.eps,
        }


class WireWelfordStatService:
    """Computes single-pass Welford wire statistics and zero-variance safe normalization."""

    def __init__(self, eps: float = DEFAULT_VARIANCE_EPS) -> None:
        self.eps = max(float(eps), 1e-18)

    def summarize_stream(
        self,
        events: Sequence[Mapping[str, Any]],
        metrics: Sequence[str] = TRACKED_WIRE_METRICS,
    ) -> NormalizedWireFeatures:
        """Reduce wire metrics via single-pass Welford and normalize each frame."""
        accumulators: dict[str, WelfordAccumulator] = {
            metric: WelfordAccumulator(eps=self.eps) for metric in metrics
        }
        for event in events:
            for metric in metrics:
                if metric in event and event[metric] is not None:
                    accumulators[metric].update(float(event[metric]))

        summaries: dict[str, WireMetricSummary] = {}
        for metric, acc in accumulators.items():
            pop_var = acc.population_variance
            summaries[metric] = WireMetricSummary(
                metric=metric,
                count=acc.count,
                mean=acc.mean,
                population_variance=pop_var,
                sample_variance=acc.sample_variance,
                std_safe=acc.std_safe,
                min_val=acc.min_val,
                max_val=acc.max_val,
                zero_variance_flag=(acc.count > 0 and pop_var <= 1e-15),
            )

        normalized_rows: list[dict[str, Any]] = []
        for event in events:
            z_map: dict[str, float] = {}
            for metric in metrics:
                acc = accumulators[metric]
                if metric in event and event[metric] is not None:
                    z_map[f"{metric}_z"] = round(acc.normalize(float(event[metric])), 8)
                else:
                    z_map[f"{metric}_z"] = 0.0
            normalized_rows.append(
                {
                    "reel_id": str(event.get("reel_id", "")),
                    "event_ts": str(event.get("event_ts", "")),
                    "z_features": z_map,
                }
            )

        vac_std = summaries["vacuum_box_kpa"].std_safe if "vacuum_box_kpa" in summaries else 0.0
        dry_std = summaries["sheet_dryness_pct"].std_safe if "sheet_dryness_pct" in summaries else 0.0
        cons_std = summaries["headbox_consistency_pct"].std_safe if "headbox_consistency_pct" in summaries else 0.0
        volatility = round((vac_std * 0.45 + dry_std * 0.35 + cons_std * 0.20), 8)

        return NormalizedWireFeatures(
            summaries=summaries,
            normalized_events=tuple(normalized_rows),
            dewatering_volatility_index=volatility,
            eps=self.eps,
        )

    def merge_channel_batches(
        self,
        batch_a: Sequence[float],
        batch_b: Sequence[float],
    ) -> WelfordAccumulator:
        """Reduce two disjoint slices via Welford and merge via Chan's formula."""
        acc_a = WelfordAccumulator(eps=self.eps)
        acc_a.update_many(batch_a)
        acc_b = WelfordAccumulator(eps=self.eps)
        acc_b.update_many(batch_b)
        return merge_accumulators(acc_a, acc_b)


def summarize_wire_metrics(
    events: Sequence[Mapping[str, Any]],
    eps: float = DEFAULT_VARIANCE_EPS,
) -> NormalizedWireFeatures:
    """Convenience helper to summarize and normalize wet-end wire events."""
    return WireWelfordStatService(eps=eps).summarize_stream(events)
