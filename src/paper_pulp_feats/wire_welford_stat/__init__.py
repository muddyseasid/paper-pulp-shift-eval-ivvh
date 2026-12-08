"""Single-pass Welford online mean/variance reducer for wire dewatering metrics."""

from .service import (
    NormalizedWireFeatures,
    WireMetricSummary,
    WireWelfordStatService,
    summarize_wire_metrics,
)
from .welford_kernel import (
    WelfordAccumulator,
    merge_accumulators,
    safe_z_score,
    two_pass_reference,
)

__all__ = [
    "NormalizedWireFeatures",
    "WelfordAccumulator",
    "WireMetricSummary",
    "WireWelfordStatService",
    "merge_accumulators",
    "safe_z_score",
    "summarize_wire_metrics",
    "two_pass_reference",
]
