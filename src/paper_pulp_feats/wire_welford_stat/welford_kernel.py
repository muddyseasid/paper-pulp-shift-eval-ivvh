"""Numerically stable Welford online variance kernel with zero-variance protection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

DEFAULT_VARIANCE_EPS = 1e-8


@dataclass
class WelfordAccumulator:
    """Single-pass Welford accumulator preventing catastrophic cancellation."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min_val: float | None = None
    max_val: float | None = None
    eps: float = DEFAULT_VARIANCE_EPS

    def update(self, value: float) -> None:
        """Incorporate a single finite numeric observation into online statistics."""
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(f"Non-finite value passed to WelfordAccumulator: {value!r}")
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        # Guard against tiny floating-point rounding below 0 on constant streams.
        next_m2 = self.m2 + delta * delta2
        self.m2 = next_m2 if next_m2 >= 0.0 else 0.0
        if self.min_val is None or x < self.min_val:
            self.min_val = x
        if self.max_val is None or x > self.max_val:
            self.max_val = x

    def update_many(self, values: Iterable[float]) -> None:
        """Incorporate an iterable of finite numeric observations."""
        for v in values:
            self.update(v)

    @property
    def population_variance(self) -> float:
        """Return non-negative population variance."""
        if self.count <= 0:
            return 0.0
        return max(0.0, self.m2 / self.count)

    @property
    def sample_variance(self) -> float:
        """Return unbiased sample variance when count >= 2, else 0.0."""
        if self.count < 2:
            return 0.0
        return max(0.0, self.m2 / (self.count - 1))

    @property
    def std_safe(self) -> float:
        """Return sqrt(population_variance + eps) to eliminate zero-variance division."""
        return math.sqrt(self.population_variance + self.eps)

    @property
    def sample_std_safe(self) -> float:
        """Return sqrt(sample_variance + eps)."""
        return math.sqrt(self.sample_variance + self.eps)

    def normalize(self, value: float) -> float:
        """Compute numerically safe Z-score using sqrt(variance + eps)."""
        if self.count == 0:
            return 0.0
        return (float(value) - self.mean) / self.std_safe


def merge_accumulators(left: WelfordAccumulator, right: WelfordAccumulator) -> WelfordAccumulator:
    """Merge two disjoint Welford accumulators using Chan's parallel formula."""
    if left.count == 0:
        return WelfordAccumulator(
            count=right.count,
            mean=right.mean,
            m2=right.m2,
            min_val=right.min_val,
            max_val=right.max_val,
            eps=right.eps,
        )
    if right.count == 0:
        return WelfordAccumulator(
            count=left.count,
            mean=left.mean,
            m2=left.m2,
            min_val=left.min_val,
            max_val=left.max_val,
            eps=left.eps,
        )
    total_count = left.count + right.count
    delta = right.mean - left.mean
    combined_mean = left.mean + delta * (right.count / total_count)
    combined_m2 = left.m2 + right.m2 + (delta * delta) * (left.count * right.count / total_count)
    combined_m2 = combined_m2 if combined_m2 >= 0.0 else 0.0
    combined_min = min(left.min_val, right.min_val) if left.min_val is not None and right.min_val is not None else None
    combined_max = max(left.max_val, right.max_val) if left.max_val is not None and right.max_val is not None else None
    return WelfordAccumulator(
        count=total_count,
        mean=combined_mean,
        m2=combined_m2,
        min_val=combined_min,
        max_val=combined_max,
        eps=max(left.eps, right.eps),
    )


def safe_z_score(value: float, mean: float, variance: float, eps: float = DEFAULT_VARIANCE_EPS) -> float:
    """Standardize a scalar with eps placed inside sqrt(variance + eps)."""
    safe_var = max(0.0, float(variance))
    denom = math.sqrt(safe_var + max(float(eps), 1e-18))
    return (float(value) - float(mean)) / denom


def two_pass_reference(values: Sequence[float]) -> tuple[float, float]:
    """Compute high-precision two-pass mean and population variance for verification."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = math.fsum(float(x) for x in values) / n
    sq_diffs = math.fsum((float(x) - mean) ** 2 for x in values)
    return mean, max(0.0, sq_diffs / n)
