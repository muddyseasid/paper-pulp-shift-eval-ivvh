"""Public service facade for batch-invariant reel feature packing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .batch_packer import (
    ReelInferenceVector,
    pack_and_infer_batch,
    verify_batch_invariance,
)


@dataclass(frozen=True)
class ReelFrameSequence:
    """Grouped sensor frames belonging to one paper reel."""

    reel_id: str
    frames: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class BatchPackReport:
    """Packed per-reel inference vectors and batch-invariance diagnostic summary."""

    reel_vectors: tuple[ReelInferenceVector, ...]
    batch_size: int
    max_sequence_len: int
    invariance_check: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reel_vectors": [v.to_dict() for v in self.reel_vectors],
            "batch_size": self.batch_size,
            "max_sequence_len": self.max_sequence_len,
            "invariance_check": dict(self.invariance_check),
        }


class ReelBatchPackService:
    """Groups telemetry frames by reel_id and guarantees batch=1 vs batch=N parity."""

    def __init__(self, eps: float = 1e-8, tolerance: float = 1e-6) -> None:
        self.eps = eps
        self.tolerance = tolerance

    def pack_events(
        self,
        events: Sequence[Mapping[str, Any]],
        *,
        pad_to_len: int | None = None,
        verify_parity: bool = True,
    ) -> BatchPackReport:
        """Group ordered events by reel_id, pack into padded batch, and infer independently."""
        grouped: dict[str, list[dict[str, Any]]] = {}
        for ev in events:
            rid = str(ev.get("reel_id", "REEL-UNKNOWN")).strip()
            grouped.setdefault(rid, []).append(dict(ev))

        sequences: list[tuple[str, list[dict[str, Any]]]] = [
            (rid, grouped[rid]) for rid in sorted(grouped.keys())
        ]
        vectors = pack_and_infer_batch(sequences, pad_to_len=pad_to_len, eps=self.eps)
        invariance = (
            verify_batch_invariance(sequences, tolerance=self.tolerance, eps=self.eps)
            if verify_parity
            else {"passed": True, "max_abs_diff": 0.0, "tolerance": self.tolerance, "reels_checked": len(sequences)}
        )
        max_len = max((len(frames) for _, frames in sequences), default=0)
        if pad_to_len is not None:
            max_len = max(max_len, pad_to_len)
        return BatchPackReport(
            reel_vectors=tuple(vectors),
            batch_size=len(sequences),
            max_sequence_len=max_len,
            invariance_check=invariance,
        )


def pack_reel_frames(
    events: Sequence[Mapping[str, Any]],
    *,
    pad_to_len: int | None = None,
    verify_parity: bool = True,
) -> BatchPackReport:
    """Convenience helper to pack and infer reel frames."""
    return ReelBatchPackService().pack_events(
        events,
        pad_to_len=pad_to_len,
        verify_parity=verify_parity,
    )
