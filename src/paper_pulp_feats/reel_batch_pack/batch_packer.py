"""Batch-invariant masked pooling and per-reel normalization for mixed-length batches."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

PACKED_CHANNELS: tuple[str, ...] = (
    "headbox_consistency_pct",
    "vacuum_box_kpa",
    "nip_line_pressure_kn_m",
    "sheet_dryness_pct",
    "wire_speed_m_min",
)

CHANNEL_REFERENCE_STATS: dict[str, tuple[float, float]] = {
    "headbox_consistency_pct": (0.85, 0.18),
    "vacuum_box_kpa": (-28.0, 8.5),
    "nip_line_pressure_kn_m": (65.0, 18.0),
    "sheet_dryness_pct": (42.0, 4.5),
    "wire_speed_m_min": (880.0, 220.0),
}


@dataclass(frozen=True)
class ReelInferenceVector:
    """Batch-invariant feature vector and risk score for a single paper reel."""

    reel_id: str
    valid_steps: int
    padded_steps: int
    channel_means: dict[str, float]
    channel_stds: dict[str, float]
    normalized_means: dict[str, float]
    break_risk_logit: float
    break_risk_prob: float
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _pad_reel_frames(
    frames: Sequence[Mapping[str, Any]],
    target_len: int,
) -> tuple[list[dict[str, float]], list[int]]:
    """Pad variable-length frame sequence with sentinel zeros and explicit valid_mask."""
    padded_rows: list[dict[str, float]] = []
    mask: list[int] = []
    for idx in range(target_len):
        if idx < len(frames):
            frame = frames[idx]
            row: dict[str, float] = {}
            all_finite = True
            for ch in PACKED_CHANNELS:
                raw_val = frame.get(ch)
                if raw_val is None:
                    all_finite = False
                    row[ch] = 0.0
                else:
                    try:
                        val = float(raw_val)
                    except (TypeError, ValueError):
                        all_finite = False
                        val = 0.0
                    if not math.isfinite(val):
                        all_finite = False
                        val = 0.0
                    row[ch] = val
            # Respect explicit mask=0 if provided by upstream frame.
            explicit_mask = frame.get("valid_mask", 1)
            is_valid = 1 if (all_finite and int(explicit_mask) == 1) else 0
            padded_rows.append(row)
            mask.append(is_valid)
        else:
            padded_rows.append({ch: 0.0 for ch in PACKED_CHANNELS})
            mask.append(0)
    return padded_rows, mask


def compute_reel_inference_vector(
    reel_id: str,
    padded_rows: Sequence[Mapping[str, float]],
    valid_mask: Sequence[int],
    eps: float = 1e-8,
) -> ReelInferenceVector:
    """Compute strictly single-reel isolated features ignoring all masked/padded positions."""
    valid_indices = [idx for idx, m in enumerate(valid_mask) if m == 1]
    valid_steps = len(valid_indices)
    padded_steps = len(padded_rows) - valid_steps

    if valid_steps == 0:
        zeros = {ch: 0.0 for ch in PACKED_CHANNELS}
        return ReelInferenceVector(
            reel_id=reel_id,
            valid_steps=0,
            padded_steps=padded_steps,
            channel_means=dict(zeros),
            channel_stds=dict(zeros),
            normalized_means=dict(zeros),
            break_risk_logit=0.0,
            break_risk_prob=0.5,
            status="EMPTY_REEL_ALL_MASKED",
        )

    channel_means: dict[str, float] = {}
    channel_stds: dict[str, float] = {}
    normalized_means: dict[str, float] = {}

    for ch in PACKED_CHANNELS:
        count = 0
        mean = 0.0
        m2 = 0.0
        for idx in valid_indices:
            x = float(padded_rows[idx][ch])
            count += 1
            delta = x - mean
            mean += delta / count
            delta2 = x - mean
            next_m2 = m2 + delta * delta2
            m2 = next_m2 if next_m2 >= 0.0 else 0.0
        var = max(0.0, m2 / count)
        std_val = math.sqrt(var + eps)
        ref_mean, ref_std = CHANNEL_REFERENCE_STATS[ch]
        channel_means[ch] = mean
        channel_stds[ch] = std_val
        normalized_means[ch] = (mean - ref_mean) / ref_std

    # Deterministic per-reel break risk linear head over locked reference-normalized means.
    logit = (
        -0.85 * normalized_means["sheet_dryness_pct"]
        + 0.65 * normalized_means["headbox_consistency_pct"]
        - 0.45 * normalized_means["vacuum_box_kpa"]
        + 0.30 * normalized_means["wire_speed_m_min"]
        - 0.25 * normalized_means["nip_line_pressure_kn_m"]
        + 0.15 * channel_stds["vacuum_box_kpa"]
    )
    prob = _sigmoid(logit)

    return ReelInferenceVector(
        reel_id=reel_id,
        valid_steps=valid_steps,
        padded_steps=padded_steps,
        channel_means=channel_means,
        channel_stds=channel_stds,
        normalized_means=normalized_means,
        break_risk_logit=logit,
        break_risk_prob=prob,
        status="OK",
    )


def pack_and_infer_batch(
    reel_sequences: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    *,
    pad_to_len: int | None = None,
    eps: float = 1e-8,
) -> list[ReelInferenceVector]:
    """Pack variable-length reel sequences into a padded batch and infer each reel independently."""
    if not reel_sequences:
        return []
    max_len = max((len(frames) for _, frames in reel_sequences), default=0)
    target_len = max(max_len, pad_to_len or 0)
    results: list[ReelInferenceVector] = []
    for reel_id, frames in reel_sequences:
        padded_rows, mask = _pad_reel_frames(frames, target_len)
        results.append(compute_reel_inference_vector(reel_id, padded_rows, mask, eps=eps))
    return results


def verify_batch_invariance(
    reel_sequences: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    *,
    tolerance: float = 1e-6,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Verify batch=1 individual inference matches mixed-length batch=N packed inference."""
    if not reel_sequences:
        return {"passed": True, "max_abs_diff": 0.0, "tolerance": tolerance, "reels_checked": 0}

    single_outputs: dict[str, ReelInferenceVector] = {}
    for reel_id, frames in reel_sequences:
        single_vec = pack_and_infer_batch([(reel_id, frames)], eps=eps)[0]
        single_outputs[reel_id] = single_vec

    batch_outputs = pack_and_infer_batch(reel_sequences, eps=eps)
    max_diff = 0.0
    worst_reel = ""
    for b_vec in batch_outputs:
        s_vec = single_outputs[b_vec.reel_id]
        diffs = [
            abs(b_vec.break_risk_logit - s_vec.break_risk_logit),
            abs(b_vec.break_risk_prob - s_vec.break_risk_prob),
        ]
        for ch in PACKED_CHANNELS:
            diffs.append(abs(b_vec.channel_means[ch] - s_vec.channel_means[ch]))
            diffs.append(abs(b_vec.channel_stds[ch] - s_vec.channel_stds[ch]))
            diffs.append(abs(b_vec.normalized_means[ch] - s_vec.normalized_means[ch]))
        reel_diff = max(diffs)
        if reel_diff > max_diff:
            max_diff = reel_diff
            worst_reel = b_vec.reel_id

    return {
        "passed": max_diff < tolerance,
        "max_abs_diff": max_diff,
        "tolerance": tolerance,
        "worst_reel": worst_reel,
        "reels_checked": len(reel_sequences),
    }
