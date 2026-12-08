"""Batch-invariant reel feature packer with isolated single-reel masking."""

from .batch_packer import (
    PACKED_CHANNELS,
    ReelInferenceVector,
    compute_reel_inference_vector,
    pack_and_infer_batch,
    verify_batch_invariance,
)
from .service import (
    BatchPackReport,
    ReelBatchPackService,
    ReelFrameSequence,
    pack_reel_frames,
)

__all__ = [
    "BatchPackReport",
    "PACKED_CHANNELS",
    "ReelBatchPackService",
    "ReelFrameSequence",
    "ReelInferenceVector",
    "compute_reel_inference_vector",
    "pack_and_infer_batch",
    "pack_reel_frames",
    "verify_batch_invariance",
]
