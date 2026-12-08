"""Shift paper-break report: same-shift/same-reel pairing with gated early release.

Public entry points:

* :class:`ShiftBreakReportService` — compute / audit / publish lifecycle.
* :func:`build_shift_report` — pure pairing + reuse of the offline eval interface.
* :class:`ShiftReleasePolicy` — deterministic early-conclusion gates.
* :class:`ShiftReportStore` — content-addressed version and publish pointer store.
"""

from .errors import (
    ShiftReportError,
    ShiftReportInputError,
    ShiftReportNotFoundError,
    ShiftReportNotAuditedError,
    ShiftReportPublishFailedError,
    StaleReportPointerError,
)
from .pairing import (
    ConclusionDecision,
    OrphanInspection,
    PairRow,
    PairingResult,
    PendingReel,
    ShiftReleasePolicy,
    build_shift_key,
    build_shift_report,
    compute_input_hash,
    compute_report_digest,
    pair_shift_records,
    resolve_inspection_label,
    wilson_interval,
)
from .publisher import (
    InMemoryShiftReportPublisher,
    JsonFileShiftReportPublisher,
    PublishReceipt,
    ShiftReportPublisher,
)
from .service import (
    ShiftBreakReportService,
    ShiftReportIssueResult,
    ShiftReportPublishResult,
)
from .store import (
    ShiftReportStore,
    ShiftReportVersionRecord,
)

__all__ = [
    "ConclusionDecision",
    "InMemoryShiftReportPublisher",
    "JsonFileShiftReportPublisher",
    "OrphanInspection",
    "PairRow",
    "PairingResult",
    "PendingReel",
    "PublishReceipt",
    "ShiftBreakReportService",
    "ShiftReleasePolicy",
    "ShiftReportError",
    "ShiftReportInputError",
    "ShiftReportIssueResult",
    "ShiftReportNotFoundError",
    "ShiftReportNotAuditedError",
    "ShiftReportPublishFailedError",
    "ShiftReportPublishResult",
    "ShiftReportPublisher",
    "ShiftReportStore",
    "ShiftReportVersionRecord",
    "StaleReportPointerError",
    "build_shift_key",
    "build_shift_report",
    "compute_input_hash",
    "compute_report_digest",
    "pair_shift_records",
    "resolve_inspection_label",
    "wilson_interval",
]
