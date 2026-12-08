"""Typed errors for the shift paper-break report lifecycle."""

from __future__ import annotations

from typing import Any


class ShiftReportError(RuntimeError):
    """Base class for shift report pairing, versioning, audit and publish errors."""

    status_code: int = 400
    code: str = "SHIFT_REPORT_ERROR"

    def __init__(self, message: str, *, extra: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.extra: dict[str, Any] = dict(extra or {})

    def to_error_body(self) -> dict[str, Any]:
        return {"error": self.message, "code": self.code, **self.extra}


class ShiftReportInputError(ShiftReportError):
    """Prediction/inspection payload fails the same-shift same-reel contract."""

    status_code = 400
    code = "SHIFT_REPORT_INVALID_INPUT"


class ShiftReportNotFoundError(ShiftReportError):
    """Requested shift report version or shift key does not exist."""

    status_code = 404
    code = "SHIFT_REPORT_NOT_FOUND"


class ShiftReportNotAuditedError(ShiftReportError):
    """A report version cannot be published before its audit-chain entry exists."""

    status_code = 409
    code = "SHIFT_REPORT_NOT_AUDITED"


class StaleReportPointerError(ShiftReportError):
    """Publish carries an expected published pointer that no longer matches."""

    status_code = 409
    code = "STALE_REPORT_POINTER"

    def __init__(self, expected_version: int, actual_version: int | None) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Stale shift report pointer: expected published_version={expected_version}, "
            f"actual={actual_version}",
            extra={
                "expected_published_version": expected_version,
                "published_version": actual_version,
            },
        )


class ShiftReportPublishFailedError(ShiftReportError):
    """Outward publication failed; the previous published pointer must stay active."""

    status_code = 502
    code = "SHIFT_REPORT_PUBLISH_FAILED"

    def __init__(
        self,
        message: str,
        *,
        shift_key: str,
        version: int,
        previous_published_version: int | None,
        cause: BaseException | None = None,
    ) -> None:
        self.shift_key = shift_key
        self.version = version
        self.previous_published_version = previous_published_version
        self.cause = cause
        extra = {
            "shift_key": shift_key,
            "version": version,
            "previous_published_version": previous_published_version,
        }
        if cause is not None:
            extra["cause"] = f"{type(cause).__name__}: {cause}"
        super().__init__(message, extra=extra)
