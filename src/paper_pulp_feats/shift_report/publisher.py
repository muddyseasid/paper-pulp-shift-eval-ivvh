"""Outward publication sinks for shift report versions.

The default sink writes the versioned bulletin and a stable
``<shift_key>_published.json`` pointer artifact via the same fsync +
``os.replace`` atomic exporter used by the audit ledger.  Callers may inject
any publisher (including a failing one) to exercise the
"publish failure keeps the previous version" invariant.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from paper_pulp_feats.mill_feat_audit.hash_ledger import atomic_export_json


@dataclass(frozen=True)
class PublishReceipt:
    """Outcome of one outward publication attempt."""

    publisher: str
    artifact_paths: tuple[str, ...]
    bytes_written: int
    degraded: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ShiftReportPublisher(Protocol):
    """Protocol for a shift report publication sink."""

    name: str

    def publish(
        self,
        document: Mapping[str, Any],
        *,
        shift_key: str,
        version: int,
    ) -> PublishReceipt:
        ...


def safe_shift_slug(shift_key: str) -> str:
    """Turn a pipe-joined shift key into a filesystem-safe slug."""
    slug = re.sub(r"[^0-9A-Za-z._-]+", "_", shift_key).strip("._")
    return slug or "shift"


class JsonFileShiftReportPublisher:
    """Atomically write per-version and current-published JSON bulletins."""

    name = "json_file_atomic"

    def __init__(self, export_dir: str | Path) -> None:
        self.report_dir = Path(export_dir) / "shift_reports"

    def publish(
        self,
        document: Mapping[str, Any],
        *,
        shift_key: str,
        version: int,
    ) -> PublishReceipt:
        slug = safe_shift_slug(shift_key)
        versioned_path = self.report_dir / f"{slug}_v{int(version)}.json"
        current_path = self.report_dir / f"{slug}_published.json"
        versioned_outcome = atomic_export_json(versioned_path, document)
        current_outcome = atomic_export_json(current_path, document)
        return PublishReceipt(
            publisher=self.name,
            artifact_paths=(versioned_outcome.exported_path, current_outcome.exported_path),
            bytes_written=current_outcome.bytes_written,
            degraded=versioned_outcome.degraded or current_outcome.degraded,
        )


class InMemoryShiftReportPublisher:
    """Test/demo publisher that keeps the last published document in memory."""

    name = "in_memory"

    def __init__(self, *, fail: bool = False, failure: BaseException | None = None) -> None:
        self.fail = fail
        self.failure = failure or OSError("injected publication failure")
        self.published: list[dict[str, Any]] = []
        self.calls: list[tuple[str, int]] = []

    def publish(
        self,
        document: Mapping[str, Any],
        *,
        shift_key: str,
        version: int,
    ) -> PublishReceipt:
        self.calls.append((shift_key, version))
        if self.fail:
            raise self.failure
        self.published.append(dict(document))
        return PublishReceipt(
            publisher=self.name,
            artifact_paths=(f"memory://{safe_shift_slug(shift_key)}_v{version}.json",),
            bytes_written=len(str(document)),
            degraded=False,
        )
