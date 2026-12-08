"""SQLite WAL persistence for content-addressed shift report versions.

Versioning invariants implemented here:

* Versions are monotonic per ``shift_key`` (``UNIQUE(shift_key, version)``).
* The same input content hash reuses the existing row
  (``UNIQUE(shift_key, input_hash)``): a retried compute never mints a new
  version, while late re-inspections change the hash and advance version.
* A version moves ``COMPUTED -> AUDITED -> PUBLISHED``; advancing the
  published pointer atomically supersedes the previous published version.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from paper_pulp_feats.pulp_wal_db import PulpWalDatabase, utc_now_iso

from .errors import ShiftReportNotFoundError, StaleReportPointerError

STATUS_COMPUTED = "COMPUTED"
STATUS_AUDITED = "AUDITED"
STATUS_PUBLISHED = "PUBLISHED"
STATUS_SUPERSEDED = "SUPERSEDED"


@dataclass(frozen=True)
class ShiftReportVersionRecord:
    """One immutable-ish shift report version row with its embedded report body."""

    shift_key: str
    version: int
    input_hash: str
    report: dict[str, Any]
    report_digest: str
    lifecycle_status: str
    actor: str
    created_at: str
    audit_seq: int | None = None
    audit_entry_hash: str | None = None
    audit_event_type: str | None = None
    audited_at: str | None = None
    published_at: str | None = None
    idempotent_replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PublishTransition:
    shift_key: str
    published_version: int
    previous_published_version: int | None
    published_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SHIFT_REPORT_SCHEMA = """
CREATE TABLE IF NOT EXISTS shift_report_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    shift_key TEXT NOT NULL,
    version INTEGER NOT NULL,
    input_hash TEXT NOT NULL,
    report_json TEXT NOT NULL,
    report_digest TEXT NOT NULL,
    lifecycle_status TEXT NOT NULL DEFAULT 'COMPUTED',
    actor TEXT NOT NULL DEFAULT 'system',
    audit_seq INTEGER,
    audit_entry_hash TEXT,
    audit_event_type TEXT,
    created_at TEXT NOT NULL,
    audited_at TEXT,
    published_at TEXT,
    UNIQUE(shift_key, version),
    UNIQUE(shift_key, input_hash)
);
CREATE INDEX IF NOT EXISTS idx_shift_report_versions_shift
    ON shift_report_versions(shift_key, version);
CREATE TABLE IF NOT EXISTS shift_report_published_pointer (
    shift_key TEXT PRIMARY KEY,
    published_version INTEGER NOT NULL,
    input_hash TEXT NOT NULL,
    actor TEXT NOT NULL,
    published_at TEXT NOT NULL
);
"""


class ShiftReportStore:
    """Thin persistence gateway for shift report versions and the published pointer."""

    def __init__(self, db: PulpWalDatabase) -> None:
        self.db = db
        self._init_schema()

    def _init_schema(self) -> None:
        with self.db.immediate_tx() as conn:
            conn.executescript(_SHIFT_REPORT_SCHEMA)

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ShiftReportVersionRecord:
        return ShiftReportVersionRecord(
            shift_key=str(row["shift_key"]),
            version=int(row["version"]),
            input_hash=str(row["input_hash"]),
            report=json.loads(str(row["report_json"])),
            report_digest=str(row["report_digest"]),
            lifecycle_status=str(row["lifecycle_status"]),
            actor=str(row["actor"]),
            created_at=str(row["created_at"]),
            audit_seq=int(row["audit_seq"]) if row["audit_seq"] is not None else None,
            audit_entry_hash=str(row["audit_entry_hash"]) if row["audit_entry_hash"] is not None else None,
            audit_event_type=str(row["audit_event_type"]) if row["audit_event_type"] is not None else None,
            audited_at=str(row["audited_at"]) if row["audited_at"] is not None else None,
            published_at=str(row["published_at"]) if row["published_at"] is not None else None,
        )

    def find_by_input_hash(
        self, shift_key: str, input_hash: str
    ) -> ShiftReportVersionRecord | None:
        with self.db.read_conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM shift_report_versions
                WHERE shift_key = ? AND input_hash = ?;
                """,
                (shift_key, input_hash),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_version(
        self, shift_key: str, version: int
    ) -> ShiftReportVersionRecord:
        with self.db.read_conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM shift_report_versions
                WHERE shift_key = ? AND version = ?;
                """,
                (shift_key, int(version)),
            ).fetchone()
        if row is None:
            raise ShiftReportNotFoundError(
                f"Shift report {shift_key} version {version} does not exist",
                extra={"shift_key": shift_key, "version": version},
            )
        return self._row_to_record(row)

    def list_versions(self, shift_key: str) -> tuple[ShiftReportVersionRecord, ...]:
        with self.db.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM shift_report_versions
                WHERE shift_key = ? ORDER BY version ASC;
                """,
                (shift_key,),
            ).fetchall()
        return tuple(self._row_to_record(row) for row in rows)

    def insert_computed(
        self,
        *,
        shift_key: str,
        input_hash: str,
        report: dict[str, Any],
        report_digest: str,
        actor: str,
    ) -> tuple[ShiftReportVersionRecord, bool]:
        """Insert a COMPUTED version, or return the existing content-hash row.

        Returns ``(record, created)``; ``created=False`` means a retry of the
        exact same inputs and no new version was added.
        """
        existing = self.find_by_input_hash(shift_key, input_hash)
        if existing is not None:
            return existing, False

        now = utc_now_iso()
        report_json = json.dumps(report, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        created = True
        with self.db.immediate_tx() as conn:
            max_row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM shift_report_versions WHERE shift_key = ?;",
                (shift_key,),
            ).fetchone()
            next_version = int(max_row["max_ver"]) + 1
            try:
                conn.execute(
                    """
                    INSERT INTO shift_report_versions
                        (shift_key, version, input_hash, report_json, report_digest,
                         lifecycle_status, actor, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        shift_key,
                        next_version,
                        input_hash,
                        report_json,
                        report_digest,
                        STATUS_COMPUTED,
                        actor,
                        now,
                    ),
                )
            except sqlite3.IntegrityError:
                # Concurrent/duplicate insert won the content-hash unique race.
                created = False
            row = conn.execute(
                """
                SELECT * FROM shift_report_versions
                WHERE shift_key = ? AND input_hash = ?;
                """,
                (shift_key, input_hash),
            ).fetchone()
        record = self._row_to_record(row)
        return record, created

    def mark_audited(
        self,
        *,
        shift_key: str,
        version: int,
        audit_seq: int,
        audit_entry_hash: str,
        event_type: str,
    ) -> ShiftReportVersionRecord:
        """Attach the audit chain reference and flip the version to AUDITED."""
        now = utc_now_iso()
        with self.db.immediate_tx() as conn:
            conn.execute(
                """
                UPDATE shift_report_versions
                SET lifecycle_status = ?, audit_seq = ?, audit_entry_hash = ?,
                    audit_event_type = ?, audited_at = ?
                WHERE shift_key = ? AND version = ?;
                """,
                (
                    STATUS_AUDITED,
                    int(audit_seq),
                    audit_entry_hash,
                    event_type,
                    now,
                    shift_key,
                    int(version),
                ),
            )
        return self.get_version(shift_key, version)

    def get_published_version(self, shift_key: str) -> int | None:
        with self.db.read_conn() as conn:
            row = conn.execute(
                "SELECT published_version FROM shift_report_published_pointer WHERE shift_key = ?;",
                (shift_key,),
            ).fetchone()
        return int(row["published_version"]) if row is not None else None

    def get_published_record(self, shift_key: str) -> ShiftReportVersionRecord | None:
        published_version = self.get_published_version(shift_key)
        if published_version is None:
            return None
        return self.get_version(shift_key, published_version)

    def advance_pointer(
        self,
        *,
        shift_key: str,
        version: int,
        actor: str,
        expected_published_version: int | None = None,
    ) -> PublishTransition:
        """Atomically switch the published pointer to an audited version.

        The previous PUBLISHED row is moved to SUPERSEDED in the same
        transaction, so a failed/outward publish that never reaches this
        method leaves the previous pointer untouched.
        """
        now = utc_now_iso()
        with self.db.immediate_tx() as conn:
            ptr_row = conn.execute(
                "SELECT published_version FROM shift_report_published_pointer WHERE shift_key = ?;",
                (shift_key,),
            ).fetchone()
            previous = int(ptr_row["published_version"]) if ptr_row is not None else None
            if (
                expected_published_version is not None
                and expected_published_version != (previous or 0)
            ):
                raise StaleReportPointerError(
                    expected_version=expected_published_version,
                    actual_version=previous,
                )

            target = conn.execute(
                "SELECT version, lifecycle_status FROM shift_report_versions WHERE shift_key = ? AND version = ?;",
                (shift_key, int(version)),
            ).fetchone()
            if target is None:
                raise ShiftReportNotFoundError(
                    f"Shift report {shift_key} version {version} does not exist",
                    extra={"shift_key": shift_key, "version": version},
                )

            conn.execute(
                """
                UPDATE shift_report_versions
                SET lifecycle_status = ?
                WHERE shift_key = ? AND lifecycle_status = ? AND version <> ?;
                """,
                (STATUS_SUPERSEDED, shift_key, STATUS_PUBLISHED, int(version)),
            )
            conn.execute(
                """
                UPDATE shift_report_versions
                SET lifecycle_status = ?, published_at = ?
                WHERE shift_key = ? AND version = ?;
                """,
                (STATUS_PUBLISHED, now, shift_key, int(version)),
            )
            conn.execute(
                """
                INSERT INTO shift_report_published_pointer
                    (shift_key, published_version, input_hash, actor, published_at)
                SELECT ?, version, input_hash, ?, ?
                FROM shift_report_versions
                WHERE shift_key = ? AND version = ?
                ON CONFLICT(shift_key) DO UPDATE SET
                    published_version = excluded.published_version,
                    input_hash = excluded.input_hash,
                    actor = excluded.actor,
                    published_at = excluded.published_at;
                """,
                (shift_key, actor, now, shift_key, int(version)),
            )
        return PublishTransition(
            shift_key=shift_key,
            published_version=int(version),
            previous_published_version=previous,
            published_at=now,
        )
