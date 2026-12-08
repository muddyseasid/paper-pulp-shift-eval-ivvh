"""SHA-256 tamper-evident hash chain and atomic fsync+os.replace JSON exporter."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from paper_pulp_feats.pulp_wal_db import PulpWalDatabase, utc_now_iso

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditChainEntry:
    """Single immutable entry in the mill feature audit hash chain."""

    seq: int
    event_type: str
    actor: str
    config_hash: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChainVerificationResult:
    """Result of full SHA-256 hash-chain integrity check."""

    valid: bool
    total_entries: int
    broken_seq: int | None
    reason: str
    head_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExportOutcome:
    """Result of atomic JSON export including fallback path info if target is unwritable."""

    exported_path: str
    requested_path: str
    degraded: bool
    reason_code: str
    bytes_written: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_entry_hash(
    prev_hash: str,
    event_type: str,
    actor: str,
    config_hash: str,
    payload: Mapping[str, Any],
    created_at: str,
) -> str:
    """Compute deterministic SHA-256 digest linking previous entry hash and payload."""
    body = {
        "prev_hash": prev_hash,
        "event_type": event_type,
        "actor": actor,
        "config_hash": config_hash,
        "payload": dict(payload),
        "created_at": created_at,
    }
    encoded = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def append_hash_chain_entry(
    db: PulpWalDatabase,
    event_type: str,
    actor: str,
    config_hash: str,
    payload: Mapping[str, Any],
) -> AuditChainEntry:
    """Append a new hash-linked entry inside an immediate SQLite WAL transaction."""
    created_at = utc_now_iso()
    payload_copy = dict(payload)
    payload_json = json.dumps(payload_copy, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    with db.immediate_tx() as conn:
        row = conn.execute(
            "SELECT entry_hash FROM audit_chain_entries ORDER BY seq DESC LIMIT 1;"
        ).fetchone()
        prev_hash = str(row["entry_hash"]) if row is not None else GENESIS_HASH
        entry_hash = compute_entry_hash(prev_hash, event_type, actor, config_hash, payload_copy, created_at)
        cursor = conn.execute(
            """
            INSERT INTO audit_chain_entries
                (event_type, actor, config_hash, payload_json, prev_hash, entry_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (event_type, actor, config_hash, payload_json, prev_hash, entry_hash, created_at),
        )
        seq = int(cursor.lastrowid)
    return AuditChainEntry(
        seq=seq,
        event_type=event_type,
        actor=actor,
        config_hash=config_hash,
        payload=payload_copy,
        prev_hash=prev_hash,
        entry_hash=entry_hash,
        created_at=created_at,
    )


def verify_hash_chain(entries: Sequence[AuditChainEntry]) -> ChainVerificationResult:
    """Verify full SHA-256 chain continuity from genesis hash to tail."""
    expected_prev = GENESIS_HASH
    for entry in entries:
        if entry.prev_hash != expected_prev:
            return ChainVerificationResult(
                valid=False,
                total_entries=len(entries),
                broken_seq=entry.seq,
                reason=f"prev_hash mismatch at seq={entry.seq}",
                head_hash=expected_prev,
            )
        recomputed = compute_entry_hash(
            entry.prev_hash,
            entry.event_type,
            entry.actor,
            entry.config_hash,
            entry.payload,
            entry.created_at,
        )
        if recomputed != entry.entry_hash:
            return ChainVerificationResult(
                valid=False,
                total_entries=len(entries),
                broken_seq=entry.seq,
                reason=f"entry_hash tamper detected at seq={entry.seq}",
                head_hash=expected_prev,
            )
        expected_prev = entry.entry_hash
    return ChainVerificationResult(
        valid=True,
        total_entries=len(entries),
        broken_seq=None,
        reason="OK",
        head_hash=expected_prev,
    )


def _write_atomic_file(target_path: Path, data_bytes: bytes) -> int:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".audit_tmp_", suffix=".json", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return len(data_bytes)


def atomic_export_json(
    target_path: str | Path,
    document: Mapping[str, Any],
    *,
    fallback_dir: str | Path | None = None,
) -> ExportOutcome:
    """Atomically write JSON with fsync+os.replace; degrade gracefully if path is unwritable."""
    requested = Path(target_path)
    serialized = (json.dumps(document, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    try:
        written = _write_atomic_file(requested, serialized)
        return ExportOutcome(
            exported_path=str(requested),
            requested_path=str(requested),
            degraded=False,
            reason_code="EXPORT_OK",
            bytes_written=written,
        )
    except OSError:
        base_fallback = Path(fallback_dir) if fallback_dir is not None else Path(tempfile.gettempdir()) / "paper_pulp_audit_fallback"
        fallback_target = base_fallback / requested.name
        written = _write_atomic_file(fallback_target, serialized)
        return ExportOutcome(
            exported_path=str(fallback_target),
            requested_path=str(requested),
            degraded=True,
            reason_code="AUDIT_EXPORT_PATH_FALLBACK",
            bytes_written=written,
        )
