"""Public service facade and config_hash-bound summary cache for mill_feat_audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from paper_pulp_feats.pulp_wal_db import PulpWalDatabase

from .hash_ledger import (
    AuditChainEntry,
    ChainVerificationResult,
    ExportOutcome,
    append_hash_chain_entry,
    atomic_export_json,
    verify_hash_chain,
)


class AuditSummaryCache:
    """Caches compiled audit chain snapshots keyed by config_hash."""

    def __init__(self, initial_config_hash: str = "bootstrap") -> None:
        self._active_config_hash = initial_config_hash
        self._cached_snapshot: dict[str, Any] | None = None
        self._invalidation_count = 0

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def stats(self) -> dict[str, Any]:
        return {
            "active_config_hash": self._active_config_hash,
            "has_snapshot": self._cached_snapshot is not None,
            "invalidation_count": self._invalidation_count,
        }

    def invalidate(self, new_config_hash: str, reason: str = "contract_update") -> int:
        evicted = 1 if self._cached_snapshot is not None else 0
        self._cached_snapshot = None
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return evicted

    def get(self, config_hash: str) -> dict[str, Any] | None:
        if config_hash != self._active_config_hash or self._cached_snapshot is None:
            return None
        return dict(self._cached_snapshot)

    def put(self, config_hash: str, snapshot: Mapping[str, Any]) -> None:
        self._active_config_hash = config_hash
        self._cached_snapshot = dict(snapshot)


class MillFeatAuditService:
    """Service managing tamper-evident SHA-256 audit ledger and atomic JSON export."""

    def __init__(
        self,
        db: PulpWalDatabase | None = None,
        cache: AuditSummaryCache | None = None,
    ) -> None:
        self.db = db
        self.cache = cache or AuditSummaryCache()

    def attach_db(self, db: PulpWalDatabase) -> None:
        self.db = db

    def invalidate_cache(self, new_config_hash: str, reason: str = "contract_update") -> int:
        return self.cache.invalidate(new_config_hash, reason=reason)

    def record_event(
        self,
        event_type: str,
        actor: str,
        config_hash: str,
        payload: Mapping[str, Any],
        db: PulpWalDatabase | None = None,
    ) -> AuditChainEntry:
        """Append event to SHA-256 chain and invalidate cached summary snapshot."""
        target_db = db or self.db
        if target_db is None:
            raise RuntimeError("MillFeatAuditService requires a PulpWalDatabase instance")
        entry = append_hash_chain_entry(target_db, event_type, actor, config_hash, payload)
        self.cache.invalidate(config_hash, reason=f"audit_append:{event_type}")
        return entry

    def load_entries(self, db: PulpWalDatabase | None = None) -> list[AuditChainEntry]:
        """Read all audit chain entries in sequence order from SQLite WAL."""
        target_db = db or self.db
        if target_db is None:
            raise RuntimeError("MillFeatAuditService requires a PulpWalDatabase instance")
        with target_db.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT seq, event_type, actor, config_hash, payload_json, prev_hash, entry_hash, created_at
                FROM audit_chain_entries
                ORDER BY seq ASC;
                """
            ).fetchall()
        return [
            AuditChainEntry(
                seq=int(row["seq"]),
                event_type=str(row["event_type"]),
                actor=str(row["actor"]),
                config_hash=str(row["config_hash"]),
                payload=json.loads(str(row["payload_json"])),
                prev_hash=str(row["prev_hash"]),
                entry_hash=str(row["entry_hash"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def verify_and_summarize(
        self,
        config_hash: str | None = None,
        db: PulpWalDatabase | None = None,
    ) -> dict[str, Any]:
        """Verify entire SHA-256 hash chain and return cached or fresh summary."""
        effective_hash = config_hash or self.cache.active_config_hash
        cached = self.cache.get(effective_hash)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

        entries = self.load_entries(db=db)
        verification: ChainVerificationResult = verify_hash_chain(entries)
        snapshot = {
            "config_hash": effective_hash,
            "verification": verification.to_dict(),
            "entries": [e.to_dict() for e in entries],
            "cache_hit": False,
        }
        self.cache.put(effective_hash, snapshot)
        return snapshot

    def export_chain(
        self,
        target_path: str | Path,
        *,
        config_hash: str | None = None,
        fallback_dir: str | Path | None = None,
        db: PulpWalDatabase | None = None,
    ) -> ExportOutcome:
        """Verify chain and atomically export JSON ledger with unwritable-path fallback."""
        snapshot = self.verify_and_summarize(config_hash=config_hash, db=db)
        return atomic_export_json(target_path, snapshot, fallback_dir=fallback_dir)


_DEFAULT_AUDIT_SERVICE = MillFeatAuditService()


def get_default_audit_service() -> MillFeatAuditService:
    """Return process-wide default MillFeatAuditService instance."""
    return _DEFAULT_AUDIT_SERVICE
