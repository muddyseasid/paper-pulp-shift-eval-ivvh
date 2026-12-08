"""Public service facade for contract versioning and downstream cache broadcast."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from paper_pulp_feats.grammage_schema_bridge.service import (
    GrammageSchemaBridgeService,
    get_default_bridge_service,
)
from paper_pulp_feats.mill_feat_audit.service import (
    MillFeatAuditService,
    get_default_audit_service,
)
from paper_pulp_feats.pulp_wal_db import PulpWalDatabase
from paper_pulp_feats.scanner_outage_mux.service import (
    ScannerOutageMuxService,
    get_default_outage_service,
)

from .vault_store import (
    ContractVersionRecord,
    InvalidationRecord,
    ensure_seed_contract,
    optimistic_publish_contract,
    optimistic_rollback_contract,
)

DOWNSTREAM_CACHE_TARGETS: tuple[str, ...] = (
    "grammage_schema_bridge",
    "scanner_outage_mux",
    "mill_feat_audit",
)


@dataclass(frozen=True)
class ContractStateSnapshot:
    """Full snapshot of active contract, version history, and invalidation log."""

    active_version: int
    config_hash: str
    active_contract: dict[str, Any]
    versions: tuple[ContractVersionRecord, ...]
    recent_invalidations: tuple[InvalidationRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_version": self.active_version,
            "config_hash": self.config_hash,
            "active_contract": dict(self.active_contract),
            "versions": [v.to_dict() for v in self.versions],
            "recent_invalidations": [inv.to_dict() for inv in self.recent_invalidations],
        }


@dataclass(frozen=True)
class ContractTransitionResult:
    """Result of an atomic publish or rollback including downstream invalidation stats."""

    action: str
    record: ContractVersionRecord
    invalidations: tuple[InvalidationRecord, ...]
    evicted_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "record": self.record.to_dict(),
            "invalidations": [inv.to_dict() for inv in self.invalidations],
            "evicted_counts": dict(self.evicted_counts),
        }


class PaperFeatVaultService:
    """Manages SQLite WAL contract versions and broadcasts config_hash invalidations."""

    def __init__(
        self,
        db: PulpWalDatabase,
        *,
        bridge_service: GrammageSchemaBridgeService | None = None,
        outage_service: ScannerOutageMuxService | None = None,
        audit_service: MillFeatAuditService | None = None,
    ) -> None:
        self.db = db
        self.bridge_service = bridge_service or get_default_bridge_service()
        self.outage_service = outage_service or get_default_outage_service()
        self.audit_service = audit_service or get_default_audit_service()
        self.audit_service.attach_db(self.db)
        self._listeners: list[Callable[[str, str], None]] = []

    def register_invalidation_listener(self, listener: Callable[[str, str], None]) -> None:
        """Register an additional callback notified with (new_config_hash, reason)."""
        self._listeners.append(listener)

    def _broadcast_invalidation(self, new_config_hash: str, reason: str) -> dict[str, int]:
        evicted = {
            "grammage_schema_bridge": self.bridge_service.invalidate_cache(new_config_hash, reason=reason),
            "scanner_outage_mux": self.outage_service.invalidate_cache(new_config_hash, reason=reason),
            "mill_feat_audit": self.audit_service.invalidate_cache(new_config_hash, reason=reason),
        }
        for listener in self._listeners:
            listener(new_config_hash, reason)
        return evicted

    def bootstrap(self, seed_contract: Mapping[str, Any], author: str = "system_bootstrap") -> ContractVersionRecord:
        """Initialize version 1 if empty and align downstream caches to active config_hash."""
        record = ensure_seed_contract(self.db, seed_contract, author=author)
        self._broadcast_invalidation(record.config_hash, reason="bootstrap_sync")
        return record

    def get_state(self) -> ContractStateSnapshot:
        """Read current active contract pointer, version history, and invalidation events."""
        with self.db.read_conn() as conn:
            ptr = conn.execute(
                "SELECT active_version, config_hash FROM active_contract_pointer WHERE singleton_id = 1;"
            ).fetchone()
            if ptr is None:
                raise RuntimeError("Contract vault is not bootstrapped")
            active_ver = int(ptr["active_version"])
            active_hash = str(ptr["config_hash"])
            version_rows = conn.execute(
                "SELECT * FROM contract_versions ORDER BY version ASC;"
            ).fetchall()
            inv_rows = conn.execute(
                "SELECT * FROM invalidation_events ORDER BY event_id DESC LIMIT 30;"
            ).fetchall()

        versions = tuple(
            ContractVersionRecord(
                version=int(r["version"]),
                schema_generation=str(r["schema_generation"]),
                config_hash=str(r["config_hash"]),
                contract=json.loads(str(r["contract_json"])),
                author=str(r["author"]),
                reason=str(r["reason"]),
                created_at=str(r["created_at"]),
            )
            for r in version_rows
        )
        active_record = next(v for v in versions if v.version == active_ver)
        invalidations = tuple(
            InvalidationRecord(
                event_id=int(r["event_id"]),
                version=int(r["version"]),
                config_hash=str(r["config_hash"]),
                target_module=str(r["target_module"]),
                reason=str(r["reason"]),
                created_at=str(r["created_at"]),
            )
            for r in inv_rows
        )
        return ContractStateSnapshot(
            active_version=active_ver,
            config_hash=active_hash,
            active_contract=active_record.contract,
            versions=versions,
            recent_invalidations=invalidations,
        )

    def publish_contract(
        self,
        *,
        expected_version: int,
        new_contract: Mapping[str, Any],
        author: str = "mill_engineer",
        reason: str = "contract_upgrade",
    ) -> ContractTransitionResult:
        """Optimistically publish a new contract version and invalidate downstream caches."""
        record, inv_records = optimistic_publish_contract(
            self.db,
            expected_version=expected_version,
            new_contract=new_contract,
            author=author,
            reason=reason,
            invalidation_targets=DOWNSTREAM_CACHE_TARGETS,
        )
        evicted = self._broadcast_invalidation(record.config_hash, reason=f"publish:v{record.version}")
        self.audit_service.record_event(
            "CONTRACT_PUBLISH",
            actor=author,
            config_hash=record.config_hash,
            payload={
                "version": record.version,
                "schema_generation": record.schema_generation,
                "reason": reason,
                "invalidated_targets": list(DOWNSTREAM_CACHE_TARGETS),
            },
            db=self.db,
        )
        return ContractTransitionResult(
            action="publish",
            record=record,
            invalidations=tuple(inv_records),
            evicted_counts=evicted,
        )

    def rollback_contract(
        self,
        *,
        expected_version: int,
        target_version: int,
        author: str = "mill_engineer",
        reason: str = "rollback_to_stable",
    ) -> ContractTransitionResult:
        """Optimistically roll back active contract version and invalidate downstream caches."""
        record, inv_records = optimistic_rollback_contract(
            self.db,
            expected_version=expected_version,
            target_version=target_version,
            author=author,
            reason=reason,
            invalidation_targets=DOWNSTREAM_CACHE_TARGETS,
        )
        evicted = self._broadcast_invalidation(record.config_hash, reason=f"rollback:v{record.version}")
        self.audit_service.record_event(
            "CONTRACT_ROLLBACK",
            actor=author,
            config_hash=record.config_hash,
            payload={
                "target_version": record.version,
                "expected_version": expected_version,
                "reason": reason,
                "invalidated_targets": list(DOWNSTREAM_CACHE_TARGETS),
            },
            db=self.db,
        )
        return ContractTransitionResult(
            action="rollback",
            record=record,
            invalidations=tuple(inv_records),
            evicted_counts=evicted,
        )
