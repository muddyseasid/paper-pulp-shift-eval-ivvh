"""SQLite WAL BEGIN IMMEDIATE store for optimistic-locked contract versioning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from paper_pulp_feats.pulp_wal_db import PulpWalDatabase, compute_config_hash, utc_now_iso


class StaleVersionError(RuntimeError):
    """Raised when a contract publish or rollback carries a stale expected_version."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Stale contract version: expected_version={expected_version}, active_version={actual_version}"
        )


class VersionNotFoundError(KeyError):
    """Raised when rolling back to a non-existent contract version."""


@dataclass(frozen=True)
class ContractVersionRecord:
    """Immutable persisted feature contract version."""

    version: int
    schema_generation: str
    config_hash: str
    contract: dict[str, Any]
    author: str
    reason: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InvalidationRecord:
    """Persisted downstream cache invalidation broadcast log entry."""

    event_id: int
    version: int
    config_hash: str
    target_module: str
    reason: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ensure_seed_contract(
    db: PulpWalDatabase,
    seed_contract: Mapping[str, Any],
    author: str = "system_bootstrap",
) -> ContractVersionRecord:
    """Idempotently initialize version 1 if the contract store is empty."""
    contract_copy = dict(seed_contract)
    contract_copy.setdefault("version", 1)
    schema_gen = str(contract_copy.get("schema_generation", "v2_dewatering_operator"))
    config_hash = compute_config_hash(contract_copy)
    now = utc_now_iso()

    with db.immediate_tx() as conn:
        ptr = conn.execute(
            "SELECT active_version FROM active_contract_pointer WHERE singleton_id = 1;"
        ).fetchone()
        if ptr is not None:
            active_ver = int(ptr["active_version"])
            row = conn.execute(
                "SELECT * FROM contract_versions WHERE version = ?;",
                (active_ver,),
            ).fetchone()
            return ContractVersionRecord(
                version=int(row["version"]),
                schema_generation=str(row["schema_generation"]),
                config_hash=str(row["config_hash"]),
                contract=json.loads(str(row["contract_json"])),
                author=str(row["author"]),
                reason=str(row["reason"]),
                created_at=str(row["created_at"]),
            )

        version = int(contract_copy["version"])
        contract_json = json.dumps(contract_copy, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        conn.execute(
            """
            INSERT INTO contract_versions
                (version, schema_generation, config_hash, contract_json, author, reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (version, schema_gen, config_hash, contract_json, author, "bootstrap_seed", now),
        )
        conn.execute(
            """
            INSERT INTO active_contract_pointer (singleton_id, active_version, config_hash, updated_at)
            VALUES (1, ?, ?, ?);
            """,
            (version, config_hash, now),
        )
    return ContractVersionRecord(
        version=version,
        schema_generation=schema_gen,
        config_hash=config_hash,
        contract=contract_copy,
        author=author,
        reason="bootstrap_seed",
        created_at=now,
    )


def optimistic_publish_contract(
    db: PulpWalDatabase,
    *,
    expected_version: int,
    new_contract: Mapping[str, Any],
    author: str,
    reason: str,
    invalidation_targets: tuple[str, ...],
) -> tuple[ContractVersionRecord, list[InvalidationRecord]]:
    """Atomically advance contract version under BEGIN IMMEDIATE optimistic lock."""
    now = utc_now_iso()
    with db.immediate_tx() as conn:
        ptr = conn.execute(
            "SELECT active_version FROM active_contract_pointer WHERE singleton_id = 1;"
        ).fetchone()
        if ptr is None:
            raise VersionNotFoundError("Contract vault is not initialized")
        active_version = int(ptr["active_version"])
        if expected_version != active_version:
            raise StaleVersionError(expected_version=expected_version, actual_version=active_version)

        max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_ver FROM contract_versions;").fetchone()
        next_version = int(max_row["max_ver"]) + 1
        contract_copy = dict(new_contract)
        contract_copy["version"] = next_version
        schema_gen = str(contract_copy.get("schema_generation", "v2_dewatering_operator"))
        config_hash = compute_config_hash(contract_copy)
        contract_json = json.dumps(contract_copy, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

        conn.execute(
            """
            INSERT INTO contract_versions
                (version, schema_generation, config_hash, contract_json, author, reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (next_version, schema_gen, config_hash, contract_json, author, reason, now),
        )
        conn.execute(
            """
            UPDATE active_contract_pointer
            SET active_version = ?, config_hash = ?, updated_at = ?
            WHERE singleton_id = 1;
            """,
            (next_version, config_hash, now),
        )
        inv_records: list[InvalidationRecord] = []
        for target in invalidation_targets:
            cur = conn.execute(
                """
                INSERT INTO invalidation_events (version, config_hash, target_module, reason, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (next_version, config_hash, target, f"publish:{reason}", now),
            )
            inv_records.append(
                InvalidationRecord(
                    event_id=int(cur.lastrowid),
                    version=next_version,
                    config_hash=config_hash,
                    target_module=target,
                    reason=f"publish:{reason}",
                    created_at=now,
                )
            )
    record = ContractVersionRecord(
        version=next_version,
        schema_generation=schema_gen,
        config_hash=config_hash,
        contract=contract_copy,
        author=author,
        reason=reason,
        created_at=now,
    )
    return record, inv_records


def optimistic_rollback_contract(
    db: PulpWalDatabase,
    *,
    expected_version: int,
    target_version: int,
    author: str,
    reason: str,
    invalidation_targets: tuple[str, ...],
) -> tuple[ContractVersionRecord, list[InvalidationRecord]]:
    """Atomically roll back active pointer to an earlier contract version with optimistic lock."""
    now = utc_now_iso()
    with db.immediate_tx() as conn:
        ptr = conn.execute(
            "SELECT active_version FROM active_contract_pointer WHERE singleton_id = 1;"
        ).fetchone()
        if ptr is None:
            raise VersionNotFoundError("Contract vault is not initialized")
        active_version = int(ptr["active_version"])
        if expected_version != active_version:
            raise StaleVersionError(expected_version=expected_version, actual_version=active_version)

        target_row = conn.execute(
            "SELECT * FROM contract_versions WHERE version = ?;",
            (target_version,),
        ).fetchone()
        if target_row is None:
            raise VersionNotFoundError(f"Target version {target_version} does not exist")

        target_hash = str(target_row["config_hash"])
        conn.execute(
            """
            UPDATE active_contract_pointer
            SET active_version = ?, config_hash = ?, updated_at = ?
            WHERE singleton_id = 1;
            """,
            (target_version, target_hash, now),
        )
        inv_records: list[InvalidationRecord] = []
        for target in invalidation_targets:
            cur = conn.execute(
                """
                INSERT INTO invalidation_events (version, config_hash, target_module, reason, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (target_version, target_hash, target, f"rollback_by_{author}:{reason}", now),
            )
            inv_records.append(
                InvalidationRecord(
                    event_id=int(cur.lastrowid),
                    version=target_version,
                    config_hash=target_hash,
                    target_module=target,
                    reason=f"rollback_by_{author}:{reason}",
                    created_at=now,
                )
            )
    record = ContractVersionRecord(
        version=int(target_row["version"]),
        schema_generation=str(target_row["schema_generation"]),
        config_hash=target_hash,
        contract=json.loads(str(target_row["contract_json"])),
        author=str(target_row["author"]),
        reason=str(target_row["reason"]),
        created_at=str(target_row["created_at"]),
    )
    return record, inv_records
