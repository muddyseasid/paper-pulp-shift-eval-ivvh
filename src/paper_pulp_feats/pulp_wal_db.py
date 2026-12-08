"""SQLite WAL persistence primitives for contract versioning and audit ledger."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    """Return current UTC timestamp in canonical ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize any JSON-compatible object deterministically."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def compute_config_hash(payload: Any) -> str:
    """Compute SHA-256 hex digest over canonicalized contract configuration."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


class PulpWalDatabase:
    """Thread-safe SQLite WAL database wrapper supporting BEGIN IMMEDIATE transactions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured with WAL mode and busy timeout."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self.connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS contract_versions (
                        version INTEGER PRIMARY KEY,
                        schema_generation TEXT NOT NULL,
                        config_hash TEXT NOT NULL,
                        contract_json TEXT NOT NULL,
                        author TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS active_contract_pointer (
                        singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                        active_version INTEGER NOT NULL,
                        config_hash TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        FOREIGN KEY (active_version) REFERENCES contract_versions(version)
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS invalidation_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        version INTEGER NOT NULL,
                        config_hash TEXT NOT NULL,
                        target_module TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_chain_entries (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_type TEXT NOT NULL,
                        actor TEXT NOT NULL,
                        config_hash TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        prev_hash TEXT NOT NULL,
                        entry_hash TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    @contextmanager
    def immediate_tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire an exclusive write lock at transaction start via BEGIN IMMEDIATE."""
        with self._lock:
            conn = self.connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        """Open a read-only snapshot connection under the instance lock."""
        with self._lock:
            conn = self.connect()
            try:
                yield conn
            finally:
                conn.close()
