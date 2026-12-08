"""SHA-256 hash-chain audit ledger with atomic fsync+replace JSON export."""

from .hash_ledger import (
    GENESIS_HASH,
    AuditChainEntry,
    ChainVerificationResult,
    ExportOutcome,
    append_hash_chain_entry,
    atomic_export_json,
    compute_entry_hash,
    verify_hash_chain,
)
from .service import (
    AuditSummaryCache,
    MillFeatAuditService,
    get_default_audit_service,
)

__all__ = [
    "AuditChainEntry",
    "AuditSummaryCache",
    "ChainVerificationResult",
    "ExportOutcome",
    "GENESIS_HASH",
    "MillFeatAuditService",
    "append_hash_chain_entry",
    "atomic_export_json",
    "compute_entry_hash",
    "get_default_audit_service",
    "verify_hash_chain",
]
