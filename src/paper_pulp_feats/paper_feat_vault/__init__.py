"""Optimistic-locked SQLite WAL feature contract vault and cache invalidator."""

from .service import (
    ContractStateSnapshot,
    ContractTransitionResult,
    PaperFeatVaultService,
)
from .vault_store import (
    ContractVersionRecord,
    InvalidationRecord,
    StaleVersionError,
    VersionNotFoundError,
)

__all__ = [
    "ContractStateSnapshot",
    "ContractTransitionResult",
    "ContractVersionRecord",
    "InvalidationRecord",
    "PaperFeatVaultService",
    "StaleVersionError",
    "VersionNotFoundError",
]
