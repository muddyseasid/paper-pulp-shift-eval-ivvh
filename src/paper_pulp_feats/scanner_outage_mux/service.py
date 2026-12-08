"""Public service facade and config_hash-bound cache for scanner_outage_mux."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .arbitrator import CandidateSource, arbitrate_scanner_fallback


@dataclass(frozen=True)
class FallbackDecision:
    """Deterministic scanner outage fallback arbitration decision with conflict audit."""

    reel_id: str
    machine_id: str
    config_hash: str
    winning_tier: str
    winning_source_id: str
    winning_priority: int
    grammage_gsm: float
    moisture_pct: float
    status_code: str
    candidates_evaluated: tuple[CandidateSource, ...]
    cache_hit: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "reel_id": self.reel_id,
            "machine_id": self.machine_id,
            "config_hash": self.config_hash,
            "winning_tier": self.winning_tier,
            "winning_source_id": self.winning_source_id,
            "winning_priority": self.winning_priority,
            "grammage_gsm": self.grammage_gsm,
            "moisture_pct": self.moisture_pct,
            "status_code": self.status_code,
            "candidates_evaluated": [c.to_dict() for c in self.candidates_evaluated],
            "cache_hit": self.cache_hit,
        }


class OutageMuxCache:
    """Config-hash bound cache for scanner fallback decisions."""

    def __init__(self, initial_config_hash: str = "bootstrap") -> None:
        self._active_config_hash = initial_config_hash
        self._entries: dict[tuple[str, str], FallbackDecision] = {}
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
            "entries": len(self._entries),
            "invalidation_count": self._invalidation_count,
        }

    def invalidate(self, new_config_hash: str, reason: str = "contract_update") -> int:
        evicted = len(self._entries)
        self._entries.clear()
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return evicted

    def get(self, config_hash: str, req_digest: str) -> FallbackDecision | None:
        if config_hash != self._active_config_hash:
            return None
        cached = self._entries.get((config_hash, req_digest))
        if cached is None:
            return None
        return FallbackDecision(
            reel_id=cached.reel_id,
            machine_id=cached.machine_id,
            config_hash=cached.config_hash,
            winning_tier=cached.winning_tier,
            winning_source_id=cached.winning_source_id,
            winning_priority=cached.winning_priority,
            grammage_gsm=cached.grammage_gsm,
            moisture_pct=cached.moisture_pct,
            status_code=cached.status_code,
            candidates_evaluated=cached.candidates_evaluated,
            cache_hit=True,
        )

    def put(self, config_hash: str, req_digest: str, decision: FallbackDecision) -> None:
        if config_hash != self._active_config_hash:
            self._entries.clear()
            self._active_config_hash = config_hash
        self._entries[(config_hash, req_digest)] = decision


def _hash_payload(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class ScannerOutageMuxService:
    """Service coordinating order-independent scanner outage fallback arbitration."""

    def __init__(self, cache: OutageMuxCache | None = None) -> None:
        self.cache = cache or OutageMuxCache()

    def invalidate_cache(self, new_config_hash: str, reason: str = "contract_update") -> int:
        return self.cache.invalidate(new_config_hash, reason=reason)

    def resolve_outage(
        self,
        request: Mapping[str, Any],
        recent_scans: Sequence[Mapping[str, Any]],
        crew_baselines: Sequence[Mapping[str, Any]],
        contract: Mapping[str, Any],
        config_hash: str | None = None,
    ) -> FallbackDecision:
        """Resolve scanner outage deterministically using config_hash-bound caching."""
        effective_hash = config_hash or _hash_payload(contract)
        canonical_req = {
            "request": dict(request),
            "recent_scans": sorted(
                (dict(item) for item in recent_scans),
                key=lambda x: str(x.get("scan_id", "")),
            ),
            "crew_baselines": sorted(
                (dict(item) for item in crew_baselines),
                key=lambda x: str(x.get("baseline_id", "")),
            ),
        }
        req_digest = _hash_payload(canonical_req)

        cached = self.cache.get(effective_hash, req_digest)
        if cached is not None:
            return cached

        winner, evaluated, status_code = arbitrate_scanner_fallback(
            request=request,
            recent_scans=recent_scans,
            crew_baselines=crew_baselines,
            contract=contract,
        )
        decision = FallbackDecision(
            reel_id=str(request.get("reel_id", "REEL-UNKNOWN")).strip(),
            machine_id=str(request.get("machine_id", "PM-03")).strip(),
            config_hash=effective_hash,
            winning_tier=winner.tier_name,
            winning_source_id=winner.source_id,
            winning_priority=winner.tier_priority,
            grammage_gsm=round(winner.grammage_gsm, 4),
            moisture_pct=round(winner.moisture_pct, 4),
            status_code=status_code,
            candidates_evaluated=tuple(evaluated),
            cache_hit=False,
        )
        self.cache.put(effective_hash, req_digest, decision)
        return decision


_DEFAULT_OUTAGE_SERVICE = ScannerOutageMuxService()


def get_default_outage_service() -> ScannerOutageMuxService:
    """Return process-wide default ScannerOutageMuxService instance."""
    return _DEFAULT_OUTAGE_SERVICE


def resolve_scanner_outage(
    request: Mapping[str, Any],
    recent_scans: Sequence[Mapping[str, Any]],
    crew_baselines: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any],
    config_hash: str | None = None,
) -> FallbackDecision:
    """Convenience helper using the default outage service."""
    return _DEFAULT_OUTAGE_SERVICE.resolve_outage(
        request=request,
        recent_scans=recent_scans,
        crew_baselines=crew_baselines,
        contract=contract,
        config_hash=config_hash,
    )
