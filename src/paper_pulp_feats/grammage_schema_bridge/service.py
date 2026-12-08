"""Public service facade and config_hash-bound cache for grammage_schema_bridge."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .dag_compiler import compile_feature_dag, evaluate_dag_operators, normalize_legacy_frame


@dataclass(frozen=True)
class BridgedFeatureFrame:
    """Output feature frame bridged to the active contract generation."""

    reel_id: str
    config_hash: str
    source_generation: str
    target_generation: str
    execution_order: tuple[str, ...]
    canonical_inputs: dict[str, Any]
    computed_features: dict[str, float]
    cache_hit: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SchemaBridgeCache:
    """Cache strictly bound to active config_hash; invalidates on version/config changes."""

    def __init__(self, initial_config_hash: str = "bootstrap") -> None:
        self._active_config_hash = initial_config_hash
        self._store: dict[tuple[str, str], BridgedFeatureFrame] = {}
        self._invalidation_count = 0
        self._hits = 0
        self._misses = 0

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def stats(self) -> dict[str, Any]:
        return {
            "active_config_hash": self._active_config_hash,
            "entries": len(self._store),
            "invalidation_count": self._invalidation_count,
            "hits": self._hits,
            "misses": self._misses,
        }

    def invalidate(self, new_config_hash: str, reason: str = "contract_update") -> int:
        """Clear cached entries and bind cache to the new config_hash."""
        evicted = len(self._store)
        self._store.clear()
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return evicted

    def get(self, config_hash: str, input_digest: str) -> BridgedFeatureFrame | None:
        if config_hash != self._active_config_hash:
            self._misses += 1
            return None
        cached = self._store.get((config_hash, input_digest))
        if cached is None:
            self._misses += 1
            return None
        self._hits += 1
        return BridgedFeatureFrame(
            reel_id=cached.reel_id,
            config_hash=cached.config_hash,
            source_generation=cached.source_generation,
            target_generation=cached.target_generation,
            execution_order=cached.execution_order,
            canonical_inputs=dict(cached.canonical_inputs),
            computed_features=dict(cached.computed_features),
            cache_hit=True,
        )

    def put(self, config_hash: str, input_digest: str, frame: BridgedFeatureFrame) -> None:
        if config_hash != self._active_config_hash:
            self._store.clear()
            self._active_config_hash = config_hash
        self._store[(config_hash, input_digest)] = frame


def _contract_digest(contract: Mapping[str, Any]) -> str:
    encoded = json.dumps(contract, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class GrammageSchemaBridgeService:
    """Bridges multi-generation feature payloads and validates feature DAGs."""

    def __init__(self, cache: SchemaBridgeCache | None = None) -> None:
        self.cache = cache or SchemaBridgeCache()

    def invalidate_cache(self, new_config_hash: str, reason: str = "contract_update") -> int:
        """Invalidate downstream bridge cache on contract publish/rollback."""
        return self.cache.invalidate(new_config_hash, reason=reason)

    def bridge_frame(
        self,
        raw_frame: Mapping[str, Any],
        contract: Mapping[str, Any],
        config_hash: str | None = None,
    ) -> BridgedFeatureFrame:
        """Compile contract DAG, bridge legacy/current fields, and return computed features."""
        effective_hash = config_hash or _contract_digest(contract)
        reel_id = str(raw_frame.get("reel_id", "REEL-UNKNOWN")).strip()
        dag_nodes = contract.get("dag_nodes") or []
        ordered_specs = compile_feature_dag(dag_nodes)

        canonical = normalize_legacy_frame(raw_frame, contract)
        input_key = hashlib.sha256(
            json.dumps(
                {"reel_id": reel_id, "canonical": canonical},
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        cached = self.cache.get(effective_hash, input_key)
        if cached is not None:
            return cached

        computed = evaluate_dag_operators(ordered_specs, canonical, contract)
        frame = BridgedFeatureFrame(
            reel_id=reel_id,
            config_hash=effective_hash,
            source_generation=str(canonical["source_generation"]),
            target_generation=str(canonical["target_generation"]),
            execution_order=tuple(spec.name for spec in ordered_specs),
            canonical_inputs=canonical,
            computed_features=computed,
            cache_hit=False,
        )
        self.cache.put(effective_hash, input_key, frame)
        return frame


_DEFAULT_BRIDGE_SERVICE = GrammageSchemaBridgeService()


def get_default_bridge_service() -> GrammageSchemaBridgeService:
    """Return process-wide default GrammageSchemaBridgeService instance."""
    return _DEFAULT_BRIDGE_SERVICE


def bridge_feature_frame(
    raw_frame: Mapping[str, Any],
    contract: Mapping[str, Any],
    config_hash: str | None = None,
) -> BridgedFeatureFrame:
    """Convenience helper using the default bridge service."""
    return _DEFAULT_BRIDGE_SERVICE.bridge_frame(raw_frame, contract, config_hash=config_hash)
