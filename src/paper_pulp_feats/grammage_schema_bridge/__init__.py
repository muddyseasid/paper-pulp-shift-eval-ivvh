"""Multi-generation grammage/moisture feature bridging with DAG validation."""

from .dag_compiler import (
    FeatureGraphCycleError,
    FeatureNodeSpec,
    compile_feature_dag,
    detect_dag_cycle,
    normalize_legacy_frame,
)
from .service import (
    BridgedFeatureFrame,
    GrammageSchemaBridgeService,
    SchemaBridgeCache,
    bridge_feature_frame,
    get_default_bridge_service,
)

__all__ = [
    "BridgedFeatureFrame",
    "FeatureGraphCycleError",
    "FeatureNodeSpec",
    "GrammageSchemaBridgeService",
    "SchemaBridgeCache",
    "bridge_feature_frame",
    "compile_feature_dag",
    "detect_dag_cycle",
    "get_default_bridge_service",
    "normalize_legacy_frame",
]
