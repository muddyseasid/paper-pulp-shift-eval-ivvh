"""Three-tier basis-weight/moisture scanner outage fallback arbitrator."""

from .arbitrator import (
    TIER_CREW_GRADE_BASELINE,
    TIER_RECENT_VALID_SCAN,
    TIER_SPEED_TIER_SAFE_DEFAULT,
    CandidateSource,
    arbitrate_scanner_fallback,
)
from .service import (
    FallbackDecision,
    OutageMuxCache,
    ScannerOutageMuxService,
    get_default_outage_service,
    resolve_scanner_outage,
)

__all__ = [
    "CandidateSource",
    "FallbackDecision",
    "OutageMuxCache",
    "ScannerOutageMuxService",
    "TIER_CREW_GRADE_BASELINE",
    "TIER_RECENT_VALID_SCAN",
    "TIER_SPEED_TIER_SAFE_DEFAULT",
    "arbitrate_scanner_fallback",
    "get_default_outage_service",
    "resolve_scanner_outage",
]
