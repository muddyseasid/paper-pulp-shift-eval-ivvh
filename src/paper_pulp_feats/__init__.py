"""paper_pulp_feats: Wet-end pulp dewatering feature bridging & scanner fallback."""

from .pulp_wal_db import PulpWalDatabase, compute_config_hash
from .pulp_workflow import PulpFeatureWorkspace
from .shift_report import ShiftBreakReportService

__version__ = "1.0.0"

__all__ = [
    "PulpFeatureWorkspace",
    "PulpWalDatabase",
    "ShiftBreakReportService",
    "__version__",
    "compute_config_hash",
]
