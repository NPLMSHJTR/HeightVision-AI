"""Core Height Measurement Engine & Phase 03/04 Mode B Allometric / Error Decomposition Suite."""

from heightvision_core.measurement.height_engine import (
    HeightMeasurementEngine,
    measure_multiview_triangulation,
)
from heightvision_core.measurement.mode_b_estimator import (
    DEFAULT_ALLOMETRIC_PRIORS,
    AllometricModeBEstimator,
    ModeBErrorDecomposer,
    ModeBEstimateOutput,
    compute_legacy_raw_mode_b,
    fuse_mode_b_estimates,
)

__all__ = [
    "HeightMeasurementEngine",
    "measure_multiview_triangulation",
    "DEFAULT_ALLOMETRIC_PRIORS",
    "AllometricModeBEstimator",
    "ModeBEstimateOutput",
    "ModeBErrorDecomposer",
    "compute_legacy_raw_mode_b",
    "fuse_mode_b_estimates",
]
