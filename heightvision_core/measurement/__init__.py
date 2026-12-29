"""Core Height Measurement Engine + Phase 03 AllometricModeBEstimator."""

from heightvision_core.measurement.height_engine import (
    HeightMeasurementEngine,
    build_multi_person_comparison,
    measure_multiview_triangulation,
)
from heightvision_core.measurement.mode_b_estimator import (
    AllometricModeBEstimator,
    DEFAULT_ALLOMETRIC_PRIORS,
    ModeBEstimateOutput,
)

__all__ = [
    "HeightMeasurementEngine",
    "AllometricModeBEstimator",
    "ModeBEstimateOutput",
    "DEFAULT_ALLOMETRIC_PRIORS",
    "measure_multiview_triangulation",
    "build_multi_person_comparison",
]
