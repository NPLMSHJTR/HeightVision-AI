"""Physical ReferenceCalibrationEngine (auto detection, solvePnP 3D distance, and calibration catalog)."""

from heightvision_core.reference.reference_detector import (
    REFERENCE_CATALOG,
    ReferenceCalibrationEngine,
    ReferenceDetector,
    order_quad_corners,
    solve_reference_pnp,
)

__all__ = [
    "REFERENCE_CATALOG",
    "ReferenceCalibrationEngine",
    "ReferenceDetector",
    "order_quad_corners",
    "solve_reference_pnp",
]
