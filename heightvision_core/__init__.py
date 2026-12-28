"""HeightVision AI — Phase 01 Core Engine Package.

Professional AI visual human height measurement research package with unified
dual-GPU (Local GPU + Google Colab Cloud GPU) architecture.
"""

__version__ = "0.1.0"
__phase__ = "Phase 01 - Core Algorithm R&D"

from heightvision_core.schemas import (
    BBox,
    Keypoint2D,
    HeadFootLocalization,
    ReferenceObjectResult,
    CameraGeometryResult,
    DepthAnalysisResult,
    QualityAssessment,
    ShootingGuidance,
    ModelPredictionRecord,
    FusionTrace,
    PersonMeasurementOutput,
    FrameAnalysisResult,
)

__all__ = [
    "__version__",
    "__phase__",
    "BBox",
    "Keypoint2D",
    "HeadFootLocalization",
    "ReferenceObjectResult",
    "CameraGeometryResult",
    "DepthAnalysisResult",
    "QualityAssessment",
    "ShootingGuidance",
    "ModelPredictionRecord",
    "FusionTrace",
    "PersonMeasurementOutput",
    "FrameAnalysisResult",
]
