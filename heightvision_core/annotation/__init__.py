"""HeightVision AI Phase 04 Manual Landmark & Contour Annotation Suite."""

from heightvision_core.annotation.annotation_tool import (
    ANNOTATABLE_LANDMARKS,
    VALID_VISIBILITY_STATES,
    AnnotationStore,
    HeightVisionAnnotationTool,
    LandmarkPoint,
    PersonAnnotation,
    build_standalone_html_annotator,
    compare_annotators,
    compute_polygon_iou_dice,
)

__all__ = [
    "ANNOTATABLE_LANDMARKS",
    "VALID_VISIBILITY_STATES",
    "AnnotationStore",
    "HeightVisionAnnotationTool",
    "LandmarkPoint",
    "PersonAnnotation",
    "build_standalone_html_annotator",
    "compare_annotators",
    "compute_polygon_iou_dice",
]
