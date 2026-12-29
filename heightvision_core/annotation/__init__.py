"""Phase 05 HeightVisionAnnotationTool package (17-landmark boundary GT, dual-annotator IAA & arbitration)."""

from heightvision_core.annotation.annotation_tool import (
    ANNOTATABLE_LANDMARKS,
    CORE_LANDMARKS,
    EXTENDED_PHASE05_LANDMARKS,
    LANDMARK_SEMANTIC_GROUPS,
    VALID_VISIBILITY_STATES,
    AnnotationStore,
    ArbitrationRecord,
    ConsensusGroundTruth,
    HeightVisionAnnotationTool,
    LandmarkPoint,
    OcclusionRegion,
    PersonAnnotation,
    build_standalone_html_annotator,
    compare_annotators,
    compute_polygon_iou_dice,
    generate_consensus_ground_truth,
)

__all__ = [
    "ANNOTATABLE_LANDMARKS",
    "CORE_LANDMARKS",
    "EXTENDED_PHASE05_LANDMARKS",
    "LANDMARK_SEMANTIC_GROUPS",
    "VALID_VISIBILITY_STATES",
    "AnnotationStore",
    "ArbitrationRecord",
    "ConsensusGroundTruth",
    "HeightVisionAnnotationTool",
    "LandmarkPoint",
    "OcclusionRegion",
    "PersonAnnotation",
    "build_standalone_html_annotator",
    "compare_annotators",
    "compute_polygon_iou_dice",
    "generate_consensus_ground_truth",
]
