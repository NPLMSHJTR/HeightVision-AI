"""Dataset catalog, real-photo registry, sample selection & Phase 05 ground-truth capture protocol."""

from heightvision_core.dataset.ground_truth_capture import (
    GOLD_HEIGHT_PROTOCOLS,
    HEIGHT_TRUTH_CATEGORIES,
    GroundTruthCaptureKit,
    GroundTruthDatasetManager,
    GroundTruthRecord,
    PhysicalHeightSession,
    SubjectAnonymizer,
    sanitize_log_message,
    validate_dataset_manifest,
    validate_ground_truth_record,
    verify_image_integrity,
)

__all__ = [
    "GOLD_HEIGHT_PROTOCOLS",
    "HEIGHT_TRUTH_CATEGORIES",
    "GroundTruthCaptureKit",
    "GroundTruthDatasetManager",
    "GroundTruthRecord",
    "PhysicalHeightSession",
    "SubjectAnonymizer",
    "sanitize_log_message",
    "validate_dataset_manifest",
    "validate_ground_truth_record",
    "verify_image_integrity",
]
