"""Dataset management, Phase 02.2 real-photo catalog, and Phase 03 five-stratum dataset system."""

from heightvision_core.dataset.catalog import (
    PUBLIC_CV_DATASETS,
    export_dataset_research_json,
    get_dataset_research_summary,
)
from heightvision_core.dataset.manager import (
    DataLeakageError,
    HeightDatasetManager,
    HeightDatasetRecord,
)
from heightvision_core.dataset.ground_truth_capture import (
    GOLD_HEIGHT_PROTOCOLS,
    HEIGHT_TRUTH_CATEGORIES,
    GroundTruthCaptureKit,
    GroundTruthRecord,
    validate_dataset_manifest,
    validate_ground_truth_record,
)
from heightvision_core.dataset.real_photo_dataset import (
    BODYM_PUBLIC_TRAIN_URLS,
    PHASE03_REAL_DATASET_AUDIT,
    REAL_PHOTO_STRATA,
    RealPhotoDatasetRecord,
    analyze_bodym_csv_rows,
    export_phase03_dataset_audit_json,
    fetch_and_analyze_bodym_split,
    get_phase03_dataset_audit_summary,
    validate_real_photo_dataset_integrity,
)

__all__ = [
    "PUBLIC_CV_DATASETS",
    "get_dataset_research_summary",
    "export_dataset_research_json",
    "HeightDatasetRecord",
    "HeightDatasetManager",
    "DataLeakageError",
    "REAL_PHOTO_STRATA",
    "BODYM_PUBLIC_TRAIN_URLS",
    "PHASE03_REAL_DATASET_AUDIT",
    "RealPhotoDatasetRecord",
    "analyze_bodym_csv_rows",
    "fetch_and_analyze_bodym_split",
    "validate_real_photo_dataset_integrity",
    "get_phase03_dataset_audit_summary",
    "export_phase03_dataset_audit_json",
    "HEIGHT_TRUTH_CATEGORIES",
    "GOLD_HEIGHT_PROTOCOLS",
    "GroundTruthRecord",
    "GroundTruthCaptureKit",
    "validate_ground_truth_record",
    "validate_dataset_manifest",
]
