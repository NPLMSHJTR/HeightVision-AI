"""Independent accuracy, head/foot localization, detection metrics, conformal calibration, and benchmarking."""

from heightvision_core.evaluation.evaluator import (
    ConformalIntervalCalibrator,
    EvaluationSample,
    HeightEvaluationEngine,
    compare_local_vs_cloud_predictions,
    compute_detection_map,
    compute_grouped_detection_metrics,
    compute_head_foot_localization_metrics,
    compute_keypoint_error,
)

__all__ = [
    "ConformalIntervalCalibrator",
    "EvaluationSample",
    "HeightEvaluationEngine",
    "compare_local_vs_cloud_predictions",
    "compute_detection_map",
    "compute_grouped_detection_metrics",
    "compute_head_foot_localization_metrics",
    "compute_keypoint_error",
]
