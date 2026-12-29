"""Evaluation, statistical auditing, selective risk-coverage & benchmarking modules."""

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
from heightvision_core.evaluation.phase05_evaluator import (
    FIVE_DOMAIN_KEYS,
    Phase05ScientificEvaluator,
    collect_runtime_provenance,
    compute_file_sha256,
    compute_selective_risk_curve,
)

__all__ = [
    "ConformalIntervalCalibrator",
    "EvaluationSample",
    "FIVE_DOMAIN_KEYS",
    "HeightEvaluationEngine",
    "Phase05ScientificEvaluator",
    "collect_runtime_provenance",
    "compare_local_vs_cloud_predictions",
    "compute_detection_map",
    "compute_file_sha256",
    "compute_grouped_detection_metrics",
    "compute_head_foot_localization_metrics",
    "compute_keypoint_error",
    "compute_selective_risk_curve",
]
