"""Human detection module supporting YOLO11, RT-DETR (Ultralytics & HF), and OpenCV fallback."""

from heightvision_core.detection.detector import (
    DetectionBatchResult,
    PersonDetector,
    benchmark_detectors,
)

__all__ = ["DetectionBatchResult", "PersonDetector", "benchmark_detectors"]
