"""Human instance segmentation supporting Two-Stage YOLO-seg + SAM 2, standalone SAM 2, YOLO11-seg, and GrabCut."""

from heightvision_core.segmentation.segmenter import (
    PersonSegmenter,
    TwoStagePersonSegmenter,
    SegmentationOutputBundle,
    compute_mask_iou,
    compute_mask_dice,
)

__all__ = [
    "PersonSegmenter",
    "TwoStagePersonSegmenter",
    "SegmentationOutputBundle",
    "compute_mask_iou",
    "compute_mask_dice",
]
