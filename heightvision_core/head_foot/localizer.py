"""Independent Head-Top (Skull Crown) and Foot-Bottom (Ground Contact) Localization Module.

Phase 04 Scenario-Adaptive Refactor:
- Delegates skull-crown localization to `HeadTopLocalizationEngine` (`head_engine.py`).
- Delegates ground-contact sole localization to `FootLocalizationEngine` (`foot_engine.py`).
- Propagates all Phase 04 diagnostics (`below_knee_occluded`, `dual_foot_depth_mismatch`,
  `background_clutter_score`, `head_uncertainty_px`, `foot_uncertainty_px`, `invisible_landmarks`,
  `scenario_tags`) while preserving 100% backward compatibility with Phase 01–03 callers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from heightvision_core.head_foot.foot_engine import FootLocalizationEngine
from heightvision_core.head_foot.head_engine import HeadTopLocalizationEngine
from heightvision_core.schemas import (
    BBox,
    HeadFootLocalization,
    PoseAnalysisResult,
    SegmentationResult,
)


class HeadFootLocalizer:
    """Precision anatomical head-top and foot-sole localizer."""

    def __init__(self, kp_conf_thresh: float = 0.25) -> None:
        self.kp_conf_thresh = kp_conf_thresh
        self.head_engine = HeadTopLocalizationEngine(kp_conf_thresh=kp_conf_thresh)
        self.foot_engine = FootLocalizationEngine(kp_conf_thresh=kp_conf_thresh)

    def localize(
        self,
        image_bgr: np.ndarray,
        box: BBox,
        pose: PoseAnalysisResult,
        seg: Optional[SegmentationResult] = None,
        mask: Optional[np.ndarray] = None,
        foot_floor_depth_jump: Optional[float] = None,
        surface_slope_deg: Optional[float] = None,
        landmark_fusion_trace: Optional[Dict[str, Any]] = None,
        left_foot_depth: Optional[float] = None,
        right_foot_depth: Optional[float] = None,
        torso_depth: Optional[float] = None,
    ) -> HeadFootLocalization:
        kps = pose.keypoints
        warnings: List[str] = []

        # 1. Head Top (Crown vs Hair/Hat/Pose/Clutter/Occlusion) Localization
        head_res = self.head_engine.localize(image_bgr, box, kps, seg=seg, mask=mask)
        warnings.extend(head_res.warnings)

        # 2. Left/Right Foot Ground Contact, Below-Knee Occlusion, Footwear & Depth-Aware Analysis
        foot_res = self.foot_engine.localize(
            image_bgr,
            box,
            kps,
            seg=seg,
            mask=mask,
            pose=pose,
            foot_floor_depth_jump=foot_floor_depth_jump,
            surface_slope_deg=surface_slope_deg,
            left_foot_depth=left_foot_depth,
            right_foot_depth=right_foot_depth,
            torso_depth=torso_depth,
        )
        warnings.extend(foot_res.warnings)

        head_top = head_res.head_top_xy
        hair_top = head_res.hair_outer_top_xy
        foot_bottom = foot_res.foot_bottom_xy

        px_raw = 0.0
        px_crown_sole = 0.0
        if hair_top is not None and foot_bottom is not None:
            px_raw = float(max(0.0, foot_bottom[1] - hair_top[1]))
        if head_top is not None and foot_bottom is not None:
            px_crown_sole = float(
                np.hypot(foot_bottom[0] - head_top[0], max(0.0, foot_bottom[1] - head_top[1]))
            )
            dy = float(max(0.0, foot_bottom[1] - head_top[1]))
            dx = abs(foot_bottom[0] - head_top[0])
            if dy > 1.0 and (dx / dy) < 0.14:
                px_crown_sole = dy

        return HeadFootLocalization(
            head_top_xy=head_top,
            hair_outer_top_xy=hair_top,
            hair_offset_px=head_res.hair_offset_px,
            head_localization_method=head_res.method,
            head_quality_score=head_res.quality,
            hat_detected=head_res.hat_detected,
            hat_confidence=head_res.hat_confidence,
            left_foot_xy=foot_res.left_foot_xy,
            right_foot_xy=foot_res.right_foot_xy,
            foot_bottom_xy=foot_bottom,
            foot_localization_method=foot_res.method,
            foot_quality_score=foot_res.quality,
            shoes_detected=foot_res.shoes_detected,
            estimated_sole_thickness_cm=foot_res.sole_thickness_cm,
            stride_detected=bool(foot_res.stride_detected),
            weight_bearing_side=str(foot_res.weight_bearing_side),
            foot_vertical_asymmetry_px=float(foot_res.foot_vertical_asymmetry_px),
            cranial_scale_source=str(head_res.cranial_scale_source),
            foot_state=foot_res.foot_state,
            shoe_type=foot_res.shoe_type,
            foot_orientation_deg=foot_res.foot_orientation_deg,
            ground_contact_verifiable=bool(foot_res.ground_contact_verifiable),
            left_heel_xy=foot_res.left_heel_xy,
            right_heel_xy=foot_res.right_heel_xy,
            left_toe_xy=foot_res.left_toe_xy,
            right_toe_xy=foot_res.right_toe_xy,
            head_pose_class=head_res.head_pose_class,
            hair_category=head_res.hair_category,
            head_occluded=bool(head_res.head_occluded),
            head_failure_reason=head_res.failure_reason,
            foot_failure_reason=foot_res.failure_reason,
            landmark_fusion_trace=landmark_fusion_trace,
            below_knee_occluded=bool(foot_res.below_knee_occluded),
            dual_foot_depth_mismatch=bool(foot_res.dual_foot_depth_mismatch),
            background_clutter_score=float(max(head_res.background_clutter_score, foot_res.background_clutter_score)),
            head_uncertainty_px=float(head_res.head_uncertainty_px),
            foot_uncertainty_px=float(foot_res.foot_uncertainty_px),
            invisible_landmarks=list(dict.fromkeys(head_res.invisible_landmarks + foot_res.invisible_landmarks)),
            scenario_tags=list(dict.fromkeys(head_res.scenario_tags + foot_res.scenario_tags)),
            head_sharpness_score=head_res.head_sharpness_score,
            head_roll_deg=head_res.head_roll_deg,
            left_outsole_edge_xy=foot_res.left_outsole_edge_xy,
            right_outsole_edge_xy=foot_res.right_outsole_edge_xy,
            ground_shadow_detected=bool(foot_res.ground_shadow_detected),
            footwear_anatomical_note=foot_res.footwear_anatomical_note,
            allow_height_calculation=bool(head_res.allow_height_calculation and foot_res.allow_height_calculation),
            landmark_evidence={**head_res.landmark_evidence, **foot_res.landmark_evidence},
            pixel_height_raw=px_raw,
            pixel_height_crown_to_sole=px_crown_sole,
            manually_adjusted=False,
            auto_head_top_xy=head_top,
            auto_foot_bottom_xy=foot_bottom,
            warnings=warnings,
        )

    @staticmethod
    def apply_manual_adjustment(
        loc: HeadFootLocalization,
        head_top_xy: Optional[Tuple[float, float]] = None,
        left_foot_xy: Optional[Tuple[float, float]] = None,
        right_foot_xy: Optional[Tuple[float, float]] = None,
    ) -> HeadFootLocalization:
        """Apply user-corrected crown / foot positions while retaining auto baselines for comparison."""
        if loc.auto_head_top_xy is None:
            loc.auto_head_top_xy = loc.head_top_xy
        if loc.auto_foot_bottom_xy is None:
            loc.auto_foot_bottom_xy = loc.foot_bottom_xy

        if head_top_xy is not None:
            loc.head_top_xy = (float(head_top_xy[0]), float(head_top_xy[1]))
            loc.head_localization_method = "manual_user_corrected"
            loc.head_quality_score = max(loc.head_quality_score, 0.96)
            loc.head_failure_reason = None
            loc.head_occluded = False
            loc.head_uncertainty_px = 2.0
            loc.manually_adjusted = True

        if left_foot_xy is not None:
            loc.left_foot_xy = (float(left_foot_xy[0]), float(left_foot_xy[1]))
            loc.manually_adjusted = True
        if right_foot_xy is not None:
            loc.right_foot_xy = (float(right_foot_xy[0]), float(right_foot_xy[1]))
            loc.manually_adjusted = True

        if left_foot_xy is not None or right_foot_xy is not None:
            valid = [p for p in (loc.left_foot_xy, loc.right_foot_xy) if p is not None]
            if len(valid) == 2:
                loc.foot_bottom_xy = (0.5 * (valid[0][0] + valid[1][0]), 0.5 * (valid[0][1] + valid[1][1]))
            elif len(valid) == 1:
                loc.foot_bottom_xy = valid[0]
            loc.foot_localization_method = "manual_user_corrected"
            loc.foot_quality_score = max(loc.foot_quality_score, 0.96)
            loc.ground_contact_verifiable = True
            loc.below_knee_occluded = False
            loc.foot_failure_reason = None
            loc.foot_uncertainty_px = 2.0

        if loc.head_top_xy is not None and loc.foot_bottom_xy is not None:
            loc.pixel_height_crown_to_sole = float(max(0.0, loc.foot_bottom_xy[1] - loc.head_top_xy[1]))
        return loc


# Phase 02 / 03 / 04 canonical engine alias
HeadFootLocalizationEngine = HeadFootLocalizer
