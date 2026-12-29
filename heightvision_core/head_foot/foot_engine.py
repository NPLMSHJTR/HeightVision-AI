"""Phase 04 Scenario-Adaptive FootLocalizationEngine (WholeBody Heel/Toe + SAM2 Mask + 14-Scenario Guard).

Implements Phase 03 Section 3.2 & Phase 04 Section 3.3 requirements:
- Fuses RTMPose WholeBody foot keypoints (left/right heel, big_toe, small_toe),
  COCO ankles, YOLO person bbox, SAM2/YOLO instance mask contours, and optional per-foot depth.
- Explicitly handles all lower-body difficult scenarios:
  1. together_standing / apart_standing
  2. mid_stride (single-foot stride, planted weight-bearing lock)
  3. single_foot_lifted (strictly locks to planted foot, never averages)
  4. below_knee_occluded (NEW Phase 04 OI-06 fix: femur-vs-shin biomechanical truncation check &
     wide flat mask cutoff -> marks ground_contact_verifiable=False, NEVER hallucinates high confidence!)
  5. foot_occluded (missing landmarks -> explicit invisible_landmarks, low confidence)
  6. trouser_covering_ankle (single-leg flare compensation without cross-leg merge)
  7. bottom_border_cropped / side_border_cropped (4-edge crop guard)
  8. elevated_step_or_slope (explicit scenario_tags `on_elevated_step` vs `on_slope`)
  9. dual_foot_depth_mismatch (NEW Phase 04: compares left vs right foot depth; never averages
     feet at different depths!)
  10. footwear categories: barefoot | sneaker_flat | platform_thick_sole | high_heel | unknown
      (NEW Phase 04 OI-04 fix: adds under-arch hollow gap check + stricter profile arch slope so
      frontal-oblique flat shoes are not misclassified as high heels, while thick platform soles
      are explicitly separated!)
  11. complex_background_foot (NEW Phase 04: local gradient clutter around sole boundary inflates
      foot_uncertainty_px honestly).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.schemas import BBox, Keypoint2D, PoseAnalysisResult, SegmentationResult


VALID_FOOT_STATES = {
    "together_standing",
    "apart_standing",
    "mid_stride",
    "single_foot_lifted",
    "foot_occluded",
    "below_knee_occluded",
    "trouser_covering_ankle",
    "bottom_border_cropped",
    "elevated_step_or_slope",
    "unknown",
}


@dataclass
class FootLocalizationResult:
    left_foot_xy: Optional[Tuple[float, float]] = None
    right_foot_xy: Optional[Tuple[float, float]] = None
    foot_bottom_xy: Optional[Tuple[float, float]] = None
    left_heel_xy: Optional[Tuple[float, float]] = None
    right_heel_xy: Optional[Tuple[float, float]] = None
    left_toe_xy: Optional[Tuple[float, float]] = None
    right_toe_xy: Optional[Tuple[float, float]] = None
    method: str = "unknown"
    quality: float = 0.0
    foot_state: str = "unknown"
    shoe_type: str = "unknown"  # barefoot | sneaker_flat | platform_thick_sole | high_heel | unknown
    shoes_detected: Optional[bool] = None
    sole_thickness_cm: float = 0.0
    foot_orientation_deg: Optional[float] = None
    stride_detected: bool = False
    weight_bearing_side: str = "unknown"  # both | left | right | unknown
    foot_vertical_asymmetry_px: float = 0.0
    ground_contact_verifiable: bool = True
    failure_reason: Optional[str] = None
    # Phase 04 scenario-adaptive diagnostics
    below_knee_occluded: bool = False
    dual_foot_depth_mismatch: bool = False
    background_clutter_score: float = 0.0
    foot_uncertainty_px: float = 4.0
    invisible_landmarks: List[str] = field(default_factory=list)
    scenario_tags: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    # Phase 05 outsole vs ground contact separation, shadow guard & per-landmark evidence contract
    left_outsole_edge_xy: Optional[Tuple[float, float]] = None
    right_outsole_edge_xy: Optional[Tuple[float, float]] = None
    ground_shadow_detected: bool = False
    footwear_anatomical_note: Optional[str] = None
    allow_height_calculation: bool = True
    landmark_evidence: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "left_foot_xy": self.left_foot_xy,
            "right_foot_xy": self.right_foot_xy,
            "foot_bottom_xy": self.foot_bottom_xy,
            "left_heel_xy": self.left_heel_xy,
            "right_heel_xy": self.right_heel_xy,
            "left_toe_xy": self.left_toe_xy,
            "right_toe_xy": self.right_toe_xy,
            "left_outsole_edge_xy": self.left_outsole_edge_xy,
            "right_outsole_edge_xy": self.right_outsole_edge_xy,
            "method": self.method,
            "quality": self.quality,
            "foot_state": self.foot_state,
            "shoe_type": self.shoe_type,
            "shoes_detected": self.shoes_detected,
            "sole_thickness_cm": self.sole_thickness_cm,
            "foot_orientation_deg": self.foot_orientation_deg,
            "stride_detected": self.stride_detected,
            "weight_bearing_side": self.weight_bearing_side,
            "foot_vertical_asymmetry_px": self.foot_vertical_asymmetry_px,
            "ground_contact_verifiable": self.ground_contact_verifiable,
            "failure_reason": self.failure_reason,
            "below_knee_occluded": bool(self.below_knee_occluded),
            "dual_foot_depth_mismatch": bool(self.dual_foot_depth_mismatch),
            "background_clutter_score": round(float(self.background_clutter_score), 4),
            "foot_uncertainty_px": round(float(self.foot_uncertainty_px), 2),
            "invisible_landmarks": list(self.invisible_landmarks),
            "scenario_tags": list(self.scenario_tags),
            "warnings": list(self.warnings),
            "ground_shadow_detected": bool(self.ground_shadow_detected),
            "footwear_anatomical_note": self.footwear_anatomical_note,
            "allow_height_calculation": bool(self.allow_height_calculation),
            "landmark_evidence": dict(self.landmark_evidence),
        }


class FootLocalizationEngine:
    """Phase 04 scenario-adaptive biomechanical & WholeBody foot ground-contact localization engine."""

    def __init__(self, kp_conf_thresh: float = 0.25) -> None:
        self.kp_conf_thresh = kp_conf_thresh

    def localize(
        self,
        image_bgr: np.ndarray,
        box: BBox,
        keypoints: Dict[str, Keypoint2D],
        seg: Optional[SegmentationResult] = None,
        mask: Optional[np.ndarray] = None,
        pose: Optional[PoseAnalysisResult] = None,
        foot_floor_depth_jump: Optional[float] = None,
        surface_slope_deg: Optional[float] = None,
        left_foot_depth: Optional[float] = None,
        right_foot_depth: Optional[float] = None,
        torso_depth: Optional[float] = None,
    ) -> FootLocalizationResult:
        h_img, w_img = image_bgr.shape[:2]
        warnings: List[str] = []
        scenario_tags: List[str] = []
        invisible_landmarks: List[str] = []
        person_h = max(box.height, 40.0)

        touches_bottom = bool(seg.touches_bottom_border) if seg else (box.y2 >= h_img - 4.0)
        touches_side = bool(seg.touches_side_border) if seg else (box.x1 <= 3.0 or box.x2 >= w_img - 4.0)
        if touches_bottom:
            scenario_tags.append("bottom_border_cropped")
            warnings.append("人物脚部贴近或被画面下边缘裁切，无法准确定位地面接触点。")
        if touches_side:
            scenario_tags.append("side_border_cropped")

        # Per-side thigh lengths (hip -> knee), tibia lengths (knee -> ankle), and knee flexion angles
        side_thighs: Dict[str, float] = {}
        side_tibias: Dict[str, float] = {}
        side_knee_angles: Dict[str, float] = {}
        visible_knee_ys: List[float] = []
        for side in ("left", "right"):
            hp = keypoints.get(f"{side}_hip")
            kn = keypoints.get(f"{side}_knee")
            an = keypoints.get(f"{side}_ankle")
            if kn and kn.confidence >= self.kp_conf_thresh:
                visible_knee_ys.append(float(kn.y))
            if hp and kn and min(hp.confidence, kn.confidence) >= self.kp_conf_thresh:
                th = float(kn.y - hp.y)
                if th > 10.0:
                    side_thighs[side] = th
            if kn and an and min(kn.confidence, an.confidence) >= self.kp_conf_thresh:
                tl = float(math.hypot(an.x - kn.x, an.y - kn.y))
                if tl > 8.0:
                    side_tibias[side] = tl
            if hp and kn and an and min(hp.confidence, kn.confidence, an.confidence) >= self.kp_conf_thresh:
                v1 = np.array([hp.x - kn.x, hp.y - kn.y], dtype=np.float64)
                v2 = np.array([an.x - kn.x, an.y - kn.y], dtype=np.float64)
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if n1 > 1e-5 and n2 > 1e-5:
                    cos_v = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                    side_knee_angles[side] = float(math.degrees(math.acos(cos_v)))

        tibia_px = float(max(side_tibias.values())) if side_tibias else float(0.245 * person_h)
        expected_ankle_to_sole_px = float(np.clip(0.185 * tibia_px, 4.0, 0.085 * person_h))

        foot_pts: Dict[str, Optional[Tuple[float, float]]] = {"left": None, "right": None}
        heel_pts: Dict[str, Optional[Tuple[float, float]]] = {"left": None, "right": None}
        toe_pts: Dict[str, Optional[Tuple[float, float]]] = {"left": None, "right": None}
        outsole_pts: Dict[str, Optional[Tuple[float, float]]] = {"left": None, "right": None}
        ankle_pts: Dict[str, Optional[Tuple[float, float]]] = {"left": None, "right": None}
        ground_shadow_detected = False
        side_orientations: Dict[str, float] = {}
        side_heel_raise_px: Dict[str, float] = {}
        ankle_drops: List[float] = []
        methods_used: List[str] = []
        trouser_cuff_flags: List[bool] = []
        any_ankle_visible = False
        any_wb_foot_visible = False

        for side in ("left", "right"):
            ankle = keypoints.get(f"{side}_ankle")
            knee = keypoints.get(f"{side}_knee")
            heel = keypoints.get(f"{side}_heel")
            big_toe = keypoints.get(f"{side}_big_toe")
            small_toe = keypoints.get(f"{side}_small_toe")

            if ankle is not None and ankle.confidence >= self.kp_conf_thresh:
                any_ankle_visible = True
                ankle_pts[side] = (float(ankle.x), float(ankle.y))
            else:
                invisible_landmarks.append(f"{side}_ankle")

            local_tibia = side_tibias.get(side, tibia_px)
            local_expected_drop = float(np.clip(0.185 * local_tibia, 4.0, 0.085 * person_h))

            if heel is not None and heel.confidence >= 0.30:
                heel_pts[side] = (float(heel.x), float(heel.y))
                any_wb_foot_visible = True
            else:
                invisible_landmarks.append(f"{side}_heel")

            if big_toe is not None and big_toe.confidence >= 0.30:
                toe_pts[side] = (float(big_toe.x), float(big_toe.y))
                any_wb_foot_visible = True
            elif small_toe is not None and small_toe.confidence >= 0.30:
                toe_pts[side] = (float(small_toe.x), float(small_toe.y))
                any_wb_foot_visible = True
            else:
                invisible_landmarks.append(f"{side}_toe")

            if heel_pts[side] is not None and toe_pts[side] is not None:
                dx_ft = toe_pts[side][0] - heel_pts[side][0]
                dy_ft = toe_pts[side][1] - heel_pts[side][1]
                if math.hypot(dx_ft, dy_ft) > 2.0:
                    side_orientations[side] = float(math.degrees(math.atan2(dy_ft, dx_ft)))
                    side_heel_raise_px[side] = float(dy_ft)

            # Priority 1: WholeBody heel + toe landmarks
            wb_pts = [p for p in (heel, big_toe, small_toe) if p is not None and p.confidence >= 0.30]
            wb_contact: Optional[Tuple[float, float]] = None
            if wb_pts:
                y_lowest = max(p.y for p in wb_pts)
                grounded_wb = [p for p in wb_pts if (y_lowest - p.y) <= max(4.0, 0.025 * local_tibia)]
                fx_wb = float(np.mean([p.x for p in grounded_wb]))
                fy_wb = float(max(p.y for p in grounded_wb))
                wb_contact = (fx_wb, fy_wb)

            # Search anchor for connected sole contour (single-leg trouser cuff check)
            anchor_xy: Optional[Tuple[float, float]] = None
            ankle_occluded_by_trouser = False
            if ankle is not None and ankle.confidence >= self.kp_conf_thresh:
                anchor_xy = (float(ankle.x), float(ankle.y))
                if mask is not None and mask.sum() > 20 and ankle.confidence < 0.78:
                    ay_i = int(np.clip(round(ankle.y), 0, h_img - 1))
                    ax_i = int(np.clip(round(ankle.x), 0, w_img - 1))
                    row = mask[ay_i, :] > 0
                    if row[ax_i]:
                        lx = ax_i
                        while lx > 0 and row[lx - 1]:
                            lx -= 1
                        rx = ax_i
                        while rx < w_img - 1 and row[rx + 1]:
                            rx += 1
                        if float(rx - lx) > 0.48 * local_tibia:
                            ankle_occluded_by_trouser = True
            elif knee is not None and knee.confidence >= 0.35 and wb_contact is not None:
                ankle_occluded_by_trouser = True
                anchor_xy = (float(0.35 * knee.x + 0.65 * wb_contact[0]), float(wb_contact[1] - local_expected_drop))

            if ankle_occluded_by_trouser:
                trouser_cuff_flags.append(True)

            # Priority 2: Connected sole contour strictly below anchor
            mask_contact: Optional[Tuple[float, float]] = None
            if anchor_xy is not None and mask is not None and mask.sum() > 20:
                roi_half_w = max(14.0, 0.45 * local_tibia)
                x_lo = max(0, int(round(anchor_xy[0] - roi_half_w)))
                x_hi = min(w_img, int(round(anchor_xy[0] + roi_half_w)))
                y_lo = max(0, int(round(anchor_xy[1])))
                y_hi = min(h_img, int(round(anchor_xy[1] + max(local_expected_drop * 2.35, 18.0))))
                if y_hi > y_lo + 2 and x_hi > x_lo + 2:
                    foot_roi = (mask[y_lo:y_hi, x_lo:x_hi] > 0).astype(np.uint8)
                    n_cc, cc_labels = cv2.connectedComponents(foot_roi, connectivity=8)
                    if n_cc > 2:
                        ax_rel = int(np.clip(round(anchor_xy[0] - x_lo), 0, foot_roi.shape[1] - 1))
                        best_lbl, best_dist = 0, 1e9
                        for lbl in range(1, n_cc):
                            cys, cxs = np.where(cc_labels == lbl)
                            if len(cys) < 6:
                                continue
                            d_min = float(np.min(np.hypot(cxs - ax_rel, cys)))
                            if d_min < best_dist:
                                best_dist = d_min
                                best_lbl = lbl
                        if best_lbl > 0:
                            foot_roi = (cc_labels == best_lbl).astype(np.uint8)
                    ys, xs = np.where(foot_roi > 0)
                    if len(ys) > 8:
                        bot_y_rel = float(np.percentile(ys, 99.2))
                        bot_xs = xs[ys >= bot_y_rel - 2.0]
                        fx = float(x_lo + np.median(bot_xs)) if len(bot_xs) > 0 else float(anchor_xy[0])
                        fy = float(y_lo + bot_y_rel)
                        mask_contact = (fx, fy)
                        outsole_pts[side] = mask_contact

            # Fuse WholeBody landmarks + SAM2/YOLO outsole contour
            if wb_contact is not None and mask_contact is not None:
                if mask_contact[1] - wb_contact[1] > max(12.0, 0.85 * local_expected_drop):
                    fy = float(min(h_img - 1.0, wb_contact[1] + 0.30 * local_expected_drop))
                    foot_pts[side] = (float(wb_contact[0]), fy)
                    ground_shadow_detected = True
                    methods_used.append("wholebody_foot_shadow_guard")
                    warnings.append(f"{side} 足底掩码低于 WholeBody 骨骼足点过多，已以 WholeBody+鞋底厚护栏防阴影漂移。")
                elif mask_contact[1] >= wb_contact[1]:
                    fy = float(mask_contact[1])
                    fx = float(0.50 * wb_contact[0] + 0.50 * mask_contact[0])
                    foot_pts[side] = (fx, fy)
                    methods_used.append("wholebody_mask_sole_fusion")
                else:
                    fy = float(wb_contact[1])
                    fx = float(0.55 * wb_contact[0] + 0.45 * mask_contact[0])
                    foot_pts[side] = (fx, fy)
                    methods_used.append("wholebody_mask_sole_fusion")
                if ankle is not None and ankle.confidence >= self.kp_conf_thresh:
                    ankle_drops.append(max(0.0, foot_pts[side][1] - ankle.y))
            elif mask_contact is not None and ankle is not None and ankle.confidence >= self.kp_conf_thresh:
                drop = mask_contact[1] - ankle.y
                if drop > 2.3 * local_expected_drop:
                    fy = float(ankle.y + 1.35 * local_expected_drop)
                    foot_pts[side] = (mask_contact[0], fy)
                    ground_shadow_detected = True
                    methods_used.append("mask_sole_clamped_shadow")
                    warnings.append(f"{side} 脚底区域疑似阴影粘连，已结合小腿比例限幅修正。")
                elif drop < 0.35 * local_expected_drop:
                    fy = float(min(h_img - 1.0, ankle.y + local_expected_drop))
                    foot_pts[side] = (float(ankle.x), fy)
                    methods_used.append("ankle_to_sole_anatomical_extrapolation")
                else:
                    foot_pts[side] = mask_contact
                    methods_used.append("mask_sole_ground_contact")
                ankle_drops.append(max(0.0, foot_pts[side][1] - ankle.y))
            elif wb_contact is not None:
                foot_pts[side] = wb_contact
                methods_used.append("wholebody_foot_keypoints")
                if ankle is not None and ankle.confidence >= self.kp_conf_thresh:
                    ankle_drops.append(max(0.0, wb_contact[1] - ankle.y))
            elif ankle is not None and ankle.confidence >= self.kp_conf_thresh:
                fy = float(min(h_img - 1.0, ankle.y + local_expected_drop))
                foot_pts[side] = (float(ankle.x), fy)
                methods_used.append("ankle_to_sole_anatomical_extrapolation")
                ankle_drops.append(local_expected_drop)

        # Select weight-bearing ground-contact point and classify foot state
        left_f, right_f = foot_pts["left"], foot_pts["right"]
        stride_detected = False
        weight_bearing_side = "unknown"
        foot_asym_px = 0.0
        foot_state = "unknown"
        ground_contact_verifiable = True
        failure_reason: Optional[str] = None
        foot_bottom: Optional[Tuple[float, float]] = None
        below_knee_occluded = False
        dual_foot_depth_mismatch = False
        foot_unc_px = 4.0

        # Phase 04 Check A: Dual-foot depth inconsistency (NEVER average feet at different depths!)
        if (
            left_f is not None
            and right_f is not None
            and left_foot_depth is not None
            and right_foot_depth is not None
            and left_foot_depth > 1e-4
            and right_foot_depth > 1e-4
        ):
            rel_depth_diff = abs(left_foot_depth - right_foot_depth) / max(0.5 * (left_foot_depth + right_foot_depth), 1e-4)
            if rel_depth_diff >= 0.08:
                dual_foot_depth_mismatch = True
                scenario_tags.append("dual_foot_depth_mismatch")
                warnings.append(
                    f"检测到左右脚深度显著不一致（相对差 {rel_depth_diff*100:.1f}%），禁止平均双脚位置，已锁定与躯干/地面最匹配的承重足。"
                )

        if left_f is None and right_f is None:
            if touches_bottom:
                foot_state = "bottom_border_cropped"
                ground_contact_verifiable = False
                failure_reason = "foot_bottom_border_cropped"
                method = "failed"
                quality = 0.0
                foot_unc_px = 40.0
                invisible_landmarks.append("ground_contact")
                warnings.append("脚底被画面下边缘裁切，拒绝作为有效接地点。")
            elif mask is not None and mask.sum() > 30:
                ys, xs = np.where(mask > 0)
                bot_y = float(np.percentile(ys, 99.2))
                bot_xs = xs[ys >= bot_y - 3.0]
                cx = float(np.median(bot_xs)) if len(bot_xs) > 0 else box.center[0]
                foot_bottom = (cx, bot_y)
                method = "mask_bottom_contour_no_ankle"
                # Distinguish below-knee occlusion (knees visible, feet/ankles hidden!) vs general foot occlusion
                if visible_knee_ys:
                    below_knee_occluded = True
                    foot_state = "below_knee_occluded"
                    failure_reason = "below_knee_occlusion_ground_contact_invisible"
                    scenario_tags.append("below_knee_occluded")
                    quality = 0.22
                    foot_unc_px = 35.0
                    warnings.append("膝盖可见但双踝与足部关键点完全被遮挡（膝下遮挡），禁止靠固定人体比例伪造高置信度脚底！")
                else:
                    foot_state = "foot_occluded"
                    failure_reason = "foot_occluded_no_landmarks"
                    scenario_tags.append("foot_occluded")
                    quality = 0.25
                    foot_unc_px = 32.0
                    warnings.append("未检测到踝部或足部关键点，无法验证真实地面接触点，仅输出低可信轮廓底边。")
                ground_contact_verifiable = False
                invisible_landmarks.append("ground_contact")
            else:
                foot_bottom = None
                method = "failed"
                foot_state = "below_knee_occluded" if visible_knee_ys else "foot_occluded"
                below_knee_occluded = bool(visible_knee_ys)
                ground_contact_verifiable = False
                failure_reason = "below_knee_occlusion_ground_contact_invisible" if below_knee_occluded else "foot_occluded_no_ground_contact"
                scenario_tags.append(foot_state)
                quality = 0.0
                foot_unc_px = 45.0
                invisible_landmarks.append("ground_contact")
                warnings.append("脚底定位失败：脚部被严重遮挡或缺失。")
        else:
            valid_sides = [(s, p) for s, p in (("left", left_f), ("right", right_f)) if p is not None]
            if len(valid_sides) == 2:
                (_, pt_l), (_, pt_r) = valid_sides[0], valid_sides[1]
                lower_side, lower_pt = ("left", pt_l) if pt_l[1] >= pt_r[1] else ("right", pt_r)
                upper_side = "right" if lower_side == "left" else "left"
                y_max = max(pt_l[1], pt_r[1])
                y_min = min(pt_l[1], pt_r[1])
                dx_feet = abs(pt_l[0] - pt_r[0])
                foot_asym_px = float(y_max - y_min)
                asym_ratio = foot_asym_px / person_h
                stance_width_ratio = dx_feet / person_h

                upper_knee_bent = side_knee_angles.get(upper_side, 180.0) < 152.0
                both_knees_straight = (
                    side_knee_angles.get("left", 180.0) >= 158.0
                    and side_knee_angles.get("right", 180.0) >= 158.0
                )
                both_flat_wholebody_feet = (
                    heel_pts["left"] is not None
                    and toe_pts["left"] is not None
                    and heel_pts["right"] is not None
                    and toe_pts["right"] is not None
                    and abs(heel_pts["left"][1] - toe_pts["left"][1]) <= 4.0
                    and abs(heel_pts["right"][1] - toe_pts["right"][1]) <= 4.0
                )

                if (foot_floor_depth_jump is not None and abs(foot_floor_depth_jump) >= 0.14) or (
                    surface_slope_deg is not None and abs(surface_slope_deg) > 6.0
                ):
                    foot_state = "elevated_step_or_slope"
                    weight_bearing_side = lower_side
                    foot_bottom = (float(lower_pt[0]), float(y_max))
                    ground_contact_verifiable = False
                    failure_reason = "standing_on_elevated_step_or_slope"
                    if surface_slope_deg is not None and abs(surface_slope_deg) > 6.0:
                        scenario_tags.append("on_slope")
                    else:
                        scenario_tags.append("on_elevated_step")
                    warnings.append("检测到足底位于台阶、高台或显著斜坡上，地面接触高度与基准地平面不一致。")
                elif asym_ratio >= 0.14 and both_knees_straight and both_flat_wholebody_feet and stance_width_ratio < 0.25:
                    foot_state = "elevated_step_or_slope"
                    weight_bearing_side = lower_side
                    foot_bottom = (float(lower_pt[0]), float(y_max))
                    ground_contact_verifiable = False
                    failure_reason = "bilateral_step_elevation_mismatch"
                    scenario_tags.append("on_elevated_step")
                    warnings.append(
                        f"双直立平放足底高度差异常 ({foot_asym_px:.1f}px)，疑似站立于台阶或斜坡，无法可靠验证共面接地。"
                    )
                elif dual_foot_depth_mismatch:
                    # Pick the foot closest in depth to torso_depth (or lower planted foot)
                    if torso_depth is not None and left_foot_depth is not None and right_foot_depth is not None:
                        chosen_side = "left" if abs(left_foot_depth - torso_depth) <= abs(right_foot_depth - torso_depth) else "right"
                        chosen_pt = pt_l if chosen_side == "left" else pt_r
                    else:
                        chosen_side, chosen_pt = lower_side, lower_pt
                    foot_state = "mid_stride"
                    stride_detected = True
                    weight_bearing_side = chosen_side
                    foot_bottom = (float(chosen_pt[0]), float(chosen_pt[1]))
                    foot_unc_px = max(foot_unc_px, 11.0)
                elif asym_ratio >= 0.055 or (asym_ratio >= 0.042 and upper_knee_bent):
                    foot_state = "single_foot_lifted"
                    stride_detected = True
                    weight_bearing_side = lower_side
                    foot_bottom = (float(lower_pt[0]), float(y_max))
                    scenario_tags.append("single_foot_lifted")
                    warnings.append(
                        f"检测到单脚抬起（双足高度差 {foot_asym_px:.1f}px），已严格锁定 {lower_side} 侧承重着地足，禁止平均双足。"
                    )
                elif asym_ratio >= 0.030 or stance_width_ratio >= 0.26:
                    foot_state = "mid_stride"
                    stride_detected = True
                    weight_bearing_side = lower_side
                    fx = float(0.75 * lower_pt[0] + 0.25 * (0.5 * (pt_l[0] + pt_r[0])))
                    fy = float(y_max)
                    foot_bottom = (fx, fy)
                    scenario_tags.append("mid_stride")
                    warnings.append(
                        f"检测到迈步姿态（高度差 {foot_asym_px:.1f}px，跨距 {dx_feet:.1f}px），已锁定 {lower_side} 侧承重着地足。"
                    )
                else:
                    foot_state = "apart_standing" if stance_width_ratio > 0.14 else "together_standing"
                    weight_bearing_side = "both"
                    fx = 0.5 * (pt_l[0] + pt_r[0])
                    fy = 0.5 * (y_max + y_min) if asym_ratio < 0.020 else (0.85 * y_max + 0.15 * y_min)
                    foot_bottom = (float(fx), float(fy))
                    scenario_tags.append(foot_state)
            else:
                weight_bearing_side, foot_bottom = valid_sides[0]
                foot_state = "foot_occluded"
                scenario_tags.append("single_foot_occluded")
                warnings.append("仅检测到单侧有效足部，另一侧可能被遮挡或出画。")

            # Phase 04 Check B: Below-knee biomechanical truncation & foreground occlusion guard (OI-06 fix!)
            # Standing human anatomy invariant: (sole_y - knee_y) / (knee_y - hip_y) is ~1.08-1.28;
            # when a foreground obstacle hides the shins/ankles/feet below knees, the mask & hallucinated
            # ankles terminate abnormally close to the knees (< 0.72 * thigh_px) while knees remain straight!
            if (
                not touches_bottom
                and foot_bottom is not None
                and side_thighs
                and visible_knee_ys
                and (pose is None or pose.posture not in ("sitting", "crouching"))
            ):
                mean_thigh = float(np.mean(list(side_thighs.values())))
                mean_knee_y = float(np.mean(visible_knee_ys))
                knees_upright = (not side_knee_angles) or (min(side_knee_angles.values()) >= 142.0)
                observed_knee_to_sole = float(foot_bottom[1] - mean_knee_y)

                # Also check if mask terminates abruptly in a wide flat horizontal occlusion cut below knees
                flat_occluder_cut = False
                if mask is not None and mask.sum() > 50 and mean_thigh > 15.0:
                    ys_m, xs_m = np.where(mask > 0)
                    if len(ys_m) > 20:
                        bot_y_m = int(np.percentile(ys_m, 99.0))
                        band_xs = xs_m[ys_m >= bot_y_m - 2]
                        torso_mid_y = int(np.clip(round(box.y1 + 0.35 * person_h), 0, h_img - 1))
                        torso_xs = np.where(mask[torso_mid_y, :] > 0)[0]
                        if len(band_xs) > 4 and len(torso_xs) > 4:
                            bot_span = float(band_xs.max() - band_xs.min())
                            torso_span = float(torso_xs.max() - torso_xs.min())
                            if bot_span >= 0.78 * max(torso_span, 10.0) and (bot_y_m - mean_knee_y) < 0.90 * mean_thigh:
                                flat_occluder_cut = True

                ankles_weak = all(
                    (keypoints.get(f"{s}_ankle") is None or keypoints[f"{s}_ankle"].confidence < 0.55)
                    for s in ("left", "right")
                )
                severe_shin_truncation = knees_upright and mean_thigh >= 22.0 and observed_knee_to_sole < 0.72 * mean_thigh
                moderate_shin_truncation_weak = (
                    knees_upright
                    and mean_thigh >= 22.0
                    and observed_knee_to_sole < 0.84 * mean_thigh
                    and (flat_occluder_cut or (ankles_weak and not any_wb_foot_visible))
                )
                if severe_shin_truncation or moderate_shin_truncation_weak:
                    below_knee_occluded = True
                    foot_state = "below_knee_occluded"
                    ground_contact_verifiable = False
                    failure_reason = "below_knee_occlusion_ground_contact_invisible"
                    scenario_tags.append("below_knee_occluded")
                    invisible_landmarks.append("ground_contact")
                    foot_unc_px = max(foot_unc_px, 32.0)
                    warnings.append(
                        f"检测到膝下遮挡/小腿掩码截断（膝-足比={observed_knee_to_sole / max(mean_thigh, 1.0):.2f} < 0.72），"
                        "真实脚底不可见，禁止用固定人体比例伪造高置信接地点！"
                    )

            # Override state if cropped at bottom border or wide trouser hides ankle
            if touches_bottom or (foot_bottom is not None and foot_bottom[1] >= h_img - 3.0):
                foot_state = "bottom_border_cropped"
                ground_contact_verifiable = False
                failure_reason = "foot_bottom_border_cropped"
                invisible_landmarks.append("ground_contact")
            elif trouser_cuff_flags and foot_state in ("together_standing", "apart_standing", "unknown"):
                foot_state = "trouser_covering_ankle"
                scenario_tags.append("trouser_covering_ankle")
                warnings.append("检测到裤脚遮挡脚踝区域，已结合足部轮廓与 WholeBody 特征补偿定位。")

            method = methods_used[0] if methods_used else "ankle_to_sole_anatomical_extrapolation"
            if stride_detected or foot_state == "single_foot_lifted":
                method = f"{method}_weight_bearing_lock"

            high_precision_methods = {
                "wholebody_mask_sole_fusion",
                "wholebody_foot_shadow_guard",
                "mask_sole_ground_contact",
            }
            base_q = 0.93 if any(m in high_precision_methods for m in methods_used) else (
                0.80 if "wholebody_foot_keypoints" in methods_used else 0.65
            )
            if below_knee_occluded:
                base_q = min(base_q, 0.24)
            elif len(valid_sides) == 1:
                base_q -= 0.14
                foot_unc_px = max(foot_unc_px, 10.0)
            elif foot_state in ("mid_stride", "single_foot_lifted"):
                base_q -= 0.06
                foot_unc_px = max(foot_unc_px, 7.5)
            elif foot_state == "trouser_covering_ankle":
                base_q -= 0.08
                foot_unc_px = max(foot_unc_px, 9.0)
            elif foot_state == "elevated_step_or_slope":
                base_q *= 0.35
                foot_unc_px = max(foot_unc_px, 24.0)
            if dual_foot_depth_mismatch:
                base_q -= 0.12
            if touches_bottom:
                base_q *= 0.25
                foot_unc_px = max(foot_unc_px, 38.0)
            quality = float(np.clip(base_q, 0.0, 1.0))

        # Phase 04 Check C: Complex background clutter around sole contour
        bg_clutter = self._compute_boundary_clutter(image_bgr, foot_bottom, int(max(12, 0.25 * tibia_px)))
        if bg_clutter >= 0.55:
            scenario_tags.append("complex_background_foot")
            foot_unc_px += 3.5 * bg_clutter
            quality = float(np.clip(quality - 0.05 * bg_clutter, 0.0, 1.0))

        # Phase 04 Footwear & sole thickness analysis (barefoot | sneaker_flat | platform_thick_sole | high_heel | unknown)
        shoes_detected: Optional[bool] = None
        shoe_type = "unknown"
        sole_thickness_cm = 0.0

        planted_side = weight_bearing_side if weight_bearing_side in ("left", "right") else (
            "left" if "left" in side_orientations else ("right" if "right" in side_orientations else "both")
        )
        foot_orientation_deg: Optional[float] = None
        if planted_side in side_orientations:
            foot_orientation_deg = side_orientations[planted_side]
        elif side_orientations:
            foot_orientation_deg = float(np.mean(list(side_orientations.values())))

        # OI-04 Fix: Stricter profile high-heel geometry + mask under-arch hollow gap check!
        # Prevents frontal-oblique flat shoes from falsely triggering high_heel, and separates platform_thick_sole.
        side_high_heel_evidence = False
        max_arch_hollow = 0.0
        for s_chk in (("left", "right") if planted_side == "both" else (planted_side,)):
            h_pt, t_pt = heel_pts.get(s_chk), toe_pts.get(s_chk)
            if h_pt is not None and t_pt is not None and tibia_px > 10.0:
                dx_abs = abs(t_pt[0] - h_pt[0])
                dy_down = t_pt[1] - h_pt[1]
                arch_hollow = self._measure_under_arch_hollow(mask, h_pt, t_pt, foot_bottom)
                max_arch_hollow = max(max_arch_hollow, arch_hollow)
                # Genuine profile high heel: clear horizontal span (>= 0.20*tibia) + steep pitch (>= 0.42)
                # corroborated by EITHER an under-arch mask gap (>= 0.15) OR extreme heel lift (>= 0.12*tibia).
                if dx_abs >= 0.20 * tibia_px and (dy_down / dx_abs) >= 0.42:
                    if (arch_hollow >= 0.15 and dy_down >= 0.08 * tibia_px) or (dy_down >= 0.12 * tibia_px):
                        side_high_heel_evidence = True

        # Phase 05 OI-04B Fix: Raise platform_thick_sole threshold from 0.255 -> 0.295 so ordinary
        # sneakers viewed under mild downward camera pitch (apparent ratio 0.255-0.290) stay sneaker_flat.
        if ankle_drops and tibia_px > 10.0 and not below_knee_occluded:
            mean_drop = float(np.mean(ankle_drops))
            drop_ratio = mean_drop / tibia_px
            if side_high_heel_evidence and drop_ratio >= 0.28:
                shoes_detected = True
                shoe_type = "high_heel"
                sole_thickness_cm = float(round(np.clip((drop_ratio - 0.175) * 45.0, 4.5, 9.5), 1))
                scenario_tags.append("footwear_high_heel")
                warnings.append(f"检测到高跟鞋姿态（估算跟高约 {sole_thickness_cm:.1f}cm），可能显著抬高实测身高。")
            elif (not side_high_heel_evidence) and drop_ratio >= 0.295 and max_arch_hollow < 0.15:
                shoes_detected = True
                shoe_type = "platform_thick_sole"
                sole_thickness_cm = float(round(np.clip((drop_ratio - 0.185) * 40.0, 3.5, 6.5), 1))
                scenario_tags.append("footwear_platform_thick_sole")
                warnings.append(f"检测到厚底鞋/松糕鞋（连续平底、估算鞋底厚约 {sole_thickness_cm:.1f}cm），实测身高偏高。")
            elif drop_ratio >= 0.215:
                shoes_detected = True
                shoe_type = "sneaker_flat"
                sole_thickness_cm = float(round(np.clip((drop_ratio - 0.175) * 36.0, 1.5, 3.5), 1))
                scenario_tags.append("footwear_sneaker_flat")
            elif drop_ratio <= 0.195 and mask is not None and foot_bottom is not None:
                non_skin = self._check_shoe_color_non_skin(image_bgr, foot_bottom, int(max(4, expected_ankle_to_sole_px)))
                shoes_detected = non_skin
                shoe_type = "sneaker_flat" if non_skin else "barefoot"
                sole_thickness_cm = 2.0 if non_skin else 0.0
                scenario_tags.append("footwear_sneaker_flat" if non_skin else "footwear_barefoot")
            else:
                shoes_detected = True
                shoe_type = "sneaker_flat"
                sole_thickness_cm = 2.2
                scenario_tags.append("footwear_sneaker_flat")

        # Phase 05 ground-shadow luminance check below sole
        if foot_bottom is not None and not ground_shadow_detected:
            if self._check_ground_shadow_bleed(image_bgr, foot_bottom, int(max(8, 0.18 * tibia_px))):
                ground_shadow_detected = True
                scenario_tags.append("ground_shadow_near_sole")
                foot_unc_px += 2.5

        footwear_anatomical_note: Optional[str] = None
        if shoes_detected and sole_thickness_cm > 0.0:
            footwear_anatomical_note = (
                f"检测到鞋类 ({shoe_type}，估算鞋底厚度 {sole_thickness_cm:.1f}cm)："
                "图像端到端测量包含鞋底厚度，不能将鞋底厚度直接等同于赤脚人体解剖学身高。"
            )

        final_foot_unc = float(np.clip(foot_unc_px, 2.0, 60.0))
        allow_foot_calc = bool(
            foot_bottom is not None
            and ground_contact_verifiable
            and (not below_knee_occluded)
            and (not touches_bottom)
            and quality >= 0.35
        )
        foot_evidence_sources: List[str] = []
        if any_wb_foot_visible:
            foot_evidence_sources.append("rtmpose_wholebody_133_foot")
        if any_ankle_visible:
            foot_evidence_sources.append("coco_ankle_keypoints")
        if mask is not None and mask.sum() > 20:
            foot_evidence_sources.append("instance_segmentation_sole_contour")
        if not foot_evidence_sources:
            foot_evidence_sources.append("bbox_or_none")

        foot_anomalies: List[str] = []
        if failure_reason:
            foot_anomalies.append(failure_reason)
        if below_knee_occluded:
            foot_anomalies.append("below_knee_occluded")
        if dual_foot_depth_mismatch:
            foot_anomalies.append("dual_foot_depth_mismatch")
        if ground_shadow_detected:
            foot_anomalies.append("ground_shadow_bleed")

        def _pack_pt(
            pt: Optional[Tuple[float, float]],
            conf: float,
            err_px: float,
            srcs: List[str],
            occ: str,
            allow_calc: bool,
        ) -> Dict[str, Any]:
            return {
                "coordinates": [round(float(pt[0]), 2), round(float(pt[1]), 2)] if pt is not None else None,
                "confidence": round(float(np.clip(conf, 0.0, 1.0)), 4),
                "error_estimate_px": round(float(err_px), 2),
                "evidence_sources": list(srcs),
                "occlusion_state": occ,
                "anomaly_flags": list(foot_anomalies) if not allow_calc else [],
                "allow_height_calculation": bool(allow_calc),
            }

        gc_occ = (
            "cropped_out_of_frame" if touches_bottom else (
                "occluded" if (below_knee_occluded or foot_state == "foot_occluded") else (
                    "visible" if (foot_bottom is not None and ground_contact_verifiable) else "uncertain"
                )
            )
        )
        landmark_evidence: Dict[str, Dict[str, Any]] = {
            "ground_contact": _pack_pt(foot_bottom, quality, final_foot_unc, foot_evidence_sources, gc_occ, allow_foot_calc),
            "left_heel": _pack_pt(heel_pts["left"], 0.85 if heel_pts["left"] else 0.0, final_foot_unc, ["rtmpose_wholebody_133_foot"] if heel_pts["left"] else [], "visible" if heel_pts["left"] else "occluded", bool(heel_pts["left"] and allow_foot_calc)),
            "right_heel": _pack_pt(heel_pts["right"], 0.85 if heel_pts["right"] else 0.0, final_foot_unc, ["rtmpose_wholebody_133_foot"] if heel_pts["right"] else [], "visible" if heel_pts["right"] else "occluded", bool(heel_pts["right"] and allow_foot_calc)),
            "left_toe": _pack_pt(toe_pts["left"], 0.85 if toe_pts["left"] else 0.0, final_foot_unc, ["rtmpose_wholebody_133_foot"] if toe_pts["left"] else [], "visible" if toe_pts["left"] else "occluded", bool(toe_pts["left"] and allow_foot_calc)),
            "right_toe": _pack_pt(toe_pts["right"], 0.85 if toe_pts["right"] else 0.0, final_foot_unc, ["rtmpose_wholebody_133_foot"] if toe_pts["right"] else [], "visible" if toe_pts["right"] else "occluded", bool(toe_pts["right"] and allow_foot_calc)),
            "left_outsole_edge": _pack_pt(outsole_pts["left"], quality if outsole_pts["left"] else 0.0, final_foot_unc, ["instance_segmentation_sole_contour"] if outsole_pts["left"] else [], "visible" if outsole_pts["left"] else "occluded", bool(outsole_pts["left"] and allow_foot_calc)),
            "right_outsole_edge": _pack_pt(outsole_pts["right"], quality if outsole_pts["right"] else 0.0, final_foot_unc, ["instance_segmentation_sole_contour"] if outsole_pts["right"] else [], "visible" if outsole_pts["right"] else "occluded", bool(outsole_pts["right"] and allow_foot_calc)),
            # Ankles are anatomical joints ONLY — NEVER allowed directly as foot-bottom ground contact!
            "left_ankle": _pack_pt(ankle_pts["left"], 0.80 if ankle_pts["left"] else 0.0, final_foot_unc, ["coco_ankle_keypoints"] if ankle_pts["left"] else [], "visible" if ankle_pts["left"] else "occluded", False),
            "right_ankle": _pack_pt(ankle_pts["right"], 0.80 if ankle_pts["right"] else 0.0, final_foot_unc, ["coco_ankle_keypoints"] if ankle_pts["right"] else [], "visible" if ankle_pts["right"] else "occluded", False),
        }

        return FootLocalizationResult(
            left_foot_xy=left_f,
            right_foot_xy=right_f,
            foot_bottom_xy=foot_bottom,
            left_heel_xy=heel_pts["left"],
            right_heel_xy=heel_pts["right"],
            left_toe_xy=toe_pts["left"],
            right_toe_xy=toe_pts["right"],
            method=method,
            quality=quality,
            foot_state=foot_state,
            shoe_type=shoe_type,
            shoes_detected=shoes_detected,
            sole_thickness_cm=sole_thickness_cm,
            foot_orientation_deg=foot_orientation_deg,
            stride_detected=stride_detected,
            weight_bearing_side=weight_bearing_side,
            foot_vertical_asymmetry_px=foot_asym_px,
            ground_contact_verifiable=ground_contact_verifiable,
            failure_reason=failure_reason,
            below_knee_occluded=below_knee_occluded,
            dual_foot_depth_mismatch=dual_foot_depth_mismatch,
            background_clutter_score=bg_clutter,
            foot_uncertainty_px=final_foot_unc,
            invisible_landmarks=list(dict.fromkeys(invisible_landmarks)),
            scenario_tags=list(dict.fromkeys(scenario_tags)),
            warnings=warnings,
            left_outsole_edge_xy=outsole_pts["left"],
            right_outsole_edge_xy=outsole_pts["right"],
            ground_shadow_detected=ground_shadow_detected,
            footwear_anatomical_note=footwear_anatomical_note,
            allow_height_calculation=allow_foot_calc,
            landmark_evidence=landmark_evidence,
        )

    @staticmethod
    def _check_ground_shadow_bleed(
        image_bgr: np.ndarray,
        foot_pt: Tuple[float, float],
        radius: int,
    ) -> bool:
        """Detect strong dark cast floor shadow immediately below sole contact line."""
        h, w = image_bgr.shape[:2]
        cx, cy = int(round(foot_pt[0])), int(round(foot_pt[1]))
        x1, x2 = max(0, cx - radius), min(w, cx + radius)
        y_below1, y_below2 = min(h - 1, cy + 1), min(h, cy + max(6, radius // 2))
        y_floor1, y_floor2 = min(h - 1, cy + max(8, radius)), min(h, cy + max(14, int(1.6 * radius)))
        if x2 <= x1 + 4 or y_below2 <= y_below1 + 2 or y_floor2 <= y_floor1 + 2:
            return False
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        below_luma = float(gray[y_below1:y_below2, x1:x2].mean())
        far_floor_luma = float(gray[y_floor1:y_floor2, x1:x2].mean())
        return bool(far_floor_luma > 80.0 and (far_floor_luma - below_luma) > 45.0 and below_luma < 65.0)

    @staticmethod
    def _measure_under_arch_hollow(
        mask: Optional[np.ndarray],
        heel_pt: Tuple[float, float],
        toe_pt: Tuple[float, float],
        foot_bottom: Optional[Tuple[float, float]],
    ) -> float:
        """Measure empty-background fraction beneath the midfoot arch between heel and toe."""
        if mask is None or mask.sum() < 30:
            return 0.0
        h, w = mask.shape[:2]
        x_lo = int(np.clip(min(heel_pt[0], toe_pt[0]) + 0.25 * abs(toe_pt[0] - heel_pt[0]), 0, w - 1))
        x_hi = int(np.clip(max(heel_pt[0], toe_pt[0]) - 0.25 * abs(toe_pt[0] - heel_pt[0]), 0, w - 1))
        y_top = int(np.clip(min(heel_pt[1], toe_pt[1]), 0, h - 1))
        y_bot = int(np.clip(foot_bottom[1] if foot_bottom else max(heel_pt[1], toe_pt[1]), 0, h - 1))
        if x_hi <= x_lo + 2 or y_bot <= y_top + 2:
            return 0.0
        patch = mask[y_top:y_bot, x_lo:x_hi] > 0
        if patch.size == 0:
            return 0.0
        return float(1.0 - patch.mean())

    @staticmethod
    def _compute_boundary_clutter(
        image_bgr: np.ndarray,
        center_pt: Optional[Tuple[float, float]],
        radius: int,
    ) -> float:
        """Estimate background edge clutter around foot boundary (0=clean, 1=heavy texture clutter)."""
        if center_pt is None:
            return 0.0
        h, w = image_bgr.shape[:2]
        x1 = max(0, int(center_pt[0]) - radius)
        x2 = min(w, int(center_pt[0]) + radius)
        y1 = max(0, int(center_pt[1]) - radius // 2)
        y2 = min(h, int(center_pt[1]) + radius)
        if x2 <= x1 + 6 or y2 <= y1 + 6:
            return 0.0
        gray = cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        # Normalize high-frequency edge density cleanly into [0, 1]
        return float(np.clip((float(np.mean(mag > 45.0)) - 0.10) / 0.45, 0.0, 1.0))

    @staticmethod
    def _check_shoe_color_non_skin(
        image_bgr: np.ndarray,
        foot_pt: Tuple[float, float],
        radius: int,
    ) -> bool:
        h, w = image_bgr.shape[:2]
        x1 = max(0, int(foot_pt[0]) - radius)
        x2 = min(w, int(foot_pt[0]) + radius)
        y1 = max(0, int(foot_pt[1]) - radius)
        y2 = min(h, int(foot_pt[1]))
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            return True
        patch = image_bgr[y1:y2, x1:x2]
        ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
        return bool(float(skin_mask.mean()) < 0.35)
