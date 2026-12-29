"""Phase 03 Dedicated FootLocalizationEngine (WholeBody Heel/Toe + SAM2 Mask Ground Contact).

Implements Section 3.2 requirements:
- Fuses RTMPose WholeBody foot keypoints (left/right heel, big_toe, small_toe),
  COCO ankles, YOLO person bbox, and SAM2/YOLO instance mask contours.
- Explicitly classifies 9 foot states:
  1. together_standing
  2. apart_standing
  3. mid_stride
  4. single_foot_lifted
  5. foot_occluded
  6. trouser_covering_ankle
  7. bottom_border_cropped
  8. elevated_step_or_slope
  9. unknown
- Distinguishes footwear categories: barefoot, sneaker_flat, high_heel, unknown.
- Computes foot orientation (heel -> big_toe vector) when WholeBody landmarks exist.
- STRICT PHYSICAL RULE: Never naively average left/right toes or ankles when one foot
  is lifted, striding, or occluded. Select the verified weight-bearing grounded foot;
  if ground contact cannot be verified, set ground_contact_verifiable=False and
  emit an explicit foot_failure_reason so Mode A downgrades or rejects safely.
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
    shoe_type: str = "unknown"
    shoes_detected: Optional[bool] = None
    sole_thickness_cm: float = 0.0
    foot_orientation_deg: Optional[float] = None
    stride_detected: bool = False
    weight_bearing_side: str = "unknown"  # both | left | right | unknown
    foot_vertical_asymmetry_px: float = 0.0
    ground_contact_verifiable: bool = True
    failure_reason: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "left_foot_xy": self.left_foot_xy,
            "right_foot_xy": self.right_foot_xy,
            "foot_bottom_xy": self.foot_bottom_xy,
            "left_heel_xy": self.left_heel_xy,
            "right_heel_xy": self.right_heel_xy,
            "left_toe_xy": self.left_toe_xy,
            "right_toe_xy": self.right_toe_xy,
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
            "warnings": list(self.warnings),
        }


class FootLocalizationEngine:
    """Biomechanical & WholeBody-aware foot ground-contact localization engine."""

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
    ) -> FootLocalizationResult:
        h_img, w_img = image_bgr.shape[:2]
        warnings: List[str] = []
        person_h = max(box.height, 40.0)

        touches_bottom = bool(seg.touches_bottom_border) if seg else (box.y2 >= h_img - 4.0)
        if touches_bottom:
            warnings.append("人物脚部贴近或被画面下边缘裁切，无法准确定位地面接触点。")

        # Per-side tibia lengths and knee flexion angles
        side_tibias: Dict[str, float] = {}
        side_knee_angles: Dict[str, float] = {}
        for side in ("left", "right"):
            hp = keypoints.get(f"{side}_hip")
            kn = keypoints.get(f"{side}_knee")
            an = keypoints.get(f"{side}_ankle")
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
        side_orientations: Dict[str, float] = {}
        side_heel_raise_px: Dict[str, float] = {}
        ankle_drops: List[float] = []
        methods_used: List[str] = []
        trouser_cuff_flags: List[bool] = []
        any_ankle_visible = False

        for side in ("left", "right"):
            ankle = keypoints.get(f"{side}_ankle")
            knee = keypoints.get(f"{side}_knee")
            heel = keypoints.get(f"{side}_heel")
            big_toe = keypoints.get(f"{side}_big_toe")
            small_toe = keypoints.get(f"{side}_small_toe")

            if ankle is not None and ankle.confidence >= self.kp_conf_thresh:
                any_ankle_visible = True

            local_tibia = side_tibias.get(side, tibia_px)
            local_expected_drop = float(np.clip(0.185 * local_tibia, 4.0, 0.085 * person_h))

            if heel is not None and heel.confidence >= 0.30:
                heel_pts[side] = (float(heel.x), float(heel.y))
            if big_toe is not None and big_toe.confidence >= 0.30:
                toe_pts[side] = (float(big_toe.x), float(big_toe.y))
            elif small_toe is not None and small_toe.confidence >= 0.30:
                toe_pts[side] = (float(small_toe.x), float(small_toe.y))

            if heel_pts[side] is not None and toe_pts[side] is not None:
                dx_ft = toe_pts[side][0] - heel_pts[side][0]
                dy_ft = toe_pts[side][1] - heel_pts[side][1]
                if math.hypot(dx_ft, dy_ft) > 2.0:
                    side_orientations[side] = float(math.degrees(math.atan2(dy_ft, dx_ft)))
                    # Positive means toe is lower in image (heel raised above toe -> tiptoe / high heel)
                    side_heel_raise_px[side] = float(dy_ft)

            # Priority 1: WholeBody heel + toe landmarks (NEVER naively average ankle with toe)
            wb_pts = [p for p in (heel, big_toe, small_toe) if p is not None and p.confidence >= 0.30]
            wb_contact: Optional[Tuple[float, float]] = None
            if wb_pts:
                # Ground contact is the lowest ground-bearing foot landmark (max y),
                # with x stabilized between heel and toe when both are grounded within 6 px.
                y_lowest = max(p.y for p in wb_pts)
                grounded_wb = [p for p in wb_pts if (y_lowest - p.y) <= max(4.0, 0.025 * local_tibia)]
                fx_wb = float(np.mean([p.x for p in grounded_wb]))
                fy_wb = float(max(p.y for p in grounded_wb))
                wb_contact = (fx_wb, fy_wb)

            # Determine search anchor for connected sole contour (ankle, or projected from knee if trouser hides ankle)
            anchor_xy: Optional[Tuple[float, float]] = None
            ankle_occluded_by_trouser = False
            if ankle is not None and ankle.confidence >= self.kp_conf_thresh:
                anchor_xy = (float(ankle.x), float(ankle.y))
                # Check if wide trouser cuff flares around THIS leg only (contiguous pixel run containing ankle.x)
                # NEVER span across both legs!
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
                        single_leg_cuff_w = float(rx - lx)
                        if single_leg_cuff_w > 0.48 * local_tibia:
                            ankle_occluded_by_trouser = True
            elif knee is not None and knee.confidence >= 0.35 and wb_contact is not None:
                # Ankle low-confidence/occluded by trousers while knee and WholeBody foot are visible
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

            # Fuse WholeBody foot landmarks + SAM2/YOLO mask sole boundary
            # Physical fact: WholeBody heel/toe keypoints sit at the internal skeletal foot joints
            # (typically 6-14 px ABOVE the outer rubber outsole), whereas connected mask_contact
            # tracks the true ground-contact outsole. NEVER drag mask_contact UP by 45% into the shoe!
            if wb_contact is not None and mask_contact is not None:
                # Reject shadow bleed in mask_contact when mask drops far below WholeBody skeletal foot
                if mask_contact[1] - wb_contact[1] > max(12.0, 0.85 * local_expected_drop):
                    fy = float(min(h_img - 1.0, wb_contact[1] + 0.30 * local_expected_drop))
                    foot_pts[side] = (float(wb_contact[0]), fy)
                    methods_used.append("wholebody_foot_shadow_guard")
                    warnings.append(f"{side} 足底掩码低于 WholeBody 骨骼足点过多，已以 WholeBody+鞋底厚护栏防阴影漂移。")
                elif mask_contact[1] >= wb_contact[1]:
                    # Normal grounded shoe/barefoot: mask_contact[1] is the outer sole touching ground,
                    # stabilized horizontally with WholeBody skeletal foot x.
                    fy = float(mask_contact[1])
                    fx = float(0.50 * wb_contact[0] + 0.50 * mask_contact[0])
                    foot_pts[side] = (fx, fy)
                    methods_used.append("wholebody_mask_sole_fusion")
                else:
                    # Mask under-segmented the very bottom of the foot: trust lower WholeBody landmark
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

        if left_f is None and right_f is None:
            if touches_bottom:
                foot_state = "bottom_border_cropped"
                ground_contact_verifiable = False
                failure_reason = "foot_bottom_border_cropped"
                method = "failed"
                quality = 0.0
                warnings.append("脚底被画面下边缘裁切，拒绝作为有效接地点。")
            elif mask is not None and mask.sum() > 30:
                ys, xs = np.where(mask > 0)
                bot_y = float(np.percentile(ys, 99.2))
                bot_xs = xs[ys >= bot_y - 3.0]
                cx = float(np.median(bot_xs)) if len(bot_xs) > 0 else box.center[0]
                foot_bottom = (cx, bot_y)
                method = "mask_bottom_contour_no_ankle"
                foot_state = "foot_occluded"
                ground_contact_verifiable = False
                failure_reason = "foot_occluded_no_landmarks"
                quality = 0.35
                warnings.append("未检测到踝部或足部关键点，无法验证真实地面接触点，仅输出低可信轮廓底边。")
            else:
                foot_bottom = None
                method = "failed"
                foot_state = "foot_occluded"
                ground_contact_verifiable = False
                failure_reason = "foot_occluded_no_ground_contact"
                quality = 0.0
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

                # Check step / slope / lifted foot / stride / apart / together
                if (foot_floor_depth_jump is not None and abs(foot_floor_depth_jump) >= 0.14) or (
                    surface_slope_deg is not None and abs(surface_slope_deg) > 6.0
                ):
                    foot_state = "elevated_step_or_slope"
                    weight_bearing_side = lower_side
                    foot_bottom = (float(lower_pt[0]), float(y_max))
                    ground_contact_verifiable = False
                    failure_reason = "standing_on_elevated_step_or_slope"
                    warnings.append("检测到足底位于台阶、高台或显著斜坡上，地面接触高度与基准地平面不一致。")
                elif asym_ratio >= 0.14 and both_knees_straight and both_flat_wholebody_feet and stance_width_ratio < 0.25:
                    # Two straight legs with flat horizontal WholeBody soles resting at drastically different levels
                    foot_state = "elevated_step_or_slope"
                    weight_bearing_side = lower_side
                    foot_bottom = (float(lower_pt[0]), float(y_max))
                    ground_contact_verifiable = False
                    failure_reason = "bilateral_step_elevation_mismatch"
                    warnings.append(
                        f"双直立平放足底高度差异常 ({foot_asym_px:.1f}px)，疑似站立于台阶或斜坡，无法可靠验证共面接地。"
                    )
                elif asym_ratio >= 0.055 or (asym_ratio >= 0.042 and upper_knee_bent):
                    # Single foot clearly lifted off ground -> lock strictly to lower planted weight-bearing foot!
                    foot_state = "single_foot_lifted"
                    stride_detected = True
                    weight_bearing_side = lower_side
                    foot_bottom = (float(lower_pt[0]), float(y_max))
                    warnings.append(
                        f"检测到单脚抬起（双足高度差 {foot_asym_px:.1f}px），已严格锁定 {lower_side} 侧承重着地足，禁止平均双足。"
                    )
                elif asym_ratio >= 0.030 or stance_width_ratio >= 0.26:
                    # Mid-stride -> strictly favor planted lower weight-bearing foot
                    foot_state = "mid_stride"
                    stride_detected = True
                    weight_bearing_side = lower_side
                    fx = float(0.75 * lower_pt[0] + 0.25 * (0.5 * (pt_l[0] + pt_r[0])))
                    fy = float(y_max)
                    foot_bottom = (fx, fy)
                    warnings.append(
                        f"检测到迈步姿态（高度差 {foot_asym_px:.1f}px，跨距 {dx_feet:.1f}px），已锁定 {lower_side} 侧承重着地足。"
                    )
                else:
                    # Bilateral level standing: distinguish together vs apart
                    foot_state = "apart_standing" if stance_width_ratio > 0.14 else "together_standing"
                    weight_bearing_side = "both"
                    fx = 0.5 * (pt_l[0] + pt_r[0])
                    fy = 0.5 * (y_max + y_min) if asym_ratio < 0.020 else (0.85 * y_max + 0.15 * y_min)
                    foot_bottom = (float(fx), float(fy))
            else:
                weight_bearing_side, foot_bottom = valid_sides[0]
                foot_state = "foot_occluded"
                warnings.append("仅检测到单侧有效足部，另一侧可能被遮挡或出画。")

            # Override state if cropped at bottom border or wide trouser hides ankle
            if touches_bottom or (foot_bottom is not None and foot_bottom[1] >= h_img - 3.0):
                foot_state = "bottom_border_cropped"
                ground_contact_verifiable = False
                failure_reason = "foot_bottom_border_cropped"
            elif trouser_cuff_flags and foot_state in ("together_standing", "apart_standing", "unknown"):
                foot_state = "trouser_covering_ankle"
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
            if len(valid_sides) == 1:
                base_q -= 0.14
            elif foot_state in ("mid_stride", "single_foot_lifted"):
                base_q -= 0.06
            elif foot_state == "trouser_covering_ankle":
                base_q -= 0.08
            elif foot_state == "elevated_step_or_slope":
                base_q *= 0.35
            if touches_bottom:
                base_q *= 0.25
            quality = float(np.clip(base_q, 0.0, 1.0))

        # Footwear & sole thickness analysis (barefoot | sneaker_flat | high_heel | unknown)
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

        planted_heel_raise = side_heel_raise_px.get(planted_side, 0.0) if planted_side in side_heel_raise_px else (
            max(side_heel_raise_px.values()) if side_heel_raise_px else 0.0
        )

        # Check side/oblique profile foot arch slope for genuine high-heel detection.
        # In a FRONTAL view, flat toes pointing toward the camera naturally have toe.y > heel.y
        # due to 3D perspective; ONLY classify high_heel when horizontal foot span confirms side/oblique view!
        side_high_heel_evidence = False
        for s_chk in (("left", "right") if planted_side == "both" else (planted_side,)):
            h_pt, t_pt = heel_pts.get(s_chk), toe_pts.get(s_chk)
            if h_pt is not None and t_pt is not None and tibia_px > 10.0:
                dx_abs = abs(t_pt[0] - h_pt[0])
                dy_down = t_pt[1] - h_pt[1]
                # Side/oblique foot profile has clear horizontal heel-to-toe length (>= 0.14 * tibia)
                if dx_abs >= 0.14 * tibia_px and (dy_down / dx_abs) >= 0.35 and dy_down >= 0.075 * tibia_px:
                    side_high_heel_evidence = True

        if ankle_drops and tibia_px > 10.0:
            mean_drop = float(np.mean(ankle_drops))
            drop_ratio = mean_drop / tibia_px
            if side_high_heel_evidence and drop_ratio >= 0.27:
                shoes_detected = True
                shoe_type = "high_heel"
                sole_thickness_cm = float(round(np.clip((drop_ratio - 0.175) * 45.0, 4.5, 9.5), 1))
                warnings.append(f"检测到疑似高跟鞋/坡跟鞋姿态（估算跟高约 {sole_thickness_cm:.1f}cm），可能显著抬高实测身高。")
            elif drop_ratio >= 0.225:
                shoes_detected = True
                shoe_type = "sneaker_flat"
                sole_thickness_cm = float(round(np.clip((drop_ratio - 0.175) * 40.0, 1.5, 4.5), 1))
            elif drop_ratio <= 0.195 and mask is not None and foot_bottom is not None:
                non_skin = self._check_shoe_color_non_skin(image_bgr, foot_bottom, int(max(4, expected_ankle_to_sole_px)))
                shoes_detected = non_skin
                shoe_type = "sneaker_flat" if non_skin else "barefoot"
                sole_thickness_cm = 2.0 if non_skin else 0.0
            else:
                shoes_detected = True
                shoe_type = "sneaker_flat"
                sole_thickness_cm = 2.2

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
            warnings=warnings,
        )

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
