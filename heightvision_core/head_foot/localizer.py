"""Independent Head-Top (Skull Crown) and Foot-Bottom (Ground Contact) Localization Module.

Strict research rules implemented here:
1. NEVER treat nose, eyes, or ears directly as the head top (skull crown).
2. NEVER treat ankle keypoints directly as the foot bottom / ground contact point.
3. Separate hair / hat outer silhouette from true anatomical skull crown using
   segmentation contour curvature, forehead-to-apex color/width profile, and
   anthropometric cranial proportions.
4. Locate left and right soles independently below ankles using segmentation mask
   footprints (and wholebody heel/toe keypoints when available), estimate shoe presence
   and sole thickness, and preserve auto-vs-manual adjustments cleanly.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.schemas import (
    BBox,
    HeadFootLocalization,
    Keypoint2D,
    PoseAnalysisResult,
    SegmentationResult,
)


class HeadFootLocalizer:
    """Precision anatomical head-top and foot-sole localizer."""

    def __init__(self, kp_conf_thresh: float = 0.25) -> None:
        self.kp_conf_thresh = kp_conf_thresh

    def localize(
        self,
        image_bgr: np.ndarray,
        box: BBox,
        pose: PoseAnalysisResult,
        seg: Optional[SegmentationResult] = None,
        mask: Optional[np.ndarray] = None,
    ) -> HeadFootLocalization:
        h_img, w_img = image_bgr.shape[:2]
        kps = pose.keypoints
        warnings: List[str] = []

        # 1. Head Top (Crown vs Hair/Hat) Localization
        head_info = self._localize_head_crown(image_bgr, box, kps, seg, mask)
        warnings.extend(head_info["warnings"])

        # 2. Left/Right Foot Ground Contact & Shoe Analysis
        foot_info = self._localize_feet_ground_contact(image_bgr, box, kps, seg, mask)
        warnings.extend(foot_info["warnings"])

        head_top = head_info["head_top_xy"]
        hair_top = head_info["hair_outer_top_xy"]
        foot_bottom = foot_info["foot_bottom_xy"]

        px_raw = 0.0
        px_crown_sole = 0.0
        if hair_top is not None and foot_bottom is not None:
            px_raw = float(max(0.0, foot_bottom[1] - hair_top[1]))
        if head_top is not None and foot_bottom is not None:
            px_crown_sole = float(
                np.hypot(foot_bottom[0] - head_top[0], max(0.0, foot_bottom[1] - head_top[1]))
            )
            # For upright standing, use vertical projection if lateral shift is small (< 8 deg)
            dy = float(max(0.0, foot_bottom[1] - head_top[1]))
            dx = abs(foot_bottom[0] - head_top[0])
            if dy > 1.0 and (dx / dy) < 0.14:
                px_crown_sole = dy

        return HeadFootLocalization(
            head_top_xy=head_top,
            hair_outer_top_xy=hair_top,
            hair_offset_px=head_info["hair_offset_px"],
            head_localization_method=head_info["method"],
            head_quality_score=head_info["quality"],
            hat_detected=head_info["hat_detected"],
            hat_confidence=head_info["hat_confidence"],
            left_foot_xy=foot_info["left_foot_xy"],
            right_foot_xy=foot_info["right_foot_xy"],
            foot_bottom_xy=foot_bottom,
            foot_localization_method=foot_info["method"],
            foot_quality_score=foot_info["quality"],
            shoes_detected=foot_info["shoes_detected"],
            estimated_sole_thickness_cm=foot_info["sole_thickness_cm"],
            stride_detected=bool(foot_info["stride_detected"]),
            weight_bearing_side=str(foot_info["weight_bearing_side"]),
            foot_vertical_asymmetry_px=float(foot_info["foot_vertical_asymmetry_px"]),
            cranial_scale_source=str(head_info["cranial_scale_source"]),
            pixel_height_raw=px_raw,
            pixel_height_crown_to_sole=px_crown_sole,
            manually_adjusted=False,
            auto_head_top_xy=head_top,
            auto_foot_bottom_xy=foot_bottom,
            warnings=warnings,
        )

    def _localize_head_crown(
        self,
        image_bgr: np.ndarray,
        box: BBox,
        kps: Dict[str, Keypoint2D],
        seg: Optional[SegmentationResult],
        mask: Optional[np.ndarray],
    ) -> Dict[str, object]:
        h_img, w_img = image_bgr.shape[:2]
        warnings: List[str] = []

        # Collect valid facial & shoulder landmarks to establish cranial scale
        eyes = [kps[n] for n in ("left_eye", "right_eye") if n in kps and kps[n].confidence >= self.kp_conf_thresh]
        ears = [kps[n] for n in ("left_ear", "right_ear") if n in kps and kps[n].confidence >= self.kp_conf_thresh]
        nose = kps.get("nose") if ("nose" in kps and kps["nose"].confidence >= self.kp_conf_thresh) else None
        shoulders = [
            kps[n] for n in ("left_shoulder", "right_shoulder") if n in kps and kps[n].confidence >= self.kp_conf_thresh
        ]

        # Head center x and eye-line y
        head_x_samples = [p.x for p in eyes + ears] + ([nose.x] if nose else [])
        head_cx = float(np.mean(head_x_samples)) if head_x_samples else box.center[0]

        eye_y: Optional[float] = None
        if eyes:
            eye_y = float(np.mean([e.y for e in eyes]))
        elif ears:
            eye_y = float(np.mean([e.y for e in ears])) - 0.01 * box.height
        elif nose:
            eye_y = float(nose.y - 0.02 * box.height)

        # Phase 02.2: Yaw-Invariant Cranial Scale Estimation
        # Horizontal widths (ear_span, eye_span, shoulder_width) foreshorten by cos(yaw) in oblique/side views,
        # which previously underestimated cranial height and triggered false hat/hair deductions.
        # Prioritize yaw-invariant vertical anchors; only include horizontal spans when frontal face is verified.
        vertical_scales: List[float] = []
        horizontal_scales: List[float] = []
        if shoulders and eye_y is not None:
            sh_y = float(np.mean([s.y for s in shoulders]))
            if sh_y > eye_y + 5.0:
                # Distance from eye line to shoulder line is ~0.125 * stature; eye-to-crown is ~0.062 * stature
                vertical_scales.append(0.50 * (sh_y - eye_y))
        hips = [kps[n] for n in ("left_hip", "right_hip") if n in kps and kps[n].confidence >= self.kp_conf_thresh]
        if shoulders and hips:
            sh_y = float(np.mean([s.y for s in shoulders]))
            hip_y = float(np.mean([hp.y for hp in hips]))
            if hip_y > sh_y + 15.0:
                # Torso (shoulder->hip) ~ 0.30 * stature; eye-to-crown ~ 0.062 * stature -> ~0.207 * torso
                vertical_scales.append(0.207 * (hip_y - sh_y))

        # Check frontal symmetry before trusting horizontal spans
        is_frontal_head = False
        if len(eyes) == 2 and nose is not None:
            eye_span = float(np.hypot(eyes[0].x - eyes[1].x, eyes[0].y - eyes[1].y))
            eye_mid_x = 0.5 * (eyes[0].x + eyes[1].x)
            if eye_span > 5.0 and abs(nose.x - eye_mid_x) <= 0.25 * eye_span:
                is_frontal_head = True
        if is_frontal_head:
            if len(ears) == 2:
                ear_span = float(np.hypot(ears[0].x - ears[1].x, ears[0].y - ears[1].y))
                if ear_span > 6.0:
                    horizontal_scales.append(0.76 * ear_span)
            if len(eyes) == 2:
                eye_span = float(np.hypot(eyes[0].x - eyes[1].x, eyes[0].y - eyes[1].y))
                if eye_span > 5.0:
                    horizontal_scales.append(1.65 * eye_span)
            if len(shoulders) == 2:
                sh_w = float(np.hypot(shoulders[0].x - shoulders[1].x, shoulders[0].y - shoulders[1].y))
                if sh_w > 0.16 * max(box.height, 40.0):
                    horizontal_scales.append(0.30 * sh_w)

        if vertical_scales and horizontal_scales:
            # Blend yaw-invariant vertical anchor (primary) with frontal horizontal checks
            anatomical_eye_to_crown = float(0.70 * np.median(vertical_scales) + 0.30 * np.median(horizontal_scales))
            cranial_scale_source = "vertical_plus_frontal_horizontal"
        elif vertical_scales:
            anatomical_eye_to_crown = float(np.median(vertical_scales))
            cranial_scale_source = "yaw_invariant_vertical"
        elif horizontal_scales:
            anatomical_eye_to_crown = float(np.median(horizontal_scales))
            cranial_scale_source = "frontal_horizontal"
        else:
            anatomical_eye_to_crown = float(0.062 * max(box.height, 40.0))
            cranial_scale_source = "bbox_height_prior"

        # Clamp anatomical eye-to-crown within reasonable proportion of person height
        anatomical_eye_to_crown = float(
            np.clip(anatomical_eye_to_crown, 0.042 * max(box.height, 40.0), 0.115 * max(box.height, 40.0))
        )

        # Scan segmentation mask in a coronal strip centered on the head
        strip_half_w = max(8.0, anatomical_eye_to_crown * 1.15)
        mask_top_xy: Optional[Tuple[float, float]] = None
        hat_detected = False
        hat_conf = 0.0
        hair_offset_px = 0.0

        if mask is not None and mask.sum() > 20:
            x_lo = max(0, int(round(head_cx - strip_half_w)))
            x_hi = min(w_img, int(round(head_cx + strip_half_w)))
            y_lo = max(0, int(round(box.y1 - 0.04 * box.height)))
            y_hi = min(h_img, int(round(eye_y if eye_y is not None else box.y1 + 0.22 * box.height)))
            if y_hi > y_lo + 3 and x_hi > x_lo + 3:
                head_strip = mask[y_lo:y_hi, x_lo:x_hi]
                ys, xs = np.where(head_strip > 0)
                if len(ys) > 10:
                    # Phase 02.2: Contiguous dome apex extraction (replaces area-biased 1st percentile
                    # which sank 3-5 px downward into rounded skulls).
                    row_counts = (head_strip > 0).sum(axis=1)
                    max_head_row_w = int(row_counts.max()) if len(row_counts) > 0 else 0
                    min_dome_span = max(3, int(round(0.12 * max_head_row_w)))
                    dome_rows = np.where(row_counts >= min_dome_span)[0]
                    if len(dome_rows) > 0:
                        top_y_rel = float(dome_rows[0])
                        top_band_xs = xs[ys <= top_y_rel + 2.0]
                    else:
                        top_y_rel = float(np.min(ys))
                        top_band_xs = xs[ys <= top_y_rel + 2.0]
                    top_x = float(x_lo + np.median(top_band_xs)) if len(top_band_xs) > 0 else head_cx
                    top_y = float(y_lo + top_y_rel)
                    mask_top_xy = (top_x, top_y)

                    # Distinguish hair volume / hat from skull crown using horizontal width profile
                    span_h = max(4.0, (y_hi - top_y))
                    def _strip_width(frac: float) -> float:
                        ry = int(np.clip(round(top_y_rel + frac * span_h), 0, head_strip.shape[0] - 1))
                        row = head_strip[ry, :]
                        nz = np.where(row > 0)[0]
                        return float(nz[-1] - nz[0]) if len(nz) > 1 else 0.0

                    w_top15 = _strip_width(0.15)
                    w_mid45 = _strip_width(0.45)
                    w_low75 = _strip_width(0.75)

                    if eye_y is not None:
                        observed_eye_to_apex = max(0.0, eye_y - top_y)
                        excess_px = observed_eye_to_apex - anatomical_eye_to_crown

                        # Hat detection: tall boxy silhouette above eyes OR brim widening above forehead
                        boxy_top = (w_top15 > 0.78 * max(1.0, w_low75)) and (w_mid45 > 0.90 * max(1.0, w_low75))
                        brim_bulge = (w_mid45 > 1.28 * max(1.0, w_low75))
                        if observed_eye_to_apex > 1.42 * anatomical_eye_to_crown or (
                            observed_eye_to_apex > 1.26 * anatomical_eye_to_crown and (boxy_top or brim_bulge)
                        ):
                            hat_detected = True
                            hat_conf = float(np.clip(0.55 + 0.35 * (excess_px / max(1.0, anatomical_eye_to_crown)), 0.55, 0.92))
                            hair_offset_px = float(np.clip(excess_px * 0.80, 0.0, 0.50 * observed_eye_to_apex))
                            warnings.append(
                                f"检测到疑似帽子/蓬松头饰，已区分外轮廓与真实颅顶（补偿约 {hair_offset_px:.1f}px）。"
                            )
                        elif excess_px > 0.16 * anatomical_eye_to_crown:
                            # Regular thick hair volume above skull dome
                            hair_offset_px = float(np.clip(excess_px * 0.45, 0.0, 0.18 * anatomical_eye_to_crown))
                        else:
                            # Subtle natural hair thickness (~3% of eye-to-crown, ~0.5-1.0 cm)
                            hair_offset_px = float(np.clip(0.03 * observed_eye_to_apex, 0.0, 2.5))

        # Combine mask apex and anatomical skull estimate
        touches_top = bool(seg.touches_top_border) if seg else (box.y1 <= 3.0)
        if touches_top:
            warnings.append("人物头顶贴近或被画面上边缘裁切，无法准确定位头顶。")

        if mask_top_xy is not None and eye_y is not None:
            crown_y = min(eye_y - 0.55 * anatomical_eye_to_crown, mask_top_xy[1] + hair_offset_px)
            # Never push crown above the outer mask top
            crown_y = max(mask_top_xy[1], crown_y)
            head_top_xy = (mask_top_xy[0], float(crown_y))
            method = "mask_hat_compensated_crown" if hat_detected else "mask_crown_anatomical_fusion"
            quality = 0.90 if not hat_detected else 0.72
            if touches_top:
                quality *= 0.30
        elif mask_top_xy is not None:
            head_top_xy = (mask_top_xy[0], float(mask_top_xy[1] + hair_offset_px))
            method = "mask_apex_only"
            quality = 0.65 * (0.30 if touches_top else 1.0)
            warnings.append("面部关键点缺失，仅依靠分割轮廓顶点估计头顶，精度下降。")
        elif eye_y is not None:
            est_y = float(max(0.0, eye_y - anatomical_eye_to_crown))
            head_top_xy = (head_cx, est_y)
            mask_top_xy = head_top_xy
            method = "anatomical_skull_extrapolation"
            quality = 0.55 * (0.30 if touches_top else 1.0)
            warnings.append("头部区域分割掩码缺失，使用眼-耳-肩解剖比例反推颅顶，存在不确定性。")
        else:
            head_top_xy = None
            mask_top_xy = None
            method = "failed"
            quality = 0.0
            warnings.append("头顶定位失败：缺少头部关键点与分割掩码。")

        return {
            "head_top_xy": head_top_xy,
            "hair_outer_top_xy": mask_top_xy,
            "hair_offset_px": hair_offset_px,
            "method": method,
            "quality": float(np.clip(quality, 0.0, 1.0)),
            "hat_detected": hat_detected,
            "hat_confidence": hat_conf,
            "cranial_scale_source": cranial_scale_source,
            "warnings": warnings,
        }

    def _localize_feet_ground_contact(
        self,
        image_bgr: np.ndarray,
        box: BBox,
        kps: Dict[str, Keypoint2D],
        seg: Optional[SegmentationResult],
        mask: Optional[np.ndarray],
    ) -> Dict[str, object]:
        h_img, w_img = image_bgr.shape[:2]
        warnings: List[str] = []

        touches_bottom = bool(seg.touches_bottom_border) if seg else (box.y2 >= h_img - 4.0)
        if touches_bottom:
            warnings.append("人物脚部贴近或被画面下边缘裁切，无法准确定位地面接触点。")

        # Compute tibia (knee -> ankle) length per side; when mid-stride, use max/planted tibia
        # so a foreshortened lifted leg does not shrink ankle-to-sole scale.
        side_tibias: Dict[str, float] = {}
        for side in ("left", "right"):
            kn = kps.get(f"{side}_knee")
            an = kps.get(f"{side}_ankle")
            if kn and an and min(kn.confidence, an.confidence) >= self.kp_conf_thresh:
                tl = float(np.hypot(an.x - kn.x, an.y - kn.y))
                if tl > 8.0:
                    side_tibias[side] = tl

        tibia_px = float(max(side_tibias.values())) if side_tibias else float(0.245 * max(box.height, 40.0))
        # Barefoot medial malleolus (ankle) to floor is ~ 0.175 * tibia_length (~4.4% of stature)
        expected_ankle_to_sole_px = float(np.clip(0.185 * tibia_px, 4.0, 0.085 * max(box.height, 40.0)))

        foot_pts: Dict[str, Optional[Tuple[float, float]]] = {"left": None, "right": None}
        ankle_drops: List[float] = []
        methods_used: List[str] = []

        for side in ("left", "right"):
            ankle = kps.get(f"{side}_ankle")
            heel = kps.get(f"{side}_heel")
            big_toe = kps.get(f"{side}_big_toe")
            small_toe = kps.get(f"{side}_small_toe")
            local_tibia = side_tibias.get(side, tibia_px)
            local_expected_drop = float(np.clip(0.185 * local_tibia, 4.0, 0.085 * max(box.height, 40.0)))

            # Priority 1: Wholebody foot keypoints (RTMPose Wholebody) fused with mask bottom
            wb_pts = [p for p in (heel, big_toe, small_toe) if p is not None and p.confidence >= 0.30]
            wb_contact: Optional[Tuple[float, float]] = None
            if wb_pts:
                best_p = max(wb_pts, key=lambda p: p.y)
                wb_contact = (float(best_p.x), float(best_p.y))

            # Priority 2: Connected sole contour strictly BELOW ankle
            mask_contact: Optional[Tuple[float, float]] = None
            if ankle is not None and ankle.confidence >= self.kp_conf_thresh and mask is not None and mask.sum() > 20:
                roi_half_w = max(14.0, 0.45 * local_tibia)
                x_lo = max(0, int(round(ankle.x - roi_half_w)))
                x_hi = min(w_img, int(round(ankle.x + roi_half_w)))
                y_lo = max(0, int(round(ankle.y)))
                y_hi = min(h_img, int(round(ankle.y + max(local_expected_drop * 2.35, 18.0))))
                if y_hi > y_lo + 2 and x_hi > x_lo + 2:
                    foot_roi = (mask[y_lo:y_hi, x_lo:x_hi] > 0).astype(np.uint8)
                    # Isolate connected component closest to the ankle top-center to reject stray shadow blobs
                    n_cc, cc_labels = cv2.connectedComponents(foot_roi, connectivity=8)
                    if n_cc > 2:
                        ax_rel = int(np.clip(round(ankle.x - x_lo), 0, foot_roi.shape[1] - 1))
                        best_lbl, best_dist = 0, 1e9
                        for lbl in range(1, n_cc):
                            cys, cxs = np.where(cc_labels == lbl)
                            if len(cys) < 6:
                                continue
                            # Distance from component's top pixels to ankle (ax_rel, 0)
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
                        fx = float(x_lo + np.median(bot_xs)) if len(bot_xs) > 0 else float(ankle.x)
                        fy = float(y_lo + bot_y_rel)
                        mask_contact = (fx, fy)

            if wb_contact is not None and mask_contact is not None:
                # Fuse wholebody sole landmark with mask sole boundary (ground-side consensus)
                fy = float(0.45 * wb_contact[1] + 0.55 * mask_contact[1])
                fx = float(0.5 * wb_contact[0] + 0.5 * mask_contact[0])
                foot_pts[side] = (fx, fy)
                methods_used.append("wholebody_mask_sole_fusion")
                if ankle is not None:
                    ankle_drops.append(max(0.0, fy - ankle.y))
            elif mask_contact is not None and ankle is not None:
                drop = mask_contact[1] - ankle.y
                # Sanity check: ensure drop isn't huge background shadow bleed
                if drop > 2.3 * local_expected_drop:
                    fy = float(ankle.y + 1.35 * local_expected_drop)
                    foot_pts[side] = (mask_contact[0], fy)
                    methods_used.append("mask_sole_clamped_shadow")
                    warnings.append(f"{side} 脚底区域疑似阴影粘连，已结合小腿比例限幅修正。")
                elif drop < 0.35 * local_expected_drop:
                    # Mask clipped at ankle; extrapolate sole below ankle (NEVER leave at ankle!)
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
                if ankle is not None:
                    ankle_drops.append(max(0.0, wb_contact[1] - ankle.y))
            elif ankle is not None and ankle.confidence >= self.kp_conf_thresh:
                # NEVER use ankle directly — offset down by anatomical malleolus-to-sole distance
                fy = float(min(h_img - 1.0, ankle.y + local_expected_drop))
                foot_pts[side] = (float(ankle.x), fy)
                methods_used.append("ankle_to_sole_anatomical_extrapolation")
                ankle_drops.append(local_expected_drop)

        # Fallback if neither ankle was visible: inspect bottom band of mask if not cropped
        left_f, right_f = foot_pts["left"], foot_pts["right"]
        stride_detected = False
        weight_bearing_side = "unknown"
        foot_asym_px = 0.0

        if left_f is None and right_f is None:
            if mask is not None and mask.sum() > 30 and not touches_bottom:
                ys, xs = np.where(mask > 0)
                bot_y = float(np.percentile(ys, 99.2))
                bot_xs = xs[ys >= bot_y - 3.0]
                cx = float(np.median(bot_xs)) if len(bot_xs) > 0 else box.center[0]
                foot_bottom = (cx, bot_y)
                method = "mask_bottom_contour_no_ankle"
                quality = 0.45
                warnings.append("未检测到踝部关键点，仅凭轮廓底部估计脚底位置，可能存在遮挡误差。")
            else:
                foot_bottom = None
                method = "failed"
                quality = 0.0
                warnings.append("脚底定位失败：脚部被遮挡或被画面裁切。")
        else:
            valid_sides = [(s, p) for s, p in (("left", left_f), ("right", right_f)) if p is not None]
            # Phase 02.2 Biomechanical Stride & Weight-Bearing Foot Ground-Contact Selector
            if len(valid_sides) == 2:
                (_, pt_l), (_, pt_r) = valid_sides[0], valid_sides[1]
                lower_side, lower_pt = ("left", pt_l) if pt_l[1] >= pt_r[1] else ("right", pt_r)
                y_max = max(pt_l[1], pt_r[1])
                y_min = min(pt_l[1], pt_r[1])
                foot_asym_px = float(y_max - y_min)
                asym_ratio = foot_asym_px / max(box.height, 40.0)
                if asym_ratio < 0.025:
                    # Bilateral level standing
                    fx = 0.5 * (pt_l[0] + pt_r[0])
                    fy = 0.5 * (y_max + y_min)
                    weight_bearing_side = "both"
                elif asym_ratio < 0.050:
                    # Slight weight shift / perspective stagger -> favor lower planted foot
                    fx = 0.5 * (pt_l[0] + pt_r[0])
                    fy = 0.85 * y_max + 0.15 * y_min
                    weight_bearing_side = lower_side
                else:
                    # Clear mid-stride / one foot lifted off floor -> lock strictly to lower weight-bearing sole!
                    stride_detected = True
                    weight_bearing_side = lower_side
                    fx = float(0.70 * lower_pt[0] + 0.30 * (0.5 * (pt_l[0] + pt_r[0])))
                    fy = float(y_max)
                    warnings.append(
                        f"检测到迈步/单脚抬起姿态（双足高度差 {foot_asym_px:.1f}px），已锁定 {lower_side} 侧较低承重足底作为地面接触点。"
                    )
                foot_bottom = (float(fx), float(fy))
            else:
                weight_bearing_side, foot_bottom = valid_sides[0]

            method = methods_used[0] if methods_used else "ankle_to_sole_anatomical_extrapolation"
            if stride_detected:
                method = f"{method}_weight_bearing_stride_lock"
            base_q = 0.92 if "mask_sole_ground_contact" in methods_used or "wholebody_mask_sole_fusion" in methods_used else 0.65
            if len(valid_sides) == 1:
                base_q -= 0.12
                warnings.append("仅可靠定位到单侧脚底，双足平衡支撑信息不完整。")
            elif stride_detected:
                base_q -= 0.06
            if touches_bottom:
                base_q *= 0.25
            quality = float(np.clip(base_q, 0.0, 1.0))

        # Heuristic shoe detection via ankle-to-sole extension ratio + lower-foot color contrast
        shoes_detected: Optional[bool] = None
        sole_thickness_cm = 0.0
        if ankle_drops and tibia_px > 10.0:
            mean_drop = float(np.mean(ankle_drops))
            drop_ratio = mean_drop / tibia_px
            # Barefoot malleolus-to-floor ~ 0.175 * tibia; sneakers/shoes ~ 0.22-0.30 * tibia
            if drop_ratio >= 0.225:
                shoes_detected = True
                # Estimate sole height proportionally (typical 40cm tibia -> ~2.0-3.5cm sole)
                excess_frac = np.clip((drop_ratio - 0.175) * 40.0, 1.5, 4.5)
                sole_thickness_cm = float(round(excess_frac, 1))
            elif drop_ratio <= 0.195 and mask is not None and foot_bottom is not None:
                # Also check skin-like vs non-skin color at foot patch
                shoes_detected = self._check_shoe_color_non_skin(image_bgr, foot_bottom, int(max(4, expected_ankle_to_sole_px)))
                sole_thickness_cm = 2.0 if shoes_detected else 0.0
            else:
                shoes_detected = True
                sole_thickness_cm = 2.2

        return {
            "left_foot_xy": left_f,
            "right_foot_xy": right_f,
            "foot_bottom_xy": foot_bottom,
            "method": method,
            "quality": quality,
            "shoes_detected": shoes_detected,
            "sole_thickness_cm": sole_thickness_cm,
            "stride_detected": stride_detected,
            "weight_bearing_side": weight_bearing_side,
            "foot_vertical_asymmetry_px": foot_asym_px,
            "warnings": warnings,
        }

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
        skin_ratio = float(skin_mask.mean())
        return bool(skin_ratio < 0.35)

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

        if loc.head_top_xy is not None and loc.foot_bottom_xy is not None:
            loc.pixel_height_crown_to_sole = float(max(0.0, loc.foot_bottom_xy[1] - loc.head_top_xy[1]))
        return loc


# Phase 02 canonical engine alias
HeadFootLocalizationEngine = HeadFootLocalizer
