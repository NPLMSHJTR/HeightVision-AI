"""Phase 04 Scenario-Adaptive HeadTopLocalizationEngine (Crown vs Long/Puffy Hair, Hat, Pose & Occlusion).

Implements Phase 03 Section 3.3 & Phase 04 Section 3.3 requirements:
- Fuses RTMPose WholeBody head/face keypoints (eyes, ears, nose, chin, eyebrows),
  SAM2/YOLO head contour silhouette, and YOLO bounding box.
- NEVER treats nose, eyes, forehead, or raw bbox top as the anatomical skull crown.
- Explicitly distinguishes:
  - `head_pose_class`: frontal | profile_side | pitch_down | pitch_up | oblique | unknown
  - `hair_category`: short_hair | long_hair | puffy_curly_hair | hat_or_headgear | unknown
  - `head_occluded`: bool (ZERO-HALLUCINATION GUARD: never fabricates high confidence from fixed ratios!)
  - `background_clutter_score`, `head_uncertainty_px`, `invisible_landmarks`, `scenario_tags`
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.schemas import BBox, Keypoint2D, SegmentationResult


@dataclass
class HeadTopLocalizationResult:
    head_top_xy: Optional[Tuple[float, float]] = None
    hair_outer_top_xy: Optional[Tuple[float, float]] = None
    hair_offset_px: float = 0.0
    method: str = "unknown"
    quality: float = 0.0
    hat_detected: bool = False
    hat_confidence: float = 0.0
    cranial_scale_source: str = "unknown"
    head_pose_class: str = "unknown"
    hair_category: str = "unknown"  # short_hair | long_hair | puffy_curly_hair | hat_or_headgear | unknown
    head_occluded: bool = False
    failure_reason: Optional[str] = None
    # Phase 04 scenario-adaptive diagnostics
    background_clutter_score: float = 0.0
    head_uncertainty_px: float = 4.0
    invisible_landmarks: List[str] = field(default_factory=list)
    scenario_tags: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    # Phase 05 sharpness/tilt/evidence contract
    head_sharpness_score: Optional[float] = None
    head_roll_deg: Optional[float] = None
    allow_height_calculation: bool = True
    landmark_evidence: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "head_top_xy": self.head_top_xy,
            "hair_outer_top_xy": self.hair_outer_top_xy,
            "hair_offset_px": self.hair_offset_px,
            "method": self.method,
            "quality": self.quality,
            "hat_detected": self.hat_detected,
            "hat_confidence": self.hat_confidence,
            "cranial_scale_source": self.cranial_scale_source,
            "head_pose_class": self.head_pose_class,
            "hair_category": self.hair_category,
            "head_occluded": self.head_occluded,
            "failure_reason": self.failure_reason,
            "background_clutter_score": round(float(self.background_clutter_score), 4),
            "head_uncertainty_px": round(float(self.head_uncertainty_px), 2),
            "invisible_landmarks": list(self.invisible_landmarks),
            "scenario_tags": list(self.scenario_tags),
            "warnings": list(self.warnings),
            "head_sharpness_score": round(float(self.head_sharpness_score), 2) if self.head_sharpness_score is not None else None,
            "head_roll_deg": round(float(self.head_roll_deg), 2) if self.head_roll_deg is not None else None,
            "allow_height_calculation": bool(self.allow_height_calculation),
            "landmark_evidence": dict(self.landmark_evidence),
        }


class HeadTopLocalizationEngine:
    """Phase 04 scenario-adaptive skull-crown localizer separating hair, hats, head pose, clutter & occlusion."""

    def __init__(self, kp_conf_thresh: float = 0.25) -> None:
        self.kp_conf_thresh = kp_conf_thresh

    def localize(
        self,
        image_bgr: np.ndarray,
        box: BBox,
        keypoints: Dict[str, Keypoint2D],
        seg: Optional[SegmentationResult] = None,
        mask: Optional[np.ndarray] = None,
    ) -> HeadTopLocalizationResult:
        h_img, w_img = image_bgr.shape[:2]
        warnings: List[str] = []
        scenario_tags: List[str] = []
        invisible_landmarks: List[str] = []
        person_h = max(box.height, 40.0)

        eyes = [keypoints[n] for n in ("left_eye", "right_eye") if n in keypoints and keypoints[n].confidence >= self.kp_conf_thresh]
        ears = [keypoints[n] for n in ("left_ear", "right_ear") if n in keypoints and keypoints[n].confidence >= self.kp_conf_thresh]
        nose = keypoints.get("nose") if ("nose" in keypoints and keypoints["nose"].confidence >= self.kp_conf_thresh) else None
        shoulders = [
            keypoints[n] for n in ("left_shoulder", "right_shoulder") if n in keypoints and keypoints[n].confidence >= self.kp_conf_thresh
        ]
        hips = [
            keypoints[n] for n in ("left_hip", "right_hip") if n in keypoints and keypoints[n].confidence >= self.kp_conf_thresh
        ]
        chin = keypoints.get("face_chin") if ("face_chin" in keypoints and keypoints["face_chin"].confidence >= 0.30) else None
        brows = [
            keypoints[n] for n in ("left_eyebrow_top", "right_eyebrow_top")
            if n in keypoints and keypoints[n].confidence >= 0.30
        ]

        if not eyes:
            invisible_landmarks.append("eyes")
        if nose is None:
            invisible_landmarks.append("nose")

        head_x_samples = [p.x for p in eyes + ears] + ([nose.x] if nose else [])
        head_cx = float(np.mean(head_x_samples)) if head_x_samples else box.center[0]

        eye_y: Optional[float] = None
        if eyes:
            eye_y = float(np.mean([e.y for e in eyes]))
        elif ears:
            eye_y = float(np.mean([e.y for e in ears])) - 0.01 * person_h
        elif nose:
            eye_y = float(nose.y - 0.02 * person_h)

        # 1. Yaw-invariant vertical cranial scale estimation (+ WholeBody eyebrow-to-chin anchor!)
        vertical_scales: List[float] = []
        horizontal_scales: List[float] = []
        if chin is not None and brows:
            brow_y = float(np.mean([b.y for b in brows]))
            if chin.y > brow_y + 4.0:
                vertical_scales.append(0.83 * (chin.y - brow_y))
        if shoulders and eye_y is not None:
            sh_y = float(np.mean([s.y for s in shoulders]))
            if sh_y > eye_y + 5.0:
                vertical_scales.append(0.50 * (sh_y - eye_y))
        if shoulders and hips:
            sh_y = float(np.mean([s.y for s in shoulders]))
            hip_y = float(np.mean([hp.y for hp in hips]))
            if hip_y > sh_y + 15.0:
                vertical_scales.append(0.207 * (hip_y - sh_y))

        # 2. Classify head pose (frontal | profile_side | pitch_down | pitch_up | oblique | unknown)
        head_pose_class = "unknown"
        is_frontal_head = False
        if len(eyes) == 2 and nose is not None:
            eye_span = float(math.hypot(eyes[0].x - eyes[1].x, eyes[0].y - eyes[1].y))
            eye_mid_x = 0.5 * (eyes[0].x + eyes[1].x)
            yaw_offset = abs(nose.x - eye_mid_x) / max(eye_span, 1.0)
            if eye_span > 5.0 and yaw_offset <= 0.25:
                is_frontal_head = True
                head_pose_class = "frontal"
            elif yaw_offset > 0.38:
                head_pose_class = "profile_side"
                scenario_tags.append("head_profile_side")
            else:
                head_pose_class = "oblique"
        elif len(eyes) == 1 or len(ears) == 1:
            head_pose_class = "profile_side"
            scenario_tags.append("head_profile_side")

        if is_frontal_head:
            if len(ears) == 2:
                ear_span = float(math.hypot(ears[0].x - ears[1].x, ears[0].y - ears[1].y))
                if ear_span > 6.0:
                    horizontal_scales.append(0.76 * ear_span)
            if len(eyes) == 2:
                eye_span = float(math.hypot(eyes[0].x - eyes[1].x, eyes[0].y - eyes[1].y))
                if eye_span > 5.0:
                    horizontal_scales.append(1.65 * eye_span)
            if len(shoulders) == 2:
                sh_w = float(math.hypot(shoulders[0].x - shoulders[1].x, shoulders[0].y - shoulders[1].y))
                if sh_w > 0.16 * person_h:
                    horizontal_scales.append(0.30 * sh_w)

        if vertical_scales and horizontal_scales:
            anatomical_eye_to_crown = float(0.70 * np.median(vertical_scales) + 0.30 * np.median(horizontal_scales))
            cranial_scale_source = "wholebody_and_vertical_frontal_fusion" if (chin is not None and brows) else "vertical_plus_frontal_horizontal"
        elif vertical_scales:
            anatomical_eye_to_crown = float(np.median(vertical_scales))
            cranial_scale_source = "wholebody_vertical_cranial" if (chin is not None and brows) else "yaw_invariant_vertical"
        elif horizontal_scales:
            anatomical_eye_to_crown = float(np.median(horizontal_scales))
            cranial_scale_source = "frontal_horizontal"
        else:
            anatomical_eye_to_crown = float(0.062 * person_h)
            cranial_scale_source = "bbox_height_prior"

        anatomical_eye_to_crown = float(np.clip(anatomical_eye_to_crown, 0.042 * person_h, 0.115 * person_h))

        # Refine head pitch (pitch_down / pitch_up) relative to anatomical eye-to-crown scale
        if eye_y is not None and nose is not None:
            nose_drop = nose.y - eye_y
            if nose_drop > 0.52 * anatomical_eye_to_crown:
                head_pose_class = "pitch_down"
                scenario_tags.append("head_pitch_down")
                warnings.append("检测到明显低头姿态，颅顶相对身高可能轻微偏移。")
            elif nose_drop < 0.04 * anatomical_eye_to_crown:
                head_pose_class = "pitch_up"
                scenario_tags.append("head_pitch_up")
                warnings.append("检测到抬头/仰头姿态，面部相对颅顶垂直距离发生改变。")

        # 3. Coronal dome apex extraction & hair (short / long / puffy_curly) vs hat separation
        strip_half_w = max(8.0, anatomical_eye_to_crown * 1.25)
        mask_top_xy: Optional[Tuple[float, float]] = None
        hat_detected = False
        hat_conf = 0.0
        hair_offset_px = 0.0
        hair_category = "unknown"
        head_unc_px = 3.5

        if mask is not None and mask.sum() > 20:
            x_lo = max(0, int(round(head_cx - strip_half_w)))
            x_hi = min(w_img, int(round(head_cx + strip_half_w)))
            y_lo = max(0, int(round(box.y1 - 0.04 * person_h)))
            y_hi = min(h_img, int(round(eye_y if eye_y is not None else box.y1 + 0.22 * person_h)))
            if y_hi > y_lo + 3 and x_hi > x_lo + 3:
                head_strip = mask[y_lo:y_hi, x_lo:x_hi]
                ys, xs = np.where(head_strip > 0)
                if len(ys) > 10:
                    row_counts = (head_strip > 0).sum(axis=1)
                    max_head_row_w = int(row_counts.max()) if len(row_counts) > 0 else 0
                    min_dome_span = max(3, int(round(0.12 * max_head_row_w)))
                    dome_rows = np.where(row_counts >= min_dome_span)[0]
                    top_y_rel = float(dome_rows[0]) if len(dome_rows) > 0 else float(np.min(ys))
                    top_band_xs = xs[ys <= top_y_rel + 2.0]
                    top_x = float(x_lo + np.median(top_band_xs)) if len(top_band_xs) > 0 else head_cx
                    top_y = float(y_lo + top_y_rel)
                    mask_top_xy = (top_x, top_y)

                    span_h = max(4.0, (y_hi - top_y))

                    def _strip_width(frac: float) -> float:
                        ry = int(np.clip(round(top_y_rel + frac * span_h), 0, head_strip.shape[0] - 1))
                        nz = np.where(head_strip[ry, :] > 0)[0]
                        return float(nz[-1] - nz[0]) if len(nz) > 1 else 0.0

                    w_top15 = _strip_width(0.15)
                    w_mid45 = _strip_width(0.45)
                    w_low75 = _strip_width(0.75)

                    if eye_y is not None:
                        observed_eye_to_apex = max(0.0, eye_y - top_y)
                        pitch_factor = 1.08 if head_pose_class == "pitch_down" else (0.92 if head_pose_class == "pitch_up" else 1.0)
                        adj_eye_to_crown = anatomical_eye_to_crown * pitch_factor
                        excess_px = observed_eye_to_apex - adj_eye_to_crown

                        boxy_top = (w_top15 > 0.78 * max(1.0, w_low75)) and (w_mid45 > 0.90 * max(1.0, w_low75))
                        brim_bulge = w_mid45 > 1.28 * max(1.0, w_low75)
                        puffy_volume = (w_mid45 > 1.15 * max(1.0, w_low75)) and (excess_px > 0.22 * adj_eye_to_crown)

                        if observed_eye_to_apex > 1.42 * adj_eye_to_crown or (
                            observed_eye_to_apex > 1.26 * adj_eye_to_crown and (boxy_top or brim_bulge)
                        ):
                            hat_detected = True
                            hair_category = "hat_or_headgear"
                            scenario_tags.append("hat_or_headgear")
                            hat_conf = float(np.clip(0.55 + 0.35 * (excess_px / max(1.0, adj_eye_to_crown)), 0.55, 0.92))
                            hair_offset_px = float(np.clip(excess_px * 0.80, 0.0, 0.50 * observed_eye_to_apex))
                            head_unc_px = max(head_unc_px, 6.0 + 0.25 * hair_offset_px)
                            warnings.append(
                                f"检测到疑似帽子/头饰，已区分外轮廓与真实颅顶（补偿约 {hair_offset_px:.1f}px）。"
                            )
                        elif puffy_volume:
                            hair_category = "puffy_curly_hair"
                            scenario_tags.append("puffy_curly_hair")
                            hair_offset_px = float(np.clip(excess_px * 0.58, 0.0, 0.24 * adj_eye_to_crown))
                            head_unc_px = max(head_unc_px, 5.5 + 0.20 * hair_offset_px)
                            warnings.append(f"检测到蓬松/卷发外轮廓，已保守补偿颅顶厚度（约 {hair_offset_px:.1f}px）。")
                        elif excess_px > 0.16 * adj_eye_to_crown:
                            hair_category = "long_hair"
                            scenario_tags.append("long_hair")
                            hair_offset_px = float(np.clip(excess_px * 0.42, 0.0, 0.16 * adj_eye_to_crown))
                            head_unc_px = max(head_unc_px, 4.5 + 0.15 * hair_offset_px)
                        else:
                            hair_category = "short_hair"
                            scenario_tags.append("short_hair")
                            hair_offset_px = float(np.clip(0.03 * observed_eye_to_apex, 0.0, 2.5))

        # 4. Occlusion & top-border cropping audit (ZERO-HALLUCINATION GUARD!)
        touches_top = bool(seg.touches_top_border) if seg else (box.y1 <= 3.0)
        head_occluded = False
        failure_reason: Optional[str] = None

        if touches_top:
            failure_reason = "head_top_border_cropped"
            scenario_tags.append("head_top_border_cropped")
            invisible_landmarks.append("head_top")
            head_unc_px = max(head_unc_px, 35.0)
            warnings.append("人物头顶贴近或被画面上边缘裁切，无法准确定位头顶。")

        if eye_y is not None and mask_top_xy is not None and not touches_top:
            if (eye_y - mask_top_xy[1]) < 0.32 * anatomical_eye_to_crown:
                head_occluded = True
                failure_reason = "head_occluded_truncated_crown"
                scenario_tags.append("head_occluded")
                invisible_landmarks.append("head_top")
                head_unc_px = max(head_unc_px, 24.0)
                warnings.append("眼部上方头部掩码高度明显不足，疑似头顶被前方物体遮挡，禁止高置信度伪造。")

        if mask_top_xy is not None and eye_y is not None:
            if head_occluded:
                crown_y = float(max(0.0, eye_y - anatomical_eye_to_crown))
                head_top_xy = (mask_top_xy[0], crown_y)
                method = "occluded_head_low_conf_estimate"
                # Hard cap <= 0.32: NEVER hallucinate high confidence when crown is occluded!
                quality = 0.30
            else:
                crown_y = min(eye_y - 0.55 * anatomical_eye_to_crown, mask_top_xy[1] + hair_offset_px)
                crown_y = max(mask_top_xy[1], crown_y)
                head_top_xy = (mask_top_xy[0], float(crown_y))
                method = "mask_hat_compensated_crown" if hat_detected else "mask_crown_anatomical_fusion"
                quality = 0.91 if not hat_detected else 0.72
                if hair_category == "puffy_curly_hair":
                    quality -= 0.06
                if head_pose_class in ("pitch_down", "pitch_up", "profile_side"):
                    quality -= 0.05
                    head_unc_px += 2.0
            if touches_top:
                quality *= 0.25
        elif mask_top_xy is not None:
            head_top_xy = (mask_top_xy[0], float(mask_top_xy[1] + hair_offset_px))
            method = "mask_apex_only_low_conf"
            head_occluded = True
            failure_reason = failure_reason or "head_occluded_no_landmarks"
            scenario_tags.append("head_occluded")
            invisible_landmarks.append("head_top")
            # Hard cap <= 0.35 when facial landmarks are invisible!
            quality = 0.34 * (0.30 if touches_top else 1.0)
            head_unc_px = max(head_unc_px, 22.0)
            warnings.append("面部关键点不可见，仅依靠分割轮廓顶点作低可信估计，禁止冒充高精度颅顶。")
        elif eye_y is not None:
            est_y = float(max(0.0, eye_y - anatomical_eye_to_crown))
            head_top_xy = (head_cx, est_y)
            mask_top_xy = head_top_xy
            method = "anatomical_skull_extrapolation_low_conf"
            failure_reason = failure_reason or "head_mask_missing"
            quality = 0.38 * (0.30 if touches_top else 1.0)
            head_unc_px = max(head_unc_px, 18.0)
            warnings.append("头部区域分割掩码缺失，仅依据眼-耳-肩比例做低可信反推。")
        else:
            head_top_xy = None
            mask_top_xy = None
            method = "failed"
            head_occluded = True
            failure_reason = failure_reason or "missing_head_landmarks_and_mask"
            scenario_tags.append("head_occluded")
            invisible_landmarks.append("head_top")
            quality = 0.0
            head_unc_px = 45.0
            warnings.append("头顶定位失败：缺少头部关键点与分割掩码。")

        # 5. Complex background clutter, sharpness/blur, low-res & head-roll audit (Phase 05 P2)
        bg_clutter = self._compute_crown_clutter(image_bgr, head_top_xy, int(max(10, anatomical_eye_to_crown * 0.9)))
        if bg_clutter >= 0.55:
            scenario_tags.append("complex_background_head")
            head_unc_px += 3.5 * bg_clutter
            quality = float(np.clip(quality - 0.05 * bg_clutter, 0.0, 1.0))

        head_roll_deg: Optional[float] = None
        if len(eyes) == 2:
            e_sorted = sorted(eyes, key=lambda p: p.x)
            dx_e = e_sorted[1].x - e_sorted[0].x
            dy_e = e_sorted[1].y - e_sorted[0].y
            if abs(dx_e) > 3.0:
                head_roll_deg = float(math.degrees(math.atan2(dy_e, dx_e)))
        elif len(ears) == 2:
            e_sorted = sorted(ears, key=lambda p: p.x)
            dx_e = e_sorted[1].x - e_sorted[0].x
            dy_e = e_sorted[1].y - e_sorted[0].y
            if abs(dx_e) > 3.0:
                head_roll_deg = float(math.degrees(math.atan2(dy_e, dx_e)))
        if head_roll_deg is not None and abs(head_roll_deg) > 15.0:
            scenario_tags.append("head_tilted")
            head_unc_px += min(8.0, 0.18 * abs(head_roll_deg))
            quality = float(np.clip(quality - 0.05, 0.0, 1.0))
            warnings.append(f"检测到明显头部侧倾 ({head_roll_deg:.1f}°)，已上调头顶定位误差估计。")

        head_sharpness = self._compute_head_sharpness(image_bgr, head_top_xy, int(max(14, anatomical_eye_to_crown * 1.4)))
        head_anomalies: List[str] = []
        if head_sharpness is not None and head_sharpness < 35.0:
            scenario_tags.append("motion_blur_head")
            head_anomalies.append(f"low_sharpness(lap_var={head_sharpness:.1f})")
            head_unc_px += 4.5
            quality = float(np.clip(quality - 0.10, 0.0, 1.0))
            warnings.append(f"头部区域清晰度偏低/疑似运动模糊 (Laplacian Var={head_sharpness:.1f})。")
        if anatomical_eye_to_crown < 12.0 or person_h < 140.0:
            scenario_tags.append("low_resolution_head")
            head_anomalies.append(f"low_resolution(person_h={person_h:.0f}px)")
            head_unc_px += 3.5
            quality = float(np.clip(quality - 0.08, 0.0, 1.0))
        if hat_detected:
            head_anomalies.append("hat_or_headgear_detected")
        if head_occluded:
            head_anomalies.append(failure_reason or "head_occluded")
        if touches_top:
            head_anomalies.append("head_top_border_cropped")

        evidence_sources: List[str] = []
        if chin is not None or brows:
            evidence_sources.append("rtmpose_wholebody_133_face")
        if eyes or ears or nose:
            evidence_sources.append("head_keypoints_geometry")
        if mask is not None and mask.sum() > 20:
            evidence_sources.append("instance_segmentation_contour")
        if not evidence_sources:
            evidence_sources.append("bbox_fallback_only")

        final_q = float(np.clip(quality, 0.0, 1.0))
        final_unc = float(np.clip(head_unc_px, 2.0, 60.0))
        occ_state = "cropped_out_of_frame" if touches_top else ("occluded" if head_occluded else ("visible" if head_top_xy is not None else "uncertain"))
        allow_head_calc = bool(head_top_xy is not None and (not touches_top) and (not head_occluded) and final_q >= 0.35)

        landmark_evidence: Dict[str, Dict[str, Any]] = {
            "anatomical_head_top": {
                "coordinates": [round(float(head_top_xy[0]), 2), round(float(head_top_xy[1]), 2)] if head_top_xy is not None else None,
                "confidence": round(final_q, 4),
                "error_estimate_px": round(final_unc, 2),
                "evidence_sources": list(evidence_sources),
                "occlusion_state": occ_state,
                "anomaly_flags": list(head_anomalies),
                "allow_height_calculation": allow_head_calc,
            },
            "visible_hair_apex": {
                "coordinates": [round(float(mask_top_xy[0]), 2), round(float(mask_top_xy[1]), 2)] if mask_top_xy is not None else None,
                "confidence": round(final_q if mask_top_xy is not None else 0.0, 4),
                "error_estimate_px": round(max(2.0, final_unc * 0.8), 2),
                "evidence_sources": ["instance_segmentation_contour"] if mask_top_xy is not None else [],
                "occlusion_state": occ_state,
                "anomaly_flags": [hair_category] if hair_category != "unknown" else [],
                "allow_height_calculation": False,  # Outer hair apex alone is NOT anatomical skull height!
            },
        }

        return HeadTopLocalizationResult(
            head_top_xy=head_top_xy,
            hair_outer_top_xy=mask_top_xy,
            hair_offset_px=hair_offset_px,
            method=method,
            quality=final_q,
            hat_detected=hat_detected,
            hat_confidence=hat_conf,
            cranial_scale_source=cranial_scale_source,
            head_pose_class=head_pose_class,
            hair_category=hair_category,
            head_occluded=head_occluded,
            failure_reason=failure_reason,
            background_clutter_score=bg_clutter,
            head_uncertainty_px=final_unc,
            invisible_landmarks=list(dict.fromkeys(invisible_landmarks)),
            scenario_tags=list(dict.fromkeys(scenario_tags)),
            warnings=warnings,
            head_sharpness_score=head_sharpness,
            head_roll_deg=head_roll_deg,
            allow_height_calculation=allow_head_calc,
            landmark_evidence=landmark_evidence,
        )

    @staticmethod
    def _compute_head_sharpness(
        image_bgr: np.ndarray,
        crown_pt: Optional[Tuple[float, float]],
        radius: int,
    ) -> Optional[float]:
        """Compute local Laplacian variance around head region to detect motion blur / defocus."""
        if crown_pt is None:
            return None
        h, w = image_bgr.shape[:2]
        x1 = max(0, int(crown_pt[0]) - radius)
        x2 = min(w, int(crown_pt[0]) + radius)
        y1 = max(0, int(crown_pt[1]) - radius // 2)
        y2 = min(h, int(crown_pt[1]) + radius * 2)
        if x2 <= x1 + 8 or y2 <= y1 + 8:
            return None
        gray = cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _compute_crown_clutter(
        image_bgr: np.ndarray,
        crown_pt: Optional[Tuple[float, float]],
        radius: int,
    ) -> float:
        if crown_pt is None:
            return 0.0
        h, w = image_bgr.shape[:2]
        x1 = max(0, int(crown_pt[0]) - radius)
        x2 = min(w, int(crown_pt[0]) + radius)
        y1 = max(0, int(crown_pt[1]) - radius)
        y2 = min(h, int(crown_pt[1]) + radius // 2)
        if x2 <= x1 + 6 or y2 <= y1 + 6:
            return 0.0
        gray = cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        return float(np.clip((float(np.mean(mag > 45.0)) - 0.10) / 0.45, 0.0, 1.0))
