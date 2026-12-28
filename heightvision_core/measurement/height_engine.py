"""Core Height Measurement Engine (Phase 01 Section 6 + Multi-Person Depth-Guarded Comparison).

Strictly separates three independent measurement modes:
- Mode A (`reference_calibrated`): Calibrated metric height using known physical reference,
  planar homography / perspective rectification, Criminisi single-view projective metrology,
  and depth-discrepancy compensation. Refuses naive pixel scaling under severe uncalibrated depth mismatch!
- Mode B (`multiview_geometry`): 3D linear triangulation (`cv2.triangulatePoints`) across 2+
  calibrated camera views returning exact 3D Euclidean stature & reprojection error.
- Mode C (`ai_visual_estimation`): Uncalibrated visual/anthropometric prior estimation
  (NEVER disguised as Mode A; carries explicit disclaimer and wide prediction interval).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.evaluation.evaluator import ConformalIntervalCalibrator
from heightvision_core.fusion.model_fusion import ModelFusionEngine
from heightvision_core.geometry.camera_geometry import CameraGeometryEngine, criminisi_single_view_height, warp_point
from heightvision_core.quality.quality_engine import MeasurementQualityEngine
from heightvision_core.schemas import (
    BBox,
    CameraGeometryResult,
    DepthAnalysisResult,
    HeadFootLocalization,
    ModelPredictionRecord,
    PersonMeasurementOutput,
    PoseAnalysisResult,
    ReferenceObjectResult,
    SegmentationResult,
)


def measure_multiview_triangulation(
    views: List[Dict[str, Any]],
    person_id: str = "person_001",
) -> PersonMeasurementOutput:
    """Mode B: True Multi-View 3D Geometry Height Measurement via DLT triangulation.

    Each item in `views` must provide:
      - `K`: 3x3 camera intrinsic matrix
      - `R`: 3x3 rotation matrix (world -> camera)
      - `t`: 3x1 translation vector in METERS (world -> camera)
      - `head_top_xy`: [x, y] pixel coordinate of crown in that view
      - `foot_bottom_xy`: [x, y] pixel coordinate of ground-contact foot in that view
    """
    t0 = time.perf_counter()
    warnings: List[str] = []
    if len(views) < 2:
        return PersonMeasurementOutput(
            person_id=person_id,
            measurement_mode="rejected",
            estimated_height_cm=None,
            prediction_interval_cm=None,
            confidence=0.0,
            head_top=None,
            foot_bottom=None,
            reference_object=None,
            calibration_quality={"calibrated": False, "score": 0.0},
            measurement_quality={"grade": "unreliable", "grade_zh": "无法可靠测量", "overall_score": 0.0},
            warnings=["多视角几何测量至少需要 2 个已标定视角。"],
            processing_time_ms=(time.perf_counter() - t0) * 1000.0,
            measurement_status="rejected",
        )

    P_mats: List[np.ndarray] = []
    head_pts: List[np.ndarray] = []
    foot_pts: List[np.ndarray] = []
    for v in views:
        K = np.asarray(v["K"], dtype=np.float64).reshape(3, 3)
        R = np.asarray(v["R"], dtype=np.float64).reshape(3, 3)
        t = np.asarray(v["t"], dtype=np.float64).reshape(3, 1)
        P_mats.append(K @ np.hstack([R, t]))
        head_pts.append(np.asarray(v["head_top_xy"], dtype=np.float64).reshape(2))
        foot_pts.append(np.asarray(v["foot_bottom_xy"], dtype=np.float64).reshape(2))

    def _triangulate_n_views(pts_2d: List[np.ndarray]) -> Tuple[np.ndarray, float]:
        # Multi-view linear DLT: stack (u * P3 - P1) and (v * P3 - P2) for each view
        A_rows = []
        for P, pt in zip(P_mats, pts_2d):
            A_rows.append(pt[0] * P[2, :] - P[0, :])
            A_rows.append(pt[1] * P[2, :] - P[1, :])
        A = np.asarray(A_rows, dtype=np.float64)
        _, _, vt = np.linalg.svd(A)
        X_hom = vt[-1]
        X = X_hom[:3] / X_hom[3]
        # Compute mean reprojection error across all views
        reproj_errs = []
        for P, pt in zip(P_mats, pts_2d):
            proj = P @ np.append(X, 1.0)
            uv = proj[:2] / proj[2]
            reproj_errs.append(float(np.linalg.norm(uv - pt)))
        return X, float(np.mean(reproj_errs))

    X_head, err_head_px = _triangulate_n_views(head_pts)
    X_foot, err_foot_px = _triangulate_n_views(foot_pts)

    # Euclidean distance in meters -> cm
    height_cm = float(np.linalg.norm(X_head - X_foot) * 100.0)
    mean_reproj_px = 0.5 * (err_head_px + err_foot_px)

    # Estimate uncertainty from reprojection error and baseline distance
    unc_cm = float(np.clip(0.8 + 0.35 * mean_reproj_px, 0.8, 12.0))
    if mean_reproj_px > 6.0:
        warnings.append(f"多视角重投影误差偏高 ({mean_reproj_px:.2f}px)，请检查相机外参标定或跨视角关键点匹配。")
    if not (45.0 <= height_cm <= 250.0):
        warnings.append(f"三角测量结果 ({height_cm:.1f}cm) 超出人体合理身高范围，已拒绝。")
        return PersonMeasurementOutput(
            person_id=person_id,
            measurement_mode="rejected",
            estimated_height_cm=None,
            prediction_interval_cm=None,
            confidence=0.0,
            head_top=head_pts[0].tolist(),
            foot_bottom=foot_pts[0].tolist(),
            reference_object=None,
            calibration_quality={"calibrated": True, "mean_reprojection_error_px": round(mean_reproj_px, 3), "score": 0.2},
            measurement_quality={"grade": "unreliable", "grade_zh": "无法可靠测量", "overall_score": 0.15},
            warnings=warnings,
            processing_time_ms=(time.perf_counter() - t0) * 1000.0,
            measurement_status="rejected",
        )

    conf = float(np.clip(0.96 - 0.04 * mean_reproj_px, 0.45, 0.97))
    grade = "high_confidence" if conf >= 0.78 else ("medium_confidence" if conf >= 0.55 else "low_confidence")
    grade_zh = "高可信度" if grade == "high_confidence" else ("中可信度" if grade == "medium_confidence" else "低可信度")

    return PersonMeasurementOutput(
        person_id=person_id,
        measurement_mode="multiview_geometry",
        estimated_height_cm=round(height_cm, 2),
        prediction_interval_cm=(round(height_cm - 1.96 * unc_cm, 2), round(height_cm + 1.96 * unc_cm, 2)),
        confidence=round(conf, 4),
        head_top=[round(float(head_pts[0][0]), 2), round(float(head_pts[0][1]), 2)],
        foot_bottom=[round(float(foot_pts[0][0]), 2), round(float(foot_pts[0][1]), 2)],
        reference_object={"type": "calibrated_multiview_rig", "num_views": len(views)},
        calibration_quality={
            "calibrated": True,
            "num_views": len(views),
            "mean_reprojection_error_px": round(mean_reproj_px, 4),
            "score": round(conf, 4),
        },
        measurement_quality={
            "overall_score": round(conf, 4),
            "grade": grade,
            "grade_zh": grade_zh,
        },
        warnings=warnings,
        processing_time_ms=(time.perf_counter() - t0) * 1000.0,
        measurement_status="measured",
        calibration_basis=f"基于 {len(views)} 视角已标定相机矩阵执行 DLT 三维三角测量 (平均重投影误差 {mean_reproj_px:.2f}px)。",
        error_sources=[
            f"多视角二维头顶/脚底重投影误差 ({mean_reproj_px:.2f}px)",
            "相机内外参标定残差与同步误差",
        ],
    )


class HeightMeasurementEngine:
    """Computes traceable dual-mode human height estimates with strict geometry & depth guards."""

    def __init__(
        self,
        fusion_engine: Optional[ModelFusionEngine] = None,
        quality_engine: Optional[MeasurementQualityEngine] = None,
        conformal_calibrator: Optional[ConformalIntervalCalibrator] = None,
        subtract_shoe_sole: bool = False,
    ) -> None:
        self.fusion = fusion_engine or ModelFusionEngine()
        self.quality = quality_engine or MeasurementQualityEngine()
        self.conformal_calibrator = conformal_calibrator
        self.subtract_shoe_sole = subtract_shoe_sole

    def measure_person(
        self,
        person_id: str,
        box: BBox,
        seg: Optional[SegmentationResult],
        pose: PoseAnalysisResult,
        head_foot: HeadFootLocalization,
        reference: Optional[ReferenceObjectResult],
        geometry: CameraGeometryResult,
        depth: DepthAnalysisResult,
        requested_mode: str = "auto",  # auto | reference_calibrated | ai_visual_estimation
        model_versions: Optional[Dict[str, str]] = None,
    ) -> PersonMeasurementOutput:
        t0 = time.perf_counter()
        warnings: List[str] = []
        error_sources: List[str] = []
        warnings.extend(head_foot.warnings)
        warnings.extend(pose.notes)
        warnings.extend(depth.warnings)
        if reference is not None:
            warnings.extend(reference.warnings)

        # Decoupled raw model confidence (strictly separate from measurement quality score!)
        model_conf = float(0.5 * box.confidence + 0.5 * pose.mean_confidence)

        # Fatal rejection checks: missing head or foot, severe non-standing posture, top/bottom crop, unconfirmed ref
        cannot_locate = head_foot.head_top_xy is None or head_foot.foot_bottom_xy is None or head_foot.pixel_height_crown_to_sole < 30.0
        severe_crop = bool(seg and (seg.touches_top_border or seg.touches_bottom_border))
        non_standing_fatal = pose.posture in ("sitting", "crouching")

        if cannot_locate or severe_crop or non_standing_fatal:
            rej_parts: List[str] = []
            if cannot_locate:
                rej_parts.append("head_or_foot_localization_failed")
                warnings.append("无法可靠定位人物头顶或脚底，拒绝输出绝对身高。")
            if severe_crop:
                if seg and seg.touches_top_border:
                    rej_parts.append("head_cropped_at_top_border")
                if seg and seg.touches_bottom_border:
                    rej_parts.append("feet_cropped_at_bottom_border")
                warnings.append("人物头部或脚部被画面边缘裁切，无法测量真实身高。")
            if non_standing_fatal:
                rej_parts.append(f"non_standing_posture({pose.posture})")
                warnings.append(f"人物处于 {pose.posture} 姿态，不能作为站立身高测量。")

            q = self.quality.evaluate("rejected", seg, pose, head_foot, reference, geometry, depth, None)
            return PersonMeasurementOutput(
                person_id=person_id,
                measurement_mode="rejected",
                estimated_height_cm=None,
                prediction_interval_cm=None,
                confidence=round(q.overall_score, 4),
                head_top=list(head_foot.head_top_xy) if head_foot.head_top_xy else None,
                foot_bottom=list(head_foot.foot_bottom_xy) if head_foot.foot_bottom_xy else None,
                reference_object=reference.to_dict() if reference else None,
                calibration_quality={
                    "has_real_intrinsics": geometry.has_real_intrinsics,
                    "calibration_quality_score": round(geometry.calibration_quality_score, 4),
                    "perspective_quality_score": round(geometry.perspective_quality_score, 4),
                },
                measurement_quality=q.to_dict(),
                warnings=list(dict.fromkeys(warnings)),
                processing_time_ms=(time.perf_counter() - t0) * 1000.0,
                measurement_status="rejected",
                calibration_basis="触发安全拒识条件（头脚缺失、画面边缘裁切或非站立姿态）。",
                calibration_method="rejected",
                rejection_reason=";".join(rej_parts),
                model_confidence=round(model_conf, 4),
                model_versions=dict(model_versions or {}),
                error_sources=q.reasons,
                bbox=box.to_dict(),
                segmentation=seg.to_dict() if seg else None,
                pose=pose.to_dict(),
                head_foot_detail=head_foot.to_dict(),
                depth_analysis=depth.to_dict(),
                relative_pixel_height=head_foot.pixel_height_crown_to_sole,
            )

        assert head_foot.head_top_xy is not None and head_foot.foot_bottom_xy is not None
        raw_predictions: List[ModelPredictionRecord] = []

        # Compute perspective-rectified vertical height if rectification homography is available
        p_head_rect = head_foot.head_top_xy
        p_foot_rect = head_foot.foot_bottom_xy
        rect_H = np.asarray(geometry.rectification_homography, dtype=np.float64) if geometry.rectification_homography else None
        if rect_H is not None:
            p_head_rect = warp_point(head_foot.head_top_xy, rect_H)
            p_foot_rect = warp_point(head_foot.foot_bottom_xy, rect_H)
        person_h_rect = float(max(1.0, abs(p_foot_rect[1] - p_head_rect[1])))
        person_h_raw = float(max(1.0, head_foot.pixel_height_crown_to_sole))

        # --- Track A: Reference-Calibrated Estimators ---
        calibrated_usable = False
        calibration_basis_parts: List[str] = []
        # Pre-compute anthropometric visual prior for independent 3-way physical sanity cross-validation
        anthro_est, anthro_unc, anthro_detail = self._estimate_anthropometric_visual_prior(
            pose, head_foot, person_h_rect
        )
        cross_val_report: Dict[str, Any] = {
            "status": depth.cross_validation_status,
            "floating_feet_suspected": bool(depth.floating_feet_suspected),
            "raw_monocular_depth_ratio": depth.raw_monocular_depth_ratio,
            "effective_monocular_depth_ratio": depth.effective_monocular_depth_ratio,
            "pnp_depth_ratio": depth.pnp_depth_ratio,
            "criminisi_z_ratio": None,
            "pnp_vs_monocular_discrepancy": depth.pnp_vs_monocular_discrepancy,
            "foot_floor_depth_jump": depth.foot_floor_depth_jump,
            "criminisi_height_cm": None,
            "pnp_compensated_height_cm": None,
            "monocular_ref_height_cm": None,
            "coplanar_height_cm": None,
            "anthropometric_prior_cm": round(float(anthro_est), 2) if anthro_est is not None else None,
            "notes": list(depth.cross_validation_notes),
        }
        fatal_cross_val_rejection: Optional[str] = None

        if requested_mode != "ai_visual_estimation" and reference is not None and reference.known_height_cm and reference.pixel_height >= 16.0:
            # Rectified reference height
            ref_h_rect = reference.pixel_height
            ref_top_xy = (reference.bbox.center[0], reference.bbox.y1) if reference.bbox else (0.0, 0.0)
            ref_bot_xy = (reference.bbox.center[0], reference.bbox.y2) if reference.bbox else (0.0, reference.pixel_height)
            if reference.corners_xy and len(reference.corners_xy) == 4:
                c = np.asarray(reference.corners_xy, dtype=np.float64)
                ref_top_xy = (float(0.5 * (c[0][0] + c[1][0])), float(0.5 * (c[0][1] + c[1][1])))
                ref_bot_xy = (float(0.5 * (c[2][0] + c[3][0])), float(0.5 * (c[2][1] + c[3][1])))
            if rect_H is not None:
                rt_w = warp_point(ref_top_xy, rect_H)
                rb_w = warp_point(ref_bot_xy, rect_H)
                ref_h_rect = float(max(5.0, abs(rb_w[1] - rt_w[1])))

            h_coplanar_probe = float(reference.known_height_cm * (person_h_rect / max(1.0, ref_h_rect)))
            cross_val_report["coplanar_height_cm"] = round(h_coplanar_probe, 2)
            mono_ratio_for_cv = (
                depth.effective_monocular_depth_ratio
                if depth.effective_monocular_depth_ratio is not None
                else depth.raw_monocular_depth_ratio
            )
            if mono_ratio_for_cv is not None and not depth.suspended_reference_anomaly:
                cross_val_report["monocular_ref_height_cm"] = round(h_coplanar_probe * mono_ratio_for_cv, 2)

            disc = depth.depth_discrepancy_ratio
            non_grounded_unverified = (
                (reference.is_grounded_on_floor is False or reference.placement_type == "handheld")
                and (geometry.camera_height_source == "unknown")
                and not depth.is_metric_depth
            )
            same_plane = (depth.same_depth_plane is True) or (
                depth.same_depth_plane is None
                and disc <= 0.08
                and not depth.suspended_reference_anomaly
                and not depth.floating_feet_suspected
                and depth.cross_validation_status != "severe_conflict"
                and not non_grounded_unverified
            )
            if non_grounded_unverified and depth.same_depth_plane is not True:
                warnings.append(
                    f"非落地/手持参照物 ({reference.object_type}, placement={reference.placement_type}) 且相机离地高度未知，"
                    "缺少地面坐标关系与公制深度验证，拒绝直接按同深度像素比例输出高精度标定！"
                )
            # Phase 02 Guard: If checkerboard scale wasn't confirmed, refuse high-confidence calibration
            if not reference.scale_confirmed:
                warnings.append("参照物物理格距未经用户确认，当前标定结果存在系统比例不确定性。")
            if reference.pnp_reprojection_error_px is not None and not reference.reference_pose_valid:
                warnings.append(
                    "solvePnP 位姿未通过内参/尺度核验 (reference_pose_valid=False)，禁止仅凭重投影误差小认定身高测量准确。"
                )

            # Pre-compute Criminisi probe for independent 3-way PnP × Raw Monocular × Criminisi cross-validation
            ref_on_ground = bool(
                reference.is_grounded_on_floor is True and reference.ground_contact_confidence >= 0.60
            )
            ground_usable = (not geometry.ground_plane_uncertain) or (
                geometry.has_real_intrinsics and abs(geometry.estimated_pitch_deg or 0.0) <= 22.0
            )
            h_crim_probe: Optional[float] = None
            crim_z_ratio: Optional[float] = None
            c_hy_used: Optional[float] = None
            if geometry.horizon_line_y is not None and ref_on_ground and ground_usable:
                if rect_H is not None and geometry.principal_point is not None:
                    c_ptop, c_pbot = p_head_rect, p_foot_rect
                    c_rtop, c_rbot = warp_point(ref_top_xy, rect_H), warp_point(ref_bot_xy, rect_H)
                    c_hy, c_hslope, c_vp = float(geometry.principal_point[1]), 0.0, None
                else:
                    c_ptop, c_pbot = head_foot.head_top_xy, head_foot.foot_bottom_xy
                    c_rtop, c_rbot = ref_top_xy, ref_bot_xy
                    c_hy, c_hslope, c_vp = geometry.horizon_line_y, geometry.horizon_slope, geometry.vertical_vanishing_point
                c_hy_used = c_hy
                d_br_check = float(c_rbot[1] - c_hy)
                d_bp_check = float(c_pbot[1] - c_hy)
                if d_br_check > 10.0 and d_bp_check > 10.0:
                    crim_z_ratio = float(d_br_check / d_bp_check)
                    cross_val_report["criminisi_z_ratio"] = round(crim_z_ratio, 4)
                h_crim_probe = criminisi_single_view_height(
                    person_top=c_ptop,
                    person_bottom=c_pbot,
                    ref_top=c_rtop,
                    ref_bottom=c_rbot,
                    ref_height_cm=reference.known_height_cm,
                    horizon_y=c_hy,
                    horizon_slope=c_hslope,
                    vertical_vp=c_vp,
                )
                if h_crim_probe is not None:
                    cross_val_report["criminisi_height_cm"] = round(h_crim_probe, 2)

            # Independent 3-Way Cross-Validation: PnP vs Raw Monocular Depth vs Criminisi (+ Anthropometric Floor Guard)
            floating_feet_conflict = bool(depth.floating_feet_suspected)
            severe_geometry_conflict = (depth.cross_validation_status == "severe_conflict")

            # Check 1: Criminisi floor-assumed depth ratio vs independent raw monocular depth ratio
            mono_informative = depth.cross_validation_status != "monocular_depth_uninformative"
            if (
                crim_z_ratio is not None
                and mono_ratio_for_cv is not None
                and mono_informative
                and not depth.suspended_reference_anomaly
            ):
                crim_vs_mono_gap = (crim_z_ratio - mono_ratio_for_cv) / max(1e-5, crim_z_ratio)
                if crim_z_ratio >= 1.20 and mono_ratio_for_cv <= 1.08 and crim_vs_mono_gap >= 0.16:
                    floating_feet_conflict = True
                    note = (
                        f"三向交叉验证发现脚部悬空/站台阶冲突：Criminisi 地平面深度比={crim_z_ratio:.2f} "
                        f"(推算身高 {h_crim_probe:.1f}cm) 与原始单目深度比={mono_ratio_for_cv:.2f} 方向矛盾 (差 {crim_vs_mono_gap*100:.1f}%)！"
                    )
                    cross_val_report["notes"].append(note)
                    warnings.append(note)
                    if crim_vs_mono_gap >= 0.22 or (h_crim_probe is not None and h_crim_probe > 210.0):
                        severe_geometry_conflict = True

            # Check 2: Anatomical + Coplanar floor-contact sanity guard (independent of monocular depth noise!)
            # If Criminisi inflates height into extreme range (>212 cm and >22% above anthropometric prior)
            # while coplanar scale (Z_p ≈ Z_r) closely agrees with normal anatomy AND foot is well above ref floor line,
            # the floor-contact assumption is physically contradicted (e.g. standing on a step/box at same depth as ruler).
            if (
                not floating_feet_conflict
                and crim_z_ratio is not None
                and crim_z_ratio >= 1.22
                and h_crim_probe is not None
                and h_crim_probe >= 212.0
                and anthro_est is not None
            ):
                crim_vs_anthro = (h_crim_probe - anthro_est) / max(1.0, anthro_est)
                cop_vs_anthro = abs(h_coplanar_probe - anthro_est) / max(1.0, anthro_est)
                mono_not_far = (mono_ratio_for_cv is None) or (mono_ratio_for_cv <= 1.12)
                foot_cliff_detected = (
                    depth.foot_floor_depth_jump is not None and abs(depth.foot_floor_depth_jump) >= 0.22
                )
                if crim_vs_anthro >= 0.22 and cop_vs_anthro <= 0.14 and (mono_not_far or foot_cliff_detected):
                    floating_feet_conflict = True
                    severe_geometry_conflict = True
                    note = (
                        f"三向物理交叉验证拦截脚部非接地异常：Criminisi 推算 {h_crim_probe:.1f}cm（交比深度比 {crim_z_ratio:.2f}）"
                        f"严重偏离人体解剖比例先验 ({anthro_est:.1f}cm, +{crim_vs_anthro*100:.1f}%)，而同深度比例 ({h_coplanar_probe:.1f}cm) 正常，"
                        "表明人物脚底未落在参考地面平面（悬空/站台阶）！"
                    )
                    cross_val_report["notes"].append(note)
                    warnings.append(note)

            if floating_feet_conflict:
                depth.floating_feet_suspected = True
                cross_val_report["floating_feet_suspected"] = True
                depth.cross_validation_status = "severe_conflict" if severe_geometry_conflict else "moderate_conflict"
                cross_val_report["status"] = depth.cross_validation_status
                depth.same_depth_plane = None
                same_plane = False
                if severe_geometry_conflict:
                    fatal_cross_val_rejection = "floating_feet_or_non_floor_contact_contradiction"
            elif severe_geometry_conflict:
                cross_val_report["status"] = "severe_conflict"
                same_plane = False
                fatal_cross_val_rejection = "pnp_monocular_criminisi_physical_contradiction"

            # If severe physical contradiction detected, REJECT output instead of fabricating a false height!
            if fatal_cross_val_rejection is not None:
                q_rej = self.quality.evaluate("rejected", seg, pose, head_foot, reference, geometry, depth, None)
                return PersonMeasurementOutput(
                    person_id=person_id,
                    measurement_mode="rejected",
                    estimated_height_cm=None,
                    prediction_interval_cm=None,
                    confidence=round(q_rej.overall_score, 4),
                    head_top=[round(head_foot.head_top_xy[0], 2), round(head_foot.head_top_xy[1], 2)],
                    foot_bottom=[round(head_foot.foot_bottom_xy[0], 2), round(head_foot.foot_bottom_xy[1], 2)],
                    reference_object=reference.to_dict(),
                    calibration_quality={
                        "has_real_intrinsics": geometry.has_real_intrinsics,
                        "calibration_quality_score": round(geometry.calibration_quality_score, 4),
                        "perspective_quality_score": round(geometry.perspective_quality_score, 4),
                        "camera_height_source": geometry.camera_height_source,
                        "cross_validation": cross_val_report,
                    },
                    measurement_quality=q_rej.to_dict(),
                    warnings=list(dict.fromkeys(warnings)),
                    processing_time_ms=(time.perf_counter() - t0) * 1000.0,
                    measurement_status="rejected",
                    calibration_basis="PnP、原始单目深度与 Criminisi 地平面几何三向交叉验证检测到严重物理矛盾（疑似脚部悬空/站台阶），已安全拒识。",
                    calibration_method="rejected",
                    rejection_reason=fatal_cross_val_rejection,
                    model_confidence=round(model_conf, 4),
                    model_versions=dict(model_versions or {}),
                    error_sources=list(dict.fromkeys(q_rej.reasons + cross_val_report["notes"])),
                    bbox=box.to_dict(),
                    segmentation=seg.to_dict() if seg else None,
                    pose=pose.to_dict(),
                    head_foot_detail=head_foot.to_dict(),
                    depth_analysis=depth.to_dict(),
                    relative_pixel_height=person_h_raw,
                )

            # Estimator A1: Coplanar / Planar Homography Calibrated Scale
            # STRICT GUARD: NEVER use direct pixel ratio if person & reference are NOT verified at the same depth!
            if same_plane and (geometry.suitable_for_metric_measurement or geometry.has_real_intrinsics):
                h_coplanar = h_coplanar_probe
                ref_px_unc_frac = 1.5 / max(10.0, ref_h_rect)
                hf_px_unc_frac = 2.5 / max(30.0, person_h_rect)
                size_unc_frac = max(0.005, 1.0 - reference.size_reliability) * 0.25
                unc_a1 = float(np.clip(h_coplanar * math.hypot(ref_px_unc_frac, hf_px_unc_frac, size_unc_frac), 1.2, 14.0))
                raw_predictions.append(
                    ModelPredictionRecord(
                        estimator_name="coplanar_rectified_reference",
                        mode="reference_calibrated",
                        height_cm=h_coplanar,
                        uncertainty_cm=unc_a1,
                        weight=0.95 * reference.size_reliability * reference.detection_confidence,
                        details={
                            "person_h_rect_px": round(person_h_rect, 2),
                            "ref_h_rect_px": round(ref_h_rect, 2),
                            "ref_known_cm": reference.known_height_cm,
                            "depth_type": depth.depth_type,
                            "camera_height_source": geometry.camera_height_source,
                            "before_rect_cm": round(reference.known_height_cm * (person_h_raw / max(1.0, reference.pixel_height)), 2),
                        },
                    )
                )
                calibration_basis_parts.append(
                    f"同深度平面参照物标定 ({reference.object_type}, 已知高 {reference.known_height_cm:.1f}cm, 深度校验={depth.depth_type})"
                )
                calibrated_usable = True

                # Sub-estimator A1b: Direct planar homography projection ONLY when coplanar guard passes!
                if reference.bbox is not None:
                    lat_dist = abs(box.center[0] - reference.bbox.center[0])
                    hom_ok, _ = CameraGeometryEngine.is_homography_valid_for_person(
                        reference, same_plane, box.width, lat_dist
                    )
                    if hom_ok and reference.homography_matrix is not None:
                        H_ref = np.asarray(reference.homography_matrix, dtype=np.float64)
                        hp_cm = warp_point(head_foot.head_top_xy, H_ref)
                        fp_cm = warp_point(head_foot.foot_bottom_xy, H_ref)
                        h_hom = float(abs(fp_cm[1] - hp_cm[1]))
                        if 50.0 <= h_hom <= 245.0:
                            raw_predictions.append(
                                ModelPredictionRecord(
                                    estimator_name="planar_homography_projection",
                                    mode="reference_calibrated",
                                    height_cm=h_hom,
                                    uncertainty_cm=max(1.5, unc_a1 * 1.15),
                                    weight=0.75 * reference.size_reliability,
                                    details={"lat_dist_px": round(lat_dist, 1)},
                                )
                            )

            # Estimator A2: Criminisi Single-View Metrology (valid ONLY when reference is verified grounded on floor
            # and passed 3-way floating-feet cross-validation!)
            if h_crim_probe is not None and not floating_feet_conflict and depth.cross_validation_status != "severe_conflict":
                unc_crim = float(2.0 if geometry.has_real_intrinsics else 4.8)
                if not same_plane:
                    unc_crim += 1.2
                raw_predictions.append(
                    ModelPredictionRecord(
                        estimator_name="criminisi_single_view_metrology",
                        mode="reference_calibrated",
                        height_cm=h_crim_probe,
                        uncertainty_cm=unc_crim,
                        weight=0.92 * geometry.perspective_quality_score * reference.size_reliability * reference.ground_contact_confidence,
                        details={"horizon_y": round(float(c_hy_used or 0.0), 2), "rectified_frame": rect_H is not None},
                    )
                )
                calibration_basis_parts.append("Criminisi 单视图地平面交比几何标定（消除同地平面深度差）")
                calibrated_usable = True

            # Estimator A3: Metric / solvePnP Depth-Ratio Compensated Scaling
            # PHASE 02.1 / 02.2 STRICT PHYSICS GUARD:
            # NEVER apply affine relative inverse depth (`relative_affine_inverse`), unverified solvePnP,
            # or floor-assumed PnP ratio when floating-feet / cross-validation conflict is active!
            if (
                depth.depth_ratio_person_to_ref is not None
                and not same_plane
                and not floating_feet_conflict
                and depth.cross_validation_status != "severe_conflict"
            ):
                z_ratio = depth.depth_ratio_person_to_ref
                is_metric_depth = depth.depth_type == "metric_meters"
                is_verified_pnp = (
                    depth.depth_type == "solvepnp_3d"
                    and reference.reference_pose_valid
                    and geometry.camera_height_source != "unknown"
                    and not geometry.ground_plane_uncertain
                )
                if (is_metric_depth or is_verified_pnp) and not depth.suspended_reference_anomaly:
                    h_depth_comp = float(reference.known_height_cm * (person_h_rect / max(1.0, ref_h_rect)) * z_ratio)
                    cross_val_report["pnp_compensated_height_cm"] = round(h_depth_comp, 2)
                    # Cross-check PnP-compensated height vs Criminisi height when both exist
                    if h_crim_probe is not None and abs(h_depth_comp - h_crim_probe) / max(1.0, h_crim_probe) > 0.12:
                        depth.cross_validation_status = "moderate_conflict"
                        cross_val_report["status"] = "moderate_conflict"
                        note = (
                            f"PnP 深度补偿 ({h_depth_comp:.1f}cm) 与 Criminisi ({h_crim_probe:.1f}cm) 偏差超 12%，"
                            "已降低测量可信等级。"
                        )
                        cross_val_report["notes"].append(note)
                        warnings.append(note)
                    unc_dc = float(np.clip(2.8 + 14.0 * disc, 2.8, 14.0))
                    raw_predictions.append(
                        ModelPredictionRecord(
                            estimator_name=f"depth_compensated_{depth.depth_type}",
                            mode="reference_calibrated",
                            height_cm=h_depth_comp,
                            uncertainty_cm=unc_dc,
                            weight=0.78 * depth.depth_confidence * reference.size_reliability,
                            details={
                                "depth_type": depth.depth_type,
                                "depth_ratio_Zp_over_Zr": round(z_ratio, 4),
                                "raw_monocular_depth_ratio": round(depth.raw_monocular_depth_ratio, 4) if depth.raw_monocular_depth_ratio is not None else None,
                                "depth_discrepancy_ratio": round(disc, 4),
                                "camera_height_source": geometry.camera_height_source,
                            },
                        )
                    )
                    calibration_basis_parts.append(
                        f"{depth.depth_type} 深度比补偿标定 (Z_p/Z_r={z_ratio:.2f})"
                    )
                    calibrated_usable = True
                elif not calibrated_usable:
                    warnings.append(
                        f"拒绝使用非公制相对逆深度或未核验几何直接缩放标定（depth_type={depth.depth_type}, "
                        f"camera_height_source={geometry.camera_height_source}, suspended_anomaly={depth.suspended_reference_anomaly}, "
                        f"深度差={disc*100:.1f}%）；缺少同平面确认、可靠地面坐标或公制深度约束，已降级为 B 模式估算！"
                    )

        # --- Track C: Uncalibrated AI Visual Estimators (always computed as audit baseline or fallback) ---
        # Estimator C1: Metric Monocular Depth Pinhole Projection (only when metric depth is available)
        if depth.is_metric_depth and depth.person_median_depth and geometry.focal_length_px:
            h_metric_d = float((person_h_rect * depth.person_median_depth / geometry.focal_length_px) * 100.0)
            if 50.0 <= h_metric_d <= 245.0:
                raw_predictions.append(
                    ModelPredictionRecord(
                        estimator_name="metric_depth_pinhole_prior",
                        mode="ai_visual_estimation",
                        height_cm=h_metric_d,
                        uncertainty_cm=9.5 if not geometry.has_real_intrinsics else 6.5,
                        weight=0.75,
                        details={"z_metric_m": round(depth.person_median_depth, 3), "focal_px": round(geometry.focal_length_px, 1)},
                    )
                )

        # Estimator C2: Anthropometric Cranial & Skeletal Proportions Visual Prior
        if anthro_est is not None:
            raw_predictions.append(
                ModelPredictionRecord(
                    estimator_name="anthropometric_visual_prior",
                    mode="ai_visual_estimation",
                    height_cm=anthro_est,
                    uncertainty_cm=anthro_unc,
                    weight=0.50,
                    details=anthro_detail,
                )
            )

        # --- Multi-Model Fusion (conflict-aware, zero naive averaging!) ---
        fusion_trace = self.fusion.fuse_height_predictions(raw_predictions)

        # Determine final strict mode (NEVER disguise Mode C as Mode A!)
        if calibrated_usable and any(r.accepted and r.mode == "reference_calibrated" for r in fusion_trace.raw_predictions):
            final_mode = "reference_calibrated"
            status = "measured"
            cal_basis = "；".join(calibration_basis_parts)
            ai_disclaimer = None
        elif fusion_trace.fused_height_cm is not None:
            final_mode = "ai_visual_estimation"
            status = "estimated_only"
            cal_basis = "无可靠物理参照物或深度平面不可标定，基于人体比例统计先验与单目视觉特征进行估算。"
            ai_disclaimer = (
                "【AI视觉估算提示】当前结果属于基于人体视觉特征与统计先验的 B 模式估算，未经物理尺寸标定，"
                "受个体头身比差异、相机焦距未知和视角影响较大，不适合作为精确测量依据！"
            )
            warnings.append("当前为 B 模式 AI 视觉估算，未经过真实物理参照物标定。")
        else:
            final_mode = "rejected"
            status = "rejected"
            cal_basis = "所有模型预测均被异常检测机制剔除或无效。"
            ai_disclaimer = None

        est_h = fusion_trace.fused_height_cm
        est_unc = fusion_trace.fused_uncertainty_cm or 8.0

        # Apply optional shoe-sole compensation note
        if est_h is not None and head_foot.shoes_detected and head_foot.estimated_sole_thickness_cm > 0:
            if self.subtract_shoe_sole:
                est_h = float(est_h - head_foot.estimated_sole_thickness_cm)
                cal_basis += f"（已扣除估计鞋底厚度 {head_foot.estimated_sole_thickness_cm:.1f}cm）"
            else:
                error_sources.append(
                    f"检测到人物穿鞋（估计鞋底增高约 {head_foot.estimated_sole_thickness_cm:.1f}cm），当前输出为含鞋身高。"
                )

        if pose.posture_penalty_cm != 0.0:
            error_sources.append(f"站姿偏差（{pose.posture}）预计引入约 {abs(pose.posture_penalty_cm):.1f}cm 误差。")
        if head_foot.hat_detected:
            error_sources.append("佩戴帽子/头饰导致颅顶位置存在补偿误差。")
        if not geometry.has_real_intrinsics:
            error_sources.append("缺少真实相机内参标定文件，透视几何存在不确定性。")
        if reference is not None and reference.size_reliability < 0.85:
            error_sources.append(f"参照物 ({reference.object_type}) 自身物理尺寸存在个体差异。")
        if depth.depth_discrepancy_ratio > 0.08:
            error_sources.append(f"人物与参照物存在 {depth.depth_discrepancy_ratio*100:.1f}% 深度偏差。")

        # Quality assessment from real algorithmic metrics
        quality_eval = self.quality.evaluate(
            measurement_mode=final_mode,
            seg=seg,
            pose=pose,
            head_foot=head_foot,
            reference=reference,
            geometry=geometry,
            depth=depth,
            fusion=fusion_trace,
        )

        # Use Conformal Calibrator when fitted on validation split (statistically calibrated 95% CI);
        # otherwise use conservative geometric propagation interval (explicitly flagged uncalibrated!).
        if est_h is not None and self.conformal_calibrator is not None and self.conformal_calibrator.is_fitted and final_mode == "reference_calibrated":
            pred_interval = self.conformal_calibrator.predict_interval(est_h, est_unc)
        else:
            interval_half = float(max(2.5, 1.96 * est_unc * (1.45 - 0.35 * quality_eval.overall_score)))
            if final_mode == "ai_visual_estimation":
                interval_half = max(interval_half, 11.0)
            pred_interval = (
                (round(est_h - interval_half, 2), round(est_h + interval_half, 2))
                if est_h is not None
                else None
            )

        accepted_names = [r.estimator_name for r in fusion_trace.raw_predictions if r.accepted]
        cal_method_str = "+".join(accepted_names) if accepted_names else final_mode

        # Before-vs-after perspective correction summary
        before_rect_cm = None
        if reference is not None and reference.known_height_cm and reference.pixel_height > 5.0 and depth.same_depth_plane:
            before_rect_cm = round(float(reference.known_height_cm * (person_h_raw / reference.pixel_height)), 2)

        return PersonMeasurementOutput(
            person_id=person_id,
            measurement_mode=final_mode,
            estimated_height_cm=round(est_h, 2) if est_h is not None else None,
            prediction_interval_cm=pred_interval,
            confidence=round(quality_eval.overall_score, 4),
            head_top=[round(head_foot.head_top_xy[0], 2), round(head_foot.head_top_xy[1], 2)],
            foot_bottom=[round(head_foot.foot_bottom_xy[0], 2), round(head_foot.foot_bottom_xy[1], 2)],
            reference_object=reference.to_dict() if reference else None,
            calibration_quality={
                "has_real_intrinsics": geometry.has_real_intrinsics,
                "calibration_quality_score": round(geometry.calibration_quality_score, 4),
                "perspective_quality_score": round(geometry.perspective_quality_score, 4),
                "perspective_rectification_applied": geometry.perspective_rectification_applied,
                "camera_height_source": geometry.camera_height_source,
                "estimated_camera_height_m": geometry.estimated_camera_height_m,
                "ground_plane_uncertain": geometry.ground_plane_uncertain,
                "reference_is_grounded": reference.is_grounded_on_floor if reference else None,
                "reference_pose_valid": reference.reference_pose_valid if reference else None,
                "cross_validation": cross_val_report,
                "conformal_interval_calibrated": bool(self.conformal_calibrator and self.conformal_calibrator.is_fitted),
                "before_rectification_cm": before_rect_cm,
                "after_rectification_cm": round(est_h, 2) if (final_mode == "reference_calibrated" and est_h) else None,
                "uncertainty_note": geometry.geometry_uncertainty_note,
            },
            measurement_quality=quality_eval.to_dict(),
            warnings=list(dict.fromkeys(warnings)),
            processing_time_ms=(time.perf_counter() - t0) * 1000.0,
            measurement_status=status,
            calibration_basis=cal_basis,
            calibration_method=cal_method_str,
            rejection_reason=None if final_mode != "rejected" else "fusion_rejected_no_valid_estimators",
            model_confidence=round(model_conf, 4),
            model_versions=dict(model_versions or {}),
            error_sources=list(dict.fromkeys(error_sources)),
            ai_estimation_disclaimer=ai_disclaimer,
            bbox=box.to_dict(),
            segmentation=seg.to_dict() if seg else None,
            pose=pose.to_dict(),
            head_foot_detail=head_foot.to_dict(),
            depth_analysis=depth.to_dict(),
            fusion_trace=fusion_trace.to_dict(),
            relative_pixel_height=person_h_raw,
        )

    @staticmethod
    def _estimate_anthropometric_visual_prior(
        pose: PoseAnalysisResult,
        head_foot: HeadFootLocalization,
        person_h_px: float,
    ) -> Tuple[Optional[float], float, Dict[str, Any]]:
        """Uncalibrated Mode-C estimator from head-to-stature & limb proportions (adult statistical prior)."""
        kps = pose.keypoints
        if person_h_px < 40.0 or head_foot.head_top_xy is None:
            return None, 15.0, {}

        # Adult cranial height (crown to chin/eye) has much smaller population CV (~5%) than total height:
        # Mean crown-to-eye distance in adults ~ 11.2 cm; crown-to-shoulder ~ 30.2 cm.
        estimates: List[float] = []
        details: Dict[str, Any] = {}

        eyes = [kps[n] for n in ("left_eye", "right_eye") if n in kps and kps[n].confidence >= 0.30]
        shoulders = [kps[n] for n in ("left_shoulder", "right_shoulder") if n in kps and kps[n].confidence >= 0.30]
        hips = [kps[n] for n in ("left_hip", "right_hip") if n in kps and kps[n].confidence >= 0.30]

        if eyes:
            eye_y = float(np.mean([e.y for e in eyes]))
            crown_to_eye = eye_y - head_foot.head_top_xy[1]
            if 0.035 * person_h_px <= crown_to_eye <= 0.11 * person_h_px:
                # Head-body ratio prior: typical adult head-to-eye is ~11.2cm, scaled mildly with observed ratio
                h_from_head = 11.2 * (person_h_px / crown_to_eye)
                h_from_head = float(np.clip(h_from_head, 125.0, 215.0))
                estimates.append(h_from_head)
                details["crown_to_eye_px"] = round(crown_to_eye, 2)
                details["head_ratio_est_cm"] = round(h_from_head, 2)

        if shoulders:
            sh_y = float(np.mean([s.y for s in shoulders]))
            crown_to_sh = sh_y - head_foot.head_top_xy[1]
            if 0.12 * person_h_px <= crown_to_sh <= 0.25 * person_h_px:
                # Mean adult crown-to-acromion vertical drop ~ 30.5 cm
                h_from_sh = 30.5 * (person_h_px / crown_to_sh)
                h_from_sh = float(np.clip(h_from_sh, 130.0, 210.0))
                estimates.append(h_from_sh)
                details["crown_to_shoulder_px"] = round(crown_to_sh, 2)
                details["shoulder_ratio_est_cm"] = round(h_from_sh, 2)

        if shoulders and hips:
            sh_y = float(np.mean([s.y for s in shoulders]))
            hip_y = float(np.mean([hp.y for hp in hips]))
            torso_px = hip_y - sh_y
            leg_ratio = (head_foot.foot_bottom_xy[1] - hip_y) / max(1.0, person_h_px) if head_foot.foot_bottom_xy else 0.5
            details["leg_to_height_ratio"] = round(leg_ratio, 4)
            if torso_px > 10.0:
                details["torso_to_height_ratio"] = round(torso_px / person_h_px, 4)

        if not estimates:
            return None, 15.0, details

        # Regularize toward population prior (169.5 cm) so noisy single-image proportions don't explode
        raw_med = float(np.median(estimates))
        shrunk = 0.65 * raw_med + 0.35 * 169.5
        return float(shrunk), 9.5, details


def build_multi_person_comparison(
    persons: List[PersonMeasurementOutput],
    geometry: Optional[CameraGeometryResult] = None,
) -> Dict[str, Any]:
    """Build depth-aware multi-person height ranking and pairwise comparison table.

    STRICT RULE: NEVER rank true physical heights by raw pixel height when people are
    at different depths or lack reliable perspective/depth calibration!
    """
    if not persons:
        return {"person_count": 0, "comparison_type": "none", "ranking": [], "pairwise_differences": []}

    # Inspect whether all persons have calibrated heights OR reliable depth-corrected comparability
    calibrated_persons = [p for p in persons if p.measurement_mode in ("reference_calibrated", "multiview_geometry") and p.estimated_height_cm is not None]

    # Check depth variation across people
    depths = [
        p.depth_analysis["person_median_depth"]
        for p in persons
        if p.depth_analysis and p.depth_analysis.get("person_median_depth") is not None
    ]
    depth_spread = 0.0
    if len(depths) >= 2 and max(depths) > 1e-5:
        depth_spread = float((max(depths) - min(depths)) / max(depths))

    warnings: List[str] = []
    if len(calibrated_persons) == len(persons) and len(persons) >= 1:
        comparison_type = "calibrated_real_height_cm"
        unit = "cm"
        ranking = sorted(
            [
                {
                    "person_id": p.person_id,
                    "value": p.estimated_height_cm,
                    "unit": "cm",
                    "measurement_mode": p.measurement_mode,
                    "confidence": p.confidence,
                    "relative_pixel_height": p.relative_pixel_height,
                    "person_depth": p.depth_analysis.get("person_median_depth") if p.depth_analysis else None,
                }
                for p in persons
            ],
            key=lambda item: item["value"] or 0.0,
            reverse=True,
        )
        if depth_spread > 0.10:
            warnings.append(
                f"画面中人物距离相机存在差异（深度跨度 {depth_spread*100:.1f}%），已优先结合透视/深度标定计算真实身高，而非直接按像素高度排序。"
            )
    else:
        # Cannot reliably eliminate perspective/depth across all people -> MUST mark as relative image height!
        comparison_type = "relative_image_pixel_height"
        unit = "px"
        warnings.append(
            "无法对画面中所有人物可靠消除相机距离与透视影响！以下排序仅反映【画面相对像素高度】，绝不代表真实物理身高排名！"
        )
        if depth_spread > 0.08:
            warnings.append(
                f"检测到多人处于不同相机深度（相对深度差异 {depth_spread*100:.1f}%），近大远小效应显著。"
            )
        ranking = sorted(
            [
                {
                    "person_id": p.person_id,
                    "value": round(p.relative_pixel_height, 2),
                    "unit": "px",
                    "estimated_height_cm_uncalibrated": p.estimated_height_cm,
                    "measurement_mode": p.measurement_mode,
                    "confidence": p.confidence,
                    "person_depth": p.depth_analysis.get("person_median_depth") if p.depth_analysis else None,
                }
                for p in persons
            ],
            key=lambda item: item["value"] or 0.0,
            reverse=True,
        )

    for rank_idx, item in enumerate(ranking, start=1):
        item["rank"] = rank_idx

    pairwise: List[Dict[str, Any]] = []
    for i in range(len(ranking)):
        for j in range(i + 1, len(ranking)):
            a, b = ranking[i], ranking[j]
            diff = round(float((a["value"] or 0.0) - (b["value"] or 0.0)), 2)
            pairwise.append(
                {
                    "person_a": a["person_id"],
                    "person_b": b["person_id"],
                    "difference": diff,
                    "unit": unit,
                    "comparison_type": comparison_type,
                }
            )

    return {
        "person_count": len(persons),
        "comparison_type": comparison_type,
        "is_real_metric_ranking": comparison_type == "calibrated_real_height_cm",
        "unit": unit,
        "depth_spread_ratio": round(depth_spread, 4),
        "ranking": ranking,
        "pairwise_differences": pairwise,
        "warnings": warnings,
    }
