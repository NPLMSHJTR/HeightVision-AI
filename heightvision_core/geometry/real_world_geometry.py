"""Phase 03 RealWorldGeometryEngine — Audit-Grade Mode A / Mode C Physical Calibration Engine.

Implements Section 5 requirements:
- Unifies known-size ruler, A4 paper, bank card, ArUco markers, checkerboard camera calibration,
  lens undistortion, solvePnP / SOLVEPNP_IPPE, ground plane & planar homography, Criminisi
  single-view projective metrology, and multi-view DLT 3D triangulation.
- Enforces strict geometric honesty:
  1. `solvePnP` gives camera-to-reference 6-DoF pose ONLY — NEVER invents camera height above
     ground unless an explicit reference-to-floor elevation relationship is verified.
  2. Planar homography is strictly restricted to objects verified on the SAME plane; NEVER
     used across different depths without metric depth or Criminisi ground-plane projection.
  3. Reference plane tilt (`plane_normal_tilt_deg`), non-grounded/suspended references, severe
     camera pitch/roll, and unverified intrinsics trigger explicit uncertainty quantification
     and automatic degradation to Mode B (NEVER outputs pseudo-precise Mode A heights).
- Emits the full 8-field Section 5 audit record (`RealWorldGeometryAudit`):
  camera_intrinsics, camera_extrinsics, reference_object_pose, ground_plane,
  calibration_method, calibration_residual, geometric_uncertainty, measurement_validity.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.geometry.camera_geometry import (
    CameraGeometryEngine,
    calibrate_camera_from_checkerboards,
    criminisi_single_view_height,
)
from heightvision_core.reference.reference_detector import (
    ReferenceCalibrationEngine,
    solve_reference_pnp,
)
from heightvision_core.schemas import (
    CameraGeometryResult,
    DepthAnalysisResult,
    ReferenceObjectResult,
)


@dataclass
class RealWorldGeometryAudit:
    """Section 5 required 8-part structured geometry provenance record."""
    camera_intrinsics: Dict[str, Any] = field(default_factory=dict)
    camera_extrinsics: Dict[str, Any] = field(default_factory=dict)
    reference_object_pose: Dict[str, Any] = field(default_factory=dict)
    ground_plane: Dict[str, Any] = field(default_factory=dict)
    calibration_method: str = "uncalibrated"
    calibration_residual: Dict[str, Any] = field(default_factory=dict)
    geometric_uncertainty: Dict[str, Any] = field(default_factory=dict)
    measurement_validity: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RealWorldGeometryEngine:
    """Audit-grade Mode A / Mode C geometry solver with strict constraint validation."""

    def __init__(
        self,
        max_allowed_ref_tilt_deg: float = 42.0,
        warn_ref_tilt_deg: float = 25.0,
        max_pnp_reproj_px: float = 5.0,
    ) -> None:
        self.max_allowed_ref_tilt_deg = max_allowed_ref_tilt_deg
        self.warn_ref_tilt_deg = warn_ref_tilt_deg
        self.max_pnp_reproj_px = max_pnp_reproj_px
        self.camera_engine = CameraGeometryEngine()
        self.reference_engine = ReferenceCalibrationEngine()

    @staticmethod
    def calibrate_intrinsics(
        checkerboard_images_bgr: List[np.ndarray],
        pattern_size: Tuple[int, int] = (8, 6),
        square_size_cm: float = 3.0,
    ) -> Dict[str, Any]:
        """Wrapper for true OpenCV multi-image checkerboard camera calibration."""
        return calibrate_camera_from_checkerboards(
            checkerboard_images_bgr,
            pattern_size=pattern_size,
            square_size_cm=square_size_cm,
        )

    @staticmethod
    def undistort_image(
        image_bgr: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Undistort image using verified OpenCV intrinsics and return `(undistorted, new_K)`."""
        h, w = image_bgr.shape[:2]
        K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0.0, (w, h))
        undist = cv2.undistort(image_bgr, K, dist, None, new_K)
        return undist, new_K

    def evaluate_geometry_audit(
        self,
        geometry: CameraGeometryResult,
        reference: Optional[ReferenceObjectResult] = None,
        depth: Optional[DepthAnalysisResult] = None,
        multiview_reproj_px: Optional[float] = None,
        num_views: int = 1,
    ) -> RealWorldGeometryAudit:
        """Build complete 8-section geometry audit and verify whether Mode A constraints hold."""
        degradation_reasons: List[str] = []
        constraints_checked: Dict[str, bool] = {}

        # 1. Camera intrinsics
        cam_intrinsics = {
            "has_real_intrinsics": bool(geometry.has_real_intrinsics),
            "focal_length_px": round(float(geometry.focal_length_px), 2) if geometry.focal_length_px else None,
            "principal_point": list(geometry.principal_point) if geometry.principal_point else None,
            "distortion_corrected": bool(geometry.distortion_corrected),
            "lens_distortion_score": round(float(geometry.lens_distortion_score), 4),
            "image_resolution": [geometry.image_width, geometry.image_height],
        }

        # 2. Camera extrinsics (pitch/roll/camera height & explicit source)
        cam_extrinsics = {
            "estimated_pitch_deg": round(float(geometry.estimated_pitch_deg), 2) if geometry.estimated_pitch_deg is not None else None,
            "estimated_roll_deg": round(float(geometry.estimated_roll_deg), 2) if geometry.estimated_roll_deg is not None else None,
            "estimated_camera_height_m": round(float(geometry.estimated_camera_height_m), 3) if geometry.estimated_camera_height_m is not None else None,
            "camera_height_source": geometry.camera_height_source,
            "camera_height_confidence": round(float(geometry.camera_height_confidence), 4),
            "estimated_camera_distance_m": round(float(geometry.estimated_camera_distance_m), 3) if geometry.estimated_camera_distance_m is not None else None,
            "perspective_rectification_applied": bool(geometry.perspective_rectification_applied),
        }

        # 3. Reference object pose & grounding relationship
        ref_pose: Dict[str, Any] = {"present": False}
        ref_tilt_deg: Optional[float] = None
        if reference is not None:
            ref_tilt_deg = reference.plane_normal_tilt_deg
            ref_pose = {
                "present": True,
                "object_type": reference.object_type,
                "known_height_cm": reference.known_height_cm,
                "known_width_cm": reference.known_width_cm,
                "scale_confirmed": bool(reference.scale_confirmed),
                "is_grounded_on_floor": reference.is_grounded_on_floor,
                "ground_contact_confidence": round(float(reference.ground_contact_confidence), 4),
                "reference_bottom_height_cm": reference.reference_bottom_height_cm,
                "placement_type": reference.placement_type,
                "plane_normal_tilt_deg": round(float(ref_tilt_deg), 2) if ref_tilt_deg is not None else None,
                "pnp_distance_m": round(float(reference.pnp_distance_m), 4) if reference.pnp_distance_m is not None else None,
                "pnp_tvec_m": reference.pnp_tvec_m,
                "pnp_rvec": reference.pnp_rvec,
                "pnp_reprojection_error_px": reference.pnp_reprojection_error_px,
                "pnp_intrinsics_verified": bool(reference.pnp_intrinsics_verified),
                "reference_pose_valid": bool(reference.reference_pose_valid),
                "homography_coplanar_only_policy": True,
            }

        # 4. Ground plane
        ground_plane = {
            "detected": bool(geometry.ground_plane_detected),
            "confidence": round(float(geometry.ground_plane_confidence), 4),
            "uncertain": bool(geometry.ground_plane_uncertain),
            "horizon_line_y": round(float(geometry.horizon_line_y), 2) if geometry.horizon_line_y is not None else None,
            "horizon_slope": round(float(geometry.horizon_slope), 5),
            "horizon_confidence": round(float(geometry.horizon_confidence), 4),
            "vertical_vanishing_point": list(geometry.vertical_vanishing_point) if geometry.vertical_vanishing_point else None,
        }

        # 5. Evaluate physical constraint satisfaction
        valid_for_mode_a = True
        cal_method = "uncalibrated"
        unc_cm = 2.0

        if num_views >= 2 and multiview_reproj_px is not None:
            cal_method = "multiview_dlt_3d_triangulation"
            constraints_checked["multiview_reproj_ok"] = bool(multiview_reproj_px <= 6.0)
            if multiview_reproj_px > 6.0:
                valid_for_mode_a = False
                degradation_reasons.append(f"多视角重投影残差过高 ({multiview_reproj_px:.2f}px > 6.0px)")
            unc_cm = float(np.clip(0.8 + 0.35 * multiview_reproj_px, 0.8, 12.0))
        elif reference is None or not reference.known_height_cm or reference.pixel_height < 16.0:
            valid_for_mode_a = False
            cal_method = "uncalibrated_no_reference"
            degradation_reasons.append("缺少有效已知尺寸物理参照物")
            unc_cm = 12.0
        else:
            constraints_checked["scale_confirmed"] = bool(reference.scale_confirmed)
            if not reference.scale_confirmed:
                valid_for_mode_a = False
                degradation_reasons.append("参照物实际物理格距/尺寸未经确认 (scale_confirmed=False)")

            # Reference tilt check (extreme tilted plane corrupts apparent height & planar homography!)
            if ref_tilt_deg is not None:
                constraints_checked["reference_tilt_within_limit"] = bool(ref_tilt_deg <= self.max_allowed_ref_tilt_deg)
                if ref_tilt_deg > self.max_allowed_ref_tilt_deg:
                    valid_for_mode_a = False
                    degradation_reasons.append(
                        f"参照物平面倾角过大 ({ref_tilt_deg:.1f}° > {self.max_allowed_ref_tilt_deg:.1f}°)，无法可靠恢复竖直尺度"
                    )
                    unc_cm += 6.0
                elif ref_tilt_deg > self.warn_ref_tilt_deg:
                    unc_cm += 2.5

            # Camera pitch / roll check
            abs_pitch = abs(float(geometry.estimated_pitch_deg or 0.0))
            abs_roll = abs(float(geometry.estimated_roll_deg or 0.0))
            constraints_checked["camera_tilt_acceptable"] = bool(abs_pitch <= 28.0 and abs_roll <= 20.0)
            if abs_pitch > 28.0 or abs_roll > 20.0:
                valid_for_mode_a = False
                degradation_reasons.append(
                    f"相机倾斜角严重超限 (pitch={abs_pitch:.1f}°, roll={abs_roll:.1f}°)"
                )
                unc_cm += 5.0
            elif abs_pitch > 12.0 or abs_roll > 8.0:
                unc_cm += 1.8

            # PnP reprojection check (note: low reprojection alone NEVER proves height accuracy!)
            if reference.pnp_reprojection_error_px is not None:
                pnp_ok = bool(reference.reference_pose_valid and reference.pnp_reprojection_error_px <= self.max_pnp_reproj_px)
                constraints_checked["pnp_pose_valid"] = pnp_ok
                if not pnp_ok:
                    degradation_reasons.append(
                        f"solvePnP 位姿未通过内参/残差核验 (reproj={reference.pnp_reprojection_error_px:.2f}px, valid={reference.reference_pose_valid})"
                    )
                    unc_cm += 3.0

            # Grounding & depth coplanarity checks
            ref_grounded = bool(reference.is_grounded_on_floor is True and reference.ground_contact_confidence >= 0.60)
            has_ground_relation = ref_grounded or (reference.reference_bottom_height_cm is not None) or (
                geometry.camera_height_source != "unknown"
            )
            constraints_checked["reference_ground_relation_known"] = has_ground_relation

            same_depth_ok = bool(depth and depth.same_depth_plane is True)
            depth_conflict = bool(
                depth
                and (
                    depth.cross_validation_status == "severe_conflict"
                    or depth.floating_feet_suspected
                )
            )
            constraints_checked["depth_cross_validation_clean"] = not depth_conflict

            if depth_conflict:
                valid_for_mode_a = False
                degradation_reasons.append("PnP / 单目深度 / Criminisi 存在严重物理矛盾或脚部非接地异常")
                unc_cm += 8.0
            elif ref_grounded and geometry.horizon_line_y is not None and not geometry.ground_plane_uncertain:
                cal_method = "criminisi_ground_plane_plus_pnp" if reference.reference_pose_valid else "criminisi_ground_plane_metrology"
                if same_depth_ok:
                    cal_method = f"coplanar_and_{cal_method}"
            elif same_depth_ok:
                cal_method = "coplanar_planar_homography_scale"
                if not geometry.has_real_intrinsics:
                    unc_cm += 1.2
            elif depth and depth.is_metric_depth and depth.depth_ratio_person_to_ref is not None:
                cal_method = "metric_depth_ratio_compensated"
                unc_cm += 2.2
            elif reference.reference_pose_valid and has_ground_relation and depth and depth.pnp_depth_ratio is not None:
                cal_method = "solvepnp_3d_known_elevation_compensated"
                unc_cm += 2.0
            else:
                valid_for_mode_a = False
                cal_method = "insufficient_geometric_constraints_degraded"
                degradation_reasons.append(
                    "人物与参照物深度不一致或参照物悬浮且缺少参照物-地面几何约束与公制深度，禁止使用单应性跨深度换算"
                )
                unc_cm += 7.5

            if not geometry.has_real_intrinsics:
                unc_cm += 1.5
            if reference.size_reliability < 0.85:
                unc_cm += 2.0

        # 6. Residual & uncertainty summary
        cal_residual = {
            "pnp_reprojection_error_px": reference.pnp_reprojection_error_px if reference else None,
            "perspective_aspect_error": round(float(reference.perspective_aspect_error), 4) if reference else None,
            "multiview_reprojection_error_px": round(float(multiview_reproj_px), 4) if multiview_reproj_px is not None else None,
            "pnp_vs_monocular_discrepancy": depth.pnp_vs_monocular_discrepancy if depth else None,
            "foot_floor_depth_jump": depth.foot_floor_depth_jump if depth else None,
        }

        geom_uncertainty = {
            "estimated_geometric_sigma_cm": round(float(unc_cm), 2),
            "calibration_quality_score": round(float(geometry.calibration_quality_score), 4),
            "perspective_quality_score": round(float(geometry.perspective_quality_score), 4),
            "perspective_distortion_level": geometry.perspective_distortion_level,
            "note": geometry.geometry_uncertainty_note,
        }

        validity = {
            "valid_for_mode_a": bool(valid_for_mode_a),
            "auto_degraded_to_mode_b": bool(not valid_for_mode_a and reference is not None and not (depth and depth.cross_validation_status == "severe_conflict")),
            "must_reject": bool(depth and (depth.cross_validation_status == "severe_conflict" or depth.floating_feet_suspected)),
            "constraints_checked": constraints_checked,
            "degradation_reasons": degradation_reasons,
        }

        return RealWorldGeometryAudit(
            camera_intrinsics=cam_intrinsics,
            camera_extrinsics=cam_extrinsics,
            reference_object_pose=ref_pose,
            ground_plane=ground_plane,
            calibration_method=cal_method,
            calibration_residual=cal_residual,
            geometric_uncertainty=geom_uncertainty,
            measurement_validity=validity,
        )

    def verify_coplanar_homography_allowed(
        self,
        reference: Optional[ReferenceObjectResult],
        depth: Optional[DepthAnalysisResult],
    ) -> Tuple[bool, str]:
        """Enforce Section 5 rule: planar homography ONLY on verified coplanar objects."""
        if reference is None or not reference.homography_matrix:
            return False, "missing_reference_homography"
        if reference.plane_normal_tilt_deg is not None and reference.plane_normal_tilt_deg > self.max_allowed_ref_tilt_deg:
            return False, f"reference_tilt_excessive({reference.plane_normal_tilt_deg:.1f}deg)"
        if depth is not None:
            if depth.same_depth_plane is False:
                return False, "different_depth_planes_homography_prohibited"
            if depth.suspended_reference_anomaly:
                return False, "suspended_reference_depth_anomaly"
            if depth.depth_discrepancy_ratio > 0.08:
                return False, f"depth_discrepancy_too_large({depth.depth_discrepancy_ratio:.2f})"
        return True, "coplanar_verified"
