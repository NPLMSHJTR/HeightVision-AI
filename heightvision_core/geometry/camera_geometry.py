"""Professional Camera Geometry & Perspective Rectification Module.

Implements:
1. OpenCV Camera Calibration (multi-image checkerboard calibration + EXIF intrinsics parsing)
2. Lens distortion analysis & undistortion (`cv2.undistort`)
3. Architectural vertical & horizontal line extraction (excluding foreground persons)
4. RANSAC Vertical Vanishing Point & Horizon Line estimation
5. Camera pitch, roll, camera height, and distance estimation
6. Ground plane estimation from standing foot contact points & vanishing geometry
7. Perspective homography rectification (warped image + coordinate projection)
8. Criminisi Single-View Metrology projective height calculation across depths on a shared ground plane

Honesty guarantee: When true camera intrinsics are absent or scene geometry cannot be reliably
recovered, explicitly flags uncertainty and NEVER pretends real calibration succeeded.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.schemas import CameraGeometryResult, ReferenceObjectResult


def warp_point(pt: Tuple[float, float], H: np.ndarray) -> Tuple[float, float]:
    """Project a 2D pixel coordinate through a 3x3 homography matrix."""
    v = np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    w = H @ v
    if abs(w[2]) < 1e-9:
        return pt
    return (float(w[0] / w[2]), float(w[1] / w[2]))


def calibrate_camera_from_checkerboards(
    images_bgr: List[np.ndarray],
    pattern_size: Tuple[int, int] = (8, 6),
    square_size_cm: float = 3.0,
) -> Dict[str, Any]:
    """Run true OpenCV multi-view camera calibration (`cv2.calibrateCamera`)."""
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2) * float(square_size_cm)

    objpoints: List[np.ndarray] = []
    imgpoints: List[np.ndarray] = []
    img_shape: Optional[Tuple[int, int]] = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    for img in images_bgr:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_shape = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if found and corners is not None:
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(refined)

    if len(objpoints) < 3 or img_shape is None:
        return {
            "calibrated": False,
            "valid_frames": len(objpoints),
            "error": "需要至少 3 张不同视角的清晰棋盘格标定图才能可靠求解相机内参和畸变系数。",
        }

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
    return {
        "calibrated": True,
        "valid_frames": len(objpoints),
        "reprojection_error_px": round(float(rms), 4),
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.flatten().tolist(),
        "focal_length_px": round(float(0.5 * (K[0, 0] + K[1, 1])), 2),
        "principal_point": [round(float(K[0, 2]), 2), round(float(K[1, 2]), 2)],
        "image_resolution": list(img_shape),
    }


def criminisi_single_view_height(
    person_top: Tuple[float, float],
    person_bottom: Tuple[float, float],
    ref_top: Tuple[float, float],
    ref_bottom: Tuple[float, float],
    ref_height_cm: float,
    horizon_y: float,
    horizon_slope: float = 0.0,
    vertical_vp: Optional[Tuple[float, float]] = None,
) -> Optional[float]:
    """Criminisi, Reid & Zisserman (IJCV 2000) Single-View Metrology projective height formula.

    Computes person height on the SAME ground plane as a vertical reference object of known height
    `ref_height_cm` EVEN WHEN person and reference are at DIFFERENT distances from the camera!

    Mathematical derivation (projective line geometry):
    Let l_h be the vanishing line of the ground plane (horizon line), and v_z be the vertical
    vanishing point.
    1. Construct line connecting ground points b_p and b_r; intersect with l_h -> vanishing point u.
    2. Project t_p through u onto the vertical reference line (b_r -> t_r) -> transferred point t_p'.
    3. On the vertical reference line, compute cross-ratio with v_z:
       H_p / H_r = [ ||t_p' - b_r|| / ||t_r - b_r|| ] * [ ||v_z - t_r|| / ||v_z - t_p'|| ]
    When v_z is at infinity (level camera), this reduces cleanly to:
       H_p / H_r = ||t_p' - b_r|| / ||t_r - b_r||  (which automatically cancels ground-plane depth!).
    """
    bp = np.array([person_bottom[0], person_bottom[1], 1.0], dtype=np.float64)
    tp = np.array([person_top[0], person_top[1], 1.0], dtype=np.float64)
    br = np.array([ref_bottom[0], ref_bottom[1], 1.0], dtype=np.float64)
    tr = np.array([ref_top[0], ref_top[1], 1.0], dtype=np.float64)

    # Horizon line: y = horizon_slope * x + horizon_y  =>  horizon_slope*x - y + horizon_y = 0
    l_h = np.array([horizon_slope, -1.0, horizon_y], dtype=np.float64)

    # Distance of ground points below horizon (must be positive for standing camera above ground)
    d_bp = float(bp[1] - (horizon_slope * bp[0] + horizon_y))
    d_br = float(br[1] - (horizon_slope * br[0] + horizon_y))
    if d_bp <= 5.0 or d_br <= 5.0:
        return None

    # Special fast & numerically ultra-stable case when camera is approximately level (|vz_y| >> image height)
    # In a level pinhole camera, ground depth Z is strictly proportional to 1 / (y_bottom - y_horizon)!
    # Therefore Z_p / Z_r = (y_br - y_h) / (y_bp - y_h) !
    if vertical_vp is None or abs(vertical_vp[1]) > 1e5:
        h_p_px = abs(person_bottom[1] - person_top[1])
        h_r_px = abs(ref_bottom[1] - ref_top[1])
        if h_r_px < 5.0 or h_p_px < 5.0:
            return None
        depth_ratio = d_br / d_bp  # Z_p / Z_r
        est = float(ref_height_cm * (h_p_px / h_r_px) * depth_ratio)
        return est if 40.0 <= est <= 260.0 else None

    # Full projective formulation for tilted cameras with finite vertical vanishing point v_z
    vz = np.array([vertical_vp[0], vertical_vp[1], 1.0], dtype=np.float64)
    line_ground = np.cross(bp, br)
    u = np.cross(line_ground, l_h)

    if abs(u[2]) < 1e-9:
        # bp and br lie on a line parallel to the horizon => identical depth plane!
        t_prime = np.array([br[0], tp[1], 1.0], dtype=np.float64)
    else:
        u = u / u[2]
        line_transfer = np.cross(tp, u)
        line_ref = np.cross(br, tr)
        tp_hom = np.cross(line_transfer, line_ref)
        if abs(tp_hom[2]) < 1e-9:
            return None
        t_prime = tp_hom / tp_hom[2]

    # Signed distances along vertical reference line from br toward tr
    axis = tr[:2] - br[:2]
    axis_len = float(np.linalg.norm(axis))
    if axis_len < 5.0:
        return None
    axis_u = axis / axis_len

    s_tr = axis_len
    s_tp = float(np.dot(t_prime[:2] - br[:2], axis_u))
    s_vz = float(np.dot(vz[:2] - br[:2], axis_u))

    denom = (s_vz - s_tp) * s_tr
    if abs(denom) < 1e-6 or s_tp <= 0.0:
        return None
    ratio = (s_tp * (s_vz - s_tr)) / denom
    est = float(ref_height_cm * ratio)
    return est if 40.0 <= est <= 260.0 else None


class CameraGeometryAnalyzer:
    """Analyzes camera intrinsics, vanishing points, tilt/roll, ground plane, and perspective warping."""

    def analyze(
        self,
        image_bgr: np.ndarray,
        person_masks: Optional[List[np.ndarray]] = None,
        foot_points: Optional[List[Tuple[float, float]]] = None,
        references: Optional[List[ReferenceObjectResult]] = None,
        camera_intrinsics: Optional[Dict[str, Any]] = None,
        exif_focal_mm: Optional[float] = None,
        sensor_width_mm: float = 36.0,
        known_camera_height_m: Optional[float] = None,
        person_boxes: Optional[List[Any]] = None,
    ) -> Tuple[CameraGeometryResult, np.ndarray]:
        """Analyze scene geometry and return `(CameraGeometryResult, rectified_or_undistorted_image)`."""
        h, w = image_bgr.shape[:2]
        warnings: List[str] = []

        # 1. Camera intrinsics & optional lens undistortion
        has_real_intrinsics = False
        K: Optional[np.ndarray] = None
        dist_coeffs: Optional[np.ndarray] = None
        focal_px: float = 1.05 * max(w, h)  # Honest uncalibrated default prior (~50 deg FOV)
        principal = (w * 0.5, h * 0.5)
        distortion_corrected = False
        working_img = image_bgr.copy()

        if known_camera_height_m is None and camera_intrinsics and camera_intrinsics.get("camera_height_m") is not None:
            known_camera_height_m = float(camera_intrinsics["camera_height_m"])

        if camera_intrinsics and camera_intrinsics.get("camera_matrix"):
            K = np.asarray(camera_intrinsics["camera_matrix"], dtype=np.float64)
            focal_px = float(0.5 * (K[0, 0] + K[1, 1]))
            principal = (float(K[0, 2]), float(K[1, 2]))
            has_real_intrinsics = True
            if camera_intrinsics.get("dist_coeffs"):
                dist_coeffs = np.asarray(camera_intrinsics["dist_coeffs"], dtype=np.float64)
                if np.linalg.norm(dist_coeffs) > 1e-5:
                    working_img = cv2.undistort(image_bgr, K, dist_coeffs)
                    distortion_corrected = True
        elif exif_focal_mm and exif_focal_mm > 0:
            focal_px = float((exif_focal_mm / sensor_width_mm) * w)
            K = np.array([[focal_px, 0.0, w * 0.5], [0.0, focal_px, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            warnings.append(f"使用 EXIF 等效焦距估计内参 (f≈{focal_px:.1f}px)，未进行真实畸变标定。")
        else:
            K = np.array([[focal_px, 0.0, w * 0.5], [0.0, focal_px, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            warnings.append("缺少真实相机内参与畸变标定参数，当前仅采用先验焦距估计，透视校正存在不确定性。")

        # 2. Extract background architectural line segments (mask out people)
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        if person_masks:
            for m in person_masks:
                if m is not None and m.shape[:2] == (h, w):
                    fg_mask = np.maximum(fg_mask, (m > 0).astype(np.uint8))

        v_lines, h_lines, lens_dist_score = self._extract_structural_lines(working_img, fg_mask)

        # 3. Estimate camera roll FIRST from architectural horizontal/vertical lines
        roll_deg = self._estimate_roll_deg(v_lines, h_lines)

        # Unroll structural lines by -roll_deg before vertical VP & pitch estimation
        # (so pure roll NEVER falsely triggers vanishing-point pitch estimation!)
        v_lines_unrolled = self._rotate_lines(v_lines, principal, -roll_deg) if abs(roll_deg) >= 0.8 else v_lines
        h_lines_unrolled = self._rotate_lines(h_lines, principal, -roll_deg) if abs(roll_deg) >= 0.8 else h_lines

        # 4. Estimate Vertical Vanishing Point (v_z) via RANSAC pairwise intersections on unrolled verticals
        vertical_vp, vp_conf = self._estimate_vertical_vp(v_lines_unrolled, w, h)

        # 5. Estimate Horizon Line (y_h) and Camera Pitch Angle
        horizon_y, horizon_slope, pitch_deg, horizon_conf = self._estimate_horizon_and_pitch(
            vertical_vp, vp_conf, h_lines_unrolled, focal_px, principal, w, h, references, roll_deg
        )

        # 6. Perspective distortion severity & virtual camera leveling homography H = K Rx(pitch) Rz(-roll) K^-1
        abs_pitch = abs(pitch_deg) if pitch_deg is not None else 0.0
        abs_roll = abs(roll_deg) if roll_deg is not None else 0.0
        if abs_pitch <= 6.0 and abs_roll <= 3.0 and lens_dist_score < 0.25:
            dist_level = "low"
        elif abs_pitch <= 15.0 and abs_roll <= 7.0 and lens_dist_score < 0.50:
            dist_level = "moderate"
        elif abs_pitch <= 28.0:
            dist_level = "high"
            warnings.append(f"检测到较明显的相机俯仰角 (约 {pitch_deg:.1f}°)，存在明显透视畸变。")
        else:
            dist_level = "severe"
            warnings.append(f"相机俯仰角过大 (约 {pitch_deg:.1f}°)，严重透视畸变可能导致单目身高测量不可靠。")

        rectified_img = working_img.copy()
        rect_H: Optional[np.ndarray] = None
        rect_applied = False
        scale_factor = 1.0

        if (abs_pitch >= 2.0 or abs_roll >= 1.5) and (vp_conf >= 0.35 or has_real_intrinsics or (references and len(references) > 0)):
            rect_H, scale_factor = self._build_rectification_homography(
                w, h, focal_px, principal, pitch_deg or 0.0, roll_deg or 0.0
            )
            if rect_H is not None:
                rectified_img = cv2.warpPerspective(
                    working_img, rect_H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                rect_applied = True

        # 7. Ground plane detection from foot contact points & horizon consistency (using rectified frame if tilted)
        foot_pts_eval = [warp_point(fp, rect_H) for fp in (foot_points or [])] if rect_H is not None else (foot_points or [])
        horizon_eval_y = principal[1] if rect_H is not None else horizon_y
        gp_detected, gp_bounds, gp_conf = self._estimate_ground_plane(
            foot_pts_eval, horizon_eval_y, h_lines_unrolled, h
        )
        ground_plane_uncertain = bool(
            (not gp_detected)
            or (gp_conf < 0.45)
            or (abs_pitch > 18.0 and not has_real_intrinsics)
            or (horizon_conf < 0.38 and not has_real_intrinsics)
        )
        if ground_plane_uncertain:
            warnings.append("地面平面或地平线几何不确定性较高，单视图地平面相机高度推算受限。")

        # 8. Phase 02.1 Strictly Grounded Camera Height & Distance Estimation (FIXES Bug #1!)
        # NEVER blindly assume bbox.y2 of suspended/handheld references lies on the floor!
        cam_height_m: Optional[float] = None
        cam_height_source = "unknown"
        cam_height_conf = 0.0
        cam_dist_m: Optional[float] = None

        # Cross-validate claimed reference floor grounding against scene geometry & standing person invariant
        self._validate_reference_ground_contacts(
            references=references or [],
            horizon_eval_y=horizon_eval_y,
            rect_H=rect_H,
            image_h=h,
            known_camera_height_m=known_camera_height_m,
            foot_points=foot_points or [],
            person_boxes=person_boxes or [],
            person_masks=person_masks or [],
            warnings=warnings,
        )

        if references and focal_px > 10.0:
            best_ref = references[0]
            if best_ref.pnp_distance_m is not None and best_ref.reference_pose_valid:
                cam_dist_m = float(best_ref.pnp_distance_m)
            elif best_ref.known_height_cm and best_ref.pixel_height > 10.0:
                cam_dist_m = float((focal_px * (best_ref.known_height_cm / 100.0)) / best_ref.pixel_height)

        # Priority 1: Explicit calibrated camera height input (e.g. measured tripod / lab rig)
        if known_camera_height_m is not None and 0.25 <= float(known_camera_height_m) <= 4.0:
            cam_height_m = float(known_camera_height_m)
            cam_height_source = "known_calibrated_input"
            cam_height_conf = 0.96
        # Priority 2: Verified grounded floor-standing reference + reliable horizon & ground plane
        elif references and horizon_eval_y is not None and not ground_plane_uncertain:
            for ref in references:
                if not (ref.known_height_cm and ref.pixel_height > 10.0):
                    continue
                ref_top_r, ref_bot_r = self._ref_vertical_endpoints(ref, rect_H)
                ref_h_eff = abs(ref_bot_r[1] - ref_top_r[1])
                if ref_h_eff < 10.0:
                    continue
                px_per_m = (ref_h_eff / ref.known_height_cm) * 100.0
                if ref.is_grounded_on_floor is True and ref.ground_contact_confidence >= 0.65:
                    h_cam_m = (ref_bot_r[1] - horizon_eval_y) / max(1e-5, px_per_m)
                    if 0.35 <= h_cam_m <= 3.50:
                        cam_height_m = float(h_cam_m)
                        cam_height_source = "grounded_reference_horizon"
                        cam_height_conf = float(np.clip(ref.ground_contact_confidence * max(horizon_conf, 0.65), 0.50, 0.92))
                        break
                elif (
                    ref.is_grounded_on_floor is False
                    and ref.reference_bottom_height_cm is not None
                    and ref.reference_bottom_height_cm > 2.0
                    and ref.reference_pose_valid
                ):
                    # Explicit reference-to-ground offset relationship:
                    # H_cam = y_ref_bottom_m + (v_ref_bottom_rect - v_horizon_rect) / px_per_m
                    # Invariant to changing suspended reference elevation!
                    h_cam_m = (ref.reference_bottom_height_cm / 100.0) + (
                        (ref_bot_r[1] - horizon_eval_y) / max(1e-5, px_per_m)
                    )
                    if 0.35 <= h_cam_m <= 3.50:
                        cam_height_m = float(h_cam_m)
                        cam_height_source = "pnp_with_known_ref_elevation"
                        cam_height_conf = float(np.clip(0.85 * max(horizon_conf, 0.65), 0.50, 0.88))
                        break

        if cam_height_m is None and references:
            warnings.append(
                "当前参照物未通过落地接触验证且缺少参照物离地高度/相机高度标定，禁止使用 bbox.y2 反推相机高度 (camera_height_source=unknown)。"
            )

        # 9. Compute honest calibration_quality_score & perspective_quality_score
        calib_q = 0.92 if has_real_intrinsics else (0.58 if exif_focal_mm else 0.42)
        if distortion_corrected:
            calib_q = min(1.0, calib_q + 0.06)
        elif lens_dist_score > 0.45:
            calib_q *= 0.72
            warnings.append("检测到镜头桶形/枕形畸变迹象且未执行真实畸变校正，边缘人物存在比例失真风险。")

        persp_q = float(
            np.clip(
                0.88
                - 0.018 * abs_pitch
                - 0.015 * abs_roll
                - 0.25 * lens_dist_score
                + (0.10 if rect_applied and has_real_intrinsics else 0.04 if rect_applied else 0.0),
                0.15,
                0.98,
            )
        )
        if not has_real_intrinsics and vp_conf < 0.35:
            persp_q = min(persp_q, 0.62)
        if ground_plane_uncertain:
            persp_q = min(persp_q, 0.55)

        uncertainty_note = (
            "已完成真实相机内参标定与几何恢复。"
            if has_real_intrinsics
            else "未提供真实相机标定内参，透视校正与相机角度估计基于单图直线/消失点几何与先验焦距，结果存在不确定性，不代表已完成真实相机标定。"
        )
        suitable = (abs_pitch <= 28.0) and (lens_dist_score < 0.65) and (
            not (ground_plane_uncertain and abs_pitch > 15.0 and not has_real_intrinsics)
        )

        geo = CameraGeometryResult(
            image_width=w,
            image_height=h,
            has_real_intrinsics=has_real_intrinsics,
            focal_length_px=focal_px,
            principal_point=principal,
            camera_matrix=K.tolist() if K is not None else None,
            dist_coeffs=dist_coeffs.flatten().tolist() if dist_coeffs is not None else None,
            lens_distortion_score=lens_dist_score,
            distortion_corrected=distortion_corrected,
            vertical_vanishing_point=vertical_vp,
            horizon_line_y=horizon_y,
            horizon_slope=horizon_slope,
            num_vertical_lines=len(v_lines),
            num_horizontal_lines=len(h_lines),
            vertical_lines_sample=[list(l) for l in v_lines[:24]],
            horizontal_lines_sample=[list(l) for l in h_lines[:24]],
            estimated_pitch_deg=pitch_deg,
            estimated_roll_deg=roll_deg,
            estimated_camera_height_m=cam_height_m,
            camera_height_source=cam_height_source,
            camera_height_confidence=cam_height_conf,
            horizon_confidence=horizon_conf,
            estimated_camera_distance_m=cam_dist_m,
            ground_plane_detected=gp_detected,
            ground_plane_y_bounds=gp_bounds,
            ground_plane_confidence=gp_conf,
            ground_plane_uncertain=ground_plane_uncertain,
            perspective_distortion_level=dist_level,
            perspective_rectification_applied=rect_applied,
            rectification_homography=rect_H.tolist() if rect_H is not None else None,
            perspective_scale_factor=scale_factor,
            calibration_quality_score=float(np.clip(calib_q, 0.0, 1.0)),
            perspective_quality_score=persp_q,
            geometry_uncertainty_note=uncertainty_note,
            suitable_for_metric_measurement=suitable,
            warnings=warnings,
        )
        return geo, rectified_img

    @staticmethod
    def _rotate_lines(
        lines: List[Tuple[float, float, float, float]],
        center: Tuple[float, float],
        angle_deg: float,
    ) -> List[Tuple[float, float, float, float]]:
        """Rotate 2D line segments around `center` by `angle_deg` (positive = CCW in standard, CW in image Y-down)."""
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        cx, cy = center
        out: List[Tuple[float, float, float, float]] = []
        for x1, y1, x2, y2 in lines:
            nx1 = cx + (x1 - cx) * ca - (y1 - cy) * sa
            ny1 = cy + (x1 - cx) * sa + (y1 - cy) * ca
            nx2 = cx + (x2 - cx) * ca - (y2 - cy) * sa
            ny2 = cy + (x2 - cx) * sa + (y2 - cy) * ca
            out.append((nx1, ny1, nx2, ny2))
        return out

    @staticmethod
    def _ref_vertical_endpoints(
        ref: ReferenceObjectResult,
        rect_H: Optional[np.ndarray],
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        if ref.corners_xy and len(ref.corners_xy) == 4:
            c = np.asarray(ref.corners_xy, dtype=np.float64)
            top = (float(0.5 * (c[0][0] + c[1][0])), float(0.5 * (c[0][1] + c[1][1])))
            bot = (float(0.5 * (c[2][0] + c[3][0])), float(0.5 * (c[2][1] + c[3][1])))
        elif ref.bbox is not None:
            top = (ref.bbox.center[0], ref.bbox.y1)
            bot = (ref.bbox.center[0], ref.bbox.y2)
        else:
            top, bot = (0.0, 0.0), (0.0, ref.pixel_height)
        if rect_H is not None:
            return warp_point(top, rect_H), warp_point(bot, rect_H)
        return top, bot

    @classmethod
    def _validate_reference_ground_contacts(
        cls,
        references: List[ReferenceObjectResult],
        horizon_eval_y: Optional[float],
        rect_H: Optional[np.ndarray],
        image_h: int,
        known_camera_height_m: Optional[float],
        foot_points: List[Tuple[float, float]],
        person_boxes: List[Any],
        person_masks: List[np.ndarray],
        warnings: List[str],
    ) -> None:
        """Cross-validate reference floor-contact claims against projective geometry invariants."""
        if not references:
            return

        # Compute standing-person horizon-ratio band: h_cam / H_p = (y_foot - y_h) / (y_foot - y_head)
        person_h_cam_band: Optional[Tuple[float, float]] = None
        if horizon_eval_y is not None:
            ratios: List[float] = []
            for pb in person_boxes:
                if hasattr(pb, "y1") and hasattr(pb, "y2"):
                    pt_t = warp_point((pb.center[0], pb.y1), rect_H) if rect_H is not None else (pb.center[0], pb.y1)
                    pt_b = warp_point((pb.center[0], pb.y2), rect_H) if rect_H is not None else (pb.center[0], pb.y2)
                    span = pt_b[1] - pt_t[1]
                    if span > 60.0 and pt_b[1] > horizon_eval_y + 15.0:
                        ratios.append((pt_b[1] - horizon_eval_y) / span)
            if not ratios and person_masks:
                for m in person_masks:
                    if m is not None and m.sum() > 200:
                        ys, xs = np.where(m > 0)
                        cx_m = float(xs.mean())
                        pt_t = warp_point((cx_m, float(ys.min())), rect_H) if rect_H is not None else (cx_m, float(ys.min()))
                        pt_b = warp_point((cx_m, float(ys.max())), rect_H) if rect_H is not None else (cx_m, float(ys.max()))
                        span = pt_b[1] - pt_t[1]
                        if span > 60.0 and pt_b[1] > horizon_eval_y + 15.0:
                            ratios.append((pt_b[1] - horizon_eval_y) / span)
            if ratios:
                med_f = float(np.median(ratios))
                if 0.15 <= med_f <= 1.35:
                    # Covers plausible human stature [1.20m .. 2.20m] with generous tolerance
                    person_h_cam_band = (1.10 * med_f, 2.30 * med_f)

        for ref in references:
            if ref.placement_type in ("handheld", "suspended", "wall_mounted_elevated") or ref.object_type == "handheld":
                ref.is_grounded_on_floor = False
                ref.ground_contact_confidence = 0.0
                continue
            if ref.reference_bottom_height_cm is not None and ref.reference_bottom_height_cm > 2.0:
                ref.is_grounded_on_floor = False
                ref.ground_contact_confidence = 0.0
                continue
            if ref.is_grounded_on_floor is not True:
                ref.is_grounded_on_floor = False
                ref.ground_contact_confidence = 0.0
                continue

            # Ref claims to be grounded on floor -> verify geometric consistency!
            ref_top_r, ref_bot_r = cls._ref_vertical_endpoints(ref, rect_H)
            ref_h_eff = abs(ref_bot_r[1] - ref_top_r[1])
            if horizon_eval_y is None:
                continue

            dy_bot = ref_bot_r[1] - horizon_eval_y
            if dy_bot <= 8.0:
                ref.is_grounded_on_floor = False
                ref.ground_contact_confidence = 0.0
                ref.reference_bottom_height_cm = None
                msg = f"参照物 ({ref.object_type}) 底边位于地平线之上或附近，与地面接触矛盾，已自动驳回错误接地标记！"
                ref.warnings.append(msg)
                warnings.append(msg)
                continue

            if ref.known_height_cm and ref_h_eff > 10.0:
                px_per_m = (ref_h_eff / ref.known_height_cm) * 100.0
                h_cam_implied = dy_bot / max(1e-5, px_per_m)

                if known_camera_height_m is not None and abs(h_cam_implied - known_camera_height_m) > max(0.25, 0.30 * known_camera_height_m):
                    ref.is_grounded_on_floor = False
                    ref.ground_contact_confidence = 0.0
                    ref.reference_bottom_height_cm = None
                    msg = (
                        f"参照物 ({ref.object_type}) 按接地反推相机高 {h_cam_implied:.2f}m，与已知相机高度 {known_camera_height_m:.2f}m 严重矛盾，"
                        "判定为非落地/错误接地标记，已禁止用于地面几何标定！"
                    )
                    ref.warnings.append(msg)
                    warnings.append(msg)
                    continue

                if person_h_cam_band is not None:
                    lo_h, hi_h = person_h_cam_band
                    if h_cam_implied < 0.80 * lo_h or h_cam_implied > 1.25 * hi_h:
                        ref.is_grounded_on_floor = False
                        ref.ground_contact_confidence = 0.0
                        ref.reference_bottom_height_cm = None
                        msg = (
                            f"参照物 ({ref.object_type}) 按接地反推相机高 {h_cam_implied:.2f}m，超出人物地平面几何合理区间 "
                            f"[{lo_h:.2f}m, {hi_h:.2f}m]，判定为错误地面接触状态，已驳回！"
                        )
                        ref.warnings.append(msg)
                        warnings.append(msg)
                        continue

                if (
                    ref.object_type in ("a4_paper", "bank_card", "checkerboard", "aruco_marker")
                    and h_cam_implied < 0.65
                    and ref_bot_r[1] < 0.78 * image_h
                ):
                    ref.is_grounded_on_floor = False
                    ref.ground_contact_confidence = 0.0
                    ref.reference_bottom_height_cm = None
                    msg = (
                        f"小平面参照物 ({ref.object_type}) 位于画面中上部且隐含相机高度仅 {h_cam_implied:.2f}m，疑似悬空而非落地，已拒绝接地标记！"
                    )
                    ref.warnings.append(msg)
                    warnings.append(msg)
                    continue

    @staticmethod
    def _extract_structural_lines(
        image_bgr: np.ndarray, fg_mask: np.ndarray
    ) -> Tuple[List[Tuple[float, float, float, float]], List[Tuple[float, float, float, float]], float]:
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        if fg_mask.sum() > 0:
            dilated_fg = cv2.dilate(fg_mask, np.ones((9, 9), np.uint8), iterations=1)
            edges[dilated_fg > 0] = 0

        min_len = max(35, int(0.08 * min(h, w)))
        raw = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=55, minLineLength=min_len, maxLineGap=14)
        v_lines: List[Tuple[float, float, float, float]] = []
        h_lines: List[Tuple[float, float, float, float]] = []

        if raw is not None:
            for seg in np.asarray(raw).reshape(-1, 4):
                x1, y1, x2, y2 = [float(v) for v in seg]
                angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
                if 68.0 <= angle <= 112.0:
                    v_lines.append((x1, y1, x2, y2))
                elif angle <= 20.0 or angle >= 160.0:
                    h_lines.append((x1, y1, x2, y2))

        # Estimate single-image radial lens distortion from edge curvature near image margins
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        curvatures: List[float] = []
        for cnt in contours:
            if len(cnt) < max(60, int(0.12 * min(h, w))):
                continue
            pts = cnt.reshape(-1, 2).astype(np.float64)
            # Focus on elongated contours near image edges (where radial distortion peaks)
            p0, p1 = pts[0], pts[-1]
            chord = float(np.linalg.norm(p1 - p0))
            if chord < 0.15 * min(h, w):
                continue
            # Perpendicular max sagitta deviation from straight line
            v = (p1 - p0) / chord
            rel = pts - p0
            perp = np.abs(rel[:, 0] * v[1] - rel[:, 1] * v[0])
            sagitta_ratio = float(np.percentile(perp, 95) / chord)
            if 0.005 <= sagitta_ratio <= 0.12:
                curvatures.append(sagitta_ratio)

        lens_dist_score = float(np.clip((np.median(curvatures) - 0.015) / 0.06, 0.0, 1.0)) if len(curvatures) >= 3 else 0.08
        return v_lines, h_lines, lens_dist_score

    @staticmethod
    def _estimate_roll_deg(
        v_lines: List[Tuple[float, float, float, float]],
        h_lines: List[Tuple[float, float, float, float]],
    ) -> float:
        angles: List[float] = []
        for x1, y1, x2, y2 in h_lines:
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) > 1e-5:
                ang = math.degrees(math.atan2(dy, dx))
                if ang > 90:
                    ang -= 180
                elif ang < -90:
                    ang += 180
                if abs(ang) <= 15.0:
                    angles.append(ang)
        if len(angles) >= 3:
            return float(np.median(angles))
        return 0.0

    @staticmethod
    def _estimate_vertical_vp(
        v_lines: List[Tuple[float, float, float, float]], w: int, h: int
    ) -> Tuple[Optional[Tuple[float, float]], float]:
        if len(v_lines) < 3:
            return None, 0.0

        # Convert segments to homogeneous lines l = p1 x p2
        hom_lines: List[np.ndarray] = []
        angles: List[float] = []
        for x1, y1, x2, y2 in v_lines[:40]:
            l = np.cross([x1, y1, 1.0], [x2, y2, 1.0])
            norm = np.linalg.norm(l[:2])
            if norm > 1e-6:
                hom_lines.append(l / norm)
                angles.append(math.degrees(math.atan2(y2 - y1, x2 - x1)))

        if len(hom_lines) < 3:
            return None, 0.0

        # Check if vertical lines are virtually parallel (level camera => VP at infinity)
        deviations = [abs(abs(a) - 90.0) for a in angles]
        if float(np.median(deviations)) < 0.8:
            return (w * 0.5, -1e6), 0.78

        # Pairwise RANSAC intersections
        best_vp: Optional[Tuple[float, float]] = None
        best_inliers = 0
        rng = np.random.default_rng(42)
        n = len(hom_lines)
        n_trials = min(120, n * (n - 1) // 2)
        for _ in range(n_trials):
            i, j = rng.choice(n, size=2, replace=False)
            p = np.cross(hom_lines[i], hom_lines[j])
            if abs(p[2]) < 1e-9:
                continue
            vx, vy = float(p[0] / p[2]), float(p[1] / p[2])
            if abs(vx) > 50 * w or abs(vy) > 50 * h:
                continue
            # Count inliers whose angular deviation toward (vx, vy) is < 2.5 deg
            inliers = 0
            for x1, y1, x2, y2 in v_lines[:40]:
                mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                seg_v = np.array([x2 - x1, y2 - y1], dtype=np.float64)
                vp_v = np.array([vx - mx, vy - my], dtype=np.float64)
                n1, n2 = np.linalg.norm(seg_v), np.linalg.norm(vp_v)
                if n1 > 1e-5 and n2 > 1e-5:
                    cos_a = abs(float(np.dot(seg_v, vp_v) / (n1 * n2)))
                    if cos_a >= math.cos(math.radians(2.5)):
                        inliers += 1
            if inliers > best_inliers:
                best_inliers = inliers
                best_vp = (vx, vy)

        conf = float(best_inliers / max(1, min(len(v_lines), 40)))
        if best_vp is None or best_inliers < 3 or conf < 0.25:
            return None, conf
        return best_vp, float(np.clip(conf, 0.0, 0.95))

    @staticmethod
    def _estimate_horizon_and_pitch(
        vertical_vp: Optional[Tuple[float, float]],
        vp_conf: float,
        h_lines: List[Tuple[float, float, float, float]],
        focal_px: float,
        principal: Tuple[float, float],
        w: int,
        h: int,
        references: Optional[List[ReferenceObjectResult]] = None,
        roll_deg: float = 0.0,
    ) -> Tuple[Optional[float], float, Optional[float], float]:
        cx, cy = principal
        horizon_y: Optional[float] = None
        pitch_deg: Optional[float] = None
        horizon_conf: float = 0.0

        # Method 1: Orthogonality relation between vertical VP and horizon line in pinhole camera:
        # (v_z_y - cy) * (y_h - cy) = -f^2  =>  y_h = cy - f^2 / (v_z_y - cy)
        if vertical_vp is not None:
            vz_y = vertical_vp[1]
            if abs(vz_y) > 1e5:
                horizon_y = cy
                pitch_deg = 0.0
                horizon_conf = max(0.70, float(vp_conf))
            elif abs(vz_y - cy) > 20.0:
                y_h = cy - (focal_px ** 2) / (vz_y - cy)
                if -2.0 * h <= y_h <= 3.0 * h:
                    horizon_y = float(y_h)
                    pitch_deg = float(math.degrees(math.atan2(y_h - cy, focal_px)))
                    horizon_conf = float(np.clip(vp_conf, 0.30, 0.95))

        # Method 2: Cross-check / fallback from detected planar reference quad convergence
        if pitch_deg is None and references:
            ref = references[0]
            if ref.corners_xy and len(ref.corners_xy) == 4:
                tl, tr, br, bl = np.asarray(ref.corners_xy, dtype=np.float64)
                top_w = float(np.linalg.norm(tr - tl))
                bot_w = float(np.linalg.norm(br - bl))
                if max(top_w, bot_w) > 10.0:
                    skew = (top_w - bot_w) / max(top_w, bot_w)
                    pitch_deg = float(np.clip(-skew * 55.0, -45.0, 45.0))
                    horizon_y = float(cy + focal_px * math.tan(math.radians(pitch_deg)))
                    horizon_conf = 0.45

        # Fallback: level camera prior (explicitly low horizon confidence!)
        if horizon_y is None:
            horizon_y = float(cy)
            pitch_deg = 0.0
            horizon_conf = 0.30

        h_slope = float(math.tan(math.radians(roll_deg))) if abs(roll_deg) >= 0.5 else 0.0
        return horizon_y, h_slope, pitch_deg, horizon_conf

    @staticmethod
    def _estimate_ground_plane(
        foot_points: List[Tuple[float, float]],
        horizon_y: Optional[float],
        h_lines: List[Tuple[float, float, float, float]],
        h: int,
    ) -> Tuple[bool, Optional[Tuple[float, float]], float]:
        hy = horizon_y if horizon_y is not None else 0.5 * h
        lower_h_lines = [0.5 * (y1 + y2) for _, y1, _, y2 in h_lines if 0.5 * (y1 + y2) > max(hy + 10.0, 0.55 * h)]
        valid_feet = [p[1] for p in foot_points if p[1] > hy + 10.0]

        if valid_feet:
            y_min = float(min(valid_feet))
            y_max = float(max(valid_feet))
            conf = float(np.clip(0.55 + 0.10 * len(valid_feet) + 0.04 * min(len(lower_h_lines), 5), 0.50, 0.92))
            return True, (y_min, y_max), conf
        if len(lower_h_lines) >= 2:
            return True, (float(min(lower_h_lines)), float(max(lower_h_lines))), 0.55
        return False, None, 0.20

    @staticmethod
    def _build_rectification_homography(
        w: int,
        h: int,
        focal_px: float,
        principal: Tuple[float, float],
        pitch_deg: float,
        roll_deg: float,
    ) -> Tuple[Optional[np.ndarray], float]:
        """Compute virtual camera leveling homography H = K @ Rx(pitch) @ Rz(-roll) @ K^{-1}.

        Phase 02.1 Sign & Order Fix:
        - `pitch_deg = atan2(y_h - cy, f)` is negative when horizon is above cy (camera pitched up by +theta).
          Undoing Rx(+theta) requires Rx(-theta) = Rx(+pitch_deg)!
        - Roll must be undone FIRST (`Rz(-roll_deg)`), followed by pitch leveling (`Rx(+pitch_deg)`).
        """
        p_rad = math.radians(float(np.clip(pitch_deg, -28.0, 28.0)))
        r_rad = math.radians(float(np.clip(-roll_deg, -20.0, 20.0)))

        cx, cy = principal
        K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        K_inv = np.linalg.inv(K)

        Rx = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(p_rad), -math.sin(p_rad)],
                [0.0, math.sin(p_rad), math.cos(p_rad)],
            ],
            dtype=np.float64,
        )
        Rz = np.array(
            [
                [math.cos(r_rad), -math.sin(r_rad), 0.0],
                [math.sin(r_rad), math.cos(r_rad), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Undo roll first, then pitch -> exact level pinhole camera with horizon at y = cy!
        H = K @ Rx @ Rz @ K_inv
        H = H / H[2, 2]

        scale_factor = float(1.0 / max(0.5, math.cos(abs(p_rad))))
        return H, scale_factor

    @staticmethod
    def is_homography_valid_for_person(
        reference: ReferenceObjectResult,
        same_depth_plane: Optional[bool],
        person_width_px: float,
        lateral_offset_px: float,
    ) -> Tuple[bool, str]:
        """Phase 02 Coplanar-Only Homography Guard (Section 8).

        Homography is mathematically valid ONLY when person & reference lie on the same
        vertical plane (or within tight coplanar tolerance); NEVER apply homography across
        arbitrary depth differences!
        """
        if reference.homography_matrix is None:
            return False, "no_homography_matrix"
        if same_depth_plane is not True:
            return False, "not_coplanar_homography_forbidden"
        if reference.perspective_aspect_error > 0.16:
            return False, f"reference_perspective_distortion_high({reference.perspective_aspect_error:.2f})"
        if reference.plane_normal_tilt_deg is not None and reference.plane_normal_tilt_deg > 25.0:
            return False, f"reference_plane_tilted({reference.plane_normal_tilt_deg:.1f}deg)"
        if lateral_offset_px > max(4.0 * reference.pixel_width, 2.0 * person_width_px):
            return False, "person_too_far_laterally_from_reference_plane"
        return True, "coplanar_homography_valid"


# Phase 02 canonical engine alias
CameraGeometryEngine = CameraGeometryAnalyzer
