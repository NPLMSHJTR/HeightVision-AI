"""Reference object detection module (A4 paper, bank card, door frame, ruler, checkerboard, ArUco, custom).

Computes ordered quadrilateral corners, planar homography (pixels -> cm), perspective
aspect ratio discrepancy, plane tilt indicators, and physical size reliability scores.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from heightvision_core.schemas import BBox, ReferenceObjectResult


DEFAULT_REFERENCE_CATALOG: Dict[str, Dict[str, Any]] = {
    "a4_paper": {"width_cm": 21.0, "height_cm": 29.7, "size_reliability": 0.96},
    "bank_card": {"width_cm": 8.56, "height_cm": 5.398, "size_reliability": 0.98},
    "door_frame": {"width_cm": 80.0, "height_cm": 205.0, "size_reliability": 0.72},
    "ruler_100cm": {"width_cm": 4.0, "height_cm": 100.0, "size_reliability": 0.99},
    "ruler_30cm": {"width_cm": 3.2, "height_cm": 30.0, "size_reliability": 0.95},
    "checkerboard": {"width_cm": 24.0, "height_cm": 18.0, "size_reliability": 0.995, "pattern_cols": 8, "pattern_rows": 6, "square_size_cm": 3.0},
    "aruco_marker": {"width_cm": 20.0, "height_cm": 20.0, "size_reliability": 0.995},
    "custom": {"width_cm": None, "height_cm": None, "size_reliability": 0.85},
}


def _load_reference_catalog() -> Dict[str, Dict[str, Any]]:
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "references.yaml"
    if cfg_path.is_file():
        try:
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            refs = data.get("reference_objects")
            if isinstance(refs, dict) and refs:
                return refs
        except Exception:
            pass
    return dict(DEFAULT_REFERENCE_CATALOG)


REFERENCE_CATALOG = _load_reference_catalog()


def order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 2D points deterministically as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _compute_quad_homography(
    corners: np.ndarray,
    known_width_cm: Optional[float],
    known_height_cm: Optional[float],
) -> Tuple[Optional[List[List[float]]], float, float, float, Optional[float]]:
    """Compute pixel-to-cm planar homography and perspective distortion metrics from 4 corners."""
    ordered = order_quad_corners(corners)
    tl, tr, br, bl = ordered
    top_w = float(np.linalg.norm(tr - tl))
    bot_w = float(np.linalg.norm(br - bl))
    left_h = float(np.linalg.norm(bl - tl))
    right_h = float(np.linalg.norm(br - tr))

    px_w = 0.5 * (top_w + bot_w)
    px_h = 0.5 * (left_h + right_h)

    # Perspective convergence indicators (trapezoidal skew)
    w_skew = abs(top_w - bot_w) / max(1.0, max(top_w, bot_w))
    h_skew = abs(left_h - right_h) / max(1.0, max(left_h, right_h))
    est_tilt_deg = float(np.clip(max(w_skew, h_skew) * 90.0, 0.0, 60.0))

    aspect_err = 0.0
    homography_list: Optional[List[List[float]]] = None

    if known_width_cm and known_height_cm and px_w > 2.0 and px_h > 2.0:
        # Match orientation (portrait vs landscape) to observed pixel quad
        kw, kh = float(known_width_cm), float(known_height_cm)
        obs_ar = px_h / max(1e-6, px_w)
        ar_direct = kh / max(1e-6, kw)
        ar_swapped = kw / max(1e-6, kh)
        if abs(obs_ar - ar_swapped) < abs(obs_ar - ar_direct):
            kw, kh = kh, kw
            ar_direct = ar_swapped
        aspect_err = float(abs(obs_ar - ar_direct) / max(1e-6, ar_direct))

        dst_cm = np.array([[0.0, 0.0], [kw, 0.0], [kw, kh], [0.0, kh]], dtype=np.float32)
        H, _ = cv2.findHomography(ordered, dst_cm, method=0)
        if H is not None and np.all(np.isfinite(H)):
            homography_list = H.tolist()

    return homography_list, px_w, px_h, aspect_err, est_tilt_deg


def solve_reference_pnp(
    corners_xy: List[List[float]],
    known_width_cm: float,
    known_height_cm: float,
    camera_matrix: np.ndarray,
    dist_coeffs: Optional[np.ndarray] = None,
    intrinsics_verified: bool = True,
) -> Dict[str, Any]:
    """Phase 02.1 planar 6-DoF pose & 3D distance solver via OpenCV `cv2.solvePnP` (SOLVEPNP_IPPE).

    Recovers 3D camera-frame position `tvec` (meters), plane tilt angle relative to optical axis,
    and subpixel reprojection residual for known-size planar references.

    Strict Phase 02.1 validation rules:
    - Requires 4 non-degenerate ordered quad corners, valid physical dimensions, and positive focal length.
    - Sets `pose_valid=True` ONLY when `intrinsics_verified=True`, reprojection residual < 6.0 px,
      plausible distance (0.15m..35.0m), and non-grazing tilt (<= 65 deg).
    - NEVER equates `reprojection_error_px == 0` with true person height measurement accuracy!
    """
    if len(corners_xy) != 4 or known_width_cm <= 0 or known_height_cm <= 0:
        return {"solved": False, "pose_valid": False, "reason": "invalid_inputs"}

    quad = order_quad_corners(np.asarray(corners_xy, dtype=np.float64))
    if not np.all(np.isfinite(quad)):
        return {"solved": False, "pose_valid": False, "reason": "non_finite_corners"}
    quad_area = float(cv2.contourArea(quad.astype(np.float32)))
    if quad_area < 25.0:
        return {"solved": False, "pose_valid": False, "reason": "degenerate_quad_area"}

    tl, tr, br, bl = quad
    px_w = 0.5 * (float(np.linalg.norm(tr - tl)) + float(np.linalg.norm(br - bl)))
    px_h = 0.5 * (float(np.linalg.norm(bl - tl)) + float(np.linalg.norm(br - tr)))
    if px_w < 4.0 or px_h < 4.0:
        return {"solved": False, "pose_valid": False, "reason": "quad_edges_too_small"}

    # Align orientation (portrait vs landscape) to match detected quad
    kw, kh = float(known_width_cm), float(known_height_cm)
    if (px_h > px_w) != (kh > kw):
        kw, kh = kh, kw

    hw_m = (kw / 100.0) * 0.5
    hh_m = (kh / 100.0) * 0.5
    # Ordered [TL, TR, BR, BL] in planar object coords (meters, Z=0 plane, Y down to match image orientation)
    obj_pts = np.array(
        [[-hw_m, -hh_m, 0.0], [hw_m, -hh_m, 0.0], [hw_m, hh_m, 0.0], [-hw_m, hh_m, 0.0]],
        dtype=np.float64,
    )
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(K)) or K[0, 0] <= 10.0 or K[1, 1] <= 10.0:
        return {"solved": False, "pose_valid": False, "reason": "invalid_camera_matrix"}
    dist = (
        np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)
        if dist_coeffs is not None
        else np.zeros((5, 1), dtype=np.float64)
    )

    method = cv2.SOLVEPNP_IPPE if hasattr(cv2, "SOLVEPNP_IPPE") else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(obj_pts, quad.reshape(4, 1, 2), K, dist, flags=method)
    if not ok or not np.all(np.isfinite(tvec)):
        return {"solved": False, "pose_valid": False, "reason": "solvePnP_failed"}

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    reproj_err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - quad, axis=1)))
    R, _ = cv2.Rodrigues(rvec)
    # Plane normal in camera frame is 3rd column of R; angle against camera Z-axis [0,0,1]
    cos_tilt = abs(float(np.clip(R[2, 2], -1.0, 1.0)))
    tilt_deg = float(math.degrees(math.acos(cos_tilt)))
    t_flat = tvec.reshape(-1)
    z_m = float(t_flat[2])
    if z_m <= 0.15 or z_m > 35.0:
        return {"solved": False, "pose_valid": False, "reason": f"implausible_pnp_depth({z_m:.2f}m)"}

    pose_valid = bool(intrinsics_verified and reproj_err < 6.0 and tilt_deg <= 65.0)
    return {
        "solved": True,
        "pose_valid": pose_valid,
        "intrinsics_verified": bool(intrinsics_verified),
        "distance_m": round(z_m, 4),
        "plane_tilt_deg": round(tilt_deg, 2),
        "reprojection_error_px": round(reproj_err, 3),
        "rvec": rvec.flatten().tolist(),
        "tvec": t_flat.tolist(),
        "audit_note": (
            "solvePnP 重投影误差仅反映参照物平面2D-3D拟合残差，不直接等同于人体身高测量精度。"
        ),
    }


NON_GROUNDED_BY_DEFAULT_TYPES = frozenset({
    "a4_paper",
    "bank_card",
    "checkerboard",
    "aruco_marker",
    "ruler_30cm",
    "handheld",
    "custom",
})


def _infer_default_grounding(
    object_type: str,
    is_grounded_on_floor: Optional[bool] = None,
    ground_contact_confidence: Optional[float] = None,
    reference_bottom_height_cm: Optional[float] = None,
    placement_type: Optional[str] = None,
) -> Tuple[bool, float, Optional[float], str, List[str]]:
    """Determine explicit, physically honest reference-to-floor grounding state."""
    warns: List[str] = []
    p_type = placement_type or "unknown"

    if p_type == "handheld" or object_type == "handheld":
        if is_grounded_on_floor is True:
            warns.append("手持参照物不能标记为地面接触，已强制重置 is_grounded_on_floor=False。")
        return False, 0.0, None, "handheld", warns

    if reference_bottom_height_cm is not None and reference_bottom_height_cm > 2.0:
        if is_grounded_on_floor is True:
            warns.append(
                f"参照物底边离地高度为 {reference_bottom_height_cm:.1f}cm，与落地标记矛盾，已重置 is_grounded_on_floor=False。"
            )
        p_out = p_type if p_type not in ("unknown", "floor_standing") else "suspended"
        return False, 0.0, float(reference_bottom_height_cm), p_out, warns

    if is_grounded_on_floor is False or p_type in ("suspended", "wall_mounted_elevated"):
        p_out = p_type if p_type != "unknown" else "suspended"
        return False, 0.0, reference_bottom_height_cm, p_out, warns

    if is_grounded_on_floor is True:
        if object_type in ("door_frame", "ruler_100cm"):
            conf = float(ground_contact_confidence) if ground_contact_confidence is not None else 0.85
            return True, float(np.clip(conf, 0.0, 1.0)), 0.0, "floor_standing", warns
        conf = float(ground_contact_confidence) if ground_contact_confidence is not None else 0.60
        return True, float(np.clip(conf, 0.0, 1.0)), 0.0, "floor_standing", warns

    if object_type == "door_frame":
        return True, 0.85, 0.0, "floor_standing", warns
    if object_type == "ruler_100cm":
        return True, 0.80, 0.0, "floor_standing", warns

    return False, 0.0, reference_bottom_height_cm, ("suspended" if p_type == "unknown" else p_type), warns


class ReferenceDetector:
    """Detects physical calibration references automatically or builds validated specs from user input."""

    def __init__(self, catalog: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        self.catalog = catalog or REFERENCE_CATALOG

    def detect_all(
        self,
        image_bgr: np.ndarray,
        person_masks: Optional[List[np.ndarray]] = None,
        enable_door_frame: bool = True,
        checkerboard_square_size_cm: Optional[float] = None,
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
        intrinsics_verified: bool = True,
    ) -> List[ReferenceObjectResult]:
        """Run automatic detection cascade + optional solvePnP 3D distance estimation."""
        if image_bgr is None or image_bgr.size == 0:
            return []

        h, w = image_bgr.shape[:2]
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        if person_masks:
            for m in person_masks:
                if m is not None and m.shape[:2] == (h, w):
                    fg_mask = np.maximum(fg_mask, (m > 0).astype(np.uint8))

        detected: List[ReferenceObjectResult] = []
        detected.extend(self._detect_checkerboard(image_bgr, square_size_cm=checkerboard_square_size_cm))
        detected.extend(self._detect_aruco(image_bgr))
        detected.extend(self._detect_planar_cards_and_a4(image_bgr, fg_mask))
        detected.extend(self._detect_ruler(image_bgr, fg_mask))
        if enable_door_frame and not any(d.size_reliability >= 0.90 for d in detected):
            detected.extend(self._detect_door_frame(image_bgr, fg_mask))

        if camera_matrix is not None:
            for ref in detected:
                self.enrich_with_pnp(
                    ref, camera_matrix, dist_coeffs, intrinsics_verified=intrinsics_verified
                )

        detected.sort(key=lambda r: r.size_reliability * r.detection_confidence, reverse=True)
        return detected

    @staticmethod
    def enrich_with_pnp(
        ref: ReferenceObjectResult,
        camera_matrix: np.ndarray,
        dist_coeffs: Optional[np.ndarray] = None,
        intrinsics_verified: bool = True,
    ) -> ReferenceObjectResult:
        """Solve 6-DoF planar pose via OpenCV solvePnP to obtain 3D position, distance & tilt."""
        if ref.corners_xy and len(ref.corners_xy) == 4 and ref.known_width_cm and ref.known_height_cm:
            pnp = solve_reference_pnp(
                ref.corners_xy,
                ref.known_width_cm,
                ref.known_height_cm,
                camera_matrix,
                dist_coeffs,
                intrinsics_verified=intrinsics_verified,
            )
            if pnp.get("solved"):
                ref.pnp_distance_m = float(pnp["distance_m"])
                ref.pnp_reprojection_error_px = float(pnp["reprojection_error_px"])
                ref.plane_normal_tilt_deg = float(pnp["plane_tilt_deg"])
                ref.pnp_tvec_m = [float(v) for v in pnp["tvec"]]
                ref.pnp_rvec = [float(v) for v in pnp["rvec"]]
                ref.pnp_intrinsics_verified = bool(pnp["intrinsics_verified"])
                ref.reference_pose_valid = bool(pnp["pose_valid"] and ref.scale_confirmed)
                if not intrinsics_verified:
                    ref.warnings.append(
                        "solvePnP 使用了未经标定的先验相机内参，reference_pose_valid=False，禁止仅因重投影误差小而认定标定准确。"
                    )
                if ref.plane_normal_tilt_deg > 22.0:
                    ref.warnings.append(
                        f"solvePnP 检测到参照物平面相对镜头倾斜约 {ref.plane_normal_tilt_deg:.1f}°，请确认是否正对相机。"
                    )
            else:
                ref.reference_pose_valid = False
        return ref

    def from_user_specification(
        self,
        object_type: str,
        corners_xy: Optional[List[List[float]]] = None,
        bbox_xyxy: Optional[Tuple[float, float, float, float]] = None,
        known_height_cm: Optional[float] = None,
        known_width_cm: Optional[float] = None,
        is_grounded_on_floor: Optional[bool] = None,
        ground_contact_confidence: Optional[float] = None,
        reference_bottom_height_cm: Optional[float] = None,
        placement_type: Optional[str] = None,
        scale_confirmed: bool = True,
    ) -> ReferenceObjectResult:
        """Create a validated ReferenceObjectResult from user-annotated box or 4-point quad."""
        meta = self.catalog.get(object_type, self.catalog["custom"])
        h_cm = known_height_cm if known_height_cm is not None else meta.get("height_cm")
        w_cm = known_width_cm if known_width_cm is not None else meta.get("width_cm")
        size_rel = float(meta.get("size_reliability", 0.85))
        if object_type == "door_frame" and known_height_cm is not None:
            size_rel = 0.93

        warnings: List[str] = []
        if corners_xy is not None and len(corners_xy) == 4:
            quad = order_quad_corners(np.asarray(corners_xy, dtype=np.float32))
        elif bbox_xyxy is not None:
            x1, y1, x2, y2 = bbox_xyxy
            quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        else:
            raise ValueError("Must provide either 4 corners_xy or bbox_xyxy for user reference.")

        H_list, px_w, px_h, aspect_err, tilt_deg = _compute_quad_homography(quad, w_cm, h_cm)
        x1, y1 = float(quad[:, 0].min()), float(quad[:, 1].min())
        x2, y2 = float(quad[:, 0].max()), float(quad[:, 1].max())
        bbox = BBox(x1, y1, x2, y2, confidence=0.95, label=object_type, model_name="user_specified")

        grounded, g_conf, bot_h_cm, p_type, g_warns = _infer_default_grounding(
            object_type=object_type,
            is_grounded_on_floor=is_grounded_on_floor,
            ground_contact_confidence=ground_contact_confidence,
            reference_bottom_height_cm=reference_bottom_height_cm,
            placement_type=placement_type,
        )
        warnings.extend(g_warns)

        if px_h < 24.0:
            warnings.append(f"参照物在画面中垂直像素高度仅 {px_h:.1f}px，像素量化误差较大。")
        if aspect_err > 0.20:
            warnings.append(
                f"参照物长宽比偏差达 {aspect_err*100:.1f}%，可能存在明显透视倾斜或标注框不准确。"
            )
        if object_type == "door_frame" and known_height_cm is None:
            warnings.append("门框高度采用常见默认先验 (205cm)，若实际门框非此尺寸将引入系统误差。")

        return ReferenceObjectResult(
            object_type=object_type,
            known_height_cm=float(h_cm) if h_cm is not None else None,
            known_width_cm=float(w_cm) if w_cm is not None else None,
            bbox=bbox,
            corners_xy=quad.tolist(),
            pixel_height=px_h,
            pixel_width=px_w,
            detection_confidence=0.95,
            size_reliability=size_rel,
            detection_method="user_specified",
            perspective_aspect_error=aspect_err,
            plane_normal_tilt_deg=tilt_deg,
            homography_matrix=H_list,
            scale_confirmed=scale_confirmed,
            is_grounded_on_floor=grounded,
            ground_contact_confidence=g_conf,
            reference_bottom_height_cm=bot_h_cm,
            placement_type=p_type,
            warnings=warnings,
        )

    def _detect_checkerboard(
        self, image_bgr: np.ndarray, square_size_cm: Optional[float] = None
    ) -> List[ReferenceObjectResult]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        meta = self.catalog.get("checkerboard", DEFAULT_REFERENCE_CATALOG["checkerboard"])
        scale_confirmed = square_size_cm is not None and square_size_cm > 0
        sq_cm = float(square_size_cm) if scale_confirmed else float(meta.get("square_size_cm", 3.0))
        cb_warnings: List[str] = []
        if not scale_confirmed:
            cb_warnings.append(
                f"自动检出棋盘格但未显式提供实测方格边长（暂按默认 {sq_cm:.1f}cm 估算）；"
                "若实际印刷方格尺寸不同将引发系统缩放偏差，请在参数中传入 checkerboard_square_size_cm！"
            )

        # Try common inner corner grids: (8,6), (7,5), (6,4), (9,6)
        for cols, rows in [(8, 6), (7, 5), (6, 4), (9, 6), (5, 4)]:
            found, corners = False, None
            try:
                found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
            except Exception:
                found, corners = cv2.findChessboardCorners(
                    gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK
                )
            if found and corners is not None and len(corners) == cols * rows:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (5, 5), (-1, -1), criteria)
                c = corners.reshape(rows, cols, 2)
                outer = order_quad_corners(np.array([c[0, 0], c[0, -1], c[-1, -1], c[-1, 0]], dtype=np.float32))
                kw = (cols - 1) * sq_cm
                kh = (rows - 1) * sq_cm
                H_list, px_w, px_h, aspect_err, tilt_deg = _compute_quad_homography(outer, kw, kh)
                bbox = BBox(
                    float(outer[:, 0].min()),
                    float(outer[:, 1].min()),
                    float(outer[:, 0].max()),
                    float(outer[:, 1].max()),
                    confidence=0.98,
                    label="checkerboard",
                    model_name="opencv_checkerboard",
                )
                return [
                    ReferenceObjectResult(
                        object_type="checkerboard",
                        known_height_cm=kh,
                        known_width_cm=kw,
                        bbox=bbox,
                        corners_xy=outer.tolist(),
                        pixel_height=px_h,
                        pixel_width=px_w,
                        detection_confidence=0.98,
                        size_reliability=0.995 if scale_confirmed else 0.55,
                        detection_method="auto_checkerboard",
                        perspective_aspect_error=aspect_err,
                        plane_normal_tilt_deg=tilt_deg,
                        homography_matrix=H_list,
                        scale_confirmed=scale_confirmed,
                        is_grounded_on_floor=False,
                        ground_contact_confidence=0.0,
                        placement_type="suspended",
                        warnings=cb_warnings,
                    )
                ]
        return []

    def _detect_aruco(
        self,
        image_bgr: np.ndarray,
        aruco_size_cm: Optional[float] = None,
    ) -> List[ReferenceObjectResult]:
        if not hasattr(cv2, "aruco"):
            return []
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        meta = self.catalog.get("aruco_marker", DEFAULT_REFERENCE_CATALOG["aruco_marker"])
        w_cm = float(aruco_size_cm) if aruco_size_cm and aruco_size_cm > 0 else float(meta.get("width_cm", 20.0))
        h_cm = float(aruco_size_cm) if aruco_size_cm and aruco_size_cm > 0 else float(meta.get("height_cm", 20.0))
        scale_confirmed = bool(aruco_size_cm is not None and aruco_size_cm > 0)
        results: List[ReferenceObjectResult] = []

        for dict_id in (cv2.aruco.DICT_4X4_50, cv2.aruco.DICT_5X5_50, cv2.aruco.DICT_6X6_50):
            try:
                aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
                if hasattr(cv2.aruco, "ArucoDetector"):
                    params = cv2.aruco.DetectorParameters()
                    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
                    corners_list, ids, _ = detector.detectMarkers(gray)
                else:
                    params = cv2.aruco.DetectorParameters_create()
                    corners_list, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
            except Exception:
                continue
            if ids is not None and len(corners_list) > 0:
                for quad_raw, mid in zip(corners_list, ids.flatten()):
                    quad = order_quad_corners(quad_raw.reshape(4, 2))
                    H_list, px_w, px_h, aspect_err, tilt_deg = _compute_quad_homography(quad, w_cm, h_cm)
                    bbox = BBox(
                        float(quad[:, 0].min()),
                        float(quad[:, 1].min()),
                        float(quad[:, 0].max()),
                        float(quad[:, 1].max()),
                        confidence=0.97,
                        label=f"aruco_{int(mid)}",
                        model_name="opencv_aruco",
                    )
                    results.append(
                        ReferenceObjectResult(
                            object_type="aruco_marker",
                            known_height_cm=h_cm,
                            known_width_cm=w_cm,
                            bbox=bbox,
                            corners_xy=quad.tolist(),
                            pixel_height=px_h,
                            pixel_width=px_w,
                            detection_confidence=0.97,
                            size_reliability=0.995 if scale_confirmed else 0.70,
                            detection_method="auto_aruco",
                            perspective_aspect_error=aspect_err,
                            plane_normal_tilt_deg=tilt_deg,
                            homography_matrix=H_list,
                            scale_confirmed=scale_confirmed,
                            is_grounded_on_floor=False,
                            ground_contact_confidence=0.0,
                            placement_type="suspended",
                        )
                    )
                break
        return results

    def _detect_planar_cards_and_a4(
        self, image_bgr: np.ndarray, fg_mask: np.ndarray
    ) -> List[ReferenceObjectResult]:
        """Detect crisp high-contrast rectangular sheets (A4 paper / bank card) outside person masks."""
        h, w = image_bgr.shape[:2]
        img_area = float(h * w)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Combine Canny edge map and bright low-saturation white-sheet mask (A4 paper)
        edges = cv2.Canny(blurred, 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        white_sheet = ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 185)).astype(np.uint8) * 255
        white_sheet = cv2.morphologyEx(white_sheet, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        white_sheet = cv2.morphologyEx(white_sheet, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        candidates: List[ReferenceObjectResult] = []
        for source_name, bin_map in [("white_sheet", white_sheet), ("canny", edges)]:
            contours, _ = cv2.findContours(bin_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < max(400.0, 0.0008 * img_area) or area > 0.35 * img_area:
                    continue
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
                if len(approx) != 4 or not cv2.isContourConvex(approx):
                    continue

                quad = order_quad_corners(approx.reshape(4, 2))
                # Reject if >60% inside a person mask (avoid detecting white shirts/pockets as A4!)
                poly_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillConvexPoly(poly_mask, quad.astype(np.int32), 1)
                poly_area = max(1, int(poly_mask.sum()))
                if fg_mask.sum() > 0:
                    overlap_person = float((poly_mask & fg_mask).sum()) / poly_area
                    if overlap_person > 0.60:
                        continue

                # Check rectangularity (interior angles near 90 deg modulo perspective)
                rect_area = cv2.minAreaRect(quad)
                rw, rh = rect_area[1]
                if min(rw, rh) < 16.0:
                    continue
                solidity = area / max(1.0, rw * rh)
                if solidity < 0.80:
                    continue

                # Compute aspect ratio (long / short)
                tl, tr, br, bl = quad
                e_w = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
                e_h = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
                long_s, short_s = max(e_w, e_h), max(1.0, min(e_w, e_h))
                ar = float(long_s / short_s)

                # Interior uniformity check (A4 paper / card has fairly uniform brightness/color)
                patch_vals = gray[poly_mask > 0]
                mean_lum = float(patch_vals.mean()) if len(patch_vals) > 0 else 0.0
                std_lum = float(patch_vals.std()) if len(patch_vals) > 0 else 999.0

                # Match A4 paper (AR = 1.414)
                if abs(ar - 1.414) <= 0.16 and source_name == "white_sheet" and mean_lum >= 180.0 and std_lum <= 38.0:
                    is_portrait = e_h >= e_w
                    kw, kh = (21.0, 29.7) if is_portrait else (29.7, 21.0)
                    H_list, px_w, px_h, aspect_err, tilt_deg = _compute_quad_homography(quad, kw, kh)
                    conf = float(np.clip(0.92 - aspect_err * 1.4 - (std_lum / 120.0), 0.55, 0.94))
                    bbox = BBox(
                        float(quad[:, 0].min()),
                        float(quad[:, 1].min()),
                        float(quad[:, 0].max()),
                        float(quad[:, 1].max()),
                        confidence=conf,
                        label="a4_paper",
                        model_name="auto_a4_contour",
                    )
                    candidates.append(
                        ReferenceObjectResult(
                            object_type="a4_paper",
                            known_height_cm=kh,
                            known_width_cm=kw,
                            bbox=bbox,
                            corners_xy=quad.tolist(),
                            pixel_height=px_h,
                            pixel_width=px_w,
                            detection_confidence=conf,
                            size_reliability=0.96,
                            detection_method="auto_contour",
                            perspective_aspect_error=aspect_err,
                            plane_normal_tilt_deg=tilt_deg,
                            homography_matrix=H_list,
                            is_grounded_on_floor=False,
                            ground_contact_confidence=0.0,
                            placement_type="suspended",
                        )
                    )
                # Match Bank Card (AR = 1.586, smaller area)
                elif abs(ar - 1.586) <= 0.12 and area < 0.04 * img_area and std_lum <= 48.0 and solidity >= 0.88:
                    is_landscape = e_w >= e_h
                    kw, kh = (8.56, 5.398) if is_landscape else (5.398, 8.56)
                    H_list, px_w, px_h, aspect_err, tilt_deg = _compute_quad_homography(quad, kw, kh)
                    conf = float(np.clip(0.80 - aspect_err * 1.5, 0.45, 0.85))
                    bbox = BBox(
                        float(quad[:, 0].min()),
                        float(quad[:, 1].min()),
                        float(quad[:, 0].max()),
                        float(quad[:, 1].max()),
                        confidence=conf,
                        label="bank_card",
                        model_name="auto_card_contour",
                    )
                    candidates.append(
                        ReferenceObjectResult(
                            object_type="bank_card",
                            known_height_cm=kh,
                            known_width_cm=kw,
                            bbox=bbox,
                            corners_xy=quad.tolist(),
                            pixel_height=px_h,
                            pixel_width=px_w,
                            detection_confidence=conf,
                            size_reliability=0.98,
                            detection_method="auto_contour",
                            perspective_aspect_error=aspect_err,
                            plane_normal_tilt_deg=tilt_deg,
                            homography_matrix=H_list,
                            is_grounded_on_floor=False,
                            ground_contact_confidence=0.0,
                            placement_type="suspended",
                            warnings=["银行卡尺寸较小，请确认与人物在同一深度平面以避免放大误差。"],
                        )
                    )

        # Deduplicate overlapping quads
        dedup: List[ReferenceObjectResult] = []
        for cand in sorted(candidates, key=lambda c: c.detection_confidence, reverse=True):
            if all(
                abs(cand.bbox.center[0] - k.bbox.center[0]) > 20 or abs(cand.bbox.center[1] - k.bbox.center[1]) > 20
                for k in dedup
                if cand.bbox and k.bbox
            ):
                dedup.append(cand)
        return dedup[:3]

    def _detect_ruler(self, image_bgr: np.ndarray, fg_mask: np.ndarray) -> List[ReferenceObjectResult]:
        """Detect vertical/horizontal high-aspect-ratio graduated ruler bars via periodic tick energy."""
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 60, 160)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:25]:
            area = float(cv2.contourArea(cnt))
            if area < 400.0:
                continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (rw, rh), _ = rect
            short_s, long_s = min(rw, rh), max(rw, rh)
            if short_s < 8.0 or long_s < 0.15 * h:
                continue
            ar = long_s / short_s
            if not (6.5 <= ar <= 35.0):
                continue
            box_pts = order_quad_corners(cv2.boxPoints(rect))
            # Check periodic tick-mark FFT energy along the long axis of the ruler strip
            x1, y1 = max(0, int(box_pts[:, 0].min())), max(0, int(box_pts[:, 1].min()))
            x2, y2 = min(w, int(box_pts[:, 0].max())), min(h, int(box_pts[:, 1].max()))
            if y2 - y1 < 30 or x2 - x1 < 8:
                continue
            if fg_mask[y1:y2, x1:x2].mean() > 0.55:
                continue
            patch = gray[y1:y2, x1:x2].astype(np.float32)
            profile = patch.mean(axis=1) if (y2 - y1) >= (x2 - x1) else patch.mean(axis=0)
            profile = profile - profile.mean()
            spec = np.abs(np.fft.rfft(profile))
            if len(spec) < 12:
                continue
            high_band = spec[5:len(spec) // 2]
            peak_ratio = float(high_band.max() / (np.median(high_band) + 1e-5))
            if peak_ratio > 6.5:
                ref_type = "ruler_100cm" if ar > 15.0 else "ruler_30cm"
                meta = self.catalog.get(ref_type, DEFAULT_REFERENCE_CATALOG[ref_type])
                H_list, px_w, px_h, aspect_err, tilt_deg = _compute_quad_homography(
                    box_pts, meta["width_cm"], meta["height_cm"]
                )
                return [
                    ReferenceObjectResult(
                        object_type=ref_type,
                        known_height_cm=float(meta["height_cm"]),
                        known_width_cm=float(meta["width_cm"]),
                        bbox=BBox(float(x1), float(y1), float(x2), float(y2), 0.78, ref_type, "auto_ruler_fft"),
                        corners_xy=box_pts.tolist(),
                        pixel_height=px_h,
                        pixel_width=px_w,
                        detection_confidence=0.78,
                        size_reliability=float(meta["size_reliability"]),
                        detection_method="auto_ruler_fft",
                        perspective_aspect_error=aspect_err,
                        plane_normal_tilt_deg=tilt_deg,
                        homography_matrix=H_list,
                        is_grounded_on_floor=(ref_type == "ruler_100cm"),
                        ground_contact_confidence=(0.75 if ref_type == "ruler_100cm" else 0.0),
                        reference_bottom_height_cm=(0.0 if ref_type == "ruler_100cm" else None),
                        placement_type=("floor_standing" if ref_type == "ruler_100cm" else "suspended"),
                        warnings=["自动检测到的标尺长度采用默认规格，请在工作台中确认标尺实际量程。"],
                    )
                ]
        return []

    def _detect_door_frame(self, image_bgr: np.ndarray, fg_mask: np.ndarray) -> List[ReferenceObjectResult]:
        """Detect structural rectangular door frames from long vertical & top lintel line segments."""
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 140)
        if fg_mask.sum() > 0:
            edges[fg_mask > 0] = 0

        lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=80, minLineLength=int(0.28 * h), maxLineGap=25)
        if lines is None or len(lines) < 2:
            return []

        verticals: List[Tuple[float, float, float]] = []  # (x_mean, y_top, y_bot)
        horizontals: List[Tuple[float, float, float]] = []  # (y_mean, x_left, x_right)
        for seg in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = [float(v) for v in seg]
            angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            length = math.hypot(x2 - x1, y2 - y1)
            if 82.0 <= angle <= 98.0 and length >= 0.35 * h:
                verticals.append((0.5 * (x1 + x2), min(y1, y2), max(y1, y2)))
            elif (angle <= 8.0 or angle >= 172.0) and length >= 0.12 * w:
                horizontals.append((0.5 * (y1 + y2), min(x1, x2), max(x1, x2)))

        if len(verticals) < 2 or not horizontals:
            return []

        verticals.sort(key=lambda v: v[0])
        best_pair: Optional[Tuple[float, float, float, float, float]] = None
        for i in range(len(verticals)):
            for j in range(i + 1, len(verticals)):
                x_l, yt_l, yb_l = verticals[i]
                x_r, yt_r, yb_r = verticals[j]
                span_w = x_r - x_l
                if span_w < 0.14 * w or span_w > 0.65 * w:
                    continue
                y_top = 0.5 * (yt_l + yt_r)
                y_bot = max(yb_l, yb_r)
                span_h = y_bot - y_top
                ar = span_h / max(1.0, span_w)
                if not (1.9 <= ar <= 3.1):
                    continue
                # Verify there is a lintel horizontal line near y_top spanning x_l..x_r
                lintel_ok = any(
                    abs(hy - y_top) <= 0.08 * h and hx1 <= x_l + 0.15 * span_w and hx2 >= x_r - 0.15 * span_w
                    for hy, hx1, hx2 in horizontals
                )
                if lintel_ok:
                    score = 1.0 - abs(ar - 2.56) / 1.5
                    if best_pair is None or score > best_pair[4]:
                        best_pair = (x_l, y_top, x_r, y_bot, score)

        if best_pair is None:
            return []

        x_l, y_top, x_r, y_bot, score = best_pair
        quad = np.array([[x_l, y_top], [x_r, y_top], [x_r, y_bot], [x_l, y_bot]], dtype=np.float32)
        meta = self.catalog.get("door_frame", DEFAULT_REFERENCE_CATALOG["door_frame"])
        H_list, px_w, px_h, aspect_err, tilt_deg = _compute_quad_homography(
            quad, float(meta["width_cm"]), float(meta["height_cm"])
        )
        conf = float(np.clip(0.55 + 0.20 * score, 0.50, 0.78))
        return [
            ReferenceObjectResult(
                object_type="door_frame",
                known_height_cm=float(meta["height_cm"]),
                known_width_cm=float(meta["width_cm"]),
                bbox=BBox(x_l, y_top, x_r, y_bot, conf, "door_frame", "auto_doorframe_lines"),
                corners_xy=quad.tolist(),
                pixel_height=px_h,
                pixel_width=px_w,
                detection_confidence=conf,
                size_reliability=float(meta["size_reliability"]),
                detection_method="auto_structural_lines",
                perspective_aspect_error=aspect_err,
                plane_normal_tilt_deg=tilt_deg,
                homography_matrix=H_list,
                warnings=[
                    "自动检测到疑似标准门框（默认 205cm×80cm），门框实际高度可能因建筑规范差异波动 ±5cm，建议人工核对。"
                ],
                is_grounded_on_floor=True,
                ground_contact_confidence=0.85,
                reference_bottom_height_cm=0.0,
                placement_type="floor_standing",
            )
        ]


# Phase 02 canonical engine alias
ReferenceCalibrationEngine = ReferenceDetector
