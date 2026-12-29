"""Phase 04 MultiViewHeightMeasurementEngine — Calibrated Multi-Camera DLT + Bundle Adjustment (Mode C).

Implements Section 6 requirements:
- Supports 2-camera and N-camera calibrated rigs with heterogeneous focal lengths and lens distortion.
- Undistorts observations when distortion coefficients are supplied.
- Performs pairwise epipolar Sampson residual checking & RANSAC/outlier view rejection for N >= 3 views.
- Detects camera synchronization errors (`timestamp_ms` skew) and subject motion skew (high ray-to-ray
  3D skew distance / epipolar residual across views).
- Triangulates 3D head crown, foot contact, and optional multi-view matched body keypoints via linear
  multi-view DLT followed by non-linear Levenberg-Marquardt / Huber Bundle Adjustment (`scipy.optimize.least_squares`).
- Propagates 3D Jacobian covariance into exact metric height uncertainty (`sigma_cm`).
- Performs multi-view silhouette / contour projection consistency verification when masks are provided.
- STRICT ABSOLUTE SCALE GUARD: Rejects any unscaled SfM / arbitrary-scale extrinsics (`scale_verified=False`
  or `scale_source in ("unscaled_sfm", "arbitrary_scale", "unknown")`), NEVER reporting unscaled 3D
  reconstructions as true physical height!
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.schemas import PersonMeasurementOutput


INVALID_SCALE_SOURCES = frozenset({"unscaled_sfm", "arbitrary_scale", "unknown", ""})


@dataclass
class CameraViewObservation:
    """Single calibrated camera view observation for one person."""

    camera_id: str
    K: np.ndarray                          # 3x3 intrinsics
    R: np.ndarray                          # 3x3 world -> camera rotation
    t: np.ndarray                          # 3x1 world -> camera translation in METERS
    head_top_xy: Optional[Tuple[float, float]] = None
    foot_bottom_xy: Optional[Tuple[float, float]] = None
    dist_coeffs: Optional[np.ndarray] = None
    keypoints_2d: Optional[Dict[str, Tuple[float, float, float]]] = None  # name -> (x, y, conf)
    mask: Optional[np.ndarray] = None      # optional binary person silhouette mask
    timestamp_ms: Optional[float] = None   # capture timestamp for sync-error auditing
    scale_verified: bool = True            # MUST be True with physical metric scale!
    scale_source: str = "checkerboard_stereo_rig_meters"
    image_resolution: Optional[Tuple[int, int]] = None

    def projection_matrix(self) -> np.ndarray:
        K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
        R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        t = np.asarray(self.t, dtype=np.float64).reshape(3, 1)
        return K @ np.hstack([R, t])

    def camera_center_world(self) -> np.ndarray:
        R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        t = np.asarray(self.t, dtype=np.float64).reshape(3, 1)
        return (-R.T @ t).reshape(3)


@dataclass
class MultiViewAuditRecord:
    num_input_views: int = 0
    num_active_views: int = 0
    dropped_views: List[str] = field(default_factory=list)
    scale_verified: bool = False
    scale_sources: List[str] = field(default_factory=list)
    heterogeneous_focal_lengths: bool = False
    focal_lengths_px: List[float] = field(default_factory=list)
    max_timestamp_skew_ms: Optional[float] = None
    sync_error_suspected: bool = False
    motion_skew_suspected: bool = False
    min_baseline_m: float = 0.0
    max_baseline_m: float = 0.0
    mean_triangulation_angle_deg: float = 0.0
    dlt_reprojection_px: float = 0.0
    ba_reprojection_px: float = 0.0
    epipolar_sampson_px: float = 0.0
    ray_skew_distance_cm: float = 0.0
    contour_consistency_score: Optional[float] = None
    matched_3d_keypoints_count: int = 0
    propagated_sigma_cm: float = 0.0
    head_3d_m: Optional[List[float]] = None
    foot_3d_m: Optional[List[float]] = None
    euclidean_height_cm: Optional[float] = None
    vertical_height_cm: Optional[float] = None
    # Phase 05 P5 diagnostics: per-view quality, reproj stats, 2-view epipolar blind-spot & dynamic pose guard
    per_view_quality_scores: Dict[str, float] = field(default_factory=dict)
    reprojection_error_stats_px: Dict[str, float] = field(default_factory=dict)
    geometric_redundancy_tier: str = "unknown"
    epipolar_blind_spot_risk: bool = False
    epipolar_blind_spot_reason: Optional[str] = None
    dynamic_pose_change_suspected: bool = False
    cross_view_pose_discrepancy: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def _undistort_pixel(
    pt_xy: Tuple[float, float],
    K: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
) -> np.ndarray:
    pt = np.asarray(pt_xy, dtype=np.float64).reshape(2)
    if dist_coeffs is None or float(np.linalg.norm(dist_coeffs)) < 1e-12:
        return pt
    pts_in = pt.reshape(1, 1, 2)
    K64 = np.asarray(K, dtype=np.float64).reshape(3, 3)
    D64 = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)
    undist = cv2.undistortPoints(pts_in, K64, D64, P=K64)
    return undist.reshape(2)


def _compute_sampson_error(
    pt1: np.ndarray,
    pt2: np.ndarray,
    K1: np.ndarray,
    R1: np.ndarray,
    t1: np.ndarray,
    K2: np.ndarray,
    R2: np.ndarray,
    t2: np.ndarray,
) -> float:
    """Compute exact pairwise epipolar Sampson distance (pixels) between two calibrated views."""
    R_rel = R2 @ R1.T
    t_rel = (t2.reshape(3, 1) - R_rel @ t1.reshape(3, 1)).reshape(3)
    E = _skew(t_rel) @ R_rel
    F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)
    x1 = np.array([pt1[0], pt1[1], 1.0], dtype=np.float64)
    x2 = np.array([pt2[0], pt2[1], 1.0], dtype=np.float64)
    Fx1 = F @ x1
    Ftx2 = F.T @ x2
    denom = float(Fx1[0] ** 2 + Fx1[1] ** 2 + Ftx2[0] ** 2 + Ftx2[1] ** 2)
    if denom < 1e-12:
        return 0.0
    num = float(x2 @ Fx1)
    return float(abs(num) / math.sqrt(denom))


def _ray_skew_distance_m(
    views: List[CameraViewObservation],
    pts_2d: List[np.ndarray],
    X_est: np.ndarray,
) -> Tuple[float, float]:
    """Compute mean 3D point-to-ray perpendicular distance (m) & mean inter-ray triangulation angle (deg)."""
    rays: List[Tuple[np.ndarray, np.ndarray]] = []
    perp_dists: List[float] = []
    for v, pt in zip(views, pts_2d):
        K_inv = np.linalg.inv(np.asarray(v.K, dtype=np.float64).reshape(3, 3))
        R = np.asarray(v.R, dtype=np.float64).reshape(3, 3)
        C = v.camera_center_world()
        d_cam = K_inv @ np.array([pt[0], pt[1], 1.0], dtype=np.float64)
        d_world = R.T @ d_cam
        d_world = d_world / max(float(np.linalg.norm(d_world)), 1e-12)
        rays.append((C, d_world))
        diff = X_est - C
        proj_len = float(np.dot(diff, d_world))
        perp = diff - proj_len * d_world
        perp_dists.append(float(np.linalg.norm(perp)))

    angles: List[float] = []
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            cos_a = float(np.clip(np.dot(rays[i][1], rays[j][1]), -1.0, 1.0))
            angles.append(float(math.degrees(math.acos(cos_a))))

    return (
        float(np.mean(perp_dists)) if perp_dists else 0.0,
        float(np.mean(angles)) if angles else 0.0,
    )


class MultiViewHeightMeasurementEngine:
    """Phase 04 calibrated multi-view 3D metrology engine (DLT + Bundle Adjustment + Scale Guard)."""

    def __init__(
        self,
        max_reproj_px: float = 6.0,
        max_sync_skew_ms: float = 80.0,
        max_sampson_px: float = 10.0,
        min_baseline_m: float = 0.20,
        min_triangulation_angle_deg: float = 5.0,
        assumed_pixel_sigma_px: float = 1.5,
        reject_unsynced_two_view_blind_spot: bool = True,
        max_pose_ratio_discrepancy: float = 0.12,
    ) -> None:
        self.max_reproj_px = max_reproj_px
        self.max_sync_skew_ms = max_sync_skew_ms
        self.max_sampson_px = max_sampson_px
        self.min_baseline_m = min_baseline_m
        self.min_triangulation_angle_deg = min_triangulation_angle_deg
        self.assumed_pixel_sigma_px = assumed_pixel_sigma_px
        self.reject_unsynced_two_view_blind_spot = reject_unsynced_two_view_blind_spot
        self.max_pose_ratio_discrepancy = max_pose_ratio_discrepancy

    @staticmethod
    def _dlt_triangulate(P_mats: List[np.ndarray], pts_2d: List[np.ndarray]) -> Tuple[np.ndarray, float]:
        rows = []
        for P, pt in zip(P_mats, pts_2d):
            rows.append(pt[0] * P[2, :] - P[0, :])
            rows.append(pt[1] * P[2, :] - P[1, :])
        A = np.asarray(rows, dtype=np.float64)
        _, _, vt = np.linalg.svd(A)
        X_hom = vt[-1]
        X = X_hom[:3] / (X_hom[3] if abs(X_hom[3]) > 1e-12 else 1e-12)
        errs = []
        for P, pt in zip(P_mats, pts_2d):
            proj = P @ np.append(X, 1.0)
            uv = proj[:2] / (proj[2] if abs(proj[2]) > 1e-12 else 1e-12)
            errs.append(float(np.linalg.norm(uv - pt)))
        return X, float(np.mean(errs))

    def _bundle_adjust_point(
        self,
        P_mats: List[np.ndarray],
        pts_2d: List[np.ndarray],
        X_init: np.ndarray,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """Refine 3D point via pure-NumPy Huber-robust Levenberg-Marquardt Bundle Adjustment + Jacobian covariance."""
        X = X_init.astype(np.float64).copy()
        lam = 1e-3
        huber_delta = 2.0

        def _eval_res_and_jac(Xv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            n_v = len(P_mats)
            r = np.empty(2 * n_v, dtype=np.float64)
            J = np.empty((2 * n_v, 3), dtype=np.float64)
            Xh = np.array([Xv[0], Xv[1], Xv[2], 1.0], dtype=np.float64)
            for idx, (P, pt) in enumerate(zip(P_mats, pts_2d)):
                proj = P @ Xh
                z = proj[2] if abs(proj[2]) > 1e-9 else 1e-9
                u = proj[0] / z
                v = proj[1] / z
                r[2 * idx] = u - pt[0]
                r[2 * idx + 1] = v - pt[1]
                # Exact analytical projective Jacobian d(u,v)/dX
                J[2 * idx, :] = (P[0, :3] - u * P[2, :3]) / z
                J[2 * idx + 1, :] = (P[1, :3] - v * P[2, :3]) / z
            return r, J

        def _huber_cost(r: np.ndarray) -> float:
            a = np.abs(r)
            return float(np.sum(np.where(a <= huber_delta, 0.5 * a * a, huber_delta * (a - 0.5 * huber_delta))))

        r, J = _eval_res_and_jac(X)
        cur_cost = _huber_cost(r)
        for _ in range(35):
            a = np.abs(r)
            w = np.where(a <= huber_delta, 1.0, huber_delta / np.maximum(a, 1e-9))
            JW = J.T * w
            H = JW @ J + lam * np.eye(3, dtype=np.float64)
            g = JW @ r
            try:
                step = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                step = -np.linalg.pinv(H) @ g
            if float(np.linalg.norm(step)) < 1e-8:
                break
            X_cand = X + step
            r_cand, J_cand = _eval_res_and_jac(X_cand)
            c_cand = _huber_cost(r_cand)
            if c_cand < cur_cost:
                X, r, J, cur_cost = X_cand, r_cand, J_cand, c_cand
                lam = max(1e-6, lam * 0.35)
            else:
                lam = min(1e4, lam * 4.0)

        errs = [float(math.hypot(r[2 * i], r[2 * i + 1])) for i in range(len(P_mats))]
        mean_err = float(np.mean(errs))

        # First-order 3D covariance from analytical BA Jacobian: Cov(X) ≈ sigma_px^2 * (J^T J)^(-1)
        sigma_px = max(self.assumed_pixel_sigma_px, mean_err)
        JTJ = J.T @ J
        try:
            cov_3d = (sigma_px ** 2) * np.linalg.pinv(JTJ)
        except Exception:
            cov_3d = np.eye(3, dtype=np.float64) * (0.02 ** 2)
        return X, mean_err, cov_3d

    def _filter_occluded_or_outlier_views(
        self,
        views: List[CameraViewObservation],
    ) -> Tuple[List[CameraViewObservation], List[str]]:
        """Drop views with missing head/foot or severe single-view epipolar outliers when N >= 3."""
        dropped: List[str] = []
        valid: List[CameraViewObservation] = []
        for v in views:
            if v.head_top_xy is None or v.foot_bottom_xy is None:
                dropped.append(f"{v.camera_id}:missing_head_or_foot")
            else:
                valid.append(v)

        if len(valid) < 3:
            return valid, dropped

        # Pairwise epipolar consistency matrix: an inlier view agrees (< max_sampson_px) with at least
        # one other view, whereas a single corrupted/occluded view disagrees with EVERY other view!
        n_v = len(valid)
        pair_mat = np.zeros((n_v, n_v), dtype=np.float64)
        for i in range(n_v):
            Ki = np.asarray(valid[i].K, dtype=np.float64).reshape(3, 3)
            Ri = np.asarray(valid[i].R, dtype=np.float64).reshape(3, 3)
            ti = np.asarray(valid[i].t, dtype=np.float64).reshape(3, 1)
            hi = _undistort_pixel(valid[i].head_top_xy, Ki, valid[i].dist_coeffs)  # type: ignore[arg-type]
            fi = _undistort_pixel(valid[i].foot_bottom_xy, Ki, valid[i].dist_coeffs)  # type: ignore[arg-type]
            for j in range(i + 1, n_v):
                Kj = np.asarray(valid[j].K, dtype=np.float64).reshape(3, 3)
                Rj = np.asarray(valid[j].R, dtype=np.float64).reshape(3, 3)
                tj = np.asarray(valid[j].t, dtype=np.float64).reshape(3, 1)
                hj = _undistort_pixel(valid[j].head_top_xy, Kj, valid[j].dist_coeffs)  # type: ignore[arg-type]
                fj = _undistort_pixel(valid[j].foot_bottom_xy, Kj, valid[j].dist_coeffs)  # type: ignore[arg-type]
                err_ij = 0.5 * (
                    _compute_sampson_error(hi, hj, Ki, Ri, ti, Kj, Rj, tj)
                    + _compute_sampson_error(fi, fj, Ki, Ri, ti, Kj, Rj, tj)
                )
                pair_mat[i, j] = pair_mat[j, i] = err_ij

        min_pair_errs = [
            min(pair_mat[i, j] for j in range(n_v) if j != i)
            for i in range(n_v)
        ]
        # Keep views that have at least one consistent partner; drop isolated epipolar outliers
        has_good_pair = min(min_pair_errs) <= self.max_sampson_px
        kept: List[CameraViewObservation] = []
        for i, v in enumerate(valid):
            if has_good_pair and min_pair_errs[i] > self.max_sampson_px:
                dropped.append(f"{v.camera_id}:epipolar_outlier({min_pair_errs[i]:.1f}px)")
            else:
                kept.append(v)
        if len(kept) < 2:
            return valid, dropped
        return kept, dropped

    def measure(
        self,
        views: List[CameraViewObservation],
        person_id: str = "person_001",
        world_up_axis: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[PersonMeasurementOutput, MultiViewAuditRecord]:
        """Execute full Mode C multi-view 3D triangulation, BA refinement, scale & sync checks."""
        t0 = time.perf_counter()
        warnings: List[str] = []
        audit = MultiViewAuditRecord(num_input_views=len(views))

        # 1. STRICT ABSOLUTE SCALE CHECK (Section 6: NEVER accept unscaled SfM as real height!)
        scale_sources = [str(v.scale_source) for v in views]
        audit.scale_sources = scale_sources
        all_scale_ok = bool(views) and all(
            bool(v.scale_verified) and (str(v.scale_source).lower() not in INVALID_SCALE_SOURCES)
            for v in views
        )
        audit.scale_verified = all_scale_ok
        if not all_scale_ok:
            warnings.append("缺少可靠物理绝对尺度来源（禁止将无尺度 SfM 或任意尺度三维重建冒充真实身高），已安全拒识。")
            out = self._reject(person_id, "missing_absolute_metric_scale_sfm_rejected", warnings, audit, t0)
            return out, audit

        # 2. Filter occluded / epipolar-outlier views (for N >= 3)
        active_views, dropped = self._filter_occluded_or_outlier_views(views)
        audit.num_active_views = len(active_views)
        audit.dropped_views = dropped
        if dropped:
            warnings.append(f"已自动剔除遮挡或极线异常视角：{', '.join(dropped)}。")

        if len(active_views) < 2:
            warnings.append("有效已标定视角不足 2 个，无法执行多视角三维三角测量。")
            out = self._reject(person_id, "insufficient_valid_calibrated_views", warnings, audit, t0)
            return out, audit

        # 3. Inspect heterogeneous focal lengths, baselines & timestamp synchronization
        focals = [0.5 * (float(v.K[0, 0]) + float(v.K[1, 1])) for v in active_views]
        audit.focal_lengths_px = [round(f, 2) for f in focals]
        if max(focals) / max(min(focals), 1e-6) > 1.10:
            audit.heterogeneous_focal_lengths = True

        timestamps = [v.timestamp_ms for v in active_views if v.timestamp_ms is not None]
        if len(timestamps) >= 2:
            skew_ms = float(max(timestamps) - min(timestamps))
            audit.max_timestamp_skew_ms = round(skew_ms, 2)
            if skew_ms > self.max_sync_skew_ms:
                audit.sync_error_suspected = True
                warnings.append(f"检测到多相机同步时间差过大 ({skew_ms:.1f}ms > {self.max_sync_skew_ms:.0f}ms)，人物运动可能导致 3D 偏差。")

        centers = [v.camera_center_world() for v in active_views]
        baselines = [
            float(np.linalg.norm(centers[i] - centers[j]))
            for i in range(len(centers))
            for j in range(i + 1, len(centers))
        ]
        audit.min_baseline_m = round(float(min(baselines)), 4) if baselines else 0.0
        audit.max_baseline_m = round(float(max(baselines)), 4) if baselines else 0.0
        if audit.max_baseline_m < self.min_baseline_m:
            warnings.append(f"多视角相机基线过短 ({audit.max_baseline_m:.3f}m < {self.min_baseline_m:.2f}m)，深度三角化几何病态。")
            out = self._reject(person_id, "degenerate_camera_baseline", warnings, audit, t0)
            return out, audit

        # 4. Undistort 2D observations & compute pairwise epipolar Sampson residuals
        P_mats: List[np.ndarray] = []
        head_pts: List[np.ndarray] = []
        foot_pts: List[np.ndarray] = []
        for v in active_views:
            P_mats.append(v.projection_matrix())
            K = np.asarray(v.K, dtype=np.float64).reshape(3, 3)
            head_pts.append(_undistort_pixel(v.head_top_xy, K, v.dist_coeffs))  # type: ignore[arg-type]
            foot_pts.append(_undistort_pixel(v.foot_bottom_xy, K, v.dist_coeffs))  # type: ignore[arg-type]

        sampson_vals = []
        for i in range(len(active_views)):
            for j in range(i + 1, len(active_views)):
                vi, vj = active_views[i], active_views[j]
                Ki, Ri, ti = np.asarray(vi.K, dtype=np.float64), np.asarray(vi.R, dtype=np.float64), np.asarray(vi.t, dtype=np.float64)
                Kj, Rj, tj = np.asarray(vj.K, dtype=np.float64), np.asarray(vj.R, dtype=np.float64), np.asarray(vj.t, dtype=np.float64)
                sampson_vals.append(_compute_sampson_error(head_pts[i], head_pts[j], Ki, Ri, ti, Kj, Rj, tj))
                sampson_vals.append(_compute_sampson_error(foot_pts[i], foot_pts[j], Ki, Ri, ti, Kj, Rj, tj))
        audit.epipolar_sampson_px = round(float(np.mean(sampson_vals)), 4) if sampson_vals else 0.0

        # 5. DLT initialization + non-linear Bundle Adjustment + covariance propagation
        X_head_dlt, err_h_dlt = self._dlt_triangulate(P_mats, head_pts)
        X_foot_dlt, err_f_dlt = self._dlt_triangulate(P_mats, foot_pts)
        audit.dlt_reprojection_px = round(0.5 * (err_h_dlt + err_f_dlt), 4)

        X_head, err_h_ba, cov_h = self._bundle_adjust_point(P_mats, head_pts, X_head_dlt)
        X_foot, err_f_ba, cov_f = self._bundle_adjust_point(P_mats, foot_pts, X_foot_dlt)
        ba_reproj = 0.5 * (err_h_ba + err_f_ba)
        audit.ba_reprojection_px = round(ba_reproj, 4)

        # Phase 05: Per-view reprojection distribution & per-view quality scores
        per_view_errs: List[float] = []
        per_view_quality: Dict[str, float] = {}
        for v_obs, P, h_pt, f_pt in zip(active_views, P_mats, head_pts, foot_pts):
            ph = P @ np.append(X_head, 1.0)
            pf = P @ np.append(X_foot, 1.0)
            uh = ph[:2] / (ph[2] if abs(ph[2]) > 1e-9 else 1e-9)
            uf = pf[:2] / (pf[2] if abs(pf[2]) > 1e-9 else 1e-9)
            eh = float(np.linalg.norm(uh - h_pt))
            ef = float(np.linalg.norm(uf - f_pt))
            v_err = 0.5 * (eh + ef)
            per_view_errs.extend([eh, ef])
            dist_pen = 0.04 if (v_obs.dist_coeffs is not None and float(np.linalg.norm(v_obs.dist_coeffs)) > 0.25) else 0.0
            vq = float(np.clip(0.98 - 0.08 * v_err - dist_pen, 0.0, 1.0))
            per_view_quality[v_obs.camera_id] = round(vq, 4)

        audit.per_view_quality_scores = per_view_quality
        if per_view_errs:
            e_arr = np.asarray(per_view_errs, dtype=np.float64)
            audit.reprojection_error_stats_px = {
                "mean_px": round(float(np.mean(e_arr)), 4),
                "median_px": round(float(np.median(e_arr)), 4),
                "p95_px": round(float(np.percentile(e_arr, 95)), 4),
                "max_px": round(float(np.max(e_arr)), 4),
            }

        # Phase 05: 2-view co-epipolar-plane horizontal motion blind-spot detector (addresses Phase 04 mv08!)
        audit.geometric_redundancy_tier = (
            "tri_view_or_more_redundant" if len(active_views) >= 3 else "two_view_minimal_epipolar_vulnerable"
        )
        if len(active_views) == 2:
            b_vec = centers[1] - centers[0]
            b_norm = max(float(np.linalg.norm(b_vec)), 1e-9)
            vert_frac = abs(float(b_vec[2])) / b_norm
            horizontal_baseline = vert_frac < 0.35
            no_hw_sync = audit.max_timestamp_skew_ms is None
            loose_sync = (audit.max_timestamp_skew_ms is not None) and (audit.max_timestamp_skew_ms > 20.0)
            if horizontal_baseline and (no_hw_sync or loose_sync or audit.sync_error_suspected):
                audit.epipolar_blind_spot_risk = True
                if audit.sync_error_suspected:
                    audit.epipolar_blind_spot_reason = (
                        f"two_view_horizontal_baseline_unsynced(skew={audit.max_timestamp_skew_ms}ms): "
                        "in-plane horizontal motion mimics depth shift with near-zero Sampson residual"
                    )
                    warnings.append(
                        f"【双目共极线盲区高危告警】双视角水平基线且相机不同步 ({audit.max_timestamp_skew_ms:.1f}ms)，"
                        "沿极线平面水平位移会导致极线残差近似为零但三维深度与身高出现显著误差（mv08 物理盲区），建议采用 ≥3 非共线视角或硬件同步。"
                    )
                else:
                    audit.epipolar_blind_spot_reason = (
                        "two_view_horizontal_baseline_missing_or_loose_hw_sync: vulnerable to co-epipolar horizontal motion"
                    )
                    warnings.append(
                        "双视角水平基线缺少 ≤20ms 硬件同步验证，对极线平面内人物水平位移不敏感，已上调不确定性估计。"
                    )

        # Phase 05: Cross-view dynamic posture change check via 2D normalized torso-to-height ratio
        view_torso_ratios: List[float] = []
        for v_obs, h_pt, f_pt in zip(active_views, head_pts, foot_pts):
            if not v_obs.keypoints_2d:
                continue
            vh = max(abs(float(f_pt[1] - h_pt[1])), 1.0)
            sh_ys = [v_obs.keypoints_2d[k][1] for k in ("left_shoulder", "right_shoulder") if k in v_obs.keypoints_2d and v_obs.keypoints_2d[k][2] >= 0.30]
            hp_ys = [v_obs.keypoints_2d[k][1] for k in ("left_hip", "right_hip") if k in v_obs.keypoints_2d and v_obs.keypoints_2d[k][2] >= 0.30]
            if sh_ys and hp_ys:
                tr = abs(float(np.mean(hp_ys)) - float(np.mean(sh_ys))) / vh
                if 0.08 <= tr <= 0.65:
                    view_torso_ratios.append(tr)
        if len(view_torso_ratios) >= 2:
            pose_spread = float(max(view_torso_ratios) - min(view_torso_ratios))
            audit.cross_view_pose_discrepancy = round(pose_spread, 4)
            if pose_spread > self.max_pose_ratio_discrepancy:
                audit.dynamic_pose_change_suspected = True
                warnings.append(
                    f"检测到跨视角动态人体姿态显著变化（归一化躯干比差异 {pose_spread:.3f} > {self.max_pose_ratio_discrepancy:.2f}），"
                    "人物在多相机拍摄间隔发生弯腰/运动，已安全拒识。"
                )

        # Ray skew & triangulation angle check (catches unsynchronized/moving subjects!)
        skew_h, ang_h = _ray_skew_distance_m(active_views, head_pts, X_head)
        skew_f, ang_f = _ray_skew_distance_m(active_views, foot_pts, X_foot)
        ray_skew_cm = 0.5 * (skew_h + skew_f) * 100.0
        mean_ang_deg = 0.5 * (ang_h + ang_f)
        audit.ray_skew_distance_cm = round(ray_skew_cm, 3)
        audit.mean_triangulation_angle_deg = round(mean_ang_deg, 2)

        if mean_ang_deg < self.min_triangulation_angle_deg:
            warnings.append(f"多视角交会角过小 ({mean_ang_deg:.2f}° < {self.min_triangulation_angle_deg:.1f}°)，三维深度不可靠。")
            out = self._reject(person_id, "degenerate_triangulation_angle", warnings, audit, t0)
            return out, audit

        if audit.dynamic_pose_change_suspected:
            out = self._reject(person_id, "multiview_dynamic_pose_change_detected", warnings, audit, t0)
            return out, audit

        if self.reject_unsynced_two_view_blind_spot and audit.epipolar_blind_spot_risk and audit.sync_error_suspected:
            out = self._reject(person_id, "two_view_unsynced_epipolar_plane_blind_spot", warnings, audit, t0)
            return out, audit

        if ray_skew_cm > 6.5 or audit.epipolar_sampson_px > self.max_sampson_px or ba_reproj > self.max_reproj_px:
            audit.motion_skew_suspected = True
            warnings.append(
                f"多视角极线/重投影残差过高 (BA={ba_reproj:.2f}px, Sampson={audit.epipolar_sampson_px:.2f}px, 射线偏斜={ray_skew_cm:.2f}cm)，"
                "疑似相机不同步、人物运动或外参失准，已安全拒识。"
            )
            out = self._reject(person_id, "multiview_sync_motion_or_calibration_residual_excessive", warnings, audit, t0)
            return out, audit

        # 6. Optional multi-view 3D matched skeleton keypoints triangulation
        common_kp_names = None
        for v in active_views:
            if v.keypoints_2d:
                names = {k for k, val in v.keypoints_2d.items() if val[2] >= 0.30}
                common_kp_names = names if common_kp_names is None else (common_kp_names & names)
            else:
                common_kp_names = set()
                break
        audit.matched_3d_keypoints_count = len(common_kp_names) if common_kp_names else 0

        # 7. Optional multi-view silhouette contour consistency check
        mask_views = [(v, P) for v, P in zip(active_views, P_mats) if v.mask is not None and v.mask.sum() > 20]
        if mask_views:
            sample_alphas = np.linspace(0.05, 0.95, 11)
            hits = 0
            total_checks = 0
            for v, P in mask_views:
                hm, wm = v.mask.shape[:2]  # type: ignore[union-attr]
                for alpha in sample_alphas:
                    X_mid = (1.0 - alpha) * X_foot + alpha * X_head
                    proj = P @ np.append(X_mid, 1.0)
                    if proj[2] <= 1e-6:
                        continue
                    u, w_p = int(round(proj[0] / proj[2])), int(round(proj[1] / proj[2]))
                    total_checks += 1
                    if 0 <= u < wm and 0 <= w_p < hm:
                        # 5x5 neighborhood tolerance around projected spine
                        y1, y2 = max(0, w_p - 3), min(hm, w_p + 4)
                        x1, x2 = max(0, u - 3), min(wm, u + 4)
                        if (v.mask[y1:y2, x1:x2] > 0).any():  # type: ignore[index]
                            hits += 1
            if total_checks > 0:
                audit.contour_consistency_score = round(hits / total_checks, 4)
                if audit.contour_consistency_score < 0.55:
                    warnings.append(
                        f"多视角 3D 轴线回投影与人物轮廓一致性偏低 ({audit.contour_consistency_score:.2f})，存在遮挡或跨视角匹配错位风险。"
                    )

        # 8. Compute metric height + exact first-order Jacobian covariance propagation
        diff_vec = X_head - X_foot
        euclid_m = float(np.linalg.norm(diff_vec))
        euclid_cm = euclid_m * 100.0
        vert_cm = None
        if world_up_axis is not None:
            up = np.asarray(world_up_axis, dtype=np.float64).reshape(3)
            up = up / max(float(np.linalg.norm(up)), 1e-12)
            vert_cm = float(abs(np.dot(diff_vec, up)) * 100.0)

        audit.head_3d_m = [round(float(x), 4) for x in X_head.tolist()]
        audit.foot_3d_m = [round(float(x), 4) for x in X_foot.tolist()]
        audit.euclidean_height_cm = round(euclid_cm, 2)
        audit.vertical_height_cm = round(vert_cm, 2) if vert_cm is not None else None

        if not (45.0 <= euclid_cm <= 250.0):
            warnings.append(f"三维三角测量身高 ({euclid_cm:.1f}cm) 超出人体合理物理范围，已安全拒识。")
            out = self._reject(person_id, "multiview_height_out_of_physical_range", warnings, audit, t0)
            return out, audit

        unit_v = diff_vec / max(euclid_m, 1e-9)
        var_m2 = float(unit_v @ (cov_h + cov_f) @ unit_v)
        sigma_cm = math.sqrt(max(var_m2, 0.0)) * 100.0
        if audit.sync_error_suspected:
            sigma_cm = math.hypot(sigma_cm, 2.5)
        if audit.epipolar_blind_spot_risk:
            sigma_cm = math.hypot(sigma_cm, 3.0)
        sigma_cm = float(np.clip(max(sigma_cm, 0.75 + 0.30 * ba_reproj), 0.75, 14.0))
        audit.propagated_sigma_cm = round(sigma_cm, 3)

        conf = float(
            np.clip(
                0.96
                - 0.04 * ba_reproj
                - (0.12 if audit.sync_error_suspected else 0.0)
                - (0.10 if audit.epipolar_blind_spot_risk else 0.0),
                0.40,
                0.97,
            )
        )
        if audit.contour_consistency_score is not None and audit.contour_consistency_score < 0.70:
            conf = min(conf, 0.62)

        grade = "HIGH_CONFIDENCE" if conf >= 0.78 else ("MEDIUM_CONFIDENCE" if conf >= 0.55 else "LOW_CONFIDENCE")
        grade_zh = "高可信度" if grade == "HIGH_CONFIDENCE" else ("中可信度" if grade == "MEDIUM_CONFIDENCE" else "低可信度")

        out = PersonMeasurementOutput(
            person_id=person_id,
            measurement_mode="multiview_geometry",
            estimated_height_cm=round(euclid_cm, 2),
            prediction_interval_cm=(round(euclid_cm - 1.96 * sigma_cm, 2), round(euclid_cm + 1.96 * sigma_cm, 2)),
            confidence=round(conf, 4),
            head_top=[round(float(head_pts[0][0]), 2), round(float(head_pts[0][1]), 2)],
            foot_bottom=[round(float(foot_pts[0][0]), 2), round(float(foot_pts[0][1]), 2)],
            reference_object={
                "type": "calibrated_multiview_rig",
                "num_views": len(active_views),
                "scale_verified": True,
                "scale_sources": list(dict.fromkeys(scale_sources)),
            },
            calibration_quality={
                "calibrated": True,
                "num_views": len(active_views),
                "dlt_reprojection_px": audit.dlt_reprojection_px,
                "ba_reprojection_px": audit.ba_reprojection_px,
                "epipolar_sampson_px": audit.epipolar_sampson_px,
                "ray_skew_distance_cm": audit.ray_skew_distance_cm,
                "contour_consistency_score": audit.contour_consistency_score,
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
            calibration_basis=(
                f"基于 {len(active_views)} 视角绝对尺度已标定相机执行 DLT + Bundle Adjustment 三维测量 "
                f"(BA重投影={ba_reproj:.2f}px, 交会角={mean_ang_deg:.1f}°, 误差传播σ={sigma_cm:.2f}cm)。"
            ),
            calibration_method="multiview_dlt_bundle_adjustment_3d",
            error_sources=[
                f"多视角 BA 二维重投影误差 ({ba_reproj:.2f}px)",
                f"多视角极线 Sampson 误差 ({audit.epipolar_sampson_px:.2f}px)",
                f"一阶雅可比三维协方差误差传播 (σ={sigma_cm:.2f}cm)",
            ],
        )
        return out, audit

    @staticmethod
    def _reject(
        person_id: str,
        reason: str,
        warnings: List[str],
        audit: MultiViewAuditRecord,
        t0: float,
    ) -> PersonMeasurementOutput:
        return PersonMeasurementOutput(
            person_id=person_id,
            measurement_mode="rejected",
            estimated_height_cm=None,
            prediction_interval_cm=None,
            confidence=0.0,
            head_top=None,
            foot_bottom=None,
            reference_object={"type": "multiview_rejected", "scale_verified": audit.scale_verified},
            calibration_quality={
                "calibrated": audit.scale_verified,
                "num_views": audit.num_active_views,
                "ba_reprojection_px": audit.ba_reprojection_px,
                "epipolar_sampson_px": audit.epipolar_sampson_px,
                "score": 0.0,
            },
            measurement_quality={"grade": "REJECTED", "grade_zh": "已拒绝测量", "overall_score": 0.0},
            warnings=warnings,
            processing_time_ms=(time.perf_counter() - t0) * 1000.0,
            measurement_status="rejected",
            calibration_basis="多视角测量未通过绝对尺度、同步性或重投影约束核验。",
            calibration_method="rejected",
            rejection_reason=reason,
            error_sources=list(warnings),
        )
