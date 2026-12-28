"""Monocular Depth Estimation & Person-vs-Reference Depth Discrepancy Module.

Supports:
- Depth Anything V2 Small / Base (inverse-depth / disparity models via HuggingFace Transformers)
- Depth Anything V2 Metric Indoor (direct metric depth in meters)
- Geometric Ground-Plane Depth Fallback (pinhole projection Z(y) = f * h_cam / (y - y_horizon))

Crucial physics detail verified by unit tests:
- Relative Depth Anything V2 outputs INVERSE depth (larger value = closer to camera!).
- Therefore Z_person / Z_ref = disparity_ref / disparity_person!
- Metric Depth Anything V2 outputs direct distance Z in meters: Z_person / Z_ref = Z_person / Z_ref.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.detection.detector import _resolve_device, _reset_vram_stats, _read_peak_vram_mb
from heightvision_core.geometry.camera_geometry import warp_point
from heightvision_core.schemas import (
    BBox,
    CameraGeometryResult,
    DepthAnalysisResult,
    HeadFootLocalization,
    ReferenceObjectResult,
)


@dataclass
class DepthMapBundle:
    model_name: str
    backend: str
    device: str
    is_metric: bool
    depth_map: np.ndarray  # float32 HxW (either metric meters OR relative depth where larger = FARTHER!)
    raw_is_inverse: bool
    latency_ms: float = 0.0
    peak_vram_mb: float = 0.0
    warnings: List[str] = field(default_factory=list)


class DepthEstimator:
    """Monocular depth estimator normalized to consistent positive depth convention (larger = farther)."""

    MODEL_SPECS: Dict[str, Tuple[str, str, bool]] = {
        "depth_anything_v2_small": ("hf_depth", "depth-anything/Depth-Anything-V2-Small-hf", False),
        "depth_anything_v2_base": ("hf_depth", "depth-anything/Depth-Anything-V2-Base-hf", False),
        "depth_anything_v2_metric_indoor": ("hf_depth", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", True),
        "geometric_ground_depth": ("geometric", "GroundPlane_Monocular_Projection", False),
    }

    def __init__(
        self,
        model_name: str = "depth_anything_v2_small",
        device: str = "auto",
        allow_fallback: bool = True,
    ) -> None:
        self.requested_model = model_name
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.allow_fallback = allow_fallback
        self.backend = ""
        self.is_metric = False
        self._model: Any = None
        self._processor: Any = None
        self._load_warnings: List[str] = []
        self._load_model()

    def _load_model(self) -> None:
        backend, weights, is_metric = self.MODEL_SPECS.get(
            self.model_name, ("hf_depth", self.model_name, False)
        )
        self.is_metric = is_metric
        try:
            if backend == "hf_depth":
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation
                self._processor = AutoImageProcessor.from_pretrained(weights)
                self._model = AutoModelForDepthEstimation.from_pretrained(weights).to(self.device)
                self._model.eval()
                self.backend = backend
                return
            if backend == "geometric":
                self.backend = "geometric"
                return
        except Exception as exc:
            if not self.allow_fallback:
                raise RuntimeError(f"Failed to load depth model '{self.model_name}': {exc}") from exc
            self._load_warnings.append(
                f"Depth model '{self.model_name}' unavailable ({exc}); fell back to geometric_ground_depth."
            )
            self.model_name = "geometric_ground_depth"
            self.backend = "geometric"
            self.is_metric = False
            self.device = "cpu"

    def predict_depth_map(
        self,
        image_bgr: np.ndarray,
        geometry: Optional[CameraGeometryResult] = None,
    ) -> DepthMapBundle:
        """Predict an HxW float32 depth map where LARGER values consistently mean FARTHER from camera."""
        h, w = image_bgr.shape[:2]
        _reset_vram_stats(self.device)
        t0 = time.perf_counter()
        warnings = list(self._load_warnings)

        if self.backend == "hf_depth":
            import torch
            from PIL import Image

            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            inputs = self._processor(images=pil_img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self._model(**inputs)
                pred = outputs.predicted_depth
                pred_interp = torch.nn.functional.interpolate(
                    pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
                ).squeeze()
                raw_map = pred_interp.detach().cpu().numpy().astype(np.float32)

            if self.is_metric:
                depth_map = np.clip(raw_map, 0.1, 100.0)
                raw_is_inverse = False
            else:
                # Depth Anything V2 relative outputs disparity (higher = closer).
                # Normalize stably and invert so depth_map ~ relative distance Z (higher = farther).
                lo, hi = float(np.percentile(raw_map, 1)), float(np.percentile(raw_map, 99))
                disp = np.clip((raw_map - lo) / max(1e-5, hi - lo), 0.05, 1.0)
                depth_map = (1.0 / disp).astype(np.float32)
                raw_is_inverse = True
        else:
            # Ground-plane monocular geometric depth proxy: Z(y) = f * h_cam / max(y - y_horizon, eps)
            hy = geometry.horizon_line_y if (geometry and geometry.horizon_line_y is not None) else 0.45 * h
            f_px = geometry.focal_length_px if (geometry and geometry.focal_length_px) else 1.05 * max(w, h)
            h_cam = geometry.estimated_camera_height_m if (geometry and geometry.estimated_camera_height_m) else 1.45
            yy = np.arange(h, dtype=np.float32)[:, None]
            dy = np.maximum(yy - float(hy), 0.03 * h)
            z_col = np.clip((float(f_px) * float(h_cam)) / dy, 0.5, 40.0)
            depth_map = np.repeat(z_col, w, axis=1).astype(np.float32)
            raw_is_inverse = False

        return DepthMapBundle(
            model_name=self.model_name,
            backend=self.backend,
            device=self.device,
            is_metric=self.is_metric,
            depth_map=depth_map,
            raw_is_inverse=raw_is_inverse,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_vram_mb=_read_peak_vram_mb(self.device),
            warnings=warnings,
        )

    def analyze_person_vs_reference(
        self,
        bundle: DepthMapBundle,
        person_box: BBox,
        person_mask: Optional[np.ndarray],
        head_foot: Optional[HeadFootLocalization],
        reference: Optional[ReferenceObjectResult],
        geometry: Optional[CameraGeometryResult] = None,
    ) -> DepthAnalysisResult:
        """Compute robust interior person depth, head-foot depth gradient, and person-vs-ref depth ratio."""
        dmap = bundle.depth_map
        h, w = dmap.shape[:2]
        warnings = list(bundle.warnings)

        # Sample person interior (eroded mask or central torso box) to avoid edge background bleed
        person_vals = self._sample_region_depth(dmap, person_box, person_mask, erode=True)
        if len(person_vals) == 0:
            return DepthAnalysisResult(
                model_name=bundle.model_name,
                is_metric_depth=bundle.is_metric,
                depth_confidence=0.0,
                warnings=warnings + ["无法从人物区域采样有效深度值。"],
            )

        # For geometric ground depth, ground contact y is the true depth indicator of a vertical standing object!
        if bundle.backend == "geometric" and head_foot and head_foot.foot_bottom_xy is not None:
            fy = int(np.clip(round(head_foot.foot_bottom_xy[1]), 0, h - 1))
            fx = int(np.clip(round(head_foot.foot_bottom_xy[0]), 0, w - 1))
            person_med = float(dmap[fy, fx])
            person_std = 0.05 * person_med
        else:
            person_med = float(np.median(person_vals))
            person_std = float(np.std(person_vals))

        # Sample head & foot depth locally
        head_d: Optional[float] = None
        foot_d: Optional[float] = None
        if head_foot and head_foot.head_top_xy is not None:
            head_d = self._sample_point_depth(dmap, head_foot.head_top_xy, radius=6)
        if head_foot and head_foot.foot_bottom_xy is not None:
            foot_d = self._sample_point_depth(dmap, head_foot.foot_bottom_xy, radius=6)

        ref_med: Optional[float] = None
        depth_ratio: Optional[float] = None
        pnp_depth_ratio: Optional[float] = None
        discrepancy = 0.0
        same_plane: Optional[bool] = None
        suspended_anomaly = False

        depth_type = (
            "metric_meters"
            if bundle.is_metric
            else ("geometric_ground_proxy" if bundle.backend == "geometric" else "relative_affine_inverse")
        )

        if reference is not None and reference.bbox is not None:
            if bundle.backend == "geometric":
                if reference.is_grounded_on_floor is True:
                    ry = int(np.clip(round(reference.bbox.y2), 0, h - 1))
                    rx = int(np.clip(round(reference.bbox.center[0]), 0, w - 1))
                    ref_med = float(dmap[ry, rx])
                else:
                    # Phase 02.1 Guard: NEVER read ground-plane depth proxy at bbox.y2 for suspended/handheld targets!
                    ref_med = None
                    warnings.append(
                        f"参照物 ({reference.object_type}) 未落地，禁止从地平面几何深度图按 bbox.y2 读取其距离。"
                    )
            else:
                ref_mask = None
                if reference.corners_xy and len(reference.corners_xy) == 4:
                    ref_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillConvexPoly(ref_mask, np.asarray(reference.corners_xy, dtype=np.int32), 1)
                rvals = self._sample_region_depth(dmap, reference.bbox, ref_mask, erode=False)
                if len(rvals) > 0:
                    ref_med = float(np.median(rvals))

                # Phase 02 / 02.1 Suspended / Thin-Stand Reference Anomaly Detector
                foot_y = head_foot.foot_bottom_xy[1] if (head_foot and head_foot.foot_bottom_xy) else person_box.y2
                is_elevated = (
                    (reference.is_grounded_on_floor is False)
                    or reference.bbox.y2 < (foot_y - 0.12 * max(person_box.height, 80.0))
                )
                is_small_planar = reference.bbox.height < 0.30 * h
                if is_elevated and is_small_planar and ref_med is not None and not bundle.is_metric:
                    bg_halo = self._sample_border_halo_depth(dmap, reference.bbox, pad=18)
                    if len(bg_halo) > 10:
                        bg_med = float(np.median(bg_halo))
                        ref_vs_bg = abs(ref_med - bg_med) / max(1e-5, max(ref_med, bg_med))
                        ref_vs_person = abs(ref_med - person_med) / max(1e-5, max(ref_med, person_med))
                        if ref_vs_bg < 0.12 and ref_vs_person > 0.10:
                            suspended_anomaly = True
                            warnings.append(
                                "检测到悬浮/细支架平面参照物深度异常（单目相对深度网络将小参照物误归并至背景墙面深度），"
                                "禁止直接使用相对逆深度比缩放人物身高！"
                            )

            # Cross-check with solvePnP 3D distance vs geometric ground-plane distance of person.
            # Phase 02.1 STRICT GUARD:
            # NEVER invent a hardcoded 1.40m camera height! ONLY compute z_person_geo when
            # `geometry.estimated_camera_height_m` is genuinely known/verified (source != "unknown"),
            # `reference.reference_pose_valid` is True, and ground plane is not uncertain!
            if (
                reference.pnp_distance_m is not None
                and reference.reference_pose_valid
                and geometry is not None
                and geometry.has_real_intrinsics
                and geometry.focal_length_px
                and geometry.estimated_camera_height_m is not None
                and geometry.camera_height_source != "unknown"
                and not geometry.ground_plane_uncertain
                and head_foot is not None
                and head_foot.foot_bottom_xy is not None
            ):
                cam_h = float(geometry.estimated_camera_height_m)
                if geometry.rectification_homography is not None and geometry.principal_point is not None:
                    rect_H = np.asarray(geometry.rectification_homography, dtype=np.float64)
                    foot_eval = warp_point(head_foot.foot_bottom_xy, rect_H)
                    hy_eval = float(geometry.principal_point[1])
                else:
                    foot_eval = head_foot.foot_bottom_xy
                    hy_eval = float(geometry.horizon_line_y) if geometry.horizon_line_y is not None else None
                if hy_eval is not None:
                    dy_foot = float(foot_eval[1] - hy_eval)
                    if dy_foot > 15.0:
                        z_person_geo = float((geometry.focal_length_px * cam_h) / dy_foot)
                        if 0.5 <= z_person_geo <= 25.0:
                            pnp_depth_ratio = float(z_person_geo / max(0.1, reference.pnp_distance_m))

            # Priority: verified solvePnP + verified camera height 3D ratio
            if pnp_depth_ratio is not None and (suspended_anomaly or not bundle.is_metric or ref_med is None):
                pnp_disc = abs(pnp_depth_ratio - 1.0) / max(1.0, pnp_depth_ratio)
                depth_ratio = pnp_depth_ratio
                discrepancy = pnp_disc
                same_plane = bool(pnp_disc <= 0.10)
                depth_type = "solvepnp_3d"
            elif ref_med is not None and ref_med > 1e-5:
                depth_ratio = float(person_med / ref_med)
                discrepancy = float(abs(person_med - ref_med) / max(person_med, ref_med))
                if suspended_anomaly:
                    same_plane = None
                elif reference.placement_type == "handheld" and not bundle.is_metric:
                    same_plane = None
                    warnings.append(
                        "手持参照物缺少公制深度或地面标定约束，无法可靠确认与人物同深度平面。"
                    )
                elif (
                    reference.is_grounded_on_floor is False
                    and (geometry is None or geometry.camera_height_source == "unknown")
                    and not bundle.is_metric
                ):
                    # Suspended/non-grounded reference with unknown camera height and ONLY relative depth:
                    # cannot reliably confirm coplanarity!
                    same_plane = None
                    warnings.append(
                        "非落地参照物且相机离地高度未知，仅凭单目相对深度无法可靠确认与人物处于同一深度平面。"
                    )
                else:
                    same_plane = bool(discrepancy <= 0.08)
            else:
                same_plane = None

            if depth_ratio is not None and not suspended_anomaly:
                if discrepancy > 0.25:
                    warnings.append(
                        f"人物与参照物存在显著深度差异 (深度比 Z_p/Z_r≈{depth_ratio:.2f}, 偏差 {discrepancy*100:.1f}%)，"
                        "禁止直接使用简单像素比例换算真实身高！"
                    )
                elif discrepancy > 0.08:
                    warnings.append(
                        f"人物与参照物不在同一深度平面 (深度比 Z_p/Z_r≈{depth_ratio:.2f})，需结合几何/深度补偿，测量误差将增大。"
                    )

        depth_conf = 0.88 if depth_type == "solvepnp_3d" else (
            0.85 if bundle.is_metric else (0.45 if suspended_anomaly else (0.70 if bundle.backend == "hf_depth" else 0.48))
        )
        if person_med > 1e-5 and (person_std / person_med) > 0.35:
            depth_conf *= 0.75

        return DepthAnalysisResult(
            model_name=bundle.model_name,
            is_metric_depth=(bundle.is_metric or depth_type == "solvepnp_3d"),
            person_median_depth=person_med,
            person_depth_std=person_std,
            head_depth=head_d,
            foot_depth=foot_d,
            reference_median_depth=ref_med,
            depth_ratio_person_to_ref=depth_ratio,
            pnp_depth_ratio=pnp_depth_ratio,
            depth_discrepancy_ratio=discrepancy,
            same_depth_plane=same_plane,
            depth_confidence=float(np.clip(depth_conf, 0.0, 1.0)),
            depth_type=depth_type,
            suspended_reference_anomaly=suspended_anomaly,
            warnings=warnings,
        )

    @staticmethod
    def _sample_border_halo_depth(dmap: np.ndarray, box: BBox, pad: int = 18) -> np.ndarray:
        """Sample depth in a thin background ring immediately outside a small planar reference box."""
        h, w = dmap.shape[:2]
        ox1, oy1 = max(0, int(box.x1) - pad), max(0, int(box.y1) - pad)
        ox2, oy2 = min(w, int(box.x2) + pad), min(h, int(box.y2) + pad)
        ix1, iy1 = max(0, int(box.x1) - 2), max(0, int(box.y1) - 2)
        ix2, iy2 = min(w, int(box.x2) + 2), min(h, int(box.y2) + 2)
        ring = np.zeros((h, w), dtype=np.uint8)
        ring[oy1:oy2, ox1:ox2] = 1
        ring[iy1:iy2, ix1:ix2] = 0
        return dmap[ring > 0]

    @staticmethod
    def _sample_region_depth(
        dmap: np.ndarray,
        box: BBox,
        mask: Optional[np.ndarray],
        erode: bool = True,
    ) -> np.ndarray:
        h, w = dmap.shape[:2]
        if mask is not None and mask.shape[:2] == (h, w) and mask.sum() > 25:
            m = (mask > 0).astype(np.uint8)
            if erode:
                k = max(3, int(round(0.03 * min(box.width, box.height))) | 1)
                eroded = cv2.erode(m, np.ones((k, k), np.uint8), iterations=1)
                if eroded.sum() > 20:
                    m = eroded
            # Focus on central 20%-80% vertical torso/thigh region to avoid hair/ground background bleed
            y1 = max(0, int(box.y1 + 0.18 * box.height))
            y2 = min(h, int(box.y1 + 0.80 * box.height))
            roi_mask = np.zeros_like(m)
            roi_mask[y1:y2, :] = m[y1:y2, :]
            if roi_mask.sum() > 15:
                return dmap[roi_mask > 0]
            return dmap[m > 0]

        x1 = max(0, int(box.x1 + 0.25 * box.width))
        x2 = min(w, int(box.x2 - 0.25 * box.width))
        y1 = max(0, int(box.y1 + 0.20 * box.height))
        y2 = min(h, int(box.y2 - 0.20 * box.height))
        if x2 <= x1 or y2 <= y1:
            x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
            x2, y2 = min(w, int(box.x2)), min(h, int(box.y2))
        return dmap[y1:y2, x1:x2].reshape(-1)

    @staticmethod
    def _sample_point_depth(dmap: np.ndarray, pt: Tuple[float, float], radius: int = 5) -> Optional[float]:
        h, w = dmap.shape[:2]
        x, y = int(round(pt[0])), int(round(pt[1]))
        x1, x2 = max(0, x - radius), min(w, x + radius + 1)
        y1, y2 = max(0, y - radius), min(h, y + radius + 1)
        if x2 <= x1 or y2 <= y1:
            return None
        return float(np.median(dmap[y1:y2, x1:x2]))
