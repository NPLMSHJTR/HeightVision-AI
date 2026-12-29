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

        # Sample head & foot depth locally (stay strictly INSIDE the head/foot silhouette,
        # never spilling symmetrically below foot_bottom_xy onto the receding background floor!)
        head_d: Optional[float] = None
        foot_d: Optional[float] = None
        if head_foot and head_foot.head_top_xy is not None:
            hx_i = int(np.clip(round(head_foot.head_top_xy[0]), 0, w - 1))
            hy_i = int(np.clip(round(head_foot.head_top_xy[1]), 0, h - 1))
            hy1, hy2 = min(h - 1, hy_i + 2), min(h, hy_i + 16)
            hx1, hx2 = max(0, hx_i - 10), min(w, hx_i + 10)
            if hy2 > hy1 and hx2 > hx1:
                hpatch = dmap[hy1:hy2, hx1:hx2]
                if person_mask is not None and person_mask.shape[:2] == (h, w):
                    hm = person_mask[hy1:hy2, hx1:hx2] > 0
                    head_d = float(np.median(hpatch[hm])) if int(hm.sum()) >= 6 else float(np.median(hpatch))
                else:
                    head_d = float(np.median(hpatch))
            else:
                head_d = self._sample_point_depth(dmap, head_foot.head_top_xy, radius=6)
        if head_foot and head_foot.foot_bottom_xy is not None:
            fx_i = int(np.clip(round(head_foot.foot_bottom_xy[0]), 0, w - 1))
            fy_i = int(np.clip(round(head_foot.foot_bottom_xy[1]), 0, h - 1))
            fy1, fy2 = max(0, fy_i - 16), max(1, fy_i - 1)
            fx1, fx2 = max(int(person_box.x1), fx_i - 10), min(int(person_box.x2), fx_i + 10)
            if fx2 <= fx1:
                fx1, fx2 = max(0, fx_i - 10), min(w, fx_i + 10)
            if fy2 > fy1 and fx2 > fx1:
                fpatch = dmap[fy1:fy2, fx1:fx2]
                if person_mask is not None and person_mask.shape[:2] == (h, w):
                    fm = person_mask[fy1:fy2, fx1:fx2] > 0
                    foot_d = float(np.median(fpatch[fm])) if int(fm.sum()) >= 6 else float(np.median(fpatch))
                else:
                    foot_d = float(np.median(fpatch))
            else:
                foot_d = self._sample_point_depth(dmap, head_foot.foot_bottom_xy, radius=6)

        mono_map_has_signal = bool(bundle.backend != "geometric" and float(np.std(dmap)) > 1e-3)

        ref_med: Optional[float] = None
        depth_ratio: Optional[float] = None
        raw_monocular_depth_ratio: Optional[float] = None
        effective_monocular_depth_ratio: Optional[float] = None
        pnp_depth_ratio: Optional[float] = None
        foot_floor_depth_jump: Optional[float] = None
        pnp_vs_mono_disc: Optional[float] = None
        cross_val_status = "not_applicable"
        floating_feet_suspected = False
        cross_val_notes: List[str] = []
        discrepancy = 0.0
        same_plane: Optional[bool] = None
        suspended_anomaly = False

        # Phase 02.2 / 03: Measure local floor-vs-foot depth jump on neural depth maps.
        # Anchor probe y to the outer shoe-to-floor silhouette interface (max of foot_bottom_xy and
        # local person mask bottom) so internal skeletal landmarks never shift the probe off the floor cliff!
        if bundle.backend == "hf_depth" and head_foot and head_foot.foot_bottom_xy is not None:
            fx_i = int(np.clip(round(head_foot.foot_bottom_xy[0]), 0, w - 1))
            fy_i = int(np.clip(round(head_foot.foot_bottom_xy[1]), 0, h - 1))
            half_band_x = max(24, int(round(0.45 * person_box.width)))
            x1_f, x2_f = max(0, fx_i - half_band_x), min(w, fx_i + half_band_x)
            fy_probe = fy_i
            if person_mask is not None and person_mask.shape[:2] == (h, w) and x2_f > x1_f:
                sub_ys = np.where(person_mask[:, x1_f:x2_f] > 0)[0]
                if len(sub_ys) > 10:
                    mask_bot = int(round(float(np.percentile(sub_ys, 99.5))))
                    if fy_i <= mask_bot <= fy_i + 24:
                        fy_probe = mask_bot
            flank_vals: List[float] = []
            y1_f, y2_f = max(0, fy_probe - 6), min(h, fy_probe + 12)
            if y2_f > y1_f and x2_f > x1_f:
                patch = dmap[y1_f:y2_f, x1_f:x2_f]
                if person_mask is not None and person_mask.shape[:2] == (h, w):
                    bg_sel = person_mask[y1_f:y2_f, x1_f:x2_f] == 0
                    if int(bg_sel.sum()) >= 12:
                        flank_vals = patch[bg_sel].astype(np.float32).tolist()
                if not flank_vals:
                    # Fallback left/right edge columns outside person box
                    lx1, lx2 = max(0, int(person_box.x1) - 24), max(0, int(person_box.x1) - 4)
                    rx1, rx2 = min(w, int(person_box.x2) + 4), min(w, int(person_box.x2) + 24)
                    parts = []
                    if lx2 > lx1:
                        parts.append(dmap[y1_f:y2_f, lx1:lx2].reshape(-1))
                    if rx2 > rx1:
                        parts.append(dmap[y1_f:y2_f, rx1:rx2].reshape(-1))
                    if parts:
                        flank_vals = np.concatenate(parts).astype(np.float32).tolist()
            if flank_vals:
                floor_at_foot_med = float(np.median(flank_vals))
                anchor_d = float(foot_d) if foot_d is not None else person_med
                foot_floor_depth_jump = float(
                    (floor_at_foot_med - anchor_d) / max(1e-5, max(floor_at_foot_med, anchor_d))
                )

        depth_type = (
            "metric_meters"
            if bundle.is_metric
            else ("geometric_ground_proxy" if bundle.backend == "geometric" else "relative_affine_inverse")
        )

        if reference is not None and reference.bbox is not None:
            ref_base_floor_med: Optional[float] = None
            ref_thin_blended_with_bg = False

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

                # Phase 02.2: ALWAYS preserve raw_monocular_depth_ratio independently before any PnP logic!
                if ref_med is not None and ref_med > 1e-5:
                    raw_monocular_depth_ratio = float(person_med / ref_med)
                    effective_monocular_depth_ratio = raw_monocular_depth_ratio

                # Sample floor patch right at grounded reference base (immune to thin vertical ruler blending with far wall)
                if reference.is_grounded_on_floor is True:
                    rcx = int(np.clip(round(reference.bbox.center[0]), 0, w - 1))
                    rby = int(np.clip(round(reference.bbox.y2), 0, h - 1))
                    by1, by2 = max(0, rby - 4), min(h, rby + 14)
                    bx1, bx2 = max(0, rcx - 28), min(w, rcx + 28)
                    if by2 > by1 and bx2 > bx1:
                        ref_base_floor_med = float(np.median(dmap[by1:by2, bx1:bx2]))
                    is_thin_vertical = (
                        reference.bbox.width < 0.045 * w
                        or (reference.bbox.height / max(1.0, reference.bbox.width)) > 4.5
                    )
                    if is_thin_vertical and ref_med is not None and ref_base_floor_med is not None and ref_base_floor_med > 1e-5:
                        bg_halo_r = self._sample_border_halo_depth(dmap, reference.bbox, pad=18)
                        if len(bg_halo_r) > 10:
                            bg_med_r = float(np.median(bg_halo_r))
                            ref_vs_wall = abs(ref_med - bg_med_r) / max(1e-5, max(ref_med, bg_med_r))
                            base_vs_ref = abs(ref_med - ref_base_floor_med) / max(1e-5, max(ref_med, ref_base_floor_med))
                            if ref_vs_wall < 0.22 and ref_med > ref_base_floor_med * 1.12 and base_vs_ref > 0.12:
                                ref_thin_blended_with_bg = True
                                effective_monocular_depth_ratio = float(person_med / ref_base_floor_med)
                                cross_val_notes.append(
                                    f"细长落地参照物在单目深度图中与后墙部分混叠，交叉检验同时参考落地基座深度比 ({effective_monocular_depth_ratio:.2f})，"
                                    f"原始 raw_monocular_depth_ratio ({raw_monocular_depth_ratio:.2f}) 保持完整保留。"
                                )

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

            # Phase 02.2: Independent Cross-Validation between PnP (ground-assumed) and Raw Monocular Depth!
            # NEVER allow pnp_depth_ratio to erase raw_monocular_depth_ratio!
            # Only cross-validate against neural depth when the monocular depth map carries non-degenerate spatial signal.
            mono_check_ratio = effective_monocular_depth_ratio if effective_monocular_depth_ratio is not None else raw_monocular_depth_ratio
            if pnp_depth_ratio is not None and mono_check_ratio is not None and not suspended_anomaly and not mono_map_has_signal:
                cross_val_status = "monocular_depth_uninformative"
                cross_val_notes.append(
                    "单目深度图缺乏有效空间梯度（近常数图），无法对 PnP 地平面深度比执行单目交叉验证。"
                )
            elif pnp_depth_ratio is not None and mono_check_ratio is not None and not suspended_anomaly:
                pnp_vs_mono_disc = float(
                    abs(pnp_depth_ratio - mono_check_ratio) / max(1e-5, max(pnp_depth_ratio, mono_check_ratio))
                )
                # Case A: Floating feet / elevated step signature!
                # Sub-case A1: Floor-assumed PnP claims person is >=20% FARTHER than grounded ref,
                # YET raw monocular depth indicates person is at SAME depth or CLOSER (<= 1.08),
                # creating a directional & magnitude contradiction.
                # Sub-case A2 (verified on real Depth Anything V2): When a person stands on a raised
                # box/step, monocular depth networks can share the vertical-position elevation illusion
                # (predicting raw_mono > 1.2), YET the local foot-to-floor/step interface exhibits a
                # sharp two-sided depth cliff (|foot_floor_depth_jump| >= 0.22; grounded feet are < 0.10).
                mono_floor_gap = (pnp_depth_ratio - mono_check_ratio) / max(1e-5, pnp_depth_ratio)
                abs_foot_jump = abs(foot_floor_depth_jump) if foot_floor_depth_jump is not None else 0.0
                floor_jump_corroborates = (abs_foot_jump >= 0.08)

                if (
                    reference.is_grounded_on_floor is True
                    and pnp_depth_ratio >= 1.20
                    and mono_check_ratio <= 1.08
                    and mono_floor_gap >= 0.16
                ):
                    floating_feet_suspected = True
                    if mono_floor_gap >= 0.22 or (mono_floor_gap >= 0.18 and floor_jump_corroborates):
                        cross_val_status = "severe_conflict"
                    else:
                        cross_val_status = "moderate_conflict"
                    note = (
                        f"PnP地平面深度比 ({pnp_depth_ratio:.2f}) 与原始单目深度比 ({mono_check_ratio:.2f}"
                        f"{', raw=' + f'{raw_monocular_depth_ratio:.2f}' if ref_thin_blended_with_bg else ''}) "
                        f"存在物理方向矛盾（偏差 {mono_floor_gap*100:.1f}%），疑似人物脚部悬空或站在台阶/高台上！"
                    )
                    cross_val_notes.append(note)
                    warnings.append(note)
                elif (
                    reference.is_grounded_on_floor is True
                    and pnp_depth_ratio >= 1.20
                    and abs_foot_jump >= 0.22
                ):
                    floating_feet_suspected = True
                    cross_val_status = "severe_conflict" if abs_foot_jump >= 0.25 else "moderate_conflict"
                    note = (
                        f"检测到足底与周围地面深度阶跃异常 (foot_floor_depth_jump={foot_floor_depth_jump:+.2f}, "
                        f"|Δ|={abs_foot_jump*100:.1f}% ≥ 22%) 且地平面 PnP 深度比异常偏高 ({pnp_depth_ratio:.2f})，"
                        "疑似人物站在台阶/垫高物上或脚部未接触参考地面！"
                    )
                    cross_val_notes.append(note)
                    warnings.append(note)
                elif (
                    (pnp_depth_ratio > 1.18 and mono_check_ratio < 0.90)
                    or (pnp_depth_ratio < 0.85 and mono_check_ratio > 1.15)
                    or (bundle.is_metric and pnp_vs_mono_disc > 0.25)
                ):
                    cross_val_status = "severe_conflict" if (pnp_vs_mono_disc >= 0.28 or bundle.is_metric) else "moderate_conflict"
                    note = (
                        f"PnP 深度比 ({pnp_depth_ratio:.2f}) 与单目深度比 ({mono_check_ratio:.2f}) 显著冲突 "
                        f"(相对差 {pnp_vs_mono_disc*100:.1f}%)，场景深度几何不可靠。"
                    )
                    cross_val_notes.append(note)
                    warnings.append(note)
                elif pnp_vs_mono_disc > 0.35 and not ref_thin_blended_with_bg:
                    cross_val_status = "moderate_conflict"
                    note = (
                        f"PnP 深度比 ({pnp_depth_ratio:.2f}) 与单目相对深度比 ({mono_check_ratio:.2f}) 存在中度差异 "
                        f"({pnp_vs_mono_disc*100:.1f}%)，建议人工核验地面共面关系。"
                    )
                    cross_val_notes.append(note)
                else:
                    cross_val_status = "consistent"
            elif pnp_depth_ratio is not None or mono_check_ratio is not None:
                cross_val_status = "not_applicable"

            # Select active depth_ratio_person_to_ref ONLY when cross-validation does not severely contradict PnP!
            if (
                pnp_depth_ratio is not None
                and cross_val_status != "severe_conflict"
                and not floating_feet_suspected
                and (suspended_anomaly or not bundle.is_metric or ref_med is None)
            ):
                pnp_disc = abs(pnp_depth_ratio - 1.0) / max(1.0, pnp_depth_ratio)
                depth_ratio = pnp_depth_ratio
                discrepancy = pnp_disc
                same_plane = bool(pnp_disc <= 0.10)
                depth_type = "solvepnp_3d"
            elif ref_med is not None and ref_med > 1e-5:
                depth_ratio = float(person_med / ref_med)
                discrepancy = float(abs(person_med - ref_med) / max(person_med, ref_med))
                if floating_feet_suspected or cross_val_status == "severe_conflict":
                    same_plane = None
                elif suspended_anomaly:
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

            if depth_ratio is not None and not suspended_anomaly and not floating_feet_suspected:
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
        if cross_val_status == "severe_conflict" or floating_feet_suspected:
            depth_conf = min(depth_conf, 0.25)
        elif cross_val_status == "moderate_conflict":
            depth_conf = min(depth_conf, 0.45)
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
            raw_monocular_depth_ratio=raw_monocular_depth_ratio,
            effective_monocular_depth_ratio=effective_monocular_depth_ratio,
            pnp_depth_ratio=pnp_depth_ratio,
            foot_floor_depth_jump=foot_floor_depth_jump,
            pnp_vs_monocular_discrepancy=pnp_vs_mono_disc,
            cross_validation_status=cross_val_status,
            floating_feet_suspected=floating_feet_suspected,
            cross_validation_notes=cross_val_notes,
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
