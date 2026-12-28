"""Fine-grained human instance segmentation module.

Supports:
- SAM 2 (sam2_b.pt / sam2_t.pt via Ultralytics SAM) prompted by person bboxes
- YOLO11-seg (yolo11n-seg.pt / yolo11m-seg.pt)
- OpenCV GrabCut + morphological refinement fallback for lightweight local environments
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.detection.detector import compute_iou, _resolve_device, _reset_vram_stats, _read_peak_vram_mb
from heightvision_core.schemas import BBox, SegmentationResult


@dataclass
class SegmentationOutputBundle:
    model_name: str
    backend: str
    device: str
    results: List[SegmentationResult] = field(default_factory=list)
    masks: List[np.ndarray] = field(default_factory=list)  # uint8 binary HxW masks (0 or 1)
    latency_ms: float = 0.0
    peak_vram_mb: float = 0.0
    warnings: List[str] = field(default_factory=list)


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter / union) if union > 0 else 0.0


def compute_mask_dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    inter = int(np.logical_and(a, b).sum())
    denom = int(a.sum() + b.sum())
    return float(2.0 * inter / denom) if denom > 0 else 0.0


def _mask_to_result(
    mask: np.ndarray,
    person_index: int,
    model_name: str,
    confidence: float,
    ref_box: Optional[BBox] = None,
    image_bgr: Optional[np.ndarray] = None,
    peer_masks: Optional[List[np.ndarray]] = None,
    two_stage_refined: bool = False,
) -> SegmentationResult:
    h, w = mask.shape[:2]
    bin_mask = (mask > 0).astype(np.uint8)
    area = int(bin_mask.sum())
    if area == 0:
        return SegmentationResult(
            person_index=person_index,
            model_name=model_name,
            mask_confidence=0.0,
            mask_shape=(h, w),
            occluded_regions=["empty_mask"],
            head_boundary_uncertainty_px=25.0,
            foot_boundary_uncertainty_px=25.0,
            two_stage_refined=two_stage_refined,
        )

    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygon: List[List[float]] = []
    if contours:
        largest = max(contours, key=cv2.contourArea)
        eps = 0.002 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, max(1.0, eps), True)
        polygon = [[float(pt[0][0]), float(pt[0][1])] for pt in approx]

    ys, xs = np.where(bin_mask > 0)
    mx1, my1, mx2, my2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    mask_bbox = BBox(x1=mx1, y1=my1, x2=mx2, y2=my2, confidence=confidence, label="person_mask", model_name=model_name)

    border_margin = max(2, int(round(0.005 * min(h, w))))
    touches_top = bool(my1 <= border_margin)
    touches_bottom = bool(my2 >= h - 1 - border_margin)
    touches_side = bool(mx1 <= border_margin or mx2 >= w - 1 - border_margin)

    # Outer contour top & bottom candidates (explicitly NOT treated directly as true crown!)
    top_y_cand = float(np.percentile(ys, 1.0))
    top_xs = xs[ys <= top_y_cand + 2.5]
    head_cand = (float(np.median(top_xs)) if len(top_xs) else mask_bbox.center[0], top_y_cand)

    bot_y_cand = float(np.percentile(ys, 99.0))
    bot_xs = xs[ys >= bot_y_cand - 2.5]
    foot_cand = (float(np.median(bot_xs)) if len(bot_xs) else mask_bbox.center[0], bot_y_cand)

    # Phase 02: Contour quality (boundary gradient support), occlusion tags & boundary uncertainties
    occluded_regions: List[str] = []
    if touches_top:
        occluded_regions.append("top_cropped")
    if touches_bottom:
        occluded_regions.append("bottom_cropped")
    if touches_side:
        occluded_regions.append("side_cropped")

    # Loose clothing indicator: unusually high fill ratio in lower torso/legs
    if ref_box is not None and ref_box.area > 100:
        fill_ratio = area / max(1.0, ref_box.area)
        if fill_ratio > 0.72:
            occluded_regions.append("loose_clothing_or_wide_silhouette")

    # Inter-person overlap check
    if peer_masks:
        for j, pm in enumerate(peer_masks):
            if j != person_index and pm is not None and pm.shape == bin_mask.shape:
                inter = int(np.logical_and(bin_mask > 0, pm > 0).sum())
                if inter / max(1, area) > 0.03:
                    occluded_regions.append("inter_person_mask_overlap")
                    break

    contour_quality = float(np.clip(confidence, 0.25, 0.96))
    head_unc_px = 2.5 if two_stage_refined else 4.5
    foot_unc_px = 2.5 if two_stage_refined else 4.5
    if image_bgr is not None and image_bgr.shape[:2] == (h, w):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        # Measure gradient contrast along mask boundary ring
        ring = cv2.dilate(bin_mask, np.ones((3, 3), np.uint8)) - cv2.erode(bin_mask, np.ones((3, 3), np.uint8))
        ring_vals = grad[ring > 0]
        if len(ring_vals) > 10:
            edge_strength = float(np.clip(np.median(ring_vals) / 45.0, 0.2, 1.0))
            contour_quality = float(np.clip(0.55 * confidence + 0.45 * edge_strength, 0.15, 0.98))
            if edge_strength < 0.45:
                head_unc_px += 3.0
                foot_unc_px += 3.0

    if touches_top:
        head_unc_px = max(head_unc_px, 20.0)
    if touches_bottom:
        foot_unc_px = max(foot_unc_px, 20.0)

    completeness = 1.0
    if touches_top:
        completeness -= 0.30
    if touches_bottom:
        completeness -= 0.35
    if touches_side:
        completeness -= 0.10
    if ref_box is not None and ref_box.height > 1:
        fill_ratio = area / max(1.0, ref_box.area)
        if fill_ratio < 0.12:
            completeness -= 0.25
    completeness = float(np.clip(completeness, 0.0, 1.0))

    return SegmentationResult(
        person_index=person_index,
        mask_polygon=polygon,
        mask_area_px=area,
        mask_bbox=mask_bbox,
        mask_confidence=confidence,
        model_name=model_name,
        completeness_ratio=completeness,
        touches_top_border=touches_top,
        touches_bottom_border=touches_bottom,
        touches_side_border=touches_side,
        mask_shape=(h, w),
        contour_quality_score=contour_quality,
        occluded_regions=occluded_regions,
        head_boundary_uncertainty_px=head_unc_px,
        foot_boundary_uncertainty_px=foot_unc_px,
        head_candidate_xy=head_cand,
        foot_candidate_xy=foot_cand,
        two_stage_refined=two_stage_refined,
    )


class PersonSegmenter:
    """Multi-backend human instance segmenter (SAM 2, YOLO11-seg, GrabCut)."""

    MODEL_SPECS: Dict[str, Tuple[str, str]] = {
        "sam2_b": ("ultralytics_sam2", "sam2_b.pt"),
        "sam2_t": ("ultralytics_sam2", "sam2_t.pt"),
        "sam2_l": ("ultralytics_sam2", "sam2_l.pt"),
        "yolo11n_seg": ("ultralytics_yolo_seg", "yolo11n-seg.pt"),
        "yolo11m_seg": ("ultralytics_yolo_seg", "yolo11m-seg.pt"),
        "grabcut_fallback": ("opencv_grabcut", "GrabCut_Refined"),
    }

    def __init__(
        self,
        model_name: str = "yolo11n_seg",
        device: str = "auto",
        conf_threshold: float = 0.25,
        allow_fallback: bool = True,
    ) -> None:
        self.requested_model = model_name
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.conf_threshold = conf_threshold
        self.allow_fallback = allow_fallback
        self.backend = ""
        self._model: Any = None
        self._load_warnings: List[str] = []
        self._load_model()

    def _load_model(self) -> None:
        backend, weights = self.MODEL_SPECS.get(self.model_name, ("ultralytics_yolo_seg", self.model_name))
        try:
            if backend == "ultralytics_sam2":
                from ultralytics import SAM
                self._model = SAM(weights)
                self.backend = backend
                return
            if backend == "ultralytics_yolo_seg":
                from ultralytics import YOLO
                self._model = YOLO(weights)
                self.backend = backend
                return
            if backend == "opencv_grabcut":
                self.backend = "opencv_grabcut"
                return
        except Exception as exc:
            if not self.allow_fallback:
                raise RuntimeError(f"Failed to load segmenter '{self.model_name}': {exc}") from exc
            self._load_warnings.append(
                f"Segmenter '{self.model_name}' unavailable ({exc}); fell back to grabcut_fallback."
            )
            self.model_name = "grabcut_fallback"
            self.backend = "opencv_grabcut"
            self.device = "cpu"

    def segment(
        self,
        image_bgr: np.ndarray,
        person_boxes: List[BBox],
    ) -> SegmentationOutputBundle:
        h, w = image_bgr.shape[:2]
        _reset_vram_stats(self.device)
        t0 = time.perf_counter()
        warnings = list(self._load_warnings)
        masks: List[np.ndarray] = []
        results: List[SegmentationResult] = []

        if not person_boxes:
            return SegmentationOutputBundle(
                model_name=self.model_name,
                backend=self.backend,
                device=self.device,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                warnings=warnings,
            )

        if self.backend == "ultralytics_sam2":
            bboxes_arr = [[b.x1, b.y1, b.x2, b.y2] for b in person_boxes]
            preds = self._model.predict(
                source=image_bgr,
                bboxes=bboxes_arr,
                device=0 if self.device == "cuda" else "cpu",
                verbose=False,
            )
            raw_masks = preds[0].masks.data.detach().cpu().numpy() if (preds and preds[0].masks is not None) else []
            for idx, box in enumerate(person_boxes):
                if idx < len(raw_masks):
                    m = cv2.resize(raw_masks[idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                    bin_m = (m >= 0.5).astype(np.uint8)
                    conf = max(0.80, box.confidence)
                else:
                    bin_m = self._grabcut_single(image_bgr, box)
                    conf = 0.50
                    warnings.append(f"SAM2 missed mask for person {idx}; refined with GrabCut.")
                bin_m = self._keep_primary_component(bin_m, box)
                masks.append(bin_m)
            for idx, (box, bin_m) in enumerate(zip(person_boxes, masks)):
                results.append(_mask_to_result(bin_m, idx, self.model_name, max(0.80, box.confidence), box, image_bgr, masks))

        elif self.backend == "ultralytics_yolo_seg":
            preds = self._model.predict(
                source=image_bgr,
                conf=self.conf_threshold,
                classes=[0],
                device=0 if self.device == "cuda" else "cpu",
                verbose=False,
            )
            cand_masks: List[Tuple[BBox, np.ndarray, float]] = []
            if preds and preds[0].masks is not None and preds[0].boxes is not None:
                xyxy = preds[0].boxes.xyxy.detach().cpu().numpy()
                confs = preds[0].boxes.conf.detach().cpu().numpy()
                mdata = preds[0].masks.data.detach().cpu().numpy()
                for b_arr, c_val, m_arr in zip(xyxy, confs, mdata):
                    cb = BBox(float(b_arr[0]), float(b_arr[1]), float(b_arr[2]), float(b_arr[3]), float(c_val))
                    m_full = (cv2.resize(m_arr.astype(np.float32), (w, h)) >= 0.5).astype(np.uint8)
                    cand_masks.append((cb, m_full, float(c_val)))

            confs_matched: List[float] = []
            for idx, box in enumerate(person_boxes):
                best_iou, best_mask, best_conf = 0.0, None, 0.0
                for cb, cm, cc in cand_masks:
                    iou = compute_iou(box, cb)
                    if iou > best_iou:
                        best_iou, best_mask, best_conf = iou, cm, cc
                if best_mask is not None and best_iou >= 0.30:
                    bin_m = self._keep_primary_component(best_mask, box)
                    conf = best_conf
                else:
                    bin_m = self._grabcut_single(image_bgr, box)
                    conf = 0.55
                    warnings.append(f"YOLO-seg mask IoU low ({best_iou:.2f}) for person {idx}; used GrabCut refinement.")
                masks.append(bin_m)
                confs_matched.append(conf)
            for idx, (box, bin_m, conf) in enumerate(zip(person_boxes, masks, confs_matched)):
                results.append(_mask_to_result(bin_m, idx, self.model_name, conf, box, image_bgr, masks))

        else:
            for idx, box in enumerate(person_boxes):
                bin_m = self._grabcut_single(image_bgr, box)
                masks.append(bin_m)
            for idx, (box, bin_m) in enumerate(zip(person_boxes, masks)):
                results.append(_mask_to_result(bin_m, idx, self.model_name, 0.60, box, image_bgr, masks))

        return SegmentationOutputBundle(
            model_name=self.model_name,
            backend=self.backend,
            device=self.device,
            results=results,
            masks=masks,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_vram_mb=_read_peak_vram_mb(self.device),
            warnings=warnings,
        )

    @staticmethod
    def _keep_primary_component(bin_mask: np.ndarray, box: BBox) -> np.ndarray:
        """Remove disconnected noise speckles while preserving limb fragments inside person bbox."""
        if bin_mask.sum() == 0:
            return bin_mask
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
        if num_labels <= 2:
            return bin_mask
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        keep = np.zeros_like(bin_mask)
        bx1, by1, bx2, by2 = int(box.x1), int(box.y1), int(box.x2), int(box.y2)
        for lbl in range(1, num_labels):
            a = stats[lbl, cv2.CC_STAT_AREA]
            lx = stats[lbl, cv2.CC_STAT_LEFT] + stats[lbl, cv2.CC_STAT_WIDTH] * 0.5
            ly = stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT] * 0.5
            inside = (bx1 <= lx <= bx2) and (by1 <= ly <= by2)
            if a >= max_area * 0.08 or (inside and a >= max_area * 0.015):
                keep[labels == lbl] = 1
        return keep

    @staticmethod
    def _grabcut_single(image_bgr: np.ndarray, box: BBox) -> np.ndarray:
        h, w = image_bgr.shape[:2]
        x1 = max(1, int(round(box.x1)))
        y1 = max(1, int(round(box.y1)))
        x2 = min(w - 2, int(round(box.x2)))
        y2 = min(h - 2, int(round(box.y2)))
        if x2 - x1 < 8 or y2 - y1 < 8:
            out = np.zeros((h, w), dtype=np.uint8)
            out[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 1
            return out

        # Run GrabCut inside a padded ROI for speed and boundary accuracy
        pad = 12
        rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
        rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)
        roi = image_bgr[ry1:ry2, rx1:rx2]
        rh, rw = roi.shape[:2]
        gc_mask = np.zeros((rh, rw), np.uint8)
        rect = (max(1, x1 - rx1), max(1, y1 - ry1), max(2, x2 - x1), max(2, y2 - y1))
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(roi, gc_mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
            fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        except Exception:
            fg = np.zeros((rh, rw), dtype=np.uint8)
            fg[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = 1

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
        full = np.zeros((h, w), dtype=np.uint8)
        full[ry1:ry2, rx1:rx2] = fg
        if full.sum() < 0.05 * box.area:
            # Edge-based silhouette fallback inside box
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            bg_med = np.median(np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]))
            diff = (np.abs(gray.astype(np.float32) - bg_med) > 16.0).astype(np.uint8)
            diff = cv2.morphologyEx(diff, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            full[ry1:ry2, rx1:rx2] = diff
        return full


class TwoStagePersonSegmenter:
    """Phase 02 Two-Stage Human Instance Segmentation Engine.

    Stage 1: Fast instance mask via YOLO11-seg (generates clean instance masks quickly).
    Stage 2: Targeted SAM 2 boundary refinement on head/hair crown band (top 22%),
             feet/sole ground contact band (bottom 18%), and overlapping/low-quality masks.
    """

    def __init__(
        self,
        fast_model: str = "yolo11n_seg",
        refiner_model: str = "sam2_t",
        device: str = "auto",
        allow_fallback: bool = True,
        refine_quality_threshold: float = 0.86,
    ) -> None:
        self.fast_seg = PersonSegmenter(model_name=fast_model, device=device, allow_fallback=allow_fallback)
        self.refiner_seg: Optional[PersonSegmenter] = None
        self.refiner_model_name = refiner_model
        self.device = self.fast_seg.device
        self.refine_quality_threshold = refine_quality_threshold
        self.model_name = f"two_stage({self.fast_seg.model_name}+{refiner_model})"
        self.backend = "two_stage_yolo_sam2"
        try:
            cand = PersonSegmenter(model_name=refiner_model, device=device, allow_fallback=False)
            self.refiner_seg = cand
        except Exception:
            self.refiner_seg = None

    def segment(
        self,
        image_bgr: np.ndarray,
        person_boxes: List[BBox],
        always_refine_extremities: bool = True,
    ) -> SegmentationOutputBundle:
        t0 = time.perf_counter()
        stage1 = self.fast_seg.segment(image_bgr, person_boxes)
        if not person_boxes or self.refiner_seg is None:
            return stage1

        h, w = image_bgr.shape[:2]
        # Determine which person instances benefit from Stage 2 SAM 2 refinement
        refine_indices = [
            idx
            for idx, r in enumerate(stage1.results)
            if always_refine_extremities
            or r.contour_quality_score < self.refine_quality_threshold
            or len(r.occluded_regions) > 0
        ]
        if not refine_indices:
            return stage1

        refine_boxes = [person_boxes[i] for i in refine_indices]
        stage2 = self.refiner_seg.segment(image_bgr, refine_boxes)

        merged_masks = list(stage1.masks)
        warnings = list(stage1.warnings) + list(stage2.warnings)

        for local_i, orig_idx in enumerate(refine_indices):
            m1 = stage1.masks[orig_idx]
            m2 = stage2.masks[local_i]
            box = person_boxes[orig_idx]
            if m2 is None or m2.sum() == 0:
                continue
            iou = compute_mask_iou(m1, m2)
            # Only fuse if SAM 2 targets the same person instance (IoU >= 0.45)
            if iou >= 0.45:
                # Replace head top 22% and foot bottom 18% bands with crisp SAM 2 contour;
                # keep consensus body core to prevent background bleed in multi-person overlap
                fused = m1.copy()
                y_head_cut = int(np.clip(round(box.y1 + 0.22 * box.height), 0, h))
                y_foot_cut = int(np.clip(round(box.y2 - 0.18 * box.height), 0, h))
                fused[:y_head_cut, :] = m2[:y_head_cut, :]
                fused[y_foot_cut:, :] = m2[y_foot_cut:, :]
                # Also prefer SAM 2 on whole body if Stage 1 had low contour quality
                if stage1.results[orig_idx].contour_quality_score < 0.72:
                    fused = m2.copy()
                merged_masks[orig_idx] = PersonSegmenter._keep_primary_component(fused, box)
            else:
                warnings.append(
                    f"Two-stage SAM2 mask disagreed with Stage-1 for person {orig_idx} (IoU={iou:.2f}); kept Stage-1 mask."
                )

        merged_results = [
            _mask_to_result(
                merged_masks[i],
                i,
                self.model_name,
                max(stage1.results[i].mask_confidence, 0.85 if i in refine_indices else 0.0),
                person_boxes[i],
                image_bgr,
                merged_masks,
                two_stage_refined=(i in refine_indices),
            )
            for i in range(len(person_boxes))
        ]
        return SegmentationOutputBundle(
            model_name=self.model_name,
            backend=self.backend,
            device=self.device,
            results=merged_results,
            masks=merged_masks,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_vram_mb=max(stage1.peak_vram_mb, stage2.peak_vram_mb),
            warnings=warnings,
        )

