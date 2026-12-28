"""Multi-Model Fusion & Conflict Resolution Module.

Key engineering constraints enforced:
1. NEVER naively average all predictions.
2. Detect cross-model conflicts (relative disagreement > threshold or MAD statistical outliers).
3. Reject physically implausible or statistically anomalous predictions with explicit reasons.
4. Preserve every raw model prediction alongside fused consensus in `FusionTrace` for full traceability.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from heightvision_core.detection.detector import DetectionBatchResult, compute_iou
from heightvision_core.schemas import BBox, FusionTrace, ModelPredictionRecord


class ModelFusionEngine:
    """Fuses multi-model detections and multi-estimator height predictions with anomaly detection."""

    def __init__(
        self,
        max_relative_conflict_pct: float = 0.08,
        mad_z_threshold: float = 2.5,
        plausible_height_range_cm: Tuple[float, float] = (50.0, 245.0),
    ) -> None:
        self.max_relative_conflict_pct = max_relative_conflict_pct
        self.mad_z_threshold = mad_z_threshold
        self.plausible_height_range_cm = plausible_height_range_cm

    def fuse_detections(
        self,
        batches: List[DetectionBatchResult],
        iou_match_thresh: float = 0.50,
        method: str = "wbf",  # "wbf" | "nms" | "soft_nms"
        soft_nms_sigma: float = 0.5,
        score_thresh: float = 0.25,
    ) -> Tuple[List[BBox], Dict[str, Any]]:
        """Multi-strategy detection box fusion supporting WBF, Standard NMS, and Gaussian Soft-NMS."""
        if not batches:
            return [], {"method": method, "models": [], "agreement": 0.0, "conflicts": []}
        if len(batches) == 1:
            return list(batches[0].boxes), {
                "method": "single_model",
                "models": [batches[0].model_name],
                "agreement": 1.0 if batches[0].boxes else 0.0,
                "conflicts": [],
            }

        if method == "nms":
            all_boxes = [
                BBox(b.x1, b.y1, b.x2, b.y2, b.confidence, b.label, batch.model_name)
                for batch in batches
                for b in batch.boxes
            ]
            ordered = sorted(all_boxes, key=lambda b: b.confidence, reverse=True)
            kept: List[BBox] = []
            for cand in ordered:
                if cand.confidence < score_thresh:
                    continue
                if all(compute_iou(cand, k) < iou_match_thresh for k in kept):
                    kept.append(cand)
            kept.sort(key=lambda b: (b.center[0], -b.area))
            return kept, {
                "method": "nms",
                "models": [b.model_name for b in batches],
                "raw_counts": {b.model_name: len(b.boxes) for b in batches},
                "fused_count": len(kept),
                "agreement": 1.0,
                "conflicts": [],
            }

        if method == "soft_nms":
            # Bodla et al. (ICCV 2017) Gaussian Soft-NMS: decays overlapping scores smoothly instead of hard zeroing
            pool = [
                BBox(b.x1, b.y1, b.x2, b.y2, float(b.confidence), b.label, batch.model_name)
                for batch in batches
                for b in batch.boxes
            ]
            kept = []
            while pool:
                pool.sort(key=lambda b: b.confidence, reverse=True)
                best = pool.pop(0)
                if best.confidence < score_thresh:
                    break
                kept.append(best)
                next_pool = []
                for cand in pool:
                    iou = compute_iou(best, cand)
                    if iou > 0.0:
                        cand.confidence = float(cand.confidence * math.exp(-(iou * iou) / max(1e-4, soft_nms_sigma)))
                    if cand.confidence >= score_thresh:
                        next_pool.append(cand)
                pool = next_pool
            kept.sort(key=lambda b: (b.center[0], -b.area))
            return kept, {
                "method": "soft_nms",
                "models": [b.model_name for b in batches],
                "raw_counts": {b.model_name: len(b.boxes) for b in batches},
                "fused_count": len(kept),
                "agreement": 1.0,
                "conflicts": [],
            }

        clusters: List[List[Tuple[str, BBox]]] = []
        for batch in batches:
            for box in batch.boxes:
                matched_cluster = None
                best_iou = 0.0
                for cl in clusters:
                    # Compare against cluster mean box
                    mean_box = self._average_cluster_box([b for _, b in cl])
                    iou = compute_iou(box, mean_box)
                    if iou >= iou_match_thresh and iou > best_iou:
                        best_iou = iou
                        matched_cluster = cl
                if matched_cluster is not None:
                    matched_cluster.append((batch.model_name, box))
                else:
                    clusters.append([(batch.model_name, box)])

        n_models = len(batches)
        fused: List[BBox] = []
        conflicts: List[str] = []
        agreed_clusters = 0

        for idx, cl in enumerate(clusters):
            distinct_models = {m for m, _ in cl}
            boxes_in_cl = [b for _, b in cl]
            w_box = self._average_cluster_box(boxes_in_cl)
            support_ratio = len(distinct_models) / n_models
            if len(distinct_models) == n_models:
                agreed_clusters += 1
                w_box.model_name = "fused(" + "+".join(sorted(distinct_models)) + ")"
                fused.append(w_box)
            elif w_box.confidence >= 0.60:
                # Single-model high-confidence detection: keep with penalized confidence & explicit conflict note
                w_box.confidence = float(w_box.confidence * (0.65 + 0.35 * support_ratio))
                w_box.model_name = "partial_consensus(" + "+".join(sorted(distinct_models)) + ")"
                fused.append(w_box)
                conflicts.append(
                    f"目标框 #{idx+1} 仅被 {sorted(distinct_models)} 检测到（支持度 {len(distinct_models)}/{n_models}），已降低置信度。"
                )
            else:
                conflicts.append(
                    f"丢弃低置信度单模型冲突目标框 #{idx+1} (仅 {sorted(distinct_models)}, conf={w_box.confidence:.2f})。"
                )

        fused.sort(key=lambda b: (b.center[0], -b.area))
        agreement = float(agreed_clusters / max(1, len(clusters))) if clusters else 1.0
        return fused, {
            "method": "wbf",
            "models": [b.model_name for b in batches],
            "raw_counts": {b.model_name: len(b.boxes) for b in batches},
            "fused_count": len(fused),
            "agreement": round(agreement, 4),
            "conflicts": conflicts,
        }

    @staticmethod
    def _average_cluster_box(boxes: List[BBox]) -> BBox:
        weights = np.array([max(0.05, b.confidence) for b in boxes], dtype=np.float64)
        wsum = float(weights.sum())
        x1 = float(np.sum([b.x1 * w for b, w in zip(boxes, weights)]) / wsum)
        y1 = float(np.sum([b.y1 * w for b, w in zip(boxes, weights)]) / wsum)
        x2 = float(np.sum([b.x2 * w for b, w in zip(boxes, weights)]) / wsum)
        y2 = float(np.sum([b.y2 * w for b, w in zip(boxes, weights)]) / wsum)
        conf = float(np.mean([b.confidence for b in boxes]))
        return BBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf, label="person")

    def fuse_height_predictions(
        self,
        raw_records: List[ModelPredictionRecord],
    ) -> FusionTrace:
        """Robust conflict-aware fusion of multiple height estimators.

        Steps:
        1. Filter physically implausible values (outside [50, 245] cm) or missing values.
        2. Detect mode-consistent set (calibrated estimators are NEVER diluted by uncalibrated visual priors!).
        3. Run MAD outlier rejection when >= 3 estimators exist, or conflict guard when 2 estimators disagree.
        4. Compute inverse-variance weighted consensus + combined aleatoric/epistemic uncertainty.
        """
        records = [ModelPredictionRecord(**r.__dict__) for r in raw_records]
        outliers_rejected: List[str] = []
        conflict_details: List[str] = []
        conflict_detected = False

        lo_h, hi_h = self.plausible_height_range_cm
        valid: List[ModelPredictionRecord] = []
        for rec in records:
            if rec.height_cm is None or not math.isfinite(rec.height_cm):
                rec.accepted = False
                rec.rejection_reason = "missing_or_nan"
                continue
            if not (lo_h <= rec.height_cm <= hi_h):
                rec.accepted = False
                rec.rejection_reason = f"physically_implausible({rec.height_cm:.1f}cm)"
                outliers_rejected.append(rec.estimator_name)
                conflict_detected = True
                conflict_details.append(
                    f"模型 {rec.estimator_name} 预测值 {rec.height_cm:.1f}cm 超出人体合理范围 [{lo_h:.0f}, {hi_h:.0f}]cm，已剔除。"
                )
                continue
            valid.append(rec)

        if not valid:
            return FusionTrace(
                raw_predictions=records,
                fused_height_cm=None,
                fused_uncertainty_cm=None,
                agreement_score=0.0,
                conflict_detected=conflict_detected,
                conflict_details=conflict_details,
                fusion_strategy="rejected_no_valid_predictions",
                outliers_rejected=outliers_rejected,
            )

        # Separate metric-calibrated predictors from uncalibrated visual priors so uncalibrated priors
        # NEVER corrupt calibrated metrology, while still being audited for cross-check anomalies!
        calibrated = [r for r in valid if r.mode in ("reference_calibrated", "multiview_geometry")]
        uncalibrated = [r for r in valid if r.mode == "ai_visual_estimation"]

        if calibrated:
            active = list(calibrated)
            for u in uncalibrated:
                # Keep uncalibrated prediction in audit trail, do not mix into metric average
                u.accepted = False
                u.rejection_reason = "audit_only_not_mixed_into_calibrated_metric"
                # Flag sanity conflict if calibrated result wildly disagrees (>22%) with visual prior
                cal_med = float(np.median([c.height_cm for c in calibrated]))
                rel_diff = abs(u.height_cm - cal_med) / max(1.0, cal_med)
                if rel_diff > 0.22:
                    conflict_detected = True
                    conflict_details.append(
                        f"标定结果 ({cal_med:.1f}cm) 与 AI 视觉先验 ({u.height_cm:.1f}cm) 差异达 {rel_diff*100:.1f}%，"
                        "请核对参照物尺寸或人物与参照物是否共面！"
                    )
        else:
            active = list(uncalibrated)

        # Robust outlier rejection & pairwise disagreement analysis within active estimators
        vals = np.array([r.height_cm for r in active], dtype=np.float64)
        if len(active) >= 3:
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            # Consistent scale factor for normal MAD: 1.4826 * MAD, floored at 2.0cm
            scale = max(1.4826 * mad, 2.0)
            kept: List[ModelPredictionRecord] = []
            for r in active:
                z = abs(r.height_cm - med) / scale
                if z > self.mad_z_threshold and abs(r.height_cm - med) > 6.5:
                    r.accepted = False
                    r.rejection_reason = f"mad_outlier(z={z:.2f}, med={med:.1f}cm)"
                    outliers_rejected.append(r.estimator_name)
                    conflict_detected = True
                    conflict_details.append(
                        f"剔除异常模型预测 {r.estimator_name}={r.height_cm:.1f}cm (中位数 {med:.1f}cm, z={z:.2f})。"
                    )
                else:
                    kept.append(r)
            if kept:
                active = kept

        if len(active) >= 2:
            a_vals = np.array([r.height_cm for r in active], dtype=np.float64)
            spread_cm = float(a_vals.max() - a_vals.min())
            rel_spread = spread_cm / max(1.0, float(np.median(a_vals)))
            if rel_spread > self.max_relative_conflict_pct:
                conflict_detected = True
                names_str = ", ".join(f"{r.estimator_name}={r.height_cm:.1f}cm" for r in active)
                conflict_details.append(
                    f"多算法预测分歧较大 (极差 {spread_cm:.1f}cm / {rel_spread*100:.1f}%): {names_str}；"
                    "已按几何可信度与逆方差加权融合并扩大误差区间。"
                )

        # Inverse-variance * quality weight consensus (NOT equal naive averaging!)
        weights = np.array(
            [max(0.05, r.weight) / max(0.25, float(r.uncertainty_cm) ** 2) for r in active],
            dtype=np.float64,
        )
        w_norm = weights / float(weights.sum())
        a_vals = np.array([r.height_cm for r in active], dtype=np.float64)
        a_uncs = np.array([max(0.5, float(r.uncertainty_cm)) for r in active], dtype=np.float64)

        fused_h = float(np.sum(w_norm * a_vals))
        # Epistemic disagreement variance + weighted aleatoric uncertainty
        epistemic_var = float(np.sum(w_norm * ((a_vals - fused_h) ** 2)))
        aleatoric_var = float(np.sum(w_norm * (a_uncs ** 2)))
        fused_unc = float(math.sqrt(aleatoric_var + epistemic_var))

        # Agreement score in [0, 1]
        if len(active) == 1:
            agreement = 0.78 if not conflict_detected else 0.55
        else:
            disagreement_std = math.sqrt(epistemic_var)
            # 0 cm std -> 1.0 agreement; 12 cm std -> ~0.35 agreement
            agreement = float(np.clip(math.exp(-disagreement_std / 12.0), 0.15, 1.0))
            if outliers_rejected:
                agreement *= 0.85

        return FusionTrace(
            raw_predictions=records,
            fused_height_cm=fused_h,
            fused_uncertainty_cm=fused_unc,
            agreement_score=float(np.clip(agreement, 0.0, 1.0)),
            conflict_detected=conflict_detected,
            conflict_details=conflict_details,
            fusion_strategy="inverse_variance_mad_robust_consensus",
            outliers_rejected=outliers_rejected,
        )
