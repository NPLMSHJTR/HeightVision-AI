"""Independent Phase 02 Evaluation Engine, Statistical Auditor, and Conformal Interval Calibrator.

Phase 02 fixes and upgrades:
1. Single source of truth: EVERY metric (MAE, RMSE, Median AE, P90/P95, CI coverage,
   rejection rate, success measurement rate, stratified breakdown, domain breakdown) is
   recomputed deterministically from the exact same per-sample raw prediction records.
2. Fixes Phase 01 good-subset filtering bug: subsets are filtered strictly by INPUT
   condition (`is_calibrated_good_condition`), NEVER by output `measurement_mode`, so
   rejected samples inside a good-condition subset are properly reflected in `rejection_rate`
   and `success_measurement_rate` while excluded from numeric regression error.
3. Strict domain isolation (`real_photo` vs `synthetic` vs `calibrated_3d_pinhole_projection`).
4. Exports raw per-sample CSV and JSON alongside summary metrics for 100% auditability.
5. Adds dedicated Head-Top and Foot-Bottom localization error evaluation (Mean/Median/P90/P95 px,
   resolution-normalized error, and occlusion failure rate).
6. Adds Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, duplicate/miss rates, and grouped detection metrics.
7. Adds split-isolated Conformal / Residual Interval Calibrator (fits on val/cal split, applies to test split).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from heightvision_core.detection.detector import compute_iou
from heightvision_core.schemas import BBox
from heightvision_core.segmentation.segmenter import compute_mask_dice, compute_mask_iou


@dataclass
class EvaluationSample:
    """Single traceable raw evaluation record."""
    image_id: str
    person_id: str
    predicted_height_cm: Optional[float]
    actual_height_cm: Optional[float] = None          # MUST be None if real height label is absent!
    prediction_interval_cm: Optional[Tuple[float, float]] = None
    measurement_mode: str = "reference_calibrated"
    measurement_condition: str = "unspecified"
    body_pose: str = "standing_straight"
    occlusion_level: str = "none"
    reference_object: Optional[str] = None
    quality_grade: str = "unknown"
    confidence_score: Optional[float] = None
    rejection_reason: Optional[str] = None
    latency_ms: float = 0.0
    is_calibrated_good_condition: bool = False
    split: str = "test"                               # train | val | test | unassigned
    data_domain: str = "calibrated_3d_pinhole_projection"  # real_photo | synthetic | calibrated_3d_pinhole_projection
    annotation_basis: str = ""
    # Optional pixel localization ground truth & predictions for head/foot accuracy audit
    pred_head_xy: Optional[Tuple[float, float]] = None
    gt_head_xy: Optional[Tuple[float, float]] = None
    pred_foot_xy: Optional[Tuple[float, float]] = None
    gt_foot_xy: Optional[Tuple[float, float]] = None
    image_height_px: Optional[int] = None
    gt_person_height_px: Optional[float] = None
    # Phase 02.1 explicit grouping & reporting strata
    sample_group: str = "unspecified"
    reporting_stratum: str = "unspecified"
    cutout_source: str = ""
    selection_reason: str = ""

    def to_flat_dict(self) -> Dict[str, Any]:
        err = (
            round(float(self.predicted_height_cm) - float(self.actual_height_cm), 4)
            if (self.predicted_height_cm is not None and self.actual_height_cm is not None)
            else None
        )
        abs_err = round(abs(err), 4) if err is not None else None
        lo = round(float(self.prediction_interval_cm[0]), 2) if self.prediction_interval_cm else None
        hi = round(float(self.prediction_interval_cm[1]), 2) if self.prediction_interval_cm else None
        width_cm = round(float(hi - lo), 2) if (lo is not None and hi is not None) else None
        covered = (
            bool(lo <= float(self.actual_height_cm) <= hi)
            if (lo is not None and hi is not None and self.actual_height_cm is not None)
            else None
        )
        head_err_px = (
            round(float(math.hypot(self.pred_head_xy[0] - self.gt_head_xy[0], self.pred_head_xy[1] - self.gt_head_xy[1])), 3)
            if (self.pred_head_xy is not None and self.gt_head_xy is not None)
            else None
        )
        foot_err_px = (
            round(float(math.hypot(self.pred_foot_xy[0] - self.gt_foot_xy[0], self.pred_foot_xy[1] - self.gt_foot_xy[1])), 3)
            if (self.pred_foot_xy is not None and self.gt_foot_xy is not None)
            else None
        )
        return {
            "image_id": self.image_id,
            "person_id": self.person_id,
            "split": self.split,
            "sample_group": self.sample_group,
            "reporting_stratum": self.reporting_stratum,
            "data_domain": self.data_domain,
            "annotation_basis": self.annotation_basis,
            "measurement_condition": self.measurement_condition,
            "is_calibrated_good_condition": bool(self.is_calibrated_good_condition),
            "body_pose": self.body_pose,
            "occlusion_level": self.occlusion_level,
            "reference_object": self.reference_object or "",
            "cutout_source": self.cutout_source,
            "measurement_mode": self.measurement_mode,
            "quality_grade": self.quality_grade,
            "confidence_score": round(float(self.confidence_score), 4) if self.confidence_score is not None else None,
            "actual_height_cm": round(float(self.actual_height_cm), 2) if self.actual_height_cm is not None else None,
            "predicted_height_cm": round(float(self.predicted_height_cm), 2) if self.predicted_height_cm is not None else None,
            "signed_error_cm": err,
            "abs_error_cm": abs_err,
            "interval_lower_cm": lo,
            "interval_upper_cm": hi,
            "interval_width_cm": width_cm,
            "interval_covered": covered,
            "is_rejected": self.predicted_height_cm is None or self.measurement_mode == "rejected",
            "rejection_reason": self.rejection_reason or "",
            "head_error_px": head_err_px,
            "foot_error_px": foot_err_px,
            "latency_ms": round(float(self.latency_ms), 2),
        }


class ConformalIntervalCalibrator:
    """Split-conformal residual calibrator for statistically grounded prediction intervals.

    Fits normalized residual quantile q_{1-alpha} on a dedicated validation/calibration split
    (NEVER on the test split!) and constructs intervals [y_hat - q * sigma, y_hat + q * sigma].
    """

    def __init__(self, target_coverage: float = 0.95) -> None:
        self.target_coverage = float(np.clip(target_coverage, 0.50, 0.995))
        self.scale_factor: float = 1.96
        self.additive_floor_cm: float = 1.5
        self.fitted_split: Optional[str] = None
        self.calibration_n: int = 0
        self.is_fitted: bool = False

    def fit(
        self,
        calibration_residuals_cm: List[float],
        predicted_sigmas_cm: Optional[List[float]] = None,
        split_name: str = "val",
    ) -> Dict[str, Any]:
        """Fit finite-sample split-conformal quantile q = Quantile_{(1-alpha)*(1+1/n)}."""
        if split_name == "test":
            raise ValueError("Data leakage violation: NEVER fit ConformalIntervalCalibrator on the 'test' split!")
        abs_res = np.abs(np.asarray(calibration_residuals_cm, dtype=np.float64))
        n = len(abs_res)
        if n == 0:
            return {"fitted": False, "reason": "empty_calibration_set"}

        if predicted_sigmas_cm is not None and len(predicted_sigmas_cm) == n:
            sigmas = np.maximum(np.asarray(predicted_sigmas_cm, dtype=np.float64), 0.5)
            scores = abs_res / sigmas
            q_level = min(1.0, math.ceil((n + 1) * self.target_coverage) / n)
            self.scale_factor = float(np.quantile(scores, q_level, method="higher"))
            self.additive_floor_cm = float(max(1.0, np.percentile(abs_res, 50) * 0.5))
        else:
            q_level = min(1.0, math.ceil((n + 1) * self.target_coverage) / n)
            q_cm = float(np.quantile(abs_res, q_level, method="higher"))
            self.scale_factor = 1.0
            self.additive_floor_cm = max(1.0, q_cm)

        self.fitted_split = split_name
        self.calibration_n = n
        self.is_fitted = True
        anomalous_calib = bool(self.additive_floor_cm > 15.0 or self.scale_factor > 5.0)
        return {
            "fitted": True,
            "fitted_split": self.fitted_split,
            "calibration_n": n,
            "target_coverage": self.target_coverage,
            "scale_factor": round(self.scale_factor, 4),
            "additive_floor_cm": round(self.additive_floor_cm, 3),
            "val_residual_mean_cm": round(float(np.mean(abs_res)), 3),
            "val_residual_median_cm": round(float(np.median(abs_res)), 3),
            "val_residual_max_cm": round(float(np.max(abs_res)), 3),
            "anomalous_calibration_interval_warning": anomalous_calib,
        }

    def predict_interval(self, pred_height_cm: float, pred_sigma_cm: float) -> Tuple[float, float]:
        half_w = max(self.additive_floor_cm, self.scale_factor * max(0.5, float(pred_sigma_cm)))
        return (round(pred_height_cm - half_w, 2), round(pred_height_cm + half_w, 2))

    def audit_interval_performance(
        self,
        samples: List[EvaluationSample],
        anomalous_width_threshold_cm: float = 30.0,
    ) -> Dict[str, Any]:
        """Phase 02.1 interval audit: coverage, mean/median width, per-condition coverage, anomalous wide flags."""
        measured = [
            s
            for s in samples
            if s.actual_height_cm is not None
            and s.predicted_height_cm is not None
            and s.prediction_interval_cm is not None
            and s.measurement_mode != "rejected"
        ]
        widths: List[float] = []
        covered_flags: List[float] = []
        anomalous: List[Dict[str, Any]] = []
        by_cond_raw: Dict[str, List[Tuple[float, float]]] = {}

        for s in measured:
            lo, hi = s.prediction_interval_cm
            w_cm = float(hi - lo)
            cov = 1.0 if lo <= float(s.actual_height_cm) <= hi else 0.0
            widths.append(w_cm)
            covered_flags.append(cov)
            by_cond_raw.setdefault(s.measurement_condition, []).append((cov, w_cm))
            if w_cm > anomalous_width_threshold_cm:
                anomalous.append({
                    "image_id": s.image_id,
                    "person_id": s.person_id,
                    "condition": s.measurement_condition,
                    "measurement_mode": s.measurement_mode,
                    "interval_width_cm": round(w_cm, 2),
                    "interval_cm": [round(float(lo), 2), round(float(hi), 2)],
                })

        by_condition = {
            cond: {
                "count": len(vals),
                "coverage_rate": round(float(np.mean([v[0] for v in vals])), 4),
                "mean_width_cm": round(float(np.mean([v[1] for v in vals])), 2),
                "median_width_cm": round(float(np.median([v[1] for v in vals])), 2),
            }
            for cond, vals in sorted(by_cond_raw.items())
        }

        return {
            "fitted_split": self.fitted_split,
            "calibration_n": self.calibration_n,
            "target_coverage": self.target_coverage,
            "evaluated_measured_n": len(measured),
            "coverage_rate": round(float(np.mean(covered_flags)), 4) if covered_flags else None,
            "mean_interval_width_cm": round(float(np.mean(widths)), 2) if widths else None,
            "median_interval_width_cm": round(float(np.median(widths)), 2) if widths else None,
            "max_interval_width_cm": round(float(np.max(widths)), 2) if widths else None,
            "anomalous_width_threshold_cm": float(anomalous_width_threshold_cm),
            "anomalous_wide_count": len(anomalous),
            "anomalous_wide_samples": anomalous,
            "by_condition_coverage": by_condition,
        }


def compute_detection_map(
    pred_boxes_per_img: List[List[BBox]],
    gt_boxes_per_img: List[List[BBox]],
    iou_thresholds: Optional[List[float]] = None,
    eval_iou_for_prf: float = 0.50,
) -> Dict[str, Any]:
    """Compute COCO-style mAP@0.5, mAP@0.5:0.95, Precision, Recall, F1, duplicate rate, and miss rate."""
    thresholds = iou_thresholds or [round(0.50 + 0.05 * k, 2) for k in range(10)]
    aps: Dict[float, float] = {}

    total_gt = sum(len(g) for g in gt_boxes_per_img)
    total_preds = sum(len(p) for p in pred_boxes_per_img)
    if total_gt == 0:
        return {
            "mAP_50": 0.0,
            "mAP_50_95": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "duplicate_rate": 0.0,
            "miss_rate": 0.0,
            "total_gt": 0,
            "total_preds": total_preds,
        }

    all_preds: List[Tuple[int, BBox]] = []
    for img_idx, boxes in enumerate(pred_boxes_per_img):
        for b in boxes:
            all_preds.append((img_idx, b))
    all_preds.sort(key=lambda item: item[1].confidence, reverse=True)

    tp_50 = 0
    fp_50 = 0
    dup_50 = 0

    for thr in thresholds:
        matched_gt = [[False] * len(g) for g in gt_boxes_per_img]
        tp = np.zeros(len(all_preds), dtype=np.float64)
        fp = np.zeros(len(all_preds), dtype=np.float64)

        for idx, (img_idx, pbox) in enumerate(all_preds):
            gts = gt_boxes_per_img[img_idx]
            best_iou, best_j = 0.0, -1
            best_any_iou = 0.0
            for j, gbox in enumerate(gts):
                iou = compute_iou(pbox, gbox)
                if iou > best_any_iou:
                    best_any_iou = iou
                if not matched_gt[img_idx][j] and iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= thr and best_j >= 0:
                tp[idx] = 1.0
                matched_gt[img_idx][best_j] = True
            else:
                fp[idx] = 1.0
                if abs(thr - eval_iou_for_prf) < 1e-6 and best_any_iou >= thr:
                    dup_50 += 1

        if abs(thr - eval_iou_for_prf) < 1e-6:
            tp_50 = int(tp.sum())
            fp_50 = int(fp.sum())

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / max(1, total_gt)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

        recall_grid = np.linspace(0.0, 1.0, 101)
        interp_p = [float(precisions[recalls >= r].max()) if np.any(recalls >= r) else 0.0 for r in recall_grid]
        aps[thr] = float(np.mean(interp_p))

    prec = float(tp_50 / max(1, tp_50 + fp_50))
    rec = float(tp_50 / max(1, total_gt))
    f1 = float(2.0 * prec * rec / max(1e-9, prec + rec))
    return {
        "mAP_50": round(aps.get(0.50, 0.0), 4),
        "mAP_50_95": round(float(np.mean(list(aps.values()))), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp_50": tp_50,
        "fp_50": fp_50,
        "fn_50": total_gt - tp_50,
        "duplicate_boxes_50": dup_50,
        "duplicate_rate": round(dup_50 / max(1, total_preds), 4),
        "miss_rate": round((total_gt - tp_50) / max(1, total_gt), 4),
        "total_gt": total_gt,
        "total_preds": total_preds,
    }


def compute_grouped_detection_metrics(
    pred_boxes_per_img: List[List[BBox]],
    gt_boxes_per_img: List[List[BBox]],
    img_metadata: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Stratify detection Precision/Recall/F1/mAP by person pixel size, occlusion level, and crowd count."""
    groups: Dict[str, Dict[str, List[int]]] = {"by_size": {}, "by_occlusion": {}, "by_crowd_count": {}}

    for idx, (gts, meta) in enumerate(zip(gt_boxes_per_img, img_metadata)):
        occ = str(meta.get("occlusion_level") or "none")
        groups["by_occlusion"].setdefault(occ, []).append(idx)
        n_gt = len(gts)
        crowd_bucket = "single_person" if n_gt <= 1 else ("2_to_3_persons" if n_gt <= 3 else "4_plus_crowd")
        groups["by_crowd_count"].setdefault(crowd_bucket, []).append(idx)
        if gts:
            med_h = float(np.median([g.height for g in gts]))
            size_bucket = "small(<220px)" if med_h < 220 else ("medium(220-420px)" if med_h <= 420 else "large(>420px)")
            groups["by_size"].setdefault(size_bucket, []).append(idx)

    out: Dict[str, Any] = {}
    for gname, buckets in groups.items():
        out[gname] = {}
        for bname, idxs in sorted(buckets.items()):
            out[gname][bname] = compute_detection_map(
                [pred_boxes_per_img[i] for i in idxs],
                [gt_boxes_per_img[i] for i in idxs],
            )
    return out


def compute_head_foot_localization_metrics(samples: List[EvaluationSample]) -> Dict[str, Any]:
    """Evaluate Head-Top and Foot-Bottom localization errors independently (Phase 02 Section 7)."""

    def _calc(is_head: bool) -> Dict[str, Any]:
        px_errs: List[float] = []
        norm_img_errs: List[float] = []
        norm_person_errs: List[float] = []
        total_with_gt = 0
        failed_total = 0
        occluded_gt = 0
        occluded_failed = 0

        for s in samples:
            gt = s.gt_head_xy if is_head else s.gt_foot_xy
            pred = s.pred_head_xy if is_head else s.pred_foot_xy
            if gt is None:
                continue
            total_with_gt += 1
            is_occ = s.occlusion_level in ("moderate", "heavy")
            if is_occ:
                occluded_gt += 1
            if pred is None:
                failed_total += 1
                if is_occ:
                    occluded_failed += 1
                continue
            e = float(math.hypot(pred[0] - gt[0], pred[1] - gt[1]))
            px_errs.append(e)
            if s.image_height_px and s.image_height_px > 0:
                norm_img_errs.append(e / float(s.image_height_px))
            if s.gt_person_height_px and s.gt_person_height_px > 0:
                norm_person_errs.append(e / float(s.gt_person_height_px))

        if not px_errs:
            return {
                "samples_with_gt": total_with_gt,
                "localized_count": 0,
                "failure_rate": round(failed_total / max(1, total_with_gt), 4) if total_with_gt else None,
                "mean_px_error": None,
                "median_px_error": None,
                "p90_px_error": None,
                "p95_px_error": None,
                "mean_norm_img_height": None,
                "mean_norm_person_height": None,
                "occlusion_failure_rate": round(occluded_failed / max(1, occluded_gt), 4) if occluded_gt else None,
            }

        arr = np.asarray(px_errs, dtype=np.float64)
        return {
            "samples_with_gt": total_with_gt,
            "localized_count": len(px_errs),
            "failure_rate": round(failed_total / max(1, total_with_gt), 4),
            "mean_px_error": round(float(np.mean(arr)), 3),
            "median_px_error": round(float(np.median(arr)), 3),
            "p90_px_error": round(float(np.percentile(arr, 90)), 3),
            "p95_px_error": round(float(np.percentile(arr, 95)), 3),
            "max_px_error": round(float(np.max(arr)), 3),
            "mean_norm_img_height": round(float(np.mean(norm_img_errs)), 5) if norm_img_errs else None,
            "mean_norm_person_height": round(float(np.mean(norm_person_errs)), 5) if norm_person_errs else None,
            "occlusion_failure_rate": round(occluded_failed / max(1, occluded_gt), 4) if occluded_gt else None,
            "p95_target_10px_met": bool(float(np.percentile(arr, 95)) <= 10.0),
        }

    return {"head_top_localization": _calc(True), "foot_bottom_localization": _calc(False)}


def compute_keypoint_error(
    pred_kps: Dict[str, Tuple[float, float]],
    gt_kps: Dict[str, Tuple[float, float]],
    normalizer_px: Optional[float] = None,
) -> Dict[str, float]:
    """Compute mean pixel localization error and normalized mean error (NME) over shared keypoints."""
    shared = [k for k in gt_kps if k in pred_kps]
    if not shared:
        return {"num_shared": 0, "mean_error_px": 0.0, "max_error_px": 0.0, "nme": 0.0}
    errs = [
        float(math.hypot(pred_kps[k][0] - gt_kps[k][0], pred_kps[k][1] - gt_kps[k][1]))
        for k in shared
    ]
    mean_px = float(np.mean(errs))
    norm = normalizer_px
    if norm is None or norm <= 1e-3:
        ys = [gt_kps[k][1] for k in shared]
        norm = max(10.0, max(ys) - min(ys))
    return {
        "num_shared": len(shared),
        "mean_error_px": round(mean_px, 3),
        "median_error_px": round(float(np.median(errs)), 3),
        "max_error_px": round(float(np.max(errs)), 3),
        "nme": round(mean_px / norm, 5),
    }


def compare_local_vs_cloud_predictions(
    local_results: List[Dict[str, Any]],
    cloud_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Quantify numerical parity and latency speedup between Local GPU and Colab Cloud GPU."""
    cloud_map = {(r["image_id"], r["person_id"]): r for r in cloud_results}
    height_diffs: List[float] = []
    local_lats: List[float] = []
    cloud_lats: List[float] = []
    mode_matches = 0
    matched = 0

    for lr in local_results:
        key = (lr["image_id"], lr["person_id"])
        if key not in cloud_map:
            continue
        cr = cloud_map[key]
        matched += 1
        if lr.get("measurement_mode") == cr.get("measurement_mode"):
            mode_matches += 1
        lh, ch = lr.get("estimated_height_cm"), cr.get("estimated_height_cm")
        if lh is not None and ch is not None:
            height_diffs.append(abs(float(lh) - float(ch)))
        if lr.get("processing_time_ms"):
            local_lats.append(float(lr["processing_time_ms"]))
        if cr.get("processing_time_ms"):
            cloud_lats.append(float(cr["processing_time_ms"]))

    return {
        "matched_samples": matched,
        "mode_agreement_rate": round(mode_matches / max(1, matched), 4) if matched else 0.0,
        "height_diff_mae_cm": round(float(np.mean(height_diffs)), 4) if height_diffs else None,
        "height_diff_max_cm": round(float(np.max(height_diffs)), 4) if height_diffs else None,
        "local_mean_latency_ms": round(float(np.mean(local_lats)), 2) if local_lats else None,
        "cloud_mean_latency_ms": round(float(np.mean(cloud_lats)), 2) if cloud_lats else None,
        "cloud_speedup_ratio": (
            round(float(np.mean(local_lats)) / max(1e-3, float(np.mean(cloud_lats))), 3)
            if (local_lats and cloud_lats)
            else None
        ),
    }


class HeightEvaluationEngine:
    """Unified, audit-proof Phase 02 Evaluation Engine.

    Guarantees:
    - All metrics are recomputed from the exact same `samples` list.
    - Rejection rate and success measurement rate are ALWAYS reported alongside measured-sample error.
    - Good-condition subset is filtered ONLY by input condition (never dropping rejected samples!).
    - Duplicate (image_id, person_id) records and cross-split person_id leakage are audited automatically.
    - Real photos, synthetic photos, and 3D calibrated projections are ALWAYS separated in `by_data_domain`.
    """

    CHALLENGE_MAE_TARGET_CM = 3.0
    CHALLENGE_RMSE_TARGET_CM = 5.0

    @staticmethod
    def audit_sample_integrity(samples: List[EvaluationSample]) -> Dict[str, Any]:
        """Audit duplicates, person_id cross-split leakage, and missing ground-truth labels."""
        seen_pairs: Dict[Tuple[str, str], int] = {}
        duplicates: List[str] = []
        split_persons: Dict[str, set] = {"train": set(), "val": set(), "test": set()}

        for s in samples:
            key = (s.image_id, s.person_id)
            seen_pairs[key] = seen_pairs.get(key, 0) + 1
            if seen_pairs[key] == 2:
                duplicates.append(f"{s.image_id}/{s.person_id}")
            if s.split in split_persons:
                split_persons[s.split].add(s.person_id)

        leakage: Dict[str, List[str]] = {}
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            ov = sorted(split_persons[a].intersection(split_persons[b]))
            if ov:
                leakage[f"{a}_vs_{b}"] = ov

        return {
            "total_records": len(samples),
            "unique_image_person_pairs": len(seen_pairs),
            "duplicate_records": duplicates,
            "has_duplicates": len(duplicates) > 0,
            "cross_split_person_leakage": leakage,
            "has_person_leakage": len(leakage) > 0,
            "splits_present": sorted({s.split for s in samples}),
            "domains_present": sorted({s.data_domain for s in samples}),
        }

    @staticmethod
    def _compute_regression_stats(samples: List[EvaluationSample]) -> Dict[str, Any]:
        """Compute availability (success/rejection rates) AND measured-sample accuracy from identical input subset."""
        labeled_in_subset = [s for s in samples if s.actual_height_cm is not None]
        total_labeled = len(labeled_in_subset)
        measured = [
            s
            for s in labeled_in_subset
            if s.predicted_height_cm is not None and s.measurement_mode != "rejected"
        ]
        rejected = [
            s
            for s in labeled_in_subset
            if s.predicted_height_cm is None or s.measurement_mode == "rejected"
        ]
        n_meas = len(measured)
        n_rej = len(rejected)

        success_rate = round(n_meas / total_labeled, 4) if total_labeled > 0 else None
        rejection_rate = round(n_rej / total_labeled, 4) if total_labeled > 0 else None

        rej_reasons_breakdown: Dict[str, int] = {}
        for s in rejected:
            rkey = s.rejection_reason or "unspecified_rejection"
            rej_reasons_breakdown[rkey] = rej_reasons_breakdown.get(rkey, 0) + 1

        if n_meas == 0:
            return {
                "total_labeled_samples": total_labeled,
                "count": 0,
                "measured_count": 0,
                "rejected_with_gt_count": n_rej,
                "success_measurement_rate": success_rate,
                "rejection_rate": rejection_rate,
                "rejection_reasons": rej_reasons_breakdown,
                "mae_cm": None,
                "rmse_cm": None,
                "median_ae_cm": None,
                "p90_error_cm": None,
                "p95_error_cm": None,
                "max_error_cm": None,
                "mean_signed_bias_cm": None,
                "interval_coverage_rate": None,
                "mean_interval_width_cm": None,
                "median_interval_width_cm": None,
                "max_interval_width_cm": None,
                "anomalous_wide_interval_count": 0,
            }

        signed_errs = np.array(
            [float(s.predicted_height_cm) - float(s.actual_height_cm) for s in measured], dtype=np.float64
        )
        abs_errs = np.abs(signed_errs)

        in_interval: List[float] = []
        interval_widths: List[float] = []
        for s in measured:
            if s.prediction_interval_cm is not None:
                lo, hi = s.prediction_interval_cm
                in_interval.append(1.0 if lo <= float(s.actual_height_cm) <= hi else 0.0)
                interval_widths.append(float(hi - lo))

        return {
            "total_labeled_samples": total_labeled,
            "count": n_meas,
            "measured_count": n_meas,
            "rejected_with_gt_count": n_rej,
            "success_measurement_rate": success_rate,
            "rejection_rate": rejection_rate,
            "rejection_reasons": rej_reasons_breakdown,
            "mae_cm": round(float(np.mean(abs_errs)), 3),
            "rmse_cm": round(float(math.sqrt(float(np.mean(signed_errs ** 2)))), 3),
            "median_ae_cm": round(float(np.median(abs_errs)), 3),
            "p90_error_cm": round(float(np.percentile(abs_errs, 90)), 3),
            "p95_error_cm": round(float(np.percentile(abs_errs, 95)), 3),
            "max_error_cm": round(float(np.max(abs_errs)), 3),
            "mean_signed_bias_cm": round(float(np.mean(signed_errs)), 3),
            "interval_coverage_rate": round(float(np.mean(in_interval)), 4) if in_interval else None,
            "mean_interval_width_cm": round(float(np.mean(interval_widths)), 2) if interval_widths else None,
            "median_interval_width_cm": round(float(np.median(interval_widths)), 2) if interval_widths else None,
            "max_interval_width_cm": round(float(np.max(interval_widths)), 2) if interval_widths else None,
            "anomalous_wide_interval_count": int(sum(1 for w_cm in interval_widths if w_cm > 30.0)),
        }

    def evaluate(
        self,
        samples: List[EvaluationSample],
        seg_mask_pairs: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        detection_eval: Optional[Dict[str, Any]] = None,
        keypoint_eval: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        integrity = self.audit_sample_integrity(samples)
        labeled = [s for s in samples if s.actual_height_cm is not None]
        unlabeled = [s for s in samples if s.actual_height_cm is None]

        overall = self._compute_regression_stats(labeled)

        def _group_stats(attr: str) -> Dict[str, Any]:
            groups: Dict[str, List[EvaluationSample]] = {}
            for s in labeled:
                key = str(getattr(s, attr) or "none")
                groups.setdefault(key, []).append(s)
            return {k: self._compute_regression_stats(v) for k, v in sorted(groups.items())}

        # FIXED Phase 02 / 02.2 subset rule: filter strictly by INPUT condition AND domain isolation!
        # NEVER mix real_photo into synthetic_3d calibrated_good_condition_subset!
        synth_3d_samples = [s for s in labeled if s.data_domain == "calibrated_3d_pinhole_projection"]
        real_domain_samples = [s for s in samples if s.data_domain == "real_photo"]
        real_domain_labeled = [s for s in real_domain_samples if s.actual_height_cm is not None]
        real_mode_a = [s for s in real_domain_labeled if s.measurement_mode == "reference_calibrated"]
        real_mode_b = [s for s in real_domain_labeled if s.measurement_mode == "ai_visual_estimation"]

        # When evaluating mixed domains, compute calibrated_good_condition_subset on synthetic 3D domain
        # separately from real_photo so real_photo and synthetic MAE/RMSE are NEVER conflated.
        good_base = synth_3d_samples if synth_3d_samples else labeled
        good_subset = [
            s
            for s in good_base
            if s.is_calibrated_good_condition
            and s.body_pose == "standing_straight"
            and s.occlusion_level in ("none", "light")
        ]
        good_stats = self._compute_regression_stats(good_subset)
        mae_ok = good_stats["mae_cm"] is not None and good_stats["mae_cm"] <= self.CHALLENGE_MAE_TARGET_CM
        rmse_ok = good_stats["rmse_cm"] is not None and good_stats["rmse_cm"] <= self.CHALLENGE_RMSE_TARGET_CM

        seg_metrics: Optional[Dict[str, float]] = None
        if seg_mask_pairs:
            ious = [compute_mask_iou(p, g) for p, g in seg_mask_pairs]
            dices = [compute_mask_dice(p, g) for p, g in seg_mask_pairs]
            seg_metrics = {
                "samples": len(seg_mask_pairs),
                "mean_iou": round(float(np.mean(ious)), 4),
                "mean_dice": round(float(np.mean(dices)), 4),
            }

        hf_metrics = compute_head_foot_localization_metrics(samples)

        # Phase 02.1 / 02.2 6-Stratum Reporting Breakdown (Groups A-F strictly separated; ZERO synthetic+real mixing)
        strata_groups: Dict[str, List[EvaluationSample]] = {}
        for s in synth_3d_samples:
            if s.reporting_stratum and s.reporting_stratum != "unspecified":
                strata_groups.setdefault(s.reporting_stratum, []).append(s)

        phase02_1_strata: Dict[str, Any] = {
            k: {
                **self._compute_regression_stats(v),
                "head_foot_localization": compute_head_foot_localization_metrics(v),
            }
            for k, v in sorted(strata_groups.items())
        }
        phase02_1_strata["E_synthetic_3d_pinhole_domain"] = {
            **self._compute_regression_stats(synth_3d_samples),
            "head_foot_localization": compute_head_foot_localization_metrics(synth_3d_samples),
            "data_domain": "calibrated_3d_pinhole_projection",
        }
        phase02_1_strata["F_real_photo_domain"] = {
            **self._compute_regression_stats(real_domain_labeled),
            "data_domain": "real_photo",
            "total_input_samples": len(real_domain_samples),
            "labeled_samples": len(real_domain_labeled),
            "excluded_unlabeled_samples": len(real_domain_samples) - len(real_domain_labeled),
            "mode_a_calibrated_metrics": self._compute_regression_stats(real_mode_a),
            "mode_b_ai_visual_estimation_metrics": self._compute_regression_stats(real_mode_b),
            "head_foot_localization": compute_head_foot_localization_metrics(real_domain_labeled),
            "policy_note": (
                "独立 real_photo 真实摄影分层：严禁与合成 3D 针孔投影数据混合计算 MAE/RMSE；"
                "无真实身高标签的实拍照片严格排除出误差指标；Mode A（物理标定）与 Mode B（无参照物 AI 视觉估算）独立分列。"
            ),
        }

        distinct_labeled_domains = sorted({s.data_domain for s in labeled})
        return {
            "integrity_audit": integrity,
            "domain_isolation_audit": {
                "strict_domain_isolation_enforced": True,
                "synthetic_and_real_mixed_in_domain_strata": False,
                "labeled_domains_present": distinct_labeled_domains,
                "synthetic_3d_labeled_count": len(synth_3d_samples),
                "real_photo_labeled_count": len(real_domain_labeled),
                "real_photo_unlabeled_excluded_count": len(real_domain_samples) - len(real_domain_labeled),
            },
            "total_input_samples": len(samples),
            "labeled_samples_evaluated": len(labeled),
            "excluded_unlabeled_samples": len(unlabeled),
            "unlabeled_exclusion_policy": "严格遵守评测规范：无真实身高标签的图像不计入身高误差准确率指标。",
            "overall_height_metrics": (
                self._compute_regression_stats(synth_3d_samples)
                if (synth_3d_samples and real_domain_labeled)
                else overall
            ),
            "overall_height_metrics_scope": (
                "calibrated_3d_pinhole_projection_only (strictly isolated from real_photo)"
                if (synth_3d_samples and real_domain_labeled)
                else (distinct_labeled_domains[0] if len(distinct_labeled_domains) == 1 else "all_labeled")
            ),
            "real_photo_domain_summary": phase02_1_strata["F_real_photo_domain"],
            "calibrated_good_condition_subset": good_stats,
            "phase01_challenge_target_check": {
                "mae_target_cm": self.CHALLENGE_MAE_TARGET_CM,
                "rmse_target_cm": self.CHALLENGE_RMSE_TARGET_CM,
                "total_subset_samples": good_stats["total_labeled_samples"],
                "subset_count": good_stats["count"],
                "subset_rejected_count": good_stats["rejected_with_gt_count"],
                "subset_success_rate": good_stats["success_measurement_rate"],
                "empirical_mae_cm": good_stats["mae_cm"],
                "empirical_rmse_cm": good_stats["rmse_cm"],
                "mae_target_met": bool(mae_ok),
                "rmse_target_met": bool(rmse_ok),
                "all_targets_met": bool(mae_ok and rmse_ok),
            },
            "phase02_1_reporting_strata": phase02_1_strata,
            "by_sample_group": _group_stats("sample_group"),
            "by_data_domain": _group_stats("data_domain"),
            "by_split": _group_stats("split"),
            "by_condition": _group_stats("measurement_condition"),
            "by_measurement_mode": _group_stats("measurement_mode"),
            "by_occlusion_level": _group_stats("occlusion_level"),
            "by_reference_object": _group_stats("reference_object"),
            "head_foot_localization_metrics": hf_metrics,
            "detection_metrics": detection_eval,
            "keypoint_metrics": keypoint_eval,
            "segmentation_metrics": seg_metrics,
        }

    def export_audit_bundle(
        self,
        samples: List[EvaluationSample],
        output_dir: str | Path,
        prefix: str = "phase02_eval",
        **eval_kwargs: Any,
    ) -> Dict[str, Path]:
        """Export raw per-sample CSV, raw per-sample JSON, and recomputed summary JSON together."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        rows = [s.to_flat_dict() for s in samples]
        summary = self.evaluate(samples, **eval_kwargs)

        csv_path = out / f"{prefix}_per_sample.csv"
        if rows:
            with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        else:
            csv_path.write_text("", encoding="utf-8")

        raw_json_path = out / f"{prefix}_per_sample.json"
        raw_json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

        summary_json_path = out / f"{prefix}_summary.json"
        summary_json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "per_sample_csv": csv_path,
            "per_sample_json": raw_json_path,
            "summary_json": summary_json_path,
        }


def evaluate_wholebody_landmark_localization(
    records: List[Dict[str, Any]],
    image_resolution: Optional[Tuple[int, int]] = None,
    protocol_note: str = "Euclidean 2D pixel distance vs GT; P95 target <= 10px at noted resolution",
    false_landmark_thresh_px: float = 25.0,
) -> Dict[str, Any]:
    """Phase 03 Section 8 landmark localization evaluator (Head Top, Heel, Toe, Occlusion & False Landmarks)."""
    def _euclid_errs(pred_key: str, gt_key: str) -> List[float]:
        errs: List[float] = []
        for r in records:
            p = r.get(pred_key)
            g = r.get(gt_key)
            if p is not None and g is not None:
                errs.append(float(math.hypot(float(p[0]) - float(g[0]), float(p[1]) - float(g[1]))))
        return errs

    def _summarize(errs: List[float]) -> Dict[str, Any]:
        if not errs:
            return {"count": 0, "mae_px": None, "median_px": None, "p90_px": None, "p95_px": None, "target_p95_le_10px_met": None}
        arr = np.asarray(errs, dtype=np.float64)
        p95 = float(np.percentile(arr, 95))
        return {
            "count": int(len(arr)),
            "mae_px": round(float(np.mean(arr)), 3),
            "median_px": round(float(np.median(arr)), 3),
            "p90_px": round(float(np.percentile(arr, 90)), 3),
            "p95_px": round(p95, 3),
            "target_p95_le_10px_met": bool(p95 <= 10.0),
        }

    head_errs = _euclid_errs("pred_head_xy", "gt_head_xy")
    foot_errs = _euclid_errs("pred_foot_xy", "gt_foot_xy")
    heel_errs = _euclid_errs("pred_heel_xy", "gt_heel_xy")
    toe_errs = _euclid_errs("pred_toe_xy", "gt_toe_xy")

    # Occlusion Detection Rate: among records with gt_occluded=True, how many were flagged pred_occluded=True
    gt_occ = [r for r in records if r.get("gt_occluded") is True]
    occ_tp = sum(1 for r in gt_occ if r.get("pred_occluded") is True)
    occ_det_rate = round(occ_tp / len(gt_occ), 4) if gt_occ else None

    # False Landmark Rate: landmarks predicted on occluded targets OR exceeding false_landmark_thresh_px
    all_checked = head_errs + foot_errs + heel_errs + toe_errs
    false_from_dist = sum(1 for e in all_checked if e > false_landmark_thresh_px)
    false_on_occluded = sum(
        1 for r in records
        if r.get("gt_landmark_absent") is True and r.get("pred_landmark_emitted") is True
    )
    total_lm_checks = len(all_checked) + sum(1 for r in records if r.get("gt_landmark_absent") is True)
    false_lm_rate = round((false_from_dist + false_on_occluded) / total_lm_checks, 4) if total_lm_checks > 0 else 0.0

    return {
        "image_resolution": list(image_resolution) if image_resolution else None,
        "protocol_note": protocol_note,
        "head_top": _summarize(head_errs),
        "foot_bottom": _summarize(foot_errs),
        "heel": _summarize(heel_errs),
        "toe": _summarize(toe_errs),
        "occlusion_detection_rate": occ_det_rate,
        "gt_occluded_count": len(gt_occ),
        "false_landmark_rate": false_lm_rate,
        "false_landmark_threshold_px": false_landmark_thresh_px,
    }


def evaluate_rejection_safety(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Phase 03 Section 8 rejection safety metrics (Correct Rejection Rate, False Pass Rate, Reason Distribution).

    Each record expects:
      - `should_reject`: bool (ground-truth whether sample is physically unmeasurable / must be rejected)
      - `was_rejected`: bool (whether pipeline rejected it)
      - `rejection_reason`: Optional[str]
      - `condition`: str
    """
    must_reject = [r for r in records if bool(r.get("should_reject"))]
    valid_meas = [r for r in records if not bool(r.get("should_reject"))]

    tp_rej = sum(1 for r in must_reject if bool(r.get("was_rejected")))
    false_pass = sum(1 for r in must_reject if not bool(r.get("was_rejected")))
    false_rej = sum(1 for r in valid_meas if bool(r.get("was_rejected")))

    reason_dist: Dict[str, int] = {}
    by_cond: Dict[str, Dict[str, int]] = {}
    for r in records:
        cond = str(r.get("condition") or "unspecified")
        c = by_cond.setdefault(cond, {"total": 0, "should_reject": 0, "was_rejected": 0, "false_pass": 0})
        c["total"] += 1
        if r.get("should_reject"):
            c["should_reject"] += 1
            if not r.get("was_rejected"):
                c["false_pass"] += 1
        if r.get("was_rejected"):
            c["was_rejected"] += 1
            rk = str(r.get("rejection_reason") or "unspecified_rejection")
            reason_dist[rk] = reason_dist.get(rk, 0) + 1

    return {
        "total_samples": len(records),
        "must_reject_count": len(must_reject),
        "valid_measurable_count": len(valid_meas),
        "correct_rejection_count": tp_rej,
        "correct_rejection_rate": round(tp_rej / len(must_reject), 4) if must_reject else None,
        "false_pass_count": false_pass,
        "false_pass_rate": round(false_pass / len(must_reject), 4) if must_reject else None,
        "false_rejection_on_valid_count": false_rej,
        "false_rejection_on_valid_rate": round(false_rej / len(valid_meas), 4) if valid_meas else None,
        "rejection_reason_distribution": reason_dist,
        "by_condition": by_cond,
    }


def evaluate_five_domain_suite(
    synthetic_3d: Optional[List[EvaluationSample]] = None,
    real_photo_mode_a: Optional[List[EvaluationSample]] = None,
    real_photo_mode_b: Optional[List[EvaluationSample]] = None,
    multiview_3d: Optional[List[EvaluationSample]] = None,
    complex_pose_occlusion: Optional[List[EvaluationSample]] = None,
) -> Dict[str, Any]:
    """Phase 03 Section 8 strict 5-domain isolated evaluation report.

    NEVER mixes cross-domain MAE across synthetic, real Mode A, real Mode B, multiview, and occlusion domains!
    """
    ev = HeightEvaluationEngine()

    def _eval_domain(name: str, items: Optional[List[EvaluationSample]]) -> Dict[str, Any]:
        if not items:
            return {"domain": name, "status": "no_samples_available", "count": 0, "mae_cm": None, "rmse_cm": None}
        labeled = [s for s in items if s.actual_height_cm is not None]
        return {
            "domain": name,
            "status": "evaluated" if labeled else "unlabeled_qualitative_only",
            "total_input_samples": len(items),
            "unlabeled_excluded": len(items) - len(labeled),
            **ev._compute_regression_stats(labeled),
            "head_foot_localization": compute_head_foot_localization_metrics(items),
        }

    return {
        "policy": "STRICT_FIVE_DOMAIN_ISOLATION_NO_CROSS_DOMAIN_COMBINED_MAE",
        "cross_domain_combined_mae_cm": None,
        "domains": {
            "1_synthetic_3d": _eval_domain("synthetic_3d", synthetic_3d),
            "2_real_photo_mode_a": _eval_domain("real_photo_mode_a", real_photo_mode_a),
            "3_real_photo_mode_b": _eval_domain("real_photo_mode_b", real_photo_mode_b),
            "4_multiview_3d": _eval_domain("multiview_3d", multiview_3d),
            "5_complex_pose_occlusion": _eval_domain("complex_pose_occlusion", complex_pose_occlusion),
        },
    }
