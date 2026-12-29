"""Phase 04 MeasurementReliabilityEngine — Statistically Calibrated 8-Factor Reliability & Rejection Engine.

Implements Section 7 requirements:
- Computes all 8 explicit sub-reliability scores (each in [0, 1]):
  1. geometry_reliability
  2. head_top_reliability
  3. foot_bottom_reliability
  4. posture_reliability
  5. depth_reliability
  6. calibration_reliability
  7. model_consistency_reliability
  8. uncertainty_interval_reliability
- Emits the exact Phase 04 5-tier classification:
  `HIGH_CONFIDENCE` | `MEDIUM_CONFIDENCE` | `LOW_CONFIDENCE` | `UNRELIABLE` | `REJECTED`
- STRICT SCIENTIFIC RULE: Model confidence NEVER equals real measurement accuracy!
  Uses independent validation-set empirical calibration (`fit_empirical_calibration`) via
  Pool-Adjacent-Violators (PAVA) isotonic monotonic regression to map reliability scores onto
  statistically grounded expected absolute error (cm) and empirical P(|err| <= 3cm / <= 5cm).
- Prioritizes safe rejection over outputting pseudo-precise numbers whenever fatal physical,
  occlusion, scale, or depth-contradiction defects are detected.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from heightvision_core.schemas import (
    CameraGeometryResult,
    DepthAnalysisResult,
    FusionTrace,
    HeadFootLocalization,
    PoseAnalysisResult,
    ReferenceObjectResult,
    SegmentationResult,
)


VALID_RELIABILITY_TIERS = (
    "HIGH_CONFIDENCE",
    "MEDIUM_CONFIDENCE",
    "LOW_CONFIDENCE",
    "UNRELIABLE",
    "REJECTED",
)


@dataclass
class ReliabilityAssessment:
    tier: str  # HIGH_CONFIDENCE | MEDIUM_CONFIDENCE | LOW_CONFIDENCE | UNRELIABLE | REJECTED
    tier_zh: str
    overall_reliability: float
    raw_model_confidence: Optional[float]
    sub_scores: Dict[str, float]
    uncertainty_interval_cm: Optional[Tuple[float, float]] = None
    interval_width_cm: Optional[float] = None
    calibrated_expected_abs_error_cm: Optional[float] = None
    calibrated_prob_within_3cm: Optional[float] = None
    calibrated_prob_within_5cm: Optional[float] = None
    calibration_source: str = "uncalibrated_prior_only"
    should_reject: bool = False
    rejection_reasons: List[str] = field(default_factory=list)
    degradation_factors: List[str] = field(default_factory=list)
    scientific_disclaimer: str = (
        "模型检测/姿态置信度不等同于真实身高测量准确率；本评级结合几何约束、遮挡状态、不确定度与独立验证集误差统计得出。"
    )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["overall_reliability"] = round(float(self.overall_reliability), 4)
        if self.raw_model_confidence is not None:
            d["raw_model_confidence"] = round(float(self.raw_model_confidence), 4)
        d["sub_scores"] = {k: round(float(v), 4) for k, v in self.sub_scores.items()}
        if self.uncertainty_interval_cm is not None:
            d["uncertainty_interval_cm"] = [
                round(float(self.uncertainty_interval_cm[0]), 2),
                round(float(self.uncertainty_interval_cm[1]), 2),
            ]
        return d


def _pava_non_increasing(y_vals: np.ndarray) -> np.ndarray:
    """Pool-Adjacent-Violators Algorithm enforcing y[0] >= y[1] >= ... >= y[n-1]."""
    if len(y_vals) == 0:
        return y_vals
    # Negate to solve non-decreasing PAVA cleanly, then negate back
    z = -np.asarray(y_vals, dtype=np.float64)
    blocks: List[List[float]] = []  # [sum, count]
    for val in z:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]
    out = np.empty(len(z), dtype=np.float64)
    idx = 0
    for s, c in blocks:
        cnt = int(c)
        out[idx : idx + cnt] = -(s / c)
        idx += cnt
    return out


class MeasurementReliabilityEngine:
    """Phase 04 8-factor reliability & empirical error-calibration engine."""

    WEIGHTS: Dict[str, float] = {
        "geometry_reliability": 0.16,
        "head_top_reliability": 0.14,
        "foot_bottom_reliability": 0.14,
        "posture_reliability": 0.10,
        "depth_reliability": 0.14,
        "calibration_reliability": 0.14,
        "model_consistency_reliability": 0.09,
        "uncertainty_interval_reliability": 0.09,
    }

    def __init__(self) -> None:
        self._cal_x: Optional[np.ndarray] = None
        self._cal_exp_err: Optional[np.ndarray] = None
        self._cal_p3: Optional[np.ndarray] = None
        self._cal_p5: Optional[np.ndarray] = None
        self._cal_meta: Dict[str, Any] = {"calibrated": False, "n_val": 0}

    def fit_empirical_calibration(
        self,
        val_reliability_scores: List[float],
        val_abs_errors_cm: List[float],
        source_label: str = "independent_validation_set",
    ) -> Dict[str, Any]:
        """Fit monotonic statistical relationship between reliability score and real measurement error.

        MUST ONLY be called on an independent validation set (NEVER the evaluation test set!).
        """
        if len(val_reliability_scores) < 3 or len(val_reliability_scores) != len(val_abs_errors_cm):
            self._cal_meta = {"calibrated": False, "n_val": len(val_reliability_scores), "reason": "insufficient_val_samples"}
            return dict(self._cal_meta)

        x = np.asarray(val_reliability_scores, dtype=np.float64)
        e = np.asarray(val_abs_errors_cm, dtype=np.float64)
        order = np.argsort(x)
        x_s, e_s = x[order], e[order]

        # Higher reliability -> lower or equal expected abs error; higher or equal P(|err|<=3/5cm)
        exp_err_iso = _pava_non_increasing(e_s)
        within_3 = (e_s <= 3.0).astype(np.float64)
        within_5 = (e_s <= 5.0).astype(np.float64)
        p3_iso = -_pava_non_increasing(-within_3)  # non-decreasing
        p5_iso = -_pava_non_increasing(-within_5)  # non-decreasing

        self._cal_x = x_s
        self._cal_exp_err = np.clip(exp_err_iso, 0.2, 50.0)
        self._cal_p3 = np.clip(p3_iso, 0.0, 1.0)
        self._cal_p5 = np.clip(p5_iso, 0.0, 1.0)

        # Compute Spearman rank correlation (negative means higher reliability -> smaller error!)
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        re = np.argsort(np.argsort(e)).astype(np.float64)
        std_prod = float(np.std(rx) * np.std(re))
        spearman = float(np.mean((rx - rx.mean()) * (re - re.mean())) / std_prod) if std_prod > 1e-9 else 0.0

        self._cal_meta = {
            "calibrated": True,
            "source_label": source_label,
            "n_val": int(len(x)),
            "spearman_reliability_vs_abs_error": round(spearman, 4),
            "val_mae_cm": round(float(np.mean(e)), 3),
            "val_within_3cm_rate": round(float(np.mean(within_3)), 4),
            "val_within_5cm_rate": round(float(np.mean(within_5)), 4),
        }
        return dict(self._cal_meta)

    def lookup_calibrated_stats(self, reliability_score: float) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        if self._cal_x is None or self._cal_exp_err is None or self._cal_p3 is None or self._cal_p5 is None:
            return None, None, None
        s = float(np.clip(reliability_score, 0.0, 1.0))
        exp_e = float(np.interp(s, self._cal_x, self._cal_exp_err))
        p3 = float(np.interp(s, self._cal_x, self._cal_p3))
        p5 = float(np.interp(s, self._cal_x, self._cal_p5))
        return round(exp_e, 2), round(p3, 4), round(p5, 4)

    def evaluate(
        self,
        measurement_mode: str,
        seg: Optional[SegmentationResult] = None,
        pose: Optional[PoseAnalysisResult] = None,
        head_foot: Optional[HeadFootLocalization] = None,
        reference: Optional[ReferenceObjectResult] = None,
        geometry: Optional[CameraGeometryResult] = None,
        depth: Optional[DepthAnalysisResult] = None,
        fusion: Optional[FusionTrace] = None,
        prediction_interval_cm: Optional[Tuple[float, float]] = None,
        raw_model_confidence: Optional[float] = None,
        multiview_reproj_px: Optional[float] = None,
        multiview_scale_verified: bool = True,
        floor_slope_deg: float = 0.0,
    ) -> ReliabilityAssessment:
        rejection_reasons: List[str] = []
        degradation_factors: List[str] = []

        # 1. Geometry reliability
        if measurement_mode == "multiview_geometry":
            if not multiview_scale_verified:
                geom_rel = 0.0
                rejection_reasons.append("missing_absolute_metric_scale")
            else:
                reproj = float(multiview_reproj_px or 0.0)
                geom_rel = float(np.clip(0.96 - 0.06 * reproj, 0.15, 0.97))
        elif geometry is not None:
            geom_rel = float(0.55 * geometry.perspective_quality_score + 0.45 * geometry.calibration_quality_score)
            if geometry.ground_plane_uncertain:
                geom_rel *= 0.72
                degradation_factors.append("地平面几何不确定性偏高")
            if abs(floor_slope_deg) > 2.5:
                geom_rel *= 0.45
                degradation_factors.append(f"地面坡度 {abs(floor_slope_deg):.1f}° 破坏平面约束")
            if geometry.perspective_distortion_level in ("high", "severe"):
                geom_rel *= 0.65
                degradation_factors.append(f"透视畸变等级偏高 ({geometry.perspective_distortion_level})")
        else:
            geom_rel = 0.25
            degradation_factors.append("缺少相机几何分析结果")

        # 2. Head top reliability
        if measurement_mode == "multiview_geometry" and head_foot is None:
            head_rel = float(np.clip(0.95 - 0.05 * float(multiview_reproj_px or 0.0), 0.20, 0.96)) if multiview_scale_verified else 0.0
        elif head_foot is not None and head_foot.head_top_xy is not None:
            head_rel = float(head_foot.head_quality_score)
            if head_foot.head_occluded:
                head_rel = min(head_rel, 0.30)
                degradation_factors.append("头部存在遮挡，颅顶定位可信度低")
            if seg and seg.touches_top_border:
                head_rel = 0.05
                rejection_reasons.append("head_cropped_at_top_border")
        else:
            head_rel = 0.0
            rejection_reasons.append("head_top_localization_failed")

        # 3. Foot bottom reliability
        if measurement_mode == "multiview_geometry" and head_foot is None:
            foot_rel = float(np.clip(0.95 - 0.05 * float(multiview_reproj_px or 0.0), 0.20, 0.96)) if multiview_scale_verified else 0.0
        elif head_foot is not None and head_foot.foot_bottom_xy is not None:
            foot_rel = float(head_foot.foot_quality_score)
            if getattr(head_foot, "below_knee_occluded", False) or head_foot.foot_state == "below_knee_occluded":
                foot_rel = min(foot_rel, 0.18)
                rejection_reasons.append("below_knee_occlusion_ground_contact_invisible")
            elif not head_foot.ground_contact_verifiable:
                foot_rel = min(foot_rel, 0.32)
                degradation_factors.append(f"地面接触点无法可靠验证 ({head_foot.foot_state})")
            if seg and seg.touches_bottom_border:
                foot_rel = 0.05
                rejection_reasons.append("feet_cropped_at_bottom_border")
            if getattr(head_foot, "dual_foot_depth_mismatch", False):
                foot_rel *= 0.80
                degradation_factors.append("左右脚深度不一致")
        else:
            foot_rel = 0.0
            rejection_reasons.append("foot_bottom_localization_failed")

        # 4. Posture reliability
        if pose is not None:
            posture_rel = float(np.clip(1.0 - pose.occlusion_ratio, 0.0, 1.0))
            if pose.posture in ("sitting", "crouching"):
                posture_rel = 0.05
                rejection_reasons.append(f"non_standing_posture({pose.posture})")
            elif not pose.is_suitable_for_standing_height:
                posture_rel *= 0.45
                degradation_factors.append(f"非标准直立姿态 ({pose.posture})")
        else:
            posture_rel = 0.35

        # 5. Depth reliability
        if measurement_mode == "multiview_geometry":
            depth_rel = 0.92 if multiview_scale_verified else 0.0
        elif depth is not None:
            if depth.floating_feet_suspected or depth.cross_validation_status == "severe_conflict":
                depth_rel = 0.05
                rejection_reasons.append("floating_feet_or_depth_cross_validation_severe_conflict")
            elif depth.cross_validation_status == "moderate_conflict":
                depth_rel = 0.38
                degradation_factors.append("PnP/单目深度/Criminisi 存在中度冲突")
            elif depth.same_depth_plane is True:
                depth_rel = 0.92
            elif depth.is_metric_depth:
                depth_rel = 0.78
            elif depth.depth_discrepancy_ratio > 0.15:
                depth_rel = float(np.clip(0.55 - depth.depth_discrepancy_ratio, 0.15, 0.55))
                degradation_factors.append(f"人物与参照物深度差 {depth.depth_discrepancy_ratio*100:.1f}%")
            else:
                depth_rel = 0.65
        else:
            depth_rel = 0.30 if measurement_mode == "ai_visual_estimation" else 0.50

        # 6. Calibration reliability
        if measurement_mode == "multiview_geometry":
            calib_rel = 0.92 if multiview_scale_verified else 0.0
        elif measurement_mode == "reference_calibrated" and reference is not None:
            size_f = float(np.clip(reference.size_reliability, 0.0, 1.0))
            det_f = float(np.clip(reference.detection_confidence, 0.0, 1.0))
            intr_f = 1.0 if (geometry and geometry.has_real_intrinsics) else 0.72
            calib_rel = float(np.clip(size_f * det_f * intr_f, 0.0, 1.0))
            if not reference.scale_confirmed:
                calib_rel = min(calib_rel, 0.25)
                degradation_factors.append("参照物物理尺寸未经确认")
        elif measurement_mode == "ai_visual_estimation":
            calib_rel = 0.12
            degradation_factors.append("Mode B 无物理标定参照物，强依赖人群统计先验")
        else:
            calib_rel = 0.0

        # 7. Multi-model consistency reliability
        if fusion is not None:
            cons_rel = float(np.clip(fusion.agreement_score, 0.0, 1.0))
            if fusion.conflict_detected:
                cons_rel *= 0.75
                degradation_factors.append("多模型几何/视觉预测存在分歧")
        else:
            cons_rel = 0.70 if measurement_mode == "multiview_geometry" else 0.50

        # 8. Uncertainty interval reliability (narrow calibrated intervals score higher; huge uncalibrated intervals score low!)
        interval_width = None
        if prediction_interval_cm is not None:
            interval_width = float(max(0.0, prediction_interval_cm[1] - prediction_interval_cm[0]))
            # Width <= 10cm -> ~0.95, width 20cm -> ~0.68, width >= 40cm -> ~0.22
            iv_rel = float(np.clip(1.0 - max(0.0, interval_width - 8.0) / 42.0, 0.15, 0.96))
            if interval_width > 28.0:
                degradation_factors.append(f"95% 预测区间过宽 ({interval_width:.1f} cm)，不适合精确测量")
        else:
            iv_rel = 0.0 if measurement_mode == "rejected" else 0.35

        sub_scores = {
            "geometry_reliability": float(np.clip(geom_rel, 0.0, 1.0)),
            "head_top_reliability": float(np.clip(head_rel, 0.0, 1.0)),
            "foot_bottom_reliability": float(np.clip(foot_rel, 0.0, 1.0)),
            "posture_reliability": float(np.clip(posture_rel, 0.0, 1.0)),
            "depth_reliability": float(np.clip(depth_rel, 0.0, 1.0)),
            "calibration_reliability": float(np.clip(calib_rel, 0.0, 1.0)),
            "model_consistency_reliability": float(np.clip(cons_rel, 0.0, 1.0)),
            "uncertainty_interval_reliability": float(np.clip(iv_rel, 0.0, 1.0)),
        }

        overall = float(sum(sub_scores[k] * w for k, w in self.WEIGHTS.items()))

        # Hard scientific priority caps & rejection priority
        should_reject = (measurement_mode == "rejected") or (len(rejection_reasons) > 0)
        if should_reject:
            overall = min(overall, 0.22)
        elif measurement_mode == "ai_visual_estimation":
            # Mode B can NEVER be HIGH_CONFIDENCE or MEDIUM_CONFIDENCE!
            overall = min(overall, 0.48)
        elif abs(floor_slope_deg) > 2.5 or (head_foot is not None and not head_foot.ground_contact_verifiable):
            overall = min(overall, 0.42)

        overall = float(np.clip(overall, 0.0, 1.0))

        if should_reject:
            tier, tier_zh = "REJECTED", "已拒绝测量"
        elif overall >= 0.78:
            tier, tier_zh = "HIGH_CONFIDENCE", "高可信度"
        elif overall >= 0.56:
            tier, tier_zh = "MEDIUM_CONFIDENCE", "中可信度"
        elif overall >= 0.35:
            tier, tier_zh = "LOW_CONFIDENCE", "低可信度（仅供参考）"
        else:
            tier, tier_zh = "UNRELIABLE", "不可靠（不应提供可信身高）"

        exp_err, p3, p5 = self.lookup_calibrated_stats(overall)
        cal_src = str(self._cal_meta.get("source_label", "uncalibrated_prior_only")) if self._cal_meta.get("calibrated") else "uncalibrated_prior_only"

        return ReliabilityAssessment(
            tier=tier,
            tier_zh=tier_zh,
            overall_reliability=overall,
            raw_model_confidence=raw_model_confidence,
            sub_scores=sub_scores,
            uncertainty_interval_cm=prediction_interval_cm,
            interval_width_cm=round(interval_width, 2) if interval_width is not None else None,
            calibrated_expected_abs_error_cm=exp_err,
            calibrated_prob_within_3cm=p3,
            calibrated_prob_within_5cm=p5,
            calibration_source=cal_src,
            should_reject=should_reject,
            rejection_reasons=list(dict.fromkeys(rejection_reasons)),
            degradation_factors=list(dict.fromkeys(degradation_factors)),
        )
