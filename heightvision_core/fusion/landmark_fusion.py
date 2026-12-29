"""Phase 03 PrecisionLandmarkFusionEngine (RTMPose + ViTPose + SAM2 Contour Fusion).

Implements Section 3.4 requirements:
- Retains every model's raw keypoints & confidences in an auditable trace.
- Computes cross-model geometric consistency normalized by person height.
- Detects and rejects anomalous/outlier coordinates — NEVER blindly averages conflicting models!
- Validates WholeBody-only foot/face landmarks against fused body skeleton & SAM2 contour.
- Supports explicit user model selection, automatic routing, CUDA/CPU fallback, and
  VRAM-budget-aware graceful degradation (protecting 8 GB local GPUs against RTMPose's
  ~2.44 GB CUDA EP allocation when headroom is low).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from heightvision_core.pose.pose_estimator import (
    COCO17_NAMES,
    WHOLEBODY_FACE_INDICES,
    WHOLEBODY_FOOT_INDICES,
    analyze_posture_and_occlusion,
)
from heightvision_core.schemas import BBox, Keypoint2D, PoseAnalysisResult


# Relative trust priors by anatomical domain (never overrides outlier rejection)
MODEL_LANDMARK_PRIORITY: Dict[str, Dict[str, float]] = {
    "rtmpose_m": {"body": 1.00, "foot": 1.15, "face": 1.10},
    "rtmpose_body": {"body": 0.96, "foot": 0.80, "face": 0.80},
    "vitpose_base": {"body": 1.05, "foot": 0.80, "face": 0.80},
    "yolo11m_pose": {"body": 0.85, "foot": 0.70, "face": 0.70},
    "yolo11n_pose": {"body": 0.78, "foot": 0.65, "face": 0.65},
    "silhouette_prior_fallback": {"body": 0.25, "foot": 0.20, "face": 0.20},
}

# Estimated incremental VRAM requirements in MB (Phase 02.2 measured on Tesla T4 / RTX 4060)
POSE_MODEL_VRAM_MB: Dict[str, float] = {
    "rtmpose_m": 2500.0,
    "rtmpose_body": 1900.0,
    "vitpose_base": 450.0,
    "yolo11m_pose": 360.0,
    "yolo11n_pose": 240.0,
    "silhouette_prior_fallback": 0.0,
}


@dataclass
class LandmarkFusionReport:
    fused_pose: PoseAnalysisResult
    models_participating: List[str] = field(default_factory=list)
    raw_model_outputs: Dict[str, Dict[str, Dict[str, Any]]] = field(default_factory=dict)
    consistency_score: float = 1.0
    per_landmark_spread_px: Dict[str, float] = field(default_factory=dict)
    outliers_rejected: List[Dict[str, Any]] = field(default_factory=list)
    conflicts_resolved: List[Dict[str, Any]] = field(default_factory=list)
    mask_contour_checked: bool = False
    degradation_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "models_participating": list(self.models_participating),
            "consistency_score": round(float(self.consistency_score), 4),
            "per_landmark_spread_px": {k: round(float(v), 2) for k, v in self.per_landmark_spread_px.items()},
            "outliers_rejected_count": len(self.outliers_rejected),
            "outliers_rejected": list(self.outliers_rejected),
            "conflicts_resolved_count": len(self.conflicts_resolved),
            "conflicts_resolved": list(self.conflicts_resolved),
            "mask_contour_checked": bool(self.mask_contour_checked),
            "degradation_notes": list(self.degradation_notes),
            "raw_model_outputs": self.raw_model_outputs,
        }


class PrecisionLandmarkFusionEngine:
    """Audit-grade multi-model pose & contour landmark fusion engine."""

    def __init__(
        self,
        outlier_norm_thresh: float = 0.060,
        min_kp_conf: float = 0.25,
        rtmpose_vram_margin_mb: float = 512.0,
    ) -> None:
        self.outlier_norm_thresh = outlier_norm_thresh
        self.min_kp_conf = min_kp_conf
        self.rtmpose_vram_margin_mb = rtmpose_vram_margin_mb

    def select_models_for_budget(
        self,
        requested_models: Optional[List[str]] = None,
        available_vram_mb: Optional[float] = None,
        cuda_available: bool = True,
        ort_cuda_ep_available: bool = False,
        allow_cpu_fallback: bool = True,
    ) -> Dict[str, Any]:
        """Select pose models and devices respecting VRAM headroom and CUDA EP availability.

        Prevents RTMPose CUDA (~2.44 GB VRAM increment) from unconditionally OOMing 8 GB local GPUs.
        """
        models = list(requested_models) if requested_models else ["vitpose_base", "rtmpose_m"]
        plan: List[Dict[str, Any]] = []
        notes: List[str] = []
        remaining_vram = float(available_vram_mb) if available_vram_mb is not None else (8192.0 if cuda_available else 0.0)

        for m in models:
            req_vram = POSE_MODEL_VRAM_MB.get(m, 500.0)
            is_rtm = m in ("rtmpose_m", "rtmpose_body")
            if not cuda_available:
                if allow_cpu_fallback:
                    plan.append({"model": m, "device": "cpu", "provider": "CPUExecutionProvider" if is_rtm else "PyTorch-CPU"})
                    notes.append(f"{m}: CUDA unavailable -> CPU fallback.")
                continue

            if is_rtm and not ort_cuda_ep_available:
                if allow_cpu_fallback:
                    plan.append({"model": m, "device": "cpu", "provider": "CPUExecutionProvider"})
                    notes.append(f"{m}: onnxruntime lacks CUDAExecutionProvider -> CPU fallback (never mislabeled CUDA).")
                continue

            if remaining_vram >= (req_vram + self.rtmpose_vram_margin_mb):
                plan.append({
                    "model": m,
                    "device": "cuda",
                    "provider": "CUDAExecutionProvider" if is_rtm else "PyTorch-CUDA",
                })
                remaining_vram -= req_vram
            else:
                if is_rtm:
                    notes.append(
                        f"{m}: remaining VRAM {remaining_vram:.0f} MB < required {req_vram + self.rtmpose_vram_margin_mb:.0f} MB "
                        "-> degraded off GPU to avoid OOM."
                    )
                    if allow_cpu_fallback:
                        plan.append({"model": m, "device": "cpu", "provider": "CPUExecutionProvider"})
                elif remaining_vram >= 260.0:
                    plan.append({"model": "yolo11n_pose", "device": "cuda", "provider": "PyTorch-CUDA"})
                    remaining_vram -= 240.0
                    notes.append(f"{m}: degraded to yolo11n_pose due to low VRAM ({remaining_vram:.0f} MB).")
                elif allow_cpu_fallback:
                    plan.append({"model": m, "device": "cpu", "provider": "PyTorch-CPU"})
                    notes.append(f"{m}: moved to CPU fallback due to low VRAM.")

        if not plan and allow_cpu_fallback:
            plan.append({"model": "silhouette_prior_fallback", "device": "cpu", "provider": "OpenCV-CPU"})
            notes.append("All neural pose models unavailable -> silhouette_prior_fallback.")

        return {
            "execution_plan": plan,
            "remaining_vram_mb_est": round(max(0.0, remaining_vram), 1),
            "degradation_notes": notes,
        }

    def fuse_person_poses(
        self,
        model_poses: Dict[str, PoseAnalysisResult],
        box: BBox,
        mask: Optional[np.ndarray] = None,
        user_selected_model: Optional[str] = None,
    ) -> LandmarkFusionReport:
        """Fuse multiple pose model outputs for a single person without blind averaging."""
        if not model_poses:
            empty = PoseAnalysisResult(model_name="none", notes=["无可用姿态模型预测。"])
            return LandmarkFusionReport(fused_pose=empty, consistency_score=0.0)

        # Preserve full raw predictions for auditability
        raw_outputs: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for m_name, p_res in model_poses.items():
            raw_outputs[m_name] = {k: v.to_dict() for k, v in p_res.keypoints.items()}

        if user_selected_model and user_selected_model in model_poses:
            chosen = model_poses[user_selected_model]
            return LandmarkFusionReport(
                fused_pose=chosen,
                models_participating=[user_selected_model],
                raw_model_outputs=raw_outputs,
                consistency_score=1.0,
                degradation_notes=[f"用户显式指定姿态模型: {user_selected_model}"],
            )

        if len(model_poses) == 1:
            only_name, only_pose = next(iter(model_poses.items()))
            return LandmarkFusionReport(
                fused_pose=only_pose,
                models_participating=[only_name],
                raw_model_outputs=raw_outputs,
                consistency_score=1.0,
                mask_contour_checked=(mask is not None and mask.sum() > 20),
            )

        person_h = max(box.height, 40.0)
        outlier_px_thresh = max(8.0, self.outlier_norm_thresh * person_h)
        mask_valid = mask is not None and mask.sum() > 20

        all_kp_names: List[str] = list(COCO17_NAMES) + list(WHOLEBODY_FOOT_INDICES.keys()) + list(WHOLEBODY_FACE_INDICES.keys())
        fused_kps: Dict[str, Keypoint2D] = {}
        spreads: Dict[str, float] = {}
        outliers: List[Dict[str, Any]] = []
        conflicts: List[Dict[str, Any]] = []
        consistent_flags: List[float] = []

        # Step 1: Fuse all COCO-17 body keypoints first
        for kp_name in COCO17_NAMES:
            cands = self._collect_candidates(model_poses, kp_name, domain="body")
            if not cands:
                continue
            kp, spread, kp_outliers, kp_conflict, agree = self._resolve_single_landmark(
                kp_name, cands, outlier_px_thresh, mask if mask_valid else None
            )
            fused_kps[kp_name] = kp
            if spread is not None:
                spreads[kp_name] = spread
                consistent_flags.append(agree)
            outliers.extend(kp_outliers)
            if kp_conflict:
                conflicts.append(kp_conflict)

        # Step 2: Fuse WholeBody foot & face keypoints with anatomical proximity sanity guard
        for kp_name in list(WHOLEBODY_FOOT_INDICES.keys()) + list(WHOLEBODY_FACE_INDICES.keys()):
            domain = "foot" if kp_name in WHOLEBODY_FOOT_INDICES else "face"
            cands = self._collect_candidates(model_poses, kp_name, domain=domain)
            if not cands:
                continue
            kp, spread, kp_outliers, kp_conflict, agree = self._resolve_single_landmark(
                kp_name, cands, outlier_px_thresh, mask if mask_valid else None
            )
            # Anatomical guard: reject WholeBody foot point wildly disconnected from corresponding ankle
            if domain == "foot":
                side = "left" if kp_name.startswith("left_") else "right"
                anchor_ankle = fused_kps.get(f"{side}_ankle")
                if anchor_ankle and anchor_ankle.confidence >= self.min_kp_conf:
                    dist_to_ankle = math.hypot(kp.x - anchor_ankle.x, kp.y - anchor_ankle.y)
                    if dist_to_ankle > max(28.0, 0.16 * person_h) or kp.y < anchor_ankle.y - max(10.0, 0.04 * person_h):
                        outliers.append({
                            "landmark": kp_name,
                            "model": "wholebody_anatomical_guard",
                            "distance_px": round(dist_to_ankle, 2),
                            "reason": "wholebody_foot_disconnected_from_ankle",
                        })
                        continue
            elif domain == "face":
                anchor_nose = fused_kps.get("nose")
                if anchor_nose and anchor_nose.confidence >= self.min_kp_conf:
                    dist_to_nose = math.hypot(kp.x - anchor_nose.x, kp.y - anchor_nose.y)
                    if dist_to_nose > max(26.0, 0.15 * person_h):
                        outliers.append({
                            "landmark": kp_name,
                            "model": "wholebody_anatomical_guard",
                            "distance_px": round(dist_to_nose, 2),
                            "reason": "wholebody_face_disconnected_from_nose",
                        })
                        continue

            fused_kps[kp_name] = kp
            if spread is not None:
                spreads[kp_name] = spread
                consistent_flags.append(agree)
            outliers.extend(kp_outliers)
            if kp_conflict:
                conflicts.append(kp_conflict)

        consistency_score = float(np.mean(consistent_flags)) if consistent_flags else 1.0
        fused_model_label = "fused(" + "+".join(sorted(model_poses.keys())) + ")"
        fused_pose = analyze_posture_and_occlusion(fused_kps, fused_model_label, box=box, mask=mask)
        if outliers:
            fused_pose.notes.append(f"PrecisionLandmarkFusion 剔除 {len(outliers)} 个跨模型异常关键点（未盲目平均）。")
        if conflicts:
            fused_pose.notes.append(f"PrecisionLandmarkFusion 裁决 {len(conflicts)} 处双模型分歧关键点。")

        return LandmarkFusionReport(
            fused_pose=fused_pose,
            models_participating=list(model_poses.keys()),
            raw_model_outputs=raw_outputs,
            consistency_score=consistency_score,
            per_landmark_spread_px=spreads,
            outliers_rejected=outliers,
            conflicts_resolved=conflicts,
            mask_contour_checked=mask_valid,
        )

    def _collect_candidates(
        self,
        model_poses: Dict[str, PoseAnalysisResult],
        kp_name: str,
        domain: str,
    ) -> List[Tuple[str, Keypoint2D, float]]:
        cands: List[Tuple[str, Keypoint2D, float]] = []
        for m_name, p_res in model_poses.items():
            kp = p_res.keypoints.get(kp_name)
            if kp is None or kp.confidence < self.min_kp_conf:
                continue
            prio = MODEL_LANDMARK_PRIORITY.get(m_name, {"body": 0.85, "foot": 0.85, "face": 0.85}).get(domain, 0.85)
            cands.append((m_name, kp, prio))
        return cands

    @staticmethod
    def _mask_support_score(mask: Optional[np.ndarray], x: float, y: float, radius: int = 5) -> float:
        if mask is None:
            return 0.5
        h, w = mask.shape[:2]
        ix, iy = int(round(x)), int(round(y))
        if ix < 0 or ix >= w or iy < 0 or iy >= h:
            return 0.0
        x1, x2 = max(0, ix - radius), min(w, ix + radius + 1)
        y1, y2 = max(0, iy - radius), min(h, iy + radius + 1)
        return float((mask[y1:y2, x1:x2] > 0).mean())

    def _resolve_single_landmark(
        self,
        kp_name: str,
        cands: List[Tuple[str, Keypoint2D, float]],
        outlier_px_thresh: float,
        mask: Optional[np.ndarray],
    ) -> Tuple[Keypoint2D, Optional[float], List[Dict[str, Any]], Optional[Dict[str, Any]], float]:
        if len(cands) == 1:
            _, kp, _ = cands[0]
            return Keypoint2D(kp_name, kp.x, kp.y, kp.confidence, kp.visible), None, [], None, 1.0

        outliers: List[Dict[str, Any]] = []
        conflict: Optional[Dict[str, Any]] = None

        if len(cands) == 2:
            (m1, k1, p1), (m2, k2, p2) = cands[0], cands[1]
            dist = float(math.hypot(k1.x - k2.x, k1.y - k2.y))
            if dist <= outlier_px_thresh:
                w1 = p1 * max(k1.confidence, 0.1)
                w2 = p2 * max(k2.confidence, 0.1)
                fx = (w1 * k1.x + w2 * k2.x) / (w1 + w2)
                fy = (w1 * k1.y + w2 * k2.y) / (w1 + w2)
                fc = min(0.99, (w1 * k1.confidence + w2 * k2.confidence) / (w1 + w2))
                agree = float(np.clip(1.0 - dist / max(outlier_px_thresh * 1.5, 1.0), 0.2, 1.0))
                return Keypoint2D(kp_name, fx, fy, fc, fc >= 0.30), dist, [], None, agree

            # Two models DISAGREE strongly -> DO NOT BLINDLY AVERAGE!
            # Adjudicate by mask contour support + model domain priority + confidence.
            s1 = p1 * k1.confidence * (0.65 + 0.35 * self._mask_support_score(mask, k1.x, k1.y))
            s2 = p2 * k2.confidence * (0.65 + 0.35 * self._mask_support_score(mask, k2.x, k2.y))
            winner_m, winner_k, loser_m = (m1, k1, m2) if s1 >= s2 else (m2, k2, m1)
            conflict = {
                "landmark": kp_name,
                "distance_px": round(dist, 2),
                "models": [m1, m2],
                "winner": winner_m,
                "rejected": loser_m,
                "reason": "bimodal_conflict_resolved_without_averaging",
            }
            # Reduce confidence slightly to reflect inter-model disagreement
            adj_conf = float(np.clip(winner_k.confidence * 0.85, 0.25, 0.95))
            return Keypoint2D(kp_name, winner_k.x, winner_k.y, adj_conf, adj_conf >= 0.30), dist, [], conflict, 0.25

        # >= 3 candidates: coordinate-wise median consensus + strict outlier rejection
        xs = np.array([k.x for _, k, _ in cands], dtype=np.float64)
        ys = np.array([k.y for _, k, _ in cands], dtype=np.float64)
        med_x, med_y = float(np.median(xs)), float(np.median(ys))
        dists = [float(math.hypot(k.x - med_x, k.y - med_y)) for _, k, _ in cands]
        max_spread = float(max(dists))

        inliers: List[Tuple[str, Keypoint2D, float]] = []
        for (m_name, kp, prio), d in zip(cands, dists):
            if d > outlier_px_thresh:
                outliers.append({
                    "landmark": kp_name,
                    "model": m_name,
                    "distance_from_median_px": round(d, 2),
                    "reason": "exceeded_normalized_consensus_threshold",
                })
            else:
                inliers.append((m_name, kp, prio))

        if not inliers:
            # Fallback to highest priority*confidence*mask_support candidate
            best = max(cands, key=lambda c: c[2] * c[1].confidence * (0.65 + 0.35 * self._mask_support_score(mask, c[1].x, c[1].y)))
            return Keypoint2D(kp_name, best[1].x, best[1].y, best[1].confidence * 0.75, True), max_spread, outliers, None, 0.20

        weights = np.array([p * max(k.confidence, 0.1) for _, k, p in inliers], dtype=np.float64)
        fx = float(np.sum(weights * np.array([k.x for _, k, _ in inliers])) / np.sum(weights))
        fy = float(np.sum(weights * np.array([k.y for _, k, _ in inliers])) / np.sum(weights))
        fc = float(np.clip(np.sum(weights * np.array([k.confidence for _, k, _ in inliers])) / np.sum(weights), 0.0, 0.99))
        inlier_spread = float(max(math.hypot(k.x - fx, k.y - fy) for _, k, _ in inliers))
        agree = float(np.clip(1.0 - inlier_spread / max(outlier_px_thresh * 1.5, 1.0), 0.25, 1.0))
        return Keypoint2D(kp_name, fx, fy, fc, fc >= 0.30), inlier_spread, outliers, None, agree
