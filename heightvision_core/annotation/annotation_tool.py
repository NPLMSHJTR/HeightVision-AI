"""Phase 05 HeightVisionAnnotationTool — Dual-Annotator Precision Human Boundary GT, Arbitration & Lab UI.

Backward-compatible with Phase 04 while implementing full Phase 05 P1 requirements:
- Complete 17-landmark human boundary protocol explicitly separating:
  - Head: `head_top` (canonical highest visible), `anatomical_head_top` (true skull crown),
    `visible_hair_apex` (outermost visible hair/hat apex), `left_ear`, `right_ear`.
  - Feet & Sole: `left_heel`, `right_heel`, `left_toe`, `right_toe`, `left_outsole_edge`,
    `right_outsole_edge`, `ground_contact` (NEVER substitutes ankle for foot bottom!).
  - Lower-body reference joints: `left_ankle`, `right_ankle`, `left_knee`, `right_knee`,
    `left_hip`, `right_hip`.
- Explicit visibility states (`visible`, `occluded`, `cropped_out_of_frame`, `uncertain_occluded`,
  `unlabeled`) enforcing `x=None, y=None` on every non-visible state (ZERO fabrication!).
- Hard guard forbidding algorithm predictions (`source_type="algorithm_prediction"`) from ever
  overwriting manual human annotations.
- Dual-annotator Inter-Annotator Agreement (`compare_annotators`): Euclidean distance, mean signed
  bias (dx/dy), P50/P90/P95 error, Cohen's kappa, contour IoU/Dice, automatic conflict flagging.
- Third-party Arbitration (`ArbitrationRecord`) & final consensus gold Ground Truth generator
  (`generate_consensus_ground_truth`).
- Upgraded local-only HTML5 Canvas Laboratory Annotator (Apple Aurora White + Fluid Glass + Bento Grid):
  4x/8x live magnified pixel loupe, live pixel coordinates, undo/redo stack, auto-save, multi-keypoint
  selector, JSON/CSV import & export, and visual dual-annotator conflict overlay.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# Core 6 landmarks kept first for full Phase 04 backward compatibility, followed by Phase 05 boundary landmarks
CORE_LANDMARKS: Tuple[str, ...] = (
    "head_top",
    "left_heel",
    "right_heel",
    "left_toe",
    "right_toe",
    "ground_contact",
)

EXTENDED_PHASE05_LANDMARKS: Tuple[str, ...] = (
    "anatomical_head_top",
    "visible_hair_apex",
    "left_ear",
    "right_ear",
    "left_ankle",
    "right_ankle",
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "left_outsole_edge",
    "right_outsole_edge",
)

ANNOTATABLE_LANDMARKS: Tuple[str, ...] = CORE_LANDMARKS + EXTENDED_PHASE05_LANDMARKS

LANDMARK_SEMANTIC_GROUPS: Dict[str, Tuple[str, ...]] = {
    "head_boundary": ("head_top", "anatomical_head_top", "visible_hair_apex", "left_ear", "right_ear"),
    "foot_sole_and_ground": (
        "left_heel", "right_heel", "left_toe", "right_toe",
        "left_outsole_edge", "right_outsole_edge", "ground_contact",
    ),
    "lower_body_skeleton": ("left_ankle", "right_ankle", "left_knee", "right_knee", "left_hip", "right_hip"),
}

VALID_VISIBILITY_STATES = frozenset({
    "visible",
    "occluded",
    "cropped_out_of_frame",
    "uncertain_occluded",
    "unlabeled",
})

VALID_SOURCE_TYPES = frozenset({
    "manual_human",
    "adjudicated_consensus",
    "algorithm_prediction",
})


@dataclass
class LandmarkPoint:
    """Single manually annotated landmark enforcing strict non-fabrication on invisible states."""

    x: Optional[float] = None
    y: Optional[float] = None
    visibility: str = "unlabeled"  # visible | occluded | cropped_out_of_frame | uncertain_occluded | unlabeled
    confidence: float = 1.0
    note: str = ""

    def __post_init__(self) -> None:
        if self.visibility not in VALID_VISIBILITY_STATES:
            raise ValueError(
                f"Invalid visibility '{self.visibility}'; expected one of {sorted(VALID_VISIBILITY_STATES)}"
            )
        if self.visibility != "visible":
            # STRICT RULE: NEVER fabricate pixel coordinates for occluded/cropped/uncertain landmarks!
            self.x = None
            self.y = None
        else:
            if self.x is None or self.y is None:
                raise ValueError("Landmark marked 'visible' MUST provide numeric (x, y) coordinates.")
            self.x = float(self.x)
            self.y = float(self.y)
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))

    @property
    def is_visible(self) -> bool:
        return self.visibility == "visible" and self.x is not None and self.y is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": round(self.x, 2) if self.x is not None else None,
            "y": round(self.y, 2) if self.y is not None else None,
            "visibility": self.visibility,
            "confidence": round(self.confidence, 4),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "LandmarkPoint":
        if not d:
            return cls(visibility="unlabeled")
        return cls(
            x=d.get("x"),
            y=d.get("y"),
            visibility=str(d.get("visibility", "unlabeled")),
            confidence=float(d.get("confidence", 1.0)),
            note=str(d.get("note", "")),
        )


@dataclass
class OcclusionRegion:
    label: str  # below_knee | foot | head | torso | full_lower_body | other
    polygon: List[Tuple[float, float]] = field(default_factory=list)
    severity: str = "partial"  # mild | partial | severe

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in self.polygon],
            "severity": self.severity,
        }


@dataclass
class PersonAnnotation:
    """Complete versioned manual annotation for one person instance in one image."""

    image_id: str
    person_id: str
    annotator_id: str
    image_resolution: Tuple[int, int]
    # Core 6 landmarks
    head_top: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    left_heel: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    right_heel: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    left_toe: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    right_toe: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    ground_contact: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    # Phase 05 extended 12 boundary & skeletal landmarks
    anatomical_head_top: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    visible_hair_apex: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    left_ear: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    right_ear: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    left_ankle: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    right_ankle: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    left_knee: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    right_knee: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    left_hip: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    right_hip: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    left_outsole_edge: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    right_outsole_edge: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    # Contours & metadata
    instance_bbox: Optional[Tuple[float, float, float, float]] = None
    contour_polygon: List[Tuple[float, float]] = field(default_factory=list)
    visible_sole_contour: List[Tuple[float, float]] = field(default_factory=list)
    occlusion_regions: List[OcclusionRegion] = field(default_factory=list)
    annotation_confidence: float = 1.0
    pose_category: str = "upright_standing"
    footwear_category: str = "unknown"
    source_type: str = "manual_human"  # manual_human | adjudicated_consensus | algorithm_prediction
    version: int = 1
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: str = ""

    def __post_init__(self) -> None:
        if self.source_type not in VALID_SOURCE_TYPES:
            raise ValueError(f"Invalid source_type '{self.source_type}'; expected {sorted(VALID_SOURCE_TYPES)}")

    def landmark(self, name: str) -> LandmarkPoint:
        if name not in ANNOTATABLE_LANDMARKS:
            raise KeyError(f"Unknown landmark '{name}'")
        return getattr(self, name)

    def set_landmark(self, name: str, point: LandmarkPoint) -> None:
        if name not in ANNOTATABLE_LANDMARKS:
            raise KeyError(f"Unknown landmark '{name}'")
        setattr(self, name, point)

    def audit_semantic_rules(self) -> Dict[str, Any]:
        """Audit anatomical boundary separation rules (e.g., ankle != ground_contact, crown >= hair_apex)."""
        warnings: List[str] = []
        # Check that ankle was not naively copied as ground_contact
        if self.ground_contact.is_visible:
            for side in ("left", "right"):
                ank = self.landmark(f"{side}_ankle")
                if ank.is_visible and ank.x is not None and ank.y is not None:
                    d = float(np.hypot(ank.x - self.ground_contact.x, ank.y - self.ground_contact.y))  # type: ignore[operator]
                    if d < 2.0:
                        warnings.append(
                            f"ground_contact_coincides_with_{side}_ankle(dist={d:.2f}px): never substitute ankle for foot sole"
                        )
        # Check anatomical_head_top is not higher (smaller y) than visible_hair_apex
        if self.anatomical_head_top.is_visible and self.visible_hair_apex.is_visible:
            if (self.anatomical_head_top.y or 0.0) < (self.visible_hair_apex.y or 0.0) - 2.0:
                warnings.append("anatomical_head_top_above_visible_hair_apex: check skull crown vs hair boundary")
        return {"semantic_ok": len(warnings) == 0, "warnings": warnings}

    def checksum(self) -> str:
        payload = json.dumps(self.to_dict(include_meta=False), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self, include_meta: bool = True) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "image_id": self.image_id,
            "person_id": self.person_id,
            "annotator_id": self.annotator_id,
            "source_type": self.source_type,
            "image_resolution": [int(self.image_resolution[0]), int(self.image_resolution[1])],
            "instance_bbox": [round(float(v), 2) for v in self.instance_bbox] if self.instance_bbox else None,
            "landmarks": {name: self.landmark(name).to_dict() for name in ANNOTATABLE_LANDMARKS},
            "contour_polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in self.contour_polygon],
            "visible_sole_contour": [[round(float(x), 2), round(float(y), 2)] for x, y in self.visible_sole_contour],
            "occlusion_regions": [r.to_dict() for r in self.occlusion_regions],
            "annotation_confidence": round(float(np.clip(self.annotation_confidence, 0.0, 1.0)), 4),
            "pose_category": self.pose_category,
            "footwear_category": self.footwear_category,
            "notes": self.notes,
        }
        if include_meta:
            d["version"] = int(self.version)
            d["timestamp_utc"] = self.timestamp_utc
            d["checksum"] = self.checksum()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PersonAnnotation":
        lm = d.get("landmarks") or {}
        res = d.get("image_resolution", [1280, 960])
        bbox = d.get("instance_bbox")
        occs = [
            OcclusionRegion(
                label=str(o.get("label", "other")),
                polygon=[(float(p[0]), float(p[1])) for p in o.get("polygon", [])],
                severity=str(o.get("severity", "partial")),
            )
            for o in d.get("occlusion_regions", [])
        ]
        kwargs: Dict[str, Any] = {
            name: LandmarkPoint.from_dict(lm.get(name)) for name in ANNOTATABLE_LANDMARKS
        }
        return cls(
            image_id=str(d["image_id"]),
            person_id=str(d["person_id"]),
            annotator_id=str(d["annotator_id"]),
            image_resolution=(int(res[0]), int(res[1])),
            instance_bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])) if bbox else None,
            contour_polygon=[(float(p[0]), float(p[1])) for p in d.get("contour_polygon", [])],
            visible_sole_contour=[(float(p[0]), float(p[1])) for p in d.get("visible_sole_contour", [])],
            occlusion_regions=occs,
            annotation_confidence=float(d.get("annotation_confidence", 1.0)),
            pose_category=str(d.get("pose_category", "upright_standing")),
            footwear_category=str(d.get("footwear_category", "unknown")),
            source_type=str(d.get("source_type", "manual_human")),
            version=int(d.get("version", 1)),
            timestamp_utc=str(d.get("timestamp_utc", datetime.now(timezone.utc).isoformat())),
            notes=str(d.get("notes", "")),
            **kwargs,
        )


@dataclass
class ArbitrationRecord:
    """Third-party adjudication record resolving a dual-annotator landmark disagreement."""

    image_id: str
    person_id: str
    landmark: str
    adjudicator_id: str
    resolution_method: str  # use_annotator_a | use_annotator_b | custom_adjudicated_point | mark_occluded_unmeasurable
    resolved_point: LandmarkPoint
    rationale: str = ""
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if self.landmark not in ANNOTATABLE_LANDMARKS:
            raise ValueError(f"Unknown landmark '{self.landmark}' in ArbitrationRecord")
        if self.resolution_method == "mark_occluded_unmeasurable" and self.resolved_point.is_visible:
            raise ValueError("mark_occluded_unmeasurable requires a non-visible LandmarkPoint (x=None, y=None).")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "person_id": self.person_id,
            "landmark": self.landmark,
            "adjudicator_id": self.adjudicator_id,
            "resolution_method": self.resolution_method,
            "resolved_point": self.resolved_point.to_dict(),
            "rationale": self.rationale,
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass
class ConsensusGroundTruth:
    """Final gold pixel ground truth synthesized from two independent annotators + optional 3rd-party arbitration."""

    annotation: PersonAnnotation
    annotator_a: str
    annotator_b: str
    adjudicator_ids: List[str] = field(default_factory=list)
    status: str = "dual_annotator_verified"  # dual_annotator_verified | adjudicated_gold | pending_adjudication
    unresolved_conflicts: List[Dict[str, Any]] = field(default_factory=list)
    arbitrations_applied: List[Dict[str, Any]] = field(default_factory=list)
    agreement_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "annotator_a": self.annotator_a,
            "annotator_b": self.annotator_b,
            "adjudicator_ids": list(self.adjudicator_ids),
            "unresolved_conflict_count": len(self.unresolved_conflicts),
            "unresolved_conflicts": list(self.unresolved_conflicts),
            "arbitrations_applied": list(self.arbitrations_applied),
            "agreement_summary": self.agreement_summary,
            "annotation": self.annotation.to_dict(),
        }


def compute_polygon_iou_dice(
    poly_a: List[Tuple[float, float]],
    poly_b: List[Tuple[float, float]],
    image_resolution: Tuple[int, int],
) -> Tuple[Optional[float], Optional[float]]:
    """Compute exact rasterized IoU & Dice between two instance contour polygons."""
    if len(poly_a) < 3 or len(poly_b) < 3:
        return None, None
    w, h = int(image_resolution[0]), int(image_resolution[1])
    ma = np.zeros((h, w), dtype=np.uint8)
    mb = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(ma, [np.round(np.asarray(poly_a, dtype=np.float32)).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(np.asarray(poly_b, dtype=np.float32)).astype(np.int32)], 1)
    inter = float(np.logical_and(ma > 0, mb > 0).sum())
    union = float(np.logical_or(ma > 0, mb > 0).sum())
    denom = float((ma > 0).sum() + (mb > 0).sum())
    if union <= 0.0 or denom <= 0.0:
        return None, None
    return round(inter / union, 4), round((2.0 * inter) / denom, 4)


def _cohens_kappa_binary(labels_a: List[bool], labels_b: List[bool]) -> Optional[float]:
    n = len(labels_a)
    if n == 0 or len(labels_b) != n:
        return None
    tp = sum(1 for a, b in zip(labels_a, labels_b) if a and b)
    tn = sum(1 for a, b in zip(labels_a, labels_b) if (not a) and (not b))
    fp = sum(1 for a, b in zip(labels_a, labels_b) if (not a) and b)
    fn = sum(1 for a, b in zip(labels_a, labels_b) if a and (not b))
    p_o = (tp + tn) / n
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((tn + fp) / n) * ((tn + fn) / n)
    p_e = p_yes + p_no
    if abs(1.0 - p_e) < 1e-9:
        return 1.0 if abs(1.0 - p_o) < 1e-9 else 0.0
    return round(float((p_o - p_e) / (1.0 - p_e)), 4)


def compare_annotators(
    ann_a: List[PersonAnnotation],
    ann_b: List[PersonAnnotation],
    adjudication_threshold_px: float = 8.0,
    landmarks: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Any]:
    """Evaluate dual-annotator IAA: Euclidean distance, signed bias (dx/dy), P50/P90/P95, kappa & contours."""
    lm_list = landmarks or ANNOTATABLE_LANDMARKS
    map_a = {(a.image_id, a.person_id): a for a in ann_a}
    map_b = {(b.image_id, b.person_id): b for b in ann_b}
    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))

    per_landmark: Dict[str, Dict[str, Any]] = {}
    flagged_for_adjudication: List[Dict[str, Any]] = []
    contour_ious: List[float] = []
    contour_dices: List[float] = []
    all_vis_a: List[bool] = []
    all_vis_b: List[bool] = []
    all_dists: List[float] = []
    all_dxs: List[float] = []
    all_dys: List[float] = []

    for lm_name in lm_list:
        dists: List[float] = []
        dxs: List[float] = []
        dys: List[float] = []
        norm_dists: List[float] = []
        vis_a: List[bool] = []
        vis_b: List[bool] = []
        for key in common_keys:
            pa, pb = map_a[key], map_b[key]
            la, lb = pa.landmark(lm_name), pb.landmark(lm_name)
            # Only include in visibility statistics if at least one annotator labeled it (or core 6)
            if lm_name not in CORE_LANDMARKS and la.visibility == "unlabeled" and lb.visibility == "unlabeled":
                continue
            vis_a.append(la.is_visible)
            vis_b.append(lb.is_visible)
            all_vis_a.append(la.is_visible)
            all_vis_b.append(lb.is_visible)
            if la.is_visible != lb.is_visible:
                flagged_for_adjudication.append({
                    "image_id": key[0],
                    "person_id": key[1],
                    "landmark": lm_name,
                    "reason": f"visibility_disagreement({la.visibility}_vs_{lb.visibility})",
                })
            elif la.is_visible and lb.is_visible:
                assert la.x is not None and la.y is not None and lb.x is not None and lb.y is not None
                dx = float(la.x - lb.x)
                dy = float(la.y - lb.y)
                d = float(np.hypot(dx, dy))
                dists.append(d)
                dxs.append(dx)
                dys.append(dy)
                all_dists.append(d)
                all_dxs.append(dx)
                all_dys.append(dy)
                norm_dists.append(d / max(float(pa.image_resolution[1]), 1.0))
                if d > adjudication_threshold_px:
                    flagged_for_adjudication.append({
                        "image_id": key[0],
                        "person_id": key[1],
                        "landmark": lm_name,
                        "reason": f"distance_exceeds_threshold({d:.2f}px>{adjudication_threshold_px:.1f}px)",
                        "distance_px": round(d, 3),
                        "dx_px": round(dx, 3),
                        "dy_px": round(dy, 3),
                    })

        vis_agree = float(np.mean([a == b for a, b in zip(vis_a, vis_b)])) if vis_a else None
        if dists:
            arr = np.asarray(dists, dtype=np.float64)
            mean_dx = float(np.mean(dxs))
            mean_dy = float(np.mean(dys))
            per_landmark[lm_name] = {
                "paired_visible_count": int(len(arr)),
                "mean_px_diff": round(float(np.mean(arr)), 3),
                "median_px_diff": round(float(np.median(arr)), 3),
                "p50_px_diff": round(float(np.percentile(arr, 50)), 3),
                "p90_px_diff": round(float(np.percentile(arr, 90)), 3),
                "p95_px_diff": round(float(np.percentile(arr, 95)), 3),
                "max_px_diff": round(float(np.max(arr)), 3),
                "mean_dx_px": round(mean_dx, 3),
                "mean_dy_px": round(mean_dy, 3),
                "mean_bias_norm_px": round(float(np.hypot(mean_dx, mean_dy)), 3),
                "mean_norm_img_h": round(float(np.mean(norm_dists)), 5),
                "visibility_agreement_rate": round(vis_agree, 4) if vis_agree is not None else None,
                "visibility_cohens_kappa": _cohens_kappa_binary(vis_a, vis_b),
            }
        else:
            per_landmark[lm_name] = {
                "paired_visible_count": 0,
                "mean_px_diff": None,
                "median_px_diff": None,
                "p50_px_diff": None,
                "p90_px_diff": None,
                "p95_px_diff": None,
                "max_px_diff": None,
                "mean_dx_px": None,
                "mean_dy_px": None,
                "mean_bias_norm_px": None,
                "mean_norm_img_h": None,
                "visibility_agreement_rate": round(vis_agree, 4) if vis_agree is not None else None,
                "visibility_cohens_kappa": _cohens_kappa_binary(vis_a, vis_b),
            }

    for key in common_keys:
        pa, pb = map_a[key], map_b[key]
        iou, dice = compute_polygon_iou_dice(pa.contour_polygon, pb.contour_polygon, pa.image_resolution)
        if iou is not None and dice is not None:
            contour_ious.append(iou)
            contour_dices.append(dice)

    overall_euclid: Dict[str, Any]
    if all_dists:
        a_arr = np.asarray(all_dists, dtype=np.float64)
        mdx, mdy = float(np.mean(all_dxs)), float(np.mean(all_dys))
        overall_euclid = {
            "total_paired_visible_landmarks": int(len(a_arr)),
            "mean_px": round(float(np.mean(a_arr)), 3),
            "p50_px": round(float(np.percentile(a_arr, 50)), 3),
            "p90_px": round(float(np.percentile(a_arr, 90)), 3),
            "p95_px": round(float(np.percentile(a_arr, 95)), 3),
            "max_px": round(float(np.max(a_arr)), 3),
            "mean_dx_px": round(mdx, 3),
            "mean_dy_px": round(mdy, 3),
            "mean_bias_norm_px": round(float(np.hypot(mdx, mdy)), 3),
        }
    else:
        overall_euclid = {
            "total_paired_visible_landmarks": 0,
            "mean_px": None,
            "p50_px": None,
            "p90_px": None,
            "p95_px": None,
            "max_px": None,
            "mean_dx_px": None,
            "mean_dy_px": None,
            "mean_bias_norm_px": None,
        }

    return {
        "paired_instances": len(common_keys),
        "annotator_a": ann_a[0].annotator_id if ann_a else None,
        "annotator_b": ann_b[0].annotator_id if ann_b else None,
        "adjudication_threshold_px": float(adjudication_threshold_px),
        "overall_euclidean_error": overall_euclid,
        "overall_visibility_agreement_rate": (
            round(float(np.mean([a == b for a, b in zip(all_vis_a, all_vis_b)])), 4) if all_vis_a else None
        ),
        "overall_visibility_cohens_kappa": _cohens_kappa_binary(all_vis_a, all_vis_b),
        "per_landmark": per_landmark,
        "contour_polygon_agreement": {
            "paired_polygons": len(contour_ious),
            "mean_iou": round(float(np.mean(contour_ious)), 4) if contour_ious else None,
            "mean_dice": round(float(np.mean(contour_dices)), 4) if contour_dices else None,
        },
        "flagged_for_adjudication_count": len(flagged_for_adjudication),
        "flagged_for_adjudication": flagged_for_adjudication,
    }


def generate_consensus_ground_truth(
    ann_a: PersonAnnotation,
    ann_b: PersonAnnotation,
    arbitrations: Optional[List[ArbitrationRecord]] = None,
    adjudication_threshold_px: float = 8.0,
) -> ConsensusGroundTruth:
    """Synthesize final gold pixel Ground Truth from two independent human annotators + 3rd-party arbitration.

    Strict scientific guards:
    - Both inputs MUST have `source_type == "manual_human"` (NEVER algorithm predictions!).
    - Both inputs MUST come from distinct annotator IDs (`ann_a.annotator_id != ann_b.annotator_id`).
    - Any 3rd-party adjudicator MUST have an ID distinct from both annotator A and annotator B.
    - Disagreements exceeding `adjudication_threshold_px` or visibility conflicts CANNOT silently average;
      they require an explicit ArbitrationRecord or remain flagged `pending_adjudication`.
    """
    if ann_a.image_id != ann_b.image_id or ann_a.person_id != ann_b.person_id:
        raise ValueError("Cannot merge annotations from different (image_id, person_id) pairs.")
    if ann_a.source_type != "manual_human" or ann_b.source_type != "manual_human":
        raise PermissionError("Consensus Ground Truth forbids algorithm predictions; both inputs must be manual_human.")
    if ann_a.annotator_id == ann_b.annotator_id:
        raise ValueError("Dual-annotator consensus requires two distinct independent annotators.")

    arb_map: Dict[str, ArbitrationRecord] = {}
    adjudicator_ids: List[str] = []
    for arb in arbitrations or []:
        if arb.image_id == ann_a.image_id and arb.person_id == ann_a.person_id:
            if arb.adjudicator_id in (ann_a.annotator_id, ann_b.annotator_id):
                raise ValueError(
                    f"Third-party adjudicator '{arb.adjudicator_id}' must be distinct from both annotators."
                )
            arb_map[arb.landmark] = arb
            if arb.adjudicator_id not in adjudicator_ids:
                adjudicator_ids.append(arb.adjudicator_id)

    consensus_lms: Dict[str, LandmarkPoint] = {}
    unresolved: List[Dict[str, Any]] = []
    applied_arbs: List[Dict[str, Any]] = []

    for lm_name in ANNOTATABLE_LANDMARKS:
        la = ann_a.landmark(lm_name)
        lb = ann_b.landmark(lm_name)

        if lm_name in arb_map:
            arb = arb_map[lm_name]
            consensus_lms[lm_name] = copy.deepcopy(arb.resolved_point)
            applied_arbs.append(arb.to_dict())
            continue

        if la.is_visible and lb.is_visible:
            assert la.x is not None and la.y is not None and lb.x is not None and lb.y is not None
            dist = float(np.hypot(la.x - lb.x, la.y - lb.y))
            if dist <= adjudication_threshold_px:
                wa = max(la.confidence, 0.1)
                wb = max(lb.confidence, 0.1)
                mx = (wa * la.x + wb * lb.x) / (wa + wb)
                my = (wa * la.y + wb * lb.y) / (wa + wb)
                consensus_lms[lm_name] = LandmarkPoint(
                    x=mx,
                    y=my,
                    visibility="visible",
                    confidence=round(0.5 * (la.confidence + lb.confidence), 4),
                    note=f"dual_consensus(diff={dist:.2f}px)",
                )
            else:
                # Conflict exceeds threshold -> NEVER silently average!
                consensus_lms[lm_name] = LandmarkPoint(
                    visibility="uncertain_occluded",
                    confidence=0.0,
                    note=f"unresolved_conflict({dist:.2f}px>{adjudication_threshold_px:.1f}px)",
                )
                unresolved.append({
                    "landmark": lm_name,
                    "reason": "distance_exceeds_threshold",
                    "distance_px": round(dist, 3),
                })
        elif (not la.is_visible) and (not lb.is_visible):
            if la.visibility == lb.visibility:
                vis_out = la.visibility
            elif "cropped_out_of_frame" in (la.visibility, lb.visibility):
                vis_out = "cropped_out_of_frame"
            elif "occluded" in (la.visibility, lb.visibility) or "uncertain_occluded" in (la.visibility, lb.visibility):
                vis_out = "occluded"
            else:
                vis_out = "unlabeled"
            consensus_lms[lm_name] = LandmarkPoint(visibility=vis_out, confidence=min(la.confidence, lb.confidence))
        else:
            consensus_lms[lm_name] = LandmarkPoint(
                visibility="uncertain_occluded",
                confidence=0.0,
                note=f"unresolved_visibility_conflict({la.visibility}_vs_{lb.visibility})",
            )
            unresolved.append({
                "landmark": lm_name,
                "reason": f"visibility_disagreement({la.visibility}_vs_{lb.visibility})",
            })

    merged = PersonAnnotation(
        image_id=ann_a.image_id,
        person_id=ann_a.person_id,
        annotator_id=f"consensus({ann_a.annotator_id}+{ann_b.annotator_id})",
        image_resolution=ann_a.image_resolution,
        instance_bbox=ann_a.instance_bbox or ann_b.instance_bbox,
        contour_polygon=ann_a.contour_polygon if len(ann_a.contour_polygon) >= len(ann_b.contour_polygon) else ann_b.contour_polygon,
        visible_sole_contour=ann_a.visible_sole_contour or ann_b.visible_sole_contour,
        occlusion_regions=ann_a.occlusion_regions or ann_b.occlusion_regions,
        annotation_confidence=round(min(ann_a.annotation_confidence, ann_b.annotation_confidence), 4),
        pose_category=ann_a.pose_category,
        footwear_category=ann_a.footwear_category,
        source_type="adjudicated_consensus",
        notes=f"Dual-annotator consensus (threshold={adjudication_threshold_px}px)",
        **consensus_lms,
    )

    iaa = compare_annotators([ann_a], [ann_b], adjudication_threshold_px=adjudication_threshold_px)
    if unresolved:
        status = "pending_adjudication"
    elif applied_arbs:
        status = "adjudicated_gold"
    else:
        status = "dual_annotator_verified"

    return ConsensusGroundTruth(
        annotation=merged,
        annotator_a=ann_a.annotator_id,
        annotator_b=ann_b.annotator_id,
        adjudicator_ids=adjudicator_ids,
        status=status,
        unresolved_conflicts=unresolved,
        arbitrations_applied=applied_arbs,
        agreement_summary=iaa["overall_euclidean_error"],
    )


class AnnotationStore:
    """Versioned annotation repository with undo/redo, anti-algorithm-overwrite guard, arbitration & CSV/JSON I/O."""

    def __init__(self) -> None:
        self._history: Dict[Tuple[str, str, str], List[PersonAnnotation]] = {}
        self._redo_stack: Dict[Tuple[str, str, str], List[PersonAnnotation]] = {}
        self._arbitrations: Dict[Tuple[str, str], List[ArbitrationRecord]] = {}

    def add_or_update(self, ann: PersonAnnotation) -> PersonAnnotation:
        key = (ann.image_id, ann.person_id, ann.annotator_id)
        hist = self._history.setdefault(key, [])
        if hist and hist[-1].source_type in ("manual_human", "adjudicated_consensus") and ann.source_type == "algorithm_prediction":
            raise PermissionError(
                "Algorithm predictions are strictly forbidden from overwriting manual human annotations!"
            )
        ann_copy = copy.deepcopy(ann)
        ann_copy.version = len(hist) + 1
        ann_copy.timestamp_utc = datetime.now(timezone.utc).isoformat()
        hist.append(ann_copy)
        self._redo_stack[key] = []
        return ann_copy

    def undo(self, image_id: str, person_id: str, annotator_id: str) -> Optional[PersonAnnotation]:
        """Revert the most recent revision while preserving redo capability."""
        key = (image_id, person_id, annotator_id)
        hist = self._history.get(key)
        if not hist or len(hist) <= 1:
            return hist[-1] if hist else None
        popped = hist.pop()
        self._redo_stack.setdefault(key, []).append(popped)
        return hist[-1]

    def redo(self, image_id: str, person_id: str, annotator_id: str) -> Optional[PersonAnnotation]:
        """Restore the most recently undone revision."""
        key = (image_id, person_id, annotator_id)
        rstack = self._redo_stack.get(key)
        if not rstack:
            return self.get_latest(image_id, person_id, annotator_id)
        restored = rstack.pop()
        self._history.setdefault(key, []).append(restored)
        return restored

    def add_arbitration(self, arbitration: ArbitrationRecord) -> ArbitrationRecord:
        self._arbitrations.setdefault((arbitration.image_id, arbitration.person_id), []).append(arbitration)
        return arbitration

    def get_arbitrations(self, image_id: str, person_id: str) -> List[ArbitrationRecord]:
        return list(self._arbitrations.get((image_id, person_id), []))

    def get_latest(self, image_id: str, person_id: str, annotator_id: str) -> Optional[PersonAnnotation]:
        hist = self._history.get((image_id, person_id, annotator_id))
        return hist[-1] if hist else None

    def get_version_history(self, image_id: str, person_id: str, annotator_id: str) -> List[PersonAnnotation]:
        return list(self._history.get((image_id, person_id, annotator_id), []))

    def latest_by_annotator(self, annotator_id: str) -> List[PersonAnnotation]:
        return [hist[-1] for (_, _, aid), hist in self._history.items() if aid == annotator_id and hist]

    def export_json(self, output_path: str, include_history: bool = True) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tool": "HeightVisionAnnotationTool",
            "schema_version": "0.5.0",
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "latest": [hist[-1].to_dict() for hist in self._history.values() if hist],
            "history": {
                f"{img}|{pid}|{aid}": [item.to_dict() for item in hist]
                for (img, pid, aid), hist in self._history.items()
            }
            if include_history
            else {},
            "arbitrations": {
                f"{img}|{pid}": [arb.to_dict() for arb in arbs]
                for (img, pid), arbs in self._arbitrations.items()
            },
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    @classmethod
    def import_json(cls, input_path: str) -> "AnnotationStore":
        raw = json.loads(Path(input_path).read_text(encoding="utf-8"))
        store = cls()
        hist_map = raw.get("history") or {}
        if hist_map:
            for items in hist_map.values():
                for item in items:
                    ann = PersonAnnotation.from_dict(item)
                    key = (ann.image_id, ann.person_id, ann.annotator_id)
                    store._history.setdefault(key, []).append(ann)
        else:
            for item in raw.get("latest", []):
                ann = PersonAnnotation.from_dict(item)
                key = (ann.image_id, ann.person_id, ann.annotator_id)
                store._history.setdefault(key, []).append(ann)
        for items in (raw.get("arbitrations") or {}).values():
            for a in items:
                store.add_arbitration(
                    ArbitrationRecord(
                        image_id=str(a["image_id"]),
                        person_id=str(a["person_id"]),
                        landmark=str(a["landmark"]),
                        adjudicator_id=str(a["adjudicator_id"]),
                        resolution_method=str(a["resolution_method"]),
                        resolved_point=LandmarkPoint.from_dict(a.get("resolved_point")),
                        rationale=str(a.get("rationale", "")),
                        timestamp_utc=str(a.get("timestamp_utc", datetime.now(timezone.utc).isoformat())),
                    )
                )
        return store

    def export_csv(self, output_path: str) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        headers = [
            "image_id", "person_id", "annotator_id", "source_type", "version", "width_px", "height_px",
            "annotation_confidence", "pose_category", "footwear_category",
            "contour_vertices", "sole_vertices", "occlusion_region_count", "checksum",
        ]
        for lm in ANNOTATABLE_LANDMARKS:
            headers.extend([f"{lm}_x", f"{lm}_y", f"{lm}_vis", f"{lm}_conf"])

        with out.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for hist in self._history.values():
                if not hist:
                    continue
                a = hist[-1]
                row: Dict[str, Any] = {
                    "image_id": a.image_id,
                    "person_id": a.person_id,
                    "annotator_id": a.annotator_id,
                    "source_type": a.source_type,
                    "version": a.version,
                    "width_px": a.image_resolution[0],
                    "height_px": a.image_resolution[1],
                    "annotation_confidence": round(a.annotation_confidence, 4),
                    "pose_category": a.pose_category,
                    "footwear_category": a.footwear_category,
                    "contour_vertices": len(a.contour_polygon),
                    "sole_vertices": len(a.visible_sole_contour),
                    "occlusion_region_count": len(a.occlusion_regions),
                    "checksum": a.checksum(),
                }
                for lm in ANNOTATABLE_LANDMARKS:
                    pt = a.landmark(lm)
                    row[f"{lm}_x"] = round(pt.x, 2) if pt.x is not None else ""
                    row[f"{lm}_y"] = round(pt.y, 2) if pt.y is not None else ""
                    row[f"{lm}_vis"] = pt.visibility
                    row[f"{lm}_conf"] = round(pt.confidence, 3)
                writer.writerow(row)
        return out


def build_standalone_html_annotator(output_path: Optional[str] = None) -> str:
    """Build Phase 05 Apple Aurora White + Fluid Glass offline precision HTML5 Canvas annotator.

    Features:
    - 100% local offline execution (images NEVER leave the user's machine).
    - Real-time 6x high-resolution magnified pixel loupe following mouse cursor.
    - All 17 Phase 05 landmarks separating anatomical skull crown vs visible hair apex vs occluded,
      and heels / toes / ankles / outsole edges / ground contact / knees / hips / ears.
    - Full Undo / Redo stack (Ctrl+Z / Ctrl+Y), localStorage Auto-Save, JSON import & export,
      CSV export, and Dual-Annotator Conflict Diff Loader (>8px disagreement highlighter).
    """
    html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HeightVisionAnnotationTool v0.5 — Precision Dual-Annotator Laboratory</title>
<style>
  :root {
    --bg:#f5f7fb; --glass:rgba(255,255,255,0.82); --border:rgba(15,23,42,0.10);
    --text:#0f172a; --muted:#475569; --accent:#2563eb; --accent-soft:#dbeafe;
    --danger:#dc2626; --warn:#d97706; --ok:#059669;
  }
  * { box-sizing:border-box; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif; }
  body { margin:0; background:radial-gradient(circle at 12% 10%, #e0f2fe 0%, #f8fafc 45%, #eef2ff 100%); color:var(--text); display:flex; height:100vh; overflow:hidden; }
  #sidebar { width:380px; background:var(--glass); backdrop-filter:blur(18px); padding:14px; overflow-y:auto; border-right:1px solid var(--border); display:flex; flex-direction:column; gap:10px; }
  #viewport { flex:1; position:relative; overflow:hidden; background:#0f172a; cursor:crosshair; }
  canvas#canvas { display:block; width:100%; height:100%; }
  .card { background:rgba(255,255,255,0.92); border:1px solid var(--border); border-radius:14px; padding:11px; box-shadow:0 4px 16px rgba(15,23,42,0.05); }
  h2 { margin:0; font-size:15px; font-weight:700; display:flex; justify-content:space-between; align-items:center; }
  .pill { font-size:10px; padding:2px 8px; border-radius:999px; background:var(--accent-soft); color:var(--accent); font-weight:700; }
  label { display:block; font-size:11px; color:var(--muted); margin:5px 0 2px; font-weight:600; }
  input, select, button { width:100%; padding:6px 8px; border-radius:9px; border:1px solid #cbd5e1; background:#ffffff; color:var(--text); font-size:12px; }
  button { cursor:pointer; font-weight:600; transition:all .15s ease; }
  button:hover { border-color:var(--accent); background:#f8fafc; }
  button.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  button.warn { background:#fff7ed; color:#c2410c; border-color:#fdba74; }
  button.good { background:#ecfdf5; color:#047857; border-color:#6ee7b7; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
  .grid3 { display:grid; grid-template-columns:1fr 1fr 1fr; gap:5px; }
  #hud { position:absolute; top:12px; left:12px; background:rgba(255,255,255,0.92); color:var(--text); padding:7px 12px; border-radius:10px; font-size:12px; font-weight:600; box-shadow:0 4px 16px rgba(0,0,0,0.22); pointer-events:none; }
  #loupeWrap { position:absolute; right:14px; bottom:14px; background:rgba(255,255,255,0.94); padding:6px; border-radius:14px; box-shadow:0 8px 24px rgba(0,0,0,0.3); text-align:center; pointer-events:none; }
  #loupe { width:156px; height:156px; border-radius:10px; border:1px solid #94a3b8; display:block; image-rendering:pixelated; }
  .note { font-size:11px; color:#92400e; background:#fef3c7; padding:6px 8px; border-radius:8px; line-height:1.4; }
  .autosave { font-size:11px; color:var(--ok); font-weight:600; margin-top:4px; }
</style>
</head>
<body>
<div id="sidebar">
  <div class="card">
    <h2>HeightVision Lab Annotator <span class="pill">v0.5 · P1</span></h2>
    <div class="note" style="margin-top:6px;">本地离线运行，图像绝不上传。必须区分【解剖头顶 vs 可见发顶】与【足跟/脚尖/鞋底/接地点 vs 脚踝】，遮挡点严禁虚构坐标！</div>
  </div>
  <div class="card">
    <label>1. 加载本地待标图像 & 标注元数据</label>
    <input type="file" id="imgInput" accept="image/*" />
    <div class="grid2">
      <div><label>标注员 ID</label><input id="annotatorId" value="annotator_A" /></div>
      <div><label>匿名人物 ID</label><input id="personId" value="hv_subj_0001" /></div>
    </div>
    <div class="grid3">
      <div><label>可信度</label><input id="conf" type="number" min="0" max="1" step="0.05" value="0.95" /></div>
      <div><label>版本</label><input id="version" type="number" min="1" value="1" /></div>
      <div><label>冲突阈值px</label><input id="diffThresh" type="number" min="1" value="8" /></div>
    </div>
    <div class="grid3" style="margin-top:6px;">
      <button id="undoBtn">撤销 (Ctrl+Z)</button>
      <button id="redoBtn">重做 (Ctrl+Y)</button>
      <button id="resetView">重置视角</button>
    </div>
    <div class="autosave" id="saveIndicator">自动保存就绪 (localStorage)</div>
  </div>
  <div class="card">
    <label>2. 头部边界（区分真实颅顶 vs 头发最高点）</label>
    <div class="grid2 toolGroup">
      <button data-tool="anatomical_head_top" class="active">真实解剖学头顶</button>
      <button data-tool="visible_hair_apex">可见头发最高点</button>
      <button data-tool="head_top">兼容头顶(head_top)</button>
      <button data-tool="left_ear">左耳边界点</button>
      <button data-tool="right_ear">右耳边界点</button>
    </div>
    <label style="margin-top:8px;">3. 足部与接地边界（严禁将脚踝当脚底）</label>
    <div class="grid2 toolGroup">
      <button data-tool="ground_contact">地面接触点</button>
      <button data-tool="left_heel">左足跟</button>
      <button data-tool="right_heel">右足跟</button>
      <button data-tool="left_toe">左脚尖</button>
      <button data-tool="right_toe">右脚尖</button>
      <button data-tool="left_outsole_edge">左鞋底边界</button>
      <button data-tool="right_outsole_edge">右鞋底边界</button>
    </div>
    <label style="margin-top:8px;">4. 下肢骨骼参考点 & 多边形</label>
    <div class="grid3 toolGroup">
      <button data-tool="left_ankle">左脚踝</button>
      <button data-tool="right_ankle">右脚踝</button>
      <button data-tool="left_knee">左膝盖</button>
      <button data-tool="right_knee">右膝盖</button>
      <button data-tool="left_hip">左髋部</button>
      <button data-tool="right_hip">右髋部</button>
      <button data-tool="contour_polygon">人体轮廓</button>
      <button data-tool="visible_sole_contour">鞋底轮廓</button>
      <button data-tool="occlusion_region">遮挡区域</button>
    </div>
    <div class="grid3" style="margin-top:8px;">
      <button id="markOccluded" class="warn">标为【遮挡】</button>
      <button id="markCropped" class="warn">标为【裁切】</button>
      <button id="markUncertain" class="warn">【不可确定】</button>
    </div>
  </div>
  <div class="card">
    <label>5. 导入/导出 & 双人冲突对比</label>
    <div class="grid2">
      <button id="exportJson" class="good">导出 JSON</button>
      <button id="exportCsv" class="good">导出 CSV</button>
    </div>
    <label>导入已有标注 JSON（继续编辑）</label>
    <input type="file" id="importJson" accept=".json" />
    <label>载入另一标注员 JSON（可视化分歧 > 阈值）</label>
    <input type="file" id="peerJson" accept=".json" />
    <pre id="conflictBox" style="font-size:11px;max-height:110px;overflow:auto;margin:6px 0 0;color:#b91c1c;"></pre>
  </div>
  <div class="card">
    <label>实时关键点状态</label>
    <pre id="statusBox" style="font-size:10px;max-height:150px;overflow:auto;margin:4px 0 0;"></pre>
  </div>
</div>
<div id="viewport">
  <canvas id="canvas"></canvas>
  <div id="hud">未加载图片 | 缩放: 100% | 像素: (-, -)</div>
  <div id="loupeWrap">
    <canvas id="loupe" width="156" height="156"></canvas>
    <div style="font-size:10px;color:#334155;font-weight:700;margin-top:3px;">6× 高清像素放大镜</div>
  </div>
</div>
<script>
const LANDMARKS = [
  "head_top","left_heel","right_heel","left_toe","right_toe","ground_contact",
  "anatomical_head_top","visible_hair_apex","left_ear","right_ear",
  "left_ankle","right_ankle","left_knee","right_knee","left_hip","right_hip",
  "left_outsole_edge","right_outsole_edge"
];
const COLORS = {
  anatomical_head_top:"#dc2626", visible_hair_apex:"#f97316", head_top:"#ef4444",
  left_ear:"#a855f7", right_ear:"#9333ea", ground_contact:"#16a34a",
  left_heel:"#0284c7", right_heel:"#2563eb", left_toe:"#f59e0b", right_toe:"#d97706",
  left_outsole_edge:"#10b981", right_outsole_edge:"#059669",
  left_ankle:"#38bdf8", right_ankle:"#60a5fa", left_knee:"#ec4899", right_knee:"#db2777",
  left_hip:"#6366f1", right_hip:"#4f46e5"
};
const state = {
  img:null, imageId:"unnamed", scale:1, ox:0, oy:0, tool:"anatomical_head_top",
  landmarks: Object.fromEntries(LANDMARKS.map(k => [k, {x:null,y:null,visibility:"unlabeled",confidence:1.0}])),
  contour_polygon:[], visible_sole_contour:[], occlusion_regions:[],
  peerLandmarks:null, undoStack:[], redoStack:[]
};
const canvas = document.getElementById("canvas"), ctx = canvas.getContext("2d");
const loupe = document.getElementById("loupe"), lctx = loupe.getContext("2d");
function snapshot(){
  return JSON.stringify({
    landmarks: state.landmarks, contour_polygon: state.contour_polygon,
    visible_sole_contour: state.visible_sole_contour, occlusion_regions: state.occlusion_regions
  });
}
function pushUndo(){
  state.undoStack.push(snapshot());
  if(state.undoStack.length > 80) state.undoStack.shift();
  state.redoStack = [];
}
function autoSave(){
  try {
    localStorage.setItem("hv_annotator_v05_" + state.imageId, JSON.stringify(buildRecord()));
    document.getElementById("saveIndicator").textContent = "已自动保存 @ " + new Date().toLocaleTimeString();
  } catch(e){}
}
function resize(){ canvas.width = canvas.parentElement.clientWidth; canvas.height = canvas.parentElement.clientHeight; draw(); }
window.addEventListener("resize", resize);
function toImg(cx, cy){ return [(cx - state.ox)/state.scale, (cy - state.oy)/state.scale]; }
function drawLoupe(ix, iy){
  lctx.clearRect(0,0,156,156);
  lctx.fillStyle="#0f172a"; lctx.fillRect(0,0,156,156);
  if(!state.img) return;
  const r = 13; // 26x26 source patch -> 6x zoom into 156x156
  lctx.imageSmoothingEnabled = false;
  lctx.drawImage(state.img, ix - r, iy - r, r*2, r*2, 0, 0, 156, 156);
  lctx.strokeStyle="rgba(239,68,68,0.9)"; lctx.lineWidth=1;
  lctx.beginPath(); lctx.moveTo(78,0); lctx.lineTo(78,156); lctx.moveTo(0,78); lctx.lineTo(156,78); lctx.stroke();
}
function draw(){
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.save(); ctx.translate(state.ox, state.oy); ctx.scale(state.scale, state.scale);
  if(state.img) ctx.drawImage(state.img, 0, 0);
  const drawPoly = (pts, col) => {
    if(pts.length < 2) return;
    ctx.strokeStyle=col; ctx.lineWidth=2/state.scale; ctx.beginPath();
    pts.forEach((p,i)=> i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1])); ctx.stroke();
  };
  drawPoly(state.contour_polygon, "#06b6d4");
  drawPoly(state.visible_sole_contour, "#10b981");
  state.occlusion_regions.forEach(reg=> drawPoly(reg.polygon, "#f97316"));
  const thresh = parseFloat(document.getElementById("diffThresh").value)||8;
  const conflicts = [];
  for(const k of LANDMARKS){
    const pt = state.landmarks[k];
    if(pt.visibility==="visible" && pt.x!==null){
      ctx.fillStyle = COLORS[k] || "#fff"; ctx.beginPath(); ctx.arc(pt.x, pt.y, 4.5/state.scale, 0, Math.PI*2); ctx.fill();
      ctx.font = `${11/state.scale}px sans-serif`; ctx.fillText(k, pt.x + 6/state.scale, pt.y - 3/state.scale);
    }
    if(state.peerLandmarks && state.peerLandmarks[k]){
      const p2 = state.peerLandmarks[k];
      if(p2.visibility==="visible" && p2.x!==null){
        ctx.strokeStyle="#f43f5e"; ctx.lineWidth=1.8/state.scale;
        ctx.beginPath(); ctx.arc(p2.x, p2.y, 6/state.scale, 0, Math.PI*2); ctx.stroke();
        if(pt.visibility==="visible" && pt.x!==null){
          const d = Math.hypot(pt.x - p2.x, pt.y - p2.y);
          if(d > thresh){
            ctx.beginPath(); ctx.moveTo(pt.x, pt.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
            conflicts.push(`${k}: 偏差 ${d.toFixed(1)}px > ${thresh}px`);
          }
        } else { conflicts.push(`${k}: 可见性冲突 (${pt.visibility} vs visible)`); }
      } else if(pt.visibility==="visible"){ conflicts.push(`${k}: 可见性冲突 (visible vs ${p2.visibility})`); }
    }
  }
  ctx.restore();
  const visSummary = {};
  for(const k of LANDMARKS){ if(state.landmarks[k].visibility !== "unlabeled") visSummary[k] = state.landmarks[k]; }
  document.getElementById("statusBox").textContent = JSON.stringify(visSummary, null, 1);
  document.getElementById("conflictBox").textContent = conflicts.length ? ("发现分歧 ("+conflicts.length+"):\n" + conflicts.join("\n")) : (state.peerLandmarks ? "双人标注完全一致" : "");
}
document.querySelectorAll(".toolGroup button").forEach(btn=> btn.onclick = ()=>{
  document.querySelectorAll(".toolGroup button").forEach(b=>b.classList.remove("active"));
  btn.classList.add("active"); state.tool = btn.dataset.tool;
});
function applyNonVisible(vis){
  if(!LANDMARKS.includes(state.tool)) return;
  pushUndo();
  state.landmarks[state.tool] = {x:null, y:null, visibility:vis, confidence:parseFloat(document.getElementById("conf").value)||0.9};
  autoSave(); draw();
}
document.getElementById("markOccluded").onclick = ()=> applyNonVisible("occluded");
document.getElementById("markCropped").onclick = ()=> applyNonVisible("cropped_out_of_frame");
document.getElementById("markUncertain").onclick = ()=> applyNonVisible("uncertain_occluded");
function doUndo(){
  if(!state.undoStack.length) return;
  state.redoStack.push(snapshot());
  Object.assign(state, JSON.parse(state.undoStack.pop()));
  autoSave(); draw();
}
function doRedo(){
  if(!state.redoStack.length) return;
  state.undoStack.push(snapshot());
  Object.assign(state, JSON.parse(state.redoStack.pop()));
  autoSave(); draw();
}
document.getElementById("undoBtn").onclick = doUndo;
document.getElementById("redoBtn").onclick = doRedo;
window.addEventListener("keydown", e => {
  if((e.ctrlKey||e.metaKey) && e.key.toLowerCase()==="z"){ e.preventDefault(); doUndo(); }
  if((e.ctrlKey||e.metaKey) && e.key.toLowerCase()==="y"){ e.preventDefault(); doRedo(); }
});
document.getElementById("imgInput").onchange = e => {
  const f = e.target.files[0]; if(!f) return; state.imageId = f.name;
  const saved = localStorage.getItem("hv_annotator_v05_" + state.imageId);
  if(saved){ try { const rec = JSON.parse(saved); if(rec.landmarks) Object.assign(state.landmarks, rec.landmarks); } catch(_){} }
  const img = new Image(); img.onload = () => {
    state.img = img;
    state.scale = Math.min(canvas.width/img.width, canvas.height/img.height)*0.92;
    state.ox=(canvas.width-img.width*state.scale)/2; state.oy=(canvas.height-img.height*state.scale)/2;
    draw();
  };
  img.src = URL.createObjectURL(f);
};
document.getElementById("importJson").onchange = e => {
  const f = e.target.files[0]; if(!f) return;
  f.text().then(t => {
    const rec = JSON.parse(t);
    pushUndo();
    if(rec.landmarks) Object.assign(state.landmarks, rec.landmarks);
    if(rec.contour_polygon) state.contour_polygon = rec.contour_polygon;
    if(rec.visible_sole_contour) state.visible_sole_contour = rec.visible_sole_contour;
    if(rec.annotator_id) document.getElementById("annotatorId").value = rec.annotator_id;
    if(rec.person_id) document.getElementById("personId").value = rec.person_id;
    autoSave(); draw();
  });
};
document.getElementById("peerJson").onchange = e => {
  const f = e.target.files[0]; if(!f) return;
  f.text().then(t => { const rec = JSON.parse(t); state.peerLandmarks = rec.landmarks || null; draw(); });
};
document.getElementById("resetView").onclick = ()=>{
  if(!state.img) return;
  state.scale=Math.min(canvas.width/state.img.width,canvas.height/state.img.height)*0.92;
  state.ox=(canvas.width-state.img.width*state.scale)/2; state.oy=(canvas.height-state.img.height*state.scale)/2; draw();
};
let panning=false, sx=0, sy=0;
canvas.oncontextmenu = e => e.preventDefault();
canvas.onmousedown = e => {
  if(e.button===2){ panning=true; sx=e.clientX-state.ox; sy=e.clientY-state.oy; return; }
  if(!state.img) return;
  const r = canvas.getBoundingClientRect(); const [ix, iy] = toImg(e.clientX-r.left, e.clientY-r.top);
  pushUndo();
  if(LANDMARKS.includes(state.tool)){
    state.landmarks[state.tool] = {x:+ix.toFixed(2), y:+iy.toFixed(2), visibility:"visible", confidence:parseFloat(document.getElementById("conf").value)||0.95};
  } else if(state.tool==="contour_polygon"){ state.contour_polygon.push([+ix.toFixed(2), +iy.toFixed(2)]); }
  else if(state.tool==="visible_sole_contour"){ state.visible_sole_contour.push([+ix.toFixed(2), +iy.toFixed(2)]); }
  else if(state.tool==="occlusion_region"){
    if(!state.occlusion_regions.length) state.occlusion_regions.push({label:"partial", polygon:[], severity:"partial"});
    state.occlusion_regions[state.occlusion_regions.length-1].polygon.push([+ix.toFixed(2), +iy.toFixed(2)]);
  }
  autoSave(); draw();
};
canvas.onmousemove = e => {
  const r = canvas.getBoundingClientRect();
  if(panning){ state.ox=e.clientX-sx; state.oy=e.clientY-sy; draw(); return; }
  const [ix, iy] = toImg(e.clientX-r.left, e.clientY-r.top);
  document.getElementById("hud").textContent = `${state.imageId} | 缩放: ${(state.scale*100).toFixed(0)}% | 像素: (${ix.toFixed(1)}, ${iy.toFixed(1)}) | 工具: ${state.tool}`;
  drawLoupe(ix, iy);
};
window.onmouseup = ()=> panning=false;
canvas.onwheel = e => {
  e.preventDefault(); const r = canvas.getBoundingClientRect();
  const mx = e.clientX-r.left, my = e.clientY-r.top;
  const f = e.deltaY < 0 ? 1.15 : 0.87;
  const ns = Math.max(0.3, Math.min(16.0, state.scale*f));
  state.ox = mx - (mx - state.ox)*(ns/state.scale); state.oy = my - (my - state.oy)*(ns/state.scale);
  state.scale = ns; draw();
};
function buildRecord(){
  return {
    image_id: state.imageId, person_id: document.getElementById("personId").value,
    annotator_id: document.getElementById("annotatorId").value,
    source_type: "manual_human",
    version: parseInt(document.getElementById("version").value)||1,
    image_resolution: state.img ? [state.img.width, state.img.height] : [0,0],
    landmarks: state.landmarks, contour_polygon: state.contour_polygon,
    visible_sole_contour: state.visible_sole_contour,
    occlusion_regions: state.occlusion_regions,
    annotation_confidence: parseFloat(document.getElementById("conf").value)||0.95,
    timestamp_utc: new Date().toISOString()
  };
}
function download(name, text, mime){ const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([text],{type:mime})); a.download=name; a.click(); }
document.getElementById("exportJson").onclick = ()=> download(`${state.imageId}_hv_annotation_v05.json`, JSON.stringify(buildRecord(), null, 2), "application/json");
document.getElementById("exportCsv").onclick = ()=>{
  const rec = buildRecord();
  const cols = ["image_id","person_id","annotator_id","version", ...LANDMARKS.flatMap(k=>[k+"_x",k+"_y",k+"_vis"])];
  const vals = [rec.image_id, rec.person_id, rec.annotator_id, rec.version, ...LANDMARKS.flatMap(k=>[rec.landmarks[k].x??"", rec.landmarks[k].y??"", rec.landmarks[k].visibility])];
  download(`${state.imageId}_hv_annotation_v05.csv`, cols.join(",")+"\\n"+vals.join(","), "text/csv");
};
resize();
</script>
</body>
</html>
"""
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
    return html


class HeightVisionAnnotationTool:
    """High-level coordinator for Phase 05 manual 17-landmark pixel annotation, IAA, arbitration & consensus GT."""

    def __init__(self) -> None:
        self.store = AnnotationStore()

    def record_annotation(self, annotation: PersonAnnotation) -> PersonAnnotation:
        return self.store.add_or_update(annotation)

    def record_arbitration(self, arbitration: ArbitrationRecord) -> ArbitrationRecord:
        return self.store.add_arbitration(arbitration)

    def compare_two_annotators(
        self,
        annotator_a: str,
        annotator_b: str,
        adjudication_threshold_px: float = 8.0,
    ) -> Dict[str, Any]:
        return compare_annotators(
            self.store.latest_by_annotator(annotator_a),
            self.store.latest_by_annotator(annotator_b),
            adjudication_threshold_px=adjudication_threshold_px,
        )

    def build_consensus_for_instance(
        self,
        image_id: str,
        person_id: str,
        annotator_a: str,
        annotator_b: str,
        adjudication_threshold_px: float = 8.0,
    ) -> ConsensusGroundTruth:
        pa = self.store.get_latest(image_id, person_id, annotator_a)
        pb = self.store.get_latest(image_id, person_id, annotator_b)
        if pa is None or pb is None:
            raise KeyError(f"Missing annotation for ({image_id}, {person_id}) from {annotator_a} or {annotator_b}")
        arbs = self.store.get_arbitrations(image_id, person_id)
        return generate_consensus_ground_truth(pa, pb, arbitrations=arbs, adjudication_threshold_px=adjudication_threshold_px)

    def export_interactive_html(self, output_path: str) -> Path:
        build_standalone_html_annotator(output_path=output_path)
        return Path(output_path)

    def export_all(self, output_dir: str) -> Dict[str, str]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        j_path = self.store.export_json(str(out_dir / "annotations.json"))
        c_path = self.store.export_csv(str(out_dir / "annotations.csv"))
        h_path = self.export_interactive_html(str(out_dir / "heightvision_annotator.html"))
        return {
            "json": j_path.name,
            "csv": c_path.name,
            "html_ui": h_path.name,
        }
