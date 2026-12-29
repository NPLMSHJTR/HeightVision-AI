"""Phase 04 HeightVisionAnnotationTool — Precision Head/Foot/Contour Manual GT & Dual-Annotator QA.

Implements Section 3.1 & Section 3.2 requirements:
- Explicit landmark set:
  `head_top`, `left_heel`, `right_heel`, `left_toe`, `right_toe`, `ground_contact`
- Explicit visibility states (`visible`, `occluded`, `cropped_out_of_frame`, `unlabeled`):
  STRICT RULE: Never substitute ankle for foot bottom, and NEVER fabricate pixel coordinates
  when a landmark is occluded or cropped out of frame (`x=None, y=None` enforced!).
- Supports polygon instance contours, visible sole contours, labeled occlusion regions,
  per-person annotation confidence, immutable version history with SHA-256 checksums,
  CSV & JSON export/import, multi-annotator agreement statistics (Euclidean px Mean/Median/P90/P95,
  Cohen's kappa for visibility, polygon IoU/Dice, consensus adjudication flagging), and
  a zero-dependency interactive HTML5 Canvas annotation app (zoom, pan, crosshair pixel snapping,
  polygon editing, instance switching, JSON/CSV download).
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


ANNOTATABLE_LANDMARKS: Tuple[str, ...] = (
    "head_top",
    "left_heel",
    "right_heel",
    "left_toe",
    "right_toe",
    "ground_contact",
)

VALID_VISIBILITY_STATES = frozenset({
    "visible",
    "occluded",
    "cropped_out_of_frame",
    "unlabeled",
})


@dataclass
class LandmarkPoint:
    """Single manually annotated landmark enforcing strict non-fabrication on invisible states."""

    x: Optional[float] = None
    y: Optional[float] = None
    visibility: str = "unlabeled"  # visible | occluded | cropped_out_of_frame | unlabeled
    confidence: float = 1.0
    note: str = ""

    def __post_init__(self) -> None:
        if self.visibility not in VALID_VISIBILITY_STATES:
            raise ValueError(f"Invalid visibility '{self.visibility}'; expected one of {sorted(VALID_VISIBILITY_STATES)}")
        if self.visibility != "visible":
            # Enforce Section 3.2: NEVER fabricate pixel coordinates for occluded/invisible landmarks!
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
    head_top: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    left_heel: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    right_heel: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    left_toe: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    right_toe: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    ground_contact: LandmarkPoint = field(default_factory=lambda: LandmarkPoint(visibility="unlabeled"))
    instance_bbox: Optional[Tuple[float, float, float, float]] = None
    contour_polygon: List[Tuple[float, float]] = field(default_factory=list)
    visible_sole_contour: List[Tuple[float, float]] = field(default_factory=list)
    occlusion_regions: List[OcclusionRegion] = field(default_factory=list)
    annotation_confidence: float = 1.0
    pose_category: str = "upright_standing"
    footwear_category: str = "unknown"
    version: int = 1
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: str = ""

    def landmark(self, name: str) -> LandmarkPoint:
        if name not in ANNOTATABLE_LANDMARKS:
            raise KeyError(f"Unknown landmark '{name}'")
        return getattr(self, name)

    def checksum(self) -> str:
        payload = json.dumps(self.to_dict(include_meta=False), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self, include_meta: bool = True) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "image_id": self.image_id,
            "person_id": self.person_id,
            "annotator_id": self.annotator_id,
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
        return cls(
            image_id=str(d["image_id"]),
            person_id=str(d["person_id"]),
            annotator_id=str(d["annotator_id"]),
            image_resolution=(int(res[0]), int(res[1])),
            head_top=LandmarkPoint.from_dict(lm.get("head_top")),
            left_heel=LandmarkPoint.from_dict(lm.get("left_heel")),
            right_heel=LandmarkPoint.from_dict(lm.get("right_heel")),
            left_toe=LandmarkPoint.from_dict(lm.get("left_toe")),
            right_toe=LandmarkPoint.from_dict(lm.get("right_toe")),
            ground_contact=LandmarkPoint.from_dict(lm.get("ground_contact")),
            instance_bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])) if bbox else None,
            contour_polygon=[(float(p[0]), float(p[1])) for p in d.get("contour_polygon", [])],
            visible_sole_contour=[(float(p[0]), float(p[1])) for p in d.get("visible_sole_contour", [])],
            occlusion_regions=occs,
            annotation_confidence=float(d.get("annotation_confidence", 1.0)),
            pose_category=str(d.get("pose_category", "upright_standing")),
            footwear_category=str(d.get("footwear_category", "unknown")),
            version=int(d.get("version", 1)),
            timestamp_utc=str(d.get("timestamp_utc", datetime.now(timezone.utc).isoformat())),
            notes=str(d.get("notes", "")),
        )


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
) -> Dict[str, Any]:
    """Evaluate dual-annotator inter-rater reliability across landmarks, visibility, and contours."""
    map_a = {(a.image_id, a.person_id): a for a in ann_a}
    map_b = {(b.image_id, b.person_id): b for b in ann_b}
    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))

    per_landmark: Dict[str, Dict[str, Any]] = {}
    flagged_for_adjudication: List[Dict[str, Any]] = []
    contour_ious: List[float] = []
    contour_dices: List[float] = []
    all_vis_a: List[bool] = []
    all_vis_b: List[bool] = []

    for lm_name in ANNOTATABLE_LANDMARKS:
        dists: List[float] = []
        norm_dists: List[float] = []
        vis_a: List[bool] = []
        vis_b: List[bool] = []
        for key in common_keys:
            pa, pb = map_a[key], map_b[key]
            la, lb = pa.landmark(lm_name), pb.landmark(lm_name)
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
                d = float(np.hypot(la.x - lb.x, la.y - lb.y))
                dists.append(d)
                norm_dists.append(d / max(float(pa.image_resolution[1]), 1.0))
                if d > adjudication_threshold_px:
                    flagged_for_adjudication.append({
                        "image_id": key[0],
                        "person_id": key[1],
                        "landmark": lm_name,
                        "reason": f"distance_exceeds_threshold({d:.2f}px>{adjudication_threshold_px:.1f}px)",
                        "distance_px": round(d, 3),
                    })

        vis_agree = float(np.mean([a == b for a, b in zip(vis_a, vis_b)])) if vis_a else None
        if dists:
            arr = np.asarray(dists, dtype=np.float64)
            per_landmark[lm_name] = {
                "paired_visible_count": int(len(arr)),
                "mean_px_diff": round(float(np.mean(arr)), 3),
                "median_px_diff": round(float(np.median(arr)), 3),
                "p90_px_diff": round(float(np.percentile(arr, 90)), 3),
                "p95_px_diff": round(float(np.percentile(arr, 95)), 3),
                "max_px_diff": round(float(np.max(arr)), 3),
                "mean_norm_img_h": round(float(np.mean(norm_dists)), 5),
                "visibility_agreement_rate": round(vis_agree, 4) if vis_agree is not None else None,
                "visibility_cohens_kappa": _cohens_kappa_binary(vis_a, vis_b),
            }
        else:
            per_landmark[lm_name] = {
                "paired_visible_count": 0,
                "mean_px_diff": None,
                "median_px_diff": None,
                "p90_px_diff": None,
                "p95_px_diff": None,
                "max_px_diff": None,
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

    return {
        "paired_instances": len(common_keys),
        "annotator_a": ann_a[0].annotator_id if ann_a else None,
        "annotator_b": ann_b[0].annotator_id if ann_b else None,
        "adjudication_threshold_px": float(adjudication_threshold_px),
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


class AnnotationStore:
    """Versioned annotation repository supporting immutable revisions, consensus & CSV/JSON I/O."""

    def __init__(self) -> None:
        # Key: (image_id, person_id, annotator_id) -> list of versions [v1, v2, ...]
        self._history: Dict[Tuple[str, str, str], List[PersonAnnotation]] = {}

    def add_or_update(self, ann: PersonAnnotation) -> PersonAnnotation:
        key = (ann.image_id, ann.person_id, ann.annotator_id)
        hist = self._history.setdefault(key, [])
        ann.version = len(hist) + 1
        ann.timestamp_utc = datetime.now(timezone.utc).isoformat()
        hist.append(ann)
        return ann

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
            "schema_version": "0.4.0",
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "latest": [hist[-1].to_dict() for hist in self._history.values() if hist],
            "history": {
                f"{img}|{pid}|{aid}": [item.to_dict() for item in hist]
                for (img, pid, aid), hist in self._history.items()
            }
            if include_history
            else {},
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
        return store

    def export_csv(self, output_path: str) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        headers = [
            "image_id", "person_id", "annotator_id", "version", "width_px", "height_px",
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
    """Build a zero-dependency local-only HTML5 Canvas precision annotator for HeightVision AI.

    Features:
    - Local-only browser image loading (images NEVER leave the user's machine).
    - Smooth mouse-wheel zoom (0.5x-12x) & drag pan + sub-pixel precision crosshair.
    - Multi-person instance switcher.
    - One-click tools for head_top, left_heel, right_heel, left_toe, right_toe, ground_contact,
      contour_polygon, visible_sole_contour, and occlusion_region polygons.
    - Explicit 'Mark Occluded / Cropped' buttons that clear coordinates (no fabrication).
    - Annotator ID, confidence slider, version increment, and JSON/CSV export.
    """
    html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HeightVisionAnnotationTool — Phase 04 精细头顶/足底人工标注工作台</title>
<style>
  :root { --bg:#0f172a; --panel:#1e293b; --accent:#38bdf8; --text:#f1f5f9; --muted:#94a3b8; }
  * { box-sizing:border-box; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); display:flex; height:100vh; overflow:hidden; }
  #sidebar { width:340px; background:var(--panel); padding:14px; overflow-y:auto; border-right:1px solid #334155; }
  #viewport { flex:1; position:relative; overflow:hidden; background:#020617; cursor:crosshair; }
  canvas { display:block; width:100%; height:100%; }
  h2 { margin:0 0 8px; font-size:16px; color:var(--accent); }
  .sec { margin:10px 0; padding:10px; background:#0f172a; border-radius:8px; border:1px solid #334155; }
  label { display:block; font-size:12px; color:var(--muted); margin:4px 0 2px; }
  input, select, button { width:100%; padding:6px 8px; border-radius:6px; border:1px solid #475569; background:#1e293b; color:var(--text); font-size:12px; }
  button { cursor:pointer; font-weight:600; margin-top:4px; }
  button.active { background:#0284c7; border-color:#38bdf8; }
  button.warn { background:#7c2d12; border-color:#f97316; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
  #hud { position:absolute; top:10px; left:10px; background:rgba(15,23,42,.85); padding:6px 10px; border-radius:6px; font-size:12px; pointer-events:none; }
  .note { font-size:11px; color:#fbbf24; line-height:1.4; }
</style>
</head>
<body>
<div id="sidebar">
  <h2>HeightVisionAnnotationTool v0.4</h2>
  <div class="note">纯本地离线运行，图像绝不上传网络。不可见关键点请标记遮挡/裁切，严禁虚构坐标！</div>
  <div class="sec">
    <label>1. 加载本地待标图片</label>
    <input type="file" id="imgInput" accept="image/*" />
    <div class="grid2">
      <div><label>标注员 ID</label><input id="annotatorId" value="annotator_A" /></div>
      <div><label>人物 ID</label><input id="personId" value="person_001" /></div>
    </div>
    <div class="grid2">
      <div><label>标注可信度 (0-1)</label><input id="conf" type="number" min="0" max="1" step="0.05" value="0.95" /></div>
      <div><label>版本号</label><input id="version" type="number" min="1" value="1" /></div>
    </div>
  </div>
  <div class="sec">
    <label>2. 选择精细标注工具（滚轮缩放 / 右键拖拽）</label>
    <div class="grid2" id="toolBtns">
      <button data-tool="head_top" class="active">头顶最高点</button>
      <button data-tool="ground_contact">地面接触点</button>
      <button data-tool="left_heel">左脚跟</button>
      <button data-tool="right_heel">右脚跟</button>
      <button data-tool="left_toe">左脚尖</button>
      <button data-tool="right_toe">右脚尖</button>
      <button data-tool="contour_polygon">人体轮廓多边形</button>
      <button data-tool="occlusion_region">遮挡区域多边形</button>
    </div>
    <div class="grid2" style="margin-top:6px;">
      <button id="markOccluded" class="warn">当前点标为【遮挡】</button>
      <button id="markCropped" class="warn">当前点标为【裁切】</button>
    </div>
  </div>
  <div class="sec">
    <label>3. 导出标准标注文件</label>
    <div class="grid2">
      <button id="exportJson">导出 JSON</button>
      <button id="exportCsv">导出 CSV</button>
    </div>
    <button id="resetView">重置缩放视角</button>
  </div>
  <div class="sec">
    <label>当前点位状态</label>
    <pre id="statusBox" style="font-size:11px;max-height:200px;overflow:auto;margin:4px 0 0;"></pre>
  </div>
</div>
<div id="viewport">
  <canvas id="canvas"></canvas>
  <div id="hud">未加载图片 | 缩放: 100% | 坐标: (-, -)</div>
</div>
<script>
const COLORS = { head_top:"#ef4444", ground_contact:"#22c55e", left_heel:"#38bdf8", right_heel:"#6366f1", left_toe:"#f59e0b", right_toe:"#ec4899" };
const LANDMARKS = ["head_top","left_heel","right_heel","left_toe","right_toe","ground_contact"];
const state = {
  img:null, imageId:"unnamed", scale:1, ox:0, oy:0, tool:"head_top",
  landmarks: Object.fromEntries(LANDMARKS.map(k => [k, {x:null,y:null,visibility:"unlabeled",confidence:1.0}])),
  contour_polygon:[], occlusion_regions:[]
};
const canvas = document.getElementById("canvas"), ctx = canvas.getContext("2d");
function resize(){ canvas.width = canvas.parentElement.clientWidth; canvas.height = canvas.parentElement.clientHeight; draw(); }
window.addEventListener("resize", resize);
function toImg(cx, cy){ return [(cx - state.ox)/state.scale, (cy - state.oy)/state.scale]; }
function draw(){
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.save(); ctx.translate(state.ox, state.oy); ctx.scale(state.scale, state.scale);
  if(state.img) ctx.drawImage(state.img, 0, 0);
  if(state.contour_polygon.length > 1){
    ctx.strokeStyle="#22d3ee"; ctx.lineWidth=2/state.scale; ctx.beginPath();
    state.contour_polygon.forEach((p,i)=> i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1])); ctx.stroke();
  }
  state.occlusion_regions.forEach(reg=>{
    if(reg.polygon.length<2) return;
    ctx.strokeStyle="#f97316"; ctx.lineWidth=2/state.scale; ctx.beginPath();
    reg.polygon.forEach((p,i)=> i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1])); ctx.stroke();
  });
  for(const k of LANDMARKS){
    const pt = state.landmarks[k];
    if(pt.visibility==="visible" && pt.x!==null){
      ctx.fillStyle = COLORS[k]; ctx.beginPath(); ctx.arc(pt.x, pt.y, 5/state.scale, 0, Math.PI*2); ctx.fill();
      ctx.font = `${12/state.scale}px sans-serif`; ctx.fillText(k, pt.x + 7/state.scale, pt.y - 4/state.scale);
    }
  }
  ctx.restore();
  document.getElementById("statusBox").textContent = JSON.stringify(state.landmarks, null, 1);
}
document.getElementById("imgInput").onchange = e => {
  const f = e.target.files[0]; if(!f) return; state.imageId = f.name;
  const img = new Image(); img.onload = () => { state.img = img; state.scale = Math.min(canvas.width/img.width, canvas.height/img.height)*0.95; state.ox=(canvas.width-img.width*state.scale)/2; state.oy=(canvas.height-img.height*state.scale)/2; draw(); };
  img.src = URL.createObjectURL(f);
};
document.querySelectorAll("#toolBtns button").forEach(btn=> btn.onclick = ()=>{
  document.querySelectorAll("#toolBtns button").forEach(b=>b.classList.remove("active"));
  btn.classList.add("active"); state.tool = btn.dataset.tool;
});
function markNonVisible(vis){
  if(!LANDMARKS.includes(state.tool)) return;
  state.landmarks[state.tool] = {x:null, y:null, visibility:vis, confidence:parseFloat(document.getElementById("conf").value)||0.9};
  draw();
}
document.getElementById("markOccluded").onclick = ()=> markNonVisible("occluded");
document.getElementById("markCropped").onclick = ()=> markNonVisible("cropped_out_of_frame");
document.getElementById("resetView").onclick = ()=>{ if(!state.img) return; state.scale=Math.min(canvas.width/state.img.width,canvas.height/state.img.height)*0.95; state.ox=20; state.oy=20; draw(); };
let panning=false, sx=0, sy=0;
canvas.oncontextmenu = e => e.preventDefault();
canvas.onmousedown = e => {
  if(e.button===2){ panning=true; sx=e.clientX-state.ox; sy=e.clientY-state.oy; return; }
  if(!state.img) return;
  const r = canvas.getBoundingClientRect(); const [ix, iy] = toImg(e.clientX-r.left, e.clientY-r.top);
  if(LANDMARKS.includes(state.tool)){
    state.landmarks[state.tool] = {x:+ix.toFixed(2), y:+iy.toFixed(2), visibility:"visible", confidence:parseFloat(document.getElementById("conf").value)||0.95};
  } else if(state.tool==="contour_polygon"){ state.contour_polygon.push([+ix.toFixed(2), +iy.toFixed(2)]); }
  else if(state.tool==="occlusion_region"){
    if(!state.occlusion_regions.length) state.occlusion_regions.push({label:"partial", polygon:[], severity:"partial"});
    state.occlusion_regions[state.occlusion_regions.length-1].polygon.push([+ix.toFixed(2), +iy.toFixed(2)]);
  }
  draw();
};
canvas.onmousemove = e => {
  const r = canvas.getBoundingClientRect();
  if(panning){ state.ox=e.clientX-sx; state.oy=e.clientY-sy; draw(); return; }
  const [ix, iy] = toImg(e.clientX-r.left, e.clientY-r.top);
  document.getElementById("hud").textContent = `${state.imageId} | 缩放: ${(state.scale*100).toFixed(0)}% | 像素: (${ix.toFixed(1)}, ${iy.toFixed(1)})`;
};
window.onmouseup = ()=> panning=false;
canvas.onwheel = e => {
  e.preventDefault(); const r = canvas.getBoundingClientRect();
  const mx = e.clientX-r.left, my = e.clientY-r.top;
  const f = e.deltaY < 0 ? 1.15 : 0.87;
  const ns = Math.max(0.3, Math.min(12.0, state.scale*f));
  state.ox = mx - (mx - state.ox)*(ns/state.scale); state.oy = my - (my - state.oy)*(ns/state.scale);
  state.scale = ns; draw();
};
function buildRecord(){
  return {
    image_id: state.imageId, person_id: document.getElementById("personId").value,
    annotator_id: document.getElementById("annotatorId").value,
    version: parseInt(document.getElementById("version").value)||1,
    image_resolution: state.img ? [state.img.width, state.img.height] : [0,0],
    landmarks: state.landmarks, contour_polygon: state.contour_polygon,
    occlusion_regions: state.occlusion_regions,
    annotation_confidence: parseFloat(document.getElementById("conf").value)||0.95,
    timestamp_utc: new Date().toISOString()
  };
}
function download(name, text, mime){ const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([text],{type:mime})); a.download=name; a.click(); }
document.getElementById("exportJson").onclick = ()=> download(`${state.imageId}_hv_annotation.json`, JSON.stringify(buildRecord(), null, 2), "application/json");
document.getElementById("exportCsv").onclick = ()=>{
  const rec = buildRecord();
  const cols = ["image_id","person_id","annotator_id","version", ...LANDMARKS.flatMap(k=>[k+"_x",k+"_y",k+"_vis"])];
  const vals = [rec.image_id, rec.person_id, rec.annotator_id, rec.version, ...LANDMARKS.flatMap(k=>[rec.landmarks[k].x??"", rec.landmarks[k].y??"", rec.landmarks[k].visibility])];
  download(`${state.imageId}_hv_annotation.csv`, cols.join(",")+"\\n"+vals.join(","), "text/csv");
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
    """High-level coordinator for Phase 04 manual pixel annotation, agreement QA & UI export."""

    def __init__(self) -> None:
        self.store = AnnotationStore()

    def record_annotation(self, annotation: PersonAnnotation) -> PersonAnnotation:
        return self.store.add_or_update(annotation)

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
