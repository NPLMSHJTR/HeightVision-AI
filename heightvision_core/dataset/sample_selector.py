"""Phase 02.1 Attribute-Based Person Sample Selector & Visual Audit Sheet Generator.

Replaces unsafe fixed-index selection (e.g. `cutouts[0]`) with deterministic attribute-driven
filtering and grouping across:
  - Person bounding box & size
  - Instance segmentation mask & area
  - Body completeness ratio
  - Top / Bottom / Side image border contact
  - Standing posture classification
  - Keypoint visibility rate (plus head/feet visibility)

Partitions candidates into explicit benchmark groups (A-F) while PRESERVING edge-cropped and
non-standing subjects in their dedicated stress groups (never discarding hard samples!).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.schemas import BBox, HeadFootLocalization, PoseAnalysisResult, SegmentationResult


@dataclass
class CandidatePersonSample:
    """Single audited candidate person extracted from a source image."""
    candidate_id: str
    source_image_id: str
    source_image_path: str
    person_index: int
    bbox: BBox
    seg: SegmentationResult
    pose: PoseAnalysisResult
    head_foot: HeadFootLocalization
    completeness_ratio: float
    touches_top_border: bool
    touches_bottom_border: bool
    touches_side_border: bool
    standing_posture: str
    keypoint_visibility_rate: float
    quality_rank_score: float
    eligible_for_complete_standing: bool
    assigned_group: str  # A_complete_standing | B_edge_cropped | C_head_cropped | D_feet_cropped | E_non_standing | rejected_low_quality
    selection_reason: str
    rejection_reasons: List[str] = field(default_factory=list)
    # Runtime arrays (not serialized directly into JSON)
    image_bgr: Optional[np.ndarray] = field(default=None, repr=False)
    mask: Optional[np.ndarray] = field(default=None, repr=False)

    def to_audit_dict(self, crop_path: Optional[str] = None, mask_path: Optional[str] = None) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "source_image_id": self.source_image_id,
            "source_image_path": self.source_image_path,
            "person_index": self.person_index,
            "assigned_group": self.assigned_group,
            "eligible_for_complete_standing": bool(self.eligible_for_complete_standing),
            "quality_rank_score": round(float(self.quality_rank_score), 4),
            "selection_reason": self.selection_reason,
            "rejection_reasons": list(self.rejection_reasons),
            "bbox": self.bbox.to_dict(),
            "mask_area_px": int(self.seg.mask_area_px),
            "completeness_ratio": round(float(self.completeness_ratio), 4),
            "touches_top_border": bool(self.touches_top_border),
            "touches_bottom_border": bool(self.touches_bottom_border),
            "touches_side_border": bool(self.touches_side_border),
            "standing_posture": self.standing_posture,
            "keypoint_visibility_rate": round(float(self.keypoint_visibility_rate), 4),
            "head_visible": bool(self.pose.head_visible),
            "feet_visible": bool(self.pose.feet_visible),
            "head_top_xy": list(self.head_foot.head_top_xy) if self.head_foot.head_top_xy else None,
            "foot_bottom_xy": list(self.head_foot.foot_bottom_xy) if self.head_foot.foot_bottom_xy else None,
            "keypoints": {k: v.to_dict() for k, v in self.pose.keypoints.items()},
            "crop_image_path": crop_path,
            "mask_image_path": mask_path,
        }


class PersonSampleSelector:
    """Attribute-based selector that strictly separates complete standing people from cropped/non-standing stress cases."""

    def __init__(
        self,
        border_margin_px: int = 8,
        min_height_px: float = 220.0,
        min_mask_area_px: int = 6000,
        min_completeness: float = 0.85,
        min_kp_visibility: float = 0.70,
    ) -> None:
        self.border_margin_px = int(border_margin_px)
        self.min_height_px = float(min_height_px)
        self.min_mask_area_px = int(min_mask_area_px)
        self.min_completeness = float(min_completeness)
        self.min_kp_visibility = float(min_kp_visibility)

    def inspect_candidates(
        self,
        source_image_id: str,
        source_image_path: str,
        image_bgr: np.ndarray,
        boxes: List[BBox],
        masks: List[np.ndarray],
        segs: List[SegmentationResult],
        poses: List[PoseAnalysisResult],
        head_feet: List[HeadFootLocalization],
    ) -> List[CandidatePersonSample]:
        """Audit every candidate person in an image using all 8 mandated attributes."""
        h, w = image_bgr.shape[:2]
        m_px = self.border_margin_px
        candidates: List[CandidatePersonSample] = []

        for idx, (box, mask, seg, pose, hf) in enumerate(zip(boxes, masks, segs, poses, head_feet)):
            cid = f"{source_image_id}_cand_{idx + 1:02d}"
            ys, xs = np.where(mask > 0)
            mask_area = int(mask.sum()) if mask is not None else int(seg.mask_area_px)

            # Check BOTH mask and bbox proximity to all 4 image edges
            touches_top = bool(
                seg.touches_top_border
                or (box.y1 <= m_px)
                or (len(ys) > 0 and int(ys.min()) <= m_px)
            )
            touches_bottom = bool(
                seg.touches_bottom_border
                or (box.y2 >= h - 1 - m_px)
                or (len(ys) > 0 and int(ys.max()) >= h - 1 - m_px)
            )
            touches_side = bool(
                seg.touches_side_border
                or (box.x1 <= m_px)
                or (box.x2 >= w - 1 - m_px)
                or (len(xs) > 0 and (int(xs.min()) <= m_px or int(xs.max()) >= w - 1 - m_px))
            )

            kp_vis = float(np.clip(1.0 - pose.occlusion_ratio, 0.0, 1.0))
            comp = float(seg.completeness_ratio)
            if touches_side or touches_top or touches_bottom:
                comp = min(comp, 0.72)

            rej_reasons: List[str] = []
            if touches_side:
                rej_reasons.append("touches_side_border_edge_cropped")
            if touches_top:
                rej_reasons.append("touches_top_border_head_cropped")
            if touches_bottom:
                rej_reasons.append("touches_bottom_border_feet_cropped")
            if pose.posture != "standing_straight":
                rej_reasons.append(f"non_standing_posture({pose.posture})")
            if comp < self.min_completeness:
                rej_reasons.append(f"low_completeness({comp:.2f}<{self.min_completeness:.2f})")
            if kp_vis < self.min_kp_visibility:
                rej_reasons.append(f"low_keypoint_visibility({kp_vis:.2f}<{self.min_kp_visibility:.2f})")
            if not pose.head_visible:
                rej_reasons.append("head_keypoints_not_visible")
            if not pose.feet_visible:
                rej_reasons.append("feet_keypoints_not_visible")
            if box.height < self.min_height_px:
                rej_reasons.append(f"bbox_height_too_small({box.height:.1f}<{self.min_height_px:.1f})")
            if mask_area < self.min_mask_area_px:
                rej_reasons.append(f"mask_area_too_small({mask_area}<{self.min_mask_area_px})")

            eligible_complete = len(rej_reasons) == 0
            if eligible_complete:
                assigned_group = "A_complete_standing"
                sel_reason = (
                    f"passed_all_8_attributes(comp={comp:.2f}, kp_vis={kp_vis:.2f}, "
                    f"posture={pose.posture}, h={box.height:.0f}px, no_border_crop)"
                )
            elif touches_side:
                assigned_group = "B_edge_cropped"
                sel_reason = "preserved_in_group_B_edge_cropped_stress(" + ";".join(rej_reasons) + ")"
            elif touches_top:
                assigned_group = "C_head_cropped"
                sel_reason = "preserved_in_group_C_head_cropped_stress(" + ";".join(rej_reasons) + ")"
            elif touches_bottom:
                assigned_group = "D_feet_cropped"
                sel_reason = "preserved_in_group_D_feet_cropped_stress(" + ";".join(rej_reasons) + ")"
            elif pose.posture in ("sitting", "crouching", "leaning_bending", "tiptoe"):
                assigned_group = "E_non_standing"
                sel_reason = "preserved_in_group_E_non_standing_stress(" + ";".join(rej_reasons) + ")"
            else:
                assigned_group = "rejected_low_quality"
                sel_reason = "excluded_low_quality(" + ";".join(rej_reasons) + ")"

            rank_score = float(
                0.35 * comp
                + 0.35 * kp_vis
                + 0.15 * float(pose.mean_confidence)
                + 0.15 * min(1.0, mask_area / 45000.0)
            )
            if not eligible_complete:
                rank_score *= 0.5

            candidates.append(
                CandidatePersonSample(
                    candidate_id=cid,
                    source_image_id=source_image_id,
                    source_image_path=source_image_path,
                    person_index=idx,
                    bbox=box,
                    seg=seg,
                    pose=pose,
                    head_foot=hf,
                    completeness_ratio=comp,
                    touches_top_border=touches_top,
                    touches_bottom_border=touches_bottom,
                    touches_side_border=touches_side,
                    standing_posture=pose.posture,
                    keypoint_visibility_rate=kp_vis,
                    quality_rank_score=rank_score,
                    eligible_for_complete_standing=eligible_complete,
                    assigned_group=assigned_group,
                    selection_reason=sel_reason,
                    rejection_reasons=rej_reasons,
                    image_bgr=image_bgr,
                    mask=(mask > 0).astype(np.uint8) if mask is not None else None,
                )
            )

        return candidates

    @staticmethod
    def select_complete_standing(candidates: List[CandidatePersonSample]) -> List[CandidatePersonSample]:
        """Return ONLY verified complete-standing candidates sorted deterministically by quality score (NEVER index)."""
        elig = [c for c in candidates if c.eligible_for_complete_standing]
        elig.sort(key=lambda c: (-c.quality_rank_score, -c.keypoint_visibility_rate, c.candidate_id))
        return elig

    @staticmethod
    def select_by_group(candidates: List[CandidatePersonSample], group_name: str) -> List[CandidatePersonSample]:
        matched = [c for c in candidates if c.assigned_group == group_name]
        matched.sort(key=lambda c: (-c.quality_rank_score, c.candidate_id))
        return matched

    @staticmethod
    def save_candidate_audit_assets(
        candidates: List[CandidatePersonSample],
        audit_dir: Path,
    ) -> List[Dict[str, Any]]:
        """Persist cropped image, binary mask, keypoints, head/foot annotations, and selection reason per candidate."""
        crops_dir = audit_dir / "candidate_crops"
        masks_dir = audit_dir / "candidate_masks"
        crops_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)

        records: List[Dict[str, Any]] = []
        for c in candidates:
            crop_path_str: Optional[str] = None
            mask_path_str: Optional[str] = None
            if c.image_bgr is not None and c.mask is not None:
                h, w = c.image_bgr.shape[:2]
                x1 = max(0, int(round(c.bbox.x1)))
                y1 = max(0, int(round(c.bbox.y1)))
                x2 = min(w, int(round(c.bbox.x2)))
                y2 = min(h, int(round(c.bbox.y2)))
                if x2 > x1 and y2 > y1:
                    crop_p = crops_dir / f"{c.candidate_id}.png"
                    mask_p = masks_dir / f"{c.candidate_id}_mask.png"
                    cv2.imwrite(str(crop_p), c.image_bgr[y1:y2, x1:x2])
                    cv2.imwrite(str(mask_p), (c.mask[y1:y2, x1:x2] > 0).astype(np.uint8) * 255)
                    crop_path_str = str(crop_p)
                    mask_path_str = str(mask_p)
            records.append(c.to_audit_dict(crop_path=crop_path_str, mask_path=mask_path_str))

        (audit_dir / "candidate_selection_audit.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return records


def annotate_source_candidates(
    image_bgr: np.ndarray,
    candidates: List[CandidatePersonSample],
    title: str = "",
) -> np.ndarray:
    """Render an annotated source image showing EVERY candidate person and its Group A/B/C/D/E decision."""
    vis = image_bgr.copy()
    group_colors = {
        "A_complete_standing": (40, 185, 65),    # green
        "B_edge_cropped": (0, 145, 255),         # orange
        "C_head_cropped": (0, 60, 230),          # red
        "D_feet_cropped": (0, 60, 230),          # red
        "E_non_standing": (180, 50, 220),        # purple
        "rejected_low_quality": (120, 120, 120), # gray
    }
    for c in candidates:
        col = group_colors.get(c.assigned_group, (150, 150, 150))
        if c.mask is not None and c.mask.shape[:2] == vis.shape[:2]:
            overlay = vis.copy()
            overlay[c.mask > 0] = (0.65 * overlay[c.mask > 0] + 0.35 * np.array(col, dtype=np.float32)).astype(np.uint8)
            vis = overlay
        x1, y1, x2, y2 = int(c.bbox.x1), int(c.bbox.y1), int(c.bbox.x2), int(c.bbox.y2)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 3)
        for kp in c.pose.keypoints.values():
            if kp.visible and kp.confidence >= 0.30:
                cv2.circle(vis, (int(kp.x), int(kp.y)), 4, (255, 255, 0), -1)
        if c.head_foot.head_top_xy:
            cv2.circle(vis, (int(c.head_foot.head_top_xy[0]), int(c.head_foot.head_top_xy[1])), 6, (255, 255, 0), 2)
        if c.head_foot.foot_bottom_xy:
            cv2.circle(vis, (int(c.head_foot.foot_bottom_xy[0]), int(c.head_foot.foot_bottom_xy[1])), 6, (0, 255, 0), 2)

        tag1 = f"{c.candidate_id.split('_')[-1]}: {c.assigned_group}"
        tag2 = f"vis={c.keypoint_visibility_rate:.2f} {c.standing_posture[:10]} score={c.quality_rank_score:.2f}"
        ty = max(24, y1 + 20)
        cv2.rectangle(vis, (x1, ty - 18), (min(vis.shape[1] - 2, x1 + 310), ty + 24), (20, 25, 35), -1)
        cv2.putText(vis, tag1, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
        cv2.putText(vis, tag2, (x1 + 4, ty + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)

    if title:
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (15, 25, 45), -1)
        cv2.putText(vis, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def render_sample_audit_contact_sheet(
    source_panels: List[np.ndarray],
    scene_items: List[Dict[str, Any]],
    output_path: Path,
    cols: int = 4,
    tile_w: int = 400,
    tile_h: int = 300,
) -> Path:
    """Build a single visual audit contact sheet showing source candidate selection + every constructed test scene."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas_w = cols * tile_w

    # Row 0: Source candidate selection panels
    src_h = 380
    top_strip = np.full((src_h, canvas_w, 3), (24, 30, 42), dtype=np.uint8)
    if source_panels:
        slot_w = canvas_w // len(source_panels)
        for i, sp in enumerate(source_panels):
            sh, sw = sp.shape[:2]
            scale = min((slot_w - 16) / max(1, sw), (src_h - 16) / max(1, sh))
            nw, nh = max(1, int(sw * scale)), max(1, int(sh * scale))
            resized = cv2.resize(sp, (nw, nh), interpolation=cv2.INTER_AREA)
            ox = i * slot_w + (slot_w - nw) // 2
            oy = (src_h - nh) // 2
            top_strip[oy:oy + nh, ox:ox + nw] = resized

    # Grid rows: Constructed benchmark scenes
    n_rows = max(1, (len(scene_items) + cols - 1) // cols)
    grid = np.full((n_rows * tile_h, canvas_w, 3), (240, 243, 248), dtype=np.uint8)

    for idx, item in enumerate(scene_items):
        r, c = divmod(idx, cols)
        im = cv2.imread(str(item["image_path"]))
        if im is None:
            continue
        oh, ow = im.shape[:2]
        # Draw GT head, GT foot, and reference quad directly on thumbnail copy
        vis = im.copy()
        if item.get("reference_corners_xy"):
            pts = np.asarray(item["reference_corners_xy"], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, (0, 235, 255), 4, cv2.LINE_AA)
        for p_entry in item.get("persons_gt", []):
            if p_entry.get("gt_bbox_xyxy"):
                b = [int(v) for v in p_entry["gt_bbox_xyxy"]]
                cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (40, 210, 80), 3)
            if p_entry.get("gt_head_top_xy"):
                hx, hy = int(p_entry["gt_head_top_xy"][0]), max(4, int(p_entry["gt_head_top_xy"][1]))
                cv2.circle(vis, (hx, hy), 9, (255, 255, 0), -1)
            if p_entry.get("gt_foot_bottom_xy"):
                fx, fy = int(p_entry["gt_foot_bottom_xy"][0]), min(oh - 4, int(p_entry["gt_foot_bottom_xy"][1]))
                cv2.circle(vis, (fx, fy), 9, (0, 255, 0), -1)

        img_h_slot = tile_h - 56
        thumb = cv2.resize(vis, (tile_w - 8, img_h_slot), interpolation=cv2.INTER_AREA)
        x0, y0 = c * tile_w + 4, r * tile_h + 4
        grid[y0:y0 + img_h_slot, x0:x0 + tile_w - 8] = thumb

        # Caption bar
        cap_y = y0 + img_h_slot
        cv2.rectangle(grid, (x0, cap_y), (x0 + tile_w - 8, cap_y + 48), (22, 32, 50), -1)
        line1 = f"[{item.get('sample_group', '')[:12]}] {item.get('image_id', '')[:26]}"
        line2 = f"src={item.get('cutout_source', '')[:20]} | {item.get('condition', '')[:22]}"
        cv2.putText(grid, line1, (x0 + 6, cap_y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 235, 170), 1, cv2.LINE_AA)
        cv2.putText(grid, line2, (x0 + 6, cap_y + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 228, 240), 1, cv2.LINE_AA)

    # Header bar
    hdr = np.full((56, canvas_w, 3), (12, 22, 42), dtype=np.uint8)
    cv2.putText(
        hdr,
        "HeightVision AI Phase 02.1 — Visual Sample Selection & Benchmark Audit Contact Sheet",
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.90,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    sheet = np.vstack([hdr, top_strip, grid])
    cv2.imwrite(str(output_path), sheet)
    return output_path
