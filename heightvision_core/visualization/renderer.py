"""Multi-layer overlay renderer, perspective rectification comparison, and multi-person charts.

Supports 6 independently toggleable human layers + Reference & Perspective overlays:
1. Original image
2. Person bounding boxes
3. Human segmentation masks
4. Skeleton keypoints & anatomical links
5. Head-crown / hair-outer & left/right foot ground-contact markers
6. Final height measurement lines & dual-mode tags
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.pipeline import PipelineArtifacts
from heightvision_core.pose.pose_estimator import COCO17_SKELETON


PERSON_PALETTE: List[Tuple[int, int, int]] = [
    (255, 160, 40),   # Blue-orange BGR
    (80, 220, 120),   # Emerald
    (220, 90, 240),   # Magenta
    (60, 200, 255),   # Gold
    (255, 110, 110),  # Sky-coral
    (180, 255, 100),  # Lime
]


@dataclass
class LayerConfig:
    show_original: bool = True
    show_bbox: bool = True
    show_mask: bool = True
    show_skeleton: bool = True
    show_head_foot: bool = True
    show_measurement: bool = True
    show_reference: bool = True
    show_perspective: bool = False
    mask_alpha: float = 0.35


def render_multilayer_overlay(
    image_bgr: np.ndarray,
    artifacts: PipelineArtifacts,
    layers: Optional[LayerConfig] = None,
) -> np.ndarray:
    """Render toggleable multi-layer diagnostic visualization directly onto BGR canvas."""
    cfg = layers or LayerConfig()
    h, w = image_bgr.shape[:2]
    canvas = image_bgr.copy() if cfg.show_original else np.full((h, w, 3), 24, dtype=np.uint8)

    # Perspective auxiliary lines (horizon, vertical structural lines)
    if cfg.show_perspective and artifacts.geometry is not None:
        geo = artifacts.geometry
        for x1, y1, x2, y2 in geo.vertical_lines_sample[:16]:
            cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (255, 220, 90), 1, cv2.LINE_AA)
        for x1, y1, x2, y2 in geo.horizontal_lines_sample[:16]:
            cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (140, 240, 255), 1, cv2.LINE_AA)
        if geo.horizon_line_y is not None and 0 <= geo.horizon_line_y < h:
            hy = int(round(geo.horizon_line_y))
            cv2.line(canvas, (0, hy), (w - 1, hy), (0, 215, 255), 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"Horizon y={hy}px | Pitch={geo.estimated_pitch_deg or 0.0:.1f}deg",
                (12, max(22, hy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 215, 255),
                2,
                cv2.LINE_AA,
            )

    # Layer 3: Human instance segmentation masks
    if cfg.show_mask:
        overlay = canvas.copy()
        for idx, mask in enumerate(artifacts.masks):
            if mask is None or mask.shape[:2] != (h, w):
                continue
            color = PERSON_PALETTE[idx % len(PERSON_PALETTE)]
            overlay[mask > 0] = color
            contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color, 2, cv2.LINE_AA)
        canvas = cv2.addWeighted(overlay, cfg.mask_alpha, canvas, 1.0 - cfg.mask_alpha, 0)

    # Reference objects overlay
    if cfg.show_reference:
        for ref in artifacts.references:
            if ref.corners_xy and len(ref.corners_xy) == 4:
                pts = np.asarray(ref.corners_xy, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts], True, (0, 255, 255), 2, cv2.LINE_AA)
                tl = (int(pts[0, 0, 0]), max(18, int(pts[0, 0, 1]) - 8))
                label = f"REF:{ref.object_type} ({ref.known_height_cm or 0:.1f}cm)"
                cv2.putText(canvas, label, tl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2, cv2.LINE_AA)

    for idx, p_out in enumerate(artifacts.frame_result.persons):
        color = PERSON_PALETTE[idx % len(PERSON_PALETTE)]
        box = artifacts.boxes[idx]
        pose = artifacts.poses[idx]
        hf = artifacts.head_feet[idx]

        # Layer 2: Bounding Box
        if cfg.show_bbox:
            cv2.rectangle(canvas, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), color, 2)
            cv2.putText(
                canvas,
                f"{p_out.person_id} ({box.confidence:.2f})",
                (int(box.x1), max(18, int(box.y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                2,
                cv2.LINE_AA,
            )

        # Layer 4: Skeleton Keypoints & Bones
        if cfg.show_skeleton:
            kps = pose.keypoints
            for a, b in COCO17_SKELETON:
                ka, kb = kps.get(a), kps.get(b)
                if ka and kb and ka.confidence >= 0.25 and kb.confidence >= 0.25:
                    cv2.line(canvas, (int(ka.x), int(ka.y)), (int(kb.x), int(kb.y)), (240, 240, 240), 2, cv2.LINE_AA)
            for kp in kps.values():
                if kp.confidence >= 0.25:
                    cv2.circle(canvas, (int(kp.x), int(kp.y)), 4, (50, 255, 50), -1, cv2.LINE_AA)

        # Layer 5: Head Crown / Hair Outer & Left/Right Foot Ground Contact
        if cfg.show_head_foot:
            if hf.hair_outer_top_xy is not None:
                cv2.circle(canvas, (int(hf.hair_outer_top_xy[0]), int(hf.hair_outer_top_xy[1])), 5, (180, 180, 255), 1, cv2.LINE_AA)
            if hf.head_top_xy is not None:
                hx, hy = int(hf.head_top_xy[0]), int(hf.head_top_xy[1])
                cv2.drawMarker(canvas, (hx, hy), (0, 60, 255), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
                cv2.circle(canvas, (hx, hy), 5, (0, 60, 255), -1, cv2.LINE_AA)
            for fpt, tag in [(hf.left_foot_xy, "L"), (hf.right_foot_xy, "R")]:
                if fpt is not None:
                    cv2.circle(canvas, (int(fpt[0]), int(fpt[1])), 5, (255, 80, 0), -1, cv2.LINE_AA)
            if hf.foot_bottom_xy is not None:
                fx, fy = int(hf.foot_bottom_xy[0]), int(hf.foot_bottom_xy[1])
                cv2.drawMarker(canvas, (fx, fy), (255, 50, 50), cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)

        # Layer 6: Final Height Measurement Line & Dual-Mode Tag
        if cfg.show_measurement and hf.head_top_xy is not None and hf.foot_bottom_xy is not None:
            mx = int(min(w - 18, box.x2 + 12))
            y_top = int(hf.head_top_xy[1])
            y_bot = int(hf.foot_bottom_xy[1])
            line_col = (0, 230, 120) if p_out.measurement_mode == "reference_calibrated" else (
                (0, 180, 255) if p_out.measurement_mode == "ai_visual_estimation" else (0, 0, 255)
            )
            cv2.line(canvas, (mx, y_top), (mx, y_bot), line_col, 2, cv2.LINE_AA)
            cv2.line(canvas, (mx - 8, y_top), (mx + 8, y_top), line_col, 2, cv2.LINE_AA)
            cv2.line(canvas, (mx - 8, y_bot), (mx + 8, y_bot), line_col, 2, cv2.LINE_AA)
            # Horizontal guide dashes from head & foot to measurement bar
            cv2.line(canvas, (int(hf.head_top_xy[0]), y_top), (mx, y_top), line_col, 1, cv2.LINE_AA)
            cv2.line(canvas, (int(hf.foot_bottom_xy[0]), y_bot), (mx, y_bot), line_col, 1, cv2.LINE_AA)

            mode_tag = "CAL" if p_out.measurement_mode == "reference_calibrated" else (
                "AI-EST" if p_out.measurement_mode == "ai_visual_estimation" else "REJ"
            )
            h_str = f"{p_out.estimated_height_cm:.1f}cm" if p_out.estimated_height_cm is not None else "N/A"
            txt = f"[{mode_tag}] {h_str}"
            ty = int(np.clip(0.5 * (y_top + y_bot), 24, h - 12))
            tx = max(6, min(w - 175, mx - 165 if mx > w - 180 else mx + 6))
            cv2.rectangle(canvas, (tx - 3, ty - 16), (tx + 168, ty + 6), (20, 20, 20), -1)
            cv2.putText(canvas, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.50, line_col, 2, cv2.LINE_AA)

    return canvas


def render_perspective_comparison(
    image_bgr: np.ndarray,
    artifacts: PipelineArtifacts,
) -> np.ndarray:
    """Side-by-side comparison: Original + Perspective Auxiliary Lines vs Perspective-Rectified View."""
    left = render_multilayer_overlay(
        image_bgr,
        artifacts,
        LayerConfig(
            show_original=True,
            show_bbox=False,
            show_mask=False,
            show_skeleton=False,
            show_head_foot=True,
            show_measurement=False,
            show_reference=True,
            show_perspective=True,
        ),
    )
    right = (
        artifacts.rectified_image_bgr.copy()
        if artifacts.rectified_image_bgr is not None
        else image_bgr.copy()
    )
    geo = artifacts.geometry
    pitch = geo.estimated_pitch_deg if (geo and geo.estimated_pitch_deg is not None) else 0.0
    roll = geo.estimated_roll_deg if (geo and geo.estimated_roll_deg is not None) else 0.0
    rect_flag = "Rectified" if (geo and geo.perspective_rectification_applied) else "Unchanged (Low Tilt)"

    cv2.rectangle(left, (0, 0), (left.shape[1], 34), (15, 20, 30), -1)
    cv2.putText(
        left,
        f"Original + Perspective Lines | Pitch={pitch:.1f}deg Roll={roll:.1f}deg",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 230, 120),
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(right, (0, 0), (right.shape[1], 34), (15, 20, 30), -1)
    cv2.putText(
        right,
        f"Perspective View: {rect_flag} | Intrinsics={'Calibrated' if (geo and geo.has_real_intrinsics) else 'Uncalibrated Prior'}",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (120, 255, 180),
        1,
        cv2.LINE_AA,
    )
    return np.hstack([left, right])


def render_multi_person_chart(
    multi_comparison: Dict[str, object],
    width: int = 860,
    height: int = 380,
) -> np.ndarray:
    """Render dual panel chart (Vertical Bar Chart + Horizontal Silhouette Height Comparison) via OpenCV."""
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    ranking = multi_comparison.get("ranking", []) if isinstance(multi_comparison, dict) else []
    unit = str(multi_comparison.get("unit", "cm")) if isinstance(multi_comparison, dict) else "cm"
    is_real = bool(multi_comparison.get("is_real_metric_ranking", False)) if isinstance(multi_comparison, dict) else False

    title = (
        "Multi-Person Calibrated Height Ranking (cm)"
        if is_real
        else "Multi-Person RELATIVE Image Height (px - NOT Real Height!)"
    )
    title_col = (100, 255, 160) if is_real else (80, 200, 255)
    cv2.putText(canvas, title, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, title_col, 2, cv2.LINE_AA)

    if not ranking:
        cv2.putText(canvas, "No persons to compare.", (24, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
        return canvas

    max_val = max(float(item.get("value") or 1.0) for item in ranking) * 1.15
    # Left half: Vertical bar chart
    base_y = height - 55
    top_y = 60
    usable_h = base_y - top_y
    n = len(ranking)
    col_w = min(80, max(28, (width // 2 - 50) // max(1, n) - 14))
    for i, item in enumerate(ranking[:6]):
        val = float(item.get("value") or 0.0)
        bar_h = int(round((val / max(1e-5, max_val)) * usable_h))
        x1 = 36 + i * (col_w + 16)
        x2 = x1 + col_w
        color = PERSON_PALETTE[i % len(PERSON_PALETTE)]
        cv2.rectangle(canvas, (x1, base_y - bar_h), (x2, base_y), color, -1)
        cv2.putText(canvas, f"{val:.1f}{unit}", (x1, max(top_y - 4, base_y - bar_h - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(item.get("person_id", ""))[-4:], (x1 + 2, base_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 210, 210), 1, cv2.LINE_AA)

    # Right half: Horizontal comparison bars + pairwise diffs
    rx0 = width // 2 + 20
    bar_max_w = width - rx0 - 110
    for i, item in enumerate(ranking[:6]):
        val = float(item.get("value") or 0.0)
        bw = int(round((val / max(1e-5, max_val)) * bar_max_w))
        y1 = 72 + i * 44
        color = PERSON_PALETTE[i % len(PERSON_PALETTE)]
        cv2.putText(canvas, f"#{item.get('rank')} {item.get('person_id')}", (rx0, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (rx0, y1 + 2), (rx0 + bw, y1 + 20), color, -1)
        cv2.putText(canvas, f"{val:.1f} {unit}", (rx0 + bw + 8, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    return canvas
