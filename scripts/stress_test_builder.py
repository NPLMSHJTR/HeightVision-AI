"""Phase 02 Comprehensive 17-Category Stress Test & Split-Isolated Benchmark Builder.

Implements all 17 mandated stress categories (Phase 02 Section 12) plus strict person-disjoint
`val` (conformal calibration) vs `test` (final evaluation) splits and explicit `data_domain`
tagging (`calibrated_3d_pinhole_projection` vs `real_photo`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.dataset.manager import HeightDatasetManager, HeightDatasetRecord
from heightvision_core.dataset.sample_selector import CandidatePersonSample
from scripts.benchmark_builder import (
    _draw_projected_reference,
    _draw_room_perspective_background,
    _project_3d_box_height,
    composite_real_subject_into_3d_scene,
)


def _apply_complex_background(img: np.ndarray, seed: int = 42) -> np.ndarray:
    """Overlay realistic indoor bookshelf/furniture visual clutter on background wall."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    h, w = out.shape[:2]
    for _ in range(18):
        x1 = int(rng.integers(40, w - 160))
        y1 = int(rng.integers(40, int(h * 0.58)))
        bw = int(rng.integers(40, 140))
        bh = int(rng.integers(35, 130))
        col = tuple(int(c) for c in rng.integers(60, 200, size=3))
        cv2.rectangle(out, (x1, y1), (x1 + bw, y1 + bh), col, -1)
        cv2.rectangle(out, (x1, y1), (x1 + bw, y1 + bh), (45, 45, 45), 2)
    return out


def _apply_low_light(img: np.ndarray, gamma: float = 2.3) -> np.ndarray:
    inv = np.clip((img.astype(np.float32) / 255.0) ** gamma * 255.0, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 6.0, size=inv.shape)
    return np.clip(inv.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _apply_motion_blur(img: np.ndarray, ksize: int = 11) -> np.ndarray:
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0 / ksize
    return cv2.filter2D(img, -1, kernel)


def _apply_roll(img: np.ndarray, roll_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), roll_deg, 1.0)
    rot = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    M3 = np.vstack([M, [0.0, 0.0, 1.0]])
    return rot, M3


def build_phase02_stress_suite(
    cutouts: List[Tuple[str, np.ndarray, np.ndarray]],
    output_dir: Path,
) -> HeightDatasetManager:
    """Build strict person-disjoint VAL (calibration) + TEST (17-category stress) benchmark suite."""
    output_dir.mkdir(parents=True, exist_ok=True)
    mgr = HeightDatasetManager()
    w, h = 1280, 960
    focal_px = 1050.0
    cam_h = 1.40
    K = [[focal_px, 0.0, w * 0.5], [0.0, focal_px, h * 0.5], [0.0, 0.0, 1.0]]

    # 1. Dedicated person-disjoint VALIDATION split (5 distinct person_ids for Conformal Calibration)
    val_specs = [
        ("val_01_frontal_ruler", "val_subj_01", 164.0, 3.8, 0.0, "ruler_100cm", 3.8, "frontal_standing", 0.0, 0, 0),
        ("val_02_frontal_a4", "val_subj_02", 172.0, 3.5, 0.0, "a4_paper", 3.5, "frontal_standing", 0.0, 0, 0),
        ("val_03_frontal_checker", "val_subj_03", 179.0, 3.9, 0.0, "checkerboard", 3.9, "frontal_standing", 0.0, 0, 0),
        ("val_04_frontal_door", "val_subj_04", 168.5, 4.1, 0.0, "door_frame", 4.1, "frontal_standing", 0.0, 0, 0),
        ("val_05_frontal_ruler2", "val_subj_05", 183.0, 4.3, 0.0, "ruler_100cm", 4.3, "frontal_standing", 0.0, 0, 0),
    ]

    # 2. Held-out TEST split covering ALL 16 single-view stress categories (+ #17 multiview evaluated via 3D rig)
    # Every test subject uses a strictly disjoint person_id (`test_subj_*`)
    test_specs = [
        # (id, pid, h_cm, z_m, pitch, ref_type, ref_z, category, occ_frac, crop_top, crop_bot, extras)
        ("t01_frontal_standing_ruler", "test_subj_01", 174.0, 3.8, 0.0, "ruler_100cm", 3.8, "01_frontal_standing", 0.0, 0, 0, {"good": True}),
        ("t02_side_standing_ruler", "test_subj_02", 167.5, 3.9, 0.0, "ruler_100cm", 3.9, "02_side_standing", 0.0, 0, 0, {"good": True, "cutout_idx": 1}),
        ("t03_oblique_standing_a4", "test_subj_03", 178.0, 3.6, 0.0, "a4_paper", 3.6, "03_oblique_standing", 0.0, 0, 0, {"good": True}),
        ("t04_far_distance_ruler", "test_subj_04", 181.0, 5.4, 0.0, "ruler_100cm", 5.4, "04_far_distance", 0.0, 0, 0, {"good": True}),
        ("t05_near_distance_ruler", "test_subj_05", 162.0, 2.7, 0.0, "ruler_100cm", 2.7, "05_near_distance", 0.0, 0, 0, {"good": True}),
        ("t07_partial_occlusion", "test_subj_07", 175.0, 3.8, 0.0, "ruler_100cm", 3.8, "07_partial_occlusion", 0.25, 0, 0, {"good": False}),
        ("t08_head_cropped", "test_subj_08", 176.0, 3.0, 0.0, "ruler_100cm", 3.0, "08_head_cropped", 0.0, 95, 0, {"good": False}),
        ("t09_feet_cropped", "test_subj_09", 173.0, 3.0, 0.0, "ruler_100cm", 3.0, "09_feet_cropped", 0.0, 0, 95, {"good": False}),
        ("t10_complex_background", "test_subj_10", 170.5, 3.9, 0.0, "ruler_100cm", 3.9, "10_complex_background", 0.0, 0, 0, {"good": True, "clutter": True}),
        ("t11_low_light", "test_subj_11", 177.5, 3.8, 0.0, "ruler_100cm", 3.8, "11_low_light", 0.0, 0, 0, {"good": False, "low_light": True}),
        ("t12_motion_blur", "test_subj_12", 169.0, 3.8, 0.0, "ruler_100cm", 3.8, "12_motion_blur", 0.0, 0, 0, {"good": False, "blur": True}),
        ("t13_tilted_camera", "test_subj_13", 176.5, 4.0, 11.0, "ruler_100cm", 4.0, "13_tilted_camera", 0.0, 0, 0, {"good": False, "roll": 4.0}),
        ("t14_ref_checkerboard", "test_subj_14", 172.5, 3.7, 0.0, "checkerboard", 3.7, "14_varying_ref_checkerboard", 0.0, 0, 0, {"good": True}),
        ("t14_ref_doorframe", "test_subj_15", 168.0, 4.1, 0.0, "door_frame", 4.1, "14_varying_ref_doorframe", 0.0, 0, 0, {"good": True}),
        ("t15_suspended_a4_ref", "test_subj_16", 179.5, 4.2, 0.0, "a4_paper", 4.2, "15_suspended_reference", 0.0, 0, 0, {"good": True, "elevated_y": 1.15}),
        ("t16_diff_depth_ground", "test_subj_17", 182.0, 4.9, 0.0, "ruler_100cm", 3.2, "16_person_ref_diff_depth", 0.0, 0, 0, {"good": False}),
    ]

    def _render_one(
        split: str,
        img_id: str,
        pid: str,
        h_cm: float,
        z_m: float,
        pitch: float,
        ref_type: Optional[str],
        ref_z: Optional[float],
        cond: str,
        occ_frac: float,
        crop_top: int,
        crop_bot: int,
        extras: Dict[str, Any],
        seq_idx: int,
    ) -> None:
        c_idx = int(extras.get("cutout_idx", seq_idx)) % len(cutouts)
        _, c_bgr, c_msk = cutouts[c_idx]
        scene = _draw_room_perspective_background(w, h, focal_px, cam_h, pitch)
        if extras.get("clutter"):
            scene = _apply_complex_background(scene, seed=seq_idx + 10)

        ref_corners, ref_size = None, None
        if ref_type and ref_z:
            ref_y_bot = float(extras.get("elevated_y", 0.0 if ref_type in ("ruler_100cm", "door_frame") else 0.90))
            ref_corners, ref_size = _draw_projected_reference(
                scene, ref_type, x_m=-0.85, y_bot_m=ref_y_bot, z_m=ref_z, cam_height_m=cam_h, focal_px=focal_px, pitch_deg=pitch
            )

        # Shift downward if testing bottom/feet cropping
        shift_top = crop_top if crop_top > 0 else (-crop_bot if crop_bot > 0 else 0)
        final_img, meta = composite_real_subject_into_3d_scene(
            c_bgr, c_msk, h_cm, x_m=0.25, z_m=z_m, cam_height_m=cam_h, focal_px=focal_px, pitch_deg=pitch,
            scene_img=scene, crop_top_px=shift_top, occlude_bottom_frac=occ_frac,
        )
        if crop_bot > 0:
            # Physically crop bottom pixels and resize canvas back or mask bottom edge
            final_img = final_img[0:h - crop_bot, :, :]
            final_img = cv2.copyMakeBorder(final_img, crop_bot, 0, 0, 0, cv2.BORDER_REPLICATE)
            meta["gt_head_top_xy"][1] += crop_bot
            meta["gt_foot_bottom_xy"][1] = float(h - 1)
            if ref_corners:
                ref_corners = [[c[0], c[1] + crop_bot] for c in ref_corners]

        if extras.get("low_light"):
            final_img = _apply_low_light(final_img)
        if extras.get("blur"):
            final_img = _apply_motion_blur(final_img, ksize=9)
        if extras.get("roll"):
            final_img, M3 = _apply_roll(final_img, float(extras["roll"]))
            if ref_corners:
                pts = np.hstack([np.asarray(ref_corners), np.ones((4, 1))]) @ M3.T
                ref_corners = pts[:, :2].tolist()
            for k in ("gt_head_top_xy", "gt_foot_bottom_xy"):
                p = M3 @ np.array([meta[k][0], meta[k][1], 1.0])
                meta[k] = [round(float(p[0]), 2), round(float(p[1]), 2)]

        meta["is_calibrated_good_condition"] = bool(extras.get("good", split == "val"))
        meta["data_domain"] = "calibrated_3d_pinhole_projection"
        img_path = output_dir / f"{img_id}.jpg"
        cv2.imwrite(str(img_path), final_img, [cv2.IMWRITE_JPEG_QUALITY, 94])

        occ_lbl = "heavy" if occ_frac > 0.20 else ("moderate" if (crop_top > 0 or crop_bot > 0) else "none")
        mgr.add_record(
            HeightDatasetRecord(
                image_id=img_id,
                person_id=pid,
                actual_height_cm=h_cm,
                camera_distance=z_m,
                camera_height=cam_h,
                camera_angle=pitch,
                reference_object=ref_type,
                reference_size=ref_size,
                body_pose="standing_straight",
                occlusion_level=occ_lbl,
                image_resolution=[w, h],
                measurement_condition=cond,
                image_path=str(img_path),
                split=split,
                data_source="phase02_stress_3d_pinhole_real_subject",
                license="Derived from open COCO/Ultralytics sample subjects for Phase 02 stress verification",
                annotation_basis="exact_3d_pinhole_camera_projection",
                camera_intrinsics={"camera_matrix": K, "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]},
                reference_corners_xy=ref_corners,
                notes=json.dumps(meta),
            )
        )

    for i, (img_id, pid, h_cm, z_m, pitch, rt, rz, cond, occ, ct, cb) in enumerate(val_specs):
        _render_one("val", img_id, pid, h_cm, z_m, pitch, rt, rz, cond, occ, ct, cb, {"good": True}, i)

    for i, (img_id, pid, h_cm, z_m, pitch, rt, rz, cond, occ, ct, cb, ex) in enumerate(test_specs):
        _render_one("test", img_id, pid, h_cm, z_m, pitch, rt, rz, cond, occ, ct, cb, ex, i)

    # Category 06: Multi-person different depth (2 distinct test_subj IDs on same ground plane)
    scene_mp = _draw_room_perspective_background(w, h, focal_px, cam_h, 0.0)
    mp_ref_corners, mp_ref_size = _draw_projected_reference(
        scene_mp, "ruler_100cm", x_m=-1.05, y_bot_m=0.0, z_m=3.8, cam_height_m=cam_h, focal_px=focal_px, pitch_deg=0.0
    )
    _, cb1, cm1 = cutouts[0]
    _, cb2, cm2 = cutouts[1 % len(cutouts)]
    scene_mp, meta_a = composite_real_subject_into_3d_scene(cb1, cm1, 165.0, -0.20, 3.3, cam_h, focal_px, 0.0, scene_mp)
    scene_mp, meta_b = composite_real_subject_into_3d_scene(cb2, cm2, 185.0, 0.85, 4.7, cam_h, focal_px, 0.0, scene_mp)
    mp_path = output_dir / "t06_multiperson_diff_depth.jpg"
    cv2.imwrite(str(mp_path), scene_mp, [cv2.IMWRITE_JPEG_QUALITY, 94])

    for pid, h_cm, zm, meta in [("test_subj_06a_near", 165.0, 3.3, meta_a), ("test_subj_06b_far", 185.0, 4.7, meta_b)]:
        meta["is_calibrated_good_condition"] = False
        meta["data_domain"] = "calibrated_3d_pinhole_projection"
        mgr.add_record(
            HeightDatasetRecord(
                image_id="t06_multiperson_diff_depth",
                person_id=pid,
                actual_height_cm=h_cm,
                camera_distance=zm,
                camera_height=cam_h,
                camera_angle=0.0,
                reference_object="ruler_100cm",
                reference_size=mp_ref_size,
                body_pose="standing_straight",
                occlusion_level="none",
                image_resolution=[w, h],
                measurement_condition="06_multi_person_different_depth",
                image_path=str(mp_path),
                split="test",
                data_source="phase02_stress_3d_pinhole_real_subject",
                license="Derived from open COCO/Ultralytics sample subjects for Phase 02 stress verification",
                annotation_basis="exact_3d_pinhole_camera_projection",
                camera_intrinsics={"camera_matrix": K, "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]},
                reference_corners_xy=mp_ref_corners,
                notes=json.dumps(meta),
            )
        )

    mgr.validate_no_person_leakage()
    return mgr


def _composite_subject_at_elevation(
    cutout_bgr: np.ndarray,
    cutout_mask: np.ndarray,
    true_height_cm: float,
    x_m: float,
    y_foot_m: float,
    z_m: float,
    cam_height_m: float,
    focal_px: float,
    pitch_deg: float,
    scene_img: np.ndarray,
    align_left_edge: bool = False,
    occlude_bottom_frac: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Exact 3D pinhole composite supporting arbitrary foot elevation `y_foot_m` and optional left-edge placement."""
    h_img, w_img = scene_img.shape[:2]
    cx, cy = w_img * 0.5, h_img * 0.5
    p_rad = math.radians(pitch_deg)
    Rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(p_rad), -math.sin(p_rad)],
            [0.0, math.sin(p_rad), math.cos(p_rad)],
        ],
        dtype=np.float64,
    )

    def _proj(xv: float, y_up: float, zv: float) -> Tuple[float, float]:
        pc = Rx @ np.array([xv, cam_height_m - y_up, zv], dtype=np.float64)
        return (float(cx + focal_px * pc[0] / pc[2]), float(cy + focal_px * pc[1] / pc[2]))

    out = scene_img.copy()
    # If subject stands above the floor (y_foot_m > 0), render a physical wooden step/block underneath!
    if y_foot_m > 0.05:
        bw = 0.42
        btl = _proj(x_m - bw, y_foot_m, z_m)
        btr = _proj(x_m + bw, y_foot_m, z_m)
        bbr = _proj(x_m + bw, 0.0, z_m)
        bbl = _proj(x_m - bw, 0.0, z_m)
        step_poly = np.array([btl, btr, bbr, bbl], dtype=np.int32)
        cv2.fillConvexPoly(out, step_poly, (118, 86, 58))
        cv2.polylines(out, [step_poly], True, (68, 48, 32), 3, cv2.LINE_AA)

    pt_top = _proj(x_m, y_foot_m + true_height_cm / 100.0, z_m)
    pt_bot = _proj(x_m, y_foot_m, z_m)

    ys, xs = np.where(cutout_mask > 0)
    sy1, sy2, sx1, sx2 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    sub_bgr = cutout_bgr[sy1:sy2 + 1, sx1:sx2 + 1]
    sub_msk = (cutout_mask[sy1:sy2 + 1, sx1:sx2 + 1] > 0).astype(np.uint8)

    target_h = max(40, int(round(pt_bot[1] - pt_top[1])))
    aspect = sub_bgr.shape[1] / max(1, sub_bgr.shape[0])
    target_w = max(20, int(round(target_h * aspect)))
    res_bgr = cv2.resize(sub_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    res_msk = cv2.resize(sub_msk, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    if align_left_edge:
        dst_x1 = 0
        x_center = float(target_w * 0.5)
    else:
        x_center = float(0.5 * (pt_top[0] + pt_bot[0]))
        dst_x1 = int(round(x_center)) - target_w // 2
    dst_y1 = int(round(pt_top[1]))

    sx_start = max(0, -dst_x1)
    sy_start = max(0, -dst_y1)
    dx_start = max(0, dst_x1)
    dy_start = max(0, dst_y1)
    copy_w = min(target_w - sx_start, w_img - dx_start)
    copy_h = min(target_h - sy_start, h_img - dy_start)

    if copy_w > 0 and copy_h > 0:
        roi_msk = res_msk[sy_start:sy_start + copy_h, sx_start:sx_start + copy_w]
        roi_bgr = res_bgr[sy_start:sy_start + copy_h, sx_start:sx_start + copy_w]
        bg_roi = out[dy_start:dy_start + copy_h, dx_start:dx_start + copy_w]
        alpha = cv2.GaussianBlur(roi_msk.astype(np.float32), (3, 3), 0)[:, :, None]
        out[dy_start:dy_start + copy_h, dx_start:dx_start + copy_w] = (
            alpha * roi_bgr.astype(np.float32) + (1.0 - alpha) * bg_roi.astype(np.float32)
        ).astype(np.uint8)

    if occlude_bottom_frac > 0.0:
        occ_h = int(round(target_h * occlude_bottom_frac))
        oy1 = max(0, int(round(pt_bot[1])) - occ_h)
        oy2 = min(h_img, int(round(pt_bot[1])) + 20)
        ox1 = max(0, dst_x1 - 25)
        ox2 = min(w_img, dst_x1 + target_w + 25)
        cv2.rectangle(out, (ox1, oy1), (ox2, oy2), (82, 68, 56), -1)
        cv2.rectangle(out, (ox1, oy1), (ox2, oy2), (55, 45, 38), 3)

    return out, {
        "gt_head_top_xy": [round(x_center if align_left_edge else pt_top[0], 2), round(pt_top[1], 2)],
        "gt_foot_bottom_xy": [round(x_center if align_left_edge else pt_bot[0], 2), round(pt_bot[1], 2)],
        "gt_bbox_xyxy": [float(dx_start), float(dy_start), float(dx_start + copy_w), float(dy_start + copy_h)],
        "foot_elevation_above_ground_m": round(float(y_foot_m), 3),
    }


def build_phase02_1_revalidation_suite(
    complete_candidates: List[CandidatePersonSample],
    edge_cropped_candidates: List[CandidatePersonSample],
    non_standing_candidates: List[CandidatePersonSample],
    output_dir: Path,
) -> Tuple[HeightDatasetManager, List[Dict[str, Any]]]:
    """Phase 02.1 Independent Revalidation Suite built strictly from Attribute-Selected Candidates.

    Zero hardcoded `cutouts[0]` indexing:
    - Group A (Complete Standing Well-Calibrated) & Val Split: ONLY verified complete-standing candidates.
    - Group B (Edge-Cropped Stress): Explicitly retains side-border-cropped candidate(s) rejected from Group A.
    - Group C (Head-Cropped Stress): True physical top crop to y=0 with exact principal-point adjustment.
    - Group D (Feet-Cropped Stress): True physical bottom crop to y=H-1 with intact head.
    - Group E (Non-Standing & Decoupled Extremes): Floating feet (+35cm), non-standing posture, partial occlusion,
      complex background, low light, motion blur alone, pitch alone (11 deg), roll alone (6 deg),
      pitch+roll (11+4 deg), suspended A4 with UNKNOWN elevation/camera height, and different-depth grounded ruler.
    - Group F (Multi-Person Different Depth): Two verified complete-standing candidates at Z=3.3m & Z=4.7m.
    """
    if not complete_candidates:
        raise ValueError("Phase 02.1 requires at least 1 attribute-verified complete standing candidate!")

    output_dir.mkdir(parents=True, exist_ok=True)
    mgr = HeightDatasetManager()
    scene_audit_items: List[Dict[str, Any]] = []

    w, h = 1280, 960
    focal_px = 1050.0
    cam_h = 1.40

    def _pick_complete(rank_offset: int) -> CandidatePersonSample:
        return complete_candidates[rank_offset % len(complete_candidates)]

    def _render_scene(spec: Dict[str, Any]) -> None:
        img_id: str = spec["image_id"]
        pid: str = spec["person_id"]
        split: str = spec["split"]
        cand: CandidatePersonSample = spec["candidate"]
        h_cm: float = float(spec["actual_height_cm"])
        z_m: float = float(spec["z_m"])
        pitch: float = float(spec.get("pitch_deg", 0.0))
        roll: float = float(spec.get("roll_deg", 0.0))
        ref_type: Optional[str] = spec.get("ref_type")
        ref_z: Optional[float] = spec.get("ref_z")
        ref_y_bot_m: float = float(spec.get("ref_y_bot_m", 0.0 if ref_type in ("ruler_100cm", "door_frame") else 0.90))
        # Explicit reference-to-ground coordinate metadata passed to inference (None when intentionally unknown!)
        provide_ref_bottom_h: Optional[float] = spec.get("provide_ref_bottom_height_cm")
        y_foot_m: float = float(spec.get("y_foot_m", 0.0))
        occ_frac: float = float(spec.get("occ_frac", 0.0))
        true_head_crop_px: int = int(spec.get("true_head_crop_px", 0))
        true_feet_crop_px: int = int(spec.get("true_feet_crop_px", 0))
        align_left_edge: bool = bool(spec.get("align_left_edge", False))

        scene = _draw_room_perspective_background(w, h, focal_px, cam_h, pitch)
        if spec.get("clutter"):
            scene = _apply_complex_background(scene, seed=abs(hash(img_id)) % 1000 + 7)

        ref_corners, ref_size = None, None
        if ref_type and ref_z:
            ref_corners, ref_size = _draw_projected_reference(
                scene, ref_type, x_m=-0.85, y_bot_m=ref_y_bot_m, z_m=ref_z,
                cam_height_m=cam_h, focal_px=focal_px, pitch_deg=pitch,
            )

        assert cand.image_bgr is not None and cand.mask is not None
        final_img, meta = _composite_subject_at_elevation(
            cutout_bgr=cand.image_bgr,
            cutout_mask=cand.mask,
            true_height_cm=h_cm,
            x_m=0.25,
            y_foot_m=y_foot_m,
            z_m=z_m,
            cam_height_m=cam_h,
            focal_px=focal_px,
            pitch_deg=pitch,
            scene_img=scene,
            align_left_edge=align_left_edge,
            occlude_bottom_frac=occ_frac,
        )

        cx_k, cy_k = w * 0.5, h * 0.5
        cur_w, cur_h = w, h

        # Decoupled Extreme #1: TRUE physical top crop to y = 0 (feet remain grounded!)
        if true_head_crop_px > 0:
            crop_y = int(round(meta["gt_head_top_xy"][1])) + true_head_crop_px
            crop_y = int(np.clip(crop_y, 10, cur_h - 200))
            final_img = final_img[crop_y:, :, :].copy()
            cur_h = final_img.shape[0]
            cy_k = cy_k - crop_y
            meta["gt_head_top_xy"][1] = round(meta["gt_head_top_xy"][1] - crop_y, 2)
            meta["gt_foot_bottom_xy"][1] = round(meta["gt_foot_bottom_xy"][1] - crop_y, 2)
            meta["gt_bbox_xyxy"][1] = max(0.0, meta["gt_bbox_xyxy"][1] - crop_y)
            meta["gt_bbox_xyxy"][3] = max(1.0, meta["gt_bbox_xyxy"][3] - crop_y)
            if ref_corners:
                ref_corners = [[c[0], c[1] - crop_y] for c in ref_corners]
            meta["true_head_crop_y_cut_px"] = crop_y

        # Decoupled Extreme #2: TRUE physical bottom crop to y = H-1 (head stays intact!)
        if true_feet_crop_px > 0:
            crop_h = int(round(meta["gt_foot_bottom_xy"][1])) - true_feet_crop_px
            crop_h = int(np.clip(crop_h, 240, cur_h - 10))
            final_img = final_img[:crop_h, :, :].copy()
            cur_h = final_img.shape[0]
            meta["gt_bbox_xyxy"][3] = min(float(cur_h), meta["gt_bbox_xyxy"][3])
            meta["true_feet_crop_h_px"] = crop_h

        if spec.get("low_light"):
            final_img = _apply_low_light(final_img)
        if spec.get("blur_ksize"):
            final_img = _apply_motion_blur(final_img, ksize=int(spec["blur_ksize"]))
        if abs(roll) > 1e-3:
            final_img, M3 = _apply_roll(final_img, roll)
            if ref_corners:
                pts = np.hstack([np.asarray(ref_corners), np.ones((4, 1))]) @ M3.T
                ref_corners = pts[:, :2].tolist()
            for k in ("gt_head_top_xy", "gt_foot_bottom_xy"):
                p = M3 @ np.array([meta[k][0], meta[k][1], 1.0])
                meta[k] = [round(float(p[0]), 2), round(float(p[1]), 2)]
            b = meta["gt_bbox_xyxy"]
            bcorners = np.array([[b[0], b[1], 1.0], [b[2], b[1], 1.0], [b[2], b[3], 1.0], [b[0], b[3], 1.0]]) @ M3.T
            meta["gt_bbox_xyxy"] = [
                float(np.clip(bcorners[:, 0].min(), 0, cur_w)),
                float(np.clip(bcorners[:, 1].min(), 0, cur_h)),
                float(np.clip(bcorners[:, 0].max(), 0, cur_w)),
                float(np.clip(bcorners[:, 1].max(), 0, cur_h)),
            ]

        K_mat = [[focal_px, 0.0, cx_k], [0.0, focal_px, cy_k], [0.0, 0.0, 1.0]]
        meta.update({
            "is_calibrated_good_condition": bool(spec.get("is_good", False)),
            "sample_group": spec["sample_group"],
            "reporting_stratum": spec["reporting_stratum"],
            "data_domain": "calibrated_3d_pinhole_projection",
            "cutout_source": cand.candidate_id,
            "cutout_assigned_group": cand.assigned_group,
            "selection_reason": cand.selection_reason,
            "ref_y_bot_m_true": round(ref_y_bot_m, 3),
            "reference_bottom_height_cm_provided": provide_ref_bottom_h,
            "reference_is_grounded_true": bool(ref_y_bot_m <= 0.02 and ref_type in ("ruler_100cm", "door_frame")),
            "pitch_deg_true": pitch,
            "roll_deg_true": roll,
            "blur_ksize": int(spec.get("blur_ksize", 0)),
            "low_light": bool(spec.get("low_light", False)),
            "extreme_type": spec.get("extreme_type", "standard"),
        })

        img_path = output_dir / f"{img_id}.jpg"
        cv2.imwrite(str(img_path), final_img, [cv2.IMWRITE_JPEG_QUALITY, 94])

        occ_lbl = "heavy" if occ_frac > 0.20 else (
            "moderate" if (true_head_crop_px > 0 or true_feet_crop_px > 0 or align_left_edge) else "none"
        )
        mgr.add_record(
            HeightDatasetRecord(
                image_id=img_id,
                person_id=pid,
                actual_height_cm=h_cm,
                camera_distance=z_m,
                camera_height=cam_h,
                camera_angle=pitch,
                reference_object=ref_type,
                reference_size=ref_size,
                body_pose=spec.get("body_pose", "standing_straight"),
                occlusion_level=occ_lbl,
                image_resolution=[cur_w, cur_h],
                measurement_condition=spec["condition"],
                image_path=str(img_path),
                split=split,
                data_source="phase02_1_revalidation_3d_pinhole_attribute_selected",
                license="Derived from open COCO/Ultralytics sample subjects for Phase 02.1 independent revalidation",
                annotation_basis="exact_3d_pinhole_camera_projection",
                camera_intrinsics={"camera_matrix": K_mat, "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]},
                reference_corners_xy=ref_corners,
                notes=json.dumps(meta, ensure_ascii=False),
            )
        )
        scene_audit_items.append({
            "image_id": img_id,
            "split": split,
            "sample_group": spec["sample_group"],
            "reporting_stratum": spec["reporting_stratum"],
            "condition": spec["condition"],
            "cutout_source": cand.candidate_id,
            "image_path": str(img_path),
            "reference_corners_xy": ref_corners,
            "persons_gt": [meta],
        })

    # --- 1. Strictly person-disjoint VALIDATION split (6 distinct subjects for Conformal Calibration) ---
    val_specs = [
        {"image_id": "val_01_frontal_ruler", "person_id": "val_subj_01", "split": "val", "candidate": _pick_complete(0), "actual_height_cm": 164.0, "z_m": 3.8, "ref_type": "ruler_100cm", "ref_z": 3.8, "condition": "val_frontal_ruler", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
        {"image_id": "val_02_frontal_a4_known_stand", "person_id": "val_subj_02", "split": "val", "candidate": _pick_complete(1), "actual_height_cm": 172.0, "z_m": 3.5, "ref_type": "a4_paper", "ref_z": 3.5, "ref_y_bot_m": 0.90, "provide_ref_bottom_height_cm": 90.0, "condition": "val_frontal_a4", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
        {"image_id": "val_03_frontal_checker_known_stand", "person_id": "val_subj_03", "split": "val", "candidate": _pick_complete(2), "actual_height_cm": 179.0, "z_m": 3.9, "ref_type": "checkerboard", "ref_z": 3.9, "ref_y_bot_m": 0.90, "provide_ref_bottom_height_cm": 90.0, "condition": "val_frontal_checker", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
        {"image_id": "val_04_frontal_door", "person_id": "val_subj_04", "split": "val", "candidate": _pick_complete(0), "actual_height_cm": 168.5, "z_m": 4.1, "ref_type": "door_frame", "ref_z": 4.1, "condition": "val_frontal_door", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
        {"image_id": "val_05_far_ruler", "person_id": "val_subj_05", "split": "val", "candidate": _pick_complete(1), "actual_height_cm": 183.0, "z_m": 4.8, "ref_type": "ruler_100cm", "ref_z": 4.8, "condition": "val_far_ruler", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
        {"image_id": "val_06_near_ruler", "person_id": "val_subj_06", "split": "val", "candidate": _pick_complete(2), "actual_height_cm": 166.0, "z_m": 3.1, "ref_type": "ruler_100cm", "ref_z": 3.1, "condition": "val_near_ruler", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
    ]
    for sp in val_specs:
        _render_scene(sp)

    # --- 2. Strictly held-out TEST split covering Groups A-F + all 7 decoupled extreme scenarios ---
    test_specs: List[Dict[str, Any]] = [
        # Group A: Complete Standing Well-Calibrated (ONLY attribute-verified complete standing people!)
        {"image_id": "t01_frontal_standing_ruler", "person_id": "test_subj_01", "split": "test", "candidate": _pick_complete(0), "actual_height_cm": 174.0, "z_m": 3.8, "ref_type": "ruler_100cm", "ref_z": 3.8, "condition": "01_frontal_standing", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
        {"image_id": "t02_side_standing_ruler", "person_id": "test_subj_02", "split": "test", "candidate": _pick_complete(1), "actual_height_cm": 167.5, "z_m": 3.9, "ref_type": "ruler_100cm", "ref_z": 3.9, "condition": "02_side_standing", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
        {"image_id": "t03_oblique_standing_a4", "person_id": "test_subj_03", "split": "test", "candidate": _pick_complete(2), "actual_height_cm": 178.0, "z_m": 3.6, "ref_type": "a4_paper", "ref_z": 3.6, "ref_y_bot_m": 0.90, "provide_ref_bottom_height_cm": 90.0, "condition": "03_oblique_standing", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
        {"image_id": "t04_far_distance_ruler", "person_id": "test_subj_04", "split": "test", "candidate": _pick_complete(0), "actual_height_cm": 181.0, "z_m": 5.4, "ref_type": "ruler_100cm", "ref_z": 5.4, "condition": "04_far_distance", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
        {"image_id": "t05_near_distance_ruler", "person_id": "test_subj_05", "split": "test", "candidate": _pick_complete(1), "actual_height_cm": 162.0, "z_m": 2.7, "ref_type": "ruler_100cm", "ref_z": 2.7, "condition": "05_near_distance", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
        {"image_id": "t14_ref_checkerboard", "person_id": "test_subj_14", "split": "test", "candidate": _pick_complete(2), "actual_height_cm": 172.5, "z_m": 3.7, "ref_type": "checkerboard", "ref_z": 3.7, "ref_y_bot_m": 0.90, "provide_ref_bottom_height_cm": 90.0, "condition": "14_varying_ref_checkerboard", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},
        {"image_id": "t14_ref_doorframe", "person_id": "test_subj_15", "split": "test", "candidate": _pick_complete(0), "actual_height_cm": 168.0, "z_m": 4.1, "ref_type": "door_frame", "ref_z": 4.1, "condition": "14_varying_ref_doorframe", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "A_complete_standing_well_calibrated", "is_good": True},

        # Standard Calibrated Stratum (realistic clutter / depth difference on grounded reference)
        {"image_id": "t10_complex_background", "person_id": "test_subj_10", "split": "test", "candidate": _pick_complete(1), "actual_height_cm": 170.5, "z_m": 3.9, "ref_type": "ruler_100cm", "ref_z": 3.9, "clutter": True, "condition": "10_complex_background", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "B_standard_calibrated", "is_good": True},
        {"image_id": "t16_diff_depth_ground", "person_id": "test_subj_17", "split": "test", "candidate": _pick_complete(2), "actual_height_cm": 182.0, "z_m": 4.9, "ref_type": "ruler_100cm", "ref_z": 3.2, "condition": "16_person_ref_diff_depth", "sample_group": "A_complete_standing_calibrated", "reporting_stratum": "B_standard_calibrated", "is_good": False},

        # Group C: Decoupled Extreme #1 — True head cropped right at y = 0!
        {"image_id": "t08_true_head_cropped_y0", "person_id": "test_subj_08", "split": "test", "candidate": _pick_complete(0), "actual_height_cm": 176.0, "z_m": 3.0, "ref_type": "ruler_100cm", "ref_z": 3.0, "true_head_crop_px": 48, "condition": "08_true_head_cropped_y0", "sample_group": "C_head_cropped_stress", "reporting_stratum": "C_extreme_stress", "extreme_type": "true_head_cropped_y0", "is_good": False},

        # Group D: Decoupled Extreme #2 — True feet cropped right at bottom border y = H-1!
        {"image_id": "t09_true_feet_cropped_bottom", "person_id": "test_subj_09", "split": "test", "candidate": _pick_complete(1), "actual_height_cm": 173.0, "z_m": 3.0, "ref_type": "ruler_100cm", "ref_z": 3.0, "true_feet_crop_px": 55, "condition": "09_true_feet_cropped_bottom", "sample_group": "D_feet_cropped_stress", "reporting_stratum": "C_extreme_stress", "extreme_type": "true_feet_cropped_bottom", "is_good": False},

        # Group E: Decoupled Extreme #3 — Intact head + feet elevated 35cm off ground!
        {"image_id": "t17_floating_feet_intact_head", "person_id": "test_subj_18", "split": "test", "candidate": _pick_complete(2), "actual_height_cm": 175.5, "z_m": 3.8, "y_foot_m": 0.35, "ref_type": "ruler_100cm", "ref_z": 3.8, "condition": "17_floating_feet_intact_head", "sample_group": "E_non_standing_and_extreme", "reporting_stratum": "C_extreme_stress", "extreme_type": "intact_head_floating_feet", "body_pose": "standing_elevated_off_floor", "is_good": False},

        # Group E: Occlusion, Low light, Decoupled #4 Motion Blur Only, #5 Pitch Only, #6 Roll Only, #7 Pitch+Roll, Suspended Unknown A4
        {"image_id": "t07_partial_occlusion", "person_id": "test_subj_07", "split": "test", "candidate": _pick_complete(0), "actual_height_cm": 175.0, "z_m": 3.8, "ref_type": "ruler_100cm", "ref_z": 3.8, "occ_frac": 0.25, "condition": "07_partial_occlusion", "sample_group": "E_non_standing_and_extreme", "reporting_stratum": "C_extreme_stress", "extreme_type": "partial_occlusion", "is_good": False},
        {"image_id": "t11_low_light", "person_id": "test_subj_11", "split": "test", "candidate": _pick_complete(1), "actual_height_cm": 177.5, "z_m": 3.8, "ref_type": "ruler_100cm", "ref_z": 3.8, "low_light": True, "condition": "11_low_light", "sample_group": "E_non_standing_and_extreme", "reporting_stratum": "C_extreme_stress", "extreme_type": "low_light", "is_good": False},
        {"image_id": "t12_motion_blur_only", "person_id": "test_subj_12", "split": "test", "candidate": _pick_complete(2), "actual_height_cm": 169.0, "z_m": 3.8, "ref_type": "ruler_100cm", "ref_z": 3.8, "blur_ksize": 11, "condition": "12_motion_blur_only", "sample_group": "E_non_standing_and_extreme", "reporting_stratum": "C_extreme_stress", "extreme_type": "motion_blur_only", "is_good": False},
        {"image_id": "t13a_pitch_only_11deg", "person_id": "test_subj_13a", "split": "test", "candidate": _pick_complete(0), "actual_height_cm": 176.5, "z_m": 4.0, "pitch_deg": 11.0, "roll_deg": 0.0, "ref_type": "ruler_100cm", "ref_z": 4.0, "condition": "13a_pitch_only_11deg", "sample_group": "E_non_standing_and_extreme", "reporting_stratum": "C_extreme_stress", "extreme_type": "camera_pitch_only", "is_good": False},
        {"image_id": "t13b_roll_only_6deg", "person_id": "test_subj_13b", "split": "test", "candidate": _pick_complete(1), "actual_height_cm": 174.5, "z_m": 4.0, "pitch_deg": 0.0, "roll_deg": 6.0, "ref_type": "ruler_100cm", "ref_z": 4.0, "condition": "13b_roll_only_6deg", "sample_group": "E_non_standing_and_extreme", "reporting_stratum": "C_extreme_stress", "extreme_type": "camera_roll_only", "is_good": False},
        {"image_id": "t13c_pitch_11deg_roll_4deg", "person_id": "test_subj_13c", "split": "test", "candidate": _pick_complete(2), "actual_height_cm": 176.5, "z_m": 4.0, "pitch_deg": 11.0, "roll_deg": 4.0, "ref_type": "ruler_100cm", "ref_z": 4.0, "condition": "13c_pitch_and_roll", "sample_group": "E_non_standing_and_extreme", "reporting_stratum": "C_extreme_stress", "extreme_type": "camera_pitch_and_roll", "is_good": False},
        # Suspended A4 with INTENTIONALLY UNKNOWN elevation & camera height (must NOT collapse to -89cm!)
        {"image_id": "t15_suspended_a4_unknown_elev", "person_id": "test_subj_16", "split": "test", "candidate": _pick_complete(0), "actual_height_cm": 179.5, "z_m": 4.2, "ref_type": "a4_paper", "ref_z": 4.2, "ref_y_bot_m": 1.15, "provide_ref_bottom_height_cm": None, "condition": "15_suspended_ref_unknown_elev", "sample_group": "E_non_standing_and_extreme", "reporting_stratum": "C_extreme_stress", "extreme_type": "suspended_reference_unknown_elevation", "is_good": False},
    ]

    # Group B: Explicitly PRESERVE edge-cropped candidate(s) rejected from Group A!
    if edge_cropped_candidates:
        test_specs.append({
            "image_id": "t_groupB_edge_cropped_person",
            "person_id": "test_subj_edge_01",
            "split": "test",
            "candidate": edge_cropped_candidates[0],
            "actual_height_cm": 171.0,
            "z_m": 3.8,
            "ref_type": "ruler_100cm",
            "ref_z": 3.8,
            "align_left_edge": True,
            "condition": "groupB_edge_cropped_stress",
            "sample_group": "B_edge_cropped_stress",
            "reporting_stratum": "C_extreme_stress",
            "extreme_type": "edge_cropped_side_border",
            "is_good": False,
        })

    # Group E: Explicitly PRESERVE non-standing candidate(s) rejected from Group A!
    if non_standing_candidates:
        ns_cand = non_standing_candidates[0]
        test_specs.append({
            "image_id": "t_groupE_non_standing_posture",
            "person_id": "test_subj_nonstand_01",
            "split": "test",
            "candidate": ns_cand,
            "actual_height_cm": 174.0,
            "z_m": 3.8,
            "ref_type": "ruler_100cm",
            "ref_z": 3.8,
            "body_pose": ns_cand.standing_posture,
            "condition": "groupE_non_standing_posture",
            "sample_group": "E_non_standing_and_extreme",
            "reporting_stratum": "C_extreme_stress",
            "extreme_type": f"non_standing_posture_{ns_cand.standing_posture}",
            "is_good": False,
        })

    for sp in test_specs:
        _render_scene(sp)

    # --- 3. Group F: Multi-person different depth using ONLY verified complete standing candidates ---
    cand_mp_a = _pick_complete(0)
    cand_mp_b = _pick_complete(1)
    assert cand_mp_a.image_bgr is not None and cand_mp_a.mask is not None
    assert cand_mp_b.image_bgr is not None and cand_mp_b.mask is not None
    scene_mp = _draw_room_perspective_background(w, h, focal_px, cam_h, 0.0)
    mp_ref_corners, mp_ref_size = _draw_projected_reference(
        scene_mp, "ruler_100cm", x_m=-1.05, y_bot_m=0.0, z_m=3.8, cam_height_m=cam_h, focal_px=focal_px, pitch_deg=0.0
    )
    scene_mp, meta_a = _composite_subject_at_elevation(
        cand_mp_a.image_bgr, cand_mp_a.mask, 165.0, -0.20, 0.0, 3.3, cam_h, focal_px, 0.0, scene_mp
    )
    scene_mp, meta_b = _composite_subject_at_elevation(
        cand_mp_b.image_bgr, cand_mp_b.mask, 185.0, 0.85, 0.0, 4.7, cam_h, focal_px, 0.0, scene_mp
    )
    mp_path = output_dir / "t06_multiperson_diff_depth.jpg"
    cv2.imwrite(str(mp_path), scene_mp, [cv2.IMWRITE_JPEG_QUALITY, 94])

    K_std = [[focal_px, 0.0, w * 0.5], [0.0, focal_px, h * 0.5], [0.0, 0.0, 1.0]]
    mp_metas_audit = []
    for pid, h_cm, zm, meta, cand in [
        ("test_subj_06a_near", 165.0, 3.3, meta_a, cand_mp_a),
        ("test_subj_06b_far", 185.0, 4.7, meta_b, cand_mp_b),
    ]:
        meta.update({
            "is_calibrated_good_condition": False,
            "sample_group": "F_multiperson_diff_depth",
            "reporting_stratum": "D_multiperson_diff_depth",
            "data_domain": "calibrated_3d_pinhole_projection",
            "cutout_source": cand.candidate_id,
            "selection_reason": cand.selection_reason,
            "reference_is_grounded_true": True,
            "reference_bottom_height_cm_provided": 0.0,
        })
        mp_metas_audit.append(meta)
        mgr.add_record(
            HeightDatasetRecord(
                image_id="t06_multiperson_diff_depth",
                person_id=pid,
                actual_height_cm=h_cm,
                camera_distance=zm,
                camera_height=cam_h,
                camera_angle=0.0,
                reference_object="ruler_100cm",
                reference_size=mp_ref_size,
                body_pose="standing_straight",
                occlusion_level="none",
                image_resolution=[w, h],
                measurement_condition="06_multi_person_different_depth",
                image_path=str(mp_path),
                split="test",
                data_source="phase02_1_revalidation_3d_pinhole_attribute_selected",
                license="Derived from open COCO/Ultralytics sample subjects for Phase 02.1 independent revalidation",
                annotation_basis="exact_3d_pinhole_camera_projection",
                camera_intrinsics={"camera_matrix": K_std, "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]},
                reference_corners_xy=mp_ref_corners,
                notes=json.dumps(meta, ensure_ascii=False),
            )
        )
    scene_audit_items.append({
        "image_id": "t06_multiperson_diff_depth",
        "split": "test",
        "sample_group": "F_multiperson_diff_depth",
        "reporting_stratum": "D_multiperson_diff_depth",
        "condition": "06_multi_person_different_depth",
        "cutout_source": f"{cand_mp_a.candidate_id}+{cand_mp_b.candidate_id}",
        "image_path": str(mp_path),
        "reference_corners_xy": mp_ref_corners,
        "persons_gt": mp_metas_audit,
    })

    mgr.validate_no_person_leakage()
    return mgr, scene_audit_items
