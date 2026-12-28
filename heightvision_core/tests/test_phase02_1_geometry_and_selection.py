"""Phase 02.1 Critical Bug Fix, Physical Consistency & Sample Selection Test Suite.

Covers every mandated Phase 02.1 verification test:
 1. Grounded 1m ruler (camera height recovery & metric measurement)
 2. Grounded door frame (camera height recovery & metric measurement)
 3. Suspended A4 paper (NEVER assumed grounded; never collapses camera height)
 4. Suspended checkerboard (NEVER assumed grounded; zero reproj with unverified intrinsics != valid pose)
 5. Handheld reference (forced ungrounded; degrades/rejects without coplanar verification)
 6. Person & reference at different depths (grounded Criminisi vs suspended guard)
 7. Unknown camera height (DepthEstimator NEVER invents hardcoded 1.40m camera height)
 8. Incorrect ground contact state (mislabeling elevated A4 as grounded is caught & overridden)
 9. Camera pitch/roll rectification sign & order fix + uncertain ground plane quality cap
10. Physical Consistency Test: varying suspended reference elevation above floor (0.50m..1.55m)
    NEVER alters true/estimated camera height!
11. Attribute-based PersonSampleSelector: selects complete standing people for Group A while
    explicitly preserving edge-cropped subjects in Group B and non-standing subjects in Group E.
12. ConformalIntervalCalibrator width/anomaly audit & 6-stratum HeightEvaluationEngine reporting.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytest

from heightvision_core.dataset.sample_selector import PersonSampleSelector
from heightvision_core.depth.depth_estimator import DepthEstimator, DepthMapBundle
from heightvision_core.evaluation.evaluator import (
    ConformalIntervalCalibrator,
    EvaluationSample,
    HeightEvaluationEngine,
)
from heightvision_core.geometry.camera_geometry import CameraGeometryEngine, warp_point
from heightvision_core.head_foot.localizer import HeadFootLocalizationEngine
from heightvision_core.measurement.height_engine import HeightMeasurementEngine
from heightvision_core.pose.pose_estimator import analyze_posture_and_occlusion
from heightvision_core.reference.reference_detector import ReferenceCalibrationEngine, solve_reference_pnp
from heightvision_core.schemas import (
    BBox,
    CameraGeometryResult,
    DepthAnalysisResult,
    HeadFootLocalization,
    Keypoint2D,
    SegmentationResult,
)
from scripts.benchmark_builder import _draw_projected_reference, _draw_room_perspective_background


def _pinhole_K(w: int = 1280, h: int = 960, f: float = 1050.0) -> Tuple[np.ndarray, Dict[str, object]]:
    K = np.array([[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, {"camera_matrix": K.tolist(), "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]}


def _proj_3d(
    x: float, y_up: float, z: float, cam_h: float = 1.40, f: float = 1050.0, cx: float = 640.0, cy: float = 480.0, pitch_deg: float = 0.0
) -> Tuple[float, float]:
    p_rad = math.radians(pitch_deg)
    Rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(p_rad), -math.sin(p_rad)], [0.0, math.sin(p_rad), math.cos(p_rad)]],
        dtype=np.float64,
    )
    pc = Rx @ np.array([x, cam_h - y_up, z], dtype=np.float64)
    return (float(cx + f * pc[0] / pc[2]), float(cy + f * pc[1] / pc[2]))


def _make_standing_bundle(
    h_cm: float = 176.0,
    x_m: float = 0.25,
    z_m: float = 3.8,
    cam_h: float = 1.40,
    f: float = 1050.0,
    w: int = 1280,
    h: int = 960,
    pitch_deg: float = 0.0,
) -> Tuple[BBox, SegmentationResult, object, HeadFootLocalization]:
    top = _proj_3d(x_m, h_cm / 100.0, z_m, cam_h, f, w * 0.5, h * 0.5, pitch_deg)
    bot = _proj_3d(x_m, 0.0, z_m, cam_h, f, w * 0.5, h * 0.5, pitch_deg)
    px_h = abs(bot[1] - top[1])
    half_w = 0.16 * px_h
    cx = 0.5 * (top[0] + bot[0])
    box = BBox(cx - half_w, top[1], cx + half_w, bot[1], confidence=0.95)
    seg = SegmentationResult(0, mask_area_px=int(px_h * half_w), mask_bbox=box, completeness_ratio=0.98)
    kps = {
        "nose": Keypoint2D("nose", cx, top[1] + 0.07 * px_h, 0.92),
        "left_eye": Keypoint2D("left_eye", cx - 0.015 * px_h, top[1] + 0.055 * px_h, 0.92),
        "right_eye": Keypoint2D("right_eye", cx + 0.015 * px_h, top[1] + 0.055 * px_h, 0.92),
        "left_ear": Keypoint2D("left_ear", cx - 0.03 * px_h, top[1] + 0.06 * px_h, 0.90),
        "right_ear": Keypoint2D("right_ear", cx + 0.03 * px_h, top[1] + 0.06 * px_h, 0.90),
        "left_shoulder": Keypoint2D("left_shoulder", cx - 0.10 * px_h, top[1] + 0.18 * px_h, 0.92),
        "right_shoulder": Keypoint2D("right_shoulder", cx + 0.10 * px_h, top[1] + 0.18 * px_h, 0.92),
        "left_elbow": Keypoint2D("left_elbow", cx - 0.12 * px_h, top[1] + 0.34 * px_h, 0.90),
        "right_elbow": Keypoint2D("right_elbow", cx + 0.12 * px_h, top[1] + 0.34 * px_h, 0.90),
        "left_wrist": Keypoint2D("left_wrist", cx - 0.13 * px_h, top[1] + 0.48 * px_h, 0.88),
        "right_wrist": Keypoint2D("right_wrist", cx + 0.13 * px_h, top[1] + 0.48 * px_h, 0.88),
        "left_hip": Keypoint2D("left_hip", cx - 0.06 * px_h, top[1] + 0.48 * px_h, 0.92),
        "right_hip": Keypoint2D("right_hip", cx + 0.06 * px_h, top[1] + 0.48 * px_h, 0.92),
        "left_knee": Keypoint2D("left_knee", cx - 0.05 * px_h, top[1] + 0.72 * px_h, 0.92),
        "right_knee": Keypoint2D("right_knee", cx + 0.05 * px_h, top[1] + 0.72 * px_h, 0.92),
        "left_ankle": Keypoint2D("left_ankle", cx - 0.05 * px_h, top[1] + 0.945 * px_h, 0.92),
        "right_ankle": Keypoint2D("right_ankle", cx + 0.05 * px_h, top[1] + 0.945 * px_h, 0.92),
    }
    pose = analyze_posture_and_occlusion(kps, "vitpose_base", box)
    hf = HeadFootLocalization(
        head_top_xy=top,
        hair_outer_top_xy=top,
        head_quality_score=0.95,
        foot_bottom_xy=bot,
        left_foot_xy=(bot[0] - 10, bot[1]),
        right_foot_xy=(bot[0] + 10, bot[1]),
        foot_quality_score=0.95,
        pixel_height_raw=px_h,
        pixel_height_crown_to_sole=px_h,
    )
    return box, seg, pose, hf


def test_01_grounded_1m_ruler_recovers_camera_height_and_exact_stature() -> None:
    K, intr = _pinhole_K()
    scene = _draw_room_perspective_background(1280, 960, 1050.0, 1.40, 0.0)
    corners, rsize = _draw_projected_reference(scene, "ruler_100cm", -0.85, 0.0, 3.8, 1.40, 1050.0, 0.0)
    box, seg, pose, hf = _make_standing_bundle(176.0, z_m=3.8)

    ref_eng = ReferenceCalibrationEngine()
    ref = ref_eng.from_user_specification(
        "ruler_100cm", corners_xy=corners, known_height_cm=rsize["height_cm"], known_width_cm=rsize["width_cm"]
    )
    ref_eng.enrich_with_pnp(ref, K, intrinsics_verified=True)
    assert ref.is_grounded_on_floor is True
    assert ref.ground_contact_confidence >= 0.75
    assert ref.reference_pose_valid is True

    geo, _ = CameraGeometryEngine().analyze(
        scene, foot_points=[hf.foot_bottom_xy], references=[ref], camera_intrinsics=intr, person_boxes=[box]
    )
    assert geo.camera_height_source == "grounded_reference_horizon"
    assert geo.estimated_camera_height_m is not None
    assert abs(geo.estimated_camera_height_m - 1.40) < 0.03

    dmap = np.full((960, 1280), 3.8, dtype=np.float32)
    dep = DepthEstimator("geometric_ground_depth", device="cpu").analyze_person_vs_reference(
        DepthMapBundle("depth_anything_v2_small", "hf_depth", "cpu", False, dmap, True), box, None, hf, ref, geo
    )
    out = HeightMeasurementEngine().measure_person("p1", box, seg, pose, hf, ref, geo, dep)
    assert out.measurement_mode == "reference_calibrated"
    assert out.estimated_height_cm is not None and abs(out.estimated_height_cm - 176.0) < 0.6


def test_02_grounded_doorframe_recovers_camera_height_and_stature() -> None:
    K, intr = _pinhole_K()
    scene = _draw_room_perspective_background(1280, 960, 1050.0, 1.40, 0.0)
    corners, rsize = _draw_projected_reference(scene, "door_frame", -0.85, 0.0, 4.1, 1.40, 1050.0, 0.0)
    box, seg, pose, hf = _make_standing_bundle(168.0, z_m=4.1)

    ref_eng = ReferenceCalibrationEngine()
    ref = ref_eng.from_user_specification(
        "door_frame", corners_xy=corners, known_height_cm=rsize["height_cm"], known_width_cm=rsize["width_cm"]
    )
    ref_eng.enrich_with_pnp(ref, K, intrinsics_verified=True)
    assert ref.is_grounded_on_floor is True and ref.ground_contact_confidence >= 0.80

    geo, _ = CameraGeometryEngine().analyze(
        scene, foot_points=[hf.foot_bottom_xy], references=[ref], camera_intrinsics=intr, person_boxes=[box]
    )
    assert geo.camera_height_source == "grounded_reference_horizon"
    assert geo.estimated_camera_height_m is not None and abs(geo.estimated_camera_height_m - 1.40) < 0.03

    dep = DepthEstimator("geometric_ground_depth", device="cpu").analyze_person_vs_reference(
        DepthMapBundle("depth_anything_v2_small", "hf_depth", "cpu", False, np.full((960, 1280), 4.1, np.float32), True),
        box, None, hf, ref, geo,
    )
    out = HeightMeasurementEngine().measure_person("p1", box, seg, pose, hf, ref, geo, dep)
    assert out.measurement_mode == "reference_calibrated"
    assert out.estimated_height_cm is not None and abs(out.estimated_height_cm - 168.0) < 0.6


def test_03_suspended_a4_never_estimates_camera_height_or_collapses_stature() -> None:
    K, intr = _pinhole_K()
    scene = _draw_room_perspective_background(1280, 960, 1050.0, 1.40, 0.0)
    corners, rsize = _draw_projected_reference(scene, "a4_paper", -0.85, 1.15, 4.2, 1.40, 1050.0, 0.0)
    box, seg, pose, hf = _make_standing_bundle(179.5, z_m=4.2)

    ref_eng = ReferenceCalibrationEngine()
    ref = ref_eng.from_user_specification(
        "a4_paper", corners_xy=corners, known_height_cm=rsize["height_cm"], known_width_cm=rsize["width_cm"]
    )
    ref_eng.enrich_with_pnp(ref, K, intrinsics_verified=True)
    assert ref.is_grounded_on_floor is False
    assert ref.ground_contact_confidence == 0.0

    # Without known reference_bottom_height_cm or known camera_height_m -> MUST stay unknown!
    geo, _ = CameraGeometryEngine().analyze(
        scene, foot_points=[hf.foot_bottom_xy], references=[ref], camera_intrinsics=intr, person_boxes=[box]
    )
    assert geo.estimated_camera_height_m is None
    assert geo.camera_height_source == "unknown"

    # Depth analysis MUST NOT fabricate pnp_depth_ratio=0.357 (Bug #1!)
    dmap = np.full((960, 1280), 6.0, dtype=np.float32)
    dmap[int(box.y1):int(box.y2), int(box.x1):int(box.x2)] = 2.0
    dep = DepthEstimator("geometric_ground_depth", device="cpu").analyze_person_vs_reference(
        DepthMapBundle("depth_anything_v2_small", "hf_depth", "cpu", False, dmap, True), box, None, hf, ref, geo
    )
    assert dep.pnp_depth_ratio is None
    assert dep.suspended_reference_anomaly is True

    out = HeightMeasurementEngine().measure_person("p1", box, seg, pose, hf, ref, geo, dep)
    assert out.measurement_mode == "ai_visual_estimation"  # NEVER fake high-confidence calibrated 63cm!
    assert out.measurement_quality["grade"] != "HIGH"


def test_04_suspended_checkerboard_and_zero_reproj_unverified_intrinsics_guard() -> None:
    K, _ = _pinhole_K()
    scene = _draw_room_perspective_background(1280, 960, 1050.0, 1.40, 0.0)
    corners, rsize = _draw_projected_reference(scene, "checkerboard", -0.85, 0.90, 3.7, 1.40, 1050.0, 0.0)

    ref_eng = ReferenceCalibrationEngine()
    ref = ref_eng.from_user_specification(
        "checkerboard", corners_xy=corners, known_height_cm=rsize["height_cm"], known_width_cm=rsize["width_cm"]
    )
    assert ref.is_grounded_on_floor is False

    # SolvePnP with UNVERIFIED intrinsics -> reprojection error can be ~0.0px, YET reference_pose_valid MUST be False!
    ref_eng.enrich_with_pnp(ref, K, intrinsics_verified=False)
    assert ref.pnp_reprojection_error_px is not None and ref.pnp_reprojection_error_px < 0.5
    assert ref.reference_pose_valid is False

    geo, _ = CameraGeometryEngine().analyze(scene, references=[ref])
    assert geo.estimated_camera_height_m is None
    assert geo.camera_height_source == "unknown"


def test_05_handheld_reference_forces_ungrounded_and_degrades_quality() -> None:
    K, intr = _pinhole_K()
    scene = _draw_room_perspective_background(1280, 960, 1050.0, 1.40, 0.0)
    corners, rsize = _draw_projected_reference(scene, "a4_paper", -0.45, 1.00, 3.4, 1.40, 1050.0, 0.0)
    box, seg, pose, hf = _make_standing_bundle(175.0, z_m=3.8)

    ref_eng = ReferenceCalibrationEngine()
    # Even if someone erroneously passes is_grounded_on_floor=True on a handheld card -> forced False!
    ref = ref_eng.from_user_specification(
        "a4_paper",
        corners_xy=corners,
        known_height_cm=rsize["height_cm"],
        known_width_cm=rsize["width_cm"],
        placement_type="handheld",
        is_grounded_on_floor=True,
    )
    ref_eng.enrich_with_pnp(ref, K, intrinsics_verified=True)
    assert ref.is_grounded_on_floor is False
    assert ref.placement_type == "handheld"

    geo, _ = CameraGeometryEngine().analyze(
        scene, foot_points=[hf.foot_bottom_xy], references=[ref], camera_intrinsics=intr, person_boxes=[box]
    )
    assert geo.estimated_camera_height_m is None
    assert geo.camera_height_source == "unknown"

    dep = DepthEstimator("geometric_ground_depth", device="cpu").analyze_person_vs_reference(
        DepthMapBundle("depth_anything_v2_small", "hf_depth", "cpu", False, np.full((960, 1280), 3.6, np.float32), True),
        box, None, hf, ref, geo,
    )
    assert dep.same_depth_plane is None
    out = HeightMeasurementEngine().measure_person("p1", box, seg, pose, hf, ref, geo, dep)
    assert out.measurement_mode == "ai_visual_estimation"
    assert out.measurement_quality["grade"] != "HIGH"


def test_06_person_ref_different_depth_grounded_vs_suspended() -> None:
    K, intr = _pinhole_K()
    scene = _draw_room_perspective_background(1280, 960, 1050.0, 1.40, 0.0)
    # Person at Z=4.9m (182cm), grounded ruler at Z=3.2m -> Criminisi recovers exact 182.0 cm!
    corners_r, rsize_r = _draw_projected_reference(scene, "ruler_100cm", -0.85, 0.0, 3.2, 1.40, 1050.0, 0.0)
    box, seg, pose, hf = _make_standing_bundle(182.0, z_m=4.9)

    ref_eng = ReferenceCalibrationEngine()
    ref_r = ref_eng.from_user_specification(
        "ruler_100cm", corners_xy=corners_r, known_height_cm=rsize_r["height_cm"], known_width_cm=rsize_r["width_cm"]
    )
    ref_eng.enrich_with_pnp(ref_r, K, intrinsics_verified=True)
    geo, _ = CameraGeometryEngine().analyze(
        scene, foot_points=[hf.foot_bottom_xy], references=[ref_r], camera_intrinsics=intr, person_boxes=[box]
    )
    assert geo.camera_height_source == "grounded_reference_horizon"
    assert geo.estimated_camera_height_m is not None and abs(geo.estimated_camera_height_m - 1.40) < 0.03

    dep = DepthEstimator("geometric_ground_depth", device="cpu").analyze_person_vs_reference(
        DepthMapBundle("depth_anything_v2_small", "hf_depth", "cpu", False, np.full((960, 1280), 4.0, np.float32), True),
        box, None, hf, ref_r, geo,
    )
    assert dep.same_depth_plane is False
    assert dep.pnp_depth_ratio is not None and abs(dep.pnp_depth_ratio - (4.9 / 3.2)) < 0.04

    out = HeightMeasurementEngine().measure_person("p1", box, seg, pose, hf, ref_r, geo, dep)
    assert out.measurement_mode == "reference_calibrated"
    assert out.estimated_height_cm is not None and abs(out.estimated_height_cm - 182.0) < 1.0


def test_07_unknown_camera_height_never_invents_hardcoded_140m() -> None:
    K, _ = _pinhole_K()
    scene = _draw_room_perspective_background(1280, 960, 1050.0, 1.85, 0.0)  # True camera at 1.85m, NOT 1.40m!
    corners, rsize = _draw_projected_reference(scene, "a4_paper", -0.85, 1.00, 3.5, 1.85, 1050.0, 0.0)
    box, seg, pose, hf = _make_standing_bundle(176.0, z_m=3.5, cam_h=1.85)

    ref_eng = ReferenceCalibrationEngine()
    ref = ref_eng.from_user_specification(
        "a4_paper", corners_xy=corners, known_height_cm=rsize["height_cm"], known_width_cm=rsize["width_cm"]
    )
    ref_eng.enrich_with_pnp(ref, K, intrinsics_verified=True)
    geo = CameraGeometryResult(
        1280, 960, has_real_intrinsics=True, focal_length_px=1050.0, principal_point=(640.0, 480.0),
        horizon_line_y=480.0, estimated_camera_height_m=None, camera_height_source="unknown",
        ground_plane_detected=True, ground_plane_confidence=0.80, ground_plane_uncertain=False,
    )
    dep = DepthEstimator("geometric_ground_depth", device="cpu").analyze_person_vs_reference(
        DepthMapBundle("depth_anything_v2_small", "hf_depth", "cpu", False, np.full((960, 1280), 3.5, np.float32), True),
        box, None, hf, ref, geo,
    )
    # Must NOT substitute a hardcoded 1.40m to fabricate a fake pnp_depth_ratio!
    assert dep.pnp_depth_ratio is None
    assert dep.depth_type != "solvepnp_3d"


def test_08_incorrect_ground_contact_state_detected_and_overridden() -> None:
    K, intr = _pinhole_K()
    scene = _draw_room_perspective_background(1280, 960, 1050.0, 1.40, 0.0)
    # Case A: Elevated A4 at y_bot=1.05m WRONGLY marked is_grounded_on_floor=True
    corners_elev, rsize = _draw_projected_reference(scene, "a4_paper", -0.85, 1.05, 3.6, 1.40, 1050.0, 0.0)
    box, _, _, hf = _make_standing_bundle(176.0, z_m=3.6, cam_h=1.40)

    ref_eng = ReferenceCalibrationEngine()
    ref_wrong = ref_eng.from_user_specification(
        "a4_paper",
        corners_xy=corners_elev,
        known_height_cm=rsize["height_cm"],
        known_width_cm=rsize["width_cm"],
        is_grounded_on_floor=True,
        ground_contact_confidence=0.90,
    )
    ref_eng.enrich_with_pnp(ref_wrong, K, intrinsics_verified=True)
    geo, _ = CameraGeometryEngine().analyze(
        scene, foot_points=[hf.foot_bottom_xy], references=[ref_wrong], camera_intrinsics=intr, person_boxes=[box]
    )
    assert ref_wrong.is_grounded_on_floor is False
    assert ref_wrong.ground_contact_confidence == 0.0
    assert geo.estimated_camera_height_m is None
    assert geo.camera_height_source == "unknown"

    # Case B: Reference bottom ABOVE horizon WRONGLY marked grounded -> immediately rejected!
    corners_above, _ = _draw_projected_reference(scene, "a4_paper", -0.85, 1.65, 3.6, 1.40, 1050.0, 0.0)
    ref_above = ref_eng.from_user_specification(
        "a4_paper", corners_xy=corners_above, known_height_cm=rsize["height_cm"], known_width_cm=rsize["width_cm"], is_grounded_on_floor=True
    )
    geo_b, _ = CameraGeometryEngine().analyze(
        scene, foot_points=[hf.foot_bottom_xy], references=[ref_above], camera_intrinsics=intr, person_boxes=[box]
    )
    assert ref_above.is_grounded_on_floor is False
    assert geo_b.estimated_camera_height_m is None


def test_09_camera_tilt_rectification_and_uncertain_ground_plane() -> None:
    # Part A: Verify pitch rectification SIGN FIX — a +11 deg pitched horizon MUST map back to y = cy (480.0)!
    f, cx, cy = 1050.0, 640.0, 480.0
    pitch_true = 11.0
    # Horizon point projected by Rx(+11 deg) is at v = cy - f * tan(11 deg)
    v_horizon = cy - f * math.tan(math.radians(pitch_true))
    # Analyzer computes pitch_deg = atan2(v_horizon - cy, f) = -11 deg
    pitch_est = math.degrees(math.atan2(v_horizon - cy, f))
    H_rect, _ = CameraGeometryEngine._build_rectification_homography(1280, 960, f, (cx, cy), pitch_est, 0.0)
    assert H_rect is not None
    warped_horizon = warp_point((cx, v_horizon), H_rect)
    assert abs(warped_horizon[1] - cy) < 0.5  # Previously DOUBLED tilt to ~22 deg instead of leveling to cy!

    # Verify a vertical person projected under +11 deg pitch + 4 deg roll levels cleanly to exact stature ratio!
    p_top = _proj_3d(0.25, 1.765, 4.0, 1.40, f, cx, cy, pitch_true)
    p_bot = _proj_3d(0.25, 0.0, 4.0, 1.40, f, cx, cy, pitch_true)
    r_top = _proj_3d(-0.85, 1.00, 4.0, 1.40, f, cx, cy, pitch_true)
    r_bot = _proj_3d(-0.85, 0.0, 4.0, 1.40, f, cx, cy, pitch_true)
    M_roll = cv2.getRotationMatrix2D((cx, cy), 4.0, 1.0)
    M3 = np.vstack([M_roll, [0.0, 0.0, 1.0]])
    rot = lambda pt: (float((M3 @ [pt[0], pt[1], 1.0])[0]), float((M3 @ [pt[0], pt[1], 1.0])[1]))
    # OpenCV +4 deg rotation gives horizontal-line angle = -4 deg in _estimate_roll_deg
    H_both, _ = CameraGeometryEngine._build_rectification_homography(1280, 960, f, (cx, cy), pitch_est, -4.0)
    assert H_both is not None
    pt_r, pb_r = warp_point(rot(p_top), H_both), warp_point(rot(p_bot), H_both)
    rt_r, rb_r = warp_point(rot(r_top), H_both), warp_point(rot(r_bot), H_both)
    est_cm = 100.0 * abs(pb_r[1] - pt_r[1]) / abs(rb_r[1] - rt_r[1])
    assert abs(est_cm - 176.5) < 0.25

    # Part B: Tilted camera + uncertain ground plane + NO real intrinsics -> quality MUST degrade (never HIGH)!
    box, seg, pose, hf = _make_standing_bundle(176.5, z_m=4.0)
    ref = ReferenceCalibrationEngine().from_user_specification(
        "ruler_100cm", bbox_xyxy=(200, 500, 220, 750), known_height_cm=100.0, known_width_cm=6.0
    )
    geo_unc = CameraGeometryResult(
        1280, 960, has_real_intrinsics=False, focal_length_px=1344.0, principal_point=(640.0, 480.0),
        estimated_pitch_deg=-22.0, horizon_line_y=200.0, ground_plane_detected=False,
        ground_plane_confidence=0.20, ground_plane_uncertain=True,
        perspective_distortion_level="high", calibration_quality_score=0.42, perspective_quality_score=0.40,
        suitable_for_metric_measurement=False,
    )
    dep = DepthAnalysisResult("depth_anything_v2_small", False, 4.0, 0.2, None, None, 4.0, 1.0, 0.0, True, 0.65)
    out = HeightMeasurementEngine().measure_person("p1", box, seg, pose, hf, ref, geo_unc, dep)
    assert out.measurement_quality["grade"] not in ("HIGH",)


def test_10_physical_consistency_varying_suspended_ref_height_invariant_camera_height() -> None:
    """MANDATED PHYSICAL CONSISTENCY TEST:
    Changing a suspended A4 paper's elevation above floor across [0.50m, 0.90m, 1.20m, 1.55m]
    MUST NEVER alter the system's estimated camera height!
    """
    K, intr = _pinhole_K()
    true_cam_h = 1.40
    elevations_m = [0.50, 0.90, 1.20, 1.55]
    ref_eng = ReferenceCalibrationEngine()
    geo_eng = CameraGeometryEngine()
    box, _, _, hf = _make_standing_bundle(176.0, z_m=3.8, cam_h=true_cam_h)

    # Sub-test A: Unknown elevation & unknown camera height -> MUST stay (None, "unknown") for ALL elevations!
    for y_bot_m in elevations_m:
        scene = _draw_room_perspective_background(1280, 960, 1050.0, true_cam_h, 0.0)
        corners, rsize = _draw_projected_reference(scene, "a4_paper", -0.85, y_bot_m, 3.8, true_cam_h, 1050.0, 0.0)
        ref = ref_eng.from_user_specification(
            "a4_paper", corners_xy=corners, known_height_cm=rsize["height_cm"], known_width_cm=rsize["width_cm"]
        )
        ref_eng.enrich_with_pnp(ref, K, intrinsics_verified=True)
        geo, _ = geo_eng.analyze(
            scene, foot_points=[hf.foot_bottom_xy], references=[ref], camera_intrinsics=intr, person_boxes=[box]
        )
        assert geo.estimated_camera_height_m is None, f"Leaked camera height at y_bot={y_bot_m}m!"
        assert geo.camera_height_source == "unknown"

    # Sub-test B: Explicit known reference-to-ground offset -> camera height MUST stay invariant at 1.40m!
    recovered_heights: List[float] = []
    for y_bot_m in elevations_m:
        scene = _draw_room_perspective_background(1280, 960, 1050.0, true_cam_h, 0.0)
        corners, rsize = _draw_projected_reference(scene, "a4_paper", -0.85, y_bot_m, 3.8, true_cam_h, 1050.0, 0.0)
        ref = ref_eng.from_user_specification(
            "a4_paper",
            corners_xy=corners,
            known_height_cm=rsize["height_cm"],
            known_width_cm=rsize["width_cm"],
            reference_bottom_height_cm=y_bot_m * 100.0,
        )
        ref_eng.enrich_with_pnp(ref, K, intrinsics_verified=True)
        geo, _ = geo_eng.analyze(
            scene, foot_points=[hf.foot_bottom_xy], references=[ref], camera_intrinsics=intr, person_boxes=[box]
        )
        assert geo.camera_height_source == "pnp_with_known_ref_elevation"
        assert geo.estimated_camera_height_m is not None
        recovered_heights.append(geo.estimated_camera_height_m)

    assert max(recovered_heights) - min(recovered_heights) < 0.02
    assert all(abs(h_est - true_cam_h) < 0.03 for h_est in recovered_heights)


def test_11_attribute_sample_selector_separates_complete_vs_edge_cropped() -> None:
    img = np.full((960, 1280, 3), 200, dtype=np.uint8)
    # Candidate 0 (at index 0!): left-edge cropped partial person (simulates real_bus_multiperson.jpg cutouts[0]!)
    b_edge = BBox(0.0, 260.0, 82.0, 740.0, confidence=0.90)
    m_edge = np.zeros((960, 1280), dtype=np.uint8)
    m_edge[260:740, 0:82] = 1
    s_edge = SegmentationResult(0, mask_area_px=int(m_edge.sum()), mask_bbox=b_edge, completeness_ratio=0.70, touches_side_border=True)
    _, _, p_edge, hf_edge = _make_standing_bundle(170.0)

    # Candidate 1: complete standing full-body person inside frame
    b_ok, s_ok, p_ok, hf_ok = _make_standing_bundle(175.0, x_m=0.0, z_m=3.5)
    m_ok = np.zeros((960, 1280), dtype=np.uint8)
    m_ok[int(b_ok.y1):int(b_ok.y2), int(b_ok.x1):int(b_ok.x2)] = 1
    s_ok.mask_area_px = int(m_ok.sum())

    selector = PersonSampleSelector()
    cands = selector.inspect_candidates(
        "bus_test", "bus_test.jpg", img, [b_edge, b_ok], [m_edge, m_ok], [s_edge, s_ok], [p_edge, p_ok], [hf_edge, hf_ok]
    )
    complete = selector.select_complete_standing(cands)
    edge_grp = selector.select_by_group(cands, "B_edge_cropped")

    # Complete standing group MUST exclude candidate 0 and select candidate 1!
    assert len(complete) == 1 and complete[0].person_index == 1
    # Edge-cropped person MUST be preserved in Group B (NOT deleted!)
    assert len(edge_grp) == 1 and edge_grp[0].person_index == 0
    assert "touches_side_border_edge_cropped" in edge_grp[0].rejection_reasons


def test_12_conformal_width_audit_and_six_stratum_reporting() -> None:
    cal = ConformalIntervalCalibrator(target_coverage=0.95)
    fit_clean = cal.fit([1.2, 1.8, 2.4, 1.5, 2.0, 2.6], [1.5] * 6, split_name="val")
    assert fit_clean["calibration_n"] == 6
    assert fit_clean["anomalous_calibration_interval_warning"] is False

    samples = [
        EvaluationSample("t1", "p1", 174.5, 174.0, cal.predict_interval(174.5, 1.5), "reference_calibrated", "01_frontal", is_calibrated_good_condition=True, reporting_stratum="A_complete_standing_well_calibrated", sample_group="A_complete_standing_calibrated", data_domain="calibrated_3d_pinhole_projection"),
        EvaluationSample("t2", "p2", 181.2, 182.0, cal.predict_interval(181.2, 1.8), "reference_calibrated", "16_diff_depth", is_calibrated_good_condition=False, reporting_stratum="B_standard_calibrated", sample_group="A_complete_standing_calibrated", data_domain="calibrated_3d_pinhole_projection"),
        EvaluationSample("t3", "p3", 170.0, 179.5, (145.0, 195.0), "ai_visual_estimation", "15_suspended", is_calibrated_good_condition=False, reporting_stratum="C_extreme_stress", sample_group="E_non_standing_and_extreme", data_domain="calibrated_3d_pinhole_projection"),
        EvaluationSample("t4", "p4", 165.3, 165.0, cal.predict_interval(165.3, 1.5), "reference_calibrated", "06_multiperson", is_calibrated_good_condition=False, reporting_stratum="D_multiperson_diff_depth", sample_group="F_multiperson_diff_depth", data_domain="calibrated_3d_pinhole_projection"),
        EvaluationSample("r1", "real_1", None, None, None, "rejected", "real_unlabeled", reporting_stratum="F_real_photo_domain", sample_group="real_photo", data_domain="real_photo"),
    ]
    iv_audit = cal.audit_interval_performance(samples, anomalous_width_threshold_cm=30.0)
    assert iv_audit["calibration_n"] == 6
    assert iv_audit["anomalous_wide_count"] == 1  # t3 has width 50cm > 30cm!
    assert iv_audit["mean_interval_width_cm"] is not None
    assert "01_frontal" in iv_audit["by_condition_coverage"]

    ev = HeightEvaluationEngine().evaluate(samples)
    strata = ev["phase02_1_reporting_strata"]
    for req_key in (
        "A_complete_standing_well_calibrated",
        "B_standard_calibrated",
        "C_extreme_stress",
        "D_multiperson_diff_depth",
        "E_synthetic_3d_pinhole_domain",
        "F_real_photo_domain",
    ):
        assert req_key in strata
    assert strata["F_real_photo_domain"]["excluded_unlabeled_samples"] == 1
    assert strata["F_real_photo_domain"]["mae_cm"] is None
