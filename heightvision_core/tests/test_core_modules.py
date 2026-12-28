"""Automated test suite for HeightVision AI Phase 01 core engine."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from heightvision_core.dataset.manager import DataLeakageError, HeightDatasetManager, HeightDatasetRecord
from heightvision_core.evaluation.evaluator import (
    EvaluationSample,
    HeightEvaluationEngine,
    compare_local_vs_cloud_predictions,
    compute_detection_map,
    compute_keypoint_error,
)
from heightvision_core.fusion.model_fusion import ModelFusionEngine
from heightvision_core.geometry.camera_geometry import CameraGeometryAnalyzer, criminisi_single_view_height
from heightvision_core.head_foot.localizer import HeadFootLocalizer
from heightvision_core.measurement.height_engine import (
    HeightMeasurementEngine,
    build_multi_person_comparison,
    measure_multiview_triangulation,
)
from heightvision_core.pipeline import HeightVisionPipeline
from heightvision_core.pose.pose_estimator import analyze_posture_and_occlusion
from heightvision_core.reference.reference_detector import ReferenceDetector
from heightvision_core.schemas import (
    BBox,
    CameraGeometryResult,
    DepthAnalysisResult,
    Keypoint2D,
    ModelPredictionRecord,
    SegmentationResult,
)
from heightvision_core.visualization.pdf_report import generate_measurement_pdf
from heightvision_core.visualization.renderer import LayerConfig, render_multilayer_overlay


def _make_standing_person_keypoints(
    cx: float = 300.0,
    y_head_top: float = 100.0,
    height_px: float = 400.0,
    conf: float = 0.92,
) -> dict[str, Keypoint2D]:
    """Create anatomically consistent COCO-17 keypoints for a standing person."""
    pts = {
        "nose": (cx, y_head_top + 0.068 * height_px),
        "left_eye": (cx - 0.015 * height_px, y_head_top + 0.056 * height_px),
        "right_eye": (cx + 0.015 * height_px, y_head_top + 0.056 * height_px),
        "left_ear": (cx - 0.032 * height_px, y_head_top + 0.062 * height_px),
        "right_ear": (cx + 0.032 * height_px, y_head_top + 0.062 * height_px),
        "left_shoulder": (cx - 0.105 * height_px, y_head_top + 0.180 * height_px),
        "right_shoulder": (cx + 0.105 * height_px, y_head_top + 0.180 * height_px),
        "left_elbow": (cx - 0.125 * height_px, y_head_top + 0.340 * height_px),
        "right_elbow": (cx + 0.125 * height_px, y_head_top + 0.340 * height_px),
        "left_wrist": (cx - 0.130 * height_px, y_head_top + 0.480 * height_px),
        "right_wrist": (cx + 0.130 * height_px, y_head_top + 0.480 * height_px),
        "left_hip": (cx - 0.065 * height_px, y_head_top + 0.480 * height_px),
        "right_hip": (cx + 0.065 * height_px, y_head_top + 0.480 * height_px),
        "left_knee": (cx - 0.055 * height_px, y_head_top + 0.720 * height_px),
        "right_knee": (cx + 0.055 * height_px, y_head_top + 0.720 * height_px),
        "left_ankle": (cx - 0.052 * height_px, y_head_top + 0.945 * height_px),
        "right_ankle": (cx + 0.052 * height_px, y_head_top + 0.945 * height_px),
    }
    return {k: Keypoint2D(k, x, y, conf, visible=True) for k, (x, y) in pts.items()}


def _make_person_mask(w: int, h: int, cx: int, y_top: int, y_bot: int, half_w: int = 48) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    span = y_bot - y_top
    # Head oval
    cv2.ellipse(mask, (cx, int(y_top + 0.065 * span)), (int(half_w * 0.42), int(0.065 * span)), 0, 0, 360, 1, -1)
    # Torso
    cv2.rectangle(mask, (cx - half_w, int(y_top + 0.15 * span)), (cx + half_w, int(y_top + 0.52 * span)), 1, -1)
    # Left & right legs + feet down to y_bot
    cv2.rectangle(mask, (cx - int(half_w * 0.8), int(y_top + 0.50 * span)), (cx - 6, y_bot), 1, -1)
    cv2.rectangle(mask, (cx + 6, int(y_top + 0.50 * span)), (cx + int(half_w * 0.8), y_bot), 1, -1)
    return mask


def test_dataset_person_leakage_blocked(tmp_path: Path) -> None:
    mgr = HeightDatasetManager()
    mgr.add_record(
        HeightDatasetRecord(
            image_id="img_001",
            person_id="p_alpha",
            actual_height_cm=175.0,
            split="train",
            data_source="stadiometer_lab",
            annotation_basis="tape_measure",
        )
    )
    with pytest.raises(DataLeakageError):
        mgr.add_record(
            HeightDatasetRecord(
                image_id="img_002",
                person_id="p_alpha",
                actual_height_cm=175.0,
                split="test",
                data_source="stadiometer_lab",
                annotation_basis="tape_measure",
            )
        )

    # Clean disjoint split assignment + null label persistence
    mgr2 = HeightDatasetManager()
    for i in range(10):
        mgr2.add_record(
            HeightDatasetRecord(
                image_id=f"img_{i:03d}",
                person_id=f"person_{i % 5:02d}",
                actual_height_cm=None if i == 9 else 160.0 + i * 2.0,
                data_source="benchmark_mix",
                annotation_basis="unlabeled_visual" if i == 9 else "calibrated_projection",
            )
        )
    counts = mgr2.assign_person_disjoint_splits()
    assert sum(counts.values()) == 10
    mgr2.validate_no_person_leakage()
    db_file = mgr2.save_sqlite(tmp_path / "dataset.db")
    json_file = mgr2.save_json(tmp_path / "dataset.json")
    assert db_file.is_file() and json_file.is_file()
    reloaded = HeightDatasetManager.load_json(json_file)
    assert len(reloaded.get_unlabeled_records()) == 1


def test_head_foot_never_uses_nose_or_ankle_directly() -> None:
    w, h = 640, 640
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    y_top, y_bot = 100, 500
    mask = _make_person_mask(w, h, 320, y_top, y_bot)
    kps = _make_standing_person_keypoints(cx=320.0, y_head_top=float(y_top), height_px=float(y_bot - y_top))
    box = BBox(260, y_top, 380, y_bot, confidence=0.95)
    pose = analyze_posture_and_occlusion(kps, "test_pose", box, mask)
    seg = SegmentationResult(person_index=0, mask_area_px=int(mask.sum()), mask_bbox=box, completeness_ratio=1.0)

    loc = HeadFootLocalizer().localize(img, box, pose, seg, mask)
    assert loc.head_top_xy is not None and loc.foot_bottom_xy is not None
    # Strictly ABOVE eyes and nose!
    assert loc.head_top_xy[1] < kps["left_eye"].y - 10.0
    assert loc.head_top_xy[1] < kps["nose"].y - 15.0
    # Strictly BELOW ankles!
    assert loc.foot_bottom_xy[1] > kps["left_ankle"].y + 10.0
    assert abs(loc.foot_bottom_xy[1] - y_bot) < 8.0

    # Test manual override preserves auto baseline
    orig_head = loc.head_top_xy
    loc_adj = HeadFootLocalizer.apply_manual_adjustment(loc, head_top_xy=(320.0, 96.0), left_foot_xy=(295.0, 502.0), right_foot_xy=(345.0, 502.0))
    assert loc_adj.manually_adjusted is True
    assert loc_adj.auto_head_top_xy == orig_head
    assert loc_adj.head_top_xy == (320.0, 96.0)
    assert abs(loc_adj.pixel_height_crown_to_sole - 406.0) < 0.1


def test_reference_detector_a4_and_checkerboard() -> None:
    # Draw crisp white A4 sheet (aspect ratio 29.7/21.0 = 1.414) on dark gray background
    img = np.full((600, 800, 3), 65, dtype=np.uint8)
    cv2.rectangle(img, (100, 200), (205, 349), (245, 245, 245), -1)  # 105 x 149 px => AR 1.419
    refs = ReferenceDetector().detect_all(img, enable_door_frame=False)
    assert any(r.object_type == "a4_paper" for r in refs)
    a4 = next(r for r in refs if r.object_type == "a4_paper")
    assert abs(a4.pixel_height - 149.0) < 5.0
    assert a4.homography_matrix is not None

    # Draw crisp 8x6 inner-corner (9x7 squares) checkerboard
    cb_img = np.full((600, 800, 3), 128, dtype=np.uint8)
    sq = 30
    ox, oy = 200, 150
    for r in range(7):
        for c in range(9):
            col = 245 if (r + c) % 2 == 0 else 15
            cv2.rectangle(cb_img, (ox + c * sq, oy + r * sq), (ox + (c + 1) * sq, oy + (r + 1) * sq), (col, col, col), -1)
    cb_refs = ReferenceDetector().detect_all(cb_img, enable_door_frame=False)
    assert any(r.object_type == "checkerboard" for r in cb_refs)


def test_criminisi_single_view_metrology_eliminates_depth_difference() -> None:
    """Exact 3D pinhole projection: person (180cm) at Z=5.0m, reference (200cm) at Z=3.0m on same ground plane."""
    f = 900.0
    cx, cy = 640.0, 360.0
    cam_h = 1.40  # camera 1.4m above ground, level (pitch=0 -> horizon y = cy)

    def proj(X: float, Y_up: float, Z: float) -> tuple[float, float]:
        # Camera coords: x_c = X, y_c = cam_h - Y_up (downward), z_c = Z
        u = cx + f * (X / Z)
        v = cy + f * ((cam_h - Y_up) / Z)
        return (u, v)

    p_bot = proj(0.6, 0.0, 5.0)
    p_top = proj(0.6, 1.80, 5.0)
    r_bot = proj(-0.8, 0.0, 3.0)
    r_top = proj(-0.8, 2.00, 3.0)

    # Naive pixel ratio would give 200 * (324 / 600) = 108 cm (HUGE 72cm error!)
    naive_h = 200.0 * ((p_bot[1] - p_top[1]) / (r_bot[1] - r_top[1]))
    assert abs(naive_h - 108.0) < 1.0

    # Criminisi Single-View Metrology recovers exact 180.0 cm!
    est = criminisi_single_view_height(
        person_top=p_top,
        person_bottom=p_bot,
        ref_top=r_top,
        ref_bottom=r_bot,
        ref_height_cm=200.0,
        horizon_y=cy,
        horizon_slope=0.0,
        vertical_vp=None,
    )
    assert est is not None
    assert abs(est - 180.0) < 0.25


def test_depth_mismatch_guard_refuses_direct_pixel_ratio() -> None:
    """When person & reference are at vastly different depths (>25%) without metric depth or horizon,
    engine MUST refuse naive pixel ratio and never pretend it is high-confidence calibrated."""
    w, h = 640, 640
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    mask = _make_person_mask(w, h, 320, 120, 520)
    kps = _make_standing_person_keypoints(320.0, 120.0, 400.0)
    box = BBox(260, 120, 380, 520, confidence=0.95)
    pose = analyze_posture_and_occlusion(kps, "pose", box, mask)
    seg = SegmentationResult(0, mask_area_px=int(mask.sum()), mask_bbox=box, completeness_ratio=1.0)
    hf = HeadFootLocalizer().localize(img, box, pose, seg, mask)
    ref = ReferenceDetector().from_user_specification("a4_paper", bbox_xyxy=(40, 220, 140, 360), known_height_cm=29.7, known_width_cm=21.0)
    geo = CameraGeometryResult(w, h, has_real_intrinsics=False, ground_plane_detected=False, horizon_line_y=None)
    # Relative depth mismatch of 45% (person much farther than handheld A4 sheet!)
    depth = DepthAnalysisResult(
        model_name="depth_anything_v2_small",
        is_metric_depth=False,
        person_median_depth=5.0,
        reference_median_depth=2.75,
        depth_ratio_person_to_ref=1.818,
        depth_discrepancy_ratio=0.45,
        same_depth_plane=False,
        depth_confidence=0.70,
    )

    out = HeightMeasurementEngine().measure_person("person_001", box, seg, pose, hf, ref, geo, depth)
    assert out.measurement_mode == "ai_visual_estimation"
    assert out.ai_estimation_disclaimer is not None
    assert out.measurement_quality["grade"] != "high_confidence"


def test_multiview_triangulation_exact_3d_height() -> None:
    K = np.array([[950.0, 0.0, 640.0], [0.0, 950.0, 360.0], [0.0, 0.0, 1.0]])
    X_foot = np.array([0.1, 0.0, 4.0])
    X_head = np.array([0.1, 1.765, 4.0])  # 176.5 cm true stature

    def make_view(cam_pos: np.ndarray, yaw_deg: float) -> dict:
        rad = math.radians(yaw_deg)
        # World Y-up -> Camera Y-down with yaw
        R_flip = np.diag([1.0, -1.0, 1.0])
        Ry = np.array([[math.cos(rad), 0, math.sin(rad)], [0, 1, 0], [-math.sin(rad), 0, math.cos(rad)]])
        R = R_flip @ Ry
        t = (-R @ cam_pos).reshape(3, 1)
        P = K @ np.hstack([R, t])
        ph = P @ np.append(X_head, 1.0)
        pf = P @ np.append(X_foot, 1.0)
        return {"K": K, "R": R, "t": t, "head_top_xy": (ph[:2] / ph[2]).tolist(), "foot_bottom_xy": (pf[:2] / pf[2]).tolist()}

    views = [make_view(np.array([-1.2, 1.4, 0.0]), -15.0), make_view(np.array([1.2, 1.4, 0.0]), 15.0)]
    res = measure_multiview_triangulation(views)
    assert res.measurement_mode == "multiview_geometry"
    assert res.estimated_height_cm is not None
    assert abs(res.estimated_height_cm - 176.5) < 0.15


def test_fusion_rejects_outlier_and_preserves_trace() -> None:
    fusion = ModelFusionEngine()
    raw = [
        ModelPredictionRecord("m1", "reference_calibrated", 174.8, 2.0, 0.9),
        ModelPredictionRecord("m2", "reference_calibrated", 175.4, 2.2, 0.85),
        ModelPredictionRecord("m3", "reference_calibrated", 175.1, 2.5, 0.8),
        ModelPredictionRecord("m_outlier", "reference_calibrated", 214.0, 3.0, 0.8),
    ]
    trace = fusion.fuse_height_predictions(raw)
    assert trace.conflict_detected is True
    assert "m_outlier" in trace.outliers_rejected
    assert trace.fused_height_cm is not None
    # Must NOT naively average (~184.8cm); must stay near consensus 175.1cm!
    assert abs(trace.fused_height_cm - 175.1) < 0.8
    assert len(trace.raw_predictions) == 4


def test_evaluation_excludes_unlabeled_and_computes_metrics() -> None:
    samples = [
        EvaluationSample("img1", "p1", 174.0, 175.0, (171.0, 177.0), is_calibrated_good_condition=True),
        EvaluationSample("img2", "p2", 168.5, 166.5, (164.0, 172.0), is_calibrated_good_condition=True),
        EvaluationSample("img3", "p3", 181.0, 180.0, (177.0, 185.0), is_calibrated_good_condition=True),
        EvaluationSample("coco_unlabeled", "p4", 172.0, actual_height_cm=None),
    ]
    ev = HeightEvaluationEngine().evaluate(samples)
    assert ev["labeled_samples_evaluated"] == 3
    assert ev["excluded_unlabeled_samples"] == 1
    assert abs(ev["overall_height_metrics"]["mae_cm"] - (1.0 + 2.0 + 1.0) / 3.0) < 0.01
    assert ev["phase01_challenge_target_check"]["all_targets_met"] is True

    # Detection mAP + keypoint error + local/cloud parity
    gt = [[BBox(10, 10, 100, 300, 1.0)]]
    pred = [[BBox(12, 12, 98, 298, 0.95)]]
    dm = compute_detection_map(pred, gt)
    assert dm["mAP_50"] == 1.0
    ke = compute_keypoint_error({"nose": (102.0, 50.0)}, {"nose": (100.0, 50.0)}, normalizer_px=200.0)
    assert ke["mean_error_px"] == 2.0
    parity = compare_local_vs_cloud_predictions(
        [{"image_id": "i1", "person_id": "p1", "measurement_mode": "reference_calibrated", "estimated_height_cm": 175.0, "processing_time_ms": 120.0}],
        [{"image_id": "i1", "person_id": "p1", "measurement_mode": "reference_calibrated", "estimated_height_cm": 175.3, "processing_time_ms": 40.0}],
    )
    assert parity["height_diff_mae_cm"] == 0.3
    assert parity["cloud_speedup_ratio"] == 3.0


def test_multilayer_render_and_pdf_generation(tmp_path: Path) -> None:
    img = np.full((600, 800, 3), 200, dtype=np.uint8)
    # Simple pipeline smoke check with fallback engines
    pipe = HeightVisionPipeline(
        detector_model="opencv_hog",
        segmenter_model="grabcut_fallback",
        pose_model="silhouette_prior_fallback",
        depth_model="geometric_ground_depth",
        device="cpu",
        allow_fallback=True,
    )
    artifacts = pipe.analyze_with_artifacts(img, image_id="smoke_test")
    ov = render_multilayer_overlay(img, artifacts, LayerConfig(show_perspective=True))
    assert ov.shape == img.shape
    pdf_path = generate_measurement_pdf(img, artifacts, tmp_path / "test_report.pdf")
    assert pdf_path.is_file() and pdf_path.stat().st_size > 1000
    assert pdf_path.read_bytes()[:4] == b"%PDF"
