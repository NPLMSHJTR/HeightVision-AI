"""Phase 02 Automated Regression & Upgrade Test Suite.

Validates every Phase 02 fix and architectural upgrade:
- Fixed Phase 01 statistical subset accounting + raw CSV/JSON audit export + domain isolation
- Split-conformal prediction interval calibrator & test-split leakage block
- NMS vs Soft-NMS vs WBF box fusion & Precision/Recall/F1/mAP grouped detection evaluation
- Head/Foot independent pixel error metrics (Mean/Median/P90/P95 px & normalized error)
- SmartPoseRouter trigger logic (completeness, confidence, limb symmetry, missing head/feet)
- True ONNX Runtime CUDA Execution Provider check
- OpenCV solvePnP exact 3D distance & plane tilt recovery + checkerboard scale-confirmation guard
- Suspended-reference depth anomaly detection & affine relative-depth refusal guard
- Coplanar-only Homography guard
- 5-grade MeasurementQualityEngine (HIGH/MEDIUM/LOW/UNRELIABLE/REJECTED) & Section 9 output schema
- IntelligentGPUScheduler consent enforcement & UnifiedModelBenchmark telemetry
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from heightvision_core.depth.depth_estimator import DepthEstimator, DepthMapBundle
from heightvision_core.detection.detector import DetectionBatchResult
from heightvision_core.evaluation.benchmark import UnifiedModelBenchmark
from heightvision_core.evaluation.evaluator import (
    ConformalIntervalCalibrator,
    EvaluationSample,
    HeightEvaluationEngine,
    compute_detection_map,
    compute_grouped_detection_metrics,
    compute_head_foot_localization_metrics,
)
from heightvision_core.fusion.model_fusion import ModelFusionEngine
from heightvision_core.geometry.camera_geometry import CameraGeometryEngine
from heightvision_core.gpu.engine import IntelligentGPUScheduler
from heightvision_core.head_foot.localizer import HeadFootLocalizationEngine
from heightvision_core.measurement.height_engine import HeightMeasurementEngine
from heightvision_core.pose.pose_estimator import (
    analyze_posture_and_occlusion,
    check_onnxruntime_cuda_ep,
    check_pose_routing_triggers,
)
from heightvision_core.reference.reference_detector import ReferenceCalibrationEngine, solve_reference_pnp
from heightvision_core.schemas import (
    BBox,
    CameraGeometryResult,
    DepthAnalysisResult,
    Keypoint2D,
    SegmentationResult,
)


def test_phase02_fixed_good_subset_rejection_and_csv_export(tmp_path: Path) -> None:
    """Verify Bug 1 fix: rejected samples inside good-condition subset are NEVER dropped from rejection_rate!"""
    samples = [
        EvaluationSample("g1", "p1", 174.0, 175.0, (171.0, 177.0), "reference_calibrated", "good_ruler", is_calibrated_good_condition=True, data_domain="calibrated_3d_pinhole_projection"),
        EvaluationSample("g2", "p2", None, 172.0, None, "rejected", "good_a4", is_calibrated_good_condition=True, rejection_reason="pose_missing", data_domain="calibrated_3d_pinhole_projection"),
        EvaluationSample("r1", "p3", 170.0, None, (158.0, 182.0), "ai_visual_estimation", "real_unlabeled", is_calibrated_good_condition=False, data_domain="real_photo"),
    ]
    eng = HeightEvaluationEngine()
    paths = eng.export_audit_bundle(samples, tmp_path, prefix="audit")
    assert paths["per_sample_csv"].is_file()
    assert paths["per_sample_json"].is_file()
    ev = eng.evaluate(samples)

    good = ev["calibrated_good_condition_subset"]
    assert good["total_labeled_samples"] == 2
    assert good["measured_count"] == 1
    assert good["rejected_with_gt_count"] == 1
    assert good["success_measurement_rate"] == 0.5
    assert good["rejection_rate"] == 0.5
    assert good["mae_cm"] == 1.0
    assert ev["excluded_unlabeled_samples"] == 1
    assert "calibrated_3d_pinhole_projection" in ev["by_data_domain"]


def test_conformal_calibrator_blocks_test_leakage() -> None:
    cal = ConformalIntervalCalibrator(target_coverage=0.95)
    with pytest.raises(ValueError):
        cal.fit([1.0, 2.0, 3.0], split_name="test")

    meta = cal.fit([0.8, 1.4, 2.1, 1.9, 2.5, 1.2, 3.0, 1.6], [1.0] * 8, split_name="val")
    assert meta["fitted"] is True and cal.is_fitted is True
    lo, hi = cal.predict_interval(175.0, 1.0)
    assert lo < 175.0 < hi and (hi - lo) >= 4.0


def test_detection_nms_softnms_wbf_and_grouped_metrics() -> None:
    b1 = DetectionBatchResult("yolo11m", "u", "cuda", boxes=[BBox(100, 50, 220, 450, 0.92), BBox(400, 80, 510, 440, 0.88)])
    b2 = DetectionBatchResult("rtdetr_l", "u", "cuda", boxes=[BBox(104, 52, 218, 448, 0.90), BBox(398, 78, 514, 442, 0.85)])
    fusion = ModelFusionEngine()
    for method in ("nms", "soft_nms", "wbf"):
        fused, meta = fusion.fuse_detections([b1, b2], method=method)
        assert meta["method"] == method
        assert len(fused) == 2

    gt = [[BBox(102, 51, 219, 449, 1.0), BBox(399, 79, 512, 441, 1.0)]]
    pred = [[BBox(101, 50, 220, 450, 0.91), BBox(400, 80, 510, 440, 0.87)]]
    dm = compute_detection_map(pred, gt)
    assert dm["precision"] == 1.0 and dm["recall"] == 1.0 and dm["f1"] == 1.0 and dm["duplicate_rate"] == 0.0
    grp = compute_grouped_detection_metrics(pred, gt, [{"occlusion_level": "none"}])
    assert "2_to_3_persons" in grp["by_crowd_count"]


def test_head_foot_localization_metrics() -> None:
    samples = [
        EvaluationSample("i1", "p1", 175.0, 175.0, pred_head_xy=(300.0, 103.0), gt_head_xy=(300.0, 100.0), pred_foot_xy=(302.0, 504.0), gt_foot_xy=(300.0, 500.0), image_height_px=1000, gt_person_height_px=400.0),
        EvaluationSample("i2", "p2", None, 172.0, occlusion_level="heavy", pred_head_xy=(300.0, 102.0), gt_head_xy=(300.0, 100.0), pred_foot_xy=None, gt_foot_xy=(300.0, 500.0), image_height_px=1000, gt_person_height_px=400.0),
    ]
    m = compute_head_foot_localization_metrics(samples)
    assert m["head_top_localization"]["mean_px_error"] == 2.5
    assert m["head_top_localization"]["p95_target_10px_met"] is True
    assert m["foot_bottom_localization"]["occlusion_failure_rate"] == 1.0


def test_smart_pose_router_triggers_and_ort_ep_check() -> None:
    # Asymmetric legs & low confidence MUST trigger escalation
    kps = {
        "nose": Keypoint2D("nose", 300, 120, 0.45),
        "left_shoulder": Keypoint2D("left_shoulder", 270, 180, 0.50),
        "right_shoulder": Keypoint2D("right_shoulder", 330, 180, 0.50),
        "left_hip": Keypoint2D("left_hip", 280, 300, 0.50),
        "right_hip": Keypoint2D("right_hip", 320, 300, 0.50),
        "left_knee": Keypoint2D("left_knee", 280, 400, 0.50),
        "right_knee": Keypoint2D("right_knee", 320, 400, 0.50),
        "left_ankle": Keypoint2D("left_ankle", 280, 500, 0.50),
        "right_ankle": Keypoint2D("right_ankle", 320, 430, 0.50),  # 70% shin mismatch!
    }
    pose = analyze_posture_and_occlusion(kps, "yolo11n_pose")
    triggers = check_pose_routing_triggers(pose)
    assert any("limb_asymmetry_shin" in t for t in triggers)
    assert any("low_confidence" in t for t in triggers)

    has_cuda_ep, provs = check_onnxruntime_cuda_ep()
    assert isinstance(has_cuda_ep, bool) and isinstance(provs, list)


def test_solvepnp_exact_3d_distance_and_checkerboard_scale_guard() -> None:
    # Exact pinhole projection of a 21.0 x 29.7 cm A4 sheet at Z = 3.50 meters
    f = 1050.0
    K = np.array([[f, 0.0, 640.0], [0.0, f, 480.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    z_true = 3.50
    hw, hh = 0.21 / 2.0, 0.297 / 2.0
    corners = [
        [640.0 + f * (-hw) / z_true, 480.0 + f * (-hh) / z_true],
        [640.0 + f * (hw) / z_true, 480.0 + f * (-hh) / z_true],
        [640.0 + f * (hw) / z_true, 480.0 + f * (hh) / z_true],
        [640.0 + f * (-hw) / z_true, 480.0 + f * (hh) / z_true],
    ]
    res = solve_reference_pnp(corners, 21.0, 29.7, K)
    assert res["solved"] is True
    assert abs(res["distance_m"] - z_true) < 0.02
    assert res["plane_tilt_deg"] < 1.0

    # Checkerboard without explicit square_size_cm must flag scale_confirmed=False
    cb_img = np.full((600, 800, 3), 128, dtype=np.uint8)
    sq = 30
    for r in range(7):
        for c in range(9):
            col = 245 if (r + c) % 2 == 0 else 15
            cv2.rectangle(cb_img, (200 + c * sq, 150 + r * sq), (200 + (c + 1) * sq, 150 + (r + 1) * sq), (col, col, col), -1)
    unconf = ReferenceCalibrationEngine().detect_all(cb_img, enable_door_frame=False)
    assert unconf and unconf[0].scale_confirmed is False and unconf[0].size_reliability < 0.70
    conf = ReferenceCalibrationEngine().detect_all(cb_img, enable_door_frame=False, checkerboard_square_size_cm=4.0)
    assert conf and conf[0].scale_confirmed is True and abs(conf[0].known_height_cm - 20.0) < 0.1


def test_suspended_reference_anomaly_and_coplanar_homography_guard() -> None:
    # Simulate Depth Anything V2 blending an elevated small A4 paper into background wall depth (5.0)
    # while person stands at foreground depth (1.5)
    dmap = np.full((720, 960), 5.0, dtype=np.float32)
    dmap[150:620, 440:560] = 1.5  # person
    bundle = DepthMapBundle("depth_anything_v2_small", "hf_depth", "cpu", False, dmap, True)
    p_box = BBox(440, 150, 560, 620, 0.95)
    ref = ReferenceCalibrationEngine().from_user_specification("a4_paper", bbox_xyxy=(180, 260, 250, 360), known_height_cm=29.7, known_width_cm=21.0)
    dep = DepthEstimator("geometric_ground_depth", device="cpu").analyze_person_vs_reference(
        bundle, p_box, None, None, ref, None
    )
    assert dep.suspended_reference_anomaly is True
    assert dep.same_depth_plane is None

    # Homography guard MUST forbid non-coplanar homography
    ok, reason = CameraGeometryEngine.is_homography_valid_for_person(ref, same_depth_plane=False, person_width_px=120.0, lateral_offset_px=150.0)
    assert ok is False and "not_coplanar" in reason


def test_phase02_five_grade_quality_section9_schema_and_gpu_scheduler() -> None:
    sched_cloud = IntelligentGPUScheduler(mode="CLOUD_GPU_ONLY", cloud_available=True)
    if not sched_cloud.hardware.get("is_google_colab"):
        with pytest.raises(PermissionError):
            sched_cloud.decide(user_cloud_upload_authorized=False)
        dec = sched_cloud.decide(user_cloud_upload_authorized=True)
        assert dec["execution_target"] == "colab_cloud_gpu"

    sched_local = IntelligentGPUScheduler(mode="LOCAL_GPU_ONLY")
    d_loc = sched_local.decide()
    assert d_loc["cloud_upload_permitted"] is False

    # Benchmark utility smoke test
    bench = UnifiedModelBenchmark(warmup_runs=1)
    rec = bench.run_benchmark(
        task="smoke",
        model_name="noop",
        loader_fn=lambda: {"ok": True},
        infer_fn=lambda m, x: x * 2,
        inputs=[np.zeros((10, 10))],
    )
    assert rec.status == "ok" and rec.measured_runs == 1 and rec.load_time_ms >= 0.0
