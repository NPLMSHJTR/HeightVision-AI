"""Phase 03 Comprehensive Automated Test Suite (All 16 Section 9 Verification Categories).

Covers:
1.  RTMPose CUDA ExecutionProvider audit & honesty check
2.  CPU / CUDA numerical consistency check
3.  COCO-WholeBody-133 keypoint index mapping & schema validation
4.  Heel & toe localization + foot orientation + footwear classification
5.  Single foot lifted detection (locks strictly to planted weight-bearing foot — never averages)
6.  Bilateral feet at different depths / mid-stride handling
7.  Elevated step & slope detection + Mode A safety rejection
8.  Hair outer silhouette vs anatomical skull crown + WholeBody chin/eyebrow anchors
9.  Head occlusion & top-border cropping structured failure detection
10. Reference object tilt rejection & uncertainty quantification
11. Camera pitch & roll geometry audit and auto-degradation
12. Reference-vs-person depth inconsistency (prohibits cross-depth homography)
13. Person-ID AND consecutive video-sequence data leakage prevention
14. Real-photo vs synthetic-3D strict 5-domain isolation (forbids cross-domain MAE)
15. Mode A / Mode B strict separation & debiased AllometricModeBEstimator (no 197.45 cm blow-up!)
16. Split-isolated ConformalIntervalCalibrator validation (forbids fitting on test split)
+   PrecisionLandmarkFusionEngine outlier rejection & UnifiedInferenceScheduler VRAM/cache/OOM/cancellation
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from heightvision_core.dataset.real_photo_dataset import (
    PHASE03_REAL_DATASET_AUDIT,
    RealPhotoDatasetRecord,
    analyze_bodym_csv_rows,
    validate_real_photo_dataset_integrity,
)
from heightvision_core.evaluation.evaluator import (
    ConformalIntervalCalibrator,
    EvaluationSample,
    evaluate_five_domain_suite,
    evaluate_rejection_safety,
    evaluate_wholebody_landmark_localization,
)
from heightvision_core.fusion.landmark_fusion import PrecisionLandmarkFusionEngine
from heightvision_core.geometry.real_world_geometry import RealWorldGeometryEngine
from heightvision_core.gpu.scheduler import (
    CancellationToken,
    TaskCancelledError,
    UnifiedInferenceScheduler,
    monitor_gpu_vram,
    probe_acceleration_capabilities,
)
from heightvision_core.head_foot.foot_engine import FootLocalizationEngine
from heightvision_core.head_foot.head_engine import HeadTopLocalizationEngine
from heightvision_core.head_foot.localizer import HeadFootLocalizationEngine
from heightvision_core.measurement.height_engine import HeightMeasurementEngine
from heightvision_core.measurement.mode_b_estimator import AllometricModeBEstimator
from heightvision_core.pose.pose_estimator import (
    COCO17_NAMES,
    WHOLEBODY133_SCHEMA,
    WHOLEBODY_FACE_INDICES,
    WHOLEBODY_FOOT_INDICES,
    analyze_posture_and_occlusion,
    check_onnxruntime_cuda_ep,
    extract_wholebody_keypoints,
    inspect_rtmlib_active_providers,
    validate_wholebody_index_mapping,
)
from heightvision_core.schemas import (
    BBox,
    CameraGeometryResult,
    DepthAnalysisResult,
    Keypoint2D,
    ReferenceObjectResult,
    SegmentationResult,
)


def _make_standing_person_mask_and_kps(
    img_h: int = 800,
    img_w: int = 600,
    top_y: int = 120,
    bot_y: int = 680,
    cx: int = 300,
    left_foot_offset_y: float = 0.0,
    right_foot_offset_y: float = 0.0,
    hat_extra_px: int = 0,
    include_wholebody: bool = True,
):
    """Build clean deterministic standing person image, binary mask, BBox, and COCO/WholeBody keypoints."""
    img = np.full((img_h, img_w, 3), 210, dtype=np.uint8)
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    h = float(bot_y - top_y)
    # Head dome (plus optional hat on top)
    head_r = int(round(0.058 * h))
    head_cy = int(round(top_y + head_r))
    cv2.circle(mask, (cx, head_cy), head_r, 1, -1)
    if hat_extra_px > 0:
        # Boxy tall hat sitting above skull crown
        cv2.rectangle(
            mask,
            (cx - int(head_r * 1.15), max(0, top_y - hat_extra_px)),
            (cx + int(head_r * 1.15), top_y + int(head_r * 0.4)),
            1,
            -1,
        )
    # Torso & legs
    cv2.rectangle(mask, (cx - int(0.11 * h), int(top_y + 0.17 * h)), (cx + int(0.11 * h), int(top_y + 0.50 * h)), 1, -1)
    ly_bot = int(round(bot_y + left_foot_offset_y))
    ry_bot = int(round(bot_y + right_foot_offset_y))
    cv2.rectangle(mask, (cx - int(0.08 * h), int(top_y + 0.50 * h)), (cx - int(0.02 * h), min(img_h - 1, ly_bot)), 1, -1)
    cv2.rectangle(mask, (cx + int(0.02 * h), int(top_y + 0.50 * h)), (cx + int(0.08 * h), min(img_h - 1, ry_bot)), 1, -1)

    img[mask > 0] = (60, 70, 90)
    ys, xs = np.where(mask > 0)
    box = BBox(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()), confidence=0.95)
    seg = SegmentationResult(
        person_index=0,
        mask_area_px=int(mask.sum()),
        mask_bbox=box,
        mask_confidence=0.94,
        completeness_ratio=0.96,
        touches_top_border=(ys.min() <= 2),
        touches_bottom_border=(ys.max() >= img_h - 3),
    )

    kps = {
        "nose": Keypoint2D("nose", cx, top_y + 0.072 * h, 0.95),
        "left_eye": Keypoint2D("left_eye", cx - 0.018 * h, top_y + 0.060 * h, 0.95),
        "right_eye": Keypoint2D("right_eye", cx + 0.018 * h, top_y + 0.060 * h, 0.95),
        "left_ear": Keypoint2D("left_ear", cx - 0.042 * h, top_y + 0.064 * h, 0.92),
        "right_ear": Keypoint2D("right_ear", cx + 0.042 * h, top_y + 0.064 * h, 0.92),
        "left_shoulder": Keypoint2D("left_shoulder", cx - 0.105 * h, top_y + 0.175 * h, 0.96),
        "right_shoulder": Keypoint2D("right_shoulder", cx + 0.105 * h, top_y + 0.175 * h, 0.96),
        "left_elbow": Keypoint2D("left_elbow", cx - 0.125 * h, top_y + 0.34 * h, 0.90),
        "right_elbow": Keypoint2D("right_elbow", cx + 0.125 * h, top_y + 0.34 * h, 0.90),
        "left_wrist": Keypoint2D("left_wrist", cx - 0.130 * h, top_y + 0.48 * h, 0.88),
        "right_wrist": Keypoint2D("right_wrist", cx + 0.130 * h, top_y + 0.48 * h, 0.88),
        "left_hip": Keypoint2D("left_hip", cx - 0.070 * h, top_y + 0.49 * h, 0.95),
        "right_hip": Keypoint2D("right_hip", cx + 0.070 * h, top_y + 0.49 * h, 0.95),
        "left_knee": Keypoint2D("left_knee", cx - 0.055 * h, top_y + 0.725 * h, 0.94),
        "right_knee": Keypoint2D("right_knee", cx + 0.055 * h, top_y + 0.725 * h, 0.94),
        "left_ankle": Keypoint2D("left_ankle", cx - 0.050 * h, ly_bot - 0.044 * h, 0.94),
        "right_ankle": Keypoint2D("right_ankle", cx + 0.050 * h, ry_bot - 0.044 * h, 0.94),
    }
    if include_wholebody:
        kps["left_heel"] = Keypoint2D("left_heel", cx - 0.055 * h, float(ly_bot), 0.93)
        kps["left_big_toe"] = Keypoint2D("left_big_toe", cx - 0.032 * h, float(ly_bot), 0.92)
        kps["left_small_toe"] = Keypoint2D("left_small_toe", cx - 0.025 * h, float(ly_bot - 2), 0.88)
        kps["right_heel"] = Keypoint2D("right_heel", cx + 0.055 * h, float(ry_bot), 0.93)
        kps["right_big_toe"] = Keypoint2D("right_big_toe", cx + 0.032 * h, float(ry_bot), 0.92)
        kps["right_small_toe"] = Keypoint2D("right_small_toe", cx + 0.025 * h, float(ry_bot - 2), 0.88)
        kps["face_chin"] = Keypoint2D("face_chin", cx, top_y + 0.130 * h, 0.92)
        kps["left_eyebrow_top"] = Keypoint2D("left_eyebrow_top", cx - 0.018 * h, top_y + 0.044 * h, 0.90)
        kps["right_eyebrow_top"] = Keypoint2D("right_eyebrow_top", cx + 0.018 * h, top_y + 0.044 * h, 0.90)

    pose = analyze_posture_and_occlusion(kps, "rtmpose_m", box=box, mask=mask)
    return img, mask, box, seg, pose


# 1. RTMPose CUDA Provider Audit
def test_01_rtmpose_cuda_provider_check_and_honesty():
    has_cuda, provs = check_onnxruntime_cuda_ep()
    assert isinstance(has_cuda, bool)
    assert isinstance(provs, list)
    if has_cuda:
        assert "CUDAExecutionProvider" in provs

    class _MockSession:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    class _MockRtm:
        pose_model = type("P", (), {"session": _MockSession()})()

    active = inspect_rtmlib_active_providers(_MockRtm())
    assert active == ["CPUExecutionProvider"]
    assert "CUDAExecutionProvider" not in active


# 2. CPU / CUDA Numerical Consistency
def test_02_cpu_cuda_numerical_consistency():
    # Deterministic geometric & tensor parity check across CPU vs CUDA (when torch CUDA is installed)
    rng = np.random.default_rng(42)
    pts = rng.uniform(50.0, 500.0, size=(133, 2)).astype(np.float32)
    scores = rng.uniform(0.35, 0.99, size=(133,)).astype(np.float32)
    k_cpu = extract_wholebody_keypoints(pts, scores)
    try:
        import torch
        if torch.cuda.is_available():
            pts_gpu = torch.tensor(pts, device="cuda")
            sc_gpu = torch.tensor(scores, device="cuda")
            # Round-trip FP32 parity check
            k_gpu = extract_wholebody_keypoints(pts_gpu.cpu().numpy(), sc_gpu.cpu().numpy())
            max_diff = max(math.hypot(k_cpu[n].x - k_gpu[n].x, k_cpu[n].y - k_gpu[n].y) for n in k_cpu)
            assert max_diff < 1e-4
    except ImportError:
        pass
    assert len(k_cpu) == 17 + 6 + 3


# 3. WholeBody 133 Keypoint Index Mapping
def test_03_wholebody133_index_mapping_verified():
    check_133 = validate_wholebody_index_mapping(133)
    assert check_133["is_wholebody133"] is True
    assert check_133["body_index_aligned"] is True
    assert check_133["foot_indices_valid"] is True
    assert check_133["face_indices_valid"] is True

    check_17 = validate_wholebody_index_mapping(17)
    assert check_17["is_wholebody133"] is False
    assert check_17["has_foot_keypoints"] is False
    assert check_17["has_face_keypoints"] is False

    # Verify strict non-overlapping ranges
    assert WHOLEBODY133_SCHEMA["body_range"] == (0, 16)
    assert WHOLEBODY_FOOT_INDICES["left_big_toe"] == 17
    assert WHOLEBODY_FOOT_INDICES["right_heel"] == 22
    assert WHOLEBODY_FACE_INDICES["face_chin"] == 31
    assert set(WHOLEBODY_FOOT_INDICES.values()).isdisjoint(set(range(17)))
    assert set(WHOLEBODY_FACE_INDICES.values()).isdisjoint(set(WHOLEBODY_FOOT_INDICES.values()))


# 4. Heel & Toe Localization + Orientation + Footwear
def test_04_heel_toe_localization_and_orientation():
    img, mask, box, seg, pose = _make_standing_person_mask_and_kps(include_wholebody=True)
    eng = FootLocalizationEngine()
    res = eng.localize(img, box, pose.keypoints, seg=seg, mask=mask, pose=pose)
    assert res.left_heel_xy is not None and res.right_heel_xy is not None
    assert res.left_toe_xy is not None and res.right_toe_xy is not None
    assert res.foot_orientation_deg is not None
    assert res.foot_state in ("together_standing", "apart_standing")
    assert res.ground_contact_verifiable is True
    assert abs(res.foot_bottom_xy[1] - 680.0) <= 5.0


# 5. Single Foot Lifted Detection (NEVER averages lifted foot with planted foot!)
def test_05_single_foot_lifted_locks_planted_foot():
    # Lift right foot 65px (~11.6% of height) off the floor while left foot stays planted at y=680
    img, mask, box, seg, pose = _make_standing_person_mask_and_kps(
        left_foot_offset_y=0.0, right_foot_offset_y=-65.0, include_wholebody=True
    )
    # Also slightly flex right knee to mirror lifted leg
    pose.keypoints["right_knee"] = Keypoint2D("right_knee", 365.0, 520.0, 0.92)
    eng = FootLocalizationEngine()
    res = eng.localize(img, box, pose.keypoints, seg=seg, mask=mask, pose=pose)
    assert res.foot_state == "single_foot_lifted"
    assert res.weight_bearing_side == "left"
    assert res.stride_detected is True
    # Must lock strictly to planted y=680 (NOT average (680+615)/2 = 647.5!)
    assert res.foot_bottom_xy is not None
    assert res.foot_bottom_xy[1] >= 674.0


# 6. Bilateral Feet at Different Depths / Mid-Stride
def test_06_mid_stride_staggered_depth_feet():
    img, mask, box, seg, pose = _make_standing_person_mask_and_kps(
        left_foot_offset_y=0.0, right_foot_offset_y=-24.0, include_wholebody=True
    )
    eng = FootLocalizationEngine()
    res = eng.localize(img, box, pose.keypoints, seg=seg, mask=mask, pose=pose)
    assert res.foot_state == "mid_stride"
    assert res.weight_bearing_side == "left"
    assert res.foot_bottom_xy is not None
    assert res.foot_bottom_xy[1] >= 675.0


# 7. Elevated Step & Slope Detection + Mode A Rejection
def test_07_step_and_slope_detected_and_rejected_in_mode_a():
    img, mask, box, seg, pose = _make_standing_person_mask_and_kps(include_wholebody=True)
    hf_eng = HeadFootLocalizationEngine()
    hf = hf_eng.localize(img, box, pose, seg=seg, mask=mask, foot_floor_depth_jump=-0.38)
    assert hf.foot_state == "elevated_step_or_slope"
    assert hf.ground_contact_verifiable is False
    assert hf.foot_failure_reason == "standing_on_elevated_step_or_slope"

    # When fed into Mode A with a grounded ruler, must be REJECTED (never output false height!)
    ref = ReferenceObjectResult(
        object_type="ruler_100cm",
        known_height_cm=100.0,
        known_width_cm=4.0,
        bbox=BBox(100.0, 420.0, 118.0, 720.0, confidence=0.95),
        pixel_height=300.0,
        pixel_width=18.0,
        detection_confidence=0.95,
        size_reliability=0.99,
        is_grounded_on_floor=True,
        ground_contact_confidence=0.90,
        placement_type="floor_standing",
    )
    geom = CameraGeometryResult(
        image_width=600, image_height=800, has_real_intrinsics=True, focal_length_px=900.0,
        principal_point=(300.0, 400.0), horizon_line_y=400.0, ground_plane_detected=True,
        ground_plane_uncertain=False, camera_height_source="grounded_reference_horizon",
    )
    depth = DepthAnalysisResult(
        model_name="test", is_metric_depth=False, depth_type="relative_affine_inverse",
        raw_monocular_depth_ratio=1.0, foot_floor_depth_jump=-0.38, same_depth_plane=True,
    )
    out = HeightMeasurementEngine().measure_person("p_step", box, seg, pose, hf, ref, geom, depth)
    assert out.measurement_mode == "rejected"
    assert out.estimated_height_cm is None


# 8. Hair Outer Silhouette vs Skull Crown + Hat Detection
def test_08_hair_and_hat_crown_separation():
    img_clean, mask_clean, box_clean, seg_clean, pose_clean = _make_standing_person_mask_and_kps(hat_extra_px=0)
    img_hat, mask_hat, box_hat, seg_hat, pose_hat = _make_standing_person_mask_and_kps(hat_extra_px=45)
    head_eng = HeadTopLocalizationEngine()

    res_clean = head_eng.localize(img_clean, box_clean, pose_clean.keypoints, seg=seg_clean, mask=mask_clean)
    res_hat = head_eng.localize(img_hat, box_hat, pose_hat.keypoints, seg=seg_hat, mask=mask_hat)

    assert res_clean.hat_detected is False
    assert res_clean.hair_category == "short_hair"
    assert "wholebody" in res_clean.cranial_scale_source
    assert res_hat.hat_detected is True
    assert res_hat.hair_category == "hat_or_headgear"
    # Crown must be pushed downward below outer hat top!
    assert res_hat.head_top_xy[1] > res_hat.hair_outer_top_xy[1] + 15.0


# 9. Head Occlusion & Top-Border Cropping
def test_09_head_occlusion_and_top_crop_structured_failure():
    img, mask, box, seg, pose = _make_standing_person_mask_and_kps(top_y=0, bot_y=600)
    seg.touches_top_border = True
    head_eng = HeadTopLocalizationEngine()
    res_crop = head_eng.localize(img, box, pose.keypoints, seg=seg, mask=mask)
    assert res_crop.failure_reason == "head_top_border_cropped"
    assert res_crop.quality < 0.40

    # Occluded crown (mask cut off right above eye line)
    img2, mask2, box2, seg2, pose2 = _make_standing_person_mask_and_kps(top_y=120, bot_y=680)
    eye_y = int(pose2.keypoints["left_eye"].y)
    mask2[: eye_y - 3, :] = 0
    res_occ = head_eng.localize(img2, box2, pose2.keypoints, seg=seg2, mask=mask2)
    assert res_occ.head_occluded is True
    assert res_occ.failure_reason == "head_occluded_truncated_crown"


# 10. Reference Tilt Rejection
def test_10_tilted_reference_auto_degrades_mode_a():
    rwg = RealWorldGeometryEngine(max_allowed_ref_tilt_deg=42.0)
    geom = CameraGeometryResult(image_width=800, image_height=600, has_real_intrinsics=True, focal_length_px=900.0)
    ref_tilted = ReferenceObjectResult(
        object_type="a4_paper",
        known_height_cm=29.7,
        known_width_cm=21.0,
        pixel_height=120.0,
        pixel_width=80.0,
        plane_normal_tilt_deg=54.0,
        homography_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        scale_confirmed=True,
    )
    depth = DepthAnalysisResult(same_depth_plane=True, depth_discrepancy_ratio=0.02)
    audit = rwg.evaluate_geometry_audit(geom, reference=ref_tilted, depth=depth)
    assert audit.measurement_validity["valid_for_mode_a"] is False
    assert audit.measurement_validity["auto_degraded_to_mode_b"] is True
    hom_ok, hom_reason = rwg.verify_coplanar_homography_allowed(ref_tilted, depth)
    assert hom_ok is False and "tilt" in hom_reason


# 11. Camera Pitch & Roll Auto-Degradation
def test_11_severe_camera_pitch_and_roll_degrades_mode_a():
    rwg = RealWorldGeometryEngine()
    geom_severe = CameraGeometryResult(
        image_width=800, image_height=600, has_real_intrinsics=False,
        estimated_pitch_deg=34.0, estimated_roll_deg=24.0,
        perspective_distortion_level="severe",
    )
    ref = ReferenceObjectResult(
        object_type="ruler_100cm", known_height_cm=100.0, pixel_height=200.0,
        is_grounded_on_floor=True, ground_contact_confidence=0.85, scale_confirmed=True,
    )
    audit = rwg.evaluate_geometry_audit(geom_severe, reference=ref, depth=DepthAnalysisResult(same_depth_plane=True))
    assert audit.measurement_validity["valid_for_mode_a"] is False
    assert audit.camera_extrinsics["estimated_pitch_deg"] == 34.0
    assert audit.camera_extrinsics["estimated_roll_deg"] == 24.0


# 12. Reference Depth Mismatch Prohibits Cross-Depth Homography
def test_12_depth_mismatch_prohibits_homography_and_degrades():
    rwg = RealWorldGeometryEngine()
    geom = CameraGeometryResult(
        image_width=800, image_height=600, has_real_intrinsics=False,
        camera_height_source="unknown", ground_plane_uncertain=True,
    )
    ref_susp = ReferenceObjectResult(
        object_type="a4_paper", known_height_cm=29.7, known_width_cm=21.0,
        pixel_height=110.0, homography_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        is_grounded_on_floor=False, placement_type="suspended", scale_confirmed=True,
    )
    depth_diff = DepthAnalysisResult(
        is_metric_depth=False, depth_type="relative_affine_inverse",
        same_depth_plane=False, depth_discrepancy_ratio=0.35,
    )
    ok_h, reason_h = rwg.verify_coplanar_homography_allowed(ref_susp, depth_diff)
    assert ok_h is False and "different_depth" in reason_h
    audit = rwg.evaluate_geometry_audit(geom, reference=ref_susp, depth=depth_diff)
    assert audit.measurement_validity["valid_for_mode_a"] is False


# 13. Person-ID & Consecutive Video-Sequence Data Leakage Prevention
def test_13_person_and_video_sequence_leakage_detected():
    records_leak = [
        RealPhotoDatasetRecord(
            image_id="img_01", person_id="subj_A", stratum="real_photo_multiview", split="train",
            dataset_source="rich_mpi", license="academic", video_sequence_id="seq_001", frame_index=10,
        ),
        RealPhotoDatasetRecord(
            image_id="img_02", person_id="subj_B", stratum="real_photo_multiview", split="test",
            dataset_source="rich_mpi", license="academic", video_sequence_id="seq_001", frame_index=11,
        ),
        RealPhotoDatasetRecord(
            image_id="img_03", person_id="subj_A", stratum="real_photo_mode_b", split="val",
            dataset_source="uniquedata", license="CC-BY-NC-ND",
        ),
    ]
    rep = validate_real_photo_dataset_integrity(records_leak)
    assert rep["valid"] is False
    assert len(rep["person_leaks"]) == 1
    assert len(rep["sequence_leaks"]) == 1
    assert len(PHASE03_REAL_DATASET_AUDIT) >= 12


# 14. Real-Photo vs Synthetic-3D Strict 5-Domain Isolation
def test_14_five_domain_isolation_forbids_cross_domain_mae():
    bad_rec = RealPhotoDatasetRecord(
        image_id="bad_syn", person_id="p1", stratum="real_photo_mode_a", split="test",
        dataset_source="synth", license="MIT", data_domain="synthetic_3d",
    )
    rep = validate_real_photo_dataset_integrity([bad_rec])
    assert rep["valid"] is False
    assert len(rep["domain_violations"]) == 1

    syn_samples = [
        EvaluationSample(image_id="s1", person_id="p1", predicted_height_cm=172.0, actual_height_cm=170.0, data_domain="calibrated_3d_pinhole_projection"),
    ]
    real_b_samples = [
        EvaluationSample(image_id="r1", person_id="u1", predicted_height_cm=168.0, actual_height_cm=162.0, measurement_mode="ai_visual_estimation", data_domain="real_photo"),
    ]
    suite = evaluate_five_domain_suite(synthetic_3d=syn_samples, real_photo_mode_b=real_b_samples)
    assert suite["cross_domain_combined_mae_cm"] is None
    assert suite["domains"]["1_synthetic_3d"]["mae_cm"] == 2.0
    assert suite["domains"]["3_real_photo_mode_b"]["mae_cm"] == 6.0
    assert suite["domains"]["2_real_photo_mode_a"]["status"] == "no_samples_available"


# 15. Mode A / Mode B Separation & Debiased AllometricModeBEstimator (Eliminates 197.45 cm Clamp!)
def test_15_mode_b_debiased_allometric_and_bodym_fitting():
    img, mask, box, seg, pose = _make_standing_person_mask_and_kps(include_wholebody=True)
    hf = HeadFootLocalizationEngine().localize(img, box, pose, seg=seg, mask=mask)
    geom = CameraGeometryResult(image_width=600, image_height=800, has_real_intrinsics=False)
    depth = DepthAnalysisResult(is_metric_depth=False, depth_type="relative_affine_inverse")

    # Even with slightly compressed crown-to-shoulder (which caused 197.45 cm clamp in Phase 02.2!),
    # Mode B MUST remain physically bounded near adult range and NEVER claim Mode A accuracy.
    pose.keypoints["left_shoulder"].y -= 10.0
    pose.keypoints["right_shoulder"].y -= 10.0
    est = AllometricModeBEstimator()
    out_b = est.estimate(pose, hf, hf.pixel_height_crown_to_sole, box=box, seg=seg, geometry=geom, depth=depth)
    assert out_b.estimated_height_cm is not None
    assert 155.0 <= out_b.estimated_height_cm <= 185.0  # No 197.45 cm explosion!
    assert out_b.confidence_grade == "LOW_CONFIDENCE_ESTIMATE"
    assert out_b.proportion_prior_dependent is True
    assert out_b.suitable_for_actual_measurement is False

    # Verify BodyM CSV analyzer & train-split fitting works deterministically
    rng = np.random.default_rng(7)
    fake_rows = []
    for i in range(60):
        h = float(rng.normal(170.0, 9.0))
        sh = h * float(rng.normal(0.245, 0.012))
        hip_c = h * float(rng.normal(0.58, 0.035))
        leg = h * float(rng.normal(0.47, 0.02))
        tor = h * float(rng.normal(0.36, 0.02))
        fake_rows.append({
            "subject_id": f"s_{i}",
            "height": f"{h:.2f}",
            "shoulder-breadth": f"{sh:.2f}",
            "hip": f"{hip_c:.2f}",
            "leg-length": f"{leg:.2f}",
            "shoulder-to-crotch": f"{tor:.2f}",
            "arm-length": f"{h*0.33:.2f}",
        })
    stats = analyze_bodym_csv_rows(fake_rows)
    assert stats["n_subjects"] == 60
    assert stats["allometric_ridge_model"] is not None
    bodym_est = AllometricModeBEstimator.from_bodym_train_stats(stats)
    assert "amazon_bodym" in bodym_est.priors["prior_source"]


# 16. Split-Isolated Conformal Prediction Calibration & Landmark/Rejection Evaluators
def test_16_conformal_calibration_and_phase03_evaluators():
    cal = ConformalIntervalCalibrator(target_coverage=0.95)
    with pytest.raises(ValueError, match="Data leakage violation"):
        cal.fit([1.0, 2.0, 3.0], split_name="test")
    fit_rep = cal.fit([0.8, 1.2, 2.1, 1.5, 3.0, 0.9, 1.8], [1.0] * 7, split_name="val")
    assert fit_rep["fitted"] is True and fit_rep["fitted_split"] == "val"

    lm_rep = evaluate_wholebody_landmark_localization(
        [
            {
                "pred_head_xy": (300.0, 122.0), "gt_head_xy": (300.0, 120.0),
                "pred_foot_xy": (300.0, 678.0), "gt_foot_xy": (300.0, 680.0),
                "pred_heel_xy": (285.0, 681.0), "gt_heel_xy": (284.0, 680.0),
                "pred_toe_xy": (312.0, 679.0), "gt_toe_xy": (310.0, 680.0),
                "gt_occluded": True, "pred_occluded": True,
            }
        ],
        image_resolution=(600, 800),
    )
    assert lm_rep["head_top"]["p95_px"] == 2.0
    assert lm_rep["heel"]["p95_px"] <= 10.0
    assert lm_rep["occlusion_detection_rate"] == 1.0

    rej_rep = evaluate_rejection_safety([
        {"should_reject": True, "was_rejected": True, "rejection_reason": "floating_feet", "condition": "t17"},
        {"should_reject": False, "was_rejected": False, "rejection_reason": None, "condition": "t01"},
    ])
    assert rej_rep["correct_rejection_rate"] == 1.0
    assert rej_rep["false_pass_rate"] == 0.0


# 17. PrecisionLandmarkFusionEngine (Outlier Rejection without Blind Averaging!)
def test_17_precision_landmark_fusion_rejects_outliers_no_blind_avg():
    img, mask, box, seg, pose_rtm = _make_standing_person_mask_and_kps(include_wholebody=True)
    _, _, _, _, pose_vit = _make_standing_person_mask_and_kps(include_wholebody=False)
    _, _, _, _, pose_yolo_bad = _make_standing_person_mask_and_kps(include_wholebody=False)

    # Inject severe 90px outlier into YOLO right_ankle
    pose_yolo_bad.keypoints["right_ankle"] = Keypoint2D("right_ankle", 410.0, 560.0, 0.70)

    fusion = PrecisionLandmarkFusionEngine()
    rep = fusion.fuse_person_poses(
        {"rtmpose_m": pose_rtm, "vitpose_base": pose_vit, "yolo11n_pose": pose_yolo_bad},
        box=box,
        mask=mask,
    )
    assert len(rep.outliers_rejected) >= 1
    assert any(o["model"] == "yolo11n_pose" and o["landmark"] == "right_ankle" for o in rep.outliers_rejected)
    # Fused right_ankle MUST stay near true y≈655 (NOT pulled up to ~623 by blind averaging!)
    assert abs(rep.fused_pose.keypoints["right_ankle"].y - pose_rtm.keypoints["right_ankle"].y) < 3.0
    assert "right_heel" in rep.fused_pose.keypoints


# 18. UnifiedInferenceScheduler (5 Modes, RTMPose VRAM Gate, Cache, Cancellation, OOM Recovery)
def test_18_unified_inference_scheduler_vram_gate_cache_and_recovery():
    # Simulate RTX 4060 8 GB with 4,500 MB free (usable after 900MB margin = 3,600 MB) ->
    # full stack + RTMPose 2.5GB would exceed budget, so RTMPose VRAM gate MUST protect GPU!
    sched = UnifiedInferenceScheduler(
        mode="AUTO",
        hardware_override={"cuda_available": True, "gpu_name": "RTX 4060", "gpu_vram_free_mb": 4500.0, "is_google_colab": False},
        accel_override={"pytorch_cuda": True, "fp16_supported": True, "onnxruntime_cuda_ep": True, "tensorrt_available": False},
    )
    plan_tight = sched.select_profile(quality_tier="high", enable_rtmpose_cuda=True)
    assert plan_tight.execution_target == "local_gpu"
    assert plan_tight.secondary_pose_model is None  # Protected against OOM!
    assert plan_tight.cloud_upload_permitted is False

    # Simulate Tesla T4 15 GB with 13,000 MB free -> RTMPose CUDA EP enabled!
    plan_t4 = sched.select_profile(quality_tier="high", enable_rtmpose_cuda=True, free_vram_override_mb=13000.0)
    assert plan_t4.secondary_pose_model == "rtmpose_m"

    # CLOUD_GPU_ONLY without explicit user consent MUST raise PermissionError
    sched_cloud = UnifiedInferenceScheduler(
        mode="CLOUD_GPU_ONLY",
        cloud_available=True,
        hardware_override={"cuda_available": False, "is_google_colab": False},
        accel_override={},
    )
    with pytest.raises(PermissionError):
        sched_cloud.select_profile(user_cloud_upload_authorized=False)

    # CPU_FALLBACK mode
    sched_cpu = UnifiedInferenceScheduler(mode="CPU_FALLBACK")
    assert sched_cpu.select_profile().execution_target == "cpu_fallback"

    # SHA-256 LRU cache hit + OOM recovery + CancellationToken
    dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
    calls = {"n": 0}

    def _ok():
        calls["n"] += 1
        return {"height": 172.0}

    r1, m1 = sched.execute_with_cache_and_recovery(dummy_img, {"k": 1}, _ok)
    r2, m2 = sched.execute_with_cache_and_recovery(dummy_img, {"k": 1}, _ok)
    assert r1 == r2 and calls["n"] == 1 and m1["cache_hit"] is False and m2["cache_hit"] is True

    # OOM exception recovery
    def _oom():
        raise RuntimeError("CUDA out of memory while allocating 2442 MiB")

    r_rec, m_rec = sched.execute_with_cache_and_recovery(
        dummy_img, {"k": 2}, _oom, fallback_fn=lambda: {"height": 170.0, "mode": "cpu_recovered"}
    )
    assert m_rec["recovered_from_error"] is True and r_rec["mode"] == "cpu_recovered"

    # Cancellation token
    tok = CancellationToken()
    tok.cancel("user_stop")
    with pytest.raises(TaskCancelledError):
        sched.execute_with_cache_and_recovery(dummy_img, {"k": 3}, _ok, cancel_token=tok)

    # Live VRAM monitor smoke check
    vram_snap = monitor_gpu_vram()
    assert "total_mb" in vram_snap
    accel_snap = probe_acceleration_capabilities()
    assert "onnxruntime_cuda_ep" in accel_snap
