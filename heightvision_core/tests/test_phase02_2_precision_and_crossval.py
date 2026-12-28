"""Phase 02.2 Unit & Physical-Consistency Tests:
- Independent raw_monocular_depth_ratio preservation (NEVER overwritten by pnp_depth_ratio)
- 3-way cross-validation (PnP x Raw Monocular Depth x Criminisi) intercepting t17 floating feet / step
- Zero false positives on genuine floor-standing different-depth scenes (t16), including thin-ruler wall bleed
- Biomechanical stride & weight-bearing foot lock + yaw-invariant oblique head-top localization
- Strict real_photo vs calibrated_3d_pinhole_projection domain isolation & dataset catalog audit
"""

from __future__ import annotations

import numpy as np

from heightvision_core.dataset.real_photo_catalog import (
    REAL_PHOTO_HEIGHT_DATASETS,
    RealPhotoBenchmarkSample,
    get_real_photo_survey_summary,
    parse_height_to_cm,
    validate_real_photo_person_isolation,
)
from heightvision_core.depth.depth_estimator import DepthEstimator, DepthMapBundle
from heightvision_core.evaluation.evaluator import EvaluationSample, HeightEvaluationEngine
from heightvision_core.geometry.camera_geometry import CameraGeometryEngine
from heightvision_core.head_foot.localizer import HeadFootLocalizationEngine
from heightvision_core.measurement.height_engine import HeightMeasurementEngine
from heightvision_core.reference.reference_detector import ReferenceDetector
from heightvision_core.schemas import (
    BBox,
    CameraGeometryResult,
    HeadFootLocalization,
    Keypoint2D,
    PoseAnalysisResult,
    ReferenceObjectResult,
    SegmentationResult,
)


def _make_standing_pose(
    head_y: float,
    foot_y: float,
    cx: float = 360.0,
    left_ankle_y: float | None = None,
    right_ankle_y: float | None = None,
    yaw_oblique: bool = False,
) -> PoseAnalysisResult:
    h = foot_y - head_y
    eye_y = head_y + 0.062 * h
    sh_y = head_y + 0.185 * h
    hip_y = head_y + 0.485 * h
    knee_y = head_y + 0.725 * h
    la_y = left_ankle_y if left_ankle_y is not None else (foot_y - 0.044 * h)
    ra_y = right_ankle_y if right_ankle_y is not None else (foot_y - 0.044 * h)
    # In oblique yaw views, horizontal widths (eyes, ears, shoulders) foreshorten strongly!
    h_scale = 0.35 if yaw_oblique else 1.0
    nose_shift = 0.025 * h if yaw_oblique else 0.0
    kps = {
        "nose": Keypoint2D("nose", cx + nose_shift, eye_y + 0.018 * h, 0.92),
        "left_eye": Keypoint2D("left_eye", cx - 0.018 * h * h_scale, eye_y, 0.90),
        "right_eye": Keypoint2D("right_eye", cx + 0.018 * h * h_scale, eye_y, 0.90),
        "left_ear": Keypoint2D("left_ear", cx - 0.042 * h * h_scale, eye_y + 0.005 * h, 0.85),
        "right_ear": Keypoint2D("right_ear", cx + 0.042 * h * h_scale, eye_y + 0.005 * h, 0.85),
        "left_shoulder": Keypoint2D("left_shoulder", cx - 0.11 * h * h_scale, sh_y, 0.94),
        "right_shoulder": Keypoint2D("right_shoulder", cx + 0.11 * h * h_scale, sh_y, 0.94),
        "left_hip": Keypoint2D("left_hip", cx - 0.07 * h * h_scale, hip_y, 0.92),
        "right_hip": Keypoint2D("right_hip", cx + 0.07 * h * h_scale, hip_y, 0.92),
        "left_knee": Keypoint2D("left_knee", cx - 0.06 * h, knee_y, 0.91),
        "right_knee": Keypoint2D("right_knee", cx + 0.06 * h, knee_y, 0.91),
        "left_ankle": Keypoint2D("left_ankle", cx - 0.06 * h, la_y, 0.92),
        "right_ankle": Keypoint2D("right_ankle", cx + 0.06 * h, ra_y, 0.92),
    }
    return PoseAnalysisResult(
        keypoints=kps,
        model_name="unit_test_pose",
        mean_confidence=0.91,
        posture="standing_straight",
        posture_confidence=0.92,
        head_visible=True,
        feet_visible=True,
        occlusion_ratio=0.0,
        occlusion_level="none",
        is_suitable_for_standing_height=True,
    )


def _project_vertical_span(z_m: float, y_bot_m: float, y_top_m: float, cam_h_m: float = 1.40, fy: float = 1100.0, cy: float = 480.0):
    v_bot = cy + fy * (cam_h_m - y_bot_m) / z_m
    v_top = cy + fy * (cam_h_m - y_top_m) / z_m
    return v_top, v_bot


def test_p022_01_raw_monocular_ratio_never_overwritten_by_pnp_and_blocks_floating_feet_t17() -> None:
    """Reproduce t17 physics: person standing +35cm above floor at Z=4.0m beside grounded 1m ruler at Z=4.0m.

    Floor-assumed PnP and Criminisi BOTH falsely estimate Z_p/Z_r = 1.40/(1.40-0.35) = 1.333 (inflating 175.5cm -> 234cm).
    Raw monocular depth sees person and ruler at the SAME true depth (~1.00) while floor behind feet is farther.
    Phase 02.2 MUST preserve raw_monocular_depth_ratio (~1.0), flag floating_feet_suspected=True, and REJECT!
    """
    h_img, w_img = 960, 1280
    fy, cy, cam_h = 1100.0, 480.0, 1.40
    z_true = 4.0

    # Grounded 1.0m ruler at Z=4.0m (y=0..1.0m)
    r_top, r_bot = _project_vertical_span(z_true, 0.0, 1.0, cam_h, fy, cy)
    r_cx = 760.0
    r_half_w = 14.0
    ref_box = BBox(r_cx - r_half_w, r_top, r_cx + r_half_w, r_bot, confidence=0.95, label="ruler_100cm")
    ref_corners = [[ref_box.x1, ref_box.y1], [ref_box.x2, ref_box.y1], [ref_box.x2, ref_box.y2], [ref_box.x1, ref_box.y2]]
    ref = ReferenceObjectResult(
        object_type="ruler_100cm",
        known_height_cm=100.0,
        known_width_cm=10.0,
        bbox=ref_box,
        corners_xy=ref_corners,
        pixel_height=float(r_bot - r_top),
        pixel_width=float(2.0 * r_half_w),
        detection_confidence=0.95,
        size_reliability=0.98,
        pnp_distance_m=z_true,
        pnp_reprojection_error_px=0.0,
        pnp_intrinsics_verified=True,
        reference_pose_valid=True,
        scale_confirmed=True,
        is_grounded_on_floor=True,
        ground_contact_confidence=0.90,
        reference_bottom_height_cm=0.0,
        placement_type="floor_standing",
    )

    # Person (175.5 cm) floating/standing on a +35cm step at the SAME true depth Z=4.0m
    p_top, p_bot = _project_vertical_span(z_true, 0.35, 0.35 + 1.755, cam_h, fy, cy)
    p_cx = 480.0
    p_box = BBox(p_cx - 75.0, p_top, p_cx + 75.0, p_bot, confidence=0.95, label="person")
    pose = _make_standing_pose(p_top, p_bot, cx=p_cx)
    hf = HeadFootLocalization(
        head_top_xy=(p_cx, p_top),
        hair_outer_top_xy=(p_cx, p_top),
        foot_bottom_xy=(p_cx, p_bot),
        head_quality_score=0.90,
        foot_quality_score=0.90,
        pixel_height_raw=float(p_bot - p_top),
        pixel_height_crown_to_sole=float(p_bot - p_top),
    )
    seg = SegmentationResult(person_index=0, completeness_ratio=1.0, mask_confidence=0.95)
    geom = CameraGeometryResult(
        image_width=w_img,
        image_height=h_img,
        has_real_intrinsics=True,
        focal_length_px=fy,
        principal_point=(w_img / 2.0, cy),
        horizon_line_y=cy,
        estimated_pitch_deg=0.0,
        estimated_roll_deg=0.0,
        estimated_camera_height_m=cam_h,
        camera_height_source="grounded_reference_horizon",
        camera_height_confidence=0.92,
        horizon_confidence=0.95,
        ground_plane_detected=True,
        ground_plane_confidence=0.90,
        ground_plane_uncertain=False,
        perspective_distortion_level="low",
        calibration_quality_score=0.95,
        perspective_quality_score=0.95,
        suitable_for_metric_measurement=True,
    )

    # Neural relative depth map: background floor recedes by perspective Z(y), while person & ruler are BOTH at depth ~4.0
    yy = np.arange(h_img, dtype=np.float32)[:, None]
    bg_floor_z = np.clip((fy * cam_h) / np.maximum(yy - cy, 40.0), 1.0, 12.0)
    dmap = np.repeat(bg_floor_z, w_img, axis=1).astype(np.float32)
    dmap[int(p_top):int(p_bot), int(p_box.x1):int(p_box.x2)] = 4.0
    dmap[int(r_top):int(r_bot), int(ref_box.x1):int(ref_box.x2)] = 4.0
    bundle = DepthMapBundle(
        model_name="depth_anything_v2_small",
        backend="hf_depth",
        device="cpu",
        is_metric=False,
        depth_map=dmap,
        raw_is_inverse=True,
    )

    estimator = DepthEstimator(model_name="geometric_ground_depth", device="cpu")
    depth_res = estimator.analyze_person_vs_reference(bundle, p_box, None, hf, ref, geom)

    # 1. Raw monocular ratio MUST be preserved (~1.00) and NEVER overwritten by pnp_depth_ratio (~1.333)!
    assert depth_res.raw_monocular_depth_ratio is not None
    assert abs(depth_res.raw_monocular_depth_ratio - 1.0) < 0.05
    assert depth_res.pnp_depth_ratio is not None and depth_res.pnp_depth_ratio > 1.30
    assert depth_res.floating_feet_suspected is True
    assert depth_res.cross_validation_status == "severe_conflict"
    assert depth_res.foot_floor_depth_jump is not None and depth_res.foot_floor_depth_jump > 0.15

    # 2. HeightMeasurementEngine MUST reject instead of outputting ~234 cm!
    engine = HeightMeasurementEngine()
    out = engine.measure_person("person_t17", p_box, seg, pose, hf, ref, geom, depth_res)
    assert out.measurement_mode == "rejected"
    assert out.estimated_height_cm is None
    assert out.rejection_reason == "floating_feet_or_non_floor_contact_contradiction"
    assert out.measurement_quality["grade"] == "REJECTED"


def test_p022_02_genuine_different_depth_on_floor_t16_passes_without_false_alarm() -> None:
    """Reproduce t16 physics: grounded 1m ruler at Z=3.2m, person standing ON FLOOR at Z=4.8m (true ratio=1.50).

    Even if a thin ruler partially blends into the background wall in Depth Anything V2, the floor at the ruler base
    (3.2m) is genuinely closer than the person (4.8m). Cross-validation MUST remain consistent and recover ~182 cm!
    """
    h_img, w_img = 960, 1280
    fy, cy, cam_h = 1100.0, 480.0, 1.40
    z_ref, z_person = 3.2, 4.8
    true_h_m = 1.82

    r_top, r_bot = _project_vertical_span(z_ref, 0.0, 1.0, cam_h, fy, cy)
    r_cx, r_half_w = 820.0, 12.0  # thin ruler!
    ref_box = BBox(r_cx - r_half_w, r_top, r_cx + r_half_w, r_bot, confidence=0.95, label="ruler_100cm")
    ref_corners = [[ref_box.x1, ref_box.y1], [ref_box.x2, ref_box.y1], [ref_box.x2, ref_box.y2], [ref_box.x1, ref_box.y2]]
    ref = ReferenceObjectResult(
        object_type="ruler_100cm",
        known_height_cm=100.0,
        known_width_cm=8.0,
        bbox=ref_box,
        corners_xy=ref_corners,
        pixel_height=float(r_bot - r_top),
        pixel_width=float(2.0 * r_half_w),
        detection_confidence=0.95,
        size_reliability=0.98,
        pnp_distance_m=z_ref,
        pnp_reprojection_error_px=0.0,
        pnp_intrinsics_verified=True,
        reference_pose_valid=True,
        scale_confirmed=True,
        is_grounded_on_floor=True,
        ground_contact_confidence=0.90,
        reference_bottom_height_cm=0.0,
        placement_type="floor_standing",
    )

    p_top, p_bot = _project_vertical_span(z_person, 0.0, true_h_m, cam_h, fy, cy)
    p_cx = 440.0
    p_box = BBox(p_cx - 60.0, p_top, p_cx + 60.0, p_bot, confidence=0.95, label="person")
    pose = _make_standing_pose(p_top, p_bot, cx=p_cx)
    hf = HeadFootLocalization(
        head_top_xy=(p_cx, p_top),
        hair_outer_top_xy=(p_cx, p_top),
        foot_bottom_xy=(p_cx, p_bot),
        head_quality_score=0.90,
        foot_quality_score=0.90,
        pixel_height_raw=float(p_bot - p_top),
        pixel_height_crown_to_sole=float(p_bot - p_top),
    )
    seg = SegmentationResult(person_index=0, completeness_ratio=1.0, mask_confidence=0.95)
    geom = CameraGeometryResult(
        image_width=w_img,
        image_height=h_img,
        has_real_intrinsics=True,
        focal_length_px=fy,
        principal_point=(w_img / 2.0, cy),
        horizon_line_y=cy,
        estimated_pitch_deg=0.0,
        estimated_roll_deg=0.0,
        estimated_camera_height_m=cam_h,
        camera_height_source="grounded_reference_horizon",
        camera_height_confidence=0.92,
        horizon_confidence=0.95,
        ground_plane_detected=True,
        ground_plane_confidence=0.90,
        ground_plane_uncertain=False,
        perspective_distortion_level="low",
        calibration_quality_score=0.95,
        perspective_quality_score=0.95,
        suitable_for_metric_measurement=True,
    )

    # Simulate worst-case neural depth: floor follows true perspective Z(y), person=4.8,
    # while thin ruler body partially bleeds into a far 6.0m back wall (yet ruler base touches 3.2m floor!).
    yy = np.arange(h_img, dtype=np.float32)[:, None]
    floor_z = np.clip((fy * cam_h) / np.maximum(yy - cy, 40.0), 1.0, 12.0)
    dmap = np.repeat(floor_z, w_img, axis=1).astype(np.float32)
    dmap[:int(r_bot - 15), :] = 6.0  # back wall behind upper ruler
    dmap[int(p_top):int(p_bot), int(p_box.x1):int(p_box.x2)] = z_person
    dmap[int(r_top):int(r_bot - 15), int(ref_box.x1):int(ref_box.x2)] = 5.8  # blended thin ruler body!
    bundle = DepthMapBundle(
        model_name="depth_anything_v2_small",
        backend="hf_depth",
        device="cpu",
        is_metric=False,
        depth_map=dmap,
        raw_is_inverse=True,
    )

    estimator = DepthEstimator(model_name="geometric_ground_depth", device="cpu")
    depth_res = estimator.analyze_person_vs_reference(bundle, p_box, None, hf, ref, geom)

    # Raw ratio is preserved verbatim (<1.0 due to wall bleed), while effective_monocular_depth_ratio uses floor base (~1.50)!
    assert depth_res.raw_monocular_depth_ratio is not None and depth_res.raw_monocular_depth_ratio < 1.0
    assert depth_res.effective_monocular_depth_ratio is not None and depth_res.effective_monocular_depth_ratio > 1.35
    assert depth_res.floating_feet_suspected is False
    assert depth_res.cross_validation_status == "consistent"

    engine = HeightMeasurementEngine()
    out = engine.measure_person("person_t16", p_box, seg, pose, hf, ref, geom, depth_res)
    assert out.measurement_mode == "reference_calibrated"
    assert out.estimated_height_cm is not None
    assert abs(out.estimated_height_cm - 182.0) < 1.5


def test_p022_03_head_foot_localizer_locks_planted_foot_in_mid_stride_and_yaw_invariant_head() -> None:
    """Verify Phase 02.2 HeadFootLocalizationEngine improvements:
    1. Mid-stride person with right foot lifted 46px higher than planted left foot -> locks to planted left sole!
    2. Oblique yaw head (foreshortened ear/eye/shoulder spans) -> uses yaw-invariant vertical cranial scale,
       no false hat detection, head apex accurate within < 4px!
    """
    h_img, w_img = 900, 700
    img = np.full((h_img, w_img, 3), 230, dtype=np.uint8)
    mask = np.zeros((h_img, w_img), dtype=np.uint8)

    head_top_gt = 160.0
    left_sole_gt = 660.0   # planted weight-bearing foot!
    right_sole_lifted = 612.0  # lifted swinging foot (+48px higher!)
    cx = 350.0

    # Draw smooth dome head + torso + planted left leg/shoe + lifted right leg/shoe
    cv2_ok_head_cy = int(head_top_gt + 34)
    import cv2
    cv2.ellipse(mask, (int(cx), cv2_ok_head_cy), (26, 34), 0, 0, 360, 1, -1)
    cv2.rectangle(mask, (int(cx - 50), 225), (int(cx + 50), 430), 1, -1)
    # Planted left leg down to y=660
    cv2.rectangle(mask, (int(cx - 42), 430), (int(cx - 14), int(left_sole_gt)), 1, -1)
    # Lifted right leg ending at y=612
    cv2.rectangle(mask, (int(cx + 14), 430), (int(cx + 42), int(right_sole_lifted)), 1, -1)
    # Disconnected noise blob below planted foot to test connected-component filter
    cv2.rectangle(mask, (int(cx - 35), int(left_sole_gt + 10)), (int(cx - 20), int(left_sole_gt + 16)), 1, -1)

    box = BBox(cx - 55, head_top_gt, cx + 55, left_sole_gt, confidence=0.95)
    pose = _make_standing_pose(
        head_top_gt,
        left_sole_gt,
        cx=cx,
        left_ankle_y=left_sole_gt - 22.0,
        right_ankle_y=right_sole_lifted - 22.0,
        yaw_oblique=True,
    )
    seg = SegmentationResult(person_index=0, completeness_ratio=1.0, mask_confidence=0.95)

    localizer = HeadFootLocalizationEngine()
    res = localizer.localize(img, box, pose, seg, mask)

    # Head check: yaw-invariant vertical anchor used, no false hat, accurate dome apex!
    assert res.cranial_scale_source == "yaw_invariant_vertical"
    assert res.hat_detected is False
    assert res.head_top_xy is not None
    assert abs(res.head_top_xy[1] - head_top_gt) <= 4.5

    # Foot check: stride detected, locked to planted left foot (y~660), NOT pulled up toward y=612!
    assert res.stride_detected is True
    assert res.weight_bearing_side == "left"
    assert res.foot_vertical_asymmetry_px >= 40.0
    assert res.foot_bottom_xy is not None
    assert abs(res.foot_bottom_xy[1] - left_sole_gt) <= 3.5


def test_p022_04_strict_real_photo_domain_isolation_and_catalog_integrity() -> None:
    """Verify Evaluator strictly separates synthetic 3D and real_photo domains (zero MAE/RMSE mixing)
    and that REAL_PHOTO_HEIGHT_DATASETS catalog meets all Phase 02.2 documentation requirements.
    """
    summary = get_real_photo_survey_summary()
    assert summary["total_datasets_surveyed"] >= 10
    assert "uniquedata_body_measurements_hf" in summary["immediately_downloadable_open_rgb_with_true_height"]
    for ds in REAL_PHOTO_HEIGHT_DATASETS:
        for req_key in (
            "dataset_id",
            "license",
            "download_access",
            "has_true_height_cm_labels",
            "height_ground_truth_basis",
            "has_camera_intrinsics",
            "has_person_identity",
            "permitted_evaluation_role",
        ):
            assert req_key in ds

    # Height parser unit checks
    assert parse_height_to_cm(175.5) == 175.5
    assert parse_height_to_cm(1.78) == 178.0
    assert parse_height_to_cm("172 cm") == 172.0
    assert abs((parse_height_to_cm("5'10\"") or 0.0) - 177.8) < 0.2
    assert parse_height_to_cm(None) is None

    # Person isolation check for real_photo samples
    ok, leaks = validate_real_photo_person_isolation([
        RealPhotoBenchmarkSample("img1", "subj_01", "a.jpg", "ud", "CC-BY-NC-ND", 170.0, "tape", split="test"),
        RealPhotoBenchmarkSample("img2", "subj_02", "b.jpg", "ud", "CC-BY-NC-ND", 180.0, "tape", split="val"),
    ])
    assert ok and not leaks

    # Mixed evaluation domain isolation check: synthetic MAE=2.0cm, real_photo Mode B MAE=10.0cm, unlabeled real_photo excluded!
    ev_engine = HeightEvaluationEngine()
    samples = [
        EvaluationSample(
            image_id="s1", person_id="p_s1", actual_height_cm=175.0, predicted_height_cm=173.0,
            prediction_interval_cm=(165.0, 181.0), measurement_mode="reference_calibrated",
            measurement_condition="01_frontal", is_calibrated_good_condition=True,
            data_domain="calibrated_3d_pinhole_projection", reporting_stratum="A_complete_standing_well_calibrated",
        ),
        EvaluationSample(
            image_id="r1", person_id="p_r1", actual_height_cm=170.0, predicted_height_cm=160.0,
            prediction_interval_cm=(148.0, 172.0), measurement_mode="ai_visual_estimation",
            measurement_condition="real_photo_front", is_calibrated_good_condition=False,
            data_domain="real_photo", reporting_stratum="F_real_photo_domain",
        ),
        EvaluationSample(
            image_id="r_unlabeled", person_id="p_r2", actual_height_cm=None, predicted_height_cm=171.0,
            prediction_interval_cm=(155.0, 187.0), measurement_mode="ai_visual_estimation",
            measurement_condition="real_photo_unlabeled", is_calibrated_good_condition=False,
            data_domain="real_photo", reporting_stratum="F_real_photo_domain",
        ),
    ]
    res = ev_engine.evaluate(samples)
    assert res["domain_isolation_audit"]["strict_domain_isolation_enforced"] is True
    assert res["domain_isolation_audit"]["synthetic_and_real_mixed_in_domain_strata"] is False
    assert res["phase02_1_reporting_strata"]["E_synthetic_3d_pinhole_domain"]["mae_cm"] == 2.0
    assert res["phase02_1_reporting_strata"]["F_real_photo_domain"]["mae_cm"] == 10.0
    assert res["phase02_1_reporting_strata"]["F_real_photo_domain"]["excluded_unlabeled_samples"] == 1
    assert res["phase02_1_reporting_strata"]["F_real_photo_domain"]["mode_b_ai_visual_estimation_metrics"]["mae_cm"] == 10.0
    assert res["phase02_1_reporting_strata"]["F_real_photo_domain"]["mode_a_calibrated_metrics"]["count"] == 0
    assert res["calibrated_good_condition_subset"]["mae_cm"] == 2.0


def test_p022_05_elevated_step_negative_foot_floor_depth_cliff_blocks_t17() -> None:
    """Reproduce exact real Depth Anything V2 elevated-box physics observed on Tesla T4:
    Even when monocular depth shares the vertical-elevation illusion (raw_mono ~ 1.50),
    a sharp negative depth cliff right below/flanking the feet onto the foreground step
    (foot_floor_depth_jump ~ -0.42 vs grounded < 0.10) combined with pnp_depth_ratio >= 1.20
    MUST still flag floating_feet_suspected=True and safely REJECT instead of outputting ~234cm!
    """
    h_img, w_img = 960, 1280
    fy, cy, cam_h = 1100.0, 480.0, 1.40
    z_true = 4.0

    r_top, r_bot = _project_vertical_span(z_true, 0.0, 1.0, cam_h, fy, cy)
    r_cx, r_half_w = 760.0, 14.0
    ref_box = BBox(r_cx - r_half_w, r_top, r_cx + r_half_w, r_bot, confidence=0.95, label="ruler_100cm")
    ref = ReferenceObjectResult(
        object_type="ruler_100cm",
        known_height_cm=100.0,
        known_width_cm=10.0,
        bbox=ref_box,
        corners_xy=[[ref_box.x1, ref_box.y1], [ref_box.x2, ref_box.y1], [ref_box.x2, ref_box.y2], [ref_box.x1, ref_box.y2]],
        pixel_height=float(r_bot - r_top),
        pixel_width=float(2.0 * r_half_w),
        detection_confidence=0.95,
        size_reliability=0.98,
        pnp_distance_m=z_true,
        pnp_reprojection_error_px=0.0,
        pnp_intrinsics_verified=True,
        reference_pose_valid=True,
        scale_confirmed=True,
        is_grounded_on_floor=True,
        ground_contact_confidence=0.90,
        reference_bottom_height_cm=0.0,
        placement_type="floor_standing",
    )

    # Person standing on +35cm wooden step at Z=4.0m
    p_top, p_bot = _project_vertical_span(z_true, 0.35, 0.35 + 1.755, cam_h, fy, cy)
    p_cx = 480.0
    p_box = BBox(p_cx - 75.0, p_top, p_cx + 75.0, p_bot, confidence=0.95, label="person")
    pose = _make_standing_pose(p_top, p_bot, cx=p_cx)
    hf = HeadFootLocalization(
        head_top_xy=(p_cx, p_top),
        hair_outer_top_xy=(p_cx, p_top),
        foot_bottom_xy=(p_cx, p_bot),
        head_quality_score=0.90,
        foot_quality_score=0.90,
        pixel_height_raw=float(p_bot - p_top),
        pixel_height_crown_to_sole=float(p_bot - p_top),
    )
    seg = SegmentationResult(person_index=0, completeness_ratio=1.0, mask_confidence=0.95)
    geom = CameraGeometryResult(
        image_width=w_img,
        image_height=h_img,
        has_real_intrinsics=True,
        focal_length_px=fy,
        principal_point=(w_img / 2.0, cy),
        horizon_line_y=cy,
        estimated_pitch_deg=0.0,
        estimated_roll_deg=0.0,
        estimated_camera_height_m=cam_h,
        camera_height_source="grounded_reference_horizon",
        camera_height_confidence=0.92,
        horizon_confidence=0.95,
        ground_plane_detected=True,
        ground_plane_confidence=0.90,
        ground_plane_uncertain=False,
        perspective_distortion_level="low",
        calibration_quality_score=0.95,
        perspective_quality_score=0.95,
        suitable_for_metric_measurement=True,
    )

    # Simulate Depth Anything V2's elevated-box behavior: person=6.0, ruler=4.0 (raw_mono=1.50),
    # while foreground step/flanking patch right below feet is 3.5 -> foot_floor_depth_jump = (3.5-6.0)/6.0 = -0.417!
    dmap = np.full((h_img, w_img), 3.5, dtype=np.float32)
    dmap[int(p_top):int(p_bot), int(p_box.x1):int(p_box.x2)] = 6.0
    dmap[int(r_top):int(r_bot), int(ref_box.x1):int(ref_box.x2)] = 4.0
    bundle = DepthMapBundle("depth_anything_v2_small", "hf_depth", "cpu", False, dmap, True)

    depth_res = DepthEstimator("geometric_ground_depth", device="cpu").analyze_person_vs_reference(
        bundle, p_box, None, hf, ref, geom
    )
    assert depth_res.raw_monocular_depth_ratio is not None and abs(depth_res.raw_monocular_depth_ratio - 1.50) < 0.05
    assert depth_res.foot_floor_depth_jump is not None and depth_res.foot_floor_depth_jump < -0.35
    assert depth_res.floating_feet_suspected is True
    assert depth_res.cross_validation_status == "severe_conflict"

    out = HeightMeasurementEngine().measure_person("t17_box", p_box, seg, pose, hf, ref, geom, depth_res)
    assert out.measurement_mode == "rejected"
    assert out.estimated_height_cm is None
    assert out.rejection_reason == "floating_feet_or_non_floor_contact_contradiction"

