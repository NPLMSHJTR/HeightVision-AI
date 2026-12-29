"""Phase 04 Automated Test Suite: Ground Truth Protocol, Annotation Tool, 14-Scenario Localization,
Mode A Error Propagation, Mode B Generalization & Pediatric Guard, Mode C Bundle Adjustment &
Unscaled-SfM Rejection, Reliability Isotonic Calibration, and Desktop API Zero-Leak Contract.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from heightvision_core.annotation import (
    AnnotationStore,
    HeightVisionAnnotationTool,
    LandmarkPoint,
    PersonAnnotation,
    build_standalone_html_annotator,
    compare_annotators,
    compute_polygon_iou_dice,
)
from heightvision_core.annotation.annotation_tool import OcclusionRegion
from heightvision_core.api import HeightVisionDesktopAPI
from heightvision_core.dataset.ground_truth_capture import (
    GroundTruthCaptureKit,
    GroundTruthRecord,
    validate_dataset_manifest,
    validate_ground_truth_record,
)
from heightvision_core.geometry import (
    CameraViewObservation,
    MultiViewHeightMeasurementEngine,
    RealWorldGeometryEngine,
)
from heightvision_core.head_foot import FootLocalizationEngine, HeadTopLocalizationEngine, HeadFootLocalizer
from heightvision_core.measurement import (
    AllometricModeBEstimator,
    HeightMeasurementEngine,
    ModeBErrorDecomposer,
    compute_legacy_raw_mode_b,
    fuse_mode_b_estimates,
)
from heightvision_core.quality import MeasurementReliabilityEngine, VALID_RELIABILITY_TIERS
from heightvision_core.schemas import (
    BBox,
    CameraGeometryResult,
    DepthAnalysisResult,
    Keypoint2D,
    PoseAnalysisResult,
    ReferenceObjectResult,
    SegmentationResult,
)


def _make_standing_pose_and_mask(h=800, w=600, with_foot_kps=True, knee_occluded=False, high_heel=False, platform=False, puffy_hair=False):
    img = np.full((h, w, 3), 185, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    # Torso & legs
    y_crown = 130 if not puffy_hair else 96
    y_bot = 680 if not knee_occluded else 535
    if puffy_hair:
        cv2.circle(mask, (300, 142), 54, 1, -1)
    else:
        cv2.ellipse(mask, (300, 155), (28, 34), 0, 0, 360, 1, -1)
    # Neck + torso
    mask[185:410, 245:355] = 1
    # Two straight legs
    mask[410:y_bot, 255:292] = 1
    mask[410:y_bot, 308:345] = 1
    if not knee_occluded:
        if high_heel:
            # Draw side-profile shoe with hollow gap under midfoot arch!
            mask[640:682, 255:270] = 1  # stiletto heel pillar
            mask[658:682, 315:355] = 1  # forefoot sole
            mask[635:656, 260:335] = 1  # sloped foot arch
            mask[658:682, 272:312] = 0  # hollow arch gap!
        elif platform:
            # Solid thick continuous sole block
            mask[645:696, 250:298] = 1
            mask[645:696, 302:350] = 1
            y_bot = 696
        else:
            mask[655:682, 252:295] = 1
            mask[655:682, 305:348] = 1

    box = BBox(x1=240.0, y1=float(y_crown), x2=360.0, y2=float(y_bot), confidence=0.95)
    seg = SegmentationResult(
        person_index=0,
        mask_area_px=int(mask.sum()),
        mask_confidence=0.92,
        completeness_ratio=0.95 if not knee_occluded else 0.72,
        touches_top_border=False,
        touches_bottom_border=False,
    )
    kps = {
        "nose": Keypoint2D("nose", 300, 165, 0.92),
        "left_eye": Keypoint2D("left_eye", 290, 155, 0.93),
        "right_eye": Keypoint2D("right_eye", 310, 155, 0.93),
        "left_ear": Keypoint2D("left_ear", 276, 158, 0.85),
        "right_ear": Keypoint2D("right_ear", 324, 158, 0.85),
        "left_shoulder": Keypoint2D("left_shoulder", 252, 225, 0.92),
        "right_shoulder": Keypoint2D("right_shoulder", 348, 225, 0.92),
        "left_hip": Keypoint2D("left_hip", 272, 400, 0.90),
        "right_hip": Keypoint2D("right_hip", 328, 400, 0.90),
        "left_knee": Keypoint2D("left_knee", 274, 525, 0.90),
        "right_knee": Keypoint2D("right_knee", 326, 525, 0.90),
    }
    if knee_occluded:
        # Ankles hallucinated near knee / low conf or absent while below knee is blocked
        kps["left_ankle"] = Keypoint2D("left_ankle", 274, 535, 0.35)
        kps["right_ankle"] = Keypoint2D("right_ankle", 326, 535, 0.35)
    elif high_heel:
        # Tibia = 115 px (525 -> 640); ankle->sole drop = 42 px (drop_ratio=0.365); dx=62 (>0.20*115), dy=32 (slope=0.52)
        kps["left_ankle"] = Keypoint2D("left_ankle", 272, 640, 0.90)
        kps["right_ankle"] = Keypoint2D("right_ankle", 326, 640, 0.90)
        kps["left_heel"] = Keypoint2D("left_heel", 262, 648, 0.88)
        kps["left_big_toe"] = Keypoint2D("left_big_toe", 332, 678, 0.88)
        kps["right_heel"] = Keypoint2D("right_heel", 264, 648, 0.86)
        kps["right_big_toe"] = Keypoint2D("right_big_toe", 334, 678, 0.86)
    elif platform:
        # Tibia = 128 px (525 -> 653); drop = 43 px (drop_ratio=0.336), flat heel=toe y
        kps["left_ankle"] = Keypoint2D("left_ankle", 274, 653, 0.90)
        kps["right_ankle"] = Keypoint2D("right_ankle", 326, 653, 0.90)
        kps["left_heel"] = Keypoint2D("left_heel", 270, 682, 0.88)
        kps["left_big_toe"] = Keypoint2D("left_big_toe", 278, 684, 0.88)
        kps["right_heel"] = Keypoint2D("right_heel", 324, 682, 0.88)
        kps["right_big_toe"] = Keypoint2D("right_big_toe", 332, 684, 0.88)
    else:
        kps["left_ankle"] = Keypoint2D("left_ankle", 274, 655, 0.92)
        kps["right_ankle"] = Keypoint2D("right_ankle", 326, 655, 0.92)
        if with_foot_kps:
            kps["left_heel"] = Keypoint2D("left_heel", 270, 676, 0.88)
            kps["left_big_toe"] = Keypoint2D("left_big_toe", 278, 679, 0.88)
            kps["right_heel"] = Keypoint2D("right_heel", 322, 676, 0.88)
            kps["right_big_toe"] = Keypoint2D("right_big_toe", 330, 679, 0.88)

    pose = PoseAnalysisResult(
        keypoints=kps,
        model_name="test_wholebody",
        mean_confidence=0.88,
        posture="standing_straight",
        is_suitable_for_standing_height=True,
    )
    return img, box, seg, mask, pose


# ---------- 1. Ground Truth Schema, 5-Concept Separation & Capture Kit ----------

def test_ground_truth_schema_file_valid_and_has_all_18_fields():
    schema_path = Path(__file__).resolve().parents[2] / "data" / "ground_truth_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    required = set(schema["required"])
    expected_18 = {
        "sample_id", "person_id", "true_height_cm", "height_measurement_protocol",
        "image_id", "camera_id", "camera_intrinsics", "camera_extrinsics",
        "reference_type", "reference_dimensions", "ground_plane_valid",
        "image_resolution", "capture_distance", "pose_category",
        "occlusion_category", "footwear_category", "annotation_status", "consent_status",
    }
    assert expected_18.issubset(required)
    assert "height_truth_category" in required


def test_ground_truth_validator_separates_stadiometer_from_smpl_and_blocks_pii():
    gold = GroundTruthRecord(
        sample_id="hv_001",
        person_id="subj_01",
        true_height_cm=172.4,
        height_measurement_protocol="stadiometer_barefoot_frankfurt_plane",
        height_truth_category="physical_stadiometer_truth",
        image_id="img_001.jpg",
        camera_intrinsics={"fx": 1100, "fy": 1100, "cx": 640, "cy": 480, "intrinsics_verified": True, "calibration_rms_px": 0.35},
        reference_type="aruco_marker",
        reference_dimensions={"width_cm": 20.0, "height_cm": 20.0, "is_grounded_on_floor": True},
        ground_plane_valid=True,
        consent_status="informed_written_consent",
        split="test",
    )
    res_gold = validate_ground_truth_record(gold)
    assert res_gold["schema_valid"] is True
    assert res_gold["eligible_for_mode_a_gold"] is True

    # SMPL inferred height MUST NOT qualify as gold Mode A physical stadiometer truth!
    smpl_rec = GroundTruthRecord(
        sample_id="hv_002",
        person_id="subj_02",
        true_height_cm=175.0,
        height_measurement_protocol="stadiometer_barefoot_frankfurt_plane",
        height_truth_category="smpl_model_inferred",
        image_id="img_002.jpg",
        reference_type="aruco_marker",
        reference_dimensions={"width_cm": 20.0, "height_cm": 20.0},
        consent_status="public_license_verified",
        split="test",
    )
    res_smpl = validate_ground_truth_record(smpl_rec)
    assert res_smpl["eligible_for_mode_a_gold"] is False
    assert any("non_stadiometer" in b for b in res_smpl["mode_a_blockers"])

    # Local absolute path PII MUST be blocked!
    pii_rec = GroundTruthRecord(
        sample_id="hv_003",
        person_id="subj_03",
        true_height_cm=168.0,
        height_measurement_protocol="stadiometer_barefoot_frankfurt_plane",
        image_id="/home/private_user/photo.jpg",
        consent_status="informed_written_consent",
    )
    res_pii = validate_ground_truth_record(pii_rec)
    assert res_pii["schema_valid"] is False
    assert any("privacy_violation" in e for e in res_pii["errors"])

    # Person leakage across train & test MUST be detected!
    leak_rec = GroundTruthRecord(
        sample_id="hv_004",
        person_id="subj_01",
        true_height_cm=172.4,
        height_measurement_protocol="stadiometer_barefoot_frankfurt_plane",
        image_id="img_004.jpg",
        consent_status="informed_written_consent",
        split="train",
    )
    manifest_audit = validate_dataset_manifest([gold, leak_rec])
    assert manifest_audit["has_leakage"] is True
    assert "subj_01" in manifest_audit["person_split_leakage"]


def test_capture_kit_generates_detectable_aruco_and_checkerboard():
    aruco_img, meta = GroundTruthCaptureKit.generate_aruco_calibration_sheet(marker_ids=(0, 1), marker_size_cm=15.0, dpi=100)
    assert aruco_img.ndim == 3 and meta["dictionary"] == "DICT_4X4_50"
    K = np.array([[1000.0, 0.0, aruco_img.shape[1] / 2.0], [0.0, 1000.0, aruco_img.shape[0] / 2.0], [0.0, 0.0, 1.0]])
    qa = GroundTruthCaptureKit.inspect_capture_readiness(aruco_img, expected_aruco_size_cm=15.0, camera_matrix=K)
    assert qa["aruco"]["detected_count"] == 2
    assert qa["aruco"]["pnp_reprojection_px"] < 1.5

    cb_img, cb_meta = GroundTruthCaptureKit.generate_checkerboard_pattern(inner_corners=(7, 5), square_size_cm=2.5, dpi=96)
    gray = cv2.cvtColor(cb_img, cv2.COLOR_BGR2GRAY)
    found, _ = cv2.findChessboardCorners(gray, (7, 5))
    assert found is True and cb_meta["inner_corners"] == [7, 5]


# ---------- 2. HeightVisionAnnotationTool & Dual-Annotator QA ----------

def test_annotation_tool_non_fabrication_versioning_agreement_and_exports(tmp_path: Path):
    # Occluded landmarks MUST clear coordinates to None (never fabricated!)
    occ_pt = LandmarkPoint(x=123.0, y=456.0, visibility="occluded")
    assert occ_pt.x is None and occ_pt.y is None and occ_pt.is_visible is False

    tool = HeightVisionAnnotationTool()
    a1 = PersonAnnotation(
        image_id="sample_01", person_id="p01", annotator_id="ann_A", image_resolution=(640, 480),
        head_top=LandmarkPoint(320.0, 80.0, "visible"),
        left_heel=LandmarkPoint(300.0, 420.0, "visible"),
        right_heel=LandmarkPoint(340.0, 421.0, "visible"),
        left_toe=LandmarkPoint(295.0, 428.0, "visible"),
        right_toe=LandmarkPoint(visibility="occluded"),
        ground_contact=LandmarkPoint(320.0, 424.0, "visible"),
        contour_polygon=[(290, 80), (350, 80), (350, 430), (290, 430)],
        occlusion_regions=[OcclusionRegion("foot", [(330, 410), (355, 410), (355, 435), (330, 435)], "partial")],
    )
    b1 = PersonAnnotation(
        image_id="sample_01", person_id="p01", annotator_id="ann_B", image_resolution=(640, 480),
        head_top=LandmarkPoint(322.0, 83.0, "visible"),
        left_heel=LandmarkPoint(301.0, 422.0, "visible"),
        right_heel=LandmarkPoint(341.0, 422.0, "visible"),
        left_toe=LandmarkPoint(296.0, 429.0, "visible"),
        right_toe=LandmarkPoint(visibility="occluded"),
        ground_contact=LandmarkPoint(321.0, 436.0, "visible"),  # > 8px disagreement -> flagged!
        contour_polygon=[(292, 82), (348, 82), (348, 430), (292, 430)],
    )
    tool.record_annotation(a1)
    # Second revision increments version cleanly
    a2 = PersonAnnotation.from_dict(a1.to_dict())
    a2.notes = "refined"
    tool.record_annotation(a2)
    tool.record_annotation(b1)
    assert len(tool.store.get_version_history("sample_01", "p01", "ann_A")) == 2
    assert tool.store.get_latest("sample_01", "p01", "ann_A").version == 2

    cmp = tool.compare_two_annotators("ann_A", "ann_B", adjudication_threshold_px=8.0)
    assert cmp["paired_instances"] == 1
    assert cmp["overall_visibility_agreement_rate"] == 1.0
    assert cmp["per_landmark"]["head_top"]["mean_px_diff"] == pytest.approx(math.hypot(2.0, 3.0), abs=0.05)
    assert cmp["contour_polygon_agreement"]["mean_iou"] > 0.90
    assert cmp["flagged_for_adjudication_count"] == 1  # ground_contact 12.04 px > 8 px

    exported = tool.export_all(str(tmp_path))
    reloaded = AnnotationStore.import_json(str(tmp_path / exported["json"]))
    assert reloaded.get_latest("sample_01", "p01", "ann_A").version == 2
    html = (tmp_path / exported["html_ui"]).read_text(encoding="utf-8")
    assert "HeightVisionAnnotationTool" in html and "exportJson" in html


# ---------- 3. 14-Scenario Adaptive Head & Foot Localization ----------

def test_below_knee_occlusion_detected_and_rejected_by_height_engine():
    img, box, seg, mask, pose = _make_standing_pose_and_mask(knee_occluded=True)
    loc = HeadFootLocalizer().localize(img, box, pose, seg=seg, mask=mask)
    assert loc.below_knee_occluded is True
    assert loc.foot_state == "below_knee_occluded"
    assert loc.ground_contact_verifiable is False
    assert loc.foot_quality_score <= 0.25  # NEVER hallucinate high confidence!

    geom = CameraGeometryResult(image_width=600, image_height=800, has_real_intrinsics=True, horizon_line_y=360.0, calibration_quality_score=0.9, perspective_quality_score=0.9)
    depth = DepthAnalysisResult(same_depth_plane=True, depth_ratio_person_to_ref=1.0)
    ref = ReferenceObjectResult(object_type="ruler", known_height_cm=100.0, pixel_height=280.0, detection_confidence=0.95, size_reliability=0.98, is_grounded_on_floor=True, ground_contact_confidence=0.95)
    out = HeightMeasurementEngine().measure_person("p_occ", box, seg, pose, loc, ref, geom, depth)
    assert out.measurement_mode == "rejected"
    assert "below_knee_occlusion" in (out.rejection_reason or "")


def test_footwear_separates_high_heel_platform_and_flat_and_dual_foot_depth():
    img_hh, box_hh, seg_hh, mask_hh, pose_hh = _make_standing_pose_and_mask(high_heel=True)
    res_hh = FootLocalizationEngine().localize(img_hh, box_hh, pose_hh.keypoints, seg=seg_hh, mask=mask_hh, pose=pose_hh)
    assert res_hh.shoe_type == "high_heel" and res_hh.sole_thickness_cm >= 4.5

    img_pl, box_pl, seg_pl, mask_pl, pose_pl = _make_standing_pose_and_mask(platform=True)
    res_pl = FootLocalizationEngine().localize(img_pl, box_pl, pose_pl.keypoints, seg=seg_pl, mask=mask_pl, pose=pose_pl)
    assert res_pl.shoe_type == "platform_thick_sole" and res_pl.sole_thickness_cm >= 3.5

    # Dual-foot depth mismatch MUST flag and lock to foot closest to torso depth (never average)
    img_n, box_n, seg_n, mask_n, pose_n = _make_standing_pose_and_mask()
    res_dd = FootLocalizationEngine().localize(
        img_n, box_n, pose_n.keypoints, seg=seg_n, mask=mask_n, pose=pose_n,
        left_foot_depth=3.0, right_foot_depth=3.9, torso_depth=3.05,
    )
    assert res_dd.dual_foot_depth_mismatch is True
    assert res_dd.weight_bearing_side == "left"


def test_puffy_hair_and_occluded_head_zero_hallucination():
    img_p, box_p, seg_p, mask_p, pose_p = _make_standing_pose_and_mask(puffy_hair=True)
    res_p = HeadTopLocalizationEngine().localize(img_p, box_p, pose_p.keypoints, seg=seg_p, mask=mask_p)
    assert res_p.hair_category in ("puffy_curly_hair", "hat_or_headgear")
    assert res_p.hair_offset_px > 0.0

    # No facial keypoints -> low confidence cap (NEVER hallucinate high quality!)
    res_occ = HeadTopLocalizationEngine().localize(img_p, box_p, {}, seg=seg_p, mask=mask_p)
    assert res_occ.head_occluded is True
    assert res_occ.quality <= 0.35
    assert "head_top" in res_occ.invisible_landmarks


# ---------- 4. Mode A Error Propagation & Uneven Floor Guard ----------

def test_mode_a_error_propagation_and_uneven_floor_rejection():
    rwg = RealWorldGeometryEngine()
    ep = rwg.propagate_measurement_error(
        estimated_height_cm=175.0, person_height_px=520.0,
        head_uncertainty_px=5.0, foot_uncertainty_px=5.0,
        ref_height_px=260.0, ref_known_height_cm=100.0, ref_size_sigma_cm=0.3,
        depth_ratio=1.0, depth_ratio_sigma=0.02, pitch_deg=8.0, has_real_intrinsics=True,
    )
    assert ep["total_sigma_cm"] > 1.0
    assert ep["dominant_error_source"] in ep["components_sigma_cm"]

    geom = CameraGeometryResult(image_width=600, image_height=800, has_real_intrinsics=True, horizon_line_y=360.0, calibration_quality_score=0.9, perspective_quality_score=0.9)
    ref = ReferenceObjectResult(object_type="ruler", known_height_cm=100.0, pixel_height=260.0, detection_confidence=0.95, size_reliability=0.98, is_grounded_on_floor=True, ground_contact_confidence=0.95)
    depth = DepthAnalysisResult(same_depth_plane=True, depth_ratio_person_to_ref=1.0)
    audit_slope = rwg.evaluate_geometry_audit(geom, ref, depth, floor_slope_deg=6.0)
    assert audit_slope.measurement_validity["valid_for_mode_a"] is False
    assert audit_slope.applicable_methods["criminisi_single_view"] is False


# ---------- 5. Mode B Pediatric Guard, Error Decomposer & 5-Variant Person-Isolated Eval ----------

def test_mode_b_pediatric_guard_and_five_variant_person_isolated():
    # Child-like proportions: larger head-to-stature ratio (crown_to_eye=0.105, crown_to_shoulder=0.236) + short legs (0.40)
    img, box, seg, mask, pose = _make_standing_pose_and_mask()
    pose.keypoints["left_eye"] = Keypoint2D("left_eye", 285, 188, 0.95)
    pose.keypoints["right_eye"] = Keypoint2D("right_eye", 315, 188, 0.95)
    pose.keypoints["left_shoulder"] = Keypoint2D("left_shoulder", 252, 260, 0.95)
    pose.keypoints["right_shoulder"] = Keypoint2D("right_shoulder", 348, 260, 0.95)
    pose.keypoints["left_hip"] = Keypoint2D("left_hip", 272, 460, 0.95)
    pose.keypoints["right_hip"] = Keypoint2D("right_hip", 328, 460, 0.95)
    from heightvision_core.schemas import HeadFootLocalization
    loc = HeadFootLocalization(
        head_top_xy=(300.0, 130.0),
        foot_bottom_xy=(300.0, 680.0),
        head_quality_score=0.92,
        foot_quality_score=0.92,
        pixel_height_crown_to_sole=550.0,
    )
    est = AllometricModeBEstimator().estimate(pose, loc, person_h_px=550.0, box=box, seg=seg)
    assert est.out_of_domain_suspected is True
    assert est.confidence_grade == "OUT_OF_DOMAIN_UNRELIABLE"
    assert est.suitable_for_actual_measurement is False

    # 5-variant person-isolated evaluation
    rows = []
    rng = np.random.default_rng(42)
    for i in range(15):
        gt = float(155.0 + i * 2.0)
        allo = float(169.5 + 0.35 * (gt - 170.0) + rng.normal(0, 2.0))
        bm = float(170.8 + 0.35 * (gt - 170.0) + rng.normal(0, 2.0))
        fu = 0.5 * (allo + bm)
        rows.append({
            "person_id": f"p_{i:02d}",
            "gt_height_cm": gt,
            "raw_legacy_cm": gt + 18.0,
            "allometric_cm": allo,
            "allometric_interval": (allo - 18.0, allo + 18.0),
            "bodym_cm": bm,
            "bodym_interval": (bm - 18.0, bm + 18.0),
            "fusion_cm": fu,
            "fusion_interval": (fu - 18.0, fu + 18.0),
            "pose_category": "upright_frontal",
            "footwear_category": "sneaker_flat",
            "perspective_risk_level": "moderate",
        })
    comp = ModeBErrorDecomposer.evaluate_five_variants_person_isolated(rows, n_folds=5)
    assert comp["person_id_isolation_verified"] is True
    assert len(comp["variants"]) == 5
    assert comp["variants"]["4_regularized_fusion"]["mae_cm"] < comp["variants"]["1_raw_mode_b_legacy"]["mae_cm"]

    decomp = ModeBErrorDecomposer.decompose_errors([
        {"person_id": r["person_id"], "gt_height_cm": r["gt_height_cm"], "pred_height_cm": r["fusion_cm"], "interval_cm": r["fusion_interval"]}
        for r in rows
    ])
    assert "<160cm" in decomp["by_height_bin"] and ">=180cm" in decomp["by_height_bin"]


# ---------- 6. Mode C MultiViewHeightMeasurementEngine (BA, Outliers, Sync, Unscaled SfM) ----------

def _make_multiview_rig(true_height_m=1.74, noise_px=0.0, outlier_view_idx=None, sync_skew_ms=0.0, scale_verified=True):
    X_foot = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    X_head = np.array([0.0, 0.0, true_height_m], dtype=np.float64)
    cam_specs = [
        ("cam_0", np.array([0.0, -3.5, 1.4]), 1100.0),
        ("cam_1", np.array([2.4, -2.6, 1.5]), 1350.0),  # heterogeneous focal length!
        ("cam_2", np.array([-2.2, -2.8, 1.35]), 980.0),
    ]
    rng = np.random.default_rng(7)
    views = []
    target = np.array([0.0, 0.0, 0.9], dtype=np.float64)
    for idx, (cid, C, f) in enumerate(cam_specs):
        K = np.array([[f, 0.0, 640.0], [0.0, f, 480.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        z_axis = (target - C) / np.linalg.norm(target - C)
        up = np.array([0.0, 0.0, 1.0])
        x_axis = np.cross(z_axis, up)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        R = np.vstack([x_axis, y_axis, z_axis])
        t = (-R @ C).reshape(3, 1)
        P = K @ np.hstack([R, t])

        def _proj(X):
            p = P @ np.append(X, 1.0)
            uv = p[:2] / p[2]
            if noise_px > 0:
                uv = uv + rng.normal(0.0, noise_px, size=2)
            return (float(uv[0]), float(uv[1]))

        h_xy = _proj(X_head)
        f_xy = _proj(X_foot)
        if outlier_view_idx is not None and idx == outlier_view_idx:
            h_xy = (h_xy[0] + 65.0, h_xy[1] - 45.0)  # severe occluded/corrupted 3rd view!
        views.append(CameraViewObservation(
            camera_id=cid, K=K, R=R, t=t,
            head_top_xy=h_xy, foot_bottom_xy=f_xy,
            timestamp_ms=1000.0 + (sync_skew_ms if idx == 1 else 0.0),
            scale_verified=scale_verified,
            scale_source="checkerboard_stereo_rig_meters" if scale_verified else "unscaled_sfm",
        ))
    return views


def test_multiview_engine_ba_heterogeneous_outlier_drop_and_unscaled_sfm_rejection():
    eng = MultiViewHeightMeasurementEngine()

    # 1. Clean heterogeneous-focal 3-view BA -> sub-millimeter precision
    views_clean = _make_multiview_rig(true_height_m=1.74, noise_px=0.5)
    out, audit = eng.measure(views_clean, person_id="mv_01", world_up_axis=(0, 0, 1))
    assert out.measurement_mode == "multiview_geometry"
    assert abs(out.estimated_height_cm - 174.0) < 1.2
    assert audit.heterogeneous_focal_lengths is True
    assert audit.scale_verified is True

    # 2. 3rd view corrupted -> auto-dropped via leave-one-out epipolar check, measurement still accurate!
    views_out = _make_multiview_rig(true_height_m=1.74, outlier_view_idx=2)
    out2, audit2 = eng.measure(views_out, person_id="mv_02")
    assert out2.measurement_mode == "multiview_geometry"
    assert len(audit2.dropped_views) == 1
    assert abs(out2.estimated_height_cm - 174.0) < 0.5

    # 3. Unscaled SfM MUST be strictly rejected!
    views_sfm = _make_multiview_rig(true_height_m=1.74, scale_verified=False)
    out_sfm, audit_sfm = eng.measure(views_sfm, person_id="mv_sfm")
    assert out_sfm.measurement_mode == "rejected"
    assert "missing_absolute_metric_scale" in (out_sfm.rejection_reason or "")
    assert audit_sfm.scale_verified is False

    # 4. Timestamp sync skew flagged cleanly
    views_skew = _make_multiview_rig(true_height_m=1.74, sync_skew_ms=150.0)
    out_sk, audit_sk = eng.measure(views_skew, person_id="mv_skew")
    assert audit_sk.sync_error_suspected is True


# ---------- 7. MeasurementReliabilityEngine & Desktop API ----------

def test_reliability_engine_isotonic_calibration_and_rejection_priority():
    rel_eng = MeasurementReliabilityEngine()
    cal = rel_eng.fit_empirical_calibration(
        val_reliability_scores=[0.25, 0.45, 0.65, 0.80, 0.90, 0.94],
        val_abs_errors_cm=[14.0, 9.5, 4.8, 2.5, 1.8, 1.2],
        source_label="val_independent_n6",
    )
    assert cal["calibrated"] is True
    assert cal["spearman_reliability_vs_abs_error"] < -0.9

    # Monotonicity check: higher reliability MUST map to <= expected error
    e_low, _, p5_low = rel_eng.lookup_calibrated_stats(0.30)
    e_high, _, p5_high = rel_eng.lookup_calibrated_stats(0.92)
    assert e_high <= e_low and p5_high >= p5_low

    # Mode B MUST NEVER reach HIGH_CONFIDENCE even with high raw model confidence!
    img, box, seg, mask, pose = _make_standing_pose_and_mask()
    loc = HeadFootLocalizer().localize(img, box, pose, seg=seg, mask=mask)
    ass_b = rel_eng.evaluate(
        measurement_mode="ai_visual_estimation", seg=seg, pose=pose, head_foot=loc,
        prediction_interval_cm=(152.0, 190.0), raw_model_confidence=0.96,
    )
    assert ass_b.tier in ("LOW_CONFIDENCE", "UNRELIABLE")
    assert ass_b.tier in VALID_RELIABILITY_TIERS

    # Fatal defect MUST prioritize REJECTED!
    img_o, box_o, seg_o, mask_o, pose_o = _make_standing_pose_and_mask(knee_occluded=True)
    loc_o = HeadFootLocalizer().localize(img_o, box_o, pose_o, seg=seg_o, mask=mask_o)
    ass_rej = rel_eng.evaluate(measurement_mode="reference_calibrated", seg=seg_o, pose=pose_o, head_foot=loc_o)
    assert ass_rej.tier == "REJECTED" and ass_rej.should_reject is True


def test_desktop_api_probe_multiview_and_unload_zero_leak():
    api = HeightVisionDesktopAPI(scheduler_mode="AUTO")
    sys_info = api.probe_system()
    assert sys_info["default_offline_privacy"] is True
    assert sys_info["api_version"] == "0.4.0-experimental"

    sess = api.load_session(use_lightweight_cv_only=True)
    assert sess["session_ready"] is True

    mv_res = api.measure_multiview(_make_multiview_rig(true_height_m=1.78, noise_px=0.3), person_id="desk_01")
    assert mv_res["status"] == "measured"
    assert abs(mv_res["measurement"]["estimated_height_cm"] - 178.0) < 1.2
    assert mv_res["reliability"]["tier"] in ("HIGH_CONFIDENCE", "MEDIUM_CONFIDENCE")

    unload = api.unload_session()
    assert unload["unloaded"] is True and unload["residual_leak_detected"] is False
