"""Phase 05 Automated Test Suite: P0 GroundTruthCaptureKit & Privacy Lifecycle, P1 Dual-Annotator
17-Landmark Boundary & Arbitration System, P2 HeadFoot Structured Evidence & OI-04B Fix,
P3 Mode A 4-Category Reference Contract, P4 Mode B Calibration Curve & Bootstrap CI,
P5 Mode C mv08 Epipolar Blind-Spot & Dynamic Pose Guard, P6 Five-Domain Evaluator & AURC,
and P7/P8 Desktop API 5-Badge Taxonomy, Batch 1/10/100, Timeout/Recovery & 10-Page Lab UI.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from heightvision_core.annotation import (
    ANNOTATABLE_LANDMARKS,
    AnnotationStore,
    ArbitrationRecord,
    HeightVisionAnnotationTool,
    LandmarkPoint,
    PersonAnnotation,
    build_standalone_html_annotator,
    compare_annotators,
    generate_consensus_ground_truth,
)
from heightvision_core.api import (
    UI_MEASUREMENT_BADGES,
    HeightVisionDesktopAPI,
    classify_measurement_badge,
)
from heightvision_core.dataset import (
    GroundTruthDatasetManager,
    GroundTruthRecord,
    PhysicalHeightSession,
    SubjectAnonymizer,
    sanitize_log_message,
    validate_ground_truth_record,
    verify_image_integrity,
)
from heightvision_core.evaluation import (
    FIVE_DOMAIN_KEYS,
    EvaluationSample,
    Phase05ScientificEvaluator,
    compute_selective_risk_curve,
)
from heightvision_core.geometry import (
    CameraViewObservation,
    MultiViewHeightMeasurementEngine,
    RealWorldGeometryEngine,
)
from heightvision_core.head_foot import FootLocalizationEngine, HeadFootLocalizer, HeadTopLocalizationEngine
from heightvision_core.measurement import ModeBErrorDecomposer
from heightvision_core.schemas import (
    BBox,
    CameraGeometryResult,
    DepthAnalysisResult,
    Keypoint2D,
    PoseAnalysisResult,
    ReferenceObjectResult,
    SegmentationResult,
)
from heightvision_core.visualization import (
    DESKTOP_LAB_PAGES,
    build_desktop_lab_workbench_html,
    export_desktop_lab_bundle,
)


# ---------- P0: GroundTruthCaptureKit, Schema QC, Anonymizer & Privacy Governance ----------

def test_phase05_ground_truth_schema_and_anonymizer_blocks_pii():
    schema_path = Path(__file__).resolve().parents[2] / "data" / "ground_truth_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    props = schema["properties"]
    for field_name in (
        "height_source_type",
        "repeated_height_readings_cm",
        "measurement_repeat_count",
        "measurement_uncertainty_cm",
        "instrument_model",
        "instrument_calibrated",
        "operator_id",
        "image_sha256",
        "annotation_file_id",
        "camera_model",
        "lens_focal_length_mm",
        "ground_flatness_deg",
        "foot_ground_contact_state",
        "cloud_upload_authorized",
    ):
        assert field_name in props

    anon_id = SubjectAnonymizer.generate_anonymous_subject_id()
    assert anon_id.startswith("hv_subj_")
    ok, reasons = SubjectAnonymizer.validate_anonymous_id(anon_id)
    assert ok is True and reasons == []

    # Must strictly reject phone numbers, emails, national IDs, names & local paths
    for bad in ("13800138000", "user@example.com", "John Doe", "张三", "/home/user/p1"):
        bad_ok, bad_reasons = SubjectAnonymizer.validate_anonymous_id(bad)
        assert bad_ok is False and len(bad_reasons) >= 1

    redacted = sanitize_log_message("Contact user@example.com or 13912345678 at /home/alice/pic.jpg")
    assert "user@example.com" not in redacted
    assert "13912345678" not in redacted
    assert "/home/alice/pic.jpg" not in redacted


def test_phase05_physical_session_qc_blocks_model_backfill_and_uncalibrated():
    pid = SubjectAnonymizer.generate_anonymous_subject_id()
    good_sess = PhysicalHeightSession(
        session_id="sess_01",
        person_id=pid,
        instrument_model="Seca_213_Stadiometer",
        instrument_calibrated=True,
        instrument_last_calibrated_date="2026-12-01",
        repeated_readings_cm=[172.4, 172.6, 172.5],
        operator_id="op_01",
    )
    assert good_sess.repeat_count == 3
    assert good_sess.mean_height_cm == 172.5
    assert good_sess.repeat_spread_cm == pytest.approx(0.2, abs=1e-3)

    rec = GroundTruthRecord(
        sample_id="gt_001",
        person_id=pid,
        true_height_cm=None,
        height_measurement_protocol="stadiometer_barefoot_frankfurt_plane",
        image_id="img_001.png",
        reference_type="aruco_marker",
        reference_dimensions={"width_cm": 20.0, "height_cm": 20.0, "is_grounded_on_floor": True},
        ground_plane_valid=True,
        ground_flatness_deg=0.4,
        foot_ground_contact_state="both_feet_flat_on_floor",
        consent_status="informed_written_consent",
    ).attach_physical_session(good_sess)
    audit_ok = validate_ground_truth_record(rec)
    assert audit_ok["schema_valid"] is True
    assert audit_ok["eligible_for_mode_a_gold"] is True
    assert audit_ok["is_anomalous"] is False

    # Model prediction backfilled into true_height_cm MUST be blocked!
    rec_fake = GroundTruthRecord.from_dict({**rec.to_dict(), "height_source_type": "model_prediction_forbidden"})
    audit_fake = validate_ground_truth_record(rec_fake)
    assert audit_fake["schema_valid"] is False
    assert any("forbidden_model_prediction" in e for e in audit_fake["errors"])

    # Uncalibrated instrument or excessive repeatability spread MUST block Mode A gold!
    rec_uncal = GroundTruthRecord.from_dict({
        **rec.to_dict(),
        "instrument_calibrated": False,
        "repeated_height_readings_cm": [170.0, 172.5, 175.0],
        "true_height_cm": 172.5,
    })
    audit_uncal = validate_ground_truth_record(rec_uncal)
    assert audit_uncal["eligible_for_mode_a_gold"] is False
    assert audit_uncal["is_anomalous"] is True
    assert "measurement_instrument_uncalibrated" in audit_uncal["mode_a_blockers"]


def test_phase05_dataset_manager_privacy_consent_delete_and_sha256(tmp_path: Path):
    mgr = GroundTruthDatasetManager(dataset_version="hv_gt_test_v0.5")
    pid = mgr.register_subject(consent_status="informed_written_consent", cloud_upload_authorized=False)
    sess = PhysicalHeightSession(
        session_id="sess_a",
        person_id=pid,
        instrument_model="Seca_213",
        instrument_calibrated=True,
        repeated_readings_cm=[168.1, 168.3],
        operator_id="op_02",
    )
    mgr.record_physical_session(sess)

    # Create a real crisp synthetic test image on disk and verify SHA-256 + duplicate hash detection
    img = np.zeros((640, 480, 3), dtype=np.uint8)
    for k in range(0, 480, 20):
        cv2.line(img, (k, 0), (k, 639), (220, 220, 220), 2)
    img_p1 = tmp_path / "cap_01.png"
    img_p2 = tmp_path / "cap_02_dup.png"
    cv2.imwrite(str(img_p1), img)
    cv2.imwrite(str(img_p2), img)

    integ = verify_image_integrity(img_p1)
    assert integ["valid"] is True and integ["image_sha256"] is not None

    r1 = GroundTruthRecord(
        sample_id="s_01", person_id=pid, true_height_cm=None,
        height_measurement_protocol="stadiometer_barefoot_frankfurt_plane",
        image_id="cap_01.png", camera_id="cam_a", camera_model="Pixel_9", lens_focal_length_mm=24.0,
        reference_type="aruco_marker", reference_dimensions={"width_cm": 20.0, "height_cm": 20.0},
        ground_plane_valid=True, foot_ground_contact_state="both_feet_flat_on_floor",
        consent_status="informed_written_consent",
    )
    r2 = GroundTruthRecord.from_dict({**r1.to_dict(), "sample_id": "s_02", "image_id": "cap_02_dup.png", "camera_id": "cam_b"})
    mgr.add_record(r1, session_id="sess_a", local_image_path=img_p1)
    mgr.add_record(r2, session_id="sess_a", local_image_path=img_p2)

    qc = mgr.dataset_qc_report()
    assert qc["unique_persons"] == 1
    assert qc["unique_cameras"] == 2
    assert len(qc["duplicate_image_hashes"]) == 1

    # Default local-only: cloud upload MUST raise PermissionError
    with pytest.raises(PermissionError):
        mgr.assert_cloud_upload_allowed("s_01")

    # Export bundle + tamper-evident SHA-256 verification
    bundle = mgr.export_sanitized_bundle(tmp_path / "bundle")
    sha_manifest = json.loads((tmp_path / "bundle" / bundle["integrity_file"]).read_text(encoding="utf-8"))
    assert mgr.verify_dataset_sha256_manifest(sha_manifest)["integrity_ok"] is True

    # Right-to-erasure deletion cleanly removes subject & alters dataset SHA-256
    del_res = mgr.revoke_and_delete_subject(pid)
    assert del_res["subject_removed"] is True and len(del_res["removed_records"]) == 2
    assert mgr.verify_dataset_sha256_manifest(sha_manifest)["integrity_ok"] is False
    assert mgr.dataset_qc_report()["real_data_status"] == "WAITING_FOR_REAL_DATA"


# ---------- P1: Dual-Annotator 17-Landmark Boundary & Arbitration System ----------

def test_phase05_17_landmark_boundary_protocol_and_semantic_rules():
    assert len(ANNOTATABLE_LANDMARKS) == 18  # 6 core + 12 extended boundary/skeletal landmarks
    for req in (
        "anatomical_head_top", "visible_hair_apex", "left_ear", "right_ear",
        "left_heel", "right_heel", "left_toe", "right_toe",
        "left_ankle", "right_ankle", "left_knee", "right_knee", "left_hip", "right_hip",
        "left_outsole_edge", "right_outsole_edge", "ground_contact",
    ):
        assert req in ANNOTATABLE_LANDMARKS

    # Non-visible landmark MUST strictly enforce x=None, y=None (no fabrication!)
    unc = LandmarkPoint(x=123.0, y=456.0, visibility="uncertain_occluded")
    assert unc.x is None and unc.y is None

    # Copying ankle as ground_contact MUST trigger semantic warning!
    bad_ann = PersonAnnotation(
        image_id="img_sem", person_id="p_1", annotator_id="ann_A", image_resolution=(1280, 960),
        left_ankle=LandmarkPoint(300.0, 700.0, "visible"),
        ground_contact=LandmarkPoint(300.5, 700.5, "visible"),
        anatomical_head_top=LandmarkPoint(300.0, 100.0, "visible"),
        visible_hair_apex=LandmarkPoint(300.0, 120.0, "visible"),
    )
    sem = bad_ann.audit_semantic_rules()
    assert sem["semantic_ok"] is False
    assert any("ankle" in w for w in sem["warnings"])
    assert any("hair_apex" in w for w in sem["warnings"])

    # Undo/Redo + strict anti-algorithm-overwrite guard
    store = AnnotationStore()
    v1 = PersonAnnotation(
        image_id="img_u", person_id="p_1", annotator_id="ann_A", image_resolution=(1280, 960),
        anatomical_head_top=LandmarkPoint(300.0, 120.0, "visible"),
    )
    v2 = PersonAnnotation(
        image_id="img_u", person_id="p_1", annotator_id="ann_A", image_resolution=(1280, 960),
        anatomical_head_top=LandmarkPoint(302.0, 122.0, "visible"),
    )
    store.add_or_update(v1)
    store.add_or_update(v2)
    assert store.get_latest("img_u", "p_1", "ann_A").anatomical_head_top.y == 122.0
    reverted = store.undo("img_u", "p_1", "ann_A")
    assert reverted is not None and reverted.anatomical_head_top.y == 120.0
    restored = store.redo("img_u", "p_1", "ann_A")
    assert restored is not None and restored.anatomical_head_top.y == 122.0

    algo_pred = PersonAnnotation(
        image_id="img_u", person_id="p_1", annotator_id="ann_A", image_resolution=(1280, 960),
        anatomical_head_top=LandmarkPoint(310.0, 130.0, "visible"),
        source_type="algorithm_prediction",
    )
    with pytest.raises(PermissionError):
        store.add_or_update(algo_pred)


def test_phase05_dual_annotator_iaa_arbitration_and_consensus_gt(tmp_path: Path):
    tool = HeightVisionAnnotationTool()
    ann_a = PersonAnnotation(
        image_id="real_01", person_id="hv_subj_1", annotator_id="rater_A", image_resolution=(1280, 960),
        head_top=LandmarkPoint(640.0, 110.0, "visible", 0.95),
        anatomical_head_top=LandmarkPoint(640.0, 116.0, "visible", 0.95),
        visible_hair_apex=LandmarkPoint(640.0, 108.0, "visible", 0.95),
        left_heel=LandmarkPoint(610.0, 820.0, "visible", 0.95),
        right_heel=LandmarkPoint(670.0, 822.0, "visible", 0.95),
        left_toe=LandmarkPoint(600.0, 834.0, "visible", 0.95),
        right_toe=LandmarkPoint(680.0, 835.0, "visible", 0.95),
        ground_contact=LandmarkPoint(640.0, 836.0, "visible", 0.95),
    )
    # Rater B agrees closely on most points but disagrees by 14px on ground_contact!
    ann_b = PersonAnnotation(
        image_id="real_01", person_id="hv_subj_1", annotator_id="rater_B", image_resolution=(1280, 960),
        head_top=LandmarkPoint(641.5, 111.0, "visible", 0.95),
        anatomical_head_top=LandmarkPoint(641.0, 117.5, "visible", 0.95),
        visible_hair_apex=LandmarkPoint(641.0, 109.0, "visible", 0.95),
        left_heel=LandmarkPoint(612.0, 821.0, "visible", 0.95),
        right_heel=LandmarkPoint(671.0, 823.0, "visible", 0.95),
        left_toe=LandmarkPoint(601.5, 835.0, "visible", 0.95),
        right_toe=LandmarkPoint(681.0, 836.0, "visible", 0.95),
        ground_contact=LandmarkPoint(640.0, 850.0, "visible", 0.95),
    )
    tool.record_annotation(ann_a)
    tool.record_annotation(ann_b)

    iaa = tool.compare_two_annotators("rater_A", "rater_B", adjudication_threshold_px=8.0)
    assert iaa["overall_euclidean_error"]["p50_px"] is not None
    assert iaa["overall_euclidean_error"]["p95_px"] >= 8.0
    assert iaa["overall_euclidean_error"]["mean_dy_px"] is not None
    assert iaa["flagged_for_adjudication_count"] == 1

    # Before arbitration -> pending_adjudication (never silently averages 14px conflict!)
    pre_cons = tool.build_consensus_for_instance("real_01", "hv_subj_1", "rater_A", "rater_B", adjudication_threshold_px=8.0)
    assert pre_cons.status == "pending_adjudication"
    assert len(pre_cons.unresolved_conflicts) == 1

    # Adjudicator MUST NOT be rater_A or rater_B
    with pytest.raises(ValueError):
        generate_consensus_ground_truth(
            ann_a, ann_b,
            arbitrations=[
                ArbitrationRecord(
                    image_id="real_01", person_id="hv_subj_1", landmark="ground_contact",
                    adjudicator_id="rater_A", resolution_method="use_annotator_a",
                    resolved_point=LandmarkPoint(640.0, 836.0, "visible"),
                )
            ],
        )

    # Valid 3rd-party adjudicator resolves conflict -> adjudicated_gold!
    tool.record_arbitration(
        ArbitrationRecord(
            image_id="real_01", person_id="hv_subj_1", landmark="ground_contact",
            adjudicator_id="adjudicator_C", resolution_method="custom_adjudicated_point",
            resolved_point=LandmarkPoint(640.0, 838.0, "visible", 0.98),
            rationale="Verified outsole shadow boundary under 6x loupe",
        )
    )
    gold = tool.build_consensus_for_instance("real_01", "hv_subj_1", "rater_A", "rater_B", adjudication_threshold_px=8.0)
    assert gold.status == "adjudicated_gold"
    assert gold.annotation.ground_contact.y == 838.0
    assert gold.adjudicator_ids == ["adjudicator_C"]

    html = build_standalone_html_annotator(output_path=str(tmp_path / "ann_v05.html"))
    assert "loupe" in html and "undoBtn" in html and "anatomical_head_top" in html and "localStorage" in html


# ---------- P2: HeadFoot Structured Evidence Contract, Blur/Tilt/Shadow & OI-04B Fix ----------

def test_phase05_headfoot_per_landmark_evidence_blur_shadow_and_oi04b_fix():
    h, w = 800, 600
    img = np.full((h, w, 3), 185, dtype=np.uint8)
    # Add crisp high-frequency texture around head so sharpness is high
    rng = np.random.default_rng(1)
    img[90:210, 240:360] = rng.integers(80, 230, size=(120, 120, 3), dtype=np.uint8)
    # Draw dark ground shadow immediately below sole y=682..694 while far floor stays bright
    img[684:696, 245:355] = 25

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (300, 155), (28, 34), 0, 0, 360, 1, -1)
    mask[185:410, 245:355] = 1
    mask[410:682, 255:292] = 1
    mask[410:682, 308:345] = 1
    mask[655:682, 250:296] = 1
    mask[655:682, 304:350] = 1

    box = BBox(x1=240.0, y1=121.0, x2=360.0, y2=682.0, confidence=0.95)
    seg = SegmentationResult(person_index=0, mask_area_px=int(mask.sum()), mask_confidence=0.92, completeness_ratio=0.95)
    # Ordinary sneaker with tibia=122 (525->647), ankle->sole=34px => drop_ratio=0.278
    # Phase 04 falsely called this platform_thick_sole (>=0.255); Phase 05 OI-04B fix MUST classify sneaker_flat!
    kps = {
        "nose": Keypoint2D("nose", 300, 165, 0.92),
        "left_eye": Keypoint2D("left_eye", 290, 155, 0.93),
        "right_eye": Keypoint2D("right_eye", 310, 155, 0.93),
        "left_shoulder": Keypoint2D("left_shoulder", 252, 225, 0.92),
        "right_shoulder": Keypoint2D("right_shoulder", 348, 225, 0.92),
        "left_hip": Keypoint2D("left_hip", 272, 400, 0.90),
        "right_hip": Keypoint2D("right_hip", 328, 400, 0.90),
        "left_knee": Keypoint2D("left_knee", 274, 525, 0.90),
        "right_knee": Keypoint2D("right_knee", 326, 525, 0.90),
        "left_ankle": Keypoint2D("left_ankle", 274, 647, 0.92),
        "right_ankle": Keypoint2D("right_ankle", 326, 647, 0.92),
        "left_heel": Keypoint2D("left_heel", 270, 676, 0.88),
        "left_big_toe": Keypoint2D("left_big_toe", 278, 679, 0.88),
        "right_heel": Keypoint2D("right_heel", 322, 676, 0.88),
        "right_big_toe": Keypoint2D("right_big_toe", 330, 679, 0.88),
    }
    pose = PoseAnalysisResult(keypoints=kps, model_name="test_wb", mean_confidence=0.90, posture="standing_straight")
    loc = HeadFootLocalizer().localize(img, box, pose, seg=seg, mask=mask)

    assert loc.shoe_type == "sneaker_flat"  # OI-04B fixed!
    assert loc.ground_shadow_detected is True
    assert loc.footwear_anatomical_note is not None and "鞋底厚度" in loc.footwear_anatomical_note
    assert loc.allow_height_calculation is True

    # Verify all 7 required per-landmark evidence fields & ankle NEVER allowed as ground contact
    for lm_key in ("anatomical_head_top", "visible_hair_apex", "ground_contact", "left_heel", "left_toe", "left_ankle"):
        ev = loc.landmark_evidence[lm_key]
        for f in ("coordinates", "confidence", "error_estimate_px", "evidence_sources", "occlusion_state", "anomaly_flags", "allow_height_calculation"):
            assert f in ev
    assert loc.landmark_evidence["left_ankle"]["allow_height_calculation"] is False
    assert loc.landmark_evidence["visible_hair_apex"]["allow_height_calculation"] is False

    # Blurry uniform head -> flags motion_blur_head and lowers quality
    blur_img = np.full((h, w, 3), 180, dtype=np.uint8)
    head_blur = HeadTopLocalizationEngine().localize(blur_img, box, kps, seg=seg, mask=mask)
    assert "motion_blur_head" in head_blur.scenario_tags


# ---------- P3: Mode A 4-Category Reference Classification & 11-Field Contract ----------

def test_phase05_mode_a_four_reference_categories_and_11_field_contract():
    rwg = RealWorldGeometryEngine()
    ref_grounded = ReferenceObjectResult(
        object_type="ruler", known_height_cm=100.0, pixel_height=250.0,
        detection_confidence=0.95, size_reliability=0.98, scale_confirmed=True,
        is_grounded_on_floor=True, ground_contact_confidence=0.95, placement_type="floor_standing",
    )
    ref_suspended = ReferenceObjectResult(
        object_type="a4_paper", known_height_cm=29.7, pixel_height=100.0,
        detection_confidence=0.90, size_reliability=0.95, scale_confirmed=True,
        is_grounded_on_floor=False, placement_type="suspended",
    )
    ref_unverified = ReferenceObjectResult(
        object_type="custom", known_height_cm=None, pixel_height=100.0, scale_confirmed=False, size_reliability=0.2,
    )
    depth_same = DepthAnalysisResult(same_depth_plane=True, depth_discrepancy_ratio=0.02)
    depth_diff = DepthAnalysisResult(same_depth_plane=False, depth_discrepancy_ratio=0.25)

    assert rwg.classify_reference_category(ref_grounded, depth_same) == "grounded_known_size"
    assert rwg.classify_reference_category(ref_suspended, depth_same) == "suspended_reference"
    assert rwg.classify_reference_category(ref_grounded, depth_diff) == "different_depth_plane"
    assert rwg.classify_reference_category(ref_unverified, depth_same) == "unverified_size"

    geom = CameraGeometryResult(image_width=1280, image_height=960, has_real_intrinsics=True, horizon_line_y=450.0, calibration_quality_score=0.92, perspective_quality_score=0.90)
    audit = rwg.evaluate_geometry_audit(geom, ref_grounded, depth_same)
    assert audit.reference_category == "grounded_known_size"
    contract = rwg.build_mode_a_output_contract(audit, 173.4, (169.5, 177.3), final_confidence=0.91, real_photo_sample_count=0)
    for k in (
        "estimated_height_cm", "uncertainty_interval_cm", "calibration_method",
        "calibration_error_cm", "head_localization_error_px", "foot_localization_error_px",
        "camera_parameters", "reference_object_info", "geometric_consistency_score",
        "final_confidence", "reliability_check_passed",
    ):
        assert k in contract
    assert contract["real_photo_domain_status"] == "WAITING_FOR_REAL_DATA(n=0)"


# ---------- P4: Mode B Calibration Curve, Distance/Focal Decomposition & Bootstrap CI ----------

def test_phase05_mode_b_calibration_curve_distance_focal_and_bootstrap_ci():
    rng = np.random.default_rng(123)
    samples = []
    for i in range(19):
        gt = float(156.0 + i * 1.6)
        pred = float(169.0 + 0.4 * (gt - 170.0) + rng.normal(0.0, 3.0))
        samples.append({
            "person_id": f"subj_{i:02d}",
            "gt_height_cm": gt,
            "pred_height_cm": pred,
            "fusion_cm": pred,
            "sigma_cm": 8.0,
            "interval_cm": (pred - 16.0, pred + 16.0),
            "capture_distance_m": 1.9 if i % 3 == 0 else (3.1 if i % 3 == 1 else 4.8),
            "camera_model": "PhoneA" if i % 2 == 0 else "DSLR_B",
            "lens_focal_length_mm": 24.0 if i % 2 == 0 else 50.0,
            "pose_category": "upright_frontal",
            "footwear_category": "sneaker_flat",
        })

    decomp = ModeBErrorDecomposer.decompose_errors(samples)
    assert "near(<2.2m)" in decomp["by_capture_distance"]
    assert "far(>4.0m)" in decomp["by_capture_distance"]
    assert "PhoneA:wide(<26mm)" in decomp["by_camera_focal"]

    cal = ModeBErrorDecomposer.compute_reliability_calibration_curve(samples, n_folds=5)
    assert cal["person_id_isolation_verified"] is True
    assert cal["is_physical_measurement"] is False
    assert len(cal["curve"]) == 5
    assert 0.0 <= cal["expected_calibration_error"] <= 1.0
    assert cal["bootstrap_ci95"]["small_sample_warning"] is True
    assert len(cal["bootstrap_ci95"]["mae_ci95_cm"]) == 2


# ---------- P5: Mode C mv08 Two-View Epipolar Blind-Spot & Dynamic Pose Guard ----------

def _make_cam_view(cid, C, f, X_head, X_foot, ts_ms=1000.0, scale_verified=True, kps_2d=None):
    target = np.array([0.0, 0.0, 0.9], dtype=np.float64)
    K = np.array([[f, 0.0, 640.0], [0.0, f, 480.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    z_axis = (target - C) / np.linalg.norm(target - C)
    up = np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    t = (-R @ C).reshape(3, 1)
    P = K @ np.hstack([R, t])

    def _p(X):
        pr = P @ np.append(X, 1.0)
        return (float(pr[0] / pr[2]), float(pr[1] / pr[2]))

    return CameraViewObservation(
        camera_id=cid, K=K, R=R, t=t,
        head_top_xy=_p(X_head), foot_bottom_xy=_p(X_foot),
        keypoints_2d=kps_2d,
        timestamp_ms=ts_ms,
        scale_verified=scale_verified,
        scale_source="checkerboard_stereo_rig_meters" if scale_verified else "unscaled_sfm",
    )


def test_phase05_mode_c_mv08_epipolar_blind_spot_and_dynamic_pose_rejection():
    eng = MultiViewHeightMeasurementEngine()
    X_f0 = np.array([0.0, 0.0, 0.0])
    X_h0 = np.array([0.0, 0.0, 1.75])
    # Replicate Phase 04 mv08: 2-camera horizontal stereo baseline + unsynced horizontal shift +0.35m along X!
    shift = np.array([0.35, 0.0, 0.0])
    v0 = _make_cam_view("cam_L", np.array([-1.2, -3.5, 1.4]), 1100.0, X_h0, X_f0, ts_ms=1000.0)
    v1_shifted = _make_cam_view("cam_R", np.array([1.2, -3.5, 1.4]), 1100.0, X_h0 + shift, X_f0 + shift, ts_ms=1180.0)

    out_mv08, audit_mv08 = eng.measure([v0, v1_shifted], person_id="mv08_test")
    assert audit_mv08.epipolar_blind_spot_risk is True
    assert audit_mv08.sync_error_suspected is True
    assert out_mv08.measurement_mode == "rejected"
    assert "epipolar_plane_blind_spot" in (out_mv08.rejection_reason or "")
    assert "cam_L" in audit_mv08.per_view_quality_scores
    assert "p95_px" in audit_mv08.reprojection_error_stats_px

    # Dynamic pose change across views (bending between frames) MUST be rejected!
    kps_upright = {"left_shoulder": (620, 260, 0.95), "right_shoulder": (660, 260, 0.95), "left_hip": (625, 430, 0.95), "right_hip": (655, 430, 0.95)}
    kps_bent = {"left_shoulder": (620, 340, 0.95), "right_shoulder": (660, 340, 0.95), "left_hip": (625, 410, 0.95), "right_hip": (655, 410, 0.95)}
    v_a = _make_cam_view("c0", np.array([-1.4, -3.4, 1.4]), 1100.0, X_h0, X_f0, ts_ms=1000.0, kps_2d=kps_upright)
    v_b = _make_cam_view("c1", np.array([1.4, -3.4, 1.4]), 1100.0, X_h0, X_f0, ts_ms=1010.0, kps_2d=kps_bent)
    v_c = _make_cam_view("c2", np.array([0.0, -3.6, 2.2]), 1100.0, X_h0, X_f0, ts_ms=1005.0, kps_2d=kps_upright)
    out_dyn, audit_dyn = eng.measure([v_a, v_b, v_c], person_id="mv_dyn")
    assert audit_dyn.dynamic_pose_change_suspected is True
    assert out_dyn.measurement_mode == "rejected"
    assert "dynamic_pose_change" in (out_dyn.rejection_reason or "")


# ---------- P6: Five-Domain Scientific Evaluator, Selective Risk Curve & Provenance ----------

def test_phase05_five_domain_evaluator_selective_risk_and_provenance(tmp_path: Path):
    ev = Phase05ScientificEvaluator()
    d1 = [
        EvaluationSample(image_id=f"s{i}", person_id=f"p{i}", predicted_height_cm=170.0 + (0.8 if i < 4 else 4.2),
                         actual_height_cm=170.0, prediction_interval_cm=(165.0, 175.0), confidence_score=0.95 - 0.1 * i,
                         measurement_mode="reference_calibrated", measurement_condition="frontal_good")
        for i in range(6)
    ] + [
        EvaluationSample(image_id="s_rej", person_id="p_rej", predicted_height_cm=None, actual_height_cm=170.0,
                         measurement_mode="rejected", rejection_reason="head_cropped", measurement_condition="head_crop")
    ]
    d3 = [
        EvaluationSample(image_id=f"b{i}", person_id=f"bp{i}", predicted_height_cm=172.0, actual_height_cm=165.0 + i * 2.5,
                         prediction_interval_cm=(154.0, 190.0), confidence_score=0.45,
                         measurement_mode="ai_visual_estimation", data_domain="real_photo", measurement_condition="real_mode_b")
        for i in range(6)
    ]
    bundle = ev.export_five_domain_audit(
        domain_samples={
            "Domain_1_Synthetic_3D": d1,
            "Domain_2_Real_World_Mode_A": [],  # Strictly n=0 WAITING_FOR_REAL_DATA!
            "Domain_3_Real_World_Mode_B": d3,
            "Domain_4_Multi_View_Mode_C": [],
            "Domain_5_Occlusion_and_Difficult_Poses": [],
        },
        output_dir=tmp_path / "p05_eval",
        dataset_version="hv_test_v0.5",
    )
    rep = bundle["report"]
    assert rep["cross_domain_mae_pooled"] is False
    assert set(rep["domains"].keys()) == set(FIVE_DOMAIN_KEYS)
    assert rep["domains"]["Domain_2_Real_World_Mode_A"]["status"] == "WAITING_FOR_REAL_DATA"
    assert rep["domains"]["Domain_2_Real_World_Mode_A"]["total_samples"] == 0
    d1_rep = rep["domains"]["Domain_1_Synthetic_3D"]
    assert d1_rep["measured_count"] == 6 and d1_rep["rejected_count"] == 1
    assert d1_rep["selective_risk_curve"]["aurc_mae_cm"] < d1_rep["mae_cm"]  # Higher confidence -> lower error!
    assert d1_rep["bootstrap_ci95"]["sufficient_for_ci"] is True
    assert "git_commit" in rep["provenance"] and "runtime_environment" in rep["provenance"]
    assert (tmp_path / "p05_eval" / "phase05_five_domain_summary.json").exists()


# ---------- P7/P8: Desktop API 5-Badges, Batch 1/10/100, Timeout/Recovery, Weights & Lab UI ----------

def test_phase05_desktop_api_badges_batch_timeout_weights_and_lab_ui(tmp_path: Path):
    # 1. Strict 5-badge taxonomy: AI ESTIMATE MUST NEVER disguise as VERIFIED MEASUREMENT!
    assert set(UI_MEASUREMENT_BADGES) == {
        "VERIFIED MEASUREMENT", "CALIBRATED MEASUREMENT", "AI ESTIMATE", "LOW CONFIDENCE", "REJECTED"
    }
    b_ai = classify_measurement_badge("ai_visual_estimation", "HIGH_CONFIDENCE", 172.0, verified_physical_protocol=True)
    assert b_ai["badge"] == "AI ESTIMATE" and b_ai["is_physical_measurement"] is False
    b_ver = classify_measurement_badge("reference_calibrated", "HIGH_CONFIDENCE", 172.0, verified_physical_protocol=True)
    assert b_ver["badge"] == "VERIFIED MEASUREMENT" and b_ver["is_physical_measurement"] is True
    b_cal = classify_measurement_badge("reference_calibrated", "MEDIUM_CONFIDENCE", 172.0, verified_physical_protocol=False)
    assert b_cal["badge"] == "CALIBRATED MEASUREMENT"
    b_rej = classify_measurement_badge("rejected", "REJECTED", None)
    assert b_rej["badge"] == "REJECTED"

    # 2. Batch processing (1, 10, 100 items) with fault recovery & timeout enforcement
    api = HeightVisionDesktopAPI(scheduler_mode="AUTO", offline_mode=True)
    batch_10 = api.measure_batch(
        [{"image_id": f"img_{i}", "val": i} for i in range(10)],
        worker_fn=lambda it: (_ for _ in ()).throw(RuntimeError("injected_fault")) if it["val"] == 3 else {"status": "ok", "val": it["val"]},
        per_item_timeout_sec=2.0,
    )
    assert batch_10["batch_size"] == 10
    assert batch_10["succeeded"] == 9 and batch_10["failed_or_recovered"] == 1

    batch_timeout = api.measure_batch(
        [{"image_id": "slow_0"}],
        worker_fn=lambda it: (time.sleep(0.35), {"status": "ok"})[1],
        per_item_timeout_sec=0.05,
    )
    assert batch_timeout["timed_out"] == 1

    # 3. Model weight SHA-256 verification (clean pass + tamper detection)
    w_file = tmp_path / "dummy_weight.pt"
    w_file.write_bytes(b"heightvision_phase05_weights_v1")
    w_chk = api.verify_model_weights_sha256({"dummy": w_file})
    assert w_chk["all_weights_ok"] is True
    good_sha = w_chk["weights"]["dummy"]["sha256"]
    assert api.verify_model_weights_sha256({"dummy": w_file}, {"dummy": good_sha})["all_weights_ok"] is True
    assert api.verify_model_weights_sha256({"dummy": w_file}, {"dummy": "0" * 64})["all_weights_ok"] is False

    # 4. 10-page Apple Aurora White Desktop Laboratory UI export
    assert len(DESKTOP_LAB_PAGES) == 10
    lab_bundle = export_desktop_lab_bundle(tmp_path / "lab_ui", summary_data={"domains": {}})
    lab_html = (tmp_path / "lab_ui" / lab_bundle["desktop_lab_html"]).read_text(encoding="utf-8")
    for badge in UI_MEASUREMENT_BADGES:
        assert badge in lab_html
    for page in DESKTOP_LAB_PAGES:
        assert f'id="page-{page["id"]}"' in lab_html
