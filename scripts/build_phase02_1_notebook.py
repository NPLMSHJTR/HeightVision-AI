"""Build the standalone Phase 02.1 Independent Revalidation Google Colab Notebook.

Preserves all Phase 01 and Phase 02 Round 1 notebooks untouched while creating:
    notebooks/phase02/12_phase02_1_independent_revalidation.ipynb

Keeps the exact Phase 02 model stack unchanged (Task 6):
- Detection: YOLO11m + RT-DETR-L (WBF)
- Segmentation: YOLO11n-seg + SAM 2 Tiny (TwoStagePersonSegmenter)
- Pose: ViTPose-base + SmartPoseRouter (YOLO11n-pose -> ViTPose-base)
- Depth: Depth Anything V2 Small
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.build_phase02_notebooks import _code, _md, _setup_cell, pack_project_b64_lines


PHASE02_1_BODY = r'''import base64, json, math, subprocess, sys, time, urllib.request
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics.utils import ASSETS

from heightvision_core.dataset.manager import HeightDatasetManager, HeightDatasetRecord
from heightvision_core.dataset.sample_selector import (
    PersonSampleSelector,
    annotate_source_candidates,
    render_sample_audit_contact_sheet,
)
from heightvision_core.detection.detector import PersonDetector, compute_iou
from heightvision_core.evaluation.evaluator import (
    ConformalIntervalCalibrator,
    EvaluationSample,
    HeightEvaluationEngine,
    compute_detection_map,
    compute_grouped_detection_metrics,
)
from heightvision_core.head_foot.localizer import HeadFootLocalizationEngine
from heightvision_core.measurement.height_engine import measure_multiview_triangulation
from heightvision_core.pipeline import HeightVisionPipeline
from heightvision_core.pose.pose_estimator import PoseEstimator, check_onnxruntime_cuda_ep
from heightvision_core.reference.reference_detector import ReferenceCalibrationEngine
from heightvision_core.schemas import BBox
from heightvision_core.segmentation.segmenter import PersonSegmenter
from heightvision_core.visualization.pdf_report import generate_measurement_pdf
from scripts.stress_test_builder import build_phase02_1_revalidation_suite

# 0. Run complete automated unit & physical consistency test suite on Colab GPU/CPU first!
pytest_ret = subprocess.run(
    [sys.executable, "-B", "-m", "pytest", "-v", "-p", "no:cacheprovider", "heightvision_core/tests/"],
    capture_output=True, text=True,
)
print(pytest_ret.stdout)
if pytest_ret.returncode != 0:
    print(pytest_ret.stderr)
    raise RuntimeError("Automated tests FAILED in Phase 02.1 notebook! Stopping before evaluation.")

has_ort_cuda, ort_provs = check_onnxruntime_cuda_ep()
print(f"CUDA available: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"ORT CUDA EP: {has_ort_cuda} | ORT providers: {ort_provs}")

# 1. Prepare public real source images & run Attribute-Based PersonSampleSelector (ZERO fixed cutouts[0] indexing!)
DATA_DIR = Path("data")
REAL_DIR = DATA_DIR / "real_public_photos"
REVAL_DIR = DATA_DIR / "phase02_1_revalidation_suite"
AUDIT_DIR = CKPT_DIR / "phase02_1_sample_audit"
REAL_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

for fname, asset_name, url in [
    ("real_bus_multiperson.jpg", "bus.jpg", "https://ultralytics.com/images/bus.jpg"),
    ("real_zidane_sport.jpg", "zidane.jpg", "https://ultralytics.com/images/zidane.jpg"),
]:
    dst = REAL_DIR / fname
    if not dst.exists():
        src = Path(ASSETS) / asset_name
        dst.write_bytes(src.read_bytes()) if src.is_file() else urllib.request.urlretrieve(url, dst)

det_sel = PersonDetector("yolo11m", device="auto", allow_fallback=False)
seg_sel = PersonSegmenter("yolo11m_seg", device="auto", allow_fallback=False)
pose_sel = PoseEstimator("vitpose_base", device="auto", allow_fallback=False)
hf_sel = HeadFootLocalizationEngine()
selector = PersonSampleSelector(border_margin_px=8, min_height_px=220.0, min_mask_area_px=6000, min_completeness=0.85, min_kp_visibility=0.70)

all_candidates = []
source_audit_panels = []
for src_fname in ("real_bus_multiperson.jpg", "real_zidane_sport.jpg"):
    src_path = REAL_DIR / src_fname
    src_img = cv2.imread(str(src_path))
    d_b = det_sel.detect(src_img)
    s_b = seg_sel.segment(src_img, d_b.boxes)
    p_b = pose_sel.estimate(src_img, d_b.boxes, s_b.masks)
    hfs = [hf_sel.localize(src_img, b, po, sr, m) for b, po, sr, m in zip(d_b.boxes, p_b.poses, s_b.results, s_b.masks)]
    cands = selector.inspect_candidates(
        source_image_id=src_path.stem,
        source_image_path=str(src_path),
        image_bgr=src_img,
        boxes=d_b.boxes,
        masks=s_b.masks,
        segs=s_b.results,
        poses=p_b.poses,
        head_feet=hfs,
    )
    all_candidates.extend(cands)
    source_audit_panels.append(annotate_source_candidates(src_img, cands, title=f"Source Candidate Audit: {src_fname}"))

candidate_audit_records = selector.save_candidate_audit_assets(all_candidates, AUDIT_DIR)
complete_cands = selector.select_complete_standing(all_candidates)
edge_cands = selector.select_by_group(all_candidates, "B_edge_cropped")
non_standing_cands = [c for c in all_candidates if c.standing_posture in ("sitting", "crouching", "leaning_bending", "tiptoe")]
if not non_standing_cands:
    non_standing_cands = selector.select_by_group(all_candidates, "E_non_standing")

print(
    f"Attribute Selector Summary: total={len(all_candidates)} | "
    f"Group A complete={len(complete_cands)} ({[c.candidate_id for c in complete_cands]}) | "
    f"Group B edge_cropped={len(edge_cands)} ({[c.candidate_id for c in edge_cands]}) | "
    f"Group E non_standing={len(non_standing_cands)} ({[c.candidate_id for c in non_standing_cands]})"
)
assert len(complete_cands) >= 2, f"Expected >=2 attribute-verified complete standing candidates, got {len(complete_cands)}"

# 2. Build Phase 02.1 Independent Revalidation Suite (Groups A-F + 7 Decoupled Extreme Scenarios)
mgr, scene_audit_items = build_phase02_1_revalidation_suite(
    complete_candidates=complete_cands,
    edge_cropped_candidates=edge_cands,
    non_standing_candidates=non_standing_cands,
    output_dir=REVAL_DIR,
)

for fname in ("real_bus_multiperson.jpg", "real_zidane_sport.jpg"):
    im = cv2.imread(str(REAL_DIR / fname))
    h_r, w_r = im.shape[:2]
    mgr.add_record(HeightDatasetRecord(
        image_id=Path(fname).stem, person_id=f"unlabeled_{Path(fname).stem}", actual_height_cm=None,
        body_pose="mixed_real_scene", occlusion_level="moderate", image_resolution=[w_r, h_r],
        measurement_condition="real_world_unlabeled_photo", image_path=str(REAL_DIR / fname),
        split="unassigned", data_source="ultralytics_coco_public_sample", license="COCO/Sample",
        annotation_basis="unlabeled_visual_validation_only",
        notes=json.dumps({"data_domain": "real_photo", "sample_group": "real_photo", "reporting_stratum": "F_real_photo_domain"}),
    ))

mgr.save_json(DATA_DIR / "phase02_1_revalidation_dataset.json")
mgr.save_sqlite(DATA_DIR / "phase02_1_revalidation_dataset.db")
mgr.validate_no_person_leakage()

# Render visual sample audit contact sheet so human reviewers can verify every selected subject!
audit_sheet_path = AUDIT_DIR / "phase02_1_sample_audit_grid.png"
render_sample_audit_contact_sheet(source_audit_panels, scene_audit_items, audit_sheet_path, cols=4, tile_w=380, tile_h=285)
print(f"Visual Sample Audit Contact Sheet saved: {audit_sheet_path} ({audit_sheet_path.stat().st_size} B)")

# Free selector models before full pipeline benchmark
del det_sel, seg_sel, pose_sel
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# 3. Initialize Phase 02.1 Pipeline (EXACT same Phase 02 model stack per Task 6!)
pipe = HeightVisionPipeline(
    detector_model="yolo11m",
    secondary_detector="rtdetr_l",
    detection_fusion_method="wbf",
    segmenter_model="yolo11n_seg",
    use_two_stage_segmentation=True,
    sam2_refiner_model="sam2_t",
    pose_model="vitpose_base",
    use_smart_pose_router=True,
    fast_pose_model="yolo11n_pose",
    depth_model="depth_anything_v2_small",
    device="auto",
    runtime_mode="colab_cloud_gpu",
)

def _build_user_ref(rec: HeightDatasetRecord, meta: dict):
    if not (rec.reference_object and rec.reference_corners_xy and rec.reference_size):
        return None
    is_g = meta.get("reference_is_grounded_true")
    ref_bot_h = meta.get("reference_bottom_height_cm_provided")
    uref = {
        "object_type": rec.reference_object,
        "corners_xy": rec.reference_corners_xy,
        "known_height_cm": rec.reference_size["height_cm"],
        "known_width_cm": rec.reference_size["width_cm"],
        "is_grounded_on_floor": bool(is_g) if is_g is not None else None,
        "reference_bottom_height_cm": ref_bot_h,
        "placement_type": "floor_standing" if is_g else "suspended",
    }
    return uref

# 4. Fit ConformalIntervalCalibrator strictly on independent VAL split (ZERO test leakage!)
val_res, val_sig, val_records_audit = [], [], []
for r in mgr.get_split("val", require_height_label=True):
    im = cv2.imread(r.image_path)
    meta = json.loads(r.notes)
    uref = _build_user_ref(r, meta)
    out = pipe.analyze(im, image_id=r.image_id, user_reference=uref, camera_intrinsics=r.camera_intrinsics)
    p = out.persons[0] if out.persons else None
    if p and p.estimated_height_cm is not None and p.measurement_mode == "reference_calibrated":
        err_cm = abs(p.estimated_height_cm - r.actual_height_cm)
        unc_cm = float((p.fusion_trace or {}).get("fused_uncertainty_cm") or 2.0)
        val_res.append(err_cm)
        val_sig.append(unc_cm)
        val_records_audit.append({
            "image_id": r.image_id,
            "person_id": r.person_id,
            "ref_type": r.reference_object,
            "cam_height_source": out.camera_geometry.get("camera_height_source"),
            "cam_height_m": out.camera_geometry.get("estimated_camera_height_m"),
            "gt_cm": r.actual_height_cm,
            "pred_cm": p.estimated_height_cm,
            "abs_err_cm": round(err_cm, 2),
            "sigma_cm": round(unc_cm, 2),
        })

calibrator = ConformalIntervalCalibrator(target_coverage=0.95)
cal_info = calibrator.fit(val_res, val_sig, split_name="val")
pipe.height_engine.conformal_calibrator = calibrator
print("Conformal Calibrator fitted strictly on VAL split:", json.dumps(cal_info, ensure_ascii=False))
print("VAL audit records:", json.dumps(val_records_audit, ensure_ascii=False))

# 5. Evaluate strictly held-out TEST split + Real Unlabeled Photos with CUDA-synchronized timing
by_img = {}
for r in mgr.records:
    if r.split in ("test", "unassigned"):
        by_img.setdefault(r.image_id, []).append(r)

# Warmup 2 runs before CUDA-synced timed evaluation
warmup_im = cv2.imread(str(REVAL_DIR / "t01_frontal_standing_ruler.jpg"))
for _ in range(2):
    _ = pipe.analyze(warmup_im, image_id="warmup")
if torch.cuda.is_available():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

eval_samples, gt_boxes_all, pred_boxes_all, img_metas = [], [], [], []
full_predictions_log, geometry_grounding_audit = [], []
pipeline_latencies_ms = []
uncalibrated_test_covered = []

def _match_persons_by_iou(recs_list, persons_list, boxes_list):
    """Greedy IoU matching so multi-person scenes NEVER swap person_id ordering!"""
    matched = [None] * len(recs_list)
    used_p = set()
    for ri, r in enumerate(recs_list):
        meta = json.loads(r.notes) if (r.notes and r.notes.startswith("{")) else {}
        if "gt_bbox_xyxy" not in meta:
            if ri < len(persons_list) and ri not in used_p:
                matched[ri] = persons_list[ri]
                used_p.add(ri)
            continue
        gb = meta["gt_bbox_xyxy"]
        gbox = BBox(gb[0], gb[1], gb[2], gb[3], 1.0)
        best_iou, best_pi = 0.25, -1
        for pi, pb in enumerate(boxes_list):
            if pi in used_p:
                continue
            iou = compute_iou(pb, gbox)
            if iou > best_iou:
                best_iou, best_pi = iou, pi
        if best_pi >= 0 and best_pi < len(persons_list):
            matched[ri] = persons_list[best_pi]
            used_p.add(best_pi)
    return matched

for img_id, recs in by_img.items():
    im = cv2.imread(recs[0].image_path)
    if im is None:
        continue
    meta0 = json.loads(recs[0].notes) if (recs[0].notes and recs[0].notes.startswith("{")) else {}
    uref = _build_user_ref(recs[0], meta0)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    art = pipe.analyze_with_artifacts(
        im,
        image_id=img_id,
        user_reference=uref,
        camera_intrinsics=recs[0].camera_intrinsics,
        enable_auto_reference=(recs[0].reference_object is not None),
        checkerboard_square_size_cm=4.0 if recs[0].reference_object == "checkerboard" else None,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    synced_ms = (time.perf_counter() - t0) * 1000.0
    pipeline_latencies_ms.append(synced_ms)

    fr = art.frame_result
    ref0 = art.references[0] if art.references else None
    dep0 = art.depth_analyses[0] if art.depth_analyses else None
    geometry_grounding_audit.append({
        "image_id": img_id,
        "condition": recs[0].measurement_condition,
        "sample_group": meta0.get("sample_group"),
        "ref_type": ref0.object_type if ref0 else None,
        "is_grounded_on_floor": ref0.is_grounded_on_floor if ref0 else None,
        "ground_contact_confidence": ref0.ground_contact_confidence if ref0 else None,
        "reference_pose_valid": ref0.reference_pose_valid if ref0 else None,
        "pnp_distance_m": ref0.pnp_distance_m if ref0 else None,
        "pnp_reproj_px": ref0.pnp_reprojection_error_px if ref0 else None,
        "camera_height_source": fr.camera_geometry.get("camera_height_source"),
        "estimated_camera_height_m": fr.camera_geometry.get("estimated_camera_height_m"),
        "estimated_pitch_deg": fr.camera_geometry.get("estimated_pitch_deg"),
        "estimated_roll_deg": fr.camera_geometry.get("estimated_roll_deg"),
        "rectification_applied": fr.camera_geometry.get("perspective_rectification_applied"),
        "ground_plane_uncertain": fr.camera_geometry.get("ground_plane_uncertain"),
        "depth_type": dep0.depth_type if dep0 else None,
        "pnp_depth_ratio": dep0.pnp_depth_ratio if dep0 else None,
        "suspended_anomaly": dep0.suspended_reference_anomaly if dep0 else None,
    })

    full_predictions_log.append({
        "image_id": img_id,
        "split": recs[0].split,
        "condition": recs[0].measurement_condition,
        "synced_latency_ms": round(synced_ms, 2),
        "camera_geometry": fr.camera_geometry,
        "multi_person_comparison": fr.multi_person_comparison,
        "persons": [p.to_phase02_dict() for p in fr.persons],
    })

    if img_id == "t06_multiperson_diff_depth":
        generate_measurement_pdf(im, art, CKPT_DIR / "phase02_1_multiperson_report.pdf")

    if recs[0].has_ground_truth_height():
        gts = []
        for r in recs:
            b = json.loads(r.notes)["gt_bbox_xyxy"]
            gts.append(BBox(b[0], b[1], b[2], b[3], 1.0))
        gt_boxes_all.append(gts)
        pred_boxes_all.append(art.boxes)
        img_metas.append({"image_id": img_id, "occlusion_level": recs[0].occlusion_level})

    matched_persons = _match_persons_by_iou(recs, fr.persons, art.boxes)
    for r, p in zip(recs, matched_persons):
        meta = json.loads(r.notes) if (r.notes and r.notes.startswith("{")) else {}
        domain = meta.get("data_domain", "real_photo" if not r.has_ground_truth_height() else "calibrated_3d_pinhole_projection")
        if p and p.estimated_height_cm is not None and r.actual_height_cm is not None:
            raw_sig = float((p.fusion_trace or {}).get("fused_uncertainty_cm") or 2.0)
            uncalibrated_test_covered.append(1.0 if abs(p.estimated_height_cm - r.actual_height_cm) <= 1.96 * raw_sig else 0.0)

        eval_samples.append(EvaluationSample(
            image_id=img_id,
            person_id=r.person_id,
            predicted_height_cm=p.estimated_height_cm if p else None,
            actual_height_cm=r.actual_height_cm,
            prediction_interval_cm=p.prediction_interval_cm if p else None,
            measurement_mode=p.measurement_mode if p else "rejected",
            measurement_condition=r.measurement_condition or "unspecified",
            body_pose=r.body_pose or "unknown",
            occlusion_level=r.occlusion_level or "none",
            reference_object=r.reference_object,
            quality_grade=(p.measurement_quality or {}).get("grade", "REJECTED") if p else "REJECTED",
            confidence_score=p.confidence if p else 0.0,
            rejection_reason=p.rejection_reason if p else "person_not_detected",
            latency_ms=synced_ms,
            is_calibrated_good_condition=bool(meta.get("is_calibrated_good_condition", False)),
            split=r.split,
            data_domain=domain,
            annotation_basis=r.annotation_basis,
            pred_head_xy=tuple(p.head_top) if (p and p.head_top) else None,
            gt_head_xy=tuple(meta["gt_head_top_xy"]) if "gt_head_top_xy" in meta else None,
            pred_foot_xy=tuple(p.foot_bottom) if (p and p.foot_bottom) else None,
            gt_foot_xy=tuple(meta["gt_foot_bottom_xy"]) if "gt_foot_bottom_xy" in meta else None,
            image_height_px=im.shape[0],
            gt_person_height_px=abs(meta["gt_foot_bottom_xy"][1] - meta["gt_head_top_xy"][1]) if "gt_head_top_xy" in meta else None,
            sample_group=str(meta.get("sample_group", "unspecified")),
            reporting_stratum=str(meta.get("reporting_stratum", "unspecified")),
            cutout_source=str(meta.get("cutout_source", "")),
            selection_reason=str(meta.get("selection_reason", "")),
        ))

pipeline_peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0

# 6. Repeated CUDA-synced latency check (5 repeats on t01)
rep_lats = []
for _ in range(5):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = pipe.analyze(warmup_im, image_id="timing_rep")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    rep_lats.append((time.perf_counter() - t0) * 1000.0)

pipeline_timing = {
    "cuda_synchronized": bool(torch.cuda.is_available()),
    "warmup_runs": 2,
    "all_scenes_count": len(pipeline_latencies_ms),
    "all_scenes_mean_ms": round(float(np.mean(pipeline_latencies_ms)), 2),
    "all_scenes_p50_ms": round(float(np.percentile(pipeline_latencies_ms, 50)), 2),
    "all_scenes_p95_ms": round(float(np.percentile(pipeline_latencies_ms, 95)), 2),
    "repeated_single_scene_mean_ms": round(float(np.mean(rep_lats)), 2),
    "repeated_single_scene_p95_ms": round(float(np.percentile(rep_lats, 95)), 2),
    "pipeline_peak_vram_mb": pipeline_peak_vram_mb,
}

# 7. Category 17: Multi-view 3D triangulation check
K_mv = np.array([[1050.0, 0.0, 640.0], [0.0, 1050.0, 480.0], [0.0, 0.0, 1.0]])
X_foot, X_head = np.array([0.0, 0.0, 4.0]), np.array([0.0, 1.782, 4.0])
mv_views = []
for cam_pos, yaw in [(np.array([-1.3, 1.4, 0.0]), -18.0), (np.array([1.3, 1.4, 0.0]), 18.0)]:
    rad = math.radians(yaw)
    R = np.diag([1.0, -1.0, 1.0]) @ np.array([[math.cos(rad), 0, math.sin(rad)], [0, 1, 0], [-math.sin(rad), 0, math.cos(rad)]])
    t = (-R @ cam_pos).reshape(3, 1)
    P = K_mv @ np.hstack([R, t])
    ph, pf = P @ np.append(X_head, 1.0), P @ np.append(X_foot, 1.0)
    mv_views.append({"K": K_mv, "R": R, "t": t, "head_top_xy": (ph[:2]/ph[2]).tolist(), "foot_bottom_xy": (pf[:2]/pf[2]).tolist()})
mv_out = measure_multiview_triangulation(mv_views).to_phase02_dict()

# 8. Compute unified single-source evaluation + conformal interval width audit
det_eval = compute_detection_map(pred_boxes_all, gt_boxes_all)
det_grouped = compute_grouped_detection_metrics(pred_boxes_all, gt_boxes_all, img_metas)
ev_engine = HeightEvaluationEngine()
bundle_paths = ev_engine.export_audit_bundle(
    eval_samples, CKPT_DIR, prefix="phase02_1_full_eval", detection_eval=det_eval
)
summary = json.loads(bundle_paths["summary_json"].read_text(encoding="utf-8"))
interval_audit = calibrator.audit_interval_performance(eval_samples, anomalous_width_threshold_cm=30.0)

final_payload = {
    "phase": "02.1",
    "hardware": HW,
    "ort_cuda_ep_available": has_ort_cuda,
    "ort_providers": ort_provs,
    "pytest_cloud_summary": pytest_ret.stdout.splitlines()[-3:] if pytest_ret.stdout else [],
    "candidate_selection_audit": candidate_audit_records,
    "pipeline_timing_cuda_synced": pipeline_timing,
    "conformal_calibrator": {
        **cal_info,
        "val_records": val_records_audit,
        "test_uncalibrated_196sigma_coverage": round(float(np.mean(uncalibrated_test_covered)), 4) if uncalibrated_test_covered else None,
        "interval_audit": interval_audit,
    },
    "geometry_and_grounding_audit": geometry_grounding_audit,
    "evaluation_summary": summary,
    "detection_grouped": det_grouped,
    "multiview_3d_category17": mv_out,
    "per_sample_table": [s.to_flat_dict() for s in eval_samples],
}
(CKPT_DIR / "PHASE02_1_FINAL_RESULTS.json").write_text(json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8")

print("=== PHASE02_1_FINAL_RESULTS_BEGIN ===")
print(json.dumps(final_payload, ensure_ascii=False))
print("=== PHASE02_1_FINAL_RESULTS_END ===")
'''

PHASE02_1_AUDIT_CELL = r'''# Display & export compact Visual Sample Audit Contact Sheet (separate cell to guarantee zero stdout truncation)
import base64
from pathlib import Path
import cv2
from IPython.display import Image as IPyImage, display

audit_sheet_path = CKPT_DIR / "phase02_1_sample_audit" / "phase02_1_sample_audit_grid.png"
assert audit_sheet_path.is_file(), f"Missing {audit_sheet_path}"
display(IPyImage(filename=str(audit_sheet_path)))

sheet_bgr = cv2.imread(str(audit_sheet_path))
sh, sw = sheet_bgr.shape[:2]
scale = min(1.0, 1200.0 / max(1, sw))
compact = cv2.resize(sheet_bgr, (int(sw * scale), int(sh * scale)), interpolation=cv2.INTER_AREA)
_, jpg_buf = cv2.imencode(".jpg", compact, [cv2.IMWRITE_JPEG_QUALITY, 68])
b64_str = base64.b64encode(jpg_buf.tobytes()).decode("ascii")
print("=== PHASE02_1_AUDIT_SHEET_JPG_B64_BEGIN ===")
print(b64_str)
print("=== PHASE02_1_AUDIT_SHEET_JPG_B64_END ===")
'''


def build_phase02_1_notebook(project_root: Path) -> Path:
    b64_lines = pack_project_b64_lines(project_root)
    nb_dir = project_root / "notebooks" / "phase02"
    nb_dir.mkdir(parents=True, exist_ok=True)
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
        },
        "cells": [
            _md(
                "# HeightVision AI — Phase 02.1 Critical Bug Fixes & Independent Revalidation\n\n"
                "本 Notebook 保持 Phase 02 模型栈完全稳定（YOLO11m+RT-DETR-L WBF、YOLO11n-seg+SAM 2、ViTPose-base、SmartPoseRouter、Depth Anything V2 Small），"
                "在云端执行完整 29 项单元测试 + 属性驱动样本筛选 + 7 类解耦极端场景 + 独立保形校准与 6 分层全量复测。"
            ),
            _setup_cell(b64_lines, "12_phase02_1"),
            _code(PHASE02_1_BODY),
            _code(PHASE02_1_AUDIT_CELL),
        ],
    }
    # Force RUN_FROM_SCRATCH = True by default in setup cell so Phase 02.1 ALWAYS unpacks the fixed code over any cached Phase 02 files!
    nb["cells"][1]["source"] = [
        line.replace("RUN_FROM_SCRATCH = False", "RUN_FROM_SCRATCH = True")
        for line in nb["cells"][1]["source"]
    ]
    out = nb_dir / "12_phase02_1_independent_revalidation.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out_p = build_phase02_1_notebook(root)
    print(f"Built {out_p} ({out_p.stat().st_size / 1024.0:.1f} KB)")
