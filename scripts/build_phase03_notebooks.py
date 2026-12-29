"""Build all 12 modular Phase 03 Google Colab Notebooks (lightweight git-clone, zero base64 bloat).

Generates under `notebooks/phase03/`:
  01_environment_setup.ipynb
  02_dataset_audit.ipynb
  03_real_photo_dataset_ingestion.ipynb
  04_rtmpose_cuda_integration.ipynb
  05_head_foot_localization.ipynb
  06_real_world_geometry.ipynb
  07_mode_a_measurement.ipynb
  08_bodym_research.ipynb
  09_mode_b_estimation.ipynb
  10_cross_domain_evaluation.ipynb
  11_gpu_benchmark.ipynb
  12_full_pipeline_evaluation.ipynb
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def _md(text: str) -> Dict[str, Any]:
    lines = text.splitlines(keepends=True)
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code(code: str, form: bool = False) -> Dict[str, Any]:
    lines = code.splitlines(keepends=True)
    meta: Dict[str, Any] = {"cellView": "form"} if form else {}
    return {"cell_type": "code", "execution_count": None, "metadata": meta, "outputs": [], "source": lines}


def _wrap_nb(cells: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
        },
        "cells": cells,
    }


COMMON_SETUP_CELL = r'''#@title Environment Setup: Clone HeightVision-AI (Phase 03) & Install Compatible GPU Deps
import os, shutil, subprocess, sys
from pathlib import Path

RUN_FROM_SCRATCH = True  #@param {type:"boolean"}
REPO_URL = "https://github.com/NPLMSHJTR/HeightVision-AI.git"
REPO_BRANCH = "phase03-real-world-measurement"  #@param {type:"string"}
PROJECT_DIR = Path("/content/heightvision_ai")
OUT_DIR = PROJECT_DIR / "reports" / "phase03_cloud_run"

if RUN_FROM_SCRATCH and PROJECT_DIR.exists():
    shutil.rmtree(PROJECT_DIR, ignore_errors=True)

if not (PROJECT_DIR / "heightvision_core" / "pipeline.py").is_file():
    rc = subprocess.call(["git", "clone", "--depth", "1", "-b", REPO_BRANCH, REPO_URL, str(PROJECT_DIR)])
    if rc != 0:
        subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, str(PROJECT_DIR)])
else:
    subprocess.check_call(["git", "-C", str(PROJECT_DIR), "pull", "--ff-only"])

OUT_DIR.mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# Install core deps + clean onnxruntime-gpu BEFORE importing onnxruntime in this process!
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "ultralytics>=8.3.50", "timm>=1.0.9", "rtmlib>=0.0.13",
    "onnx>=1.16.0", "reportlab>=4.2.0", "pytest>=8.0.0", "huggingface_hub>=0.24.0",
])
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime"], capture_output=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu"])

# Import torch FIRST so bundled NVIDIA CUDA/cuDNN shared libs are on the dynamic linker path
import torch
import onnxruntime as ort
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception as _e:
        print("preload_dlls note:", _e)

from heightvision_core.gpu.engine import probe_hardware
from heightvision_core.gpu.scheduler import monitor_gpu_vram, probe_acceleration_capabilities

HW = probe_hardware()
VRAM = monitor_gpu_vram()
ACCEL = probe_acceleration_capabilities()
print(f"[Phase 03 Setup] GPU={HW.get('gpu_name')} | CUDA={HW.get('cuda_available')} ({HW.get('cuda_version')}) | ORT_CUDA={ACCEL.get('onnxruntime_cuda_ep')} | FreeVRAM={VRAM.get('free_mb')}MB")
'''


# ==============================================================================
# Notebook 12: End-to-End Full Phase 03 Cloud Evaluation (Tesla T4 Master Run!)
# ==============================================================================
NB12_CELL_1_TESTS = r'''#@title Step 1: Run Full 52-Test Phase 01–03 Suite & Verify WholeBody-133 + UnifiedInferenceScheduler
import json, subprocess, sys, urllib.request
from pathlib import Path
from ultralytics.utils import ASSETS
from heightvision_core.pose.pose_estimator import validate_wholebody_index_mapping
from heightvision_core.gpu.scheduler import UnifiedInferenceScheduler

pytest_ret = subprocess.run(
    [sys.executable, "-B", "-m", "pytest", "-v", "-p", "no:cacheprovider", "heightvision_core/tests/"],
    capture_output=True, text=True,
)
print(pytest_ret.stdout[-2500:])
if pytest_ret.returncode != 0:
    print(pytest_ret.stderr[-1500:])
    raise RuntimeError("Phase 03 automated test suite FAILED on Colab!")

wb_check = validate_wholebody_index_mapping(133)
sched = UnifiedInferenceScheduler(mode="AUTO")
t4_plan = sched.select_profile(quality_tier="high", enable_rtmpose_cuda=True)
print("WholeBody-133 check:", json.dumps(wb_check))
print("Scheduler T4 Plan:", json.dumps(t4_plan.to_dict(), ensure_ascii=False, indent=2))

DATA_DIR = Path("data")
REAL_DIR = DATA_DIR / "real_public_photos"
REVAL_DIR = DATA_DIR / "phase03_revalidation_suite"
AUDIT_DIR = OUT_DIR / "sample_audit"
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
'''


NB12_CELL_2_BODYM = r'''#@title Step 2: Live Amazon BodyM Public AWS S3 (CC BY-NC 4.0) Anthropometric Analysis & Independent Mode B Fit
import json
from heightvision_core.dataset.real_photo_dataset import (
    export_phase03_dataset_audit_json,
    fetch_and_analyze_bodym_split,
)
from heightvision_core.measurement.mode_b_estimator import AllometricModeBEstimator

audit_json_path = export_phase03_dataset_audit_json(OUT_DIR / "phase03_real_dataset_audit.json")
print("Exported 14-dataset compliance audit:", audit_json_path)

bodym_results = {}
for split_name in ("train", "testA", "testB"):
    try:
        bodym_results[split_name] = fetch_and_analyze_bodym_split(split_name, timeout_sec=30.0)
        st = bodym_results[split_name]
        print(
            f"[BodyM {split_name}] n={st['n_subjects']} | height_mean={st['height_cm']['mean']}±{st['height_cm']['std']} cm | "
            f"sh_hip={st['shoulder_to_hip_width']['mean']} | ridge_mae={(st.get('allometric_ridge_model') or {}).get('train_mae_cm')} cm "
            f"(r2={(st.get('allometric_ridge_model') or {}).get('r2')})"
        )
    except Exception as exc:
        bodym_results[split_name] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"[BodyM {split_name}] fetch warning:", exc)

# Fit Mode B estimator STRICTLY on Amazon BodyM `train` split (ZERO overlap with UniqueData test set!)
if "train" in bodym_results and "height_cm" in bodym_results["train"]:
    bodym_mode_b_estimator = AllometricModeBEstimator.from_bodym_train_stats(bodym_results["train"])
else:
    bodym_mode_b_estimator = AllometricModeBEstimator()

default_mode_b_estimator = AllometricModeBEstimator()
print("BodyM-fitted Mode B priors:", json.dumps(bodym_mode_b_estimator.priors, ensure_ascii=False, indent=2))
(OUT_DIR / "phase03_bodym_train_stats.json").write_text(json.dumps(bodym_results, indent=2, ensure_ascii=False), encoding="utf-8")
'''


NB12_CELL_3_RTMPOSE_BENCH = r'''#@title Step 3: RTMPose-m WholeBody CUDA EP Direct-BBox Benchmark (CPU vs CUDA, Resolution & Single/Multi-Person)
import json, math, subprocess, time
import cv2
import numpy as np
import torch

from heightvision_core.detection.detector import PersonDetector
from heightvision_core.pose.pose_estimator import (
    COCO17_NAMES,
    WHOLEBODY_FACE_INDICES,
    WHOLEBODY_FOOT_INDICES,
    PoseEstimator,
    inspect_rtmlib_active_providers,
)

def _gpu_used_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
        return round(float(out.strip().splitlines()[0].strip()), 2)
    except Exception:
        return -1.0

bus_bgr = cv2.imread(str(REAL_DIR / "real_bus_multiperson.jpg"))
det_b = PersonDetector("yolo11m", device="cuda", allow_fallback=False)
bus_boxes = det_b.detect(bus_bgr).boxes
del det_b
torch.cuda.empty_cache()

vram_pre = _gpu_used_mb()
rtm_cpu = PoseEstimator("rtmpose_m", device="cpu", allow_fallback=False)
cpu_provs = inspect_rtmlib_active_providers(rtm_cpu._model)

# Warmup + timed CPU EP
for _ in range(1):
    _ = rtm_cpu.estimate(bus_bgr, bus_boxes)
cpu_lats = []
cpu_last = None
for _ in range(4):
    t0 = time.perf_counter()
    cpu_last = rtm_cpu.estimate(bus_bgr, bus_boxes)
    cpu_lats.append((time.perf_counter() - t0) * 1000.0)
del rtm_cpu

# CUDA EP
vram_before_cuda = _gpu_used_mb()
rtm_cuda = PoseEstimator("rtmpose_m", device="cuda", allow_fallback=False)
cuda_provs = inspect_rtmlib_active_providers(rtm_cuda._model)
for _ in range(2):
    _ = rtm_cuda.estimate(bus_bgr, bus_boxes)
torch.cuda.synchronize()

cuda_lats = []
cuda_last = None
for _ in range(12):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cuda_last = rtm_cuda.estimate(bus_bgr, bus_boxes)
    torch.cuda.synchronize()
    cuda_lats.append((time.perf_counter() - t0) * 1000.0)
vram_after_cuda = _gpu_used_mb()

# Verify CPU vs CUDA numerical parity across ALL COCO-17 + WholeBody foot + face keypoints
all_names = list(COCO17_NAMES) + list(WHOLEBODY_FOOT_INDICES.keys()) + list(WHOLEBODY_FACE_INDICES.keys())
diffs_all, diffs_foot = [], []
foot_vis_n, foot_tot_n = 0, 0
for p_c, p_g in zip(cpu_last.poses, cuda_last.poses):
    for n in all_names:
        kc, kg = p_c.keypoints.get(n), p_g.keypoints.get(n)
        if kc and kg and kc.confidence >= 0.30 and kg.confidence >= 0.30:
            d = math.hypot(kc.x - kg.x, kc.y - kg.y)
            diffs_all.append(d)
            if n in WHOLEBODY_FOOT_INDICES:
                diffs_foot.append(d)
    for fn in WHOLEBODY_FOOT_INDICES:
        foot_tot_n += 1
        kf = p_g.keypoints.get(fn)
        if kf and kf.confidence >= 0.30:
            foot_vis_n += 1

# Single-person vs Multi-person + Resolution scaling (640p / 960p / 1280p)
scaling_bench = {}
for label, target_w, n_box in [
    ("single_person_640w", 640, 1),
    ("multi_person_640w", 640, len(bus_boxes)),
    ("multi_person_960w", 960, len(bus_boxes)),
    ("multi_person_1280w", 1280, len(bus_boxes)),
]:
    scale = target_w / bus_bgr.shape[1]
    im_s = cv2.resize(bus_bgr, (target_w, int(round(bus_bgr.shape[0] * scale))))
    from heightvision_core.schemas import BBox
    boxes_s = [BBox(b.x1 * scale, b.y1 * scale, b.x2 * scale, b.y2 * scale, b.confidence) for b in bus_boxes[:n_box]]
    _ = rtm_cuda.estimate(im_s, boxes_s)
    torch.cuda.synchronize()
    sl = []
    for _ in range(8):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = rtm_cuda.estimate(im_s, boxes_s)
        torch.cuda.synchronize()
        sl.append((time.perf_counter() - t0) * 1000.0)
    scaling_bench[label] = {
        "resolution": [im_s.shape[1], im_s.shape[0]],
        "num_persons": len(boxes_s),
        "mean_ms": round(float(np.mean(sl)), 2),
        "p50_ms": round(float(np.percentile(sl, 50)), 2),
        "p95_ms": round(float(np.percentile(sl, 95)), 2),
    }

rtmpose_bench_summary = {
    "direct_bbox_pose_model_used": True,
    "num_boxes": len(bus_boxes),
    "cpu_active_providers": cpu_provs,
    "cuda_active_providers": cuda_provs,
    "cuda_ep_verified_active": ("CUDAExecutionProvider" in cuda_provs),
    "cpu_mean_ms": round(float(np.mean(cpu_lats)), 2),
    "cpu_p95_ms": round(float(np.percentile(cpu_lats, 95)), 2),
    "cuda_mean_ms": round(float(np.mean(cuda_lats)), 2),
    "cuda_p50_ms": round(float(np.percentile(cuda_lats, 50)), 2),
    "cuda_p95_ms": round(float(np.percentile(cuda_lats, 95)), 2),
    "speedup_x": round(float(np.mean(cpu_lats) / max(1e-6, np.mean(cuda_lats))), 2),
    "cuda_vram_delta_mb": round(max(0.0, vram_after_cuda - vram_before_cuda), 2),
    "cpu_vs_cuda_mean_l2_px": round(float(np.mean(diffs_all)), 5) if diffs_all else None,
    "cpu_vs_cuda_max_l2_px": round(float(max(diffs_all)), 5) if diffs_all else None,
    "wholebody_foot_visibility_rate": round(foot_vis_n / max(1, foot_tot_n), 4),
    "wholebody_foot_max_l2_px": round(float(max(diffs_foot)), 5) if diffs_foot else None,
    "resolution_and_multiperson_scaling": scaling_bench,
}
print("=== Phase 03 RTMPose Direct-BBox CUDA Benchmark ===")
print(json.dumps(rtmpose_bench_summary, indent=2, ensure_ascii=False))
(OUT_DIR / "phase03_rtmpose_fusion_benchmark.json").write_text(
    json.dumps(rtmpose_bench_summary, indent=2, ensure_ascii=False), encoding="utf-8"
)
'''


NB12_CELL_4_SYNTH_AND_MODE_A = r'''#@title Step 4: Phase 03 Full Synthetic 3D + RTMPose Fusion + Mode A ArUco/Tilted/Multi-View Revalidation
import json, math, time
import cv2
import numpy as np
import torch

from heightvision_core.dataset.manager import HeightDatasetRecord
from heightvision_core.dataset.sample_selector import PersonSampleSelector
from heightvision_core.detection.detector import PersonDetector, compute_iou
from heightvision_core.evaluation.evaluator import (
    ConformalIntervalCalibrator,
    EvaluationSample,
    HeightEvaluationEngine,
    compute_detection_map,
    evaluate_rejection_safety,
    evaluate_wholebody_landmark_localization,
)
from heightvision_core.geometry.real_world_geometry import RealWorldGeometryEngine
from heightvision_core.head_foot.localizer import HeadFootLocalizationEngine
from heightvision_core.measurement.height_engine import measure_multiview_triangulation
from heightvision_core.pipeline import HeightVisionPipeline
from heightvision_core.pose.pose_estimator import PoseEstimator
from heightvision_core.reference.reference_detector import ReferenceCalibrationEngine
from heightvision_core.schemas import BBox
from heightvision_core.segmentation.segmenter import PersonSegmenter
from scripts.stress_test_builder import build_phase02_1_revalidation_suite

# 1. Attribute-based candidate inspection (identical scenes to Phase 02.1 & 02.2 — ZERO dropped samples!)
det_sel = PersonDetector("yolo11m", device="cuda", allow_fallback=False)
seg_sel = PersonSegmenter("yolo11m_seg", device="cuda", allow_fallback=False)
pose_sel = PoseEstimator("vitpose_base", device="cuda", allow_fallback=False)
hf_sel = HeadFootLocalizationEngine()
selector = PersonSampleSelector(border_margin_px=8, min_height_px=220.0, min_mask_area_px=6000, min_completeness=0.85, min_kp_visibility=0.70)

all_candidates = []
for src_fname in ("real_bus_multiperson.jpg", "real_zidane_sport.jpg"):
    src_path = REAL_DIR / src_fname
    src_img = cv2.imread(str(src_path))
    d_b = det_sel.detect(src_img)
    s_b = seg_sel.segment(src_img, d_b.boxes)
    p_b = pose_sel.estimate(src_img, d_b.boxes, s_b.masks)
    hfs = [hf_sel.localize(src_img, b, po, sr, m) for b, po, sr, m in zip(d_b.boxes, p_b.poses, s_b.results, s_b.masks)]
    all_candidates.extend(selector.inspect_candidates(
        source_image_id=src_path.stem, source_image_path=str(src_path), image_bgr=src_img,
        boxes=d_b.boxes, masks=s_b.masks, segs=s_b.results, poses=p_b.poses, head_feet=hfs,
    ))

complete_cands = selector.select_complete_standing(all_candidates)
edge_cands = selector.select_by_group(all_candidates, "B_edge_cropped")
non_standing_cands = [c for c in all_candidates if c.standing_posture in ("sitting", "crouching", "leaning_bending", "tiptoe")]
if not non_standing_cands:
    non_standing_cands = selector.select_by_group(all_candidates, "E_non_standing")

mgr, _ = build_phase02_1_revalidation_suite(
    complete_candidates=complete_cands,
    edge_cropped_candidates=edge_cands,
    non_standing_candidates=non_standing_cands,
    output_dir=REVAL_DIR,
)
mgr.validate_no_person_leakage()
del det_sel, seg_sel, pose_sel
torch.cuda.empty_cache()

# 2. Initialize Phase 03 Full Pipeline: ViTPose-base + RTMPose-m WholeBody CUDA EP via PrecisionLandmarkFusionEngine!
pipe = HeightVisionPipeline(
    detector_model="yolo11m",
    secondary_detector="rtdetr_l",
    detection_fusion_method="wbf",
    segmenter_model="yolo11n_seg",
    use_two_stage_segmentation=True,
    sam2_refiner_model="sam2_t",
    pose_model="vitpose_base",
    secondary_pose_model="rtmpose_m",
    use_smart_pose_router=False,
    depth_model="depth_anything_v2_small",
    device="cuda",
    mode_b_estimator=bodym_mode_b_estimator,
    runtime_mode="colab_cloud_gpu",
)
# Re-use already verified CUDA RTMPose session if loaded cleanly
print("Pipeline secondary pose provider:", pipe.secondary_pose_estimator.execution_provider if pipe.secondary_pose_estimator else "None")

def _build_user_ref(rec: HeightDatasetRecord, meta: dict):
    if not (rec.reference_object and rec.reference_corners_xy and rec.reference_size):
        return None
    is_g = meta.get("reference_is_grounded_true")
    ref_bot_h = meta.get("reference_bottom_height_cm_provided")
    return {
        "object_type": rec.reference_object,
        "corners_xy": rec.reference_corners_xy,
        "known_height_cm": rec.reference_size["height_cm"],
        "known_width_cm": rec.reference_size["width_cm"],
        "is_grounded_on_floor": bool(is_g) if is_g is not None else None,
        "reference_bottom_height_cm": ref_bot_h,
        "placement_type": "floor_standing" if is_g else "suspended",
    }

# 3. Fit ConformalIntervalCalibrator STRICTLY on independent VAL split
val_res, val_sig = [], []
for r in mgr.get_split("val", require_height_label=True):
    im = cv2.imread(r.image_path)
    meta = json.loads(r.notes)
    out = pipe.analyze(im, image_id=r.image_id, user_reference=_build_user_ref(r, meta), camera_intrinsics=r.camera_intrinsics)
    p = out.persons[0] if out.persons else None
    if p and p.estimated_height_cm is not None and p.measurement_mode == "reference_calibrated":
        val_res.append(abs(p.estimated_height_cm - r.actual_height_cm))
        val_sig.append(float((p.fusion_trace or {}).get("fused_uncertainty_cm") or 2.0))

calibrator = ConformalIntervalCalibrator(target_coverage=0.95)
cal_info = calibrator.fit(val_res, val_sig, split_name="val")
pipe.height_engine.conformal_calibrator = calibrator
print("Conformal Calibrator (VAL only):", json.dumps(cal_info))

# 4. Evaluate strictly held-out TEST split (n=23 synthetic 3D scenes)
by_img = {}
for r in mgr.records:
    if r.split == "test":
        by_img.setdefault(r.image_id, []).append(r)

warmup_im = cv2.imread(str(REVAL_DIR / "t01_frontal_standing_ruler.jpg"))
for _ in range(2):
    _ = pipe.analyze(warmup_im, image_id="warmup")
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

synth_eval_samples, occ_eval_samples = [], []
gt_boxes_all, pred_boxes_all = [], []
landmark_records, rejection_records = [], []
synth_latencies, phase03_scene_audits = [], []

MUST_REJECT_IDS = {
    "t05_near_distance_ruler",
    "t08_true_head_cropped_y0",
    "t09_true_feet_cropped_bottom",
    "t17_floating_feet_intact_head",
    "t_groupE_non_standing_posture",
}

def _match_iou(recs_l, persons_l, boxes_l):
    matched = [None] * len(recs_l)
    used = set()
    for ri, r in enumerate(recs_l):
        meta = json.loads(r.notes) if (r.notes and r.notes.startswith("{")) else {}
        if "gt_bbox_xyxy" not in meta:
            continue
        gb = meta["gt_bbox_xyxy"]
        gbox = BBox(gb[0], gb[1], gb[2], gb[3], 1.0)
        best_iou, best_pi = 0.25, -1
        for pi, pb in enumerate(boxes_l):
            if pi in used:
                continue
            iou = compute_iou(pb, gbox)
            if iou > best_iou:
                best_iou, best_pi = iou, pi
        if 0 <= best_pi < len(persons_l):
            matched[ri] = persons_l[best_pi]
            used.add(best_pi)
    return matched

for img_id, recs in by_img.items():
    im = cv2.imread(recs[0].image_path)
    meta0 = json.loads(recs[0].notes)
    uref = _build_user_ref(recs[0], meta0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    art = pipe.analyze_with_artifacts(
        im, image_id=img_id, user_reference=uref, camera_intrinsics=recs[0].camera_intrinsics,
        enable_auto_reference=(recs[0].reference_object is not None),
        checkerboard_square_size_cm=4.0 if recs[0].reference_object == "checkerboard" else None,
    )
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    synth_latencies.append(ms)

    gts = [BBox(*json.loads(r.notes)["gt_bbox_xyxy"], 1.0) for r in recs]
    gt_boxes_all.append(gts)
    pred_boxes_all.append(art.boxes)

    matched = _match_iou(recs, art.frame_result.persons, art.boxes)
    for r, p in zip(recs, matched):
        meta = json.loads(r.notes)
        hf_d = (p.head_foot_detail or {}) if p else {}
        es = EvaluationSample(
            image_id=img_id, person_id=r.person_id,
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
            latency_ms=ms,
            is_calibrated_good_condition=bool(meta.get("is_calibrated_good_condition", False)),
            split="test",
            data_domain="calibrated_3d_pinhole_projection",
            annotation_basis=r.annotation_basis,
            pred_head_xy=tuple(p.head_top) if (p and p.head_top) else None,
            gt_head_xy=tuple(meta["gt_head_top_xy"]) if "gt_head_top_xy" in meta else None,
            pred_foot_xy=tuple(p.foot_bottom) if (p and p.foot_bottom) else None,
            gt_foot_xy=tuple(meta["gt_foot_bottom_xy"]) if "gt_foot_bottom_xy" in meta else None,
            image_height_px=im.shape[0],
            gt_person_height_px=abs(meta["gt_foot_bottom_xy"][1] - meta["gt_head_top_xy"][1]) if "gt_head_top_xy" in meta else None,
            sample_group=str(meta.get("sample_group", "unspecified")),
            reporting_stratum=str(meta.get("reporting_stratum", "unspecified")),
        )
        synth_eval_samples.append(es)
        if img_id in ("t07_partial_occlusion", "t08_true_head_cropped_y0", "t09_true_feet_cropped_bottom", "t17_floating_feet_intact_head", "t_groupB_edge_cropped_person", "t_groupE_non_standing_posture"):
            occ_eval_samples.append(es)

        was_rej = (p is None) or (p.measurement_mode == "rejected") or (p.estimated_height_cm is None)
        rejection_records.append({
            "image_id": img_id,
            "condition": r.measurement_condition,
            "should_reject": img_id in MUST_REJECT_IDS,
            "was_rejected": was_rej,
            "rejection_reason": p.rejection_reason if p else "person_not_detected",
        })
        landmark_records.append({
            "image_id": img_id,
            "pred_head_xy": p.head_top if (p and p.head_top) else None,
            "gt_head_xy": meta.get("gt_head_top_xy"),
            "pred_foot_xy": p.foot_bottom if (p and p.foot_bottom) else None,
            "gt_foot_xy": meta.get("gt_foot_bottom_xy"),
            "gt_occluded": (r.occlusion_level in ("moderate", "heavy") or img_id in ("t08_true_head_cropped_y0", "t09_true_feet_cropped_bottom")),
            "pred_occluded": bool(hf_d.get("head_occluded") or (not hf_d.get("ground_contact_verifiable", True)) or was_rej),
        })
        phase03_scene_audits.append({
            "image_id": img_id,
            "person_id": r.person_id,
            "actual_cm": r.actual_height_cm,
            "pred_cm": p.estimated_height_cm if p else None,
            "mode": p.measurement_mode if p else "rejected",
            "rej": p.rejection_reason if p else "person_not_detected",
            "foot_state": hf_d.get("foot_state"),
            "shoe_type": hf_d.get("shoe_type"),
            "head_pose": hf_d.get("head_pose_class"),
            "hair_cat": hf_d.get("hair_category"),
            "fusion_consistency": ((hf_d.get("landmark_fusion_trace") or {}).get("consistency_score")),
            "geom_cal_method": ((p.geometry_audit or {}).get("calibration_method")) if p else None,
        })

synth_peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

# 5. Mode A Real-World Geometry Checks (Live ArUco Generation+Detection + Tilted Ref + Multi-View DLT Domain 4)
aruco_check = {"available": hasattr(cv2, "aruco")}
if hasattr(cv2, "aruco"):
    ar_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_img = cv2.aruco.generateImageMarker(ar_dict, 7, 180)
    canvas = np.full((600, 800, 3), 235, dtype=np.uint8)
    canvas[200:380, 310:490] = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
    ref_det = ReferenceCalibrationEngine()
    ar_found = ref_det._detect_aruco(canvas, aruco_size_cm=20.0)
    K_ar = np.array([[900.0, 0.0, 400.0], [0.0, 900.0, 300.0], [0.0, 0.0, 1.0]])
    if ar_found:
        ref_det.enrich_with_pnp(ar_found[0], K_ar, intrinsics_verified=True)
        aruco_check.update({
            "detected_count": len(ar_found),
            "pixel_height": round(ar_found[0].pixel_height, 2),
            "pnp_distance_m": ar_found[0].pnp_distance_m,
            "pnp_reproj_px": ar_found[0].pnp_reprojection_error_px,
            "pose_valid": ar_found[0].reference_pose_valid,
            "is_grounded_on_floor": ar_found[0].is_grounded_on_floor,
        })

# Multi-view 3D DLT Domain 4 test across 3 synthetic calibrated views (heights: 162.5, 174.0, 185.2 cm)
mv_eval_samples = []
K_mv = np.array([[1050.0, 0.0, 640.0], [0.0, 1050.0, 480.0], [0.0, 0.0, 1.0]])
for idx_mv, h_true_cm in enumerate((162.5, 174.0, 185.2)):
    X_f, X_h = np.array([0.0, 0.0, 4.0]), np.array([0.0, h_true_cm / 100.0, 4.0])
    views = []
    for cam_pos, yaw in [(np.array([-1.4, 1.45, 0.0]), -19.0), (np.array([1.4, 1.45, 0.0]), 19.0)]:
        rad = math.radians(yaw)
        R = np.diag([1.0, -1.0, 1.0]) @ np.array([[math.cos(rad), 0, math.sin(rad)], [0, 1, 0], [-math.sin(rad), 0, math.cos(rad)]])
        t = (-R @ cam_pos).reshape(3, 1)
        P = K_mv @ np.hstack([R, t])
        ph, pf = P @ np.append(X_h, 1.0), P @ np.append(X_f, 1.0)
        # Add realistic ±1.2 px 2D localization noise
        rng = np.random.default_rng(100 + idx_mv)
        views.append({
            "K": K_mv, "R": R, "t": t,
            "head_top_xy": ((ph[:2] / ph[2]) + rng.normal(0, 1.2, 2)).tolist(),
            "foot_bottom_xy": ((pf[:2] / pf[2]) + rng.normal(0, 1.2, 2)).tolist(),
        })
    mv_res = measure_multiview_triangulation(views, person_id=f"mv_p{idx_mv+1}")
    mv_eval_samples.append(EvaluationSample(
        image_id=f"mv_rig_{idx_mv+1}", person_id=f"mv_p{idx_mv+1}",
        predicted_height_cm=mv_res.estimated_height_cm, actual_height_cm=h_true_cm,
        prediction_interval_cm=mv_res.prediction_interval_cm, measurement_mode="multiview_geometry",
        data_domain="multiview_3d", split="test",
    ))

print("ArUco live Mode A check:", json.dumps(aruco_check))
print("t17 audit:", [a for a in phase03_scene_audits if a["image_id"] == "t17_floating_feet_intact_head"])
print("t16 audit:", [a for a in phase03_scene_audits if a["image_id"] == "t16_diff_depth_grounded_ruler"])
'''


NB12_CELL_5_REAL_PHOTO_MODE_B = r'''#@title Step 5: Independent Real-Photo Mode B Evaluation (UniqueData 21 Subjects — Default vs BodyM-Train Allometry) & 5-Domain Report
import csv, json, time
from pathlib import Path
import cv2
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download

from heightvision_core.dataset.real_photo_catalog import parse_height_to_cm
from heightvision_core.evaluation.evaluator import (
    EvaluationSample,
    HeightEvaluationEngine,
    compute_detection_map,
    evaluate_five_domain_suite,
    evaluate_rejection_safety,
    evaluate_wholebody_landmark_localization,
)

REAL_HF_DIR = DATA_DIR / "hf_uniquedata_body_measurements"
REAL_HF_DIR.mkdir(parents=True, exist_ok=True)
MAX_REAL_SUBJECTS = 25

def _extract_h(d):
    if not isinstance(d, dict):
        return None
    for k, v in d.items():
        if str(k).lower().strip() in ("height", "height_cm", "stature", "stature_cm", "body_height"):
            h = parse_height_to_cm(v)
            if h is not None:
                return h
        elif isinstance(v, dict):
            h = _extract_h(v)
            if h is not None:
                return h
    return None

real_mode_b_bodym_samples = []
real_mode_b_default_samples = []
real_mode_b_per_sample = []
real_photo_status = {"dataset": "UniqueData/body-measurements-dataset", "subjects_evaluated": 0, "error": None}

try:
    api = HfApi()
    repo_files = api.list_repo_files(repo_id="UniqueData/body-measurements-dataset", repo_type="dataset")
    imgs = [f for f in repo_files if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    jsons = [f for f in repo_files if f.lower().endswith(".json")]
    csvs = [f for f in repo_files if f.lower().endswith(".csv")]

    repo_set = set(repo_files)
    repo_lower = {f.lower(): f for f in repo_files}
    def _res_p(val):
        if not val or not isinstance(val, str):
            return None
        s = val.strip().lstrip("./").replace("\\", "/")
        if s in repo_set:
            return s
        if s.lower() in repo_lower:
            return repo_lower[s.lower()]
        for rf in repo_files:
            if rf.endswith("/" + s) or rf.lower().endswith("/" + s.lower()):
                return rf
        return None

    paired = []
    for cpath in csvs:
        local_csv = hf_hub_download("UniqueData/body-measurements-dataset", cpath, repo_type="dataset", local_dir=str(REAL_HF_DIR))
        with open(local_csv, "r", encoding="utf-8", errors="ignore") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                if len(paired) >= MAX_REAL_SUBJECTS:
                    break
                front_p, json_p, h_cm = None, None, _extract_h(row)
                for k, v in row.items():
                    kl, vs = (k or "").lower(), str(v or "").strip()
                    if not vs:
                        continue
                    if "front" in kl and "proof" not in kl and "selfie" not in kl:
                        cand = _res_p(vs)
                        if cand and cand.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                            front_p = cand
                    elif ("json" in kl or vs.lower().endswith(".json")) and json_p is None:
                        cand = _res_p(vs)
                        if cand and cand.lower().endswith(".json"):
                            json_p = cand
                if front_p and h_cm is None and json_p:
                    lp = hf_hub_download("UniqueData/body-measurements-dataset", json_p, repo_type="dataset", local_dir=str(REAL_HF_DIR))
                    h_cm = _extract_h(json.loads(Path(lp).read_text(encoding="utf-8", errors="ignore")))
                if front_p and h_cm is not None:
                    paired.append((f"ud_{Path(front_p).parent.name}_{idx:03d}", front_p, h_cm))

    if not paired and jsons:
        front_imgs = [f for f in imgs if ("front" in f.lower()) and ("proof" not in f.lower()) and ("selfie" not in f.lower())]
        if not front_imgs:
            front_imgs = [f for f in imgs if ("proof" not in f.lower()) and ("selfie" not in f.lower())]
        by_dir = {}
        for f in front_imgs:
            by_dir.setdefault(str(Path(f).parent), []).append(f)
        for jidx, jp in enumerate(jsons):
            if len(paired) >= MAX_REAL_SUBJECTS:
                break
            cands = by_dir.get(str(Path(jp).parent), []) or [f for f in front_imgs if Path(jp).stem.lower() in f.lower()]
            if not cands:
                continue
            lp = hf_hub_download("UniqueData/body-measurements-dataset", jp, repo_type="dataset", local_dir=str(REAL_HF_DIR))
            h_cm = _extract_h(json.loads(Path(lp).read_text(encoding="utf-8", errors="ignore")))
            if h_cm is not None:
                paired.append((f"ud_{Path(jp).stem}_{jidx:03d}", cands[0], h_cm))

    seen = set()
    for pid, fref, h_cm in paired:
        if pid in seen:
            continue
        seen.add(pid)
        img_lp = Path(hf_hub_download("UniqueData/body-measurements-dataset", fref, repo_type="dataset", local_dir=str(REAL_HF_DIR)))
        im_r = cv2.imread(str(img_lp))
        if im_r is None:
            continue
        img_id = f"real_ud_{len(real_mode_b_bodym_samples)+1:02d}"
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        # Run pipeline with BodyM-train calibrated Mode B + RTMPose+ViTPose fusion
        pipe.height_engine.mode_b_estimator = bodym_mode_b_estimator
        art_r = pipe.analyze_with_artifacts(im_r, image_id=img_id, enable_auto_reference=False)
        torch.cuda.synchronize()
        lat_r = (time.perf_counter() - t0) * 1000.0

        p_r = None
        if art_r.frame_result.persons and art_r.boxes:
            bi = int(np.argmax([b.area for b in art_r.boxes]))
            p_r = art_r.frame_result.persons[bi]
            # Also evaluate Default Adult Allometry on the EXACT same pose/head_foot (zero double GPU pass!)
            def_b = default_mode_b_estimator.estimate(
                art_r.poses[bi], art_r.head_feet[bi], art_r.head_feet[bi].pixel_height_crown_to_sole,
                box=art_r.boxes[bi], seg=art_r.segs[bi] if bi < len(art_r.segs) else None,
                geometry=art_r.geometry, depth=art_r.depth_analyses[bi] if bi < len(art_r.depth_analyses) else None,
            )
            def_h = None if (p_r.measurement_mode == "rejected") else def_b.estimated_height_cm
            def_iv = None if (p_r.measurement_mode == "rejected") else def_b.prediction_interval_cm
        else:
            def_h, def_iv = None, None

        hf_d = (p_r.head_foot_detail or {}) if p_r else {}
        mb_meta = (p_r.mode_b_metadata or {}) if p_r else {}
        es_bodym = EvaluationSample(
            image_id=img_id, person_id=pid,
            predicted_height_cm=p_r.estimated_height_cm if p_r else None,
            actual_height_cm=float(h_cm),
            prediction_interval_cm=p_r.prediction_interval_cm if p_r else None,
            measurement_mode=p_r.measurement_mode if p_r else "rejected",
            measurement_condition="real_photo_mode_b_front_standing",
            quality_grade=(p_r.measurement_quality or {}).get("grade", "REJECTED") if p_r else "REJECTED",
            confidence_score=p_r.confidence if p_r else 0.0,
            rejection_reason=p_r.rejection_reason if p_r else "person_not_detected",
            latency_ms=lat_r, split="test", data_domain="real_photo",
            sample_group="real_photo_mode_b", reporting_stratum="F_real_photo_domain",
        )
        es_def = EvaluationSample(
            image_id=img_id, person_id=pid,
            predicted_height_cm=def_h, actual_height_cm=float(h_cm),
            prediction_interval_cm=def_iv,
            measurement_mode=p_r.measurement_mode if p_r else "rejected",
            measurement_condition="real_photo_mode_b_default_allometry",
            rejection_reason=p_r.rejection_reason if p_r else "person_not_detected",
            split="test", data_domain="real_photo",
        )
        real_mode_b_bodym_samples.append(es_bodym)
        real_mode_b_default_samples.append(es_def)
        real_mode_b_per_sample.append({
            "image_id": img_id, "person_id": pid, "actual_height_cm": float(h_cm),
            "pred_bodym_mode_b_cm": p_r.estimated_height_cm if p_r else None,
            "pred_default_mode_b_cm": def_h,
            "interval_bodym_cm": p_r.prediction_interval_cm if p_r else None,
            "measurement_mode": p_r.measurement_mode if p_r else "rejected",
            "confidence_grade": mb_meta.get("confidence_grade"),
            "suitable_for_actual_measurement": mb_meta.get("suitable_for_actual_measurement"),
            "perspective_risk_level": mb_meta.get("perspective_risk_level"),
            "foot_state": hf_d.get("foot_state"),
            "shoe_type": hf_d.get("shoe_type"),
            "head_pose_class": hf_d.get("head_pose_class"),
            "hair_category": hf_d.get("hair_category"),
            "rejection_reason": p_r.rejection_reason if p_r else "person_not_detected",
            "latency_ms": round(lat_r, 2),
        })
    real_photo_status["subjects_evaluated"] = len(real_mode_b_bodym_samples)
except Exception as exc:
    real_photo_status["error"] = f"{type(exc).__name__}: {exc}"
    print("[Real Photo Mode B] error:", exc)

# 6. Compute strict 5-domain isolated report, landmark metrics, rejection safety & export single-source JSON/CSVs!
ev = HeightEvaluationEngine()
det_eval = compute_detection_map(pred_boxes_all, gt_boxes_all)
synth_summary = ev.evaluate(synth_eval_samples, detection_eval=det_eval)
real_bodym_stats = ev._compute_regression_stats(real_mode_b_bodym_samples)
real_default_stats = ev._compute_regression_stats(real_mode_b_default_samples)
five_domain = evaluate_five_domain_suite(
    synthetic_3d=synth_eval_samples,
    real_photo_mode_a=None,  # Explicitly None — no open calibrated real RGB Mode A dataset without registration!
    real_photo_mode_b=real_mode_b_bodym_samples,
    multiview_3d=mv_eval_samples,
    complex_pose_occlusion=occ_eval_samples,
)
lm_metrics = evaluate_wholebody_landmark_localization(landmark_records, image_resolution=(1280, 960))
rej_safety = evaluate_rejection_safety(rejection_records)
interval_audit_synth = calibrator.audit_interval_performance(synth_eval_samples, anomalous_width_threshold_cm=30.0)

final_payload = {
    "phase": "03",
    "hardware": HW,
    "acceleration": ACCEL,
    "scheduler_t4_plan": t4_plan.to_dict(),
    "wholebody_schema_check": wb_check,
    "pytest_summary": pytest_ret.stdout.splitlines()[-3:],
    "bodym_analysis": bodym_results,
    "rtmpose_cuda_benchmark": rtmpose_bench_summary,
    "aruco_mode_a_check": aruco_check,
    "conformal_calibrator": {**cal_info, "synth_interval_audit": interval_audit_synth},
    "pipeline_timing_synth_ms": {
        "mean_ms": round(float(np.mean(synth_latencies)), 2),
        "p50_ms": round(float(np.percentile(synth_latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(synth_latencies, 95)), 2),
        "peak_vram_mb": synth_peak_vram_mb,
    },
    "synthetic_3d_summary": synth_summary,
    "real_photo_mode_b_status": real_photo_status,
    "real_photo_mode_b_bodym_metrics": real_bodym_stats,
    "real_photo_mode_b_default_metrics": real_default_stats,
    "real_photo_mode_b_per_sample": real_mode_b_per_sample,
    "five_domain_isolated_report": five_domain,
    "landmark_localization_metrics": lm_metrics,
    "rejection_safety_metrics": rej_safety,
    "synthetic_3d_per_sample": [s.to_flat_dict() for s in synth_eval_samples],
    "synthetic_3d_scene_audits": phase03_scene_audits,
}
(OUT_DIR / "PHASE03_FINAL_RESULTS.json").write_text(json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8")

print("=== PHASE03_FINAL_RESULTS_BEGIN ===")
print(json.dumps(final_payload, ensure_ascii=False))
print("=== PHASE03_FINAL_RESULTS_END ===")
'''


# ==============================================================================
# Modular Standalone Phase 03 Notebooks (01 through 11)
# ==============================================================================
MODULAR_SPECS: List[Dict[str, str]] = [
    {
        "filename": "01_environment_setup.ipynb",
        "title": "01 — Environment Setup, CUDA/ORT Probing & Reproducibility",
        "desc": "检测 GPU 型号、显存、PyTorch CUDA、FP16/BF16、ONNX Runtime CUDA EP、TensorRT 与 52 项自动化测试。",
        "code": r'''import json, subprocess, sys
from heightvision_core.gpu.scheduler import UnifiedInferenceScheduler
print("Hardware:", json.dumps(HW, indent=2))
print("VRAM:", json.dumps(VRAM, indent=2))
print("Acceleration:", json.dumps(ACCEL, indent=2))
plan = UnifiedInferenceScheduler(mode="AUTO").select_profile(quality_tier="high")
print("Auto Plan:", json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
subprocess.check_call([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "heightvision_core/tests/"])
''',
    },
    {
        "filename": "02_dataset_audit.ipynb",
        "title": "02 — 14-Dataset Compliance, Licensing & Leakage Audit",
        "desc": "导出 RICH / EgoBody / Human3.6M / MPI-INF-3DHP / BodyM / UniqueData 完整合规审计并验证人物+视频防泄露。",
        "code": r'''import json
from heightvision_core.dataset.real_photo_dataset import (
    RealPhotoDatasetRecord, export_phase03_dataset_audit_json,
    get_phase03_dataset_audit_summary, validate_real_photo_dataset_integrity,
)
export_phase03_dataset_audit_json(OUT_DIR / "phase03_dataset_audit.json")
print(json.dumps(get_phase03_dataset_audit_summary(), ensure_ascii=False, indent=2)[:2400])
sample_recs = [
    RealPhotoDatasetRecord("img1", "p1", "real_photo_mode_b", "test", "uniquedata", "CC-BY-NC-ND", actual_height_cm=168.0),
    RealPhotoDatasetRecord("img2", "p2", "real_photo_unlabeled", "test", "coco", "CC-BY-4.0", actual_height_cm=None),
]
print("Integrity check:", validate_real_photo_dataset_integrity(sample_recs))
''',
    },
    {
        "filename": "03_real_photo_dataset_ingestion.ipynb",
        "title": "03 — Real-Photo Five-Stratum Dataset Ingestion (UniqueData HF)",
        "desc": "合法拉取公开 UniqueData 真人全身照并按五层数据架构校验零泄露与隔离策略（不二次分发图像）。",
        "code": r'''from huggingface_hub import HfApi
from heightvision_core.dataset.real_photo_dataset import REAL_PHOTO_STRATA
api = HfApi()
files = api.list_repo_files("UniqueData/body-measurements-dataset", repo_type="dataset")
print("Five Real-Photo Strata:", REAL_PHOTO_STRATA)
print(f"UniqueData HF files accessible: {len(files)} (sample: {files[:8]})")
''',
    },
    {
        "filename": "04_rtmpose_cuda_integration.ipynb",
        "title": "04 — RTMPose-m WholeBody 133 CUDA EP Integration & Parity",
        "desc": "验证 COCO-WholeBody-133 关键点索引映射、上游检测框直传、CPU vs CUDA EP 数值一致与加速比。",
        "code": r'''import json, urllib.request
import cv2
from ultralytics.utils import ASSETS
from heightvision_core.detection.detector import PersonDetector
from heightvision_core.pose.pose_estimator import PoseEstimator, inspect_rtmlib_active_providers, validate_wholebody_index_mapping
print("Schema check:", json.dumps(validate_wholebody_index_mapping(133), indent=2))
im = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
boxes = PersonDetector("yolo11m", device="cuda").detect(im).boxes
rtm = PoseEstimator("rtmpose_m", device="cuda", allow_fallback=False)
print("Active ONNX session providers:", inspect_rtmlib_active_providers(rtm._model))
res = rtm.estimate(im, boxes)
print(f"Estimated {len(res.poses)} poses in {res.latency_ms:.2f}ms; person0 keypoints={len(res.poses[0].keypoints)}")
''',
    },
    {
        "filename": "05_head_foot_localization.ipynb",
        "title": "05 — HeadTopLocalizationEngine, FootLocalizationEngine & PrecisionLandmarkFusion",
        "desc": "在真实人物上测试 RTMPose+ViTPose 关键点融合、足底状态（9类）/鞋型、头姿/发型与遮挡识别。",
        "code": r'''import json
import cv2
from ultralytics.utils import ASSETS
from heightvision_core.pipeline import HeightVisionPipeline
im = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
pipe = HeightVisionPipeline(pose_model="vitpose_base", secondary_pose_model="rtmpose_m", device="cuda")
art = pipe.analyze_with_artifacts(im, image_id="bus_landmark_fusion", enable_auto_reference=False)
for i, hf in enumerate(art.head_feet):
    print(f"Person {i+1}: foot_state={hf.foot_state} shoe={hf.shoe_type} head_pose={hf.head_pose_class} hair={hf.hair_category} fusion_consistency={(hf.landmark_fusion_trace or {}).get('consistency_score')}")
''',
    },
    {
        "filename": "06_real_world_geometry.ipynb",
        "title": "06 — RealWorldGeometryEngine (ArUco, Checkerboard, Undistortion, solvePnP/IPPE & Tilt Guards)",
        "desc": "验证 ArUco 检测、solvePnP/IPPE 6-DoF 位姿、参照物倾角退化、共面单应性护栏与 8 项几何审计输出。",
        "code": r'''import json, cv2, numpy as np
from heightvision_core.geometry.real_world_geometry import RealWorldGeometryEngine
from heightvision_core.reference.reference_detector import ReferenceCalibrationEngine
from heightvision_core.schemas import CameraGeometryResult, DepthAnalysisResult
ar_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
canvas = np.full((600, 800, 3), 235, dtype=np.uint8)
canvas[200:380, 310:490] = cv2.cvtColor(cv2.aruco.generateImageMarker(ar_dict, 3, 180), cv2.COLOR_GRAY2BGR)
ref_eng = ReferenceCalibrationEngine()
refs = ref_eng._detect_aruco(canvas, aruco_size_cm=20.0)
K = np.array([[900.0, 0.0, 400.0], [0.0, 900.0, 300.0], [0.0, 0.0, 1.0]])
ref_eng.enrich_with_pnp(refs[0], K, intrinsics_verified=True)
geom = CameraGeometryResult(image_width=800, image_height=600, has_real_intrinsics=True, focal_length_px=900.0)
audit = RealWorldGeometryEngine().evaluate_geometry_audit(geom, refs[0], DepthAnalysisResult(same_depth_plane=True))
print(json.dumps(audit.to_dict(), ensure_ascii=False, indent=2))
''',
    },
    {
        "filename": "07_mode_a_measurement.ipynb",
        "title": "07 — Mode A Calibrated Measurement & Mode C Multi-View 3D Triangulation",
        "desc": "验证标尺/门框 Criminisi 地平面标定、t17 悬空脚三向物理拒识及双视角 DLT 3D 三角测量。",
        "code": r'''import json, math, numpy as np
from heightvision_core.measurement.height_engine import measure_multiview_triangulation
K = np.array([[1050.0, 0.0, 640.0], [0.0, 1050.0, 480.0], [0.0, 0.0, 1.0]])
Xf, Xh = np.array([0.0, 0.0, 4.0]), np.array([0.0, 1.765, 4.0])
views = []
for pos, yaw in [(np.array([-1.3, 1.4, 0.0]), -18.0), (np.array([1.3, 1.4, 0.0]), 18.0)]:
    r = math.radians(yaw)
    R = np.diag([1.0, -1.0, 1.0]) @ np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]])
    t = (-R @ pos).reshape(3, 1)
    P = K @ np.hstack([R, t])
    ph, pf = P @ np.append(Xh, 1.0), P @ np.append(Xf, 1.0)
    views.append({"K": K, "R": R, "t": t, "head_top_xy": (ph[:2]/ph[2]).tolist(), "foot_bottom_xy": (pf[:2]/pf[2]).tolist()})
print(json.dumps(measure_multiview_triangulation(views).to_phase02_dict(), ensure_ascii=False, indent=2))
''',
    },
    {
        "filename": "08_bodym_research.ipynb",
        "title": "08 — Amazon BodyM (CC BY-NC 4.0) Public S3 Allometry Analysis",
        "desc": "实时从 AWS Open Data 读取 BodyM train/testA/testB 体测 CSV，验证异速生长比例与单目不可约误差下界。",
        "code": r'''import json
from heightvision_core.dataset.real_photo_dataset import fetch_and_analyze_bodym_split
for sp in ("train", "testA", "testB"):
    st = fetch_and_analyze_bodym_split(sp)
    print(f"=== BodyM {sp} ===")
    print(json.dumps(st, ensure_ascii=False, indent=2))
''',
    },
    {
        "filename": "09_mode_b_estimation.ipynb",
        "title": "09 — Debiased AllometricModeBEstimator (LOW_CONFIDENCE_ESTIMATE Contract)",
        "desc": "对比旧版 Phase 02.2 与 Phase 03 BodyM 异速生长收缩模型在真人照片上的 Mode B 输出规范。",
        "code": r'''import json, cv2
from ultralytics.utils import ASSETS
from heightvision_core.dataset.real_photo_dataset import fetch_and_analyze_bodym_split
from heightvision_core.measurement.mode_b_estimator import AllometricModeBEstimator
from heightvision_core.pipeline import HeightVisionPipeline
bodym_train = fetch_and_analyze_bodym_split("train")
est_b = AllometricModeBEstimator.from_bodym_train_stats(bodym_train)
pipe = HeightVisionPipeline(pose_model="vitpose_base", mode_b_estimator=est_b, device="cuda")
im = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
res = pipe.analyze(im, image_id="mode_b_demo", enable_auto_reference=False)
for p in res.persons:
    print(p.person_id, p.measurement_mode, p.estimated_height_cm, p.prediction_interval_cm, json.dumps(p.mode_b_metadata, ensure_ascii=False))
''',
    },
    {
        "filename": "10_cross_domain_evaluation.ipynb",
        "title": "10 — Strict Five-Domain Isolated Evaluation & Rejection Safety Audit",
        "desc": "演示五域严格隔离评估（绝不混合计算跨领域总 MAE）及正确拒识率/错误放行率审计。",
        "code": r'''import json
from heightvision_core.evaluation.evaluator import EvaluationSample, evaluate_five_domain_suite, evaluate_rejection_safety
suite = evaluate_five_domain_suite(
    synthetic_3d=[EvaluationSample("s1", "p1", 171.2, 170.0, data_domain="calibrated_3d_pinhole_projection")],
    real_photo_mode_a=None,
    real_photo_mode_b=[EvaluationSample("r1", "u1", 168.5, 165.0, measurement_mode="ai_visual_estimation", data_domain="real_photo")],
)
print(json.dumps(suite, ensure_ascii=False, indent=2))
print("Rejection safety:", json.dumps(evaluate_rejection_safety([{"should_reject": True, "was_rejected": True, "rejection_reason": "floating_feet", "condition": "t17"}]), indent=2))
''',
    },
    {
        "filename": "11_gpu_benchmark.ipynb",
        "title": "11 — UnifiedInferenceScheduler, VRAM Gate & Resolution/Batch GPU Benchmark",
        "desc": "测试 5 种 GPU 调度模式、RTMPose 2.44GB 显存闸门、FP16 探测、LRU 缓存、OOM 自动恢复与分辨率吞吐。",
        "code": r'''import json
from heightvision_core.gpu.scheduler import UnifiedInferenceScheduler, monitor_gpu_vram, probe_acceleration_capabilities
print("Live VRAM:", json.dumps(monitor_gpu_vram(), indent=2))
print("Capabilities:", json.dumps(probe_acceleration_capabilities(), indent=2))
for free_mb in (3800.0, 6200.0, 14000.0):
    sched = UnifiedInferenceScheduler(mode="AUTO")
    p = sched.select_profile(quality_tier="high", free_vram_override_mb=free_mb)
    print(f"Free {free_mb}MB -> target={p.execution_target}, sec_pose={p.secondary_pose_model}, est_vram={p.estimated_vram_mb}MB")
''',
    },
]


def build_all_phase03_notebooks(project_root: Path) -> List[Path]:
    nb_dir = project_root / "notebooks" / "phase03"
    nb_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    for spec in MODULAR_SPECS:
        nb = _wrap_nb([
            _md(f"# HeightVision AI Phase 03 — {spec['title']}\n\n{spec['desc']}"),
            _code(COMMON_SETUP_CELL, form=True),
            _code(spec["code"]),
        ])
        p = nb_dir / spec["filename"]
        p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        created.append(p)

    # Notebook 12: Master Full Pipeline Evaluation
    nb12 = _wrap_nb([
        _md(
            "# HeightVision AI — Phase 03 Full Pipeline Cross-Domain Evaluation\n\n"
            "端到端可复现实验：\n"
            "1. 运行全部 **52 项** Phase 01–03 自动化单元测试与显存调度校验；\n"
            "2. 实时读取公开 **Amazon BodyM (CC BY-NC 4.0)** AWS S3 `train / testA / testB` 体测分布并训练无泄露 Mode B 异速生长收缩模型；\n"
            "3. 实测 **RTMPose-m WholeBody 133 `onnxruntime-gpu` CUDA EP** 直传上游检测框（CPU vs CUDA 精度/加速比、分辨率与多人扩展）；\n"
            "4. 完整复测 **23 例合成 3D 针孔测试集**（零删样本、零改标签）+ Live ArUco + Mode C 多视角 3D；\n"
            "5. 在独立公开 **UniqueData 21 名真人实拍** 上严格评测 Mode B 升级效果并导出五域隔离单源 JSON。"
        ),
        _code(COMMON_SETUP_CELL, form=True),
        _code(NB12_CELL_1_TESTS),
        _code(NB12_CELL_2_BODYM),
        _code(NB12_CELL_3_RTMPOSE_BENCH),
        _code(NB12_CELL_4_SYNTH_AND_MODE_A),
        _code(NB12_CELL_5_REAL_PHOTO_MODE_B),
    ])
    p12 = nb_dir / "12_full_pipeline_evaluation.ipynb"
    p12.write_text(json.dumps(nb12, ensure_ascii=False, indent=1), encoding="utf-8")
    created.append(p12)
    return created


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    paths = build_all_phase03_notebooks(root)
    for p in paths:
        print(f"Built {p.relative_to(root)} ({p.stat().st_size / 1024.0:.1f} KB)")
