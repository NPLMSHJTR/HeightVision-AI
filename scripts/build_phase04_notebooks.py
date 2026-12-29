"""Build lightweight Phase 04 modular Colab Notebooks (zero base64 bloat, git-clone based)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks" / "phase04"
REPO_URL = "https://github.com/NPLMSHJTR/HeightVision-AI.git"
BRANCH = "phase04-ground-truth-reliability"


def _md(text: str) -> Dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in text.splitlines()]}


def _code(src: str) -> Dict[str, Any]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [ln + "\n" for ln in src.splitlines()]}


def _nb(cells: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


SETUP_CELL = f"""import os, subprocess, sys
from pathlib import Path

REPO_DIR = Path("/content/heightvision_ai")
if REPO_DIR.exists():
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "origin"], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "{BRANCH}"], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "reset", "--hard", "origin/{BRANCH}"], check=True)
else:
    subprocess.run(["git", "clone", "-b", "{BRANCH}", "{REPO_URL}", str(REPO_DIR)], check=True)

os.chdir(REPO_DIR)
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

print("Commit:", subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip())
"""


INSTALL_CELL = """import subprocess, sys
pkgs = [
    "ultralytics>=8.3.0",
    "transformers>=4.46.0",
    "timm",
    "rtmlib",
    "onnxruntime-gpu",
    "huggingface_hub",
    "PyYAML",
    "pytest",
]
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
try:
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    print("ORT:", ort.__version__, "Providers:", ort.get_available_providers())
except Exception as e:
    print("ORT check error:", e)
"""


FULL_EVAL_CODE = r"""import csv, gc, json, math, os, subprocess, sys, time, urllib.request
from pathlib import Path
import cv2
import numpy as np
import torch
import ultralytics
from huggingface_hub import HfApi, hf_hub_download

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
WORK_DIR = Path("/content/phase04_work")
DATA_DIR = WORK_DIR / "data"
REAL_DIR = DATA_DIR / "real_sources"
REVAL_DIR = DATA_DIR / "reval_suite"
OUT_DIR = Path("/content/phase04_outputs")
for d in (REAL_DIR, REVAL_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# 1. Run ALL Phase 01-04 unit, geometry, annotation, multiview & reliability tests on Colab T4
p_test = subprocess.run(
    [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "heightvision_core/tests"],
    capture_output=True, text=True
)
print("=== PYTEST ===", p_test.stdout.strip(), p_test.stderr.strip())
assert p_test.returncode == 0, f"Pytest failed: {p_test.stdout}\n{p_test.stderr}"

from heightvision_core.api import HeightVisionDesktopAPI
from heightvision_core.dataset.manager import HeightDatasetRecord
from heightvision_core.dataset.real_photo_catalog import parse_height_to_cm
from heightvision_core.dataset.real_photo_dataset import fetch_and_analyze_bodym_split
from heightvision_core.dataset.sample_selector import PersonSampleSelector
from heightvision_core.detection.detector import PersonDetector, compute_iou
from heightvision_core.evaluation.evaluator import ConformalIntervalCalibrator
from heightvision_core.geometry import CameraViewObservation, MultiViewHeightMeasurementEngine, RealWorldGeometryEngine
from heightvision_core.gpu.engine import probe_hardware
from heightvision_core.gpu.scheduler import monitor_gpu_vram, probe_acceleration_capabilities
from heightvision_core.head_foot.localizer import HeadFootLocalizationEngine
from heightvision_core.measurement import (
    AllometricModeBEstimator,
    ModeBErrorDecomposer,
    compute_legacy_raw_mode_b,
    fuse_mode_b_estimates,
)
from heightvision_core.pipeline import HeightVisionPipeline
from heightvision_core.pose.pose_estimator import PoseEstimator
from heightvision_core.quality import MeasurementReliabilityEngine
from heightvision_core.schemas import BBox, HeadFootLocalization, Keypoint2D, PoseAnalysisResult
from heightvision_core.segmentation.segmenter import PersonSegmenter
from scripts.stress_test_builder import build_phase02_1_revalidation_suite

hw = probe_hardware()
accel = probe_acceleration_capabilities()
print("GPU:", hw.get("gpu_name"), "CUDA:", hw.get("cuda_version"), "ORT CUDA EP:", accel.get("onnxruntime_cuda_ep"))

# Fetch source assets (bus.jpg, zidane.jpg from ultralytics built-in assets)
ASSETS = Path(ultralytics.__file__).resolve().parent / "assets"
for fname, asset_name, url in [
    ("real_bus_multiperson.jpg", "bus.jpg", "https://ultralytics.com/images/bus.jpg"),
    ("real_zidane_sport.jpg", "zidane.jpg", "https://ultralytics.com/images/zidane.jpg"),
]:
    dst = REAL_DIR / fname
    if not dst.exists():
        src = ASSETS / asset_name
        dst.write_bytes(src.read_bytes()) if src.is_file() else urllib.request.urlretrieve(url, dst)

# 2. Fetch live Amazon BodyM train stats (AWS S3 public, 100% independent of UniqueData test set)
bodym_train = fetch_and_analyze_bodym_split("train", timeout_sec=30.0)
est_default = AllometricModeBEstimator()
est_bodym = (
    AllometricModeBEstimator.from_bodym_train_stats(bodym_train)
    if bodym_train.get("n_subjects", 0) > 100
    else est_default
)
print("BodyM train n=", bodym_train.get("n_subjects"), "balanced_mean=", bodym_train.get("gender_balanced_height_mean_cm"))

# 3. Build identical Phase 02.1/02.2/03 calibrated 3D pinhole suite (val=6, test=23, ZERO dropped samples!)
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

# 4. Initialize Phase 04 Full Pipeline on Tesla T4 (ViTPose-base + RTMPose WholeBody CUDA EP + SAM2 + Depth V2)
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
    mode_b_estimator=est_bodym,
    runtime_mode="colab_cloud_gpu",
)
rwg = RealWorldGeometryEngine()
rel_eng = MeasurementReliabilityEngine()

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

# 5. Independent VAL split pass: fit ConformalIntervalCalibrator AND Reliability Isotonic Calibration!
val_res, val_sig = [], []
val_rel_scores, val_abs_errs = [], []
for r in mgr.get_split("val", require_height_label=True):
    im = cv2.imread(r.image_path)
    meta = json.loads(r.notes)
    out_art = pipe.analyze_with_artifacts(im, image_id=r.image_id, user_reference=_build_user_ref(r, meta), camera_intrinsics=r.camera_intrinsics)
    p = out_art.frame_result.persons[0] if out_art.frame_result.persons else None
    if p and p.estimated_height_cm is not None and p.measurement_mode == "reference_calibrated":
        ae = abs(p.estimated_height_cm - r.actual_height_cm)
        val_res.append(ae)
        val_sig.append(float((p.fusion_trace or {}).get("fused_uncertainty_cm") or 2.0))
        ra_v = rel_eng.evaluate(
            measurement_mode=p.measurement_mode,
            seg=out_art.segs[0] if out_art.segs else None,
            pose=out_art.poses[0] if out_art.poses else None,
            head_foot=out_art.head_feet[0] if out_art.head_feet else None,
            reference=out_art.primary_reference,
            geometry=out_art.geometry,
            depth=out_art.depths[0] if out_art.depths else None,
            prediction_interval_cm=p.prediction_interval_cm,
            raw_model_confidence=p.model_confidence,
        )
        val_rel_scores.append(ra_v.overall_reliability)
        val_abs_errs.append(ae)

calibrator = ConformalIntervalCalibrator(target_coverage=0.95)
cal_info = calibrator.fit(val_res, val_sig, split_name="val")
pipe.height_engine.conformal_calibrator = calibrator
rel_cal_meta = rel_eng.fit_empirical_calibration(
    val_reliability_scores=val_rel_scores,
    val_abs_errors_cm=val_abs_errs,
    source_label=f"independent_val_n{len(val_abs_errs)}",
)
print("Conformal VAL:", cal_info, "Rel cal:", rel_cal_meta)

# 6. Strictly held-out TEST split (n=23 synthetic 3D scenes)
by_img = {}
for r in mgr.records:
    if r.split == "test":
        by_img.setdefault(r.image_id, []).append(r)

warmup_im = cv2.imread(str(REVAL_DIR / "t01_frontal_standing_ruler.jpg"))
for _ in range(2):
    _ = pipe.analyze(warmup_im, image_id="warmup")
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

MUST_REJECT_IDS_PHASE03 = {
    "t05_near_distance_ruler",
    "t08_true_head_cropped_y0",
    "t09_true_feet_cropped_bottom",
    "t17_floating_feet_intact_head",
    "t_groupE_non_standing_posture",
}
MUST_REJECT_IDS_PHASE04 = set(MUST_REJECT_IDS_PHASE03) | {"t07_partial_occlusion"}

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

test_records = []
latencies_ms = []
reliability_test_pairs = []
t07_status, t17_status = {}, {}
clean_head_errs, clean_foot_errs = [], []
all_head_errs, all_foot_errs = [], []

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
    latencies_ms.append(ms)

    matched = _match_iou(recs, art.frame_result.persons, art.boxes)
    for r, p in zip(recs, matched):
        meta = json.loads(r.notes)
        hf_d = (p.head_foot_detail or {}) if p else {}
        est_cm = p.estimated_height_cm if p else None
        iv = p.prediction_interval_cm if p else None
        mode = p.measurement_mode if p else "rejected"
        rej = p.rejection_reason if p else "person_not_detected"
        stratum = str(meta.get("reporting_stratum", "unspecified"))

        h_err, f_err = None, None
        if p and p.head_top and "gt_head_top_xy" in meta:
            h_err = float(math.hypot(p.head_top[0] - meta["gt_head_top_xy"][0], p.head_top[1] - meta["gt_head_top_xy"][1]))
            all_head_errs.append(h_err)
            if stratum == "A_complete_standing_well_calibrated":
                clean_head_errs.append(h_err)
        if p and p.foot_bottom and "gt_foot_bottom_xy" in meta:
            f_err = float(math.hypot(p.foot_bottom[0] - meta["gt_foot_bottom_xy"][0], p.foot_bottom[1] - meta["gt_foot_bottom_xy"][1]))
            all_foot_errs.append(f_err)
            if stratum == "A_complete_standing_well_calibrated":
                clean_foot_errs.append(f_err)

        p_idx = art.frame_result.persons.index(p) if (p is not None and p in art.frame_result.persons) else -1
        ra = rel_eng.evaluate(
            measurement_mode=mode,
            seg=art.segs[p_idx] if (0 <= p_idx < len(art.segs)) else None,
            pose=art.poses[p_idx] if (0 <= p_idx < len(art.poses)) else None,
            head_foot=art.head_feet[p_idx] if (0 <= p_idx < len(art.head_feet)) else None,
            reference=art.primary_reference,
            geometry=art.geometry,
            depth=art.depths[p_idx] if (0 <= p_idx < len(art.depths)) else None,
            prediction_interval_cm=iv,
            raw_model_confidence=p.model_confidence if p else 0.0,
        )
        if est_cm is not None:
            reliability_test_pairs.append({
                "image_id": img_id,
                "tier": ra.tier,
                "reliability": round(ra.overall_reliability, 4),
                "abs_err_cm": round(abs(est_cm - r.actual_height_cm), 3),
                "expected_err_cm": ra.calibrated_expected_abs_error_cm,
            })

        rec = {
            "image_id": img_id,
            "person_id": r.person_id,
            "reporting_stratum": stratum,
            "is_good_condition": bool(meta.get("is_calibrated_good_condition", False)),
            "actual_height_cm": r.actual_height_cm,
            "estimated_height_cm": est_cm,
            "prediction_interval_cm": list(iv) if iv else None,
            "measurement_mode": mode,
            "rejection_reason": rej,
            "reliability_tier": ra.tier,
            "reliability_score": round(ra.overall_reliability, 4),
            "below_knee_occluded": bool(hf_d.get("below_knee_occluded", False)),
            "foot_state": hf_d.get("foot_state"),
            "shoe_type": hf_d.get("shoe_type"),
            "head_px_error": round(h_err, 3) if h_err is not None else None,
            "foot_px_error": round(f_err, 3) if f_err is not None else None,
            "must_reject_p03": img_id in MUST_REJECT_IDS_PHASE03,
            "must_reject_p04": img_id in MUST_REJECT_IDS_PHASE04,
        }
        test_records.append(rec)
        if img_id == "t07_partial_occlusion":
            t07_status = {"mode": mode, "rej": rej, "est_cm": est_cm, "gt_cm": r.actual_height_cm, "below_knee_occluded": rec["below_knee_occluded"], "foot_state": rec["foot_state"]}
        if img_id == "t17_floating_feet_intact_head":
            t17_status = {"mode": mode, "rej": rej, "est_cm": est_cm, "gt_cm": r.actual_height_cm}

torch_peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
print("t07:", t07_status)
print("t17:", t17_status)

# 7. Real-Photo Domain 3 (UniqueData 21 real humans): 5-Variant Mode B Person-Isolated Ablation + Error Decomposition + OI-04 Footwear Audit!
REAL_HF_DIR = DATA_DIR / "hf_uniquedata"
REAL_HF_DIR.mkdir(parents=True, exist_ok=True)
api = HfApi()
repo_files = api.list_repo_files(repo_id="UniqueData/body-measurements-dataset", repo_type="dataset")
imgs_hf = [f for f in repo_files if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
jsons_hf = [f for f in repo_files if f.lower().endswith(".json")]
csvs_hf = [f for f in repo_files if f.lower().endswith(".csv")]
repo_set = set(repo_files)
repo_lower = {f.lower(): f for f in repo_files}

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
for cpath in csvs_hf:
    local_csv = hf_hub_download("UniqueData/body-measurements-dataset", cpath, repo_type="dataset", local_dir=str(REAL_HF_DIR))
    with open(local_csv, "r", encoding="utf-8", errors="ignore") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if len(paired) >= 25:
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

if not paired and jsons_hf:
    front_imgs = [f for f in imgs_hf if ("front" in f.lower()) and ("proof" not in f.lower()) and ("selfie" not in f.lower())]
    if not front_imgs:
        front_imgs = [f for f in imgs_hf if ("proof" not in f.lower()) and ("selfie" not in f.lower())]
    by_dir = {}
    for f in front_imgs:
        by_dir.setdefault(str(Path(f).parent), []).append(f)
    for jidx, jp in enumerate(jsons_hf):
        if len(paired) >= 25:
            break
        cands = by_dir.get(str(Path(jp).parent), []) or [f for f in front_imgs if Path(jp).stem.lower() in f.lower()]
        if not cands:
            continue
        lp = hf_hub_download("UniqueData/body-measurements-dataset", jp, repo_type="dataset", local_dir=str(REAL_HF_DIR))
        h_cm = _extract_h(json.loads(Path(lp).read_text(encoding="utf-8", errors="ignore")))
        if h_cm is not None:
            paired.append((f"ud_{Path(jp).stem}_{jidx:03d}", cands[0], h_cm))

real_b_samples, real_b_decomp_rows = [], []
footwear_counts = {}
seen_pids = set()
for pid, fref, h_cm in paired:
    if pid in seen_pids:
        continue
    seen_pids.add(pid)
    img_lp = Path(hf_hub_download("UniqueData/body-measurements-dataset", fref, repo_type="dataset", local_dir=str(REAL_HF_DIR)))
    im_r = cv2.imread(str(img_lp))
    if im_r is None:
        continue
    art_r = pipe.analyze_with_artifacts(im_r, image_id=pid, enable_auto_reference=False)
    if not art_r.frame_result.persons:
        continue
    p0 = art_r.frame_result.persons[0]
    hf_d = p0.head_foot_detail or {}
    st = str(hf_d.get("shoe_type", "unknown"))
    footwear_counts[st] = footwear_counts.get(st, 0) + 1
    if p0.measurement_mode == "rejected" or p0.estimated_height_cm is None:
        real_b_samples.append({"person_id": pid, "gt_height_cm": h_cm, "rejected": True, "rejection_reason": p0.rejection_reason, "shoe_type": st})
        continue

    kps_rec = {k: Keypoint2D(k, v["x"], v["y"], v["confidence"]) for k, v in (p0.pose or {}).get("keypoints", {}).items()}
    pose_rec = PoseAnalysisResult(keypoints=kps_rec, mean_confidence=float((p0.pose or {}).get("mean_confidence", 0.8)))
    hf_rec = HeadFootLocalization(
        head_top_xy=tuple(p0.head_top) if p0.head_top else None,
        foot_bottom_xy=tuple(p0.foot_bottom) if p0.foot_bottom else None,
        hat_detected=bool(hf_d.get("hat_detected", False)),
        hair_category=str(hf_d.get("hair_category", "unknown")),
        shoe_type=st,
        estimated_sole_thickness_cm=float(hf_d.get("estimated_sole_thickness_cm", 0.0)),
        foot_state=str(hf_d.get("foot_state", "unknown")),
    )
    box_rec = BBox(p0.bbox["x1"], p0.bbox["y1"], p0.bbox["x2"], p0.bbox["y2"], p0.bbox["confidence"]) if p0.bbox else None
    ph_px = float(hf_d.get("pixel_height_crown_to_sole", p0.relative_pixel_height or 0.0))

    raw_leg = compute_legacy_raw_mode_b(pose_rec, hf_rec, ph_px)
    out_def = est_default.estimate(pose_rec, hf_rec, ph_px, box=box_rec)
    out_bm = est_bodym.estimate(pose_rec, hf_rec, ph_px, box=box_rec)
    out_fus = fuse_mode_b_estimates(out_def, out_bm)

    real_b_samples.append({
        "person_id": pid,
        "gt_height_cm": round(float(h_cm), 2),
        "rejected": False,
        "raw_legacy_cm": raw_leg,
        "allometric_cm": out_def.estimated_height_cm,
        "allometric_interval": list(out_def.prediction_interval_cm) if out_def.prediction_interval_cm else None,
        "bodym_cm": out_bm.estimated_height_cm,
        "bodym_interval": list(out_bm.prediction_interval_cm) if out_bm.prediction_interval_cm else None,
        "fusion_cm": out_fus.estimated_height_cm,
        "fusion_interval": list(out_fus.prediction_interval_cm) if out_fus.prediction_interval_cm else None,
        "shoe_type": st,
        "out_of_domain": out_fus.out_of_domain_suspected,
        "leg_to_height_ratio": out_fus.observed_ratios.get("leg_to_height_ratio"),
    })
    real_b_decomp_rows.append({
        "person_id": pid,
        "gt_height_cm": float(h_cm),
        "pred_height_cm": out_fus.estimated_height_cm,
        "interval_cm": out_fus.prediction_interval_cm,
        "pose_category": "upright_frontal",
        "footwear_category": st,
        "perspective_risk_level": out_fus.perspective_risk_level,
        "occlusion_level": (p0.pose or {}).get("occlusion_level", "none"),
        "leg_to_height_ratio": out_fus.observed_ratios.get("leg_to_height_ratio"),
    })

mode_b_5variants = ModeBErrorDecomposer.evaluate_five_variants_person_isolated(
    [s for s in real_b_samples if not s.get("rejected")], n_folds=5
)
mode_b_decomp = ModeBErrorDecomposer.decompose_errors(real_b_decomp_rows)
print("UniqueData subjects:", len(real_b_samples), "Footwear OI-04:", footwear_counts)
print("Mode B 5-variant MAE:", {k: v.get("mae_cm") for k, v in mode_b_5variants.get("variants", {}).items()})

# 8. Mode C Multi-View Suite (10 calibrated multi-camera scenarios: 2/3/4 cam, hetero focal, outlier drop, sync skew, motion reject, unscaled SfM reject)
mv_engine = MultiViewHeightMeasurementEngine()
rng_mv = np.random.default_rng(2026)

def _sim_mv_case(case_id, true_h_m, n_cams=3, noise_px=1.0, outlier_idx=None, sync_ms=0.0, scale_ok=True, motion_shift_m=0.0, with_masks=False):
    X_foot = np.array([0.0, 0.0, 0.0])
    X_head = np.array([0.0, 0.0, true_h_m])
    angles_deg = np.linspace(-55, 55, n_cams)
    focals = [1050.0, 1320.0, 960.0, 1200.0][:n_cams]
    target = np.array([0.0, 0.0, 0.9])
    views = []
    for i, (ang, f) in enumerate(zip(angles_deg, focals)):
        rad = math.radians(float(ang))
        C = np.array([3.4 * math.sin(rad), -3.4 * math.cos(rad), 1.35 + 0.1 * (i % 2)])
        K = np.array([[f, 0.0, 640.0], [0.0, f, 480.0], [0.0, 0.0, 1.0]])
        z_a = (target - C) / np.linalg.norm(target - C)
        x_a = np.cross(z_a, np.array([0.0, 0.0, 1.0])); x_a /= np.linalg.norm(x_a)
        y_a = np.cross(z_a, x_a)
        R = np.vstack([x_a, y_a, z_a]); t = (-R @ C).reshape(3, 1)
        P = K @ np.hstack([R, t])
        shift = np.array([motion_shift_m, 0.0, 0.0]) if i == 1 else np.zeros(3)
        ph = (P @ np.append(X_head + shift, 1.0)); uh = ph[:2] / ph[2] + rng_mv.normal(0, noise_px, 2)
        pf = (P @ np.append(X_foot + shift, 1.0)); uf = pf[:2] / pf[2] + rng_mv.normal(0, noise_px, 2)
        if outlier_idx is not None and i == outlier_idx:
            uh = uh + np.array([75.0, -55.0])
        msk = None
        if with_masks:
            msk = np.zeros((960, 1280), dtype=np.uint8)
            cv2.line(msk, (int(uh[0]), int(uh[1])), (int(uf[0]), int(uf[1])), 1, thickness=48)
        views.append(CameraViewObservation(
            camera_id=f"cam_{i}", K=K, R=R, t=t,
            head_top_xy=(float(uh[0]), float(uh[1])),
            foot_bottom_xy=(float(uf[0]), float(uf[1])),
            mask=msk, timestamp_ms=1000.0 + (sync_ms if i == 1 else 0.0),
            scale_verified=scale_ok,
            scale_source="calibrated_multiview_rig_meters" if scale_ok else "unscaled_sfm",
        ))
    out, aud = mv_engine.measure(views, person_id=case_id, world_up_axis=(0, 0, 1))
    return {
        "case_id": case_id,
        "gt_height_cm": round(true_h_m * 100.0, 2),
        "estimated_height_cm": out.estimated_height_cm,
        "abs_err_cm": round(abs(out.estimated_height_cm - true_h_m * 100.0), 3) if out.estimated_height_cm else None,
        "mode": out.measurement_mode,
        "rejection_reason": out.rejection_reason,
        "ba_reproj_px": aud.ba_reprojection_px,
        "dlt_reproj_px": aud.dlt_reprojection_px,
        "sampson_px": aud.epipolar_sampson_px,
        "ray_skew_cm": aud.ray_skew_distance_cm,
        "contour_consistency": aud.contour_consistency_score,
        "dropped_views": aud.dropped_views,
        "sync_skew_flagged": aud.sync_error_suspected,
        "scale_verified": aud.scale_verified,
        "interval_cm": list(out.prediction_interval_cm) if out.prediction_interval_cm else None,
        "covered": bool(out.prediction_interval_cm[0] <= true_h_m * 100.0 <= out.prediction_interval_cm[1]) if out.prediction_interval_cm else None,
    }

mv_cases = [
    _sim_mv_case("mv01_2cam_clean", 1.72, n_cams=2, noise_px=0.8),
    _sim_mv_case("mv02_3cam_hetero_focal", 1.65, n_cams=3, noise_px=1.0),
    _sim_mv_case("mv03_4cam_contour_fusion", 1.81, n_cams=4, noise_px=1.2, with_masks=True),
    _sim_mv_case("mv04_3cam_high_noise", 1.76, n_cams=3, noise_px=1.8),
    _sim_mv_case("mv05_3cam_view2_occluded_autodrop", 1.69, n_cams=3, noise_px=0.8, outlier_idx=2),
    _sim_mv_case("mv06_4cam_view1_occluded_autodrop", 1.84, n_cams=4, noise_px=1.0, outlier_idx=1),
    _sim_mv_case("mv07_3cam_mild_sync_skew_95ms", 1.70, n_cams=3, noise_px=1.0, sync_ms=95.0),
    _sim_mv_case("mv08_2cam_severe_motion_reject", 1.75, n_cams=2, noise_px=0.8, motion_shift_m=0.35),
    _sim_mv_case("mv09_unscaled_sfm_must_reject", 1.73, n_cams=3, noise_px=0.5, scale_ok=False),
    _sim_mv_case("mv10_tall_subject_4cam", 1.92, n_cams=4, noise_px=1.1, with_masks=True),
]
mv_measured = [c for c in mv_cases if c["estimated_height_cm"] is not None]
mv_errs = [c["abs_err_cm"] for c in mv_measured]
mv_summary = {
    "total_cases": len(mv_cases),
    "measured_count": len(mv_measured),
    "rejected_count": len(mv_cases) - len(mv_measured),
    "unscaled_sfm_rejected": next(c["mode"] == "rejected" for c in mv_cases if c["case_id"] == "mv09_unscaled_sfm_must_reject"),
    "severe_motion_rejected": next(c["mode"] == "rejected" for c in mv_cases if c["case_id"] == "mv08_2cam_severe_motion_reject"),
    "mae_cm": round(float(np.mean(mv_errs)), 3) if mv_errs else None,
    "rmse_cm": round(float(np.sqrt(np.mean(np.square(mv_errs)))), 3) if mv_errs else None,
    "p95_cm": round(float(np.percentile(mv_errs, 95)), 3) if mv_errs else None,
    "coverage_95": round(float(np.mean([1.0 if c["covered"] else 0.0 for c in mv_measured])), 4) if mv_measured else None,
    "cases": mv_cases,
}

# 9. Simultaneous Multi-Model VRAM & Unload Leak Verification on Colab T4
vram_during_loaded = monitor_gpu_vram()
del pipe
gc.collect()
if torch.cuda.is_available():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
vram_after_unload = monitor_gpu_vram()
leak_self_test = HeightVisionDesktopAPI.run_vram_lifecycle_self_test(cycles=3, simulated_models_mb=(450, 1080, 380, 2442))

def _stats(rows):
    meas = [r for r in rows if r["estimated_height_cm"] is not None]
    rej = [r for r in rows if r["estimated_height_cm"] is None]
    if not meas:
        return {"total": len(rows), "measured": 0, "rejected": len(rej), "mae_cm": None, "rmse_cm": None}
    errs = np.asarray([abs(r["estimated_height_cm"] - r["actual_height_cm"]) for r in meas], dtype=np.float64)
    signed = np.asarray([r["estimated_height_cm"] - r["actual_height_cm"] for r in meas], dtype=np.float64)
    cov = [1.0 if (r["prediction_interval_cm"] and r["prediction_interval_cm"][0] <= r["actual_height_cm"] <= r["prediction_interval_cm"][1]) else 0.0 for r in meas]
    widths = [float(r["prediction_interval_cm"][1] - r["prediction_interval_cm"][0]) for r in meas if r["prediction_interval_cm"]]
    return {
        "total": len(rows),
        "measured": len(meas),
        "rejected": len(rej),
        "success_rate": round(len(meas) / max(len(rows), 1), 4),
        "mae_cm": round(float(np.mean(errs)), 3),
        "rmse_cm": round(float(np.sqrt(np.mean(signed ** 2))), 3),
        "median_ae_cm": round(float(np.median(errs)), 3),
        "p90_cm": round(float(np.percentile(errs, 90)), 3),
        "p95_cm": round(float(np.percentile(errs, 95)), 3),
        "mean_bias_cm": round(float(np.mean(signed)), 3),
        "coverage_95": round(float(np.mean(cov)), 4),
        "mean_interval_width_cm": round(float(np.mean(widths)), 2) if widths else None,
    }

def _px_stats(vals):
    if not vals:
        return {"count": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mae_px": round(float(np.mean(arr)), 3),
        "median_px": round(float(np.median(arr)), 3),
        "p90_px": round(float(np.percentile(arr, 90)), 3),
        "p95_px": round(float(np.percentile(arr, 95)), 3),
        "target_p95_le_10px_met": bool(np.percentile(arr, 95) <= 10.0),
    }

must_rej_p04 = [r for r in test_records if r["must_reject_p04"]]
valid_p04 = [r for r in test_records if not r["must_reject_p04"]]
correct_rej = sum(1 for r in must_rej_p04 if r["measurement_mode"] == "rejected")
false_pass = sum(1 for r in must_rej_p04 if r["measurement_mode"] != "rejected")
false_rej_valid = sum(1 for r in valid_p04 if r["measurement_mode"] == "rejected")

group_a_rows = [r for r in test_records if r["reporting_stratum"] == "A_complete_standing_well_calibrated"]
good_rows = [r for r in test_records if r["is_good_condition"]]
complex_rows = [r for r in test_records if r["image_id"] in {"t07_partial_occlusion", "t08_true_head_cropped_y0", "t09_true_feet_cropped_bottom", "t17_floating_feet_intact_head", "t_groupB_edge_cropped_person", "t_groupE_non_standing_posture"}]

final_payload = {
    "phase": "04",
    "commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip(),
    "pytest_summary": p_test.stdout.strip().splitlines()[-1],
    "hardware": hw,
    "acceleration": accel,
    "cross_domain_combined_mae_cm": None,
    "five_domain_isolated": {
        "1_synthetic_3d_overall": _stats(test_records),
        "1a_synthetic_group_a": _stats(group_a_rows),
        "1b_synthetic_good_subset": _stats(good_rows),
        "2_real_photo_mode_a": {"status": "no_public_ungated_stadiometer_calibrated_samples", "count": 0, "mae_cm": None, "rmse_cm": None},
        "3_real_photo_mode_b_5variants": mode_b_5variants,
        "4_multiview_mode_c": {k: v for k, v in mv_summary.items() if k != "cases"},
        "5_complex_pose_occlusion": _stats(complex_rows),
    },
    "rejection_safety": {
        "must_reject_total": len(must_rej_p04),
        "correct_rejection_count": correct_rej,
        "correct_rejection_rate": round(correct_rej / max(len(must_rej_p04), 1), 4),
        "false_pass_count": false_pass,
        "false_pass_rate": round(false_pass / max(len(must_rej_p04), 1), 4),
        "false_rejection_on_valid_count": false_rej_valid,
        "t07_partial_occlusion": t07_status,
        "t17_floating_feet_intact_head": t17_status,
    },
    "localization_1280x960": {
        "image_resolution": [1280, 960],
        "all_23_scenes_head_top": _px_stats(all_head_errs),
        "all_23_scenes_foot_bottom": _px_stats(all_foot_errs),
        "clean_group_a_head_top": _px_stats(clean_head_errs),
        "clean_group_a_foot_bottom": _px_stats(clean_foot_errs),
    },
    "mode_b_error_decomposition": mode_b_decomp,
    "unique_data_footwear_audit_oi04": footwear_counts,
    "bodym_train_stats": bodym_train,
    "conformal_val_calibration": cal_info,
    "reliability_calibration_val": rel_cal_meta,
    "reliability_test_pairs": reliability_test_pairs,
    "latency_ms": {
        "mean": round(float(np.mean(latencies_ms)), 2),
        "p50": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95": round(float(np.percentile(latencies_ms, 95)), 2),
        "torch_peak_vram_mb": torch_peak_vram_mb,
    },
    "vram_lifecycle_t4": {
        "loaded_snapshot": vram_during_loaded,
        "after_unload_snapshot": vram_after_unload,
        "concurrent_leak_self_test": leak_self_test,
    },
    "synthetic_3d_per_sample": test_records,
    "real_photo_mode_b_per_sample": real_b_samples,
    "multiview_mode_c_per_sample": mv_cases,
}

out_json = OUT_DIR / "PHASE04_FINAL_RESULTS.json"
out_json.write_text(json.dumps(final_payload, ensure_ascii=False, indent=2), encoding="utf-8")
print("SAVED_PHASE04_JSON:", out_json, "bytes:", out_json.stat().st_size)
print("=== HEADLINE SUMMARY ===")
print(json.dumps({
    "domain1_overall": final_payload["five_domain_isolated"]["1_synthetic_3d_overall"],
    "domain1_group_a": final_payload["five_domain_isolated"]["1a_synthetic_group_a"],
    "rejection_safety": final_payload["rejection_safety"],
    "localization_1280x960": final_payload["localization_1280x960"],
    "mode_b_variants": {k: {"mae": v.get("mae_cm"), "bias": v.get("mean_bias_cm"), "cov": v.get("interval_coverage_rate")} for k, v in mode_b_5variants.get("variants", {}).items()},
    "footwear_oi04": footwear_counts,
    "mode_c": final_payload["five_domain_isolated"]["4_multiview_mode_c"],
    "latency_ms": final_payload["latency_ms"],
    "zero_leak_t4": leak_self_test.get("zero_leak_verified"),
}, ensure_ascii=False, indent=2))
"""


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    nb_full = _nb([
        _md("# HeightVision AI — Phase 04 Full Cloud Evaluation (Tesla T4)\n\n"
            "一键复现：全部自动化测试、Amazon BodyM 独立先验、合成 3D 域（含 OI-06 膝下遮挡与 t17 拦截）、UniqueData 21 人真实摄影 Mode B 五模型隔离对照与误差分解（含 OI-04 鞋型纠偏）、Mode C 10 场景多视角 Bundle Adjustment 与无尺度 SfM 拒识、可信度保序校准，以及 T4 多模型并发显存零泄漏验证。"),
        _code(SETUP_CELL),
        _code(INSTALL_CELL),
        _code(FULL_EVAL_CODE),
    ])
    out = NB_DIR / "01_phase04_full_evaluation.ipynb"
    out.write_text(json.dumps(nb_full, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built {out.relative_to(ROOT)} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
