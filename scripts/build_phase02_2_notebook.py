"""Build the standalone Phase 02.2 Precision, RTMPose CUDA & Real-Photo Validation Colab Notebook.

Preserves all Phase 01, Phase 02, and Phase 02.1 notebooks untouched while creating:
    notebooks/phase02/12_phase02_2_precision_and_real_data.ipynb

Covers all 4 parts of Phase 02.2:
1. Core Algorithmic Fixes (t17 floating-feet 3-way PnP x Raw Monocular x Criminisi cross-validation,
   preserved `raw_monocular_depth_ratio`, yaw-invariant crown + mid-stride planted-foot localizer).
2. Honest RTMPose-m Wholebody CPU EP vs `onnxruntime-gpu` CUDA EP verification on Colab Tesla T4
   (verified in a clean subprocess via both `ort.get_available_providers()` AND live inner
   `session.get_providers()`, with CUDA-synced timing and `nvidia-smi` process VRAM).
3. Public real-photography dataset (`UniqueData/body-measurements-dataset`, CC BY-NC-ND 4.0) live
   independent `F_real_photo_domain` evaluation (strictly isolated from synthetic 3D MAE/RMSE).
4. Single-source JSON/CSV/PDF audit export & visual contact sheet.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.build_phase02_notebooks import _code, _md


CELL_0_SETUP_GIT_CLONE = r'''#@title Setup: Clone HeightVision-AI from GitHub & Install Dependencies (Zero Base64 Bloat)
import os, shutil, subprocess, sys
from pathlib import Path

RUN_FROM_SCRATCH = True  #@param {type:"boolean"}
REPO_URL = "https://github.com/NPLMSHJTR/HeightVision-AI.git"
PROJECT_DIR = Path("/content/heightvision_ai")
CKPT_DIR = PROJECT_DIR / "reports" / "phase02_checkpoints"

if RUN_FROM_SCRATCH and PROJECT_DIR.exists():
    shutil.rmtree(PROJECT_DIR, ignore_errors=True)

if not (PROJECT_DIR / "heightvision_core" / "pipeline.py").is_file():
    subprocess.check_call(["git", "clone", "--depth", "1", REPO_URL, str(PROJECT_DIR)])
else:
    subprocess.check_call(["git", "-C", str(PROJECT_DIR), "pull", "--ff-only"])

CKPT_DIR.mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

try:
    import ultralytics, rtmlib, pytest, huggingface_hub
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "ultralytics>=8.3.50", "timm>=1.0.9", "rtmlib>=0.0.13",
        "onnx>=1.16.0", "reportlab>=4.2.0", "pytest>=8.0.0", "huggingface_hub>=0.24.0",
    ])

from heightvision_core.gpu.engine import probe_hardware
HW = probe_hardware()
print(f"[12_phase02_2] GPU={HW.get('gpu_name')} | CUDA={HW.get('cuda_available')} ({HW.get('cuda_version')}) | ORT={HW.get('onnxruntime_providers')}")
'''


CELL_1_TESTS_AND_ASSETS = r'''#@title Step 1: Run All 33 Automated Unit & Physical Tests + Prepare Real Public Photos
import json, subprocess, sys, urllib.request
from pathlib import Path
import cv2
import torch
from ultralytics.utils import ASSETS

# 1. Run complete Phase 01 + 02 + 02.1 + 02.2 automated pytest suite (33 tests)
pytest_ret = subprocess.run(
    [sys.executable, "-B", "-m", "pytest", "-v", "-p", "no:cacheprovider", "heightvision_core/tests/"],
    capture_output=True, text=True,
)
print(pytest_ret.stdout)
if pytest_ret.returncode != 0:
    print(pytest_ret.stderr)
    raise RuntimeError("Automated tests FAILED in Phase 02.2 notebook! Stopping before evaluation.")

# Ensure huggingface_hub is available for Part 3 public dataset check
try:
    import huggingface_hub
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.24.0"])

from heightvision_core.dataset.real_photo_catalog import export_real_photo_survey_json
survey_json_path = export_real_photo_survey_json(CKPT_DIR / "real_photo_datasets_survey.json")
print(f"Exported real-photo dataset catalog: {survey_json_path}")

DATA_DIR = Path("data")
REAL_DIR = DATA_DIR / "real_public_photos"
REVAL_DIR = DATA_DIR / "phase02_2_revalidation_suite"
AUDIT_DIR = CKPT_DIR / "phase02_2_sample_audit"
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

print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
'''


CELL_2_RTMPOSE_CUDA_BENCHMARK = r'''#@title Step 2 (Part 2): Honest RTMPose-m Wholebody CPU EP vs onnxruntime-gpu CUDA EP Verification
import json, subprocess, sys
from pathlib import Path

# Write a clean standalone benchmark helper script so CPU EP and freshly-installed `onnxruntime-gpu`
# CUDA EP EACH run in a completely fresh Python interpreter (preventing stale CPU-only C extensions
# cached in sys.modules from masking onnxruntime-gpu!).
rtm_script = Path("scripts/_colab_rtmpose_ep_bench.py")
rtm_script.write_text(r"""
import json, os, subprocess, sys, time
from pathlib import Path
import cv2
import numpy as np

# Ensure repository root is on sys.path in fresh subprocesses!
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

mode = sys.argv[1]  # "cpu_baseline" or "cuda_verify"
img_path = sys.argv[2]
out_json = Path(sys.argv[3])

# Load torch FIRST so PyTorch's bundled NVIDIA CUDA/cuDNN shared libs are on the dynamic linker path
import torch
import onnxruntime as ort
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception as e:
        print(f"ort.preload_dlls warning: {e}")

from heightvision_core.detection.detector import PersonDetector
from heightvision_core.pose.pose_estimator import (
    COCO17_NAMES,
    PoseEstimator,
    check_onnxruntime_cuda_ep,
    inspect_rtmlib_active_providers,
)

def query_nvidia_smi_pid_mb(pid: int) -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
        total = 0.0
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                total += float(parts[1])
        return round(total, 2)
    except Exception:
        return -1.0

def query_nvidia_smi_total_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
        return round(float(out.strip().splitlines()[0].strip()), 2)
    except Exception:
        return -1.0

has_cuda_ep, avail_provs = check_onnxruntime_cuda_ep()
ort_ver = getattr(ort, "__version__", "unknown")
im = cv2.imread(img_path)
assert im is not None, f"Failed to load {img_path}"

# Detect fixed person boxes via YOLO11m (same input boxes for CPU EP, CUDA EP, and ViTPose-base!)
det = PersonDetector("yolo11m", device="cuda" if torch.cuda.is_available() else "cpu", allow_fallback=False)
boxes = det.detect(im).boxes
del det
if torch.cuda.is_available():
    torch.cuda.empty_cache()

vram_before_mb = query_nvidia_smi_total_mb()
pid_vram_before_mb = query_nvidia_smi_pid_mb(os.getpid())

requested_dev = "cpu" if mode == "cpu_baseline" else "cuda"
t_load0 = time.perf_counter()
load_error = None
rtm = None
active_session_provs = []
try:
    rtm = PoseEstimator("rtmpose_m", device=requested_dev, allow_fallback=False)
    active_session_provs = inspect_rtmlib_active_providers(rtm._model)
except Exception as exc:
    load_error = f"{type(exc).__name__}: {exc}"
load_ms = (time.perf_counter() - t_load0) * 1000.0

result = {
    "mode": mode,
    "requested_device": requested_dev,
    "onnxruntime_version": ort_ver,
    "torch_version": torch.__version__,
    "torch_cuda_version": torch.version.cuda,
    "ort_available_providers": avail_provs,
    "ort_cuda_ep_reported_available": has_cuda_ep,
    "live_session_active_providers": active_session_provs,
    "effective_execution_provider": rtm.execution_provider if rtm else "LOAD_FAILED",
    "effective_device": rtm.device if rtm else "none",
    "cuda_ep_genuinely_active": bool("CUDAExecutionProvider" in active_session_provs),
    "load_time_ms": round(load_ms, 2),
    "load_error": load_error,
    "load_warnings": list(rtm._load_warnings) if rtm else [],
    "num_boxes": len(boxes),
}

if rtm is not None:
    # Warmup (excluded from timed repeats!)
    warmup_n = 2
    repeats = 5 if mode == "cpu_baseline" else 15
    for _ in range(warmup_n):
        _ = rtm.estimate(im, boxes)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    lats = []
    last_batch = None
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        last_batch = rtm.estimate(im, boxes)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)

    vram_after_mb = query_nvidia_smi_total_mb()
    pid_vram_after_mb = query_nvidia_smi_pid_mb(os.getpid())

    # Keypoint visibility & raw coordinates for CPU-vs-CUDA numerical agreement check
    vis_total, kp_total, confs = 0, 0, []
    kp_coords = []
    for p in last_batch.poses:
        row = {}
        for name in COCO17_NAMES:
            kp_total += 1
            kp = p.keypoints.get(name)
            if kp is not None:
                confs.append(float(kp.confidence))
                if kp.confidence >= 0.30:
                    vis_total += 1
                row[name] = [round(float(kp.x), 2), round(float(kp.y), 2), round(float(kp.confidence), 4)]
        kp_coords.append(row)

    result.update({
        "warmup_runs": warmup_n,
        "timed_repeats": repeats,
        "mean_latency_ms": round(float(np.mean(lats)), 2),
        "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        "nvidia_smi_gpu_used_before_mb": vram_before_mb,
        "nvidia_smi_gpu_used_after_mb": vram_after_mb,
        "nvidia_smi_gpu_delta_mb": round(max(0.0, vram_after_mb - vram_before_mb), 2) if (vram_before_mb >= 0 and vram_after_mb >= 0) else None,
        "nvidia_smi_pid_vram_mb": pid_vram_after_mb,
        "coco17_visibility_rate": round(vis_total / max(1, kp_total), 4),
        "mean_keypoint_confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
        "keypoints_per_person": kp_coords,
    })

# Also benchmark ViTPose-base on the EXACT same boxes during the cuda_verify run for fair side-by-side comparison!
if mode == "cuda_verify":
    try:
        if rtm is not None:
            del rtm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        vit = PoseEstimator("vitpose_base", device="cuda" if torch.cuda.is_available() else "cpu", allow_fallback=False)
        for _ in range(2):
            _ = vit.estimate(im, boxes)
        vlats = []
        vlast = None
        for _ in range(15):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            vlast = vit.estimate(im, boxes)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            vlats.append((time.perf_counter() - t0) * 1000.0)
        v_vis, v_tot, v_confs, v_kps = 0, 0, [], []
        for p in vlast.poses:
            row = {}
            for name in COCO17_NAMES:
                v_tot += 1
                kp = p.keypoints.get(name)
                if kp is not None:
                    v_confs.append(float(kp.confidence))
                    if kp.confidence >= 0.30:
                        v_vis += 1
                    row[name] = [round(float(kp.x), 2), round(float(kp.y), 2), round(float(kp.confidence), 4)]
            v_kps.append(row)
        result["vitpose_base_reference"] = {
            "effective_execution_provider": vit.execution_provider,
            "mean_latency_ms": round(float(np.mean(vlats)), 2),
            "p50_latency_ms": round(float(np.percentile(vlats, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(vlats, 95)), 2),
            "torch_peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0,
            "coco17_visibility_rate": round(v_vis / max(1, v_tot), 4),
            "mean_keypoint_confidence": round(float(np.mean(v_confs)), 4) if v_confs else 0.0,
            "keypoints_per_person": v_kps,
        }
    except Exception as exc:
        result["vitpose_base_reference"] = {"error": f"{type(exc).__name__}: {exc}"}

out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in result.items() if k != "keypoints_per_person"}, indent=2, ensure_ascii=False))
""", encoding="utf-8")

bus_img = str(REAL_DIR / "real_bus_multiperson.jpg")
cpu_json = CKPT_DIR / "rtmpose_cpu_ep.json"
cuda_json = CKPT_DIR / "rtmpose_cuda_ep.json"

print("=== 2A. Running RTMPose-m Wholebody CPUExecutionProvider Baseline ===")
ret_cpu = subprocess.run([sys.executable, "-B", str(rtm_script), "cpu_baseline", bus_img, str(cpu_json)], capture_output=True, text=True)
print(ret_cpu.stdout)
if ret_cpu.returncode != 0:
    print("CPU EP stderr:", ret_cpu.stderr)

print("\n=== 2B. Clean-Installing onnxruntime-gpu (removing conflicting CPU onnxruntime) ===")
pip_uninstall = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime", "onnxruntime-gpu"], capture_output=True, text=True)
pip_install = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu"], capture_output=True, text=True)
print("pip uninstall rc:", pip_uninstall.returncode, "| pip install onnxruntime-gpu rc:", pip_install.returncode)
if pip_install.returncode != 0:
    print("pip install stderr:", pip_install.stderr[-1200:])

print("\n=== 2C. Running RTMPose-m Wholebody CUDAExecutionProvider Verification (Fresh Subprocess) ===")
ret_cuda = subprocess.run([sys.executable, "-B", str(rtm_script), "cuda_verify", bus_img, str(cuda_json)], capture_output=True, text=True)
print(ret_cuda.stdout)
if ret_cuda.returncode != 0:
    print("CUDA EP stderr:", ret_cuda.stderr[-1800:])

# Compute CPU vs CUDA keypoint L2 agreement + speedup ratio
rtm_cpu_data = json.loads(cpu_json.read_text(encoding="utf-8")) if cpu_json.is_file() else {"error": ret_cpu.stderr[-600:]}
rtm_cuda_data = json.loads(cuda_json.read_text(encoding="utf-8")) if cuda_json.is_file() else {"error": ret_cuda.stderr[-600:]}

def _kp_l2_diff(kps_a, kps_b):
    import math
    diffs = []
    for pa, pb in zip(kps_a or [], kps_b or []):
        for k, va in pa.items():
            vb = pb.get(k)
            if vb is not None and va[2] >= 0.30 and vb[2] >= 0.30:
                diffs.append(math.hypot(va[0] - vb[0], va[1] - vb[1]))
    return {
        "compared_keypoints": len(diffs),
        "mean_l2_px": round(float(sum(diffs) / len(diffs)), 4) if diffs else None,
        "max_l2_px": round(float(max(diffs)), 4) if diffs else None,
    }

cpu_vs_cuda_diff = _kp_l2_diff(rtm_cpu_data.get("keypoints_per_person"), rtm_cuda_data.get("keypoints_per_person"))
cuda_vs_vit_diff = _kp_l2_diff(
    rtm_cuda_data.get("keypoints_per_person"),
    (rtm_cuda_data.get("vitpose_base_reference") or {}).get("keypoints_per_person"),
)
speedup = None
if rtm_cpu_data.get("mean_latency_ms") and rtm_cuda_data.get("mean_latency_ms"):
    speedup = round(float(rtm_cpu_data["mean_latency_ms"] / rtm_cuda_data["mean_latency_ms"]), 2)

# Strip bulky per-keypoint coordinates from summary payload while preserving full metrics
rtmpose_cuda_summary = {
    "cpu_ep_run": {k: v for k, v in rtm_cpu_data.items() if k != "keypoints_per_person"},
    "cuda_ep_run": {k: v for k, v in rtm_cuda_data.items() if k not in ("keypoints_per_person", "vitpose_base_reference")},
    "vitpose_base_same_boxes": {
        k: v for k, v in (rtm_cuda_data.get("vitpose_base_reference") or {}).items() if k != "keypoints_per_person"
    },
    "speedup_cpu_over_cuda": speedup,
    "cpu_vs_cuda_keypoint_agreement": cpu_vs_cuda_diff,
    "rtmpose_vs_vitpose_keypoint_diff": cuda_vs_vit_diff,
    "cuda_ep_verification_verdict": (
        "VERIFIED_CUDA_EP_ACTIVE"
        if rtm_cuda_data.get("cuda_ep_genuinely_active")
        else "CUDA_EP_NOT_ACTIVE_FALLBACK_TO_CPU"
    ),
    "cuda_stderr_tail": ret_cuda.stderr[-600:] if ret_cuda.stderr else "",
}
(CKPT_DIR / "phase02_2_rtmpose_cuda_comparison.json").write_text(
    json.dumps(rtmpose_cuda_summary, indent=2, ensure_ascii=False), encoding="utf-8"
)
print("\n=== RTMPose CUDA Verification Summary ===")
print(json.dumps(rtmpose_cuda_summary, indent=2, ensure_ascii=False))
'''


CELL_3_SYNTHETIC_3D_REVALIDATION = r'''#@title Step 3 (Part 1): Phase 02.2 Full Synthetic 3D Pinhole Revalidation (Same Suite, Zero Sample Deletion!)
import json, math, time
from pathlib import Path
import cv2
import numpy as np
import torch

from heightvision_core.dataset.manager import HeightDatasetRecord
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
from heightvision_core.pose.pose_estimator import PoseEstimator
from heightvision_core.schemas import BBox
from heightvision_core.segmentation.segmenter import PersonSegmenter
from heightvision_core.visualization.pdf_report import generate_measurement_pdf
from scripts.stress_test_builder import build_phase02_1_revalidation_suite

# 1. Attribute-based candidate inspection (identical protocol to Phase 02.1)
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

assert len(complete_cands) >= 2, f"Expected >=2 complete standing candidates, got {len(complete_cands)}"

# 2. Build EXACT SAME Phase 02.1 Independent Revalidation Suite (ZERO dropped hard samples, ZERO label edits!)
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
        notes=json.dumps({"data_domain": "real_photo", "sample_group": "real_photo_unlabeled", "reporting_stratum": "F_real_photo_domain"}),
    ))

mgr.save_json(DATA_DIR / "phase02_2_revalidation_dataset.json")
mgr.validate_no_person_leakage()

del det_sel, seg_sel, pose_sel
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# 3. Initialize Phase 02.2 Pipeline (exact same model stack; upgraded depth cross-validation & localizer!)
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
    return {
        "object_type": rec.reference_object,
        "corners_xy": rec.reference_corners_xy,
        "known_height_cm": rec.reference_size["height_cm"],
        "known_width_cm": rec.reference_size["width_cm"],
        "is_grounded_on_floor": bool(is_g) if is_g is not None else None,
        "reference_bottom_height_cm": ref_bot_h,
        "placement_type": "floor_standing" if is_g else "suspended",
    }

# 4. Fit ConformalIntervalCalibrator STRICTLY on independent VAL split (zero test leakage!)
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
            "gt_cm": r.actual_height_cm,
            "pred_cm": p.estimated_height_cm,
            "abs_err_cm": round(err_cm, 2),
            "sigma_cm": round(unc_cm, 2),
        })

calibrator = ConformalIntervalCalibrator(target_coverage=0.95)
cal_info = calibrator.fit(val_res, val_sig, split_name="val")
pipe.height_engine.conformal_calibrator = calibrator
print("Conformal Calibrator fitted strictly on VAL split:", json.dumps(cal_info, ensure_ascii=False))

# 5. Evaluate strictly held-out TEST split + 2 unlabeled real public photos with CUDA-synced timing
by_img = {}
for r in mgr.records:
    if r.split in ("test", "unassigned"):
        by_img.setdefault(r.image_id, []).append(r)

warmup_im = cv2.imread(str(REVAL_DIR / "t01_frontal_standing_ruler.jpg"))
for _ in range(2):
    _ = pipe.analyze(warmup_im, image_id="warmup")
if torch.cuda.is_available():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

eval_samples, gt_boxes_all, pred_boxes_all, img_metas = [], [], [], []
full_predictions_log, cross_validation_audit = [], []
pipeline_latencies_ms = []
uncalibrated_test_covered = []

def _match_persons_by_iou(recs_list, persons_list, boxes_list):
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
    hf0 = art.head_feet[0] if art.head_feet else None

    cross_validation_audit.append({
        "image_id": img_id,
        "condition": recs[0].measurement_condition,
        "sample_group": meta0.get("sample_group"),
        "ref_type": ref0.object_type if ref0 else None,
        "is_grounded_on_floor": ref0.is_grounded_on_floor if ref0 else None,
        "camera_height_source": fr.camera_geometry.get("camera_height_source"),
        "estimated_camera_height_m": fr.camera_geometry.get("estimated_camera_height_m"),
        "raw_monocular_depth_ratio": round(dep0.raw_monocular_depth_ratio, 4) if (dep0 and dep0.raw_monocular_depth_ratio is not None) else None,
        "effective_monocular_depth_ratio": round(dep0.effective_monocular_depth_ratio, 4) if (dep0 and dep0.effective_monocular_depth_ratio is not None) else None,
        "pnp_depth_ratio": round(dep0.pnp_depth_ratio, 4) if (dep0 and dep0.pnp_depth_ratio is not None) else None,
        "foot_floor_depth_jump": round(dep0.foot_floor_depth_jump, 4) if (dep0 and dep0.foot_floor_depth_jump is not None) else None,
        "pnp_vs_monocular_discrepancy": round(dep0.pnp_vs_monocular_discrepancy, 4) if (dep0 and dep0.pnp_vs_monocular_discrepancy is not None) else None,
        "cross_validation_status": dep0.cross_validation_status if dep0 else None,
        "floating_feet_suspected": dep0.floating_feet_suspected if dep0 else False,
        "stride_detected": hf0.stride_detected if hf0 else False,
        "weight_bearing_side": hf0.weight_bearing_side if hf0 else "unknown",
        "foot_vertical_asymmetry_px": round(hf0.foot_vertical_asymmetry_px, 2) if hf0 else 0.0,
        "cranial_scale_source": hf0.cranial_scale_source if hf0 else "unknown",
        "hat_detected": hf0.hat_detected if hf0 else False,
        "hair_offset_px": round(hf0.hair_offset_px, 2) if hf0 else 0.0,
        "measurement_mode": fr.persons[0].measurement_mode if fr.persons else "rejected",
        "estimated_height_cm": fr.persons[0].estimated_height_cm if fr.persons else None,
        "rejection_reason": fr.persons[0].rejection_reason if fr.persons else "person_not_detected",
        "quality_grade": (fr.persons[0].measurement_quality or {}).get("grade") if fr.persons else "REJECTED",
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
        generate_measurement_pdf(im, art, CKPT_DIR / "phase02_2_multiperson_report.pdf")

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

# Print quick diagnostic of t17 and t16 right away
for row in cross_validation_audit:
    if row["image_id"] in ("t01_frontal_standing_ruler", "t02_side_standing_ruler", "t03_oblique_standing_doorframe", "t16_diff_depth_grounded_ruler", "t17_floating_feet_intact_head"):
        print(f"[AUDIT] {row['image_id']}: mode={row['measurement_mode']} pred={row['estimated_height_cm']} rej={row['rejection_reason']} raw_mono={row['raw_monocular_depth_ratio']} eff_mono={row['effective_monocular_depth_ratio']} pnp={row['pnp_depth_ratio']} jump={row['foot_floor_depth_jump']} cv={row['cross_validation_status']} stride={row['stride_detected']} side={row['weight_bearing_side']} cranial={row['cranial_scale_source']}")
'''


CELL_4_REAL_PHOTO_STRATUM = r'''#@title Step 4 (Part 3 & 4): Independent Public `real_photo` Stratum Evaluation & Single-Source Export
import csv, json, re, time
from pathlib import Path
import cv2
import numpy as np
import torch

from heightvision_core.dataset.real_photo_catalog import (
    RealPhotoBenchmarkSample,
    get_real_photo_survey_summary,
    parse_height_to_cm,
    validate_real_photo_person_isolation,
)
from heightvision_core.evaluation.evaluator import (
    EvaluationSample,
    HeightEvaluationEngine,
    compute_detection_map,
    compute_grouped_detection_metrics,
)

# Attempt live public download of Hugging Face `UniqueData/body-measurements-dataset` (CC BY-NC-ND 4.0)
# Strictly evaluated in Mode B (no fabricated reference object!) inside isolated `F_real_photo_domain`!
REAL_HF_DIR = DATA_DIR / "hf_uniquedata_body_measurements"
REAL_HF_DIR.mkdir(parents=True, exist_ok=True)
MAX_REAL_SUBJECTS = 25

real_photo_status = {
    "dataset_id": "UniqueData/body-measurements-dataset",
    "license": "CC BY-NC-ND 4.0 (research / non-commercial; images NOT redistributed in GitHub repo)",
    "download_attempted": True,
    "download_succeeded": False,
    "repo_files_found": 0,
    "subjects_parsed": 0,
    "subjects_evaluated": 0,
    "error": None,
}
real_photo_eval_samples = []
real_photo_audit_records = []

def _extract_height_from_dict(d):
    if not isinstance(d, dict):
        return None
    for k, v in d.items():
        kl = str(k).lower().strip()
        if kl in ("height", "height_cm", "stature", "stature_cm", "body_height"):
            h = parse_height_to_cm(v)
            if h is not None:
                return h
        elif isinstance(v, dict):
            h = _extract_height_from_dict(v)
            if h is not None:
                return h
    return None

def _find_front_image_candidates(repo_files):
    img_exts = (".jpg", ".jpeg", ".png", ".webp")
    imgs = [f for f in repo_files if f.lower().endswith(img_exts)]
    jsons = [f for f in repo_files if f.lower().endswith(".json")]
    csvs = [f for f in repo_files if f.lower().endswith(".csv")]
    return imgs, jsons, csvs

try:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    repo_files = api.list_repo_files(repo_id="UniqueData/body-measurements-dataset", repo_type="dataset")
    real_photo_status["repo_files_found"] = len(repo_files)
    imgs, jsons, csvs = _find_front_image_candidates(repo_files)
    print(f"[HF Real Photo] Listed {len(repo_files)} repo files: {len(imgs)} images, {len(jsons)} JSONs, {len(csvs)} CSVs")
    print("Sample repo paths:", repo_files[:12])

    # Strategy A: Parse CSV index file(s) mapping front photo path <-> json measurement file / height
    paired_entries = []  # list of (person_id, front_repo_path, height_cm, json_repo_path, meta_dict)
    downloaded_jsons = {}

    def _load_repo_json(rpath):
        if rpath in downloaded_jsons:
            return downloaded_jsons[rpath]
        local_p = hf_hub_download(
            repo_id="UniqueData/body-measurements-dataset",
            filename=rpath,
            repo_type="dataset",
            local_dir=str(REAL_HF_DIR),
        )
        data = json.loads(Path(local_p).read_text(encoding="utf-8", errors="ignore"))
        downloaded_jsons[rpath] = data
        return data

    # Build fast basename/suffix lookup for repo paths
    repo_set = set(repo_files)
    repo_by_lower = {f.lower(): f for f in repo_files}
    def _resolve_repo_path(val):
        if not val or not isinstance(val, str):
            return None
        s = val.strip().lstrip("./").replace("\\", "/")
        if s in repo_set:
            return s
        if s.lower() in repo_by_lower:
            return repo_by_lower[s.lower()]
        for rf in repo_files:
            if rf.endswith("/" + s) or rf.lower().endswith("/" + s.lower()):
                return rf
        return None

    for cpath in csvs:
        local_csv = hf_hub_download(
            repo_id="UniqueData/body-measurements-dataset",
            filename=cpath,
            repo_type="dataset",
            local_dir=str(REAL_HF_DIR),
        )
        with open(local_csv, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            print(f"CSV {cpath} columns:", reader.fieldnames)
            for idx, row in enumerate(reader):
                if len(paired_entries) >= MAX_REAL_SUBJECTS:
                    break
                front_p = None
                json_p = None
                h_cm = _extract_height_from_dict(row)
                for k, v in row.items():
                    kl = (k or "").lower()
                    vs = str(v or "").strip()
                    if not vs:
                        continue
                    if "front" in kl and "proof" not in kl and "selfie" not in kl:
                        cand = _resolve_repo_path(vs)
                        if cand and cand.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                            front_p = cand
                    elif ("json" in kl or vs.lower().endswith(".json")) and json_p is None:
                        cand = _resolve_repo_path(vs)
                        if cand and cand.lower().endswith(".json"):
                            json_p = cand
                if front_p and h_cm is None and json_p:
                    try:
                        jdata = _load_repo_json(json_p)
                        h_cm = _extract_height_from_dict(jdata)
                    except Exception:
                        pass
                if front_p and h_cm is not None:
                    pid = f"ud_{Path(front_p).parent.name}_{idx:03d}"
                    paired_entries.append((pid, front_p, h_cm, json_p, dict(row)))

    # Strategy B: Folder-matching fallback (match each .json file to a sibling front image in same folder)
    if not paired_entries and jsons:
        front_imgs = [
            f for f in imgs
            if ("front" in f.lower()) and ("proof" not in f.lower()) and ("selfie" not in f.lower())
        ]
        if not front_imgs:
            front_imgs = [f for f in imgs if ("proof" not in f.lower()) and ("selfie" not in f.lower())]
        imgs_by_dir = {}
        for f in front_imgs:
            imgs_by_dir.setdefault(str(Path(f).parent), []).append(f)
        for jidx, jp in enumerate(jsons):
            if len(paired_entries) >= MAX_REAL_SUBJECTS:
                break
            jdir = str(Path(jp).parent)
            cands = imgs_by_dir.get(jdir, [])
            if not cands:
                # Match by stem token
                jstem = Path(jp).stem.lower()
                cands = [f for f in front_imgs if jstem in f.lower()]
            if not cands:
                continue
            try:
                jdata = _load_repo_json(jp)
                h_cm = _extract_height_from_dict(jdata)
                if h_cm is not None:
                    pid = f"ud_{Path(jp).stem}_{jidx:03d}"
                    paired_entries.append((pid, cands[0], h_cm, jp, {"json_path": jp}))
            except Exception:
                continue

    # Strategy C: If dataset is Parquet-packaged on HuggingFace (`datasets` library)
    if not paired_entries:
        try:
            from datasets import load_dataset
            ds = load_dataset("UniqueData/body-measurements-dataset", split="train", streaming=True)
            for idx, item in enumerate(ds):
                if len(paired_entries) >= MAX_REAL_SUBJECTS:
                    break
                h_cm = _extract_height_from_dict(item)
                img_obj = item.get("front") or item.get("image") or item.get("front_image")
                if h_cm is not None and img_obj is not None:
                    out_p = REAL_HF_DIR / f"stream_{idx:03d}.jpg"
                    img_obj.convert("RGB").save(str(out_p))
                    paired_entries.append((f"ud_stream_{idx:03d}", str(out_p), h_cm, None, {"stream_index": idx}))
        except Exception as ds_exc:
            real_photo_status["streaming_fallback_note"] = f"{type(ds_exc).__name__}: {ds_exc}"

    real_photo_status["subjects_parsed"] = len(paired_entries)

    # Deduplicate by unique person_id / folder & validate zero split leakage
    seen_pids = set()
    bench_samples = []
    for pid, front_ref, h_cm, jp, rmeta in paired_entries:
        if pid in seen_pids:
            continue
        seen_pids.add(pid)
        if Path(front_ref).is_file():
            local_img_path = Path(front_ref)
        else:
            local_img_path = Path(hf_hub_download(
                repo_id="UniqueData/body-measurements-dataset",
                filename=front_ref,
                repo_type="dataset",
                local_dir=str(REAL_HF_DIR),
            ))
        bench_samples.append(RealPhotoBenchmarkSample(
            image_id=f"real_ud_{len(bench_samples)+1:02d}",
            person_id=pid,
            image_path=str(local_img_path),
            dataset_source="UniqueData/body-measurements-dataset",
            license="CC BY-NC-ND 4.0",
            actual_height_cm=float(h_cm),
            height_ground_truth_basis="tape_measurement_with_proof_photos",
            has_camera_intrinsics=False,
            has_reference_object=False,
            view_angle="front",
            body_pose="standing_straight",
            split="test",
            data_domain="real_photo",
            notes=f"source_json={jp}",
        ))

    if bench_samples:
        validate_real_photo_person_isolation(bench_samples)
        real_photo_status["download_succeeded"] = True

    # Run FULL HeightVisionPipeline strictly in uncalibrated Mode B (ZERO fabricated reference!)
    for bs in bench_samples:
        im_r = cv2.imread(bs.image_path)
        if im_r is None:
            continue
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        art_r = pipe.analyze_with_artifacts(
            im_r,
            image_id=bs.image_id,
            user_reference=None,
            camera_intrinsics=None,
            enable_auto_reference=False,  # No physical reference object in front photos!
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_r = (time.perf_counter() - t0) * 1000.0
        fr_r = art_r.frame_result
        # Pick the primary (largest area) person detected in the real front photo
        p_r = None
        if fr_r.persons and art_r.boxes:
            best_idx = int(np.argmax([b.area for b in art_r.boxes]))
            p_r = fr_r.persons[best_idx] if best_idx < len(fr_r.persons) else fr_r.persons[0]
        elif fr_r.persons:
            p_r = fr_r.persons[0]

        es = EvaluationSample(
            image_id=bs.image_id,
            person_id=bs.person_id,
            predicted_height_cm=p_r.estimated_height_cm if p_r else None,
            actual_height_cm=bs.actual_height_cm,
            prediction_interval_cm=p_r.prediction_interval_cm if p_r else None,
            measurement_mode=p_r.measurement_mode if p_r else "rejected",
            measurement_condition="real_photo_uncalibrated_front_standing",
            body_pose=bs.body_pose,
            occlusion_level="none",
            reference_object=None,
            quality_grade=(p_r.measurement_quality or {}).get("grade", "REJECTED") if p_r else "REJECTED",
            confidence_score=p_r.confidence if p_r else 0.0,
            rejection_reason=p_r.rejection_reason if p_r else "person_not_detected",
            latency_ms=lat_r,
            is_calibrated_good_condition=False,
            split="test",
            data_domain="real_photo",
            annotation_basis=bs.height_ground_truth_basis,
            image_height_px=im_r.shape[0],
            sample_group="F_real_photo_labeled_mode_b",
            reporting_stratum="F_real_photo_domain",
            cutout_source="UniqueData/body-measurements-dataset",
            selection_reason="public_real_front_standing_photo_no_reference",
        )
        real_photo_eval_samples.append(es)
        eval_samples.append(es)
        real_photo_audit_records.append({
            "image_id": bs.image_id,
            "person_id": bs.person_id,
            "image_resolution": [im_r.shape[1], im_r.shape[0]],
            "actual_height_cm": bs.actual_height_cm,
            "predicted_height_cm": p_r.estimated_height_cm if p_r else None,
            "abs_error_cm": round(abs(p_r.estimated_height_cm - bs.actual_height_cm), 2) if (p_r and p_r.estimated_height_cm is not None) else None,
            "prediction_interval_cm": p_r.prediction_interval_cm if p_r else None,
            "measurement_mode": p_r.measurement_mode if p_r else "rejected",
            "quality_grade": (p_r.measurement_quality or {}).get("grade", "REJECTED") if p_r else "REJECTED",
            "rejection_reason": p_r.rejection_reason if p_r else "person_not_detected",
            "latency_ms": round(lat_r, 2),
        })

    real_photo_status["subjects_evaluated"] = len(real_photo_eval_samples)
    print(f"[HF Real Photo] Evaluated {len(real_photo_eval_samples)} real-photo subjects strictly in F_real_photo_domain (Mode B)!")
except Exception as exc:
    real_photo_status["error"] = f"{type(exc).__name__}: {exc}"
    print(f"[HF Real Photo] Honest status — could not load live dataset: {real_photo_status['error']}")

# Render Phase 02.2 Sample Audit Contact Sheet (synthetic suite + source candidates)
audit_sheet_path = AUDIT_DIR / "phase02_2_sample_audit_grid.png"
render_sample_audit_contact_sheet(source_audit_panels, scene_audit_items, audit_sheet_path, cols=4, tile_w=380, tile_h=285)
print(f"Visual Sample Audit Contact Sheet saved: {audit_sheet_path}")

# Unified single-source evaluation with STRICT synthetic vs real_photo domain isolation!
det_eval = compute_detection_map(pred_boxes_all, gt_boxes_all)
det_grouped = compute_grouped_detection_metrics(pred_boxes_all, gt_boxes_all, img_metas)
ev_engine = HeightEvaluationEngine()
bundle_paths = ev_engine.export_audit_bundle(
    eval_samples, CKPT_DIR, prefix="phase02_2_full_eval", detection_eval=det_eval
)
summary = json.loads(bundle_paths["summary_json"].read_text(encoding="utf-8"))

# Also export dedicated real_photo-only CSV & summary
real_only_samples = [s for s in eval_samples if s.data_domain == "real_photo"]
real_bundle = ev_engine.export_audit_bundle(real_only_samples, CKPT_DIR, prefix="phase02_2_real_photo_only")

synth_only_samples = [s for s in eval_samples if s.data_domain == "calibrated_3d_pinhole_projection"]
interval_audit = calibrator.audit_interval_performance(synth_only_samples, anomalous_width_threshold_cm=30.0)

final_payload = {
    "phase": "02.2",
    "hardware": HW,
    "pytest_cloud_summary": pytest_ret.stdout.splitlines()[-3:] if pytest_ret.stdout else [],
    "rtmpose_cuda_verification": rtmpose_cuda_summary,
    "real_photo_dataset_survey": get_real_photo_survey_summary(),
    "real_photo_live_evaluation_status": real_photo_status,
    "real_photo_per_sample": real_photo_audit_records,
    "candidate_selection_audit": candidate_audit_records,
    "pipeline_timing_cuda_synced": pipeline_timing,
    "conformal_calibrator": {
        **cal_info,
        "val_records": val_records_audit,
        "test_uncalibrated_196sigma_coverage": round(float(np.mean(uncalibrated_test_covered)), 4) if uncalibrated_test_covered else None,
        "interval_audit_synthetic_3d": interval_audit,
    },
    "cross_validation_and_localizer_audit": cross_validation_audit,
    "evaluation_summary": summary,
    "detection_grouped": det_grouped,
    "multiview_3d_category17": mv_out,
    "per_sample_table": [s.to_flat_dict() for s in eval_samples],
}
(CKPT_DIR / "PHASE02_2_FINAL_RESULTS.json").write_text(json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8")

print("=== PHASE02_2_FINAL_RESULTS_BEGIN ===")
print(json.dumps(final_payload, ensure_ascii=False))
print("=== PHASE02_2_FINAL_RESULTS_END ===")
'''


CELL_5_AUDIT_SHEET = r'''#@title Step 5: Display & Export Compact Visual Audit Contact Sheet
import base64
from pathlib import Path
import cv2
from IPython.display import Image as IPyImage, display

audit_sheet_path = CKPT_DIR / "phase02_2_sample_audit" / "phase02_2_sample_audit_grid.png"
assert audit_sheet_path.is_file(), f"Missing {audit_sheet_path}"
display(IPyImage(filename=str(audit_sheet_path)))

sheet_bgr = cv2.imread(str(audit_sheet_path))
sh, sw = sheet_bgr.shape[:2]
scale = min(1.0, 1200.0 / max(1, sw))
compact = cv2.resize(sheet_bgr, (int(sw * scale), int(sh * scale)), interpolation=cv2.INTER_AREA)
_, jpg_buf = cv2.imencode(".jpg", compact, [cv2.IMWRITE_JPEG_QUALITY, 68])
b64_str = base64.b64encode(jpg_buf.tobytes()).decode("ascii")
print("=== PHASE02_2_AUDIT_SHEET_JPG_B64_BEGIN ===")
print(b64_str)
print("=== PHASE02_2_AUDIT_SHEET_JPG_B64_END ===")
'''


def build_phase02_2_notebook(project_root: Path) -> Path:
    nb_dir = project_root / "notebooks" / "phase02"
    nb_dir.mkdir(parents=True, exist_ok=True)
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
        },
        "cells": [
            _md(
                "# HeightVision AI — Phase 02.2 Precision Engineering, RTMPose CUDA Verification & Public Real-Photo Evaluation\n\n"
                "本 Notebook 在保留 Phase 01 / 02 / 02.1 全部历史资产和固定测试集（不删除困难样本、不篡改标签）的基础上，完成四项核心实测：\n"
                "1. **全量 33 项单元测试与物理一致性验证**（含 `t17` 脚部悬空/站台阶三向交叉验证与 `raw_monocular_depth_ratio` 独立保留）。\n"
                "2. **RTMPose-m Wholebody `onnxruntime-gpu` CUDA EP 实测**（干净子进程对比 CPU EP vs CUDA EP，直接核验 `session.get_providers()` 与 `nvidia-smi` 显存）。\n"
                "3. **Phase 02.2 合成 3D 针孔投影域全量复测**（验证 `t17` 拦截、斜向头顶定位、迈步承重足锁定、保形区间与延迟/显存）。\n"
                "4. **独立 `real_photo` 真实摄影域评测**（拉取公开 `UniqueData/body-measurements-dataset` 并严格隔离在 `F_real_photo_domain` Mode B 中评估，绝不与合成 3D 混算 MAE/RMSE）。"
            ),
            _code(CELL_0_SETUP_GIT_CLONE, form=True),
            _code(CELL_1_TESTS_AND_ASSETS),
            _code(CELL_2_RTMPOSE_CUDA_BENCHMARK),
            _code(CELL_3_SYNTHETIC_3D_REVALIDATION),
            _code(CELL_4_REAL_PHOTO_STRATUM),
            _code(CELL_5_AUDIT_SHEET),
        ],
    }
    out = nb_dir / "12_phase02_2_precision_and_real_data.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out_p = build_phase02_2_notebook(root)
    print(f"Built {out_p} ({out_p.stat().st_size / 1024.0:.1f} KB)")
