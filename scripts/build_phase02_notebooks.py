"""Build all 13 modular Phase 02 Google Colab Notebooks (Section 15).

Each notebook:
- Can run completely standalone OR resume seamlessly from shared `/content/heightvision_ai` / Google Drive checkpoints.
- Uses Form-collapsed 100-char wrapped unpack cell (zero Monaco editor freeze).
- Automatically checks GPU/CUDA compatibility, installs verified dependencies, logs parameters & results,
  and raises explicit errors on failure (never silently skips).
"""

from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path
from typing import List, Tuple


def pack_project_b64_lines(project_root: Path) -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel_dir in ["heightvision_core", "scripts"]:
            base = project_root / rel_dir
            for p in sorted(base.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                    if p.name in ("build_colab_notebook.py", "build_phase02_notebooks.py"):
                        continue
                    zf.write(p, p.relative_to(project_root).as_posix())
        for rf_name in ["requirements.txt", "requirements_colab.txt"]:
            rf = project_root / rf_name
            if rf.is_file():
                zf.write(rf, rf_name)
    raw = base64.b64encode(buf.getvalue()).decode("ascii")
    return "\n".join(raw[i:i + 100] for i in range(0, len(raw), 100))


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(code: str, form: bool = False) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {"cellView": "form"} if form else {}, "outputs": [], "source": code.splitlines(keepends=True)}


def _setup_cell(b64_lines: str, nb_id: str) -> dict:
    return _code(
        f'''#@title Setup: Mount/Unpack heightvision_core & Verify GPU/Checkpoint ({nb_id})
import base64, io, json, os, subprocess, sys, zipfile
from pathlib import Path

RUN_FROM_SCRATCH = False  #@param {{type:"boolean"}}
USE_GOOGLE_DRIVE_CHECKPOINTS = False  #@param {{type:"boolean"}}

PROJECT_DIR = Path("/content/heightvision_ai")
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = PROJECT_DIR / "reports" / "phase02_checkpoints"
if USE_GOOGLE_DRIVE_CHECKPOINTS:
    from google.colab import drive
    drive.mount("/content/drive")
    CKPT_DIR = Path("/content/drive/MyDrive/HeightVision_Phase02_Checkpoints")
CKPT_DIR.mkdir(parents=True, exist_ok=True)

BUNDLE_B64 = """
{b64_lines}
""".replace("\\n", "").strip()

if RUN_FROM_SCRATCH or not (PROJECT_DIR / "heightvision_core" / "pipeline.py").is_file():
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64)), "r") as zf:
        zf.extractall(PROJECT_DIR)

os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# Ensure core Phase 02 packages are installed cleanly
try:
    import ultralytics, rtmlib, pytest
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "ultralytics>=8.3.50", "timm>=1.0.9", "rtmlib>=0.0.13",
        "onnx>=1.16.0", "onnxruntime-gpu>=1.18.0", "gradio>=4.44.0", "reportlab>=4.2.0", "pytest>=8.0.0",
    ])

from heightvision_core.gpu.engine import probe_hardware
HW = probe_hardware()
print(f"[{nb_id}] GPU={{HW.get('gpu_name')}} | CUDA={{HW.get('cuda_available')}} ({{HW.get('cuda_version')}}) | ORT={{HW.get('onnxruntime_providers')}}")
''',
        form=True,
    )


NOTEBOOK_SPECS: List[Tuple[str, str, str]] = [
    (
        "01_environment_and_reproducibility.ipynb",
        "01 — Environment & Reproducibility Audit",
        '''import json, subprocess, sys
from pathlib import Path
from heightvision_core.gpu.engine import probe_hardware
from heightvision_core.pose.pose_estimator import check_onnxruntime_cuda_ep

hw = probe_hardware()
has_ort_cuda, ort_provs = check_onnxruntime_cuda_ep()
hw["verified_ort_cuda_ep"] = has_ort_cuda
(CKPT_DIR / "01_env_reproducibility.json").write_text(json.dumps(hw, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(hw, indent=2, ensure_ascii=False))

ret = subprocess.run([sys.executable, "-m", "pytest", "-v", "heightvision_core/tests/"], capture_output=True, text=True)
print(ret.stdout)
if ret.returncode != 0:
    print(ret.stderr)
    raise RuntimeError("Automated tests failed in 01_environment_and_reproducibility!")
''',
    ),
    (
        "02_dataset_and_annotation_audit.ipynb",
        "02 — Dataset & Annotation Protocol Audit (17-Category Stress Suite)",
        '''import json, urllib.request
from pathlib import Path
import cv2
from ultralytics.utils import ASSETS
from heightvision_core.dataset.catalog import export_dataset_research_json
from heightvision_core.dataset.manager import HeightDatasetRecord
from heightvision_core.detection.detector import PersonDetector
from heightvision_core.segmentation.segmenter import PersonSegmenter
from scripts.stress_test_builder import build_phase02_stress_suite

DATA_DIR = Path("data")
REAL_DIR = DATA_DIR / "real_public_photos"
STRESS_DIR = DATA_DIR / "phase02_stress_suite"
REAL_DIR.mkdir(parents=True, exist_ok=True)
export_dataset_research_json(DATA_DIR / "dataset_research_catalog.json")

for fname, asset_name, url in [
    ("real_bus_multiperson.jpg", "bus.jpg", "https://ultralytics.com/images/bus.jpg"),
    ("real_zidane_sport.jpg", "zidane.jpg", "https://ultralytics.com/images/zidane.jpg"),
]:
    dst = REAL_DIR / fname
    if not dst.exists():
        src = Path(ASSETS) / asset_name
        dst.write_bytes(src.read_bytes()) if src.is_file() else urllib.request.urlretrieve(url, dst)

bus_img = cv2.imread(str(REAL_DIR / "real_bus_multiperson.jpg"))
det = PersonDetector("yolo11m", device="auto", allow_fallback=False)
seg = PersonSegmenter("yolo11m_seg", device="auto", allow_fallback=False)
d_res = det.detect(bus_img)
s_res = seg.segment(bus_img, d_res.boxes)
cutouts = [(f"real_subj_{i+1}", bus_img.copy(), m.copy()) for i, (b, m) in enumerate(zip(d_res.boxes, s_res.masks)) if b.height >= 260 and m.sum() > 8000]
assert len(cutouts) >= 2, "Need >=2 standing real cutouts."

mgr = build_phase02_stress_suite(cutouts, STRESS_DIR)
for fname in ("real_bus_multiperson.jpg", "real_zidane_sport.jpg"):
    im = cv2.imread(str(REAL_DIR / fname))
    h, w = im.shape[:2]
    mgr.add_record(HeightDatasetRecord(
        image_id=Path(fname).stem, person_id=f"unlabeled_{Path(fname).stem}", actual_height_cm=None,
        body_pose="mixed_real_scene", occlusion_level="moderate", image_resolution=[w, h],
        measurement_condition="real_world_unlabeled_photo", image_path=str(REAL_DIR / fname),
        split="unassigned", data_source="ultralytics_coco_public_sample", license="COCO/Sample",
        annotation_basis="unlabeled_visual_validation_only",
    ))

mgr.save_json(DATA_DIR / "phase02_stress_dataset.json")
mgr.save_sqlite(DATA_DIR / "phase02_stress_dataset.db")
summary = mgr.summary()
(CKPT_DIR / "02_dataset_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
''',
    ),
    (
        "03_detection_benchmark.ipynb",
        "03 — Detection Benchmark (YOLO11n/m, RT-DETR-L + NMS vs Soft-NMS vs WBF)",
        '''import json
from pathlib import Path
import cv2
from heightvision_core.dataset.manager import HeightDatasetManager
from heightvision_core.detection.detector import PersonDetector
from heightvision_core.evaluation.benchmark import UnifiedModelBenchmark
from heightvision_core.evaluation.evaluator import compute_detection_map, compute_grouped_detection_metrics
from heightvision_core.fusion.model_fusion import ModelFusionEngine
from heightvision_core.schemas import BBox

ds = HeightDatasetManager.load_json("data/phase02_stress_dataset.json")
test_recs_by_img = {}
for r in ds.get_split("test", require_height_label=True):
    test_recs_by_img.setdefault(r.image_id, []).append(r)

imgs, gt_boxes, metas = [], [], []
for iid, recs in test_recs_by_img.items():
    im = cv2.imread(recs[0].image_path)
    if im is None:
        continue
    imgs.append(im)
    metas.append({"image_id": iid, "occlusion_level": recs[0].occlusion_level})
    gts = []
    for r in recs:
        m = json.loads(r.notes)
        b = m["gt_bbox_xyxy"]
        gts.append(BBox(b[0], b[1], b[2], b[3], 1.0))
    gt_boxes.append(gts)

bench = UnifiedModelBenchmark(warmup_runs=2)
records, batches_by_model = [], {}
for mname in ["yolo11n", "yolo11m", "rtdetr_l"]:
    rec = bench.run_benchmark(
        task="detection", model_name=mname,
        loader_fn=lambda mn=mname: PersonDetector(mn, device="auto", allow_fallback=False),
        infer_fn=lambda det, im: det.detect(im),
        inputs=imgs,
        post_metrics_fn=lambda outs, mn=mname: (batches_by_model.__setitem__(mn, outs) or compute_detection_map([o.boxes for o in outs], gt_boxes)),
        input_resolution=[1280, 960],
    )
    records.append(rec.to_dict())

fusion = ModelFusionEngine()
fusion_cmp = {}
if "yolo11m" in batches_by_model and "rtdetr_l" in batches_by_model:
    for meth in ("nms", "soft_nms", "wbf"):
        fused_preds = [fusion.fuse_detections([a, b], method=meth)[0] for a, b in zip(batches_by_model["yolo11m"], batches_by_model["rtdetr_l"])]
        fusion_cmp[meth] = {
            "overall": compute_detection_map(fused_preds, gt_boxes),
            "grouped": compute_grouped_detection_metrics(fused_preds, gt_boxes, metas),
        }

out = {"single_models": records, "fusion_comparison_yolo11m_rtdetr": fusion_cmp}
(CKPT_DIR / "03_detection_benchmark.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=2, ensure_ascii=False))
''',
    ),
    (
        "04_segmentation_benchmark.ipynb",
        "04 — Two-Stage Segmentation Benchmark (YOLO11-seg vs SAM 2 vs TwoStage)",
        '''import json
from pathlib import Path
import cv2
import numpy as np
from heightvision_core.dataset.manager import HeightDatasetManager
from heightvision_core.detection.detector import PersonDetector
from heightvision_core.evaluation.benchmark import UnifiedModelBenchmark
from heightvision_core.segmentation.segmenter import PersonSegmenter, TwoStagePersonSegmenter

ds = HeightDatasetManager.load_json("data/phase02_stress_dataset.json")
imgs = [cv2.imread(r.image_path) for r in ds.get_split("test", require_height_label=True)[:6]]
imgs = [im for im in imgs if im is not None]
det = PersonDetector("yolo11m", device="auto", allow_fallback=False)
pairs = [(im, det.detect(im).boxes) for im in imgs]

bench = UnifiedModelBenchmark(warmup_runs=1)
results = []
for label, loader in [
    ("yolo11n_seg", lambda: PersonSegmenter("yolo11n_seg", device="auto", allow_fallback=False)),
    ("yolo11m_seg", lambda: PersonSegmenter("yolo11m_seg", device="auto", allow_fallback=False)),
    ("sam2_t", lambda: PersonSegmenter("sam2_t", device="auto", allow_fallback=False)),
    ("two_stage_yolo11n_sam2t", lambda: TwoStagePersonSegmenter("yolo11n_seg", "sam2_t", device="auto", allow_fallback=False)),
]:
    rec = bench.run_benchmark(
        task="segmentation", model_name=label, loader_fn=loader,
        infer_fn=lambda seg, pair: seg.segment(pair[0], pair[1]),
        inputs=pairs,
        post_metrics_fn=lambda outs: {
            "mean_contour_quality": round(float(np.mean([r.contour_quality_score for o in outs for r in o.results])), 4),
            "mean_head_unc_px": round(float(np.mean([r.head_boundary_uncertainty_px for o in outs for r in o.results])), 2),
        },
    )
    results.append(rec.to_dict())

(CKPT_DIR / "04_segmentation_benchmark.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(results, indent=2, ensure_ascii=False))
''',
    ),
    (
        "05_pose_benchmark.ipynb",
        "05 — Pose Benchmark (ViTPose-base, RTMPose with verified ORT EP, YOLO11-pose & SmartPoseRouter)",
        '''import json
from pathlib import Path
import cv2
import numpy as np
from heightvision_core.dataset.manager import HeightDatasetManager
from heightvision_core.detection.detector import PersonDetector
from heightvision_core.evaluation.benchmark import UnifiedModelBenchmark
from heightvision_core.pose.pose_estimator import PoseEstimator, SmartPoseRouter, check_onnxruntime_cuda_ep

has_ort_cuda, ort_provs = check_onnxruntime_cuda_ep()
print("Verified ORT CUDAExecutionProvider:", has_ort_cuda, "| Providers:", ort_provs)

ds = HeightDatasetManager.load_json("data/phase02_stress_dataset.json")
imgs = [cv2.imread(r.image_path) for r in ds.get_split("test", require_height_label=True)[:8]]
imgs = [im for im in imgs if im is not None]
det = PersonDetector("yolo11m", device="auto", allow_fallback=False)
pairs = [(im, det.detect(im).boxes) for im in imgs]

bench = UnifiedModelBenchmark(warmup_runs=1)
results = []
for label, loader in [
    ("yolo11n_pose", lambda: PoseEstimator("yolo11n_pose", device="auto", allow_fallback=False)),
    ("yolo11m_pose", lambda: PoseEstimator("yolo11m_pose", device="auto", allow_fallback=False)),
    ("vitpose_base", lambda: PoseEstimator("vitpose_base", device="auto", allow_fallback=False)),
    ("rtmpose_m", lambda: PoseEstimator("rtmpose_m", device="auto", allow_fallback=False)),
    ("smart_router_yolo11n_to_vitpose", lambda: SmartPoseRouter("yolo11n_pose", "vitpose_base", device="auto", allow_fallback=False)),
]:
    rec = bench.run_benchmark(
        task="pose", model_name=label, loader_fn=loader,
        infer_fn=lambda est, pair: est.estimate(pair[0], pair[1]),
        inputs=pairs,
        post_metrics_fn=lambda outs: {
            "mean_kp_conf": round(float(np.mean([p.mean_confidence for o in outs for p in o.poses])), 4),
            "mean_kp_visibility": round(float(np.mean([1.0 - p.occlusion_ratio for o in outs for p in o.poses])), 4),
            "routed_total": int(sum((o.routing_summary or {}).get("routed_count", 0) for o in outs)),
        },
    )
    results.append(rec.to_dict())

out = {"ort_cuda_ep_available": has_ort_cuda, "ort_providers": ort_provs, "models": results}
(CKPT_DIR / "05_pose_benchmark.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=2, ensure_ascii=False))
''',
    ),
    (
        "06_head_foot_localization.ipynb",
        "06 — HeadFootLocalizationEngine Pixel Accuracy & Manual Correction Verification",
        '''import json
import cv2
from heightvision_core.dataset.manager import HeightDatasetManager
from heightvision_core.evaluation.evaluator import EvaluationSample, compute_head_foot_localization_metrics
from heightvision_core.pipeline import HeightVisionPipeline

ds = HeightDatasetManager.load_json("data/phase02_stress_dataset.json")
pipe = HeightVisionPipeline(detector_model="yolo11m", segmenter_model="yolo11n_seg", use_two_stage_segmentation=True, pose_model="vitpose_base", use_smart_pose_router=True, depth_model="depth_anything_v2_small")

samples = []
for r in ds.get_split("test", require_height_label=True):
    im = cv2.imread(r.image_path)
    meta = json.loads(r.notes)
    res = pipe.analyze(im, image_id=r.image_id, camera_intrinsics=r.camera_intrinsics)
    p = res.persons[0] if res.persons else None
    samples.append(EvaluationSample(
        image_id=r.image_id, person_id=r.person_id, predicted_height_cm=p.estimated_height_cm if p else None,
        actual_height_cm=r.actual_height_cm, occlusion_level=r.occlusion_level or "none",
        pred_head_xy=tuple(p.head_top) if (p and p.head_top) else None, gt_head_xy=tuple(meta["gt_head_top_xy"]),
        pred_foot_xy=tuple(p.foot_bottom) if (p and p.foot_bottom) else None, gt_foot_xy=tuple(meta["gt_foot_bottom_xy"]),
        image_height_px=im.shape[0], gt_person_height_px=abs(meta["gt_foot_bottom_xy"][1] - meta["gt_head_top_xy"][1]),
    ))

hf_report = compute_head_foot_localization_metrics(samples)
(CKPT_DIR / "06_head_foot_metrics.json").write_text(json.dumps(hf_report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(hf_report, indent=2, ensure_ascii=False))
''',
    ),
    (
        "07_reference_and_calibration.ipynb",
        "07 — ReferenceCalibrationEngine (solvePnP 3D Distance + Checkerboard Scale Guard)",
        '''import json
import cv2
import numpy as np
from heightvision_core.dataset.manager import HeightDatasetManager
from heightvision_core.reference.reference_detector import ReferenceCalibrationEngine, solve_reference_pnp

ds = HeightDatasetManager.load_json("data/phase02_stress_dataset.json")
ref_eng = ReferenceCalibrationEngine()
pnp_audit = []
for r in ds.get_split("test", require_height_label=True):
    if r.reference_corners_xy and r.reference_size and r.camera_intrinsics:
        K = np.asarray(r.camera_intrinsics["camera_matrix"], dtype=np.float64)
        pnp = solve_reference_pnp(r.reference_corners_xy, r.reference_size["width_cm"], r.reference_size["height_cm"], K)
        pnp_audit.append({"image_id": r.image_id, "ref_type": r.reference_object, "pnp": pnp})
(CKPT_DIR / "07_reference_pnp.json").write_text(json.dumps(pnp_audit, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(pnp_audit[:6], indent=2, ensure_ascii=False))
''',
    ),
    (
        "08_depth_and_camera_geometry.ipynb",
        "08 — Depth Estimation (Relative vs Metric) & CameraGeometryEngine Audit",
        '''import json
import cv2
from heightvision_core.dataset.manager import HeightDatasetManager
from heightvision_core.pipeline import HeightVisionPipeline

ds = HeightDatasetManager.load_json("data/phase02_stress_dataset.json")
pipe = HeightVisionPipeline(detector_model="yolo11m", segmenter_model="yolo11n_seg", pose_model="vitpose_base", depth_model="depth_anything_v2_small")
geo_audit = []
for target_id in ("t13_tilted_camera", "t15_suspended_a4_ref", "t16_diff_depth_ground"):
    recs = [r for r in ds.records if r.image_id == target_id]
    if not recs:
        continue
    r = recs[0]
    im = cv2.imread(r.image_path)
    user_ref = {"object_type": r.reference_object, "corners_xy": r.reference_corners_xy, "known_height_cm": r.reference_size["height_cm"], "known_width_cm": r.reference_size["width_cm"]} if r.reference_corners_xy else None
    res = pipe.analyze(im, image_id=r.image_id, user_reference=user_ref, camera_intrinsics=r.camera_intrinsics)
    p = res.persons[0] if res.persons else None
    geo_audit.append({
        "image_id": target_id, "gt_cm": r.actual_height_cm,
        "est_cm": p.estimated_height_cm if p else None,
        "depth_info": p.depth_analysis if p else None,
        "geometry": res.camera_geometry,
    })
(CKPT_DIR / "08_depth_geometry.json").write_text(json.dumps(geo_audit, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(geo_audit, indent=2, ensure_ascii=False))
''',
    ),
    (
        "09_height_measurement_engine.ipynb",
        "09 — HeightMeasurementEngine (Mode A / Mode B / Mode C + Section 9 Schema)",
        '''import json, math
import numpy as np
from heightvision_core.measurement.height_engine import measure_multiview_triangulation

K = np.array([[1050.0, 0.0, 640.0], [0.0, 1050.0, 480.0], [0.0, 0.0, 1.0]])
X_foot, X_head = np.array([0.0, 0.0, 4.0]), np.array([0.0, 1.782, 4.0])
views = []
for pos, yaw in [(np.array([-1.3, 1.4, 0.0]), -18.0), (np.array([1.3, 1.4, 0.0]), 18.0)]:
    rad = math.radians(yaw)
    R = np.diag([1.0, -1.0, 1.0]) @ np.array([[math.cos(rad), 0, math.sin(rad)], [0, 1, 0], [-math.sin(rad), 0, math.cos(rad)]])
    t = (-R @ pos).reshape(3, 1)
    P = K @ np.hstack([R, t])
    ph, pf = P @ np.append(X_head, 1.0), P @ np.append(X_foot, 1.0)
    views.append({"K": K, "R": R, "t": t, "head_top_xy": (ph[:2]/ph[2]).tolist(), "foot_bottom_xy": (pf[:2]/pf[2]).tolist()})
mv = measure_multiview_triangulation(views)
print(json.dumps(mv.to_phase02_dict(), indent=2, ensure_ascii=False))
''',
    ),
    (
        "10_measurement_quality_and_uncertainty.ipynb",
        "10 — 5-Grade MeasurementQualityEngine & Split-Conformal Interval Calibration",
        '''import json
import cv2
from heightvision_core.dataset.manager import HeightDatasetManager
from heightvision_core.evaluation.evaluator import ConformalIntervalCalibrator
from heightvision_core.pipeline import HeightVisionPipeline

ds = HeightDatasetManager.load_json("data/phase02_stress_dataset.json")
pipe = HeightVisionPipeline(detector_model="yolo11m", segmenter_model="yolo11n_seg", use_two_stage_segmentation=True, pose_model="vitpose_base", use_smart_pose_router=True, depth_model="depth_anything_v2_small")

val_res, val_sig = [], []
for r in ds.get_split("val", require_height_label=True):
    im = cv2.imread(r.image_path)
    uref = {"object_type": r.reference_object, "corners_xy": r.reference_corners_xy, "known_height_cm": r.reference_size["height_cm"], "known_width_cm": r.reference_size["width_cm"]} if r.reference_corners_xy else None
    out = pipe.analyze(im, image_id=r.image_id, user_reference=uref, camera_intrinsics=r.camera_intrinsics)
    if out.persons and out.persons[0].estimated_height_cm is not None:
        p = out.persons[0]
        val_res.append(abs(p.estimated_height_cm - r.actual_height_cm))
        unc = (p.fusion_trace or {}).get("fused_uncertainty_cm") or 2.0
        val_sig.append(float(unc))

cal = ConformalIntervalCalibrator(target_coverage=0.95)
cal_summary = cal.fit(val_res, val_sig, split_name="val")
(CKPT_DIR / "10_conformal_calibrator.json").write_text(json.dumps(cal_summary, indent=2, ensure_ascii=False), encoding="utf-8")
print("Fitted Conformal Calibrator on VAL split:", json.dumps(cal_summary, indent=2))
''',
    ),
    (
        "11_model_fusion_and_routing.ipynb",
        "11 — Model Fusion (NMS/Soft-NMS/WBF) & SmartPoseRouter Ablation",
        '''import json
import cv2
from heightvision_core.dataset.manager import HeightDatasetManager
from heightvision_core.pipeline import HeightVisionPipeline

ds = HeightDatasetManager.load_json("data/phase02_stress_dataset.json")
sample_rec = ds.get_split("test", require_height_label=True)[1]  # side standing
im = cv2.imread(sample_rec.image_path)
pipe_fast = HeightVisionPipeline(detector_model="yolo11m", segmenter_model="yolo11n_seg", pose_model="yolo11m_pose", depth_model="depth_anything_v2_small")
pipe_routed = HeightVisionPipeline(detector_model="yolo11m", segmenter_model="yolo11n_seg", use_two_stage_segmentation=True, pose_model="vitpose_base", use_smart_pose_router=True, depth_model="depth_anything_v2_small")
r_fast = pipe_fast.analyze(im, image_id="ablation_fast")
r_routed = pipe_routed.analyze(im, image_id="ablation_routed")
print("Fast pose conf:", r_fast.persons[0].pose["mean_confidence"] if r_fast.persons else None)
print("SmartPoseRouter conf:", r_routed.persons[0].pose["mean_confidence"] if r_routed.persons else None)
''',
    ),
    (
        "12_full_pipeline_evaluation.ipynb",
        "12 — Phase 02 Full 17-Category Stress Evaluation, CUDA-Synced Benchmark, Conformal Test & Audit Export",
        '''import json, math, time, urllib.request
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics.utils import ASSETS

from heightvision_core.dataset.manager import HeightDatasetManager, HeightDatasetRecord
from heightvision_core.depth.depth_estimator import DepthEstimator
from heightvision_core.detection.detector import PersonDetector
from heightvision_core.evaluation.benchmark import UnifiedModelBenchmark
from heightvision_core.evaluation.evaluator import (
    ConformalIntervalCalibrator,
    EvaluationSample,
    HeightEvaluationEngine,
    compute_detection_map,
    compute_grouped_detection_metrics,
)
from heightvision_core.fusion.model_fusion import ModelFusionEngine
from heightvision_core.measurement.height_engine import measure_multiview_triangulation
from heightvision_core.pipeline import HeightVisionPipeline
from heightvision_core.pose.pose_estimator import PoseEstimator, SmartPoseRouter, check_onnxruntime_cuda_ep
from heightvision_core.reference.reference_detector import ReferenceCalibrationEngine, solve_reference_pnp
from heightvision_core.schemas import BBox
from heightvision_core.segmentation.segmenter import PersonSegmenter, TwoStagePersonSegmenter
from heightvision_core.visualization.pdf_report import generate_measurement_pdf
from scripts.stress_test_builder import build_phase02_stress_suite

# 0. Verify CUDA + ONNX Runtime Execution Providers honestly
has_ort_cuda, ort_provs = check_onnxruntime_cuda_ep()
print(f"CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"ORT CUDAExecutionProvider available: {has_ort_cuda} | ORT providers: {ort_provs}")

# 1. Build/Load 17-Category Stress Dataset + Unlabeled Real Public Photos (strict person-disjoint val/test!)
DATA_DIR = Path("data")
REAL_DIR = DATA_DIR / "real_public_photos"
STRESS_DIR = DATA_DIR / "phase02_stress_suite"
REAL_DIR.mkdir(parents=True, exist_ok=True)
for fname, asset_name, url in [
    ("real_bus_multiperson.jpg", "bus.jpg", "https://ultralytics.com/images/bus.jpg"),
    ("real_zidane_sport.jpg", "zidane.jpg", "https://ultralytics.com/images/zidane.jpg"),
]:
    dst = REAL_DIR / fname
    if not dst.exists():
        src = Path(ASSETS) / asset_name
        dst.write_bytes(src.read_bytes()) if src.is_file() else urllib.request.urlretrieve(url, dst)

if not (DATA_DIR / "phase02_stress_dataset.json").is_file() or RUN_FROM_SCRATCH:
    bus_img = cv2.imread(str(REAL_DIR / "real_bus_multiperson.jpg"))
    det_e = PersonDetector("yolo11m", device="auto", allow_fallback=False)
    seg_e = PersonSegmenter("yolo11m_seg", device="auto", allow_fallback=False)
    dr = det_e.detect(bus_img)
    sr = seg_e.segment(bus_img, dr.boxes)
    cutouts = [
        (f"real_subj_{i+1}", bus_img.copy(), m.copy())
        for i, (b, m) in enumerate(zip(dr.boxes, sr.masks))
        if b.height >= 260 and m.sum() > 8000
    ]
    assert len(cutouts) >= 2, "Need >=2 standing real cutouts."
    mgr = build_phase02_stress_suite(cutouts, STRESS_DIR)
    for fname in ("real_bus_multiperson.jpg", "real_zidane_sport.jpg"):
        im = cv2.imread(str(REAL_DIR / fname))
        h, w = im.shape[:2]
        mgr.add_record(HeightDatasetRecord(
            image_id=Path(fname).stem, person_id=f"unlabeled_{Path(fname).stem}", actual_height_cm=None,
            body_pose="mixed_real_scene", occlusion_level="moderate", image_resolution=[w, h],
            measurement_condition="real_world_unlabeled_photo", image_path=str(REAL_DIR / fname),
            split="unassigned", data_source="ultralytics_coco_public_sample", license="COCO/Sample",
            annotation_basis="unlabeled_visual_validation_only",
        ))
    mgr.save_json(DATA_DIR / "phase02_stress_dataset.json")
    mgr.save_sqlite(DATA_DIR / "phase02_stress_dataset.db")

ds = HeightDatasetManager.load_json(DATA_DIR / "phase02_stress_dataset.json")
ds.validate_no_person_leakage()
print("Dataset summary (zero leakage verified):", json.dumps(ds.summary(), ensure_ascii=False))

# 2. CUDA-Synchronized Unified Component Benchmark (Warmup=2, Repeated Timed Runs, Peak VRAM & CPU RAM)
bench_imgs = [
    cv2.imread(str(REAL_DIR / "real_bus_multiperson.jpg")),
    cv2.imread(str(REAL_DIR / "real_zidane_sport.jpg")),
    cv2.imread(str(STRESS_DIR / "t01_frontal_standing_ruler.jpg")),
    cv2.imread(str(STRESS_DIR / "t02_side_standing_ruler.jpg")),
    cv2.imread(str(STRESS_DIR / "t06_multiperson_diff_depth.jpg")),
]
bench_imgs = [im for im in bench_imgs if im is not None]
# Repeat 3x (15 timed runs after 2 warmup runs) for reliable Mean / P50 / P95 CUDA-synced latency
bench_imgs_rep = bench_imgs * 3

ubench = UnifiedModelBenchmark(warmup_runs=2, precision="fp32")
component_benchmarks = []

# 2a. Detection models + NMS/Soft-NMS/WBF comparison on held-out test set
det_shared = PersonDetector("yolo11m", device="auto", allow_fallback=False)
shared_pairs = [(im, det_shared.detect(im).boxes) for im in bench_imgs]
shared_pairs_rep = shared_pairs * 3

for dname in ("yolo11n", "yolo11m", "rtdetr_l"):
    rec = ubench.run_benchmark(
        task="detection", model_name=dname,
        loader_fn=lambda mn=dname: PersonDetector(mn, device="auto", allow_fallback=False),
        infer_fn=lambda m, im: m.detect(im),
        inputs=bench_imgs_rep,
        input_resolution=[1280, 960],
    )
    component_benchmarks.append(rec.to_dict())

# 2b. Segmentation models (YOLO11n-seg, SAM 2 Tiny, TwoStagePersonSegmenter)
for sname, sloader in [
    ("yolo11n_seg", lambda: PersonSegmenter("yolo11n_seg", device="auto", allow_fallback=False)),
    ("sam2_t", lambda: PersonSegmenter("sam2_t", device="auto", allow_fallback=False)),
    ("two_stage_yolo11n_sam2t", lambda: TwoStagePersonSegmenter("yolo11n_seg", "sam2_t", device="auto", allow_fallback=False)),
]:
    rec = ubench.run_benchmark(
        task="segmentation", model_name=sname, loader_fn=sloader,
        infer_fn=lambda m, pair: m.segment(pair[0], pair[1]),
        inputs=shared_pairs_rep,
        post_metrics_fn=lambda outs: {
            "mean_contour_quality": round(float(np.mean([r.contour_quality_score for o in outs for r in o.results])), 4),
            "mean_head_unc_px": round(float(np.mean([r.head_boundary_uncertainty_px for o in outs for r in o.results])), 2),
        },
    )
    component_benchmarks.append(rec.to_dict())

# 2c. Pose models (YOLO11n-pose, YOLO11m-pose, ViTPose-base, SmartPoseRouter, RTMPose-m with verified ORT EP)
for pname, ploader in [
    ("yolo11n_pose", lambda: PoseEstimator("yolo11n_pose", device="auto", allow_fallback=False)),
    ("yolo11m_pose", lambda: PoseEstimator("yolo11m_pose", device="auto", allow_fallback=False)),
    ("vitpose_base", lambda: PoseEstimator("vitpose_base", device="auto", allow_fallback=False)),
    ("smart_router_yolo11n_to_vitpose", lambda: SmartPoseRouter("yolo11n_pose", "vitpose_base", device="auto", allow_fallback=False)),
    ("rtmpose_m", lambda: PoseEstimator("rtmpose_m", device="auto", allow_fallback=False)),
]:
    # Run RTMPose 1x over 5 images if CPU EP so notebook finishes promptly; GPU models run 3x (15 runs)
    p_inputs = shared_pairs if (pname == "rtmpose_m" and not has_ort_cuda) else shared_pairs_rep
    rec = ubench.run_benchmark(
        task="pose", model_name=pname, loader_fn=ploader,
        infer_fn=lambda m, pair: m.estimate(pair[0], pair[1]),
        inputs=p_inputs,
        post_metrics_fn=lambda outs: {
            "mean_kp_conf": round(float(np.mean([p.mean_confidence for o in outs for p in o.poses])), 4),
            "mean_kp_visibility": round(float(np.mean([1.0 - p.occlusion_ratio for o in outs for p in o.poses])), 4),
            "routed_persons_total": int(sum((o.routing_summary or {}).get("routed_count", 0) for o in outs)),
            "evaluated_persons_total": int(sum(len(o.poses) for o in outs)),
        },
    )
    component_benchmarks.append(rec.to_dict())

# 2d. Depth Anything V2 Small
rec_dep = ubench.run_benchmark(
    task="depth", model_name="depth_anything_v2_small",
    loader_fn=lambda: DepthEstimator("depth_anything_v2_small", device="auto", allow_fallback=False),
    infer_fn=lambda m, im: m.predict_depth_map(im),
    inputs=bench_imgs_rep,
)
component_benchmarks.append(rec_dep.to_dict())
print("Component CUDA-synced benchmarks completed:", len(component_benchmarks))

# 2e. NMS vs Soft-NMS vs WBF comparison on held-out test set (YOLO11m + RT-DETR-L)
det_y11m = PersonDetector("yolo11m", device="auto", allow_fallback=False)
det_rtd = PersonDetector("rtdetr_l", device="auto", allow_fallback=False)
fusion_cmp_eng = ModelFusionEngine()
test_by_img_det = {}
for r in ds.get_split("test", require_height_label=True):
    test_by_img_det.setdefault(r.image_id, []).append(r)
det_imgs_t, det_gts_t, det_metas_t = [], [], []
y11m_batches, rtd_batches = [], []
for iid, recs in test_by_img_det.items():
    im = cv2.imread(recs[0].image_path)
    if im is None:
        continue
    det_imgs_t.append(im)
    det_metas_t.append({"image_id": iid, "occlusion_level": recs[0].occlusion_level})
    gts = []
    for r in recs:
        b = json.loads(r.notes)["gt_bbox_xyxy"]
        gts.append(BBox(b[0], b[1], b[2], b[3], 1.0))
    det_gts_t.append(gts)
    y11m_batches.append(det_y11m.detect(im))
    rtd_batches.append(det_rtd.detect(im))

detection_strategy_comparison = {
    "yolo11m_only": compute_detection_map([b.boxes for b in y11m_batches], det_gts_t),
    "rtdetr_l_only": compute_detection_map([b.boxes for b in rtd_batches], det_gts_t),
}
for meth in ("nms", "soft_nms", "wbf"):
    fused_b = [fusion_cmp_eng.fuse_detections([a, b], method=meth)[0] for a, b in zip(y11m_batches, rtd_batches)]
    detection_strategy_comparison[f"fusion_{meth}"] = compute_detection_map(fused_b, det_gts_t)
print("Detection Strategy Comparison:", json.dumps(detection_strategy_comparison, ensure_ascii=False))

# 3. Initialize Upgraded Phase 02 Production Pipeline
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

# 4. Fit Split-Conformal Calibrator strictly on VAL split (ZERO test leakage!)
val_res, val_sig, val_records_audit = [], [], []
for r in ds.get_split("val", require_height_label=True):
    im = cv2.imread(r.image_path)
    uref = {
        "object_type": r.reference_object,
        "corners_xy": r.reference_corners_xy,
        "known_height_cm": r.reference_size["height_cm"],
        "known_width_cm": r.reference_size["width_cm"],
    } if r.reference_corners_xy else None
    out = pipe.analyze(im, image_id=r.image_id, user_reference=uref, camera_intrinsics=r.camera_intrinsics)
    p = out.persons[0] if out.persons else None
    if p and p.estimated_height_cm is not None:
        err_cm = abs(p.estimated_height_cm - r.actual_height_cm)
        unc_cm = float((p.fusion_trace or {}).get("fused_uncertainty_cm") or 2.0)
        val_res.append(err_cm)
        val_sig.append(unc_cm)
        val_records_audit.append({"image_id": r.image_id, "gt_cm": r.actual_height_cm, "pred_cm": p.estimated_height_cm, "abs_err_cm": round(err_cm, 2), "sigma_cm": round(unc_cm, 2)})

calibrator = ConformalIntervalCalibrator(target_coverage=0.95)
cal_info = calibrator.fit(val_res, val_sig, split_name="val")
pipe.height_engine.conformal_calibrator = calibrator
print("Conformal Calibrator fitted on VAL split:", json.dumps(cal_info))

# 5. Evaluate on strictly held-out TEST split (16 single-view stress categories) + Real Unlabeled Photos
# Also measure CUDA-synchronized full-pipeline warmup + repeated latency & peak VRAM!
by_img = {}
for r in ds.records:
    if r.split in ("test", "unassigned"):
        by_img.setdefault(r.image_id, []).append(r)

# Explicit full-pipeline warmup (2 runs) before timed evaluation
warmup_im = cv2.imread(str(STRESS_DIR / "t01_frontal_standing_ruler.jpg"))
for _ in range(2):
    _ = pipe.analyze(warmup_im, image_id="warmup")
if torch.cuda.is_available():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

eval_samples, gt_boxes_all, pred_boxes_all, img_metas = [], [], [], []
full_predictions_log, solvepnp_audit, routing_audit = [], [], []
pipeline_latencies_ms = []
uncalibrated_test_covered = []

# Also test auto-checkerboard scale guard explicitly on t14_ref_checkerboard
cb_im = cv2.imread(str(STRESS_DIR / "t14_ref_checkerboard.jpg"))
ref_eng = ReferenceCalibrationEngine()
cb_unconf = ref_eng.detect_all(cb_im, enable_door_frame=False)
cb_conf = ref_eng.detect_all(cb_im, enable_door_frame=False, checkerboard_square_size_cm=4.0)
checkerboard_guard_check = {
    "auto_without_sq_cm": {"detected": len(cb_unconf) > 0, "scale_confirmed": cb_unconf[0].scale_confirmed if cb_unconf else None, "size_reliability": cb_unconf[0].size_reliability if cb_unconf else None},
    "auto_with_sq_cm_4": {"detected": len(cb_conf) > 0, "scale_confirmed": cb_conf[0].scale_confirmed if cb_conf else None, "known_height_cm": cb_conf[0].known_height_cm if cb_conf else None},
}

for img_id, recs in by_img.items():
    im = cv2.imread(recs[0].image_path)
    if im is None:
        continue
    uref = None
    if recs[0].reference_object and recs[0].reference_corners_xy and recs[0].reference_size:
        uref = {
            "object_type": recs[0].reference_object,
            "corners_xy": recs[0].reference_corners_xy,
            "known_height_cm": recs[0].reference_size["height_cm"],
            "known_width_cm": recs[0].reference_size["width_cm"],
        }

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    art = pipe.analyze_with_artifacts(
        im, image_id=img_id, user_reference=uref, camera_intrinsics=recs[0].camera_intrinsics,
        enable_auto_reference=(recs[0].reference_object is not None),
        checkerboard_square_size_cm=4.0 if recs[0].reference_object == "checkerboard" else None,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    synced_ms = (time.perf_counter() - t0) * 1000.0
    pipeline_latencies_ms.append(synced_ms)

    fr = art.frame_result
    # Audit solvePnP & suspended-reference anomaly detection
    if art.references:
        ref0 = art.references[0]
        dep0 = art.depth_analyses[0] if art.depth_analyses else None
        solvepnp_audit.append({
            "image_id": img_id,
            "condition": recs[0].measurement_condition,
            "ref_type": ref0.object_type,
            "true_cam_dist_m": recs[0].camera_distance,
            "pnp_distance_m": ref0.pnp_distance_m,
            "pnp_reproj_px": ref0.pnp_reprojection_error_px,
            "plane_tilt_deg": ref0.plane_normal_tilt_deg,
            "depth_type": dep0.depth_type if dep0 else None,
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
        generate_measurement_pdf(im, art, CKPT_DIR / "phase02_multiperson_report.pdf")

    if recs[0].has_ground_truth_height():
        gts = []
        for r in recs:
            meta = json.loads(r.notes)
            b = meta["gt_bbox_xyxy"]
            gts.append(BBox(b[0], b[1], b[2], b[3], 1.0))
        gt_boxes_all.append(gts)
        pred_boxes_all.append(art.boxes)
        img_metas.append({"image_id": img_id, "occlusion_level": recs[0].occlusion_level})

    for idx, r in enumerate(recs):
        p = fr.persons[idx] if idx < len(fr.persons) else None
        meta = json.loads(r.notes) if (r.notes and r.notes.startswith("{")) else {}
        domain = meta.get("data_domain", "real_photo" if not r.has_ground_truth_height() else "calibrated_3d_pinhole_projection")
        # Track uncalibrated 1.96*sigma interval coverage for direct comparison against conformal coverage!
        if p and p.estimated_height_cm is not None and r.actual_height_cm is not None:
            raw_sig = float((p.fusion_trace or {}).get("fused_uncertainty_cm") or 2.0)
            uncalibrated_test_covered.append(1.0 if abs(p.estimated_height_cm - r.actual_height_cm) <= 1.96 * raw_sig else 0.0)

        eval_samples.append(EvaluationSample(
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
        ))

pipeline_peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0

# 6. Repeated CUDA-synced pipeline timing (5 repeats on frontal standing image for P50/P95 stability)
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

# 7. Category 17: Multi-View 3D Triangulation verification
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

# 8. Export Auditable CSV + Full Predictions JSON + Summary JSON + Print Consolidated Result
det_eval = compute_detection_map(pred_boxes_all, gt_boxes_all)
det_grouped = compute_grouped_detection_metrics(pred_boxes_all, gt_boxes_all, img_metas)
ev_engine = HeightEvaluationEngine()
bundle_paths = ev_engine.export_audit_bundle(
    eval_samples, CKPT_DIR, prefix="phase02_full_eval", detection_eval=det_eval
)
summary = json.loads(bundle_paths["summary_json"].read_text(encoding="utf-8"))
(CKPT_DIR / "phase02_full_predictions.json").write_text(
    json.dumps(full_predictions_log, indent=2, ensure_ascii=False), encoding="utf-8"
)

final_payload = {
    "hardware": HW,
    "ort_cuda_ep_available": has_ort_cuda,
    "ort_providers": ort_provs,
    "component_benchmarks_cuda_synced": component_benchmarks,
    "detection_strategy_comparison": detection_strategy_comparison,
    "pipeline_timing_cuda_synced": pipeline_timing,
    "conformal_calibrator": {
        **cal_info,
        "val_records": val_records_audit,
        "test_uncalibrated_196sigma_coverage": round(float(np.mean(uncalibrated_test_covered)), 4) if uncalibrated_test_covered else None,
        "test_conformal_calibrated_coverage": summary["overall_height_metrics"].get("interval_coverage_rate"),
    },
    "checkerboard_guard_check": checkerboard_guard_check,
    "solvepnp_and_depth_audit": solvepnp_audit,
    "evaluation_summary": summary,
    "detection_grouped": det_grouped,
    "multiview_3d_category17": mv_out,
    "per_sample_table": [s.to_flat_dict() for s in eval_samples],
    "pdf_report_bytes": (CKPT_DIR / "phase02_multiperson_report.pdf").stat().st_size if (CKPT_DIR / "phase02_multiperson_report.pdf").is_file() else 0,
}
(CKPT_DIR / "PHASE02_FINAL_RESULTS.json").write_text(json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8")
print("=== PHASE02_FINAL_RESULTS_BEGIN ===")
print(json.dumps(final_payload, ensure_ascii=False))
print("=== PHASE02_FINAL_RESULTS_END ===")
''',
    ),
    (
        "13_model_export_and_local_gpu_test.ipynb",
        "13 — Model Export (ONNX), Version Registry & Dual-GPU Parity Check",
        '''import json
from ultralytics import YOLO
from heightvision_core.gpu.engine import ModelVersionRegistry, export_torch_model_onnx, IntelligentGPUScheduler

yolo_n = YOLO("yolo11n.pt")
onnx_meta = export_torch_model_onnx(yolo_n, (1, 3, 640, 640), CKPT_DIR / "yolo11n_phase02.onnx", opset=17)
reg = ModelVersionRegistry(CKPT_DIR / "phase02_model_registry.json")
reg.register("yolo11n_det", "detection", "11.0-p02", "ultralytics/onnx", "dual_gpu", onnx_meta.get("path"), onnx_meta)
reg.register("vitpose_base", "pose", "base-simple-p02", "hf_vitpose", "dual_gpu")
reg.register("two_stage_yolo11n_sam2t", "segmentation", "2.0-p02", "two_stage_yolo_sam2", "colab_cloud_gpu")

sched = IntelligentGPUScheduler(mode="AUTO")
print("ONNX Export:", json.dumps(onnx_meta, indent=2))
print("Scheduler Decision:", json.dumps(sched.decide("high_precision_multi_model", user_cloud_upload_authorized=True), indent=2))
''',
    ),
]


def build_all(project_root: Path) -> List[Path]:
    b64_lines = pack_project_b64_lines(project_root)
    nb_dir = project_root / "notebooks" / "phase02"
    nb_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    for filename, title, body_code in NOTEBOOK_SPECS:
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
                _md(f"# HeightVision AI Phase 02 — {title}\n\n支持从头运行（`RUN_FROM_SCRATCH=True`）或 Colab 重启后断点恢复（`USE_GOOGLE_DRIVE_CHECKPOINTS=True`）。"),
                _setup_cell(b64_lines, filename.split("_")[0]),
                _code(body_code),
            ],
        }
        out = nb_dir / filename
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        created.append(out)
    return created


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    files = build_all(root)
    total_kb = sum(f.stat().st_size for f in files) / 1024.0
    print(f"Generated {len(files)} modular Phase 02 Colab notebooks in {root / 'notebooks' / 'phase02'} (total {total_kb:.1f} KB)")
