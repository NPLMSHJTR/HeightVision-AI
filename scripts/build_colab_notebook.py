"""Build a self-contained, immediately runnable Google Colab Pro Notebook (`HeightVision_Phase01_Colab.ipynb`).

Embeds the complete `heightvision_core/` + `scripts/benchmark_builder.py` source tree as a tiny
compressed base64 archive inside Cell 1 so uploading a SINGLE `.ipynb` file to Google Colab
recreates the exact modular project on `/content/heightvision_ai` with zero local disk bloat!
"""

from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path


def pack_project_b64(project_root: Path) -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel_dir in ["heightvision_core", "scripts"]:
            base = project_root / rel_dir
            for p in sorted(base.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                    if p.name == "build_colab_notebook.py":
                        continue
                    arcname = p.relative_to(project_root).as_posix()
                    zf.write(p, arcname)
        for root_file in ["requirements.txt", "requirements_colab.txt"]:
            rf = project_root / root_file
            if rf.is_file():
                zf.write(rf, root_file)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(code: str, form_collapsed: bool = False) -> dict:
    meta = {"cellView": "form"} if form_collapsed else {}
    return {"cell_type": "code", "execution_count": None, "metadata": meta, "outputs": [], "source": code.splitlines(keepends=True)}


def build_notebook(project_root: Path, output_ipynb: Path) -> Path:
    bundle_b64_raw = pack_project_b64(project_root)
    # Wrap at 100 chars per line so code editors NEVER choke on a single huge line,
    # AND collapse Cell 1 as a Colab Form cell (`cellView: "form"`) for instant UI responsiveness!
    bundle_b64_lines = "\n".join(bundle_b64_raw[i:i + 100] for i in range(0, len(bundle_b64_raw), 100))

    cells = [
        md_cell(
            "# HeightVision AI — Phase 01: 核心身高测量算法研发与精度攻坚 (Google Colab GPU)\n\n"
            "本 Notebook 自动解包完整模块化工程 `heightvision_core/` 并在 Google Colab 云端 GPU 上严格按 Phase 01 执行顺序完成：\n"
            "1. 环境与 GPU/CUDA/Drive 检查\n"
            "2. 依赖安装（云端临时环境，零本机磁盘占用）与 `pytest` 自动化测试\n"
            "3. 公开数据集调研档案 + 真实人像/3D 标定基准构建（严禁虚构真值标签，无标签图不计入准确率）\n"
            "4. 多模型真实基准对比：`YOLO11n/m` vs `RT-DETR`、`YOLO11-seg` vs `SAM 2`、`YOLO11-pose` vs `RTMPose` vs `ViTPose`、`Depth Anything V2`\n"
            "5. 端到端全场景测试（单人/多人/不同距离/倾斜视角/有参照物/无参照物/遮挡/头脚裁切/人工修正/多视角三角测量/PDF报告）\n"
            "6. 独立评测模块统计 `MAE / RMSE / Median AE / P90 / P95 / mAP / Mask IoU`\n"
            "7. ONNX 导出与模型版本登记 + 导出完整云端评测 JSON/PDF 供双 GPU 对比\n"
            "8. 可选启动 Gradio 算法实验工作台"
        ),
        code_cell(
            f'''#@title Cell 1: Unpack heightvision_core & Probe Colab GPU Environment
import base64, io, json, os, sys, zipfile
from pathlib import Path

PROJECT_DIR = Path("/content/heightvision_ai")
PROJECT_DIR.mkdir(parents=True, exist_ok=True)

BUNDLE_B64 = """
{bundle_b64_lines}
""".replace("\\n", "").strip()

with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64)), "r") as zf:
    zf.extractall(PROJECT_DIR)

os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from heightvision_core.gpu.engine import probe_hardware
hw = probe_hardware()
print("=== HeightVision Phase 01 — Colab Environment Probe ===")
print(json.dumps(hw, indent=2, ensure_ascii=False))
''',
            form_collapsed=True,
        ),
        code_cell(
            '''# Cell 2: Install vision research stack on Colab Cloud VM (zero local disk usage!)
import subprocess, sys

pkgs = [
    "ultralytics>=8.3.50",
    "timm>=1.0.9",
    "rtmlib>=0.0.13",
    "onnx>=1.16.0",
    "onnxruntime-gpu>=1.18.0",
    "gradio>=4.44.0",
    "reportlab>=4.2.0",
    "pytest>=8.0.0",
]
print("Installing Colab GPU vision stack...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkgs)
print("Installation complete.")

# Re-probe hardware after package install
from heightvision_core.gpu.engine import probe_hardware
import json
hw_post = probe_hardware()
Path("reports").mkdir(exist_ok=True)
Path("reports/colab_hardware_probe.json").write_text(json.dumps(hw_post, indent=2, ensure_ascii=False), encoding="utf-8")
print("CUDA Available:", hw_post["cuda_available"], "| GPU:", hw_post["gpu_name"], "| VRAM(MB):", hw_post["gpu_vram_total_mb"])
print("Ultralytics:", hw_post["ultralytics_version"], "| Transformers:", hw_post["transformers_version"], "| ORT:", hw_post["onnxruntime_providers"])
'''
        ),
        code_cell(
            '''# Cell 3: Run full automated pytest verification suite on Colab
import subprocess, sys
ret = subprocess.run([sys.executable, "-m", "pytest", "-v", "heightvision_core/tests/test_core_modules.py"], capture_output=True, text=True)
print(ret.stdout)
if ret.returncode != 0:
    print(ret.stderr)
    raise RuntimeError(f"Pytest failed with exit code {ret.returncode}")
print("ALL AUTOMATED UNIT TESTS PASSED ON COLAB!")
'''
        ),
        code_cell(
            '''# Cell 4: Download real public human photographs (unlabeled real-world test set) & build calibrated 3D real-subject benchmark
import json, urllib.request
from pathlib import Path
import cv2
import numpy as np

from heightvision_core.dataset.catalog import export_dataset_research_json
from heightvision_core.dataset.manager import HeightDatasetRecord
from heightvision_core.detection.detector import PersonDetector
from heightvision_core.segmentation.segmenter import PersonSegmenter
from scripts.benchmark_builder import build_calibrated_real_subject_benchmark

DATA_DIR = Path("data")
REAL_DIR = DATA_DIR / "real_public_photos"
CAL_DIR = DATA_DIR / "calibrated_real_subject_bench"
REAL_DIR.mkdir(parents=True, exist_ok=True)
CAL_DIR.mkdir(parents=True, exist_ok=True)

export_dataset_research_json(DATA_DIR / "dataset_research_catalog.json")

# Real public human photos from official Ultralytics bundled ASSETS / CDN (honestly marked actual_height_cm=None)
from ultralytics.utils import ASSETS
real_sources = {
    "real_bus_multiperson.jpg": (Path(ASSETS) / "bus.jpg", "https://ultralytics.com/images/bus.jpg"),
    "real_zidane_sport.jpg": (Path(ASSETS) / "zidane.jpg", "https://ultralytics.com/images/zidane.jpg"),
}

real_images = {}
for fname, (local_asset, url) in real_sources.items():
    dst = REAL_DIR / fname
    if not dst.exists():
        if local_asset.is_file():
            dst.write_bytes(local_asset.read_bytes())
        else:
            urllib.request.urlretrieve(url, dst)
    img = cv2.imread(str(dst))
    if img is not None:
        real_images[fname] = img
        print(f"Loaded real photo {fname}: shape={img.shape}")

# Extract real full-body human cutouts from real_bus_multiperson.jpg using YOLO11m-seg for calibrated 3D pinhole benchmark
det_extract = PersonDetector("yolo11m", device="auto", allow_fallback=False)
seg_extract = PersonSegmenter("yolo11m_seg", device="auto", allow_fallback=False)

cutouts = []
bus_img = real_images["real_bus_multiperson.jpg"]
det_res = det_extract.detect(bus_img)
seg_res = seg_extract.segment(bus_img, det_res.boxes)
for idx, (box, mask, sres) in enumerate(zip(det_res.boxes, seg_res.masks, seg_res.results)):
    # Pick well-separated standing people (not heavily cropped)
    if box.height >= 260 and box.height / max(1.0, box.width) >= 1.6 and mask.sum() > 8000:
        cutouts.append((f"real_subject_{idx+1}", bus_img.copy(), mask.copy()))
print(f"Extracted {len(cutouts)} real human subjects from real photograph for calibrated 3D metrology benchmark.")
assert len(cutouts) >= 2, "Need at least 2 real standing person cutouts from real photo."

cal_mgr = build_calibrated_real_subject_benchmark(cutouts, CAL_DIR)

# Also register untouched real photos with actual_height_cm=None (strictly excluded from accuracy MAE/RMSE!)
for fname, img in real_images.items():
    h, w = img.shape[:2]
    cal_mgr.add_record(
        HeightDatasetRecord(
            image_id=Path(fname).stem,
            person_id=f"unlabeled_{Path(fname).stem}",
            actual_height_cm=None,  # HONEST: true physical height unknown!
            body_pose="mixed_real_scene",
            occlusion_level="moderate",
            image_resolution=[w, h],
            measurement_condition="real_world_unlabeled_photo",
            image_path=str(REAL_DIR / fname),
            split="unassigned",
            data_source="ultralytics_coco_public_sample",
            license="COCO / Public Sample",
            annotation_basis="unlabeled_visual_validation_only",
        )
    )

cal_mgr.save_json(DATA_DIR / "heightvision_phase01_dataset.json")
cal_mgr.save_sqlite(DATA_DIR / "heightvision_phase01_dataset.db")
print("Dataset summary:", json.dumps(cal_mgr.summary(), indent=2, ensure_ascii=False))
'''
        ),
        code_cell(
            '''# Cell 5: Real Multi-Model Benchmark on Colab Cloud GPU
# Compares: YOLO11n, YOLO11m, RT-DETR-L | YOLO11n-seg, YOLO11m-seg, SAM2-t | YOLO11n-pose, YOLO11m-pose, RTMPose-m, ViTPose-base | Depth Anything V2 Small/Base
import json, time
from pathlib import Path
import cv2
import numpy as np

from heightvision_core.detection.detector import PersonDetector, benchmark_detectors
from heightvision_core.segmentation.segmenter import PersonSegmenter, compute_mask_iou, compute_mask_dice
from heightvision_core.pose.pose_estimator import PoseEstimator, benchmark_pose_models
from heightvision_core.depth.depth_estimator import DepthEstimator

bench_imgs = [
    cv2.imread("data/real_public_photos/real_bus_multiperson.jpg"),
    cv2.imread("data/real_public_photos/real_zidane_sport.jpg"),
    cv2.imread("data/calibrated_real_subject_bench/cal_01_standing_a4.jpg"),
    cv2.imread("data/calibrated_real_subject_bench/cal_02_standing_ruler.jpg"),
    cv2.imread("data/calibrated_real_subject_bench/cal_14_multiperson_diff_depth.jpg"),
]
bench_imgs = [im for im in bench_imgs if im is not None]

print("\\n[1/4] Benchmarking Detection Models (YOLO11n, YOLO11m, RT-DETR-L)...")
det_bench = benchmark_detectors(bench_imgs, ["yolo11n", "yolo11m", "rtdetr_l"], device="auto")
print(json.dumps(det_bench, indent=2, ensure_ascii=False))

# Shared reference boxes from yolo11m for fair segmentation & pose model comparison
ref_det = PersonDetector("yolo11m", device="auto", allow_fallback=False)
shared_boxes = [ref_det.detect(im).boxes for im in bench_imgs]

print("\\n[2/4] Benchmarking Segmentation Models (YOLO11n-seg, YOLO11m-seg, SAM2-t)...")
seg_bench = {}
seg_masks_by_model = {}
for sname in ["yolo11n_seg", "yolo11m_seg", "sam2_t"]:
    try:
        seg = PersonSegmenter(sname, device="auto", allow_fallback=False)
        if bench_imgs and shared_boxes[0]:
            seg.segment(bench_imgs[0], shared_boxes[0])  # warmup
        lats, vrams, areas = [], [], []
        all_masks = []
        for im, boxes in zip(bench_imgs, shared_boxes):
            out = seg.segment(im, boxes)
            lats.append(out.latency_ms)
            vrams.append(out.peak_vram_mb)
            all_masks.append(out.masks)
            areas.extend([r.mask_area_px for r in out.results])
        seg_masks_by_model[sname] = all_masks
        seg_bench[sname] = {
            "status": "ok",
            "backend": seg.backend,
            "device": seg.device,
            "mean_latency_ms": round(float(np.mean(lats)), 2),
            "max_vram_mb": round(float(np.max(vrams)), 2),
            "mean_mask_area_px": round(float(np.mean(areas)), 1) if areas else 0.0,
        }
    except Exception as exc:
        seg_bench[sname] = {"status": "unavailable", "error": str(exc)}

# Compute cross-model segmentation agreement (IoU & Dice vs SAM2-t as high-res boundary reference)
if "sam2_t" in seg_masks_by_model:
    for sname, mlists in seg_masks_by_model.items():
        if sname == "sam2_t":
            continue
        ious, dices = [], []
        for ml_a, ml_b in zip(mlists, seg_masks_by_model["sam2_t"]):
            for ma, mb in zip(ml_a, ml_b):
                ious.append(compute_mask_iou(ma, mb))
                dices.append(compute_mask_dice(ma, mb))
        seg_bench[sname]["agreement_vs_sam2_iou"] = round(float(np.mean(ious)), 4) if ious else None
        seg_bench[sname]["agreement_vs_sam2_dice"] = round(float(np.mean(dices)), 4) if dices else None
print(json.dumps(seg_bench, indent=2, ensure_ascii=False))

print("\\n[3/4] Benchmarking Pose Models (YOLO11n-pose, YOLO11m-pose, RTMPose-m, ViTPose-base)...")
pose_bench = benchmark_pose_models(bench_imgs, shared_boxes, ["yolo11n_pose", "yolo11m_pose", "rtmpose_m", "vitpose_base"], device="auto")
print(json.dumps(pose_bench, indent=2, ensure_ascii=False))

print("\\n[4/4] Benchmarking Depth Models (Depth Anything V2 Small vs Base)...")
depth_bench = {}
for dname in ["depth_anything_v2_small", "depth_anything_v2_base"]:
    try:
        dep = DepthEstimator(dname, device="auto", allow_fallback=False)
        dep.predict_depth_map(bench_imgs[0])  # warmup
        lats, vrams = [], []
        for im in bench_imgs:
            b = dep.predict_depth_map(im)
            lats.append(b.latency_ms)
            vrams.append(b.peak_vram_mb)
        depth_bench[dname] = {
            "status": "ok",
            "backend": dep.backend,
            "device": dep.device,
            "mean_latency_ms": round(float(np.mean(lats)), 2),
            "max_vram_mb": round(float(np.max(vrams)), 2),
        }
    except Exception as exc:
        depth_bench[dname] = {"status": "unavailable", "error": str(exc)}
print(json.dumps(depth_bench, indent=2, ensure_ascii=False))

model_benchmark_report = {
    "detection": det_bench,
    "segmentation": seg_bench,
    "pose": pose_bench,
    "depth": depth_bench,
}
Path("reports/colab_model_benchmarks.json").write_text(
    json.dumps(model_benchmark_report, indent=2, ensure_ascii=False), encoding="utf-8"
)
'''
        ),
        code_cell(
            '''# Cell 6: Full End-to-End Pipeline Evaluation (All Scenarios + MAE/RMSE/P90/P95 + Manual Adjustment + Multi-View + PDF)
import json
from pathlib import Path
import cv2
import numpy as np

from heightvision_core.dataset.manager import HeightDatasetManager
from heightvision_core.evaluation.evaluator import EvaluationSample, HeightEvaluationEngine, compute_detection_map
from heightvision_core.measurement.height_engine import measure_multiview_triangulation
from heightvision_core.pipeline import HeightVisionPipeline
from heightvision_core.schemas import BBox
from heightvision_core.visualization.pdf_report import generate_measurement_pdf
from heightvision_core.visualization.renderer import LayerConfig, render_multilayer_overlay

pipe = HeightVisionPipeline(
    detector_model="yolo11m",
    secondary_detector="rtdetr_l",
    segmenter_model="sam2_t",
    pose_model="yolo11m_pose",
    depth_model="depth_anything_v2_small",
    device="auto",
    allow_fallback=True,
    runtime_mode="colab_cloud_gpu",
)

ds = HeightDatasetManager.load_json("data/heightvision_phase01_dataset.json")
eval_samples = []
detailed_outputs = []
gt_boxes_all = []
pred_boxes_all = []

# Deduplicate by image_id for inference, then match persons
by_img = {}
for rec in ds.records:
    by_img.setdefault(rec.image_id, []).append(rec)

for img_id, recs in by_img.items():
    img = cv2.imread(recs[0].image_path)
    if img is None:
        continue
    ref_spec = None
    if recs[0].reference_object and recs[0].reference_corners_xy and recs[0].reference_size:
        # Provide user-confirmed reference spec when corners exist in benchmark manifest;
        # ALSO test auto-detection on A4 & checkerboard separately below!
        if img_id not in ("cal_01_standing_a4", "cal_03_standing_checker"):
            ref_spec = {
                "object_type": recs[0].reference_object,
                "corners_xy": recs[0].reference_corners_xy,
                "known_height_cm": recs[0].reference_size["height_cm"],
                "known_width_cm": recs[0].reference_size["width_cm"],
            }

    artifacts = pipe.analyze_with_artifacts(
        image_bgr=img,
        image_id=img_id,
        user_reference=ref_spec,
        camera_intrinsics=recs[0].camera_intrinsics,
        enable_auto_reference=(recs[0].reference_object is not None),
        enable_door_frame=(recs[0].reference_object == "door_frame"),
    )
    fr = artifacts.frame_result
    detailed_outputs.append(fr.to_dict())

    # Save visual overlay & PDF for key scenarios
    if img_id in ("cal_01_standing_a4", "cal_14_multiperson_diff_depth", "real_bus_multiperson"):
        ov = render_multilayer_overlay(img, artifacts, LayerConfig(show_perspective=True))
        cv2.imwrite(f"reports/overlay_{img_id}.jpg", ov)
    if img_id == "cal_14_multiperson_diff_depth":
        generate_measurement_pdf(img, artifacts, "reports/heightvision_colab_report.pdf")

    # Detection mAP tracking for labeled calibrated benchmark images
    if recs[0].has_ground_truth_height():
        gts = []
        for r in recs:
            meta = json.loads(r.notes) if r.notes else {}
            if "gt_bbox_xyxy" in meta:
                gb = meta["gt_bbox_xyxy"]
                gts.append(BBox(gb[0], gb[1], gb[2], gb[3], 1.0))
        if gts:
            gt_boxes_all.append(gts)
            pred_boxes_all.append(artifacts.boxes)

    # Match predicted persons to records (left-to-right sorted)
    for idx, rec in enumerate(recs):
        p_out = fr.persons[idx] if idx < len(fr.persons) else None
        is_good = (rec.measurement_condition or "").startswith("calibrated_good")
        eval_samples.append(
            EvaluationSample(
                image_id=img_id,
                person_id=rec.person_id,
                predicted_height_cm=p_out.estimated_height_cm if p_out else None,
                actual_height_cm=rec.actual_height_cm,  # None for real public photos -> strictly excluded!
                prediction_interval_cm=p_out.prediction_interval_cm if p_out else None,
                measurement_mode=p_out.measurement_mode if p_out else "rejected",
                measurement_condition=rec.measurement_condition or "unspecified",
                body_pose=rec.body_pose or "unknown",
                occlusion_level=rec.occlusion_level or "none",
                reference_object=rec.reference_object,
                quality_grade=(p_out.measurement_quality or {}).get("grade", "unknown") if p_out else "unreliable",
                latency_ms=fr.total_processing_time_ms,
                is_calibrated_good_condition=is_good,
            )
        )

det_map = compute_detection_map(pred_boxes_all, gt_boxes_all) if gt_boxes_all else None
eval_report = HeightEvaluationEngine().evaluate(eval_samples, detection_eval=det_map)

# Manual adjustment before-vs-after verification on cal_01_standing_a4
img01 = cv2.imread("data/calibrated_real_subject_bench/cal_01_standing_a4.jpg")
rec01 = by_img["cal_01_standing_a4"][0]
auto_res = pipe.analyze(img01, image_id="cal_01_auto", camera_intrinsics=rec01.camera_intrinsics)
auto_p = auto_res.persons[0]
meta01 = json.loads(rec01.notes)
manual_res = pipe.analyze(
    img01,
    image_id="cal_01_manual",
    camera_intrinsics=rec01.camera_intrinsics,
    manual_overrides={
        "person_001": {
            "head_top": meta01["gt_head_top_xy"],
            "left_foot": meta01["gt_foot_bottom_xy"],
            "right_foot": meta01["gt_foot_bottom_xy"],
        }
    },
)
manual_p = manual_res.persons[0]
manual_check = {
    "ground_truth_cm": rec01.actual_height_cm,
    "auto_estimated_cm": auto_p.estimated_height_cm,
    "manual_adjusted_cm": manual_p.estimated_height_cm,
    "auto_abs_err_cm": round(abs((auto_p.estimated_height_cm or 0) - rec01.actual_height_cm), 2),
    "manual_abs_err_cm": round(abs((manual_p.estimated_height_cm or 0) - rec01.actual_height_cm), 2),
}

# Multi-view 3D triangulation verification (Mode B)
import math
K_mv = np.array([[1050.0, 0.0, 640.0], [0.0, 1050.0, 480.0], [0.0, 0.0, 1.0]])
X_foot, X_head = np.array([0.0, 0.0, 4.0]), np.array([0.0, 1.782, 4.0])
mv_views = []
for cam_pos, yaw in [(np.array([-1.3, 1.4, 0.0]), -18.0), (np.array([1.3, 1.4, 0.0]), 18.0)]:
    r = math.radians(yaw)
    R = np.diag([1.0, -1.0, 1.0]) @ np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]])
    t = (-R @ cam_pos).reshape(3, 1)
    P = K_mv @ np.hstack([R, t])
    ph = P @ np.append(X_head, 1.0)
    pf = P @ np.append(X_foot, 1.0)
    mv_views.append({"K": K_mv, "R": R, "t": t, "head_top_xy": (ph[:2] / ph[2]).tolist(), "foot_bottom_xy": (pf[:2] / pf[2]).tolist()})
mv_out = measure_multiview_triangulation(mv_views).to_section6_dict()

print("\\n=== PHASE 01 COLAB ACCURACY EVALUATION REPORT ===")
print(json.dumps(eval_report, indent=2, ensure_ascii=False))
print("\\n=== MANUAL KEYPOINT CORRECTION DELTA ===")
print(json.dumps(manual_check, indent=2, ensure_ascii=False))
print("\\n=== MULTI-VIEW 3D TRIANGULATION (GT=178.20cm) ===")
print(json.dumps(mv_out, indent=2, ensure_ascii=False))

summary_bundle = {
    "evaluation": eval_report,
    "manual_correction_verification": manual_check,
    "multiview_verification": mv_out,
    "sample_section6_outputs": [
        {
            "image_id": d["image_id"],
            "person_count": d["person_count"],
            "total_processing_time_ms": d["total_processing_time_ms"],
            "persons_section6": [
                {k: p[k] for k in ["person_id", "measurement_mode", "estimated_height_cm", "prediction_interval_cm", "confidence", "head_top", "foot_bottom", "warnings"]}
                for p in d["persons"]
            ],
            "multi_person_comparison": d["multi_person_comparison"],
            "shooting_guidance_suitable": (d["shooting_guidance"] or {}).get("image_suitable"),
        }
        for d in detailed_outputs
    ],
}
Path("reports/colab_evaluation_summary.json").write_text(
    json.dumps(summary_bundle, indent=2, ensure_ascii=False), encoding="utf-8"
)
'''
        ),
        code_cell(
            '''# Cell 7: Model ONNX Export, Version Registry & Consolidated Cloud Results Artifact
import json
from pathlib import Path
from ultralytics import YOLO
from heightvision_core.gpu.engine import ModelVersionRegistry, export_torch_model_onnx

yolo_n = YOLO("yolo11n.pt")
onnx_meta = export_torch_model_onnx(yolo_n, (1, 3, 640, 640), "reports/yolo11n_heightvision.onnx", opset=17)
print("ONNX Export Result:", json.dumps(onnx_meta, indent=2))

reg = ModelVersionRegistry("reports/model_version_registry.json")
reg.register("yolo11n_det", "detection", "11.0", "ultralytics/onnx", "dual_gpu", onnx_meta.get("path"), onnx_meta)
reg.register("yolo11m_det", "detection", "11.0", "ultralytics", "colab_cloud_gpu")
reg.register("rtdetr_l_det", "detection", "1.0", "ultralytics", "colab_cloud_gpu")
reg.register("sam2_t_seg", "segmentation", "2.0-tiny", "ultralytics_sam2", "colab_cloud_gpu")
reg.register("yolo11m_pose", "pose", "11.0", "ultralytics", "colab_cloud_gpu")
reg.register("depth_anything_v2_small", "depth", "v2-small", "huggingface", "dual_gpu")

consolidated = {
    "hardware": json.loads(Path("reports/colab_hardware_probe.json").read_text(encoding="utf-8")),
    "model_benchmarks": json.loads(Path("reports/colab_model_benchmarks.json").read_text(encoding="utf-8")),
    "evaluation_bundle": json.loads(Path("reports/colab_evaluation_summary.json").read_text(encoding="utf-8")),
    "onnx_export": onnx_meta,
    "pdf_report_exists": Path("reports/heightvision_colab_report.pdf").is_file(),
    "pdf_report_bytes": Path("reports/heightvision_colab_report.pdf").stat().st_size if Path("reports/heightvision_colab_report.pdf").is_file() else 0,
}
Path("reports/COLAB_FINAL_RESULTS.json").write_text(json.dumps(consolidated, indent=2, ensure_ascii=False), encoding="utf-8")
print("=== COLAB_FINAL_RESULTS_BEGIN ===")
print(json.dumps(consolidated, ensure_ascii=False))
print("=== COLAB_FINAL_RESULTS_END ===")
'''
        ),
        code_cell(
            '''# Cell 8 (Optional): Launch Interactive Gradio Experimental Workbench
# Set LAUNCH_WORKBENCH = True to start a live shareable Gradio UI on Colab GPU
LAUNCH_WORKBENCH = False
if LAUNCH_WORKBENCH:
    from heightvision_core.visualization.workbench import build_gradio_workbench
    demo = build_gradio_workbench()
    demo.launch(share=True, debug=False)
else:
    print("Gradio workbench ready! Set LAUNCH_WORKBENCH = True and re-run this cell to open live UI.")
'''
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
        },
        "cells": cells,
    }
    output_ipynb.parent.mkdir(parents=True, exist_ok=True)
    output_ipynb.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return output_ipynb


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = build_notebook(root, root / "notebooks" / "HeightVision_Phase01_Colab.ipynb")
    print(f"Generated Colab notebook: {out} ({out.stat().st_size / 1024:.1f} KB)")
