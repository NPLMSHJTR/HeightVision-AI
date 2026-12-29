<div align="center">

# HeightVision AI — Professional AI Computer Vision Human Height Measurement Engine

[简体中文](README.md) | **English**

[![Status](https://img.shields.io/badge/Status-Experimental-orange)](reports/phase04_open_issues.md)
[![Version](https://img.shields.io/badge/Tag-v0.4.0--experimental-yellow)](https://github.com/NPLMSHJTR/HeightVision-AI/releases/tag/v0.4.0-experimental)
[![Tests](https://img.shields.io/badge/Unit_Tests-64%2F64_Passed-brightgreen)](heightvision_core/tests/)
[![Python](https://img.shields.io/badge/Python-3.11_%7C_3.12-blue)](.github/workflows/ci.yml)
[![Compute](https://img.shields.io/badge/Compute-RTX_4060_Zero--Leak_%7C_Colab_T4_%7C_CPU-blueviolet)](docs/WINDOWS_DEPLOYMENT.md)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

</div>

> [!WARNING]
> **Experimental Pre-Release Disclosure (`v0.4.0-experimental` — NOT Production Ready)**  
> HeightVision AI has completed **Phase 04 (Real-World Ground Truth Infrastructure, Scenario-Adaptive Localization, Multi-View Bundle Adjustment & Reliability Calibration)**, while maintaining full scientific transparency on open gaps:
> 1. **Domain 2 (Real-Photo Calibrated Mode A) currently has `n = 0` samples**: across an audit of 18 public datasets, none freely provides real RGB photographs + independent stadiometer ground truth + camera intrinsics/physical reference without manual academic approval. We ship a complete self-capture protocol, `ground_truth_schema.json`, and `GroundTruthCaptureKit`, and **never present synthetic 3D pinhole results (MAE `2.003–2.218 cm`) or SMPL meshes as real-photo Mode A stadiometer accuracy**;
> 2. **Head-Top / Foot-Bottom P95 ≤ 10 px is NOT yet met**: at `1280×960`, Group A head P95 is `17.14 px` and foot P95 is `41.85 px` (all 23 scenes: `61.22 / 53.41 px`). We deliver the local offline `HeightVisionAnnotationTool` to build a 200+ double-blind human-annotated pixel ground-truth set for targeted fine-tuning;
> 3. **Real-Photo Mode B (Uncalibrated Visual Estimation)**: on 21 real adults (`UniqueData`, 19 measured / 2 cropped cleanly rejected), strict `person_id`-grouped 5-fold OOF calibration achieves **`6.866 cm` MAE** (zero-target-fit fusion baseline: `10.695 cm`), and every Mode B output remains explicitly labeled **`LOW_CONFIDENCE_ESTIMATE`** (`suitable_for_actual_measurement = false`).

---

## 1. 🎮 System Requirements (PC-Game-Style Hardware Tiers)

To help any developer or researcher immediately see what runs smoothly on their machine without OOM crashes, here are three hardware tiers verified on real devices:

| Tier | 🟢 Minimum (CPU Fallback / Audit) | 🔵 Recommended (Local Offline GPU — **RTX 4060 Verified**) | 🟣 Enthusiast / Research Full-Fusion |
|---|---|---|---|
| **Use Case** | Full **64-test suite**, ArUco/checkerboard/PnP/Criminisi/Multi-View BA geometry, and `HeightVisionAnnotationTool` | 100% offline local high-precision single/multi-person measurement & Desktop API with **0.0 MB VRAM leak** | Full detection/segmentation/depth + **RTMPose WholeBody-133 CUDA EP** fusion & 5-domain benchmarks |
| **CPU** | 4+ cores (Intel i5 / Ryzen 5 / Apple M1+) | 6+ cores (Intel i5-12400 / Ryzen 5 5600+) | 8+ cores (Intel i7 / Ryzen 7 / Cloud vCPU) |
| **RAM** | **8 GB** | **16 GB** | **32 GB** (or Cloud ≥ 12 GB RAM) |
| **GPU** | None required (CPU Fallback / Apple Silicon MPS) | **NVIDIA RTX 3060 / RTX 4060 (≥ 8 GB VRAM)** | **RTX 4080 / 4090 (16–24 GB)** or Cloud **Tesla T4 / L4** |
| **Verified Benchmark** | Windows / Linux / macOS CPU (64 tests in ~6s) | **RTX 4060 8GB**: `2770 MB` stack (3 cycles) & `5212 MB` w/ RTMPose budget (2 cycles) → **`0.0 MB` drift**, FP16 diff `0.0024` | **Colab Pro Tesla T4 16GB**: full 5-domain eval + `4352 MB` 3-cycle leak test → **`0.0 MB` drift** |
| **Software** | Python 3.11 / 3.12 + NumPy / OpenCV | Windows 10/11 or Linux + CUDA 12.x + PyTorch CUDA | CUDA 12.x/13.0 + PyTorch CUDA + `onnxruntime-gpu` |
| **Disk Space** | ~1.5 GB | ~4–6 GB (including model caches) | ~8–12 GB (full model zoo + evaluation assets) |

### ☁️ Low-Spec Laptop or No Dedicated NVIDIA GPU? Use Free Cloud GPUs!

If your machine has integrated graphics, < 8 GB VRAM, or limited disk space, we strongly recommend running the repository on cloud GPUs:

1. **Google Colab (Recommended, Zero Local Disk Usage)**: Free tier includes **NVIDIA Tesla T4 (16 GB VRAM)**; Colab Pro offers L4/A100. Open [`notebooks/phase04/01_phase04_full_evaluation.ipynb`](notebooks/phase04/01_phase04_full_evaluation.ipynb), select a GPU runtime, and press `Ctrl+F9` to reproduce the full evaluation end-to-end;
2. **Kaggle Notebooks (Free Alternative)**: ~30 hours/week of free **Tesla T4 × 2 / P100 GPU** quota;
3. **Lightning AI / AutoDL / Cloud GPU Instances**: Pay-as-you-go 16–24 GB GPUs for larger batch experiments.

> [!NOTE]
> **🔒 Privacy & Colab Account Isolation Notice**  
> Public Colab links in this repository only point to open-source GitHub code. **When any visitor opens a Colab notebook, Google launches a brand-new, isolated temporary VM under the visitor's own Google account and quota** — it has **zero access** to the repository author's (or anyone else's) Google account, Google Drive, or local files. Likewise, both `HeightVisionDesktopAPI` and `HeightVisionAnnotationTool` default to **100% local offline execution** and never upload private photos without explicit authorization.

---

## 2. 🗺️ Phased Engineering Evolution (Phase 01 → Phase 04)

HeightVision AI was built through **six disciplined R&D iterations** (*Design → Implement → Cloud GPU Benchmark → Forensic Audit → Root-Cause Fix → Independent Revalidation*; see full chronicle in **[docs/PHASE_ROADMAP.md](docs/PHASE_ROADMAP.md)**):

| Phase | Tag / Milestone | Core Breakthroughs & Forensic Fixes | Key Reports & Notebooks |
|---|---|---|---|
| **Phase 01** | `phase01-baseline` | 15-module core engine, 5 public dataset profiles, Gradio workbench; honestly exposed 50% uncalibrated interval coverage | [Phase 01 Colab](notebooks/HeightVision_Phase01_Colab.ipynb) · [Audit JSON](reports/phase01_reaudit/phase01_reaudit_summary.json) |
| **Phase 02** | Audit & Stress Suite | `YOLO11m + RT-DETR-L` WBF, two-stage `SAM 2`, `ViTPose` SmartPoseRouter, 17 stress scenarios; **uncovered 3 deep geometry/selection bugs** | [Code Audit](reports/phase02_code_audit_report.md) · [Phase 02 vs 01](reports/phase02_vs_phase01_comparison.md) |
| **Phase 02.1** | `v0.2.1-experimental` | Grounding contract (`is_grounded_on_floor`), fixed homography tilt signs, attribute-driven `PersonSampleSelector` (3D MAE `23.63 → 7.67 cm`) | [Phase 02.1 PDF](reports/phase02_1_cloud_run/phase02_1_final_evaluation_report.pdf) |
| **Phase 02.2** | `v0.2.2-experimental` | 3-way depth cross-validation (`t17` elevated step 100% blocked), proven RTMPose CUDA `13.31×` speedup, first isolated real-photo domain | [Phase 02.2 PDF](reports/phase02_2_cloud_run/phase02_2_final_evaluation_report.pdf) · [4-Stage Comparison](reports/phase02_2_four_stage_comparison.md) |
| **Phase 03** | `v0.3.0-experimental` | RTMPose WholeBody-133 CUDA fusion (`101.39 ms`, `0.0000 px`), `RealWorldGeometryEngine`, live AWS S3 Amazon BodyM audit (`n=2,505`), 3D MAE `2.531 cm` | [Phase 03 PDF](reports/phase03_full_evaluation_report.pdf) · [12 Modular NBs](notebooks/phase03/) |
| **Phase 04** *(Current)* | **`v0.4.0-experimental`** | **18-field `ground_truth_schema.json` + `GroundTruthCaptureKit`; offline HTML5 `HeightVisionAnnotationTool` (dual-annotator κ/IoU/px QA); 14-scenario head/foot (`t07` below-knee occlusion 100% rejected, high-heel FP `9→2/21`); 9-factor Mode A error propagation; Mode B pediatric OOD guard + 5-variant `person_id`-isolated ablation (`6.866 cm` OOF MAE); pure-NumPy Huber-LM Multi-View Bundle Adjustment + strict unscaled-SfM rejection; 8-factor PAVA isotonic `MeasurementReliabilityEngine` + `HeightVisionDesktopAPI` + RTX 4060/T4 zero-leak proof + 64/64 tests** | **[Phase 04 PDF](reports/phase04_full_evaluation_report.pdf)** · **[5-Domain Comparison](reports/phase04_cross_domain_comparison.md)** · **[Phase 04 Colab](notebooks/phase04/01_phase04_full_evaluation.ipynb)** |

---

## 3. 📊 Phase 04 Five-Domain Strictly Isolated Benchmarks (Tesla T4 + RTX 4060)

> Strict invariant: **`cross_domain_combined_mae_cm = null`** — synthetic 3D and real-photograph errors are **never** averaged together. Every number is recomputed 1-to-1 from [`PHASE04_FINAL_RESULTS.json`](reports/phase04_cloud_run/PHASE04_FINAL_RESULTS.json) and raw CSVs.

| Isolated Domain | Total | Measured / Rejected | MAE (cm) | RMSE (cm) | Median AE | P95 (cm) | Mean Bias | 95% Coverage | Status & Scientific Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Domain 1: Synthetic 3D Pinhole (Overall)** | 23 | 17 / 6 | **2.218** | **3.073** | 1.770 | **5.350** | -2.146 | **94.1%** | `-12.4%` MAE vs Phase 03; coverage near 95% |
| ├─ *Group A Complete Standing Well-Calibrated* | 7 | 6 / 1 | **2.003** | **2.294** | 1.620 | 3.805 | -2.003 | 83.3% | **Meets ≤3 / ≤5 cm synthetic target** |
| └─ *Calibrated Good Subset* | 8 | 7 / 1 | **2.170** | **2.439** | 1.800 | 3.961 | -2.170 | 85.7% | **Meets ≤3 / ≤5 cm synthetic target** |
| **Domain 2: Real-Photo Mode A (Calibrated)** | **0** | 0 / 0 | N/A | N/A | N/A | N/A | N/A | N/A | Pending consented capture / academic approval |
| **Domain 3: Real-Photo Mode B (`UniqueData` Fusion)** | 21 | 19 / 2 | **10.695** | 12.449 | 8.480 | 22.663 | +8.656 | 73.7% | Zero target-domain fit (`LOW_CONFIDENCE`) |
| └─ *5-Fold `person_id`-Isolated OOF Calibration* | 21 | 19 / 2 | **6.866** | **9.284** | 5.010 | 17.924 | **-0.012** | **94.7%** | Zero subject leakage (small-N exploratory) |
| **Domain 4: Multi-View Mode C (10 BA Scenarios)** | 10 | 9 / 1 | **1.558** *(8 clean/drop: 0.279)* | 3.943 | — | 7.314 | — | 88.9% *(8 cases: 100%)* | **Unscaled SfM 100% rejected**; 2-cam epipolar motion edge case documented |
| **Domain 5: Complex Pose & Occlusion Stress** | 6 | 1 / 5 | **0.920** | **0.920** | 0.920 | 0.920 | -0.920 | **100.0%** | **5/5 fatal cases (`t07` below-knee & `t17` step) rejected** |

- **Rejection Safety Matrix (`n=23`)**: **100.0% Correct Rejection (`6/6`)**, **0.0% False Pass (`0/6`)**, **0.0% False Rejection on Valid Samples (`0/17`)**.
- **Dual-GPU Zero-Leak Proof**: Local **Windows 11 + RTX 4060 8GB** (`2770 MB` 4-model stack × 3 cycles & `5212 MB` w/ RTMPose budget × 2 cycles) and **Colab Tesla T4 16GB** (`4352 MB` × 3 cycles) all verified **`0.0 MB` net VRAM drift**.

---

## 4. 📑 Phase 04 Deliverables & Quick Start

- **3-Page High-DPI Evaluation PDF**: [reports/phase04_full_evaluation_report.pdf](reports/phase04_full_evaluation_report.pdf)
- **Full 13 Phase 04 Reports**: [Initial Audit](reports/phase04_initial_audit.md) · [Architecture](reports/phase04_architecture.md) · [Ground-Truth Protocol](reports/phase04_ground_truth_protocol.md) · [Mode A Dataset Audit](reports/phase04_real_mode_a_dataset_report.md) · [Annotation Tool](reports/phase04_annotation_tool_report.md) · [14-Scenario Head/Foot](reports/phase04_head_foot_localization_report.md) · [Mode A Error Prop](reports/phase04_mode_a_geometry_report.md) · [Mode B Generalization](reports/phase04_mode_b_generalization_report.md) · [Mode C Multi-View](reports/phase04_mode_c_multiview_report.md) · [Reliability & Zero-Leak](reports/phase04_reliability_report.md) · [5-Domain Comparison](reports/phase04_cross_domain_comparison.md) · [Open Issues](reports/phase04_open_issues.md)
- **Raw Single-Source Evidence**: [PHASE04_FINAL_RESULTS.json](reports/phase04_cloud_run/PHASE04_FINAL_RESULTS.json) · [synthetic_3d.csv](reports/phase04_cloud_run/phase04_synthetic_3d_per_sample.csv) · [real_photo_mode_b.csv](reports/phase04_cloud_run/phase04_real_photo_mode_b_per_sample.csv) · [multiview_mode_c.csv](reports/phase04_cloud_run/phase04_multiview_mode_c_per_sample.csv) · [RTX 4060 Verify](reports/phase04_local_rtx4060_verify.json)

```bash
# 1. Clone & run all 64 unit, geometry, annotation, multiview & reliability tests (~6s on any CPU)
git clone https://github.com/NPLMSHJTR/HeightVision-AI.git
cd HeightVision-AI
pip install -r requirements.txt
python -B -m pytest -v -p no:cacheprovider heightvision_core/tests/

# 2. Export zero-dependency offline HTML5 manual annotation workbench
python -c "from heightvision_core.annotation import build_standalone_html_annotator; build_standalone_html_annotator('annotator.html')"

# 3. Generate printable ArUco & checkerboard calibration targets
python -c "from heightvision_core.dataset import GroundTruthCaptureKit; GroundTruthCaptureKit.generate_aruco_calibration_sheet('aruco_sheet.png'); GroundTruthCaptureKit.generate_checkerboard_pattern('checkerboard.png')"

# 4. Run local NVIDIA CUDA simultaneous VRAM & zero-leak verification
python scripts/verify_rtx4060_vram_and_leaks.py
```

- **Windows Deployment & RTX Guide**: [docs/WINDOWS_DEPLOYMENT.md](docs/WINDOWS_DEPLOYMENT.md)
- **macOS (Apple Silicon MPS / Intel) Guide**: [docs/MACOS_COMPATIBILITY.md](docs/MACOS_COMPATIBILITY.md)
- **One-Click Google Colab Evaluation**: [`notebooks/phase04/01_phase04_full_evaluation.ipynb`](notebooks/phase04/01_phase04_full_evaluation.ipynb)
