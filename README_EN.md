<div align="center">

# HeightVision AI — Professional AI Computer Vision Human Height Measurement Engine

[简体中文](README.md) | **English**

[![Status](https://img.shields.io/badge/Status-Experimental-orange)](PHASE05_FINAL_REPORT.md)
[![Version](https://img.shields.io/badge/Tag-v0.5.0--experimental-yellow)](https://github.com/NPLMSHJTR/HeightVision-AI/releases/tag/v0.5.0-experimental)
[![Tests](https://img.shields.io/badge/Unit_Tests-75%2F75_Passed-brightgreen)](heightvision_core/tests/)
[![Python](https://img.shields.io/badge/Python-3.11_%7C_3.12-blue)](.github/workflows/ci.yml)
[![Compute](https://img.shields.io/badge/Compute-RTX_4060_441fps_%7C_Colab_T4_CUDA_12.65x_%7C_CPU-blueviolet)](docs/WINDOWS_DEPLOYMENT.md)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

</div>

> [!WARNING]
> **Experimental Pre-Release Disclosure (`v0.5.0-experimental` — NOT Production Ready)**  
> HeightVision AI has completed **Phase 05 (Real-World Validation & Precision Calibration)** while upholding strict scientific honesty:
> 1. **Domain 2 (Real-World Mode A) strictly remains `n = 0 (WAITING FOR REAL DATA)`**: collecting 30–50 real subjects with calibrated stadiometers is a field-capture goal, NEVER auto-synthesized data. We ship the full P0 GroundTruthCaptureKit & schema, **never claim synthetic 3D accuracy as real-world accuracy**, and **never pre-promise 2 cm real-photo MAE** before an independent real test set exists;
> 2. **Dual-Annotator Real Pixel Boundary Dataset remains `WAITING FOR HUMAN ANNOTATION`**: we prioritized building the P1 18-landmark dual-annotator & 3rd-party arbitration system (explicitly separating anatomical skull crown vs visible hair apex and heel/toe/outsole/ground contact vs ankle, with a 6× live pixel loupe offline UI) as the foundation for driving real-photo Head/Foot P95 ≤ 10 px;
> 3. **Real-World Mode B (Uncalibrated AI Estimation)**: on 21 real adults (`UniqueData`, 19 valid / 2 cropped safely rejected), strict `person_id`-grouped 5-fold OOF achieves **`6.866 cm` MAE** (95% Bootstrap CI **`[4.215, 10.019] cm`**, Split-Conformal ECE **`0.0268`**) and is strictly badged **`AI ESTIMATE`** — never disguised as a verified physical measurement.

---

## 1. 📊 Phase 05 Five-Domain Benchmarks & Hardware Telemetry (Inline Charts)

![Phase 05 Five-Domain & Selective Risk Curve](reports/phase05_charts/phase05_five_domain_and_risk_curve.png)

![Phase 05 Mode B Calibration & RTX 4060 Batch Performance](reports/phase05_charts/phase05_calibration_and_rtx4060_batch.png)

> Strict invariant: **`cross_domain_mae_pooled = false`** — synthetic and real-photograph MAE are **never** pooled. Identical numbers verified on both local hardware and Colab Pro Tesla T4. See **[PHASE05_FINAL_REPORT.md](PHASE05_FINAL_REPORT.md)** and [2-Page Audit PDF](reports/phase05_full_evaluation_report.pdf) *(if GitHub's online PDF iframe times out, click Download / Raw or inspect the inline PNG charts above)*.

| Isolated Domain | Status | Total | Meas / Rej | MAE (cm) | 95% Bootstrap CI | RMSE (cm) | 95% Coverage | AURC (cm) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **Domain 1: Synthetic 3D** | `EVALUATED` | 23 | 17 / 6 | **2.218** | `[1.357, 3.269]` | **3.073** | **94.12%** | **2.238** |
| **Domain 2: Real-World Mode A** | **`WAITING_FOR_REAL_DATA`** | **0** | 0 / 0 | N/A | N/A | N/A | N/A | N/A |
| **Domain 3: Real-World Mode B** *(UniqueData 5-fold OOF)* | `EVALUATED` *(AI Estimate)* | 21 | 19 / 2 | **6.866** | `[4.215, 10.019]` | **9.284** | **94.74%** | **7.419** |
| **Domain 4: Multi-View Mode C** *(Phase 05 Live)* | `EVALUATED` | 10 | 6 / 4 | **0.092** | `[0.013, 0.198]` | **0.148** | **100.0%** | **0.033** |
| **Domain 5: Occlusion & Difficult Poses** | `EVALUATED` | 6 | 1 / 5 | **0.920** | N/A (`n=1`) | **0.920** | **100.0%** | **0.920** |

---

## 2. 🎮 System Requirements (PC-Game-Style Hardware Tiers)

| Tier | 🟢 Minimum (CPU Fallback / Audit) | 🔵 Recommended (Local Offline GPU — **RTX 4060 Verified**) | 🟣 Enthusiast / Research Full-Fusion (**Colab T4 Verified**) |
|---|---|---|---|
| **Use Case** | Full **75-test suite**, 18-landmark offline annotator, 10-page Desktop Lab UI & geometry/BA engines | 100% offline local batch processing (1/10/100 imgs) & Desktop API with **0.0 MB VRAM leak** | Full neural stack + **RTMPose WholeBody-133 CUDA EP (`12.65×` speedup)** & 5-domain validation |
| **CPU** | 4+ cores (i5 / Ryzen 5 / Apple M1+) | 6+ cores (i5-12400 / Ryzen 5 5600+) | 8+ cores / Cloud vCPU |
| **RAM** | **8 GB** | **16 GB** | **32 GB** (Cloud ≥ 12 GB RAM) |
| **GPU** | None required (CPU Fallback / Apple MPS) | **NVIDIA RTX 3060 / RTX 4060 (≥ 8 GB VRAM)** | **RTX 4080 / 4090 (16–24 GB)** or **Tesla T4 / L4** |
| **Phase 05 Verified Telemetry** | Windows / Linux / macOS CPU (75 tests in `7.03s`) | **RTX 4060 8GB**: Batch 100 **`2.26 ms/img` (`441.4 img/s`)**, FP32/FP16 diff `1e-7 / 6.2e-5`, 5-cycle drift **`0.0 MB`** | **Colab T4 16GB**: ORT `1.32.0` CUDA EP RTMPose **`69.0 ms` (`12.65×`)**, 75 tests `14.03s`, 5-cycle drift **`0.0 MB`** |
| **Software** | Python 3.11 / 3.12 + NumPy / OpenCV | Windows 10/11 or Linux + CUDA 12.x + PyTorch CUDA | CUDA 12.x/13.0 + PyTorch CUDA + `onnxruntime-gpu` |

### ☁️ Low-Spec Laptop or No Dedicated NVIDIA GPU? Use Free Cloud GPUs!

1. **Google Colab (Recommended, Zero Local Disk Usage)**: Free tier provides **Tesla T4 (16 GB VRAM)**. Open [`notebooks/phase05/01_phase05_full_validation.ipynb`](notebooks/phase05/01_phase05_full_validation.ipynb), select T4 GPU, and press `Ctrl+F9` to reproduce all 75 tests, RTMPose CUDA EP `12.65×` speedup, and 5-domain evaluation;
2. **Kaggle Notebooks (Free Alternative)**: ~30 hours/week of free **Tesla T4 × 2 / P100 GPU**.

> [!NOTE]
> **🔒 Privacy & Colab Account Isolation**: Opening a public Colab notebook launches an isolated temporary VM strictly under **the visitor's own Google account and quota** — zero access to the repository author's Google Drive, account, or local machine. All capture, annotation, and desktop lab tools default to **100% local offline execution**.

---

## 3. 🗺️ Phased Engineering Evolution (Phase 01 → Phase 05)

Full history in **[docs/PHASE_ROADMAP.md](docs/PHASE_ROADMAP.md)**:

| Phase | Tag | Core Engineering Breakthroughs | Reports & Notebooks |
|---|---|---|---|
| **Phase 01–02.2** | `phase01` → `v0.2.2-experimental` | 15-module baseline → uncovered 3 geometry/selection bugs → 3-way depth cross-validation (100% `t17` guard) → first isolated real-photo domain | [Phase 02.2 PDF](reports/phase02_2_cloud_run/phase02_2_final_evaluation_report.pdf) |
| **Phase 03** | `v0.3.0-experimental` | RTMPose WholeBody-133 CUDA integration, `RealWorldGeometryEngine`, live AWS S3 Amazon BodyM audit, Mode B redesign (3D MAE `2.531 cm`) | [Phase 03 PDF](reports/phase03_full_evaluation_report.pdf) |
| **Phase 04** | `v0.4.0-experimental` | 18-field schema, offline HTML5 annotator, `t07` below-knee occlusion 100% rejected, pure-NumPy Mode C BA, 8-factor PAVA reliability, RTX 4060/T4 zero-leak | [Phase 04 PDF](reports/phase04_full_evaluation_report.pdf) |
| **Phase 05** *(Current)* | **`v0.5.0-experimental`** | **P0 SubjectAnonymizer + stadiometer repeat QC + consent revocation/delete + dataset SHA-256; P1 18-landmark dual-annotator & 3rd-party arbitration + 6× loupe offline UI; P2 7-field per-landmark evidence contract + OI-04B fix; P3–P5 4-category references, Mode B calibration curve (`ECE 0.0268`) & Bootstrap CI, Mode C `mv08` 2-view epipolar blind-spot & dynamic pose 100% rejection; P6 Five-Domain AURC scientific evaluator; P7/P8 5-badge taxonomy, 1/10/100 batch (`441 img/s`), Apple Aurora White 10-page Desktop Lab UI, Colab T4 ORT CUDA EP `12.65×` & 75/75 tests** | **[PHASE05_FINAL_REPORT.md](PHASE05_FINAL_REPORT.md)** · **[Phase 05 PDF](reports/phase05_full_evaluation_report.pdf)** · **[Phase 05 Colab](notebooks/phase05/01_phase05_full_validation.ipynb)** · **[Offline Desktop Lab UI](docs/desktop_lab/heightvision_desktop_lab.html)** |

---

## 4. 🚀 Quick Start

```bash
# 1. Clone & run all 75 unit, integration, schema & physical-consistency tests (~7s on any CPU)
git clone https://github.com/NPLMSHJTR/HeightVision-AI.git
cd HeightVision-AI
pip install -r requirements.txt
python -B -m pytest -v -p no:cacheprovider heightvision_core/tests/

# 2. Open the zero-dependency offline Apple Aurora White 10-page Desktop Lab / 18-Landmark 6x-Loupe Annotator:
#    docs/desktop_lab/heightvision_desktop_lab.html
#    docs/desktop_lab/heightvision_annotator_v05.html

# 3. Run local NVIDIA GPU 1/10/100 batch, CPU/GPU parity & 5-cycle VRAM zero-leak verification
python scripts/verify_phase05_local_rtx4060.py

# 4. Regenerate five-domain isolated audit bundle, high-DPI PNG charts & 2-page PDF
python scripts/generate_phase05_deliverables.py
```

- **Windows Deployment & RTX Tuning**: [docs/WINDOWS_DEPLOYMENT.md](docs/WINDOWS_DEPLOYMENT.md)
- **macOS (Apple Silicon MPS / Intel) Guide**: [docs/MACOS_COMPATIBILITY.md](docs/MACOS_COMPATIBILITY.md)
- **Full Phase 05 Delivery Report**: [PHASE05_FINAL_REPORT.md](PHASE05_FINAL_REPORT.md)
