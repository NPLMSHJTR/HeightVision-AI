<div align="center">

# HeightVision AI — 专业级 AI 视觉人体身高测量引擎

**简体中文** | [English](README_EN.md)

[![Status](https://img.shields.io/badge/Status-Experimental_%E5%AE%9E%E9%AA%8C%E4%B8%AD%C2%B7%E5%BE%85%E6%9B%B4%E6%96%B0-orange)](reports/phase04_open_issues.md)
[![Version](https://img.shields.io/badge/Tag-v0.4.0--experimental-yellow)](https://github.com/NPLMSHJTR/HeightVision-AI/releases/tag/v0.4.0-experimental)
[![Tests](https://img.shields.io/badge/Unit_Tests-64%2F64_Passed-brightgreen)](heightvision_core/tests/)
[![Python](https://img.shields.io/badge/Python-3.11_%7C_3.12-blue)](.github/workflows/ci.yml)
[![Compute](https://img.shields.io/badge/Compute-RTX_4060_Zero--Leak_%7C_Colab_T4_%7C_CPU-blueviolet)](docs/WINDOWS_DEPLOYMENT.md)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

</div>

> [!WARNING]
> **实验预发布声明（`v0.4.0-experimental` — 实验中·待更新，非 Production Ready）**  
> 本项目当前已完成 **Phase 04：真实摄影真值体系、场景自适应定位、多视角 Bundle Adjustment 与可信度校准攻坚**，严格遵守科学诚信披露以下尚未达到生产标准的项目：
> 1. **Domain 2（真实摄影 Mode A 实拍标定域）样本量仍为 `0`**：经 18 个公开数据集深度核查，全球尚无同时具备「真实 RGB + 独立测高仪真值 + 相机内参/物理参照物 + 免人工审批」的公开数据集；当前已交付完整自采协议、`ground_truth_schema.json` 与 `GroundTruthCaptureKit`，**绝不将合成 3D 成绩（MAE `2.003–2.218 cm`）或 SMPL 网格推断冒充实拍 Mode A 准确率**；
> 2. **头顶/脚底定位 P95 尚未达到 ≤ 10 px**：`1280×960` 分辨率下完整站立 Group A 头顶 P95 为 `17.14 px`、脚底 P95 为 `41.85 px`（全体 23 场景 `61.22 / 53.41 px`）；本阶段已交付 `HeightVisionAnnotationTool` 本地双盲人工标注工作台，待人工点标 200+ 实拍样本后定向微调；
> 3. **真实摄影 Mode B（无参照物估算）**：在 `UniqueData` 21 名真人全身照（19 测 / 2 例裁切安全拒识）上，严格按 `person_id` 5 折隔离校准后 MAE 为 **`6.866 cm`**（零测试域拟合融合基线 `10.695 cm`），仍全部标记为 **`LOW_CONFIDENCE_ESTIMATE`**（`suitable_for_actual_measurement = false`）。

---

## 一、🎮 硬件与运行配置标准（类 PC 游戏配置表）

为了让不同电脑配置的用户一目了然「自己电脑能开哪一档、显存会不会爆」，以下按 PC 游戏配置表列出三档实测验证标准：

| 配置档位 | 🟢 最低配置（CPU 轻量体验 / 审计测试） | 🔵 推荐配置（本地高精度 GPU — **RTX 4060 实测零泄漏**） | 🟣 发烧 / 科研全模型融合配置 |
|---|---|---|---|
| **适用目标** | 跑通全部 **64 项测试**、ArUco/棋盘格/PnP/Criminisi/多视角 BA 几何引擎与 `HeightVisionAnnotationTool` | 本地 **100% 离线**高精度单/多人测量与桌面 API，多轮并发卸载 **0.0 MB 显存泄漏** | 全量检测/分割/深度 + **RTMPose WholeBody-133 CUDA EP** 高精度融合与五域评测 |
| **处理器 (CPU)** | 4 核及以上（i5 / Ryzen 5 / Apple M1+） | 6 核及以上（i5-12400 / Ryzen 5 5600+） | 8 核及以上（i7 / Ryzen 7 / 云端 vCPU） |
| **内存 (RAM)** | **8 GB** | **16 GB** | **32 GB**（或云端 ≥ 12 GB RAM） |
| **显卡 (GPU)** | 无需独立显卡（CPU Fallback / Apple Silicon MPS） | **NVIDIA RTX 3060 / RTX 4060 (≥ 8 GB VRAM)** | **RTX 4080 / 4090 (16–24 GB)** 或云端 **Tesla T4 / L4** |
| **实测验证记录** | Windows / Linux / macOS 纯 CPU（64 测试约 6 秒） | **RTX 4060 8GB**：推荐栈 `2770 MB` / 含 RTMPose 预算 `5212 MB` 多轮并发 **漂移 `0.0 MB`**，FP16 误差 `0.0024` | **Colab Pro Tesla T4 16GB**：端到端全量评测 + `4352 MB` 并发 3 轮 **漂移 `0.0 MB`** |
| **软件环境** | Python 3.11 / 3.12 + NumPy / OpenCV | Windows 10/11 或 Linux + CUDA 12.x + PyTorch CUDA | CUDA 12.x/13.0 + PyTorch CUDA + `onnxruntime-gpu` |
| **磁盘空间** | ~1.5 GB | ~4–6 GB（含模型权重缓存） | ~8–12 GB（含全权重与评测集） |

### ☁️ 电脑配置不够 / 没有独显 / 不想占硬盘怎么办？

如果您的电脑是普通轻薄本、核显笔记本或显存不足 8 GB，**强烈推荐使用免费云端 GPU 一键运行**：

1. **Google Colab（首选，零本地空间占用）**：免费版即自带 **NVIDIA Tesla T4 (16 GB VRAM)**，Pro 可选 L4/A100。打开 [`notebooks/phase04/01_phase04_full_evaluation.ipynb`](notebooks/phase04/01_phase04_full_evaluation.ipynb) 选择 GPU 运行时按 `Ctrl+F9` 即可一键复现全部评测；
2. **Kaggle Notebooks（免费备选）**：每周提供约 30 小时免费 **Tesla T4 × 2 / P100 GPU**；
3. **Lightning AI / AutoDL / 阿里云 PAI-DSW**：适合需要长期高显存科研实验的用户。

> [!NOTE]
> **🔒 隐私与账号安全安心说明**  
> 本仓库中的公开 Colab 链接只包含开源代码。**任何访客点击打开时，Google Colab 都会在访客自己的 Google 账号下启动全新独立的临时容器**，消耗访客自己的算力配额，**完全无法访问、读取或修改仓库作者（或其他人）的 Google 账号、Google Drive 或本地电脑**。同时，本地桌面 API 与人工标注工具（`HeightVisionAnnotationTool`）均 **100% 本地离线运行**，严禁私照未经授权上传或入库 Git。

---

## 二、🗺️ 分阶段研发历程导航（Phase 01 → Phase 04）

本项目历经 **六轮「设计 → 实现 → 云端实测 → 法医级审计 → 根因修复 → 独立复测」** 闭环（完整编年史见 **[docs/PHASE_ROADMAP.md](docs/PHASE_ROADMAP.md)**）：

| 研发阶段 | 版本 / 里程碑 | 核心升级与真实排障突破 | 关键报告 & Notebook |
|---|---|---|---|
| **Phase 01** | `phase01-baseline` | 搭建 15 个核心模块骨架、5 大数据集档案与 Gradio 工作台；暴露未校准区间欠覆盖 (`50%`) 问题 | [Phase 01 Colab](notebooks/HeightVision_Phase01_Colab.ipynb) · [复核 JSON](reports/phase01_reaudit/phase01_reaudit_summary.json) |
| **Phase 02** | 技术审计与压力测试 | 引入 `YOLO11m + RT-DETR-L` WBF、`SAM 2` 两级分割、`ViTPose` 二次路由与 17 类压力测试；**抓出 3 大几何/选样深层 Bug** | [代码审计](reports/phase02_code_audit_report.md) · [Phase 02 vs 01](reports/phase02_vs_phase01_comparison.md) |
| **Phase 02.1** | `v0.2.1-experimental` | 重构参照物接地契约、修正俯仰/滚转单应符号、属性驱动 `PersonSampleSelector`（3D MAE `23.63 → 7.67 cm`） | [Phase 02.1 PDF](reports/phase02_1_cloud_run/phase02_1_final_evaluation_report.pdf) |
| **Phase 02.2** | `v0.2.2-experimental` | 建立 **PnP × 原始单目深度 × Criminisi × 足底深度断崖** 三向验证（100% 拦 `t17`）；实证 RTMPose CUDA `13.31×`；首建隔离实拍域 | [Phase 02.2 PDF](reports/phase02_2_cloud_run/phase02_2_final_evaluation_report.pdf) · [四阶段对比](reports/phase02_2_four_stage_comparison.md) |
| **Phase 03** | `v0.3.0-experimental` | RTMPose WholeBody-133 CUDA 正式融合（`101.39 ms`, `0.0000 px`）；`RealWorldGeometryEngine`；BodyM (`2,505` 人) 审计与 Mode B 重构（3D MAE `2.531 cm`） | [Phase 03 PDF](reports/phase03_full_evaluation_report.pdf) · [12 个 Notebooks](notebooks/phase03/) |
| **Phase 04** *(当前)* | **`v0.4.0-experimental`** | **真值采集协议 + 18 字段 Schema + `GroundTruthCaptureKit`；零依赖本地 HTML5 人工标注台 `HeightVisionAnnotationTool`；14 场景定位（`t07` 膝下遮挡 100% 拒识、高跟误报 `9→2/21`）；Mode A 9 项解析误差传播；Mode B 儿童域外防误用 + 5 模型隔离对照（OOF MAE `6.866 cm`）；纯 NumPy Huber-LM 多视角 Bundle Adjustment + 严拒无尺度 SfM；8 维 PAVA 保序可信度引擎 + `HeightVisionDesktopAPI` + RTX 4060/T4 零显存泄漏实证 + 64/64 测试** | **[Phase 04 PDF](reports/phase04_full_evaluation_report.pdf)** · **[五域对比](reports/phase04_cross_domain_comparison.md)** · **[Phase 04 Colab](notebooks/phase04/01_phase04_full_evaluation.ipynb)** |

---

## 三、📊 Phase 04 五大独立数据域实测成绩单（Colab Tesla T4 + 本地 RTX 4060）

> 严格执行 **`cross_domain_combined_mae_cm = null`** — 绝不混合计算不同数据域的总 MAE/RMSE！所有数字均来自单源实测 [`PHASE04_FINAL_RESULTS.json`](reports/phase04_cloud_run/PHASE04_FINAL_RESULTS.json) 并经 CSV 100% 复算通过。

| 独立评测域 | 样本量 | 测/拒 | MAE (cm) | RMSE (cm) | Median AE | P95 (cm) | 平均偏差 | 95% 覆盖率 | 状态与诚信结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Domain 1: 合成 3D 针孔投影（全体）** | 23 | 17/6 | **2.218** | **3.073** | 1.770 | **5.350** | -2.146 | **94.1%** | 较 Phase 03 再降 **-12.4%**，覆盖逼近 95% |
| ├─ *Group A 完整站立良好标定* | 7 | 6/1 | **2.003** | **2.294** | 1.620 | 3.805 | -2.003 | 83.3% | **双达标**（≤3 / ≤5 cm 挑战目标） |
| └─ *良好条件子集 (`good_subset`)* | 8 | 7/1 | **2.170** | **2.439** | 1.800 | 3.961 | -2.170 | 85.7% | **双达标**（≤3 / ≤5 cm） |
| **Domain 2: 真实摄影 Mode A（实拍标定）** | **0** | 0/0 | N/A | N/A | N/A | N/A | N/A | N/A | 诚实留空；自采协议与工具包已交付待采集 |
| **Domain 3: 实拍 Mode B (`UniqueData` 融合基线)** | 21 | 19/2 | **10.695** | 12.449 | 8.480 | 22.663 | +8.656 | 73.7% | 零测试域拟合（严格标 `LOW_CONFIDENCE`） |
| └─ *同集 5 折 `person_id` 隔离校准* | 21 | 19/2 | **6.866** | **9.284** | 5.010 | 17.924 | **-0.012** | **94.7%** | 零人物泄露 OOF 校准（小样本探索） |
| **Domain 4: 多视角 3D Mode C（10 场景 BA）** | 10 | 9/1 | **1.558** *(8静/剔除: 0.279)* | 3.943 | — | 7.314 | — | 88.9% *(8例: 100%)* | **无尺度 SfM 100% 拒识**；双目共极面运动盲区已实证 |
| **Domain 5: 复杂姿态与遮挡压力域** | 6 | 1/5 | **0.920** | **0.920** | 0.920 | 0.920 | -0.920 | **100.0%** | **5/5 不可测极端场景（含 `t07` 膝下遮挡与 `t17`）全拦截** |

- **安全拒识矩阵 (`n=23`)**：必须拒识 6 例（`t05`、`t07` 膝下遮挡、`t08`、`t09`、`t17` 站台阶、`t_groupE`），**正确拒识率 = `100.0%` (`6/6`)**，**错误放行率 = `0.0%`**，**有效样本误拒率 = `0.0%` (`0/17`)**。
- **双端多模型并发显存零泄漏实测**：本地 **RTX 4060 8GB**（`2770 MB` 推荐 4 模型栈 × 3 轮、`5212 MB` 含 RTMPose 预算 × 2 轮）与云端 **Tesla T4 16GB**（`4352 MB` × 3 轮）均实证 **`0.0 MB` 净显存漂移 (`zero_leak_verified = true`)**。

---

## 四、📑 Phase 04 全套 13 项交付文档直达

| 类别 | 交付文档 | 核心内容 |
|---|---|---|
| **总评 PDF 报告** | [phase04_full_evaluation_report.pdf](reports/phase04_full_evaluation_report.pdf) | 3 页高清排版实测报告（含全阶段对比图与双端零泄漏表） |
| **审计与架构** | [phase04_initial_audit.md](reports/phase04_initial_audit.md) · [phase04_architecture.md](reports/phase04_architecture.md) · [PHASE_ROADMAP.md](docs/PHASE_ROADMAP.md) | 基线代码缺口审计、Phase 04 总体架构与全阶段路线图 |
| **真值与人工标注** | [phase04_ground_truth_protocol.md](reports/phase04_ground_truth_protocol.md) · [phase04_real_mode_a_dataset_report.md](reports/phase04_real_mode_a_dataset_report.md) · [phase04_annotation_tool_report.md](reports/phase04_annotation_tool_report.md) · [ground_truth_schema.json](data/ground_truth_schema.json) | 5 类高度严格分离、18 数据集合规核查、18 字段 Schema 与双盲标注工具 |
| **核心算法专题** | [头脚 14 场景定位](reports/phase04_head_foot_localization_report.md) · [Mode A 误差传播](reports/phase04_mode_a_geometry_report.md) · [Mode B 误差分解与泛化](reports/phase04_mode_b_generalization_report.md) · [Mode C 多视角 BA](reports/phase04_mode_c_multiview_report.md) · [可信度与零泄漏](reports/phase04_reliability_report.md) | OI-06 关闭、OI-04 缓解、9 项误差传播、5 模型对照与多视角极线剔除 |
| **跨域对比与局限** | [phase04_cross_domain_comparison.md](reports/phase04_cross_domain_comparison.md) · [phase04_open_issues.md](reports/phase04_open_issues.md) | 五域零混算总表与 7 项诚实登记的未达标/阻塞清单 |
| **原始实测数据** | [PHASE04_FINAL_RESULTS.json](reports/phase04_cloud_run/PHASE04_FINAL_RESULTS.json) · [synthetic_3d.csv](reports/phase04_cloud_run/phase04_synthetic_3d_per_sample.csv) · [real_photo_mode_b.csv](reports/phase04_cloud_run/phase04_real_photo_mode_b_per_sample.csv) · [multiview_mode_c.csv](reports/phase04_cloud_run/phase04_multiview_mode_c_per_sample.csv) · [RTX 4060 实测](reports/phase04_local_rtx4060_verify.json) | 单源逐样本 CSV / JSON 与双 GPU 硬件证据 |

---

## 五、🚀 快速开始与复现指南

```bash
# 1. 克隆并安装基础依赖（任何电脑 CPU 约 6 秒跑完全部 64 项测试）
git clone https://github.com/NPLMSHJTR/HeightVision-AI.git
cd HeightVision-AI
pip install -r requirements.txt
python -B -m pytest -v -p no:cacheprovider heightvision_core/tests/

# 2. 导出零依赖离线 HTML5 人工精标工作台（浏览器双击即可离线标注）
python -c "from heightvision_core.annotation import build_standalone_html_annotator; build_standalone_html_annotator('annotator.html')"

# 3. 生成可打印 ArUco + 棋盘格自采标定板
python -c "from heightvision_core.dataset import GroundTruthCaptureKit; GroundTruthCaptureKit.generate_aruco_calibration_sheet('aruco_sheet.png'); GroundTruthCaptureKit.generate_checkerboard_pattern('checkerboard.png')"

# 4. 验证本地 NVIDIA GPU 并发显存零泄漏与 Desktop API
python scripts/verify_rtx4060_vram_and_leaks.py
```

- **Windows 部署与 RTX 调优**：[docs/WINDOWS_DEPLOYMENT.md](docs/WINDOWS_DEPLOYMENT.md)
- **macOS (Apple Silicon MPS / Intel) 指南**：[docs/MACOS_COMPATIBILITY.md](docs/MACOS_COMPATIBILITY.md)
- **Google Colab 一键全量复现**：[`notebooks/phase04/01_phase04_full_evaluation.ipynb`](notebooks/phase04/01_phase04_full_evaluation.ipynb)
