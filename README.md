# HeightVision AI — 专业级 AI 视觉人体身高测量引擎

![Status](https://img.shields.io/badge/Status-Experimental_%E5%AE%9E%E9%AA%8C%E4%B8%AD%C2%B7%E5%BE%85%E6%9B%B4%E6%96%B0-orange)
![Version](https://img.shields.io/badge/Tag-v0.3.0--experimental-yellow)
![Tests](https://img.shields.io/badge/Unit_Tests-52%2F52_Passed-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11_%7C_3.12-blue)
![Compute](https://img.shields.io/badge/Compute-Local_RTX_CUDA_%7C_Colab_T4_%7C_CPU_Fallback-blueviolet)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

> [!WARNING]
> **实验预发布声明（`v0.3.0-experimental` — 实验中·待更新，非 Production Ready）**  
> 本项目当前已完成 **Phase 03：真实世界测量、WholeBody CUDA 融合与跨域智能研发**，但在以下方面尚未达到生产发布标准，特此如实披露：
> 1. **Domain 2（真实摄影 Mode A 标定实拍域）样本量为 `0`**：当前受控标定精度（Group A MAE `2.012 cm` / RMSE `2.301 cm`）产自 **合成 3D 针孔投影域（Domain 1）**，尚缺带真实相机标定内参 + 物理参照物 + 测高仪真值的公开免审批实拍验证集；
> 2. **全体头顶/脚底定位 P95 尚未达到 ≤ 10 px**：1280×960 含极端裁切/重遮挡/坐姿全体 23 场景下，脚底中位误差 `11.40 px`（P95 `53.41 px`）、头顶中位误差 `16.52 px`（P95 `61.22 px`）；
> 3. **真实摄影 Mode B（无参照物估算）**：在 `UniqueData` 21 名真人全身照上 MAE 已从 Phase 02.2 的 `21.64 cm` 压降至 **`9.33–9.70 cm`**、95% 区间覆盖率升至 **`95.0%`**，但因单目无参照物存在不可消除的物理尺度模糊，所有结果均严格标记为 **`LOW_CONFIDENCE_ESTIMATE`**（`suitable_for_actual_measurement = false`），绝不冒充真实几何标定测量。

---

## 一、🎮 硬件与运行配置标准（类 PC 游戏配置表）

为了让不同电脑配置的用户都能清楚「自己电脑能不能跑、该开哪些模型」，以下按 PC 游戏标准列出三档运行配置（均已在真实硬件实测验证）：

| 配置档位 | 🟢 最低配置（CPU 轻量体验 / 教学审计） | 🔵 推荐配置（本地高精度 GPU — **已实测**） | 🟣 发烧 / 科研全模型融合配置 |
|---|---|---|---|
| **适用目标** | 运行全部 **52 项自动化测试**、相机几何/ArUco/PnP/Criminisi 标定与轻量 CPU 推理 | 本地 100% 离线高精度单/多人测量，兼顾速度与精度（零 OOM） | 全量模型 + **RTMPose WholeBody-133 CUDA EP** 高精度融合与跨领域全量评测 |
| **处理器 (CPU)** | 4 核及以上（Intel i5 / AMD Ryzen 5 / Apple M1+） | 6 核及以上（Intel i5-12400 / Ryzen 5 5600+） | 8 核及以上（Intel i7 / Ryzen 7 / 云端 vCPU） |
| **内存 (RAM)** | **8 GB** | **16 GB** | **32 GB**（或云端 ≥ 12 GB RAM） |
| **显卡 (GPU)** | 无需独立显卡（纯 CPU Fallback / Apple Silicon MPS） | **NVIDIA RTX 3060 / RTX 4060 (≥ 8 GB VRAM)** | **NVIDIA RTX 4080 / 4090 (16–24 GB VRAM)** 或云端 **Tesla T4 / L4** |
| **实测参考设备** | Windows / Linux / macOS 纯 CPU | **RTX 4060 8GB**（空闲 `7.1 GB`，FP16 误差 `0.000975`，调度预估 `3.25 GB`） | **Colab Pro Tesla T4 16GB**（端到端 `523.97 ms`，RTMPose CUDA `101.39 ms`） |
| **软件环境** | Python 3.11 / 3.12 + OpenCV / NumPy | Windows 10/11 或 Linux + CUDA 12.x + PyTorch CUDA | CUDA 12.x/13.0 + PyTorch CUDA + `onnxruntime-gpu` CUDA EP |
| **磁盘空间** | ~1.5 GB（代码 + 基础依赖） | ~4–6 GB（含核心视觉权重缓存） | ~8–12 GB（含全模型权重与评测数据集） |
| **默认启用引擎** | `YOLO11n` + `YOLO-seg` + `YOLO-pose` + 几何深度 | `YOLO11m + RT-DETR-L` + `SAM 2 Tiny` + `ViTPose-base` + `Depth Anything V2` | 推荐档全部 + **`RTMPose-m WholeBody-133 (CUDA EP, +2.28 GB)`** 联合融合 |

### ☁️ 电脑配置不够 / 没有独显 / 不想占硬盘怎么办？

如果您的电脑是普通轻薄本、Mac 核显或显存不足 8 GB，**强烈建议直接使用免费的云端 GPU** 一键复现与体验：

1. **Google Colab（首选，强烈推荐）**：免费版即提供 **NVIDIA Tesla T4 (16 GB VRAM)**，Colab Pro 可选 L4/A100。直接打开本仓库 [`notebooks/phase03/`](notebooks/phase03/) 下的任意模块化 Notebook，选择 GPU 运行时按 `Ctrl+F9` 即可端到端跑通全部模型，**完全不占用本地电脑硬盘**；
2. **Kaggle Notebooks（免费高配备选）**：注册账号后每周提供约 30 小时免费 **Tesla T4 × 2 / P100 GPU**，适合批量复现实验；
3. **Lightning AI / AutoDL / 阿里云 PAI-DSW**：如需长期运行或训练大型视觉模型，可按小时租用 16–24 GB 显存云主机。

> [!NOTE]
> **🔒 关于公开 Colab 链接的隐私与账号安全说明**  
> 仓库中的 Colab Notebook 链接仅指向公开的 GitHub 开源代码。**任何访客点击打开时，Google Colab 都会在访客自己的 Google 账号下创建一个全新的独立临时虚拟机容器**，消耗的是访客自己的算力配额，**完全无法访问、读取或修改仓库作者（或其他人）的 Google 账号、Google Drive 或本地电脑**。同时，本地运行本引擎默认 **100% 离线处理图片**，未经调用方显式授权绝不会向任何云端上传数据。

---

## 二、🗺️ 分阶段研发历程导航（Phase 01 → Phase 03）

本项目拒绝「只堆演示 UI 的玩具代码」，严格按计算机视觉研究标准经历了 **五轮「设计 → 实现 → 云端实测 → 法医级审计 → 根因修复 → 独立复测」** 的完整闭环（完整编年史见 **[docs/PHASE_ROADMAP.md](docs/PHASE_ROADMAP.md)**）：

| 研发阶段 | 版本 / 里程碑 | 核心目标与关键突破 | 专属报告 & Notebook 入口 |
|---|---|---|---|
| **Phase 01** | `phase01-baseline` | 搭建 15 个核心算法模块骨架、5 大公开数据集研究档案、Gradio 实验台；诚实暴露未校准区间欠覆盖 (`50%`) 与 CPU 误标问题 | [Phase 01 Colab](notebooks/HeightVision_Phase01_Colab.ipynb) · [统计复核](reports/phase01_reaudit/phase01_reaudit_summary.json) |
| **Phase 02** | 代码审计与架构升级 | 重写单源统计口径；引入 `YOLO11m + RT-DETR-L` WBF、`SAM 2` 两级精修、`ViTPose` 二次路由与 17 类压力测试；**定位 3 个深层几何/选样 Bug** | [代码审计报告](reports/phase02_code_audit_report.md) · [Phase 02 vs 01](reports/phase02_vs_phase01_comparison.md) · [13 个 Notebooks](notebooks/phase02/) |
| **Phase 02.1** | `v0.2.1-experimental` | 重构参照物接地契约（拦截悬浮 A4 反推相机高度 Bug）、修正俯仰/滚转单应矩阵符号、属性驱动 `PersonSampleSelector`、7 类解耦极端测试（3D MAE `23.63 → 7.67 cm`） | [Phase 02.1 PDF 报告](reports/phase02_1_cloud_run/phase02_1_final_evaluation_report.pdf) · [修复报告](reports/phase02_1_cloud_run/phase02_1_code_fix_report.md) |
| **Phase 02.2** | `v0.2.2-experimental` | 建立 **PnP × 原始单目深度 × Criminisi × 足底深度断崖** 三向交叉验证（100% 拦截 `t17` 站台阶）；T4 实证 RTMPose CUDA EP `13.31×` 提速；首次建立隔离 `real_photo` 域 | [Phase 02.2 PDF 报告](reports/phase02_2_cloud_run/phase02_2_final_evaluation_report.pdf) · [四阶段对比](reports/phase02_2_four_stage_comparison.md) · [数据集调研](data/REAL_PHOTO_DATASETS_SURVEY.md) |
| **Phase 03** *(当前)* | **`v0.3.0-experimental`** | **RTMPose WholeBody-133 CUDA 正式融合**（去冗余 YOLOX，`101.39 ms`，`0.0000 px`）；独立 `Foot` / `HeadTop` 引擎；`RealWorldGeometryEngine`（ArUco/IPPE/倾斜降级）；现场审计 **Amazon BodyM (`2,505` 人)** 并重构 `AllometricModeBEstimator`（实拍 MAE `-56.9%`，覆盖率 `95%`）；5 模式双 GPU 调度器 + **52/52 单元测试** + **12 个轻量化 Colab Notebooks** | **[Phase 03 PDF 报告](reports/phase03_full_evaluation_report.pdf)** · **[五域对比](reports/phase03_four_domain_comparison.md)** · **[12 个 Notebooks](notebooks/phase03/)** |

---

## 三、🏗️ Phase 03 核心系统架构

```mermaid
flowchart TD
    A["输入图像 + 可选相机内参 / 参照物 / 授权标志"] --> S["UnifiedInferenceScheduler<br/>LOCAL_GPU | CLOUD_GPU | AUTO | HYBRID | CPU_FALLBACK<br/>RTMPose 2.44GB 显存闸门 · 懒加载 · 缓存 · OOM 降级"]
    S --> B["多模型人体检测<br/>YOLO11m + RT-DETR-L (WBF 融合, mAP@0.5=1.0)"]
    B --> C["两级实例分割<br/>YOLO11n-seg 粗掩码 → SAM 2 轮廓精修"]
    B --> D["多模型姿态提取 (直传上游检测框)<br/>SmartPoseRouter (ViTPose-base) + RTMPose-m WholeBody-133 (CUDA EP)"]
    C --> E["PrecisionLandmarkFusionEngine<br/>HeadTopLocalizationEngine (下巴-眉心颅高比) + FootLocalizationEngine (9类足态/外底接地)"]
    D --> E
    A --> F["RealWorldGeometryEngine<br/>标尺/A4/银行卡/ArUco/棋盘格 · solvePnP/IPPE · 共面单应守卫 · 倾角降级"]
    A --> H["Depth Anything V2<br/>永久保留 raw_monocular_depth_ratio · 足底-地面深度断崖检测"]
    E --> I["HeightMeasurementEngine<br/>Mode A (真实标定) | Mode B (AllometricModeBEstimator) | Mode C (多视角 3D)"]
    F --> I
    H --> I
    I --> J["ConformalIntervalCalibrator + MeasurementQualityEngine<br/>val 独立保形校准 · 5 级可信度与 100% 安全拒识"]
    J --> K["结构化 JSON/CSV · 五域隔离评估 · 多图层可视化 · PDF 报告"]
```

---

## 四、📊 Phase 03 最新实测成绩单（Colab Tesla T4 + 本地 RTX 4060）

> 严格执行 **`cross_domain_combined_mae_cm = null`** — 绝不将合成 3D 域与真实摄影域混合计算总 MAE！全部数字来自单源实测文件 [`PHASE03_FINAL_RESULTS.json`](reports/phase03_cloud_run/PHASE03_FINAL_RESULTS.json)，可由原始 CSV 100% 复算。

### 1. 五大独立数据域实测结果（Tesla T4, CUDA 13.0）

| 独立评测域 | 样本量 | 测/拒 | MAE (cm) | RMSE (cm) | Median AE | P90 / P95 (cm) | 平均偏差 | 95% 覆盖率 | 平均区间宽 | 状态与说明 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Domain 1: 合成 3D 针孔投影（全体）** | 23 | 18/5 | **2.531** | **3.523** | 1.835 | 5.416 / 8.250 | -1.582 | 88.9% | 10.63 cm | 较 Phase 02.2 (`4.84 cm`) **下降 -47.7%** |
| ├─ *Group A 完整站立良好标定* | 7 | 6/1 | **2.012** | **2.301** | 1.645 | 3.310 / 3.805 | -2.012 | 83.3% | 9.67 cm | **双达标**（≤3 / ≤5 cm 挑战目标） |
| ├─ *良好条件子集 (`good_subset`)* | 8 | 7/1 | **2.117** | **2.370** | 1.850 | 3.370 / 3.835 | -2.117 | 85.7% | 9.49 cm | **双达标**（≤3 / ≤5 cm） |
| └─ *仅 Mode A 标定子集 (`reference_calibrated`)* | 17 | 17/0 | **2.118** | **2.788** | — | — / 5.044 | — | — | — | `t16` 异深 `+0.17 cm`；`t06` 多人 MAE `0.39 cm` |
| **Domain 2: 真实摄影 Mode A（实拍标定）** | **0** | 0/0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 诚实留空，待学术审批/受控实拍标定集接入 |
| **Domain 3: 真实摄影 Mode B（UniqueData, BodyM对齐）** | 21 | 20/1 | **9.699** | **11.617** | 8.245 | 18.011 / 18.375 | +7.129 | **95.0%** | 41.59 cm | 零测试集调参，严格标 `LOW_CONFIDENCE_ESTIMATE` |
| └─ *同集对比：默认成人异速先验* | 21 | 20/1 | **9.330** | **11.324** | 7.300 | 18.080 / 18.735 | +6.596 | **95.0%** | 39.79 cm | 较 Phase 02.2 (`21.64 cm`) **MAE -56.9%、偏差 -69.2%** |
| **Domain 4: 多视角 3D 三角测量（Mode C）** | 3 | 3/0 | **1.017** | **1.198** | 1.350 | 1.526 / 1.548 | -0.030 | **100.0%** | 3.23 cm | 含 ±1.2 px 像素噪声稳定收敛 |
| **Domain 5: 复杂姿态与遮挡压力域** | 6 | 2/4 | **4.470** | **5.708** | 4.470 | 7.310 / 7.665 | +3.550 | 50.0% | 9.86 cm | 4/4 不可测极端场景（含 `t17`）安全拒识 |

### 2. 关键能力与性能指标实测汇总
- **安全拒识矩阵 (`n=23`)**：必须拒识 5 例（`t05`、`t08`、`t09`、`t17` 脚部悬空/站台阶、`t_groupE`），**正确拒识率 = `100.0%` (`5/5`)**，**错误放行率 = `0.0%` (`0/5`)**，**有效样本误拒率 = `0.0%` (`0/18`)**。
- **人体检测 WBF (`YOLO11m + RT-DETR-L`)**：`mAP@0.5 = 1.0000`，`mAP@0.5:0.95 = 0.9125`，`Precision = 1.0`，`Recall = 1.0`，`F1 = 1.0`，重复框 `0`，漏检 `0`。
- **RTMPose-m WholeBody-133 CUDA EP（直传上游框，无冗余 YOLOX）**：
  - T4 CPU EP `852.13 ms` → **CUDA EP `101.39 ms`（`8.4×` 加速；单人 640p `26.59 ms`，4 人 1280p `98.51 ms`）**；
  - CPU vs CUDA 133 点最大 L2 误差 **`0.0000 px`**，足部 6 点可见率 **`100.0%`**，CUDA 显存增量 `+2,280 MB`；
  - 端到端全流水线均值 **`523.97 ms`**，P95 **`628.74 ms`**，PyTorch 峰值显存 **`1,054.6 MB`**。
- **ArUco 真实世界标定实测 (`DICT_4X4_50`)**：自动检出 `pixel_height = 179.0 px`，`solvePnP` 测距 `1.0056 m`，重投影误差 **`0.0 px`**，并严格标记 `is_grounded_on_floor = False` 拒绝反推相机离地高度。
- **Amazon BodyM 现场 AWS S3 审计**：公开拉取 `2,505` 名真人统计（`train n=2,018` 原始均值 `172.15 ± 9.33 cm`，性别均衡 `170.80 cm`，纯比例 Ridge 回归 MAE `4.961 cm / R²=0.5544`；`testA n=87`、`testB n=400` 完整留存，不二次分发图片）。

---

## 五、📂 项目结构与 Phase 03 全套交付物索引

```text
heightvision_ai/
├── heightvision_core/
│   ├── detection/         # YOLO11n/m, RT-DETR-L, HF RT-DETR, OpenCV fallback
│   ├── segmentation/      # TwoStagePersonSegmenter (YOLO11n-seg + SAM 2 边界精修)
│   ├── pose/              # ViTPose-base, SmartPoseRouter, RTMPose WholeBody-133 (CUDA EP + 直传框)
│   ├── head_foot/         # FootLocalizationEngine (9类足态), HeadTopLocalizationEngine, 手动微调
│   ├── fusion/            # ModelFusionEngine (NMS/Soft-NMS/WBF) + PrecisionLandmarkFusionEngine
│   ├── reference/         # ReferenceCalibrationEngine (标尺/A4/银行卡/门框/棋盘格 + 接地契约)
│   ├── geometry/          # CameraGeometryEngine + RealWorldGeometryEngine (ArUco/IPPE/畸变/倾角降级)
│   ├── depth/             # Depth Anything V2 (保留 raw_monocular_depth_ratio + 足底深度断崖)
│   ├── measurement/       # HeightMeasurementEngine (Mode A/B/C) + AllometricModeBEstimator
│   ├── quality/           # MeasurementQualityEngine (5级 HIGH/MEDIUM/LOW/UNRELIABLE/REJECTED)
│   ├── evaluation/        # 五域严格隔离评估 + WholeBody 定位误差 + 拒识安全矩阵 + 保形区间校准
│   ├── gpu/               # UnifiedInferenceScheduler (5模式/显存闸门/缓存/取消) + 本地/云端引擎
│   ├── dataset/           # RealPhotoDatasetRegistry (5实拍分层/14数据集审计/防人物&视频帧泄露)
│   ├── visualization/     # 多图层叠加、透视校正对比、多人图表、PDF 报告与 Gradio 工作台
│   ├── tests/             # 52 项单元、融合、物理一致性与防泄露自动化测试 (Python 3.11/3.12 CI)
│   └── configs/           # models.yaml (v0.3.0 硬件档位与调度策略) / references.yaml / evaluation.yaml
├── notebooks/
│   ├── HeightVision_Phase01_Colab.ipynb
│   ├── phase02/           # Phase 02 / 02.1 / 02.2 模块化 Notebooks
│   └── phase03/           # 01–12 轻量化 Phase 03 模块化 Colab Notebooks (4–48 KB)
├── docs/                  # PHASE_ROADMAP.md · PHASE03_ARCHITECTURE.md · WINDOWS/MACOS 部署指南
├── reports/               # Phase 01–03 全部报告、原始 CSV/JSON、审计图与 PDF
└── scripts/               # Notebook 构建、本地 GPU 验证、压力测试集与报告生成脚本
```

### 📑 Phase 03 核心交付文档直达
| 类别 | 交付文件 | 说明 |
|---|---|---|
| **总评报告 (PDF)** | [phase03_full_evaluation_report.pdf](reports/phase03_full_evaluation_report.pdf) | 3 页高清排版实测报告（含可视化柱状图与全表） |
| **审计与架构** | [phase03_initial_audit.md](reports/phase03_initial_audit.md) · [phase03_architecture.md](reports/phase03_architecture.md) · [PHASE_ROADMAP.md](docs/PHASE_ROADMAP.md) | 初始审计、系统架构与全阶段路线图 |
| **关键模块报告** | [RTMPose CUDA 接入](reports/phase03_rtmpose_cuda_integration_report.md) · [Mode A 几何测量](reports/phase03_mode_a_geometry_report.md) · [Mode B 估算研究](reports/phase03_mode_b_estimation_report.md) | RTMPose 133点融合、ArUco/IPPE 几何、异速先验分析 |
| **数据集与对比** | [14 个实拍数据集调研](reports/phase03_real_dataset_survey.md) · [BodyM 现场审计](reports/phase03_bodym_research.md) · [五域对比](reports/phase03_four_domain_comparison.md) | 合规许可证审计、AWS S3 BodyM 统计、跨域零混算对照 |
| **原始实测数据** | [PHASE03_FINAL_RESULTS.json](reports/phase03_cloud_run/PHASE03_FINAL_RESULTS.json) · [synthetic_3d.csv](reports/phase03_cloud_run/phase03_synthetic_3d_per_sample.csv) · [real_photo_mode_b.csv](reports/phase03_cloud_run/phase03_real_photo_mode_b_per_sample.csv) · [RTX 4060 验证](reports/phase03_local_rtx4060_verify.json) | 单源可复算原始逐样本记录与双端硬件实证 |
| **坦诚局限与部署** | [phase03_open_issues.md](reports/phase03_open_issues.md) · [Windows 部署](docs/WINDOWS_DEPLOYMENT.md) · [macOS 兼容](docs/MACOS_COMPATIBILITY.md) | 未达标项清单、RTX/CUDA 安装与 Apple Silicon 指南 |

---

## 六、🚀 快速开始与一键复现

### 1. 本地运行全部 52 项测试（任何电脑 CPU 约 5 秒完成）
```bash
git clone https://github.com/NPLMSHJTR/HeightVision-AI.git
cd HeightVision-AI
pip install -r requirements.txt

# 运行 Phase 01 + 02 + 02.1 + 02.2 + 03 全部 52 项单元测试与物理一致性测试
python -B -m pytest -v -p no:cacheprovider heightvision_core/tests/

# 可选：验证本地 NVIDIA CUDA GPU (FP32/FP16) 与调度器路由
python scripts/local_gpu_verify.py --mode torch_gpu
```

### 2. Google Colab 云端 GPU 分模块一键复现（[`notebooks/phase03/`](notebooks/phase03/)）
所有 12 个 Phase 03 Notebook 均采用轻量化 `git clone`（体积 4–48 KB，打开秒开不卡顿），支持独立运行与运行时重启恢复：

- `01_environment_setup.ipynb` — 环境、CUDA、PyTorch 与 `onnxruntime-gpu` 兼容性自检
- `02_dataset_audit.ipynb` / `03_real_photo_dataset_ingestion.ipynb` — 14 数据集合规审计与防泄露分层检查
- `04_rtmpose_cuda_integration.ipynb` — RTMPose-m WholeBody-133 CPU vs CUDA EP 与直传框基准
- `05_head_foot_localization.ipynb` — 独立足底/头顶引擎与多模型融合验证
- `06_real_world_geometry.ipynb` / `07_mode_a_measurement.ipynb` — ArUco / IPPE / 倾斜降级与 Mode A 实测
- `08_bodym_research.ipynb` / `09_mode_b_estimation.ipynb` — AWS S3 Amazon BodyM 现场审计与 Mode B 对比
- `10_cross_domain_evaluation.ipynb` / `11_gpu_benchmark.ipynb` — 五域隔离统计与多分辨率/显存基准
- **[`12_full_pipeline_evaluation.ipynb`](notebooks/phase03/12_full_pipeline_evaluation.ipynb)** — 端到端全量一键复现入口（T4 GPU 下约 4–6 分钟）

---

## 七、⚠️ 已知局限与 Phase 04 路线图（实验中·待更新）

详见 [phase03_open_issues.md](reports/phase03_open_issues.md)（6 项诚实登记的未决项）：
1. **OI-01 真实摄影 Mode A 标定实拍集为空 (`n=0`)**：计划走学术通道接入 `RICH` / `EgoBody` 并建立受控隐私实拍棋盘格 + ArUco + 标尺验证集；
2. **OI-02 头顶/脚底全体 P95 尚未 ≤ 10 px**：建立 200+ 张人工双盲像素标注集并微调发际线与足底接触面边界头；
3. **OI-03 Mode B 单目物理尺度上限**：持续保留 `LOW_CONFIDENCE_ESTIMATE` 定位，引导用户在有条件时升级至 Mode A/C；
4. **OI-04 / OI-06 局部视觉细化**：引入鞋跟外观纹理辅助判别与重度膝下遮挡自动拒识惩罚；
5. **OI-05 Windows 本地 ORT CUDA EP 引导**：已在 [Windows 部署指南](docs/WINDOWS_DEPLOYMENT.md) 补全精确配置与 `check_onnxruntime_cuda_ep()` 校验流程。
