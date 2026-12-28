# HeightVision AI — 专业级 AI 视觉人体身高测量引擎

![Status](https://img.shields.io/badge/Status-Experimental_%E5%AE%9E%E9%AA%8C%E4%B8%AD%C2%B7%E5%BE%85%E6%9B%B4%E6%96%B0-orange)
![Version](https://img.shields.io/badge/Tag-v0.2.1--experimental-yellow)
![Tests](https://img.shields.io/badge/Unit_Tests-29%2F29_Passed-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Compute](https://img.shields.io/badge/GPU-Local_CUDA_%7C_Colab_T4_%7C_CPU_Fallback-blueviolet)

> [!WARNING]
> **实验阶段声明（Experimental / 实验中·待更新）**  
> 本项目当前处于 **Phase 02.1 核心算法研发与精度攻坚阶段（Tag: `v0.2.1-experimental`）**，仍在持续迭代优化中，**尚未达到最终生产发布标准**：
> - 当前量化误差指标（MAE / RMSE / P95 / 覆盖率）均产自严格可控的 **`calibrated_3d_pinhole_projection`（3D 针孔投影标定测试域）**，不代表复杂自然实拍环境的最终泛化准确率；
> - 真实摄影环境（`real_photo`）的无标签公开图已严格排除出误差统计，**带测高仪/卷尺真实身高真值的实拍基准集尚在建设中**；
> - 脚部悬空拦截、迈步抬脚误差、头/脚定位 P95 ≤ 10 px 及真实实拍泛化仍为待攻克项（详见文末「已知局限与更新计划」）。

---

## 一、项目目标与核心设计思路

单张照片测身高在计算机视觉领域长期存在大量「演示级误区」：例如直接用人物像素高度除以参照物像素高度、将鼻子/脚踝当成头顶/脚底、用单目相对逆深度冒充真实米制距离、忽视悬浮参照物与地面的高度差、或者把无标定 AI 估算包装成「精确标定测量」。

**HeightVision AI** 从第一性原理出发，围绕 **「几何可靠性优先、误差透明可审计、绝不伪造精确度」** 构建核心测量引擎：

1. **三模式严格隔离（绝不混淆测量概念）**：
   - **Mode A (`reference_calibrated`)**：仅当存在已知物理尺寸参照物，且通过接地校验 / `solvePnP` 有效位姿 / 共面或地平面几何约束时启用真实尺寸标定；
   - **Mode B (`ai_visual_estimation`)**：缺少可靠几何标定或存在严重深度/接地不确定性时，强制降级为基于人体视觉比例先验的估算区间，绝不伪装成 Mode A；
   - **Mode C (`multiview_3d`)**：基于多相机标定与 DLT 三角测量恢复真实 3D 身高。
2. **头顶与脚底独立精确定位（`HeadFootLocalizationEngine`）**：
   - 严禁将鼻子、眼睛直接当头顶或把脚踝当脚底；综合人体实例分割掩码（两级 `YOLO-seg + SAM 2` 边界精修）、高覆盖姿态关键点（`SmartPoseRouter`: 轻量模型异常时自动路由至 `ViTPose-base`）、头发/帽子外轮廓修正与双足接地接触点进行定位，并支持人工修正与前后对比。
3. **物理可验证的相机几何与深度防错**：
   - 严格区分 **相对逆深度、公制深度、已知参照物绝对尺度与多视角 3D 尺度**；
   - 仅允许经地平线与站立交比不变量核验的**落地参照物**（或明确已知架高的 `solvePnP` 参照物）参与相机离地高度推算；对悬浮 A4 纸、手持卡片、倾斜相机与深度错位场景建立自动拦截与质量降级机制。
4. **统计严谨的不确定性量化与 5 级安全拒识**：
   - 采用严格 `val / test` 按人物身份（`person_id`）零泄露隔离的 **保形预测区间校准（`ConformalIntervalCalibrator`）**，而非直接拿模型置信度拼凑误差区间；
   - 独立的 `MeasurementQualityEngine` 综合标定质量、遮挡、边界裁切、深度冲突与模型一致性输出 `HIGH / MEDIUM / LOW / UNRELIABLE / REJECTED` 五级评级，对不可测量样本坚决拒识。
5. **双 GPU 架构与本地离线隐私策略**：
   - 本地 GPU / 本地 CPU Fallback / 云端 GPU（Colab 或独立服务器）共享统一接口与数据协议；默认本地离线处理图片，未经显式授权绝不向云端上传图像。

---

## 二、系统整体技术架构

```mermaid
flowchart TD
    A["输入图像 + 可选相机内参 / 参照物信息"] --> B["多模型人体检测<br/>YOLO11m + RT-DETR-L (WBF 融合)"]
    B --> C["两级人体实例分割<br/>YOLO11n-seg 粗掩码 → SAM 2 边界精修"]
    B --> D["智能二次路由姿态估计<br/>YOLO11n-pose 快速通道 → 异常自动升级 ViTPose-base"]
    C --> E["HeadFootLocalizationEngine<br/>区分头发/帽子与颅顶 · 足底接地接触点"]
    D --> E
    A --> F["ReferenceCalibrationEngine<br/>A4/银行卡/标尺/门框/棋盘格 + 接地状态 + solvePnP"]
    A --> G["CameraGeometryEngine<br/>消失点 · 滚转/俯仰 Homography 校正 · 相机高度核验"]
    A --> H["Depth Anything V2<br/>相对深度 · 悬浮支架异常检测 · 深度比交叉校验"]
    E --> I["HeightMeasurementEngine<br/>Criminisi 地平面 / solvePnP / 多视角 3D / Mode B 降级"]
    F --> I
    G --> I
    H --> I
    I --> J["ModelFusionEngine + ConformalIntervalCalibrator<br/>MAD 异常剔除融合 · 独立 val 集 95% 保形区间"]
    J --> K["MeasurementQualityEngine<br/>5 级可信度评估与安全拒识 + 拍摄改进建议"]
    K --> L["统一结构化 JSON/CSV · 多图层可视化 · PDF 评估报告"]
```

---

## 三、完整研发历程与排障复盘（Phase 01 → Phase 02 → Phase 02.1）

本项目并非一次性堆砌演示代码，而是经历了 **三轮「开发 → 云端实测 → 法医级代码审计 → 根因修复 → 独立复测」** 的完整工程闭环：

### 阶段一：Phase 01 — 核心算法引擎基线构建
- **完成内容**：建立 `heightvision_core/` 15 个独立模块、5 大公开数据集研究档案（明确区分检测/姿态集与真实身高真值集）、12 字段防身份泄露数据集管理器、`HeadFootLocalizationEngine`、Criminisi 单视图测量、多视角 DLT 三角测量、Gradio 实验工作台与多页 PDF 报告。
- **在实测中暴露出的真实问题**：
  1. 统计口径未将拒识样本与成功测量样本清晰分列；
  2. `YOLO11m-pose` 在复杂视角下关键点可见率仅 `58.24%`；
  3. Colab 默认 ONNX Runtime 无 CUDA EP，导致 `RTMPose` 实为 CPU 运行（`~1.2s`）却在旧记录中被误标为 CUDA；
  4. 未校准的 `1.96σ` 预测区间覆盖率仅 `50.0%`，严重欠覆盖。

### 阶段二：Phase 02 — 全面技术审计、架构升级与 17 类压力测试
- **工程升级**：
  - **统计口径重写**：产出单源可复算的 [Phase 01 统计复核报告](reports/phase01_reaudit/phase01_reaudit_summary.json) 与 [Phase 02 代码审计报告](reports/phase02_code_audit_report.md)；
  - **模型能力跃升**：引入 `YOLO11m + RT-DETR-L` WBF 检测融合（`mAP@0.5 = 1.0000`）、`YOLO11n-seg + SAM 2` 两级精修（头顶边界不确定度从 `5.1 px` 压至 `2.5 px`）、`SmartPoseRouter`（关键点可见率由 `58.24% → 90.59%`）、真实 ORT ExecutionProvider 校验（杜绝 CPU 冒充 GPU）、`cv2.solvePnP` 3D 标定与独立 `val` 集保形区间校准；
  - **CUDA 同步基准框架**：构建 13 个可断点恢复的模块化 Colab Notebooks（`01`–`13`），严格区分首帧预热、模型加载与 `torch.cuda.synchronize()` 纯推理延迟。
- **高价值压力测试暴露的 3 个隐蔽深层 Bug**（详见证据报告 [phase02_vs_phase01_comparison.md](reports/phase02_vs_phase01_comparison.md)）：
  - **Bug #1（致命几何公式错误，`camera_geometry.py:248`）**：对所有参照物统一按 `h_cam = (bbox.y2 - horizon_y) / px_per_cm` 反推相机离地高度——该公式**仅对底边贴地的标尺/门框成立**。当 A4 纸或棋盘格悬挂在离地 `0.90m` 处时，相机高度被错误坍缩为 `1.40 - 0.90 = 0.50m`（真实值的 `0.357×`），直接导致 `t03` 产生 **`-114.53 cm`** 的极端误差，并将保形校准下限污染撑大至 `55.41 cm`！
  - **Bug #2（测试样本选取污染）**：旧评测脚本使用硬编码 `cutouts[0]`，选入了 `bus.jpg` 最左侧半身被画面左边缘裁切且呈蹲姿的人物，污染了本应完整的站立标定测试集（引入 `276–386 px` 头脚误差与 4 例拒识）。
  - **Bug #3（极端场景耦合与倾斜校正符号反转）**：原 `_build_rectification_homography` 中俯仰校正符号 `Rx(-pitch)` 与矩阵乘序 `Rz @ Rx` 取反，反而把 `11°` 俯仰放大；同时头部裁切测试图未真正裁至 `y=0`。

### 阶段三：Phase 02.1 — 根因修复、物理一致性测试与独立复测
- **精准修复（保持全部 Phase 02 模型配置与历史记录不变）**：
  1. **参照物接地状态与相机高度契约重构**：新增 `is_grounded_on_floor`、`ground_contact_confidence`、`reference_pose_valid`、`camera_height_source`、`ground_plane_uncertain`；默认强制 `a4_paper / bank_card / checkerboard / handheld` 为非落地状态；增加基于地平线与站立交比不变量的接地核验；未知架高悬浮参照物禁止估算相机高度与强行标定，安全降级为 Mode B（`LOW`）；并增补 **物理一致性测试**（改变悬浮参照物离地高度 `0.50m → 1.55m`，相机离地高度估算保持严格不变）。
  2. **倾斜校正矩阵修复**：先估计滚转角并旋正建筑竖直线后再求竖直消失点，修正单应矩阵为 $H = K R_x(+\theta_{\text{pitch}}) R_z(-\theta_{\text{roll}}) K^{-1}$。
  3. **属性驱动样本选择器（`PersonSampleSelector`）**：彻底删除固定下标 `cutouts[0]`，依据检测框、掩码面积、完整度、四边接触、姿态与关键点可见率 8 项属性自动审计并显式划分 **A–F 组**；被 Group A 拒入的边缘裁切与蹲姿人物**完整保留在独立压力测试组（Group B / E）**，绝不删除困难样本。
  4. **7 类解耦极端场景 + 独立保形重拟合 + 六大分层汇报**：重构真头裁（`y=0`）、真脚裁、脚悬空、纯模糊、纯俯仰 `11°`、纯滚转 `6°`、复合俯仰+滚转；仅在独立 `val`（`n=6`，零测试泄露）重新拟合保形校准器，在 Google Colab Pro（`Tesla T4`）执行全量独立复测并生成 10 项审计交付物。

---

## 四、最新实测结果（Phase 02.1 — Colab Tesla T4，CUDA 13.0）

### 1. 三阶段核心指标演进总览

| 评估维度 | Phase 01 基线 | Phase 02 Round 1 | **Phase 02.1 独立复测** | 改进幅度与结论 |
|---|---:|---:|---:|---|
| 自动化回归与物理一致性测试 | 9 passed | 17 passed | **29 passed** | 新增 12 项几何/接地/物理不变性/样本选择器测试（云端 16.36s 全通过） |
| 人体检测 `mAP@0.5` / `mAP@0.5:0.95` | `0.9129` / `0.9129` | `1.0000` / `0.8505` | **`1.0000` / `0.9122`** | WBF 融合：23/23 TP，0 FP，0 FN，0 重复框 |
| 全量有标签 MAE / RMSE (cm) | `17.67` / `26.66` | `23.62` / `44.22` | **`7.204` / `14.324`** | MAE 降 **69.5%**，RMSE 降 **67.6%** |
| 全量 Median AE / P95 (cm) | `13.70` / `53.77` | `3.59` / `100.72` | **`3.100` / `15.361`** | P95 极端误差骤降 **84.8%** |
| **Group A 完整站立良好标定 (`n=7`)** | — | — | **MAE `3.330` / RMSE `4.202`** | **RMSE ≤ 5cm 达标**；MAE 距 3.0cm 差 0.33cm（6 测 1 拒） |
| 原良好标定子集 MAE / RMSE (`n=8`) | `18.90` / `30.62` | `42.29` / `65.02` | **`4.371` / `5.590`** | MAE 降 **89.7%**，成功率 `55.6% → 87.5%` |
| **Group D 多人不同深度 (`n=2`)** | — | 50% 拒识（近人失败） | **MAE `2.440` / RMSE `2.980`** | 100% 成功（近人 `-0.73 cm`，远人 `+4.15 cm`） |
| 95% 保形区间覆盖率 / 平均宽度 | `50.0%`（未校准） | `100.0%` / `~111.0 cm` | **`94.74%` / `23.92 cm`** | `val` (`n=6`) 拟合；覆盖精准贴合 95%，宽度收缩 **78.5%** |
| 悬浮 A4 已知架高（`t03`）误差 | — | `-114.53 cm` | **`-3.06 cm`** | Bug #1 修复立竿见影 |
| 悬浮 A4 未知架高（`t15`） | — | `-89.43 cm`（误标定） | **`-7.49 cm`（降级 B 模式 `LOW`）** | `camera_height_source=unknown`，杜绝伪标定 |
| 俯仰 `11°` + 滚转 `4°`（`t13c`） | — | `+9.17 cm` | **`-1.53 cm`** | 倾斜校正符号/顺序修复生效（纯俯仰 `t13a` `-2.98 cm`） |
| CUDA 同步延迟 Mean / P95 / 显存 | 未同步 `~400ms` | `502.2 / 754.4 ms (1550 MB)` | **`505.0 / 782.4 ms (1113 MB)`** | 保持模型不变，显存峰值降低 28% |

### 2. 六大分层独立统计（严格区分 3D 针孔投影域与真实摄影域）

| 报告分层 | 样本数 | 测/拒 | 成功率 | MAE (cm) | RMSE (cm) | Median (cm) | P95 (cm) | 95% 覆盖 | 头/脚 P95 (px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A. 完整站立良好标定组** | 7 | 6/1 | 85.7% | **3.330** | **4.202** | 2.30 | 7.49 | 100.0% | 头 17.3 / 脚 55.7（中位 14.2 / 8.7） |
| **B. 普通标定组**（复杂背景/跨深度） | 2 | 2/0 | 100.0% | 5.500 | 7.514 | 5.50 | 10.11 | 100.0% | 头 13.3 / 脚 33.1 |
| **C. 极端压力测试组**（裁切/倾斜/模糊/浮脚） | 12 | 9/3 | 75.0% | 11.224 | 20.171 | 5.29 | 38.80 | 88.9% | 头 163.5 / 脚 103.4 |
| **D. 多人物不同深度组** | 2 | 2/0 | 100.0% | **2.440** | **2.980** | 2.44 | 3.98 | 100.0% | 头 20.7 / 脚 32.5 |
| **E. 合成 3D 针孔投影域（总计）** | 23 | 19/4 | 82.6% | **7.204** | **14.324** | 3.10 | 15.36 | **94.74%** | 头 62.3 / 脚 66.6 |
| **F. 真实摄影域（无真值严格排除）** | 2 | 0/0 | — | — | — | — | — | — | 2 张公开无标签图绝不计入 MAE/RMSE |

### 3. 样本属性筛选与 27 场景可视化审计总览

![Phase 02.1 样本属性筛选与 27 场景可视化审计总览](reports/phase02_1_cloud_run/phase02_1_sample_audit_grid.png)

---

## 五、项目结构与核心报告导航

```text
heightvision_ai/
├── heightvision_core/
│   ├── detection/         # YOLO11n/m, RT-DETR-L, HF RT-DETR, OpenCV fallback
│   ├── segmentation/      # TwoStagePersonSegmenter (YOLO11n-seg + SAM 2 边界精细修正)
│   ├── pose/              # ViTPose-base, SmartPoseRouter (二次路由), RTMPose (真实 ORT EP 核验)
│   ├── head_foot/         # HeadFootLocalizationEngine (头发/帽子与颅顶分离、脚底接地定位、手动修正)
│   ├── reference/         # ReferenceCalibrationEngine (A4/银行卡/门框/标尺/棋盘格 + 接地契约 + solvePnP)
│   ├── geometry/          # CameraGeometryEngine (地平面校验、滚转/俯仰校正、消失点、Criminisi 测量)
│   ├── depth/             # Depth Anything V2 + 相对/公制深度隔离 + 悬浮参照物异常防护
│   ├── measurement/       # HeightMeasurementEngine (Mode A / Mode B / Mode C + 统一标准协议)
│   ├── fusion/            # ModelFusionEngine (NMS / Soft-NMS / WBF 对照 + MAD 异常剔除融合)
│   ├── quality/           # MeasurementQualityEngine (5 级 HIGH/MEDIUM/LOW/UNRELIABLE/REJECTED)
│   ├── evaluation/        # HeightEvaluationEngine (6 分层单源统计) + ConformalIntervalCalibrator
│   ├── gpu/               # LocalGPUEngine, ColabCloudGPUEngine, IntelligentGPUScheduler, ONNX 导出
│   ├── visualization/     # 多图层叠加、透视校正对比、多人图表、PDF 报告与 Gradio 工作台
│   ├── dataset/           # 5 大公开数据集研究档案、12 字段防泄露管理器、PersonSampleSelector
│   ├── tests/             # 29 项自动化单元与物理一致性测试 (100% 通过)
│   └── configs/           # models.yaml / references.yaml / evaluation.yaml
├── notebooks/
│   ├── HeightVision_Phase01_Colab.ipynb
│   └── phase02/           # 01–13 模块化 Colab Notebooks + 12_phase02_1_independent_revalidation.ipynb
├── scripts/               # 压力测试集构造、Notebook 打包、本地 GPU/CPU 验证、报告生成脚本
├── docs/                  # 架构设计、Windows/macOS 跨平台部署指南
├── data/                  # 数据集规范与人工标注协议
└── reports/               # Phase 01 / Phase 02 / Phase 02.1 完整原始 CSV、JSON、审计图与 PDF 报告
```

### 核心技术文档与审计报告
- **Phase 02.1 完整评估报告（3 页 PDF）**：[reports/phase02_1_cloud_run/phase02_1_final_evaluation_report.pdf](reports/phase02_1_cloud_run/phase02_1_final_evaluation_report.pdf)
- **Phase 02.1 代码修复报告**：[reports/phase02_1_cloud_run/phase02_1_code_fix_report.md](reports/phase02_1_cloud_run/phase02_1_code_fix_report.md)
- **三阶段综合对比（Phase 01 / 02 / 02.1）**：[reports/phase02_1_three_stage_comparison.md](reports/phase02_1_three_stage_comparison.md)
- **Bug 修复前后逐样本对照 CSV**：[reports/phase02_1_cloud_run/phase02_1_before_after_per_sample.csv](reports/phase02_1_cloud_run/phase02_1_before_after_per_sample.csv)
- **云端全量原始数据**：[per_sample.csv](reports/phase02_1_cloud_run/phase02_1_full_eval_per_sample.csv) · [summary.json](reports/phase02_1_cloud_run/phase02_1_full_eval_summary.json) · [full_predictions.json](reports/phase02_1_cloud_run/phase02_1_full_predictions.json)
- **尚未解决的问题清单（诚实审计）**：[reports/phase02_1_cloud_run/phase02_1_open_issues.md](reports/phase02_1_cloud_run/phase02_1_open_issues.md)
- **技术架构与部署指南**：[PHASE02_ARCHITECTURE.md](docs/PHASE02_ARCHITECTURE.md) · [WINDOWS_DEPLOYMENT.md](docs/WINDOWS_DEPLOYMENT.md) · [MACOS_COMPATIBILITY.md](docs/MACOS_COMPATIBILITY.md)
- **数据集与人工标注协议**：[DATASET_README.md](data/DATASET_README.md) · [ANNOTATION_PROTOCOL.md](data/ANNOTATION_PROTOCOL.md)
- **历史审计档案（完整保留）**：[Phase 02 代码审计](reports/phase02_code_audit_report.md) · [Phase 02 评估报告](reports/phase02_evaluation_report.md) · [Phase 02 vs 01 对比](reports/phase02_vs_phase01_comparison.md)

---

## 六、快速开始与复现指南

### 1. 本地运行全部 29 项自动化测试与物理一致性验证
```bash
# 克隆仓库并安装基础依赖
pip install -r requirements.txt

# 运行 Phase 01 + Phase 02 + Phase 02.1 全部 29 项测试
python -m pytest -v heightvision_core/tests/

# 可选：验证本地 CUDA GPU (FP32/FP16) 与 CPU Fallback
python scripts/local_gpu_verify.py --mode torch_gpu
python scripts/local_gpu_verify.py --mode cv_pipeline
```

### 2. Google Colab 云端 GPU 全量独立复测
将 [notebooks/phase02/12_phase02_1_independent_revalidation.ipynb](notebooks/phase02/12_phase02_1_independent_revalidation.ipynb) 上传至 Google Colab（选择 `T4` / `L4` GPU 运行时）并点击 **全部运行**，即可端到端复现 29/29 单元测试、CUDA 同步基准、`PersonSampleSelector` 样本审计图、保形区间拟合及六大分层评测结果。

---

## 七、已知局限与后续更新计划（Roadmap · 实验中待更新）

本项目当前处于实验验证期，以下 5 项问题已在 [phase02_1_open_issues.md](reports/phase02_1_cloud_run/phase02_1_open_issues.md) 中如实记录，并将作为下一阶段的重点攻克目标：

1. **脚部悬空/站台阶拦截增强（`t17`, `+58.03 cm`）**：在 `depth_estimator.py` 中独立保留 `raw_monocular_depth_ratio`，防止 `pnp_depth_ratio` 覆盖原始单目深度比导致 Criminisi 冲突检测失效；
2. **迈步抬脚与双足承重点锁定**：针对行走/迈步姿态（如 `cand_03` 左脚离地抬起导致约 `30 px` 偏移），改进为优先锁定更低侧承重足跟接触点，推动 Group A MAE 突破 `≤ 3.0 cm` 目标；
3. **头顶与脚底像素定位精度攻坚**：结合 SAM 2 掩码梯度与头发先验，继续压缩头顶/脚底 P95 误差向 `≤ 10 px` 逼近；
4. **RTMPose ONNX Runtime GPU 支持**：在云端/本地配置 `onnxruntime-gpu` 后补齐 RTMPose 的真实 CUDA EP 延迟与精度对比；
5. **真实摄影环境真值基准集与交互式工作台整合**：采集带测高仪/卷尺真实标签的多人多角度实拍数据集进行泛化验证，并推进统一专业测量工作台集成。
