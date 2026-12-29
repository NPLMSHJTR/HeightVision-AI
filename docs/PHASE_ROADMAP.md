# HeightVision AI — 完整分阶段研发路线与演进档案（Phase 01 → Phase 05 → Phase 06）

本文件以时间顺序完整记录 **HeightVision AI** 每一阶段的研发目标、核心架构变更、在真实测试中发现并修复的深层 Bug、实测数据对比以及对应的代码/报告/Notebook 入口，便于研究者和开发者快速追溯完整演进脉络。

> **核心工程信条**：`物理正确性 > 真实测量可信度 > 泛化能力 > 模型速度 > Benchmark 数字`。任何阶段均**绝不**通过修改标签、删除困难样本、测试集反向调参或混合跨域 MAE 来制造虚假精度提升。

---

## 全阶段核心指标演进总览

| 阶段 | Git Tag / 状态 | 自动化测试 | 合成 3D Group A MAE / RMSE | 合成 3D 全体 (`n=23`) MAE / RMSE | 安全拒识正确率 | 真实摄影 Mode B (`UniqueData 21人`) MAE / 偏差 / 95% 覆盖 | RTMPose CUDA EP |
|---|---|---:|---:|---:|---:|---|---|
| **Phase 01** | `phase01-baseline` | 9 passed | — | `18.90 / 30.62 cm` | 未独立统计 | `0` 例 | 未启用（误标 CPU `1193 ms`） |
| **Phase 02** | 代码审计与升级 | 17 passed | — | `23.63 / 40.30 cm` *(暴露3大Bug)* | 存在误拒/漏拒 | `0` 例 | 未激活（已纠偏如实报 CPU） |
| **Phase 02.1** | `v0.2.1-experimental` | 29 passed | `3.33 / 4.20 cm` | `7.67 / 14.87 cm` | `t17` 漏检 (`+58.03 cm`) | `0` 例 (`2` 无标签排除) | 未激活 |
| **Phase 02.2** | `v0.2.2-experimental` | 34 passed | `2.19 / 3.38 cm` | `4.84 / 6.53 cm` | `100%` (`t17` 拦截) | `21.64 cm` / `+21.45 cm` / `50.0%` | 独立实测 `127.42 ms` (`13.31×`) |
| **Phase 03** | `v0.3.0-experimental` | 52 passed | `2.012 / 2.301 cm` | `2.531 / 3.523 cm` *(↓47.7%)* | `100.0%` (`5/5`, 误放行 `0%`) | `9.330 cm` / `+6.596 cm` / `95.0%` *(BodyM对齐 `9.699 cm`)* | 正式接入融合 `101.39 ms` (`0.0000 px`) |
| **Phase 04** | `v0.4.0-experimental` | 64 passed | `2.003 / 2.294 cm` | `2.218 / 3.073 cm` *(↓12.4%, 覆盖 `94.1%`)* | `100.0%` (`6/6`, 含 `t07` 膝下遮挡) | `6.866 cm` (5折隔离校准, Bias `-0.01 cm`, 覆盖 `94.7%`) / `10.695 cm` (零拟合) | 并发零泄漏实证 (`0.0 MB` 漂移) + Mode C BA 10 场景 |
| **Phase 05** | **`v0.5.0-experimental`** | **75 passed** | **`2.003 / 2.294 cm`** | **`2.218 / 3.073 cm`** *(AURC `2.238 cm`, CI `[1.36, 3.27]`)* | **`100.0%` (+Mode C 4/4 `mv08`/动态姿态全拦截)** | **`6.866 cm` (ECE `0.0268`, Bootstrap CI `[4.22, 10.02] cm`, 严标 `AI ESTIMATE`)** | **Colab T4 ORT `1.32.0` CUDA EP `69.0 ms` (`12.65×`) + RTX 4060 `441 img/s` & `0.0 MB` 零泄漏** |

---

## Phase 01 — 核心算法引擎基线构建（`phase01-baseline`）

- **目标**：建立模块化 Python AI 身高测量引擎基线，搭建检测/分割/姿态/头脚定位/参照物/几何/深度/测量/融合/质量/评估/双 GPU/可视化 15 个核心模块。
- **交付物**：
  - 核心引擎骨架 `heightvision_core/` + Gradio 交互实验工作台 + 多页 PDF 报告模块；
  - 5 大公开数据集研究档案（COCO / CrowdHuman / Human3.6M / MPII / Open Images）与 12 字段防身份泄露数据管理器；
  - Colab 基线 Notebook：[notebooks/HeightVision_Phase01_Colab.ipynb](../notebooks/HeightVision_Phase01_Colab.ipynb)。
- **暴露的真实问题**：
  1. 拒识样本与成功测量样本统计口径未完全分列；
  2. `YOLO11m-pose` 复杂视角关键点可见率仅 `58.24%`；
  3. 默认 ONNX Runtime 未激活 CUDA EP，却曾被误记为 GPU 耗时；
  4. 未经独立 `val` 集校准的 `1.96σ` 区间覆盖率仅 `50.0%`。

---

## Phase 02 — 全面技术审计、模型升级与 17 类压力测试

- **目标**：先审计后升级，重写单源评估统计框架，建立统一 CUDA 同步 Benchmark 与 17 类极端压力测试。
- **核心升级**：
  - 引入 `YOLO11m + RT-DETR-L` WBF 检测融合（`mAP@0.5 = 1.0000`）；
  - 引入 `YOLO11n-seg + SAM 2 Tiny` 两级实例分割精修；
  - 引入 `SmartPoseRouter`（轻量姿态异常时自动升级 `ViTPose-base`，可见率 `58.24% → 90.59%`）；
  - 引入 `cv2.solvePnP` 标定与独立 `val` 集 `ConformalIntervalCalibrator` 保形区间校准；
  - 构建 13 个模块化可断点恢复 Colab Notebooks：[notebooks/phase02/](../notebooks/phase02/)。
- **压力测试抓出的 3 个深层根因 Bug**：
  1. **Bug #1 (`camera_geometry.py:248`)**：对悬浮 A4/棋盘格错误套用 `bbox.y2` 反推相机离地高度，导致相机高度坍缩与 `-114.53 cm` 极端误差；
  2. **Bug #2 (测试选样污染)**：旧脚本固定下标 `cutouts[0]` 误把边缘裁切蹲姿人物塞入完整站立测试组；
  3. **Bug #3 (俯仰校正矩阵取反)**：`_build_rectification_homography` 符号和乘序反了，放大了 `11°` 倾斜误差。
- **关键报告**：
  - [Phase 02 代码审计报告](../reports/phase02_code_audit_report.md)
  - [Phase 02 vs Phase 01 对比](../reports/phase02_vs_phase01_comparison.md)
  - [Phase 02 架构文档](../docs/PHASE02_ARCHITECTURE.md)

---

## Phase 02.1 — 根因修复、物理一致性测试与独立复测（`v0.2.1-experimental`）

- **目标**：零删除困难样本，保持模型稳定，彻底修复 Phase 02 发现的 3 个根因并重做独立 Colab T4 复测。
- **核心修复**：
  1. 重构参照物接地契约（`is_grounded_on_floor`、`ground_contact_confidence`、`reference_pose_valid`、`camera_height_source`），新增 **悬浮参照物高度不变性物理测试**；
  2. 修正倾斜校正单应矩阵 $H = K R_x(+\theta_{\text{pitch}}) R_z(-\theta_{\text{roll}}) K^{-1}$；
  3. 新增属性驱动 `PersonSampleSelector`，显式划分 A–F 组，边缘裁切人物完整保留在压力组；
  4. 重构 7 类解耦极端场景并重新独立拟合保形校准器（`29/29` 测试通过，全体 3D MAE 从 `23.63 cm` 降至 `7.67 cm`）。
- **关键报告**：
  - [Phase 02.1 完整评估报告 PDF](../reports/phase02_1_cloud_run/phase02_1_final_evaluation_report.pdf)
  - [Phase 02.1 修复报告](../reports/phase02_1_cloud_run/phase02_1_code_fix_report.md)

---

## Phase 02.2 — 三向深度交叉验证、RTMPose CUDA 实证与首轮真实摄影评测（`v0.2.2-experimental`）

- **目标**：彻底拦截 `t17` 脚部悬空/站台阶异常、在 Tesla T4 实证 `onnxruntime-gpu` CUDA EP，并完成公开真实摄影数据集调研与隔离评测。
- **核心突破**：
  1. 永久保留 `raw_monocular_depth_ratio`，建立 **PnP × 原始单目深度 × Criminisi × 足底-地面深度断崖 (`|jump| >= 0.22`)** 三向交叉验证，`t17`（踩 35 cm 台阶）100% 触发安全拒识，同时 `t16`（异深落地标尺）零误报（`+0.34 cm`）；
  2. 在 Colab T4 (`CUDA 13.0`) 上实证 `onnxruntime-gpu 1.32.0` `CUDAExecutionProvider` 激活，RTMPose 提速 **`13.31×`**（`1696.51 ms → 127.42 ms`，数值误差 `0.0000 px`）；
  3. 合法拉取公开 `UniqueData/body-measurements-dataset`（21 名真人全身照）建立完全隔离的 `real_photo` 评测层，诚实暴露 Mode B 系统正偏 `+21.45 cm`（MAE `21.64 cm`）。
- **关键报告**：
  - [Phase 02.2 完整评估报告 PDF](../reports/phase02_2_cloud_run/phase02_2_final_evaluation_report.pdf)
  - [四阶段对比（Phase 01 → 02.2）](../reports/phase02_2_four_stage_comparison.md)
  - [公开真实摄影数据集调研](../data/REAL_PHOTO_DATASETS_SURVEY.md)

---

## Phase 03 — 真实世界测量、WholeBody CUDA 融合与跨域智能（`v0.3.0-experimental`，当前版本）

- **目标**：将 RTMPose WholeBody-133 CUDA 正式接入核心定位融合流水线；重构真实世界几何引擎（ArUco / IPPE / 畸变 / 倾斜降级）；深度研究 Amazon BodyM 并重做 Mode B 估算；升级统一双 GPU 调度器；建立严格的五大独立数据域评测体系。
- **核心研发成果**：
  1. **RTMPose-m WholeBody-133 CUDA 正式接入 + 直传检测框去冗余 YOLOX**：
     - 显式声明并单元测试验证 `WHOLEBODY133_SCHEMA` 索引映射（`17..22` 足跟/大小脚趾、`31/42/47` 下巴/眉心）；
     - 跳过内部重复 YOLOX，直接传入上游 WBF 人体框，T4 CUDA EP 平均延迟降至 **`101.39 ms`**（单人 640p `26.59 ms`，CPU vs CUDA 最大偏差 **`0.0000 px`**，足部可见率 **`100%`**）；
  2. **独立足底与头顶定位引擎 + `PrecisionLandmarkFusionEngine`**：
     - `FootLocalizationEngine` 覆盖 9 类足态、鞋型判别（含正面视角防误判守卫）、SAM 2 外底锚定与承重足锁定；
     - `HeadTopLocalizationEngine` 结合下巴-眉心偏航不变颅高比（`0.83`）与 SAM 2 发际轮廓，提供结构化遮挡/裁切失败原因；
     - 推动 **合成 3D 全体 MAE 从 `4.84 cm → 2.531 cm`（降幅 `-47.7%`）**，**Group A MAE `2.012 cm` / RMSE `2.301 cm`**，**安全拒识正确率 `100.0%`（5/5）**；
  3. **真实世界几何引擎（`RealWorldGeometryEngine`）**：
     - 支持标尺 / A4 / 银行卡 / ArUco（`DICT_4X4_50` 实测重投影误差 `0.0 px`，测距 `1.0056 m`）/ 棋盘格标定、去畸变、IPPE/`solvePnP`、共面单应守卫与倾角/俯仰/滚转自动降级，输出 8 字段 `RealWorldGeometryAudit`；
  4. **Mode B 异速先验重构 + 现场 AWS S3 Amazon BodyM 审计**：
     - 现场直连公开 `s3://amazon-bodym` 统计 `2,505` 名真人数据（`train n=2,018` 性别均衡均值 `170.80 cm`，Ridge 预测 MAE `4.961 cm`）；
     - 发现并修正 BodyM 外髋/内档与 COCO 内部髋关节的解剖语义差异，采用有界贝叶斯收缩 `AllometricModeBEstimator`（绝不做测试集减固定偏置作弊），将 21 名真人实拍 Mode B **MAE 从 `21.64 cm` 压降至 `9.330 cm`（默认先验）/ `9.699 cm`（BodyM 对齐），偏差下降 `-69.2%`，95% 覆盖率从 `50.0%` 提升至 `95.0%`**，并严格保持 `LOW_CONFIDENCE_ESTIMATE` 声明；
  5. **统一 GPU 调度器（`UnifiedInferenceScheduler`）**：
     - 落地 5 种运行模式、RTMPose 2.44 GB 显存闸门、懒加载、LRU 缓存、取消令牌与 OOM 自动恢复，并在本地 **RTX 4060 8GB** 实测通过；
  6. **12 个轻量化模块化 Colab Notebooks**（`notebooks/phase03/01`–`12`，4–48 KB 无卡顿）与 **52/52 项跨 Python 3.11/3.12 自动化测试**。
- **Phase 03 完整 15 项交付物索引**：
  - [初始代码审计报告 (`phase03_initial_audit.md`)](../reports/phase03_initial_audit.md)
  - [技术架构说明 (`phase03_architecture.md`)](../reports/phase03_architecture.md)
  - [14 个真实摄影数据集调研 (`phase03_real_dataset_survey.md`)](../reports/phase03_real_dataset_survey.md)
  - [Amazon BodyM 现场审计研究 (`phase03_bodym_research.md`)](../reports/phase03_bodym_research.md)
  - [RTMPose CUDA 接入报告 (`phase03_rtmpose_cuda_integration_report.md`)](../reports/phase03_rtmpose_cuda_integration_report.md)
  - [Mode A 真实几何测量报告 (`phase03_mode_a_geometry_report.md`)](../reports/phase03_mode_a_geometry_report.md)
  - [Mode B 无参照物估算报告 (`phase03_mode_b_estimation_report.md`)](../reports/phase03_mode_b_estimation_report.md)
  - [五大独立数据域对比报告 (`phase03_four_domain_comparison.md`)](../reports/phase03_four_domain_comparison.md)
  - [Phase 03 完整评估报告 PDF (`phase03_full_evaluation_report.pdf`)](../reports/phase03_full_evaluation_report.pdf)
  - [遗留问题与下阶段计划 (`phase03_open_issues.md`)](../reports/phase03_open_issues.md)
  - [12 个 Phase 03 Colab Notebooks](../notebooks/phase03/) · [原始 CSV / JSON 实测数据](../reports/phase03_cloud_run/)

---

## Phase 04 — 真实摄影真值体系、场景自适应定位与测量可靠性攻坚（`v0.4.0-experimental`）

- **核心交付与突破**：
  1. **真实摄影 Mode A 真值基础设施**：18 个数据集五类高度概念合规核查（明确 `n=0` 阻塞绝不造假），交付 18 字段 `data/ground_truth_schema.json`、`GroundTruthCaptureKit`（可打印 ArUco/棋盘格 + 现场采集质检 + 隐私本地守卫）与 30–50 人实拍采集协议；
  2. **人工像素标注工作台 (`HeightVisionAnnotationTool`)**：零依赖纯离线 HTML5 Canvas 缩放精标工具、严禁虚构遮挡坐标、`AnnotationStore` 版本管理、双人独立盲标一致性（Euclidean px / Cohen's κ / 多边形 IoU & Dice）与 CSV/JSON 导入导出；
  3. **14 场景自适应头顶/足底定位**：关闭 Phase 03 OI-06（`t07` 膝下遮挡 100% 识别并安全拒识，全体 3D MAE 再降至 `2.218 cm`、95% 覆盖率升至 `94.12%`），缓解 OI-04（`UniqueData` 高跟误报由 `9/21` 压降至 `2/21`），新增厚底鞋与双足深度不一致守卫；
  4. **Mode A 9 项解析误差传播 + Mode B 儿童域外防误用与 5 模型隔离对照**：`RealWorldGeometryEngine.propagate_measurement_error()` 分解全部误差源；`ModeBErrorDecomposer` 完成身高区间/比例/鞋型分解与 5 折 `person_id` 隔离校准（MAE `6.866 cm`, Bias `-0.012 cm`, 覆盖 `94.7%`）；
  5. **Mode C 多视角三维测量引擎 (`MultiViewHeightMeasurementEngine`)**：纯 NumPy Huber-LM Bundle Adjustment、异构焦距、成对极线自动剔除遮挡视角、轮廓一致性校验、**100% 拒绝无尺度 SfM**；
  6. **8 维 PAVA 保序可信度引擎 (`MeasurementReliabilityEngine`) + `HeightVisionDesktopAPI`**：本地 RTX 4060 (`2770 / 5212 MB`) 与云端 Tesla T4 (`4352 MB`) 双端多轮并发卸载 **`0.0 MB` 显存漂移零泄漏实证**，全部 **64/64** 测试跨 Python 3.11 / 3.12 通过；
  7. **全套 13 项科研报告与高清 PDF**：见 [Phase 04 PDF](../reports/phase04_full_evaluation_report.pdf) · [五域对比](../reports/phase04_cross_domain_comparison.md) · [未决项清单](../reports/phase04_open_issues.md) · [Colab Notebook](../notebooks/phase04/01_phase04_full_evaluation.ipynb)。

---

## Phase 05 — 真实世界验证基础设施、18 点双人边界标注与精密校准（`v0.5.0-experimental`，当前版本）

- **核心交付与突破**：
  1. **P0 真实人体 Ground Truth 采集与隐私生命周期**：`SubjectAnonymizer`（阻断姓名/手机号/邮箱/身份证/路径）、`PhysicalHeightSession`（身高尺校准与重复测量极差质控，严禁模型反填真值）、`verify_image_integrity`（图像完整性与重复 SHA-256）、知情同意撤回/一键删除与数据集防篡改 SHA-256 清单；Domain 2 实拍 Mode A 诚实保持 `n = 0 (WAITING_FOR_REAL_DATA)`；
  2. **P1 18 点人体关键边界双人标注与仲裁体系**：显式分离真实解剖学头顶 vs 可见头发最高点、足跟/脚尖/鞋底边界/地面接触点 vs 脚踝，新增语义审计、Undo/Redo、防算法覆盖保护、双人有符号偏差与 P50/P90/P95、第三方独立仲裁与共识真值，交付 6× 高清放大镜离线标注台 [`heightvision_annotator_v05.html`](desktop_lab/heightvision_annotator_v05.html)；
  3. **P2 HeadFoot 7 字段单点证据契约与 OI-04B 修复**：新增头部模糊/低分辨/侧倾、足底地面阴影检测与鞋底非解剖身高警示，修复普通运动鞋误判厚底鞋问题（`0.255 -> 0.295`）；
  4. **P3–P5 Mode A/B/C 精度与安全升级**：4 类参照物分类 + 11 字段 Mode A 契约；Mode B 距离/焦距分解 + Split-Conformal 可靠性校准曲线（`ECE = 0.0268`）+ Bootstrap 95% CI；Mode C `mv08` 双目水平基线共极线盲区与跨视角动态姿态 100% 安全拒识（有效场景 MAE `0.092 cm`）；
  5. **P6–P8 五域 AURC 评测、10 页面 Apple Aurora White 实验室 UI 与双端实测**：交付 `Phase05ScientificEvaluator`、5 级严格徽章与 1/10/100 批处理桌面 API、[`heightvision_desktop_lab.html`](desktop_lab/heightvision_desktop_lab.html)；本地 **RTX 4060 8GB**（Batch 100 `2.26 ms/img` / `441.4 img/s`，5 轮 `0.0 MB` 泄漏）与云端 **Colab Pro Tesla T4**（`ORT 1.32.0 CUDAExecutionProvider` 实证 RTMPose `69.0 ms` / `12.65×` 提速，5 轮 `0.0 MB` 泄漏，**75/75** 测试全绿）。
  - **关键入口**：[PHASE05_FINAL_REPORT.md](../PHASE05_FINAL_REPORT.md) · [Phase 05 PDF](../reports/phase05_full_evaluation_report.pdf) · [Phase 05 Colab](../notebooks/phase05/01_phase05_full_validation.ipynb)

---

## Phase 06（规划中 — 实拍真值采集闭环与双人精标微调）

1. **真实摄影 Mode A 现场采集（30–50 人采集目标）**：利用 P0 `GroundTruthCaptureKit` 完成知情同意实拍采集，**取得独立实测集后再确立合理真实摄影精度目标（绝不提前承诺 MAE ≤ 2 cm）**；
2. **双人盲标真实边界集 & P95 ≤ 10 px 攻关**：基于 P1 18 点 6× 放大镜标注器与第三方仲裁产出 ≥200 张真实像素边界金标准并微调边界精修头；
3. **硬件同步多摄 Mode C 实拍与桌面端安装包打包**。
