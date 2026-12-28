# HeightVision AI — Phase 02 真实代码审计报告

**审计对象**：Git 基线标签 `phase01-baseline`（commit `6aae205`，工作分支 `phase02-high-precision`）  
**审计原则**：基于实际源代码逐行核查，不重写可靠模块，仅做增量定位与修复，保留所有现有配置、数据集与 Phase 01 原始实验记录。

---

## 一、已有功能代码映射与保留资产

| 核心模块 | 代码路径 | 行数 | 审计结论 | 保留价值 |
|---|---|---:|---|---|
| 数据协议 | `heightvision_core/schemas.py` | 523 | 核心 dataclass 完整，需增量扩展 Phase 02 Section 9 统一字段并向后兼容 | **保留并扩展** |
| 数据集管理 | `heightvision_core/dataset/manager.py` & `catalog.py` | 402 | 12 字段 + `person_id` 防泄露校验 + SQLite/JSON 双存已正确实现且通过测试 | **保留并增补数据域隔离与人工标注协议** |
| 人体检测 | `heightvision_core/detection/detector.py` | 346 | 支持 YOLO11/RT-DETR/HF/OpenCV fallback，缺 Soft-NMS/NMS/WBF 对比与多维分组 mAP | **保留并增量升级** |
| 人体分割 | `heightvision_core/segmentation/segmenter.py` | 324 | 支持 SAM 2 / YOLO-seg / GrabCut，缺「YOLO-seg 粗分割 + SAM 2 头/脚/遮挡区精细修正」两级流水线与边界不确定性输出 | **保留并增量升级** |
| 姿态估计 | `heightvision_core/pose/pose_estimator.py` | 527 | 姿态/膝角/躯干倾角逻辑正确，但默认模型弱且 **RTMPose 存在虚假 CUDA 标记 Bug** | **修复 Bug 并增加 ViTPose 默认候选 + 智能二次路由** |
| 头顶脚底定位 | `heightvision_core/head_foot/localizer.py` | 489 | 已严格避免直接使用鼻子/脚踝，但缺少独立误差评价、明确标注协议与姿态/遮挡不确定度输出 | **升级为 `HeadFootLocalizationEngine`** |
| 参照物识别 | `heightvision_core/reference/reference_detector.py` | 574 | 支持 A4/银行卡/门框/标尺/棋盘格/ArUco，但 **棋盘格硬编码 `3.0cm` 方格致 63.6cm 系统误差**，缺 `solvePnP` 3D 距离估计 | **修复 Bug 并升级为 `ReferenceCalibrationEngine`** |
| 相机几何 | `heightvision_core/geometry/camera_geometry.py` | 579 | **Criminisi 单视图地平面测量公式经 3D 针孔测试实测误差仅 0.34–1.62 cm**，表现极佳！需强化共面守卫（Homography 仅用于共面）与 `solvePnP` 联用 | **核心算法保留，增强几何守卫** |
| 深度估计 | `heightvision_core/depth/depth_estimator.py` | 295 | 逆深度方向正确，但 **把仿射相对逆深度直接取倒数当作距离比**，导致细支架悬浮 A4 纸误判（`-48.5 cm`） | **必须重构相对深度/公制深度隔离与悬浮异常检测** |
| 核心测量引擎 | `heightvision_core/measurement/height_engine.py` | 698 | 三模式框架正确（含多视角 DLT 0.00cm 实测误差），但 **预测区间系启发式构造（覆盖率仅 50%）**，缺保形/残差统计校准 | **保留三模式并升级校准区间与标准输出字段** |
| 多模型融合 | `heightvision_core/fusion/model_fusion.py` | 253 | WBF 与 MAD 离群剔除逻辑扎实，不简单平均，需补充 NMS/Soft-NMS 对照与更细粒度冲突溯源 | **保留并扩展** |
| 质量评估 | `heightvision_core/quality/quality_engine.py` | 295 | 10 维真实指标无随机项，需升级为 `HIGH/MEDIUM/LOW/UNRELIABLE/REJECTED` 5 级并解耦模型置信度/质量分/预测区间 | **保留并重构 5 级体系** |
| 误差评估 | `heightvision_core/evaluation/evaluator.py` | 289 | **存在统计口径过滤 Bug**，导致良好子集拒识数统计失真；缺少逐样本 CSV 导出与独立头/脚定位误差指标 | **高优先级修复** |
| 双 GPU 接口 | `heightvision_core/gpu/engine.py` | 293 | ONNX 导出兼容 Bug 已定位；缺 **Intelligent GPU Scheduler**、云端上传授权门控及 CPU/GPU 内存与加载/推理拆分计时 | **保留并增量扩展** |

---

## 二、逐项发现的真实 Bug 与系统误差根因（含精确代码行号）

### Bug 1（严重 — 统计口径不一致）：`heightvision_core/evaluation/evaluator.py:243`
- **现象**：Phase 01 原始 JSON 中 `calibrated_good_condition_subset` 报告 `count=7, rejected_with_gt_count=0`，但实际上良好标定场景共有 **8 例**（含 `cal_01_standing_a4` 被拒识）。
- **代码定位**：`evaluator.py:243` 的 `good_subset` 过滤条件写为：
  `if s.is_calibrated_good_condition and s.measurement_mode in ("reference_calibrated", "multiview_geometry") ...`
  因为被拒识样本的 `measurement_mode == "rejected"`，该过滤条件把拒识样本直接剔除出 `good_subset`，导致 `good_subset` 的 `rejected_with_gt_count` 恒为 `0`，掩盖了真实拒识率（1/8 = `12.5%`）！
- **同时存在的问题**：
  1. `evaluator.py:184` 未单独输出 `total_labeled_samples`、`success_measurement_rate`、`rejection_rate`。
  2. 未导出逐样本原始 CSV/JSON 表，外部复核不够透明。
  3. 未按 `data_domain`（真实照片 / 合成照片 / 3D 精确投影）强制分域统计。
- **修复方案**：`good_subset` 仅按输入拍摄条件（`is_calibrated_good_condition`）筛选，绝不按预测输出 `measurement_mode` 事后过滤；所有指标从同一张原始逐样本表重新计算，并导出 `per_sample_predictions.csv` + `per_sample_predictions.json`。

### Bug 2（严重 — 虚假 GPU 标记）：`heightvision_core/pose/pose_estimator.py:282`
- **现象**：Colab 实测 `onnxruntime` 仅启用了 `['AzureExecutionProvider', 'CPUExecutionProvider']`（无 `CUDAExecutionProvider`），但 `PoseEstimator` 在 `rtmpose_m` 初始化时未检查真实生效的 ORT Provider，导致基准报告把 `1193.20 ms` 的 CPU 推理错误标记为 `"device": "cuda"`！
- **代码定位**：`pose_estimator.py:282` 直接将 `self.device` 设为 `"cuda"`，传入 `rtmlib` 后静默回退至 CPUExecutionProvider。
- **修复方案**：加载 `rtmlib` / `onnxruntime` 前强制查询 `onnxruntime.get_available_providers()`，仅当 `"CUDAExecutionProvider"` 实际存在且会话绑定成功时才记录 `execution_provider="CUDAExecutionProvider"` 与 `device="cuda"`，否则明确标记 `device="cpu"` 与 `execution_provider="CPUExecutionProvider"`。

### Bug 3（严重 — 系统缩放偏差 -25%）：`heightvision_core/reference/reference_detector.py:198`
- **现象**：`cal_03_standing_checker` 自动检测棋盘格时出现 `-63.61 cm` 系统误差（预测 `118.39 cm` vs 真值 `182.00 cm`）。
- **代码定位**：`reference_detector.py:198` 写死 `sq_cm = float(meta.get("square_size_cm", 3.0))`，当棋盘格真实方格尺寸为 `4.0 cm`（或任意其他印刷尺寸）时，内角点物理高宽被系统性低估 `3/4 = 0.75×`。
- **修复方案**：自动棋盘格检测默认标记 `scale_confirmed = False`（除非用户/配置文件显式指定实测格距或由已知物理边长 ArUco 锚定），并提供 `square_size_cm` 显式参数 + 显著告警，禁止隐式假定未知印刷棋盘格的物理尺寸。

### Bug 4（严重 — 相对逆深度误用导致 -48.5 cm 误差）：`heightvision_core/depth/depth_estimator.py:134` 与 `heightvision_core/measurement/height_engine.py:275,358`
- **现象**：`cal_05_standing_a4_far` 中 A4 纸位于与人物相同深度（4.8m）的细支架上，但相对深度模型 `Depth Anything V2 Small` 将背景墙前的悬浮白纸估为更近/更远（`Z_p/Z_r = 0.83`），导致引擎跳过 `coplanar_rectified_reference` 并用仿射相对逆深度比把身高乘以 `0.83`（误差 `-48.47 cm`）。
- **公式缺陷**：单目相对深度网络输出满足仿射关系 $d = a / Z + b$（含未知平移偏置 $b$），直接取 `depth_map = 1.0 / disp` 并不满足 $Z_p / Z_r = d_r / d_p$，在背景跃变强烈的细支架/悬浮小纸张上误差极大！
- **修复方案**：
  1. 严格区分 `relative_depth`（仅用于粗略排序与明显前后景异常报警）、`metric_depth`（Depth Anything V2 Metric）、`solvepnp_3d_distance`（基于已知参照物四角的 OpenCV `cv2.solvePnP` 真实 3D 距离）与 `criminisi_ground_plane`。
  2. 新增 **悬浮/细支架参照物深度异常检测**（检查参照物边缘内外深度梯度跳变与局部方差，识别背景渗漏或细支架导致的单目深度失真）。
  3. 仅当具备 `solvePnP` 距离、`metric_depth` 或可验证同地平面 Criminisi 几何时才执行跨深度米制换算；绝不拿仿射相对逆深度直接缩放标定身高！

### Bug 5（高优先级 — 预测区间未校准，覆盖率仅 50%）：`heightvision_core/measurement/height_engine.py:486`
- **现象**：Phase 01 实测整体 95% 区间覆盖率仅 `50.0%`，良好标定子集仅 `57.1%`，远低于声明的 95%。
- **代码定位**：`height_engine.py:486` 仅凭启发式公式 `1.96 * est_unc * (1.35 - 0.35 * quality_eval.overall_score)` 构造区间，未在独立校准集上统计实际残差分布。
- **修复方案**：实现独立 `ConformalIntervalCalibrator`（基于验证/校准集绝对残差或标准化残差的分位数 $q_{1-\alpha}$ 校准），严格区分模型置信度、测量质量分、统计预测区间与实际测量误差。

### Bug 6（高优先级 — 姿态掉点与缺少智能二次路由）：`heightvision_core/pipeline.py:76`
- **现象**：Phase 01 默认 `yolo11m-pose` 在侧面人像上关键点可见率仅 `58.2%`，直接引发 `cal_01` 拒识与 `cal_05 / cal_09 / cal_14` 精度下滑。
- **修复方案**：升级默认高精度候选为 **`vitpose_base`**，并建立 **两级智能姿态路由（`SmartPoseRouter`）**：轻量模型（`yolo11n_pose`）先推理 → 检查关键点完整度、置信度、左右肢体对称性、足部（踝/跟/尖）可见性 → 异常即自动路由至 `vitpose_base`（或启用 CUDA EP 的 `rtmpose_m`）→ 仍不可靠则执行安全拒识或提示人工修正。

### Bug 7（中优先级 — Benchmark 指标维度不足与缺真实 GT 分割评估）：`detection/detector.py` & `segmentation/segmenter.py`
- **现象**：Phase 01 基准未分离模型加载耗时与纯推理耗时，未统计 CPU 内存与 P50/P95 延时，未记录权重 SHA-256 哈希，且 SAM 2 自一致性 `IoU=1.0` 容易被误解为 100% 真值精度。
- **修复方案**：建立统一 `UnifiedModelBenchmark` 框架（严格记录加载耗时、预热、均值/P50/P95 推理耗时、GPU 峰值显存、CPU RSS 增量、真实执行 Provider、权重哈希与独立 GT 分割/头脚定位误差）。

---

## 三、Phase 02 增量修改清单

1. **统计与评测重建**：修复 `evaluation/evaluator.py` 统计口径、补齐拒识率/成功测量率、增加逐样本 CSV/JSON 导出、按数据域分域统计、独立头/脚像素误差评估、Detection Precision/Recall/F1/mAP 分组评估、保形预测区间校准器。
2. **统一 Benchmark 框架**：新增 `heightvision_core/evaluation/benchmark.py`（加载时间 vs 推理时间、P50/P95、GPU VRAM + CPU RAM、真实 Execution Provider、模型版本与权重哈希）。
3. **检测升级**：`detection/detector.py` + `fusion/model_fusion.py` 增加 NMS / Soft-NMS / WBF 三策略对照与多维分组评估。
4. **两级实例分割**：`segmentation/segmenter.py` 新增 `TwoStagePersonSegmenter`（Level 1 `YOLO-seg` + Level 2 `SAM 2` 头顶/鞋底/遮挡区精细修正），输出轮廓质量评分、遮挡区域与边界不确定性。
5. **姿态升级与智能路由**：`pose/pose_estimator.py` 修复 RTMPose ORT Execution Provider 检测，新增 `SmartPoseRouter` 与 `ViTPose-base` 默认高精度候选。
6. **核心定位与几何升级**：升级 `HeadFootLocalizationEngine`、`ReferenceCalibrationEngine`（`solvePnP` 3D 距离 + 棋盘格格距保护）、`DepthEstimator`（严格区分相对/公制深度 + 悬浮支架异常检测）、`CameraGeometryEngine`（Homography 共面守卫）。
7. **测量、质量与双 GPU 调度升级**：升级 `HeightMeasurementEngine`（Phase 02 Section 9 标准输出 + 校准预测区间）、`MeasurementQualityEngine`（5 级体系）、`IntelligentGPUScheduler`（Local/Cloud/Auto/Hybrid + 云端上传显式授权）。
8. **17 类压力测试集 + 13 个模块化 Colab Notebooks + 完整自动化测试与文档**。
