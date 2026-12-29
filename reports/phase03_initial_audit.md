# HeightVision AI — Phase 03 初始代码库与工程全面审计报告 (`phase03_initial_audit.md`)

> **审计基准**：GitHub 公开仓库 `NPLMSHJTR/HeightVision-AI`（`main` 提交 `3de53ba`，实验标签 `v0.2.2-experimental`，开发分支 `phase03-real-world-measurement` 切自 `phase02-high-precision` 最新提交 `140b3db`）。  
> **审计原则**：所有结论均直接来自源码逐行阅读与可复现运行核验，绝不照搬历史文档假设。

---

## 一、Git 状态、分支结构与硬件基线核验

| 检查项 | 实际核验结果 | 说明 |
|---|---|---|
| 当前分支与历史分支 | `phase03-real-world-measurement`（新建，切自 `phase02-high-precision@140b3db`）；保留 `main@3de53ba`、`phase02-high-precision`、`master` | Phase 01 → 02.2 历史代码与报告 100% 完整保留 |
| 已发布 Tags | `phase01-baseline`, `v0.2.1-experimental`, `v0.2.2-experimental` (GitHub Pre-release) | 全部标记实验态，未误标 Production Ready |
| 工作区状态 | Clean（0 未提交残留，0 `__pycache__` / `.pytest_cache`） | 4 项本地烟雾验证文件保留完好 |
| 已有自动化测试 | **34 / 34 passed**（本地 Python 3.12 / Colab T4 Python 3.13 / GitHub Actions CI 全绿） | 含 Phase 01 (9) + 02 (8) + 02.1 (12) + 02.2 (5) |
| 本地硬件环境 | Windows 11 + **NVIDIA GeForce RTX 4060 (8,188 MiB, CUDA 12.6, PyTorch 2.14.0+cu126)**；另配 Python 3.11 / 3.12 双环境 | 可验证 RTX 4060 FP16/FP32 与显存预算保护 |
| 云端实验环境 | Google Colab Pro **Tesla T4 (15 GB, CUDA 13.0, PyTorch 2.14.1+cu130, `onnxruntime-gpu 1.32.0`)** | 仅用于研发与独立评估，不冒充长期生产服务 |

---

## 二、核心模块逐项源码审计

### 1. `depth_estimator.py` 与 Phase 02.2 `t17` 防回退核验（状态：**可靠保留，需护栏守护**）
- **实查代码**：`heightvision_core/depth/depth_estimator.py`
- **已验证能力**：
  - 严格区分 `metric_meters`、`relative_affine_inverse`、`geometric_ground_proxy` 与 `solvepnp_3d`；
  - 永久独立保留 `raw_monocular_depth_ratio`（L280–283），绝不被 `pnp_depth_ratio` 覆盖；
  - 针对真实 Depth Anything V2 在 `t17`（踩 +35 cm 木箱）上表现出的双边足底-地面深度断崖（实测 `-0.4265` vs 全部 18 例落地样本 `< 0.096`），通过 `abs(foot_floor_depth_jump) >= 0.22` + `pnp_depth_ratio >= 1.20` + 细长标尺基座防混叠保护，实现 `t17` **100% 拒识** 且 `t16` **+0.34 cm 零误报**。
- **防回归红线**：Phase 03 升级几何与定位引擎时，**禁止删除或覆盖 `raw_monocular_depth_ratio`、`foot_floor_depth_jump` 与 `test_p022_01/02/05` 物理一致性测试**。

### 2. `camera_geometry.py` 与 `reference_detector.py`（状态：**基础扎实，需升级为 `RealWorldGeometryEngine`**）
- **实查代码**：`heightvision_core/geometry/camera_geometry.py` (860 行)、`heightvision_core/reference/reference_detector.py` (814 行)
- **已验证能力**：
  - Phase 02.1 已彻底修复 Bug #1（非落地参照物禁止按 `bbox.y2` 反推相机高度）与倾斜校正单应符号 $H = K R_x(+\theta_{\text{pitch}}) R_z(-\theta_{\text{roll}}) K^{-1}$；
  - `solve_reference_pnp` 已采用 `SOLVEPNP_IPPE` 并校验 `intrinsics_verified`、重投影残差与平面倾角；
  - 已支持 `a4_paper / bank_card / door_frame / ruler_100cm / checkerboard / aruco_marker / custom`。
- **存在不足（技术债务）**：
  1. 尚未封装独立的 **`RealWorldGeometryEngine`** 统一记录 `camera_intrinsics`, `camera_extrinsics`, `reference_object_pose`, `ground_plane`, `calibration_method`, `calibration_residual`, `geometric_uncertainty`, `measurement_validity`；
  2. ArUco 自动检测（`_detect_aruco`）需兼容 OpenCV 4.7+ 新 API (`cv2.aruco.ArucoDetector`) 与旧版 API，且需校验用户确认的物理边长 `scale_confirmed`；
  3. 当参照物大幅倾斜（平面法向倾角 > 25°）或人物处于台阶/斜坡时，缺少显式的斜坡/倾斜参照物不确定性量化传递。

### 3. `pose_estimator.py` 与 `HeadFootLocalizationEngine`（状态：**重点升级对象**）
- **实查代码**：`heightvision_core/pose/pose_estimator.py` (740 行)、`heightvision_core/head_foot/localizer.py` (586 行)
- **关键审计发现**：
  1. **RTMPose-m Wholebody 尚未正式接入主流程融合，且 `pose_estimator.py:448` 存在冗余检测瓶颈**：当前 `self._model(image_bgr)` 每次调用都会运行 `rtmlib` 内部自带的 YOLOX 检测器，再与上游 `YOLO11m + RT-DETR-L WBF` 框做 IoU 匹配——既浪费算力，又在遮挡/裁切时因内部 YOLOX 漏检导致回退低置信度轮廓先验；应优先直接向 `pose_model(image_bgr, bboxes=...)` 喂入上游检测框，并安全回退；
  2. **COCO-WholeBody 133 索引核实**：已对照 MMPose / `rtmlib` 官方定义确认 `0–16` 为标准 COCO-17，`17=left_big_toe, 18=left_small_toe, 19=left_heel, 20=right_big_toe, 21=right_small_toe, 22=right_heel`，`23–90` 为 68 面部点（含下巴/眉弓）；但当前 `localizer.py` 把头顶与脚底耦合在单一类中，且尚未独立建模 **足底方向、鞋型（赤脚/运动鞋/高跟鞋）、裤脚遮踝、双脚前后不同深度、斜坡/台阶** 等细粒度足部场景，也尚未独立评估 **Heel / Toe 定位误差**；
  3. **多模型关键点融合缺失**：`SmartPoseRouter` 目前仅在轻量模型触发异常时二选一替换，缺少保留多模型原始预测与置信度、执行几何一致性校验与异常坐标剔除的 **`PrecisionLandmarkFusionEngine`**；
  4. **头/脚定位像素误差**：Phase 02.2 合成 3D 域 Group A 头顶 P95 = `17.1 px`、脚底 P95 = `55.2 px`（`cand_03` 复杂背景/暗光下脚部掩码偏短 ~28 px），接入 RTMPose Wholebody 真实足跟/脚尖关键点是突破这一瓶颈的核心抓手。

### 4. `height_engine.py` Mode B 根因法医诊断（**本次审计最重大发现**）
- **实查代码**：`heightvision_core/measurement/height_engine.py:775–833` (`_estimate_anthropometric_visual_prior`)
- **精确复现 Phase 02.2 Mode B `+21.45 cm` 系统正偏与 `197.45 cm` 触顶的数学根因**：
  ```python
  h_from_head = np.clip(11.2 * (person_h_px / crown_to_eye), 125.0, 215.0)
  h_from_sh   = np.clip(30.5 * (person_h_px / crown_to_sh), 130.0, 210.0)
  shrunk = 0.65 * np.median([h_from_head, h_from_sh]) + 0.35 * 169.5
  # 当两者同时触顶: median(215.0, 210.0) = 212.5 -> 0.65*212.5 + 0.35*169.5 = 197.45 cm！
  ```
- **物理与统计学根本缺陷（绝非简单减固定偏置能解决）**：
  1. **逆比例公式在异速生长（Allometry）上数学不成立**：公式 `H = C_const / (seg_px / H_px)` 隐含假设“头顶到肩峰（30.5 cm）和头顶到眼线（11.2 cm）在不同身高人群中是绝对常数”。而真实人体测量学（ANSUR II / Amazon BodyM 2,505 人）表明：**头肩距几乎与身高呈线性正比（`~0.175 × H`）**！把一个几乎与身高成正比的无量纲比值放在分母上求倒数，不仅对偏矮/女性受试者（真实头肩距 `~27 cm` 而非 `30.5 cm`）产生必然高估，而且会把 10% 的视角仰拍/头发扣除误差放大成 **+30~+45 cm 爆炸性正偏**，直接撞上 `197.45 cm` 硬上限；
  2. **缺乏多特征异速回归、透视风险识别与诚实输出规范**：未利用肩宽/身高、腿长/躯干比、体型轮廓宽细比与 BodyM 真实人群统计先验，也未输出规范化的 `LOW_CONFIDENCE_ESTIMATE`、透视风险标记与影响因素清单。

### 5. `gpu/engine.py`（状态：**需升级为 `UnifiedInferenceScheduler`**）
- **实查代码**：`heightvision_core/gpu/engine.py:296–390` (`IntelligentGPUScheduler`)
- **技术债务**：
  - 当前仅支持 4 种模式（缺 `CPU_FALLBACK`），只返回静态路由字典，尚未实现 **模型懒加载/缓存、RTMPose CUDA 2.44 GB 显存准入闸门（防止 RTX 4060 8 GB 与 YOLO+SAM2+DepthAnything 并发 OOM）、FP16 / TensorRT 探测、推理结果缓存、任务取消令牌、显存实时监控与 OOM 自动降级恢复**。

### 6. 数据集管理与评测体系（状态：**需扩展 5 子层 `real_photo_dataset` 与全维度关键点/拒识指标**）
- **实查代码**：`heightvision_core/dataset/real_photo_catalog.py`, `heightvision_core/evaluation/evaluator.py`
- **已验证能力**：已实现 `calibrated_3d_pinhole_projection` 与 `real_photo` 域严格隔离（`synthetic_and_real_mixed_in_domain_strata = False`）及 11 项数据集初步调研。
- **待补齐项**：
  - 需建立规范化的 5 分层 `real_photo_dataset` 架构（`real_photo_mode_a`, `real_photo_mode_b`, `real_photo_multiview`, `real_photo_occlusion`, `real_photo_unlabeled`）并新增 **同视频连续帧防拆分泄露检查 (`sequence_id` / `video_id` isolation)**；
  - 需深度调研并归档 **RICH、EgoBody、Human3.6M、MPI-INF-3DHP、Amazon BodyM** 的商业/训练/再分发许可与 SMPL/SMPL-X 网格高度 vs 独立体测真值边界；
  - 评测模块需补充 **Heel MAE/P95、Toe MAE/P95、Occlusion Detection Rate、False Landmark Rate、正确拒识率、错误放行率、Mean Bias** 与 **四域独立分栏对比**。

---

## 三、现有模块可复用度与 Phase 03 风险矩阵

| 现有模块 | 可复用度 | Phase 03 调整方案 | 主要风险与缓解策略 |
|---|---|---|---|
| `depth/depth_estimator.py` | **95% 保留** | 保留 `raw_monocular_depth_ratio` 与 `t17` 双边深度断崖；增加斜坡/台阶辅助接口 | 风险：新代码误覆写单目深度比 → 由 `test_p022_01/02/05` 强门禁锁定 |
| `geometry/camera_geometry.py` & `reference/` | **85% 复用** | 新增 `RealWorldGeometryEngine` 统一封装 ArUco/棋盘格/IPPE/地平面/残差与不确定性；强化倾斜参照物与斜坡告警 | 风险：OpenCV 版本 ArUco API 差异 → 封装兼容层 + 单测覆盖 |
| `head_foot/localizer.py` & `pose/` | **70% 复用 + 拆分升级** | 拆建独立 `FootLocalizationEngine`、`HeadTopLocalizationEngine`、`PrecisionLandmarkFusionEngine`；RTMPose 支持直传 WBF 框与 WholeBody-133 索引契约校验 | 风险：RTMPose CUDA 占 2.44 GB 显存致 OOM → 接入 `UnifiedInferenceScheduler` 显存闸门与自动降级 ViTPose/CPU |
| `measurement/height_engine.py` | **80% 复用 + Mode B 重写** | 保留 Mode A/C 与三向验证；以基于 BodyM 训练集统计先验的 `AllometricModeBEstimator` 替换损坏的逆比例公式，严格禁止测试集调参或硬减固定偏置 | 风险：无参照物单图本质不可观绝对尺度 → 强制输出 `LOW_CONFIDENCE_ESTIMATE` 与诚实宽区间，绝不伪装 Mode A |
| `gpu/engine.py` | **65% 复用 + 升级** | 新增 `UnifiedInferenceScheduler`（5 模式 + 懒加载 + 结果缓存 + 任务取消 + 显存监控 + OOM 恢复 + 云上传强制授权） | 风险：本地 RTX 4060 与 Colab T4 驱动/CUDA 差异 → 运行时动态探测 FP16/ORT/TRT |
| `evaluation/evaluator.py` & `dataset/` | **80% 复用 + 扩展** | 扩展 5 类 `real_photo_dataset`、视频帧隔离检查、足跟/脚尖/拒识安全性指标与四域独立报告 | 风险：第三方门控数据集无权限下载 → 仅做合规元数据审计与可直下公开集（UniqueData + BodyM 公开 CSV）实测，绝不虚构数据 |

---

## 四、Phase 03 模块化实施方案总览

1. **RTMPose CUDA 与精准定位子系统**：`heightvision_core/head_foot/foot_engine.py` (`FootLocalizationEngine`)、`heightvision_core/head_foot/head_engine.py` (`HeadTopLocalizationEngine`)、`heightvision_core/fusion/landmark_fusion.py` (`PrecisionLandmarkFusionEngine`)，并向后兼容聚合于 `HeadFootLocalizationEngine`。
2. **真实摄影数据集与 BodyM 研究子系统**：`heightvision_core/dataset/real_photo_dataset.py`（5 子层 + `person_id` & `video_sequence_id` 防泄露 + RICH/EgoBody/Human3.6M/MPI-INF-3DHP/BodyM 完整合规审计）。
3. **Mode A 真实几何引擎**：`heightvision_core/geometry/real_world_geometry.py` (`RealWorldGeometryEngine`，整合 ArUco/棋盘格/A4/银行卡/标尺/IPPE/Criminisi/多视角 3D 与完整几何审计字段)。
4. **Mode B 异速生长估算引擎**：`heightvision_core/measurement/mode_b_estimator.py` (`AllometricModeBEstimator`，基于真实人群异速统计而非损坏逆比例公式，附带透视风险与 `LOW_CONFIDENCE_ESTIMATE` 规范输出)。
5. **统一 GPU 调度引擎**：`heightvision_core/gpu/scheduler.py` (`UnifiedInferenceScheduler`)。
6. **评测、12 套模块化 Colab Notebooks 与全量回归测试**：严格覆盖合成 3D 域、真实摄影 Mode A、真实摄影 Mode B、多视角域与复杂遮挡/姿态域，零跨域混算。
