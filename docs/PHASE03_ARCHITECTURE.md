# HeightVision AI — Phase 03 系统技术架构说明 (`phase03_architecture.md`)

> 定位：将 HeightVision AI 从合成 3D 针孔实验基线（`v0.2.2-experimental`）升级为支持 **RTMPose CUDA 精准关键点融合、真实世界几何标定（Mode A）、去偏异速统计估算（Mode B）、真实摄影五层数据架构与显存感知统一 GPU 调度** 的专业跨领域身高测量引擎。

---

## 一、Phase 03 端到端架构图

```mermaid
flowchart TD
    IN["输入图像 + 相机内参/畸变 + 可选参照物/多视角"] --> SCH["UnifiedInferenceScheduler<br/>LOCAL_GPU_ONLY | CLOUD_GPU_ONLY | AUTO | HYBRID | CPU_FALLBACK<br/>显存监控 · 懒加载 · 结果缓存 · 任务取消 · 云上传强授权"]

    SCH --> DET["人体检测<br/>YOLO11m + RT-DETR-L (WBF 融合)"]
    DET --> SEG["两级实例分割<br/>YOLO11n-seg → SAM 2 Tiny 边界精修"]
    DET --> POSE["多模型姿态层<br/>RTMPose-m Wholebody (133pt CUDA EP, 显存闸门)<br/>ViTPose-base (PyTorch CUDA) · YOLO11n-pose"]

    SEG --> LMF["PrecisionLandmarkFusionEngine<br/>原始预测留存 · 几何一致性校验 · 异常剔除 (不盲目平均)"]
    POSE --> LMF

    LMF --> HENG["HeadTopLocalizationEngine<br/>短/长/卷发 · 戴帽 · 侧脸 · 抬头/低头 · 遮挡 · 上边缘裁切"]
    LMF --> FENG["FootLocalizationEngine<br/>WholeBody 足跟/脚尖 + SAM2 足廓 · 并拢/分开/迈步/抬脚/鞋型/裤脚/台阶斜坡"]

    IN --> RWG["RealWorldGeometryEngine (Mode A / C)<br/>标尺/A4/银行卡/ArUco/棋盘格 · solvePnP/IPPE · 畸变校正<br/>地平面 · Criminisi · 多视角 DLT · 残差与几何不确定性审计"]
    IN --> DEP["DepthEstimator (保留 Phase 02.2 护栏)<br/>独立保留 raw_monocular_depth_ratio · 双边足底深度断崖检测"]

    HENG --> HME["HeightMeasurementEngine"]
    FENG --> HME
    RWG --> HME
    DEP --> HME

    HME -->|"可靠几何约束满足"| MA["Mode A: Reference Calibrated / Mode C: Multiview 3D<br/>PnP × 原始单目 × Criminisi 三向交叉验证 + 独立 VAL 保形区间"]
    HME -->|"几何不足 / 无参照物"| MB["Mode B: AllometricModeBEstimator<br/>BodyM 真实异速比例先验 · 透视风险标记 · LOW_CONFIDENCE_ESTIMATE"]
    HME -->|"严重物理矛盾 / 裁切 / 非站立"| REJ["MeasurementQualityEngine 5 级评级与安全拒识<br/>HIGH | MEDIUM | LOW | UNRELIABLE | REJECTED"]

    MA --> EVAL["跨领域独立评测引擎 (绝不混合计算总 MAE)<br/>合成3D域 | 真实摄影Mode A | 真实摄影Mode B | 多视角域 | 复杂遮挡域"]
    MB --> EVAL
    REJ --> EVAL
```

---

## 二、五大新增/升级核心引擎契约

### 1. 精准关键点与头脚定位层
- **`heightvision_core/pose/pose_estimator.py`**
  - 明确导出并校验 **`WHOLEBODY133_SCHEMA`**（`0–16` COCO-17、`17=left_big_toe`、`18=left_small_toe`、`19=left_heel`、`20=right_big_toe`、`21=right_small_toe`、`22=right_heel`、`31=face_chin`、`42/47=eyebrows`），并提供 `validate_wholebody_index_mapping()` 契约核验；
  - RTMPose 支持直传上游 `person_boxes` 至内部 `pose_model`（避免重复 YOLOX 检测漏框），并在运行前实查 `session.get_providers()` 杜绝 CPU 冒充 CUDA。
- **`heightvision_core/head_foot/foot_engine.py` (`FootLocalizationEngine`)**
  - 显式识别并分类 9 类足部状态：`together_standing`, `apart_standing`, `mid_stride`, `single_foot_lifted`, `foot_occluded`, `trouser_covering_ankle`, `bottom_border_cropped`, `elevated_step_or_slope`, `unknown`；
  - 独立区分鞋型（`barefoot`, `sneaker_flat`, `high_heel`, `unknown`）及足底方向向量（`heel -> big_toe`）；
  - **严格禁止简单平均双脚脚尖或脚踝**：优先基于足底 `y`、关键点置信度、足跟-脚尖共面性及 SAM2 接地掩码锁定承重着地足；若无法判定接地点则降低质量或触发 Mode A 拒识。
- **`heightvision_core/head_foot/head_engine.py` (`HeadTopLocalizationEngine`)**
  - 显式识别头部姿态（`frontal`, `profile_side`, `pitch_down`, `pitch_up`, `oblique`）、发型/头饰（`short_hair`, `long_or_curly_hair`, `hat_or_headgear`）、头部遮挡与上边缘裁切；
  - 利用 WholeBody 下巴/眉弓 + 垂向眼肩锚点构建偏航不变颅高模型，从 SAM2 掩码中分离发顶/帽顶与解剖颅顶，并在失败时返回结构化 `failure_reason`。
- **`heightvision_core/fusion/landmark_fusion.py` (`PrecisionLandmarkFusionEngine`)**
  - 融合 RTMPose-m Wholebody、ViTPose-base、SAM2 轮廓等多模型输出；
  - 保存每个模型的原始坐标与置信度，按归一化跨模型欧氏距离（相对人体高度）计算几何一致性并剔除离群异常点（绝不盲目平均），同时支持显存不足自动降级与 CUDA/CPU 回退。

### 2. 真实摄影五层数据架构 (`heightvision_core/dataset/real_photo_dataset.py`)
- 五大严格隔离数据层：`real_photo_mode_a`、`real_photo_mode_b`、`real_photo_multiview`、`real_photo_occlusion`、`real_photo_unlabeled`；
- 强制执行 **双维防泄露校验**：`person_id` 跨划分零重叠 + `video_sequence_id` 同一视频连续帧禁止随机拆分到 train / val / test；
- 内置 14 项公开/学术数据集完整合规审计表（重点深度覆盖 **RICH、EgoBody、Human3.6M、MPI-INF-3DHP、Amazon BodyM、SHAPY/HBW、FIT3D、3DPW、UniqueData**），严格区分“SMPL/SMPL-X 拟合身高”与“独立测高仪真值”，严禁在无授权时下载或再分发数据。

### 3. 真实世界几何标定引擎 (`heightvision_core/geometry/real_world_geometry.py` — `RealWorldGeometryEngine`)
- 统一封装标尺、A4 纸、银行卡、ArUco（兼容 OpenCV 4.7+ `ArucoDetector` 与旧版 API）、棋盘格、相机畸变校正、`solvePnP / SOLVEPNP_IPPE`、地平面、Criminisi 与多视角 DLT 三角测量；
- 每次测量输出完整结构化几何审计记录：`camera_intrinsics`, `camera_extrinsics`, `reference_object_pose`, `ground_plane`, `calibration_method`, `calibration_residual`, `geometric_uncertainty`, `measurement_validity`；
- 显式校验参照物倾角（`plane_normal_tilt_deg`）、参照物接地坐标关系与深度一致性，约束不足时自动降级，绝不输出伪精确 Mode A 结果。

### 4. 去偏异速生长 Mode B 引擎 (`heightvision_core/measurement/mode_b_estimator.py` — `AllometricModeBEstimator`)
- 彻底废弃 Phase 02.2 中导致 `+21.45 cm` 正偏与 `197.45 cm` 硬触顶的损坏逆比例公式 `C_const / (seg / H)`；
- 改用基于 **Amazon BodyM 公开训练集（2,018 名真人 3D 扫描体测，与 UniqueData 21 人测试集零重叠）** 建立的 **有界异速比例贝叶斯收缩模型**：
  - 特征：头高占比（`head_h / H`）、肩宽占比（`shoulder_w / H`）、肩髋宽比（`shoulder_w / hip_w`，反映体型与性别二态性）、腿身比（`leg_h / H`）、躯干占比（`torso_h / H`）、轮廓高宽比（`mask_h / mask_w`）；
  - 通过特征中心化 + Ridge/Bayesian 强收缩避免单图噪声爆炸，绝不使用测试集固定偏置减法；
- 严格遵循 Section 6.3 规范输出：`estimated_height_cm`, `prediction_interval_cm`, `confidence_grade` (`LOW_CONFIDENCE_ESTIMATE`), `estimation_method`, `influencing_factors`, `perspective_risk`, `proportion_prior_dependent`, `suitable_for_actual_measurement = False`。

### 5. 统一 GPU 推理调度器 (`heightvision_core/gpu/scheduler.py` — `UnifiedInferenceScheduler`)
- 支持全部 5 种调度模式：`LOCAL_GPU_ONLY`, `CLOUD_GPU_ONLY`, `AUTO`, `HYBRID`, `CPU_FALLBACK`；
- 内置 **显存预算准入矩阵**（例如 RTMPose Wholebody CUDA EP 预估 `2,500 MB` 增量，若 RTX 4060 / T4 可用显存扣除安全余量后不足则自动降级至 `ViTPose-base` `~420 MB` 或 `CPUExecutionProvider`）；
- 支持模型懒加载、LRU 推理结果缓存（按图像 SHA-256 + 配置键）、FP16 与 TensorRT 可用性实测探测、协作式 `CancellationToken` 任务取消、实时 GPU 显存监控、OOM 自动清空缓存降级恢复以及云端上传显式用户授权校验。
