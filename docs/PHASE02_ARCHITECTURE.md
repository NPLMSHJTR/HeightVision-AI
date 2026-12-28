# HeightVision AI — Phase 02 技术架构说明 (High Precision Measurement Engine)

## 1. 总体分层架构

```text
Input Image(s) + Optional Intrinsics / Reference / User Cloud Consent
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Intelligent GPU Scheduler (Local GPU / Cloud GPU / Auto / Hybrid)       │
│  • Local GPU: CUDA + PyTorch + ORT-GPU + CPU Fallback + Local Cache     │
│  • Cloud GPU: Colab Pro / Cloud Server (Explicit User Consent Gate)     │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
        ▼                       ▼                       ▼
┌───────────────────┐  ┌─────────────────────┐  ┌─────────────────────────┐
│ Pluggable Detector│  │ Two-Stage Segmenter │  │ Smart Pose Router       │
│ • YOLO11n / m     │─▶│ L1: YOLO11-seg fast │─▶│ Fast: YOLO11n-pose      │
│ • RT-DETR-L       │  │ L2: SAM 2 head/foot │  │ Gate: completeness /    │
│ • NMS/SoftNMS/WBF │  │     & occlusion fix │  │ symmetry / feet check   │
└───────────────────┘  └─────────────────────┘  │ High: ViTPose / RTMPose │
                                                │ (True ORT EP verified!) │
                                                └───────────┬─────────────┘
                                                            │
        ┌───────────────────────────────────────────────────┘
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ HeadFootLocalizationEngine (Independent Crown & Ground-Contact Engine)  │
│  • Hair/Hat outer silhouette vs true skull crown + boundary uncertainty │
│  • Heel/Toe/Mask sole ground contact (NEVER ankle directly)             │
│  • Manual override with preserved auto baseline & delta recomputation   │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
        ┌───────────────────────┴───────────────────────┐
        ▼                                               ▼
┌────────────────────────────────────┐  ┌─────────────────────────────────┐
│ ReferenceCalibrationEngine         │  │ CameraGeometryEngine & Depth    │
│ • A4 / Card / Door / Ruler / ArUco │  │ • Relative vs Metric Depth guard│
│ • Checkerboard explicit-scale guard│  │ • Suspended-ref anomaly detector│
│ • cv2.solvePnP 3D distance & tilt  │  │ • Criminisi single-view ground  │
└───────────────┬────────────────────┘  │ • Coplanar-only Homography guard│
                │                       └───────────────┬─────────────────┘
                └───────────────────┬───────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ HeightMeasurementEngine + ModelFusionEngine + Conformal Calibrator      │
│  • Mode A: Reference Calibrated (Coplanar / Criminisi / solvePnP)       │
│  • Mode B: AI Visual Estimation (strictly labeled, never disguised)     │
│  • Mode C: Multi-view 3D Triangulation (DLT across calibrated views)    │
│  • Robust MAD + inverse-variance fusion + empirically calibrated 95% CI │
└───────────────────────────────┬─────────────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ MeasurementQualityEngine (5-Grade: HIGH/MEDIUM/LOW/UNRELIABLE/REJECTED) │
│  • Strictly decouples Model Confidence / Quality Score / CI / Error     │
└─────────────────────────────────────────────────────────────────────────┘
```

## 2. Phase 02 核心架构升级要点

1. **统计可复现闭环**：全部评测统计（MAE / RMSE / Median AE / P90 / P95 / 覆盖率 / 拒识率 / 成功测量率 / 分场景 / 分数据域）统一由 `HeightEvaluationEngine` 从同一份逐样本原始记录表生成，并同步落盘 CSV + JSON。
2. **数据域严格隔离**：`real_photo`、`synthetic`、`calibrated_3d_pinhole_projection` 强制分域汇报，不把受控 3D 投影精度等同于真实摄影泛化能力。
3. **两级分割 + 智能姿态路由**：兼顾速度与精度，低成本筛选常规样本，仅对头/脚边界、遮挡或关键点掉点样本触发 SAM 2 与 ViTPose-base，显著降低整体延时同时拉升关键点可见率。
4. **物理深度与几何解耦**：严禁将仿射相对逆深度用于直接比例换算；地面直立参照物优先使用 Criminisi 地平面交比几何，平面手持/墙面参照物在具备内参时采用 `solvePnP` 求解真实 3D 距离，Homography 严格限定于共面条件。
5. **跨平台与双 GPU 调度**：`LocalGPUEngine` 与 `CloudGPUEngine` 共享完全一致的算法与输出协议，由 `IntelligentGPUScheduler` 按硬件能力、负载、显存与用户显式云端授权状态调度执行。
