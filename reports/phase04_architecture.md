# HeightVision AI — Phase 04 技术架构设计说明 (`phase04_architecture.md`)

> 核心架构理念：**真实数据优先 · 物理约束优先 · 独立验证优先 · 显式识别何时测不准**

---

## 一、Phase 04 端到端系统架构

```mermaid
flowchart TD
    subgraph S1["真值采集与人工标注基础设施 (Phase 04 新增)"]
        G1["GroundTruthCaptureKit<br/>ground_truth_schema.json · ArUco/棋盘格生成<br/>内参标定 · 地面平整检查 · 隐私本地守卫"]
        G2["HeightVisionAnnotationTool<br/>缩放像素精标 · 多边形轮廓 · 不可见状态<br/>双人独立盲标一致性 (ICC/MAD) · 版本化导出"]
    end

    subgraph S2["统一推理调度与桌面端 API (Windows RTX 4060 / Colab T4 / CPU)"]
        API["HeightVisionDesktopAPI<br/>load / measure_image / measure_multiview / unload<br/>多模型显存生命周期与零泄漏守护"]
        SCH["UnifiedInferenceScheduler<br/>5模式 · RTMPose 2.44GB 闸门 · FP16 · 缓存 · 取消"]
        API --> SCH
    end

    subgraph S3["场景自适应精细感知层"]
        DET["YOLO11m + RT-DETR-L (WBF)"]
        SEG["YOLO11n-seg → SAM 2 精修"]
        POSE["SmartPoseRouter (ViTPose-base) + RTMPose WholeBody-133 CUDA"]
        HF["Scenario-Adaptive Head & Foot Fusion<br/>HeadTopLocalizationEngine (长发/蓬松/帽子/低头/侧头/遮挡)<br/>FootLocalizationEngine (14场景: 膝下遮挡拒识/厚底/高跟/迈步/异深/斜坡/台阶)"]
        DET --> SEG --> HF
        DET --> POSE --> HF
    end

    subgraph S4["物理几何、去偏估算与多视角三维引擎"]
        MA["Mode A: RealWorldGeometryEngine<br/>10场景前提矩阵 · ArUco/棋盘格/PnP/IPPE/Criminisi<br/>一阶解析+蒙特卡洛误差传播"]
        MB["Mode B: AllometricModeBEstimator + ModeBErrorDecomposer<br/>儿童/极端体型域外防误用 · 5模型隔离对照 · 误差分解"]
        MC["Mode C: MultiViewHeightMeasurementEngine (新增)<br/>极线Sampson过滤 · DLT+LM Bundle Adjustment<br/>多视角轮廓一致性 · 同步误差检测 · 严拒无尺度SfM"]
    end

    subgraph S5["统计学可信度与五域隔离评测层"]
        REL["MeasurementReliabilityEngine (新增)<br/>8项子可信度 · 独立验证集保序误差校准<br/>HIGH/MEDIUM/LOW_CONFIDENCE | UNRELIABLE | REJECTED"]
        EV["Five-Domain Isolated Evaluation<br/>1.合成3D | 2.实拍Mode A | 3.实拍Mode B | 4.实拍/标定Mode C | 5.复杂遮挡"]
    end

    SCH --> DET
    HF --> MA --> REL
    HF --> MB --> REL
    HF --> MC --> REL
    REL --> EV
    G1 -. "受控真值验证" .-> EV
    G2 -. "人工像素真值" .-> EV
```

---

## 二、Phase 04 新增与升级模块清单

| 模块路径 | 类型 | 核心职责 |
|---|---|---|
| `data/ground_truth_schema.json` | 新增规范 | 18 字段真实摄影身高真值 JSON Schema（严格区分 5 类高度来源与知情同意状态） |
| `heightvision_core/dataset/ground_truth_capture.py` | 新增模块 | 自采 Mode A 标定工具包：可打印 ArUco / 棋盘格生成、内参标定、地面平整与俯仰/滚转采集质检、受试者隐私本地校验 |
| `heightvision_core/annotation/annotation_tool.py` | 新增模块 | `HeightVisionAnnotationTool` 核心引擎 + 独立 HTML5 Canvas 交互标注器 + 双人标注一致性审计（Euclidean MAE/P95、可见性 Cohen's κ、版本追溯、CSV/JSON 导出） |
| `heightvision_core/head_foot/foot_engine.py` | 深度升级 | 覆盖全部 14 场景：膝下遮挡截断检测与禁伪造高置信、厚底鞋/高跟鞋轮廓空隙判别、双足深度差、复杂背景阴影抑制、斜坡/台阶守卫 |
| `heightvision_core/head_foot/head_engine.py` | 深度升级 | 区分短发/长发/蓬松卷发/帽子、低头/抬头/侧脸几何适配、头部遮挡严格返回 `invisible`/低置信不伪造 |
| `heightvision_core/geometry/real_world_geometry.py` | 深度升级 | 10 场景分方法适用前提矩阵 + `propagate_measurement_error()` 一阶误差传播（逐项分解像素/标定/尺寸/俯仰/深度方差） |
| `heightvision_core/geometry/multiview_engine.py` | 新增模块 | `MultiViewHeightMeasurementEngine`：双/多相机去畸变、极线匹配、DLT + LM Bundle Adjustment、多视角轮廓投影校验、同步运动残差检测、强制绝对尺度验证（拒绝无尺度 SfM） |
| `heightvision_core/measurement/mode_b_estimator.py` | 深度升级 | 儿童/异常体型防误用守卫、`ModeBErrorDecomposer` 多维误差分解、5 模型（原始/异速/BodyM/融合/独立校准）按 `person_id` 隔离对照接口 |
| `heightvision_core/quality/reliability_engine.py` | 新增模块 | `MeasurementReliabilityEngine`：8 维子可信度分解 + 独立验证集保序回归（将可信度分数统计映射至预期误差与 5cm 命中概率）+ 5 级标准输出 |
| `heightvision_core/api/desktop_api.py` | 新增模块 | 桌面端稳定统一接口 `HeightVisionDesktopAPI`（支持加载/单图/多视角/主动卸载释放显存与 VRAM 泄漏自检） |
| `heightvision_core/tests/test_phase04_ground_truth_and_reliability.py` | 新增测试 | 全面覆盖真值 Schema、标注双人一致性、14 场景头脚定位、误差传播、儿童域外拦截、多视角 BA 与无尺度 SfM 拒识、可信度统计校准与桌面 API |

---

## 三、关键数据与安全不变量
1. **五类高度概念严格分离**：`stadiometer_true_height_cm`（物理测高仪真值）≠ `smpl_estimated_height_cm` ≠ `multiview_3d_keypoint_height_cm` ≠ `image_pixel_height` ≠ `monocular_geometry_height_cm`；
2. **隐私红线**：受试者实拍原图、私密测量 CSV 与含 PII 的同意记录一律禁止入库 Git；代码库仅存脱敏 Schema、采集协议与汇总统计；
3. **拒绝优先原则**：凡关键点不可见被遮挡、无绝对尺度约束、相机同步运动残差过大或存在严重物理冲突，一律优先输出 `REJECTED` 或显式降级，绝不输出伪精确厘米值。
