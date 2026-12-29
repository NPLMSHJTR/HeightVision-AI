# HeightVision AI — Phase 04 初始代码与基线审计报告 (`phase04_initial_audit.md`)

- **审计基线**：Git Tag `v0.3.0-experimental`（Commit `ca2b2f3`，开发分支 `phase04-ground-truth-reliability`）
- **审计范围**：完整核查 Phase 01–03 核心代码库（`heightvision_core/`）、52 项自动化测试、Colab Tesla T4 实测结果（`PHASE03_FINAL_RESULTS.json`）及本地 RTX 4060 验证记录（`phase03_local_rtx4060_verify.json`）。

---

## 一、Phase 03 已验证能力盘点（真实可复现资产）

| 模块 / 文件 | 已验证能力 | 实测证据（T4 / 本地 RTX 4060） |
|---|---|---|
| `heightvision_core/pose/pose_estimator.py` | `WHOLEBODY133_SCHEMA` 显式索引校验、`rtmlib` 直传上游人体框去冗余 YOLOX、`inspect_rtmlib_active_providers()` 实证 | T4 CUDA EP `101.39 ms`（单人 640p `26.59 ms`），CPU vs CUDA 偏差 `0.0000 px`，足部可见率 `100%` |
| `heightvision_core/head_foot/foot_engine.py` | 9 类足态、鞋型初判（含正面透视防高跟误判）、SAM 2 外底接地与承重足锁定 | 合成 3D 全体 MAE 降至 `2.531 cm`（Group A `2.012 cm` / RMSE `2.301 cm`） |
| `heightvision_core/head_foot/head_engine.py` | WholeBody 下巴-眉心偏航不变颅高比（`0.83`）、帽子/长发补偿、结构化失败原因 | `t05/t08/t09/t17/t_groupE` 安全拒识 `100%`（5/5，误放行 `0%`） |
| `heightvision_core/fusion/landmark_fusion.py` | 保留各模型原始输出、归一化离群点剔除、双峰掩码裁决、显存预算选型 | 与上游 `SmartPoseRouter` 与 RTMPose CUDA 无缝协同 |
| `heightvision_core/geometry/real_world_geometry.py` | 标尺/A4/银行卡/ArUco (`DICT_4X4_50`)/棋盘格、去畸变、IPPE/`solvePnP`、共面单应守卫、8 字段 `RealWorldGeometryAudit` | 现场 ArUco `reproj = 0.0 px`、`pnp_distance = 1.0056 m`、`is_grounded_on_floor = False` |
| `heightvision_core/measurement/mode_b_estimator.py` | 基于 AWS S3 Amazon BodyM (`n=2,018`) 对齐与有界贝叶斯收缩的 `AllometricModeBEstimator` | `UniqueData` 21 名真人实拍 MAE `9.330 cm`（BodyM 对齐 `9.699 cm`），95% 覆盖率 `95.0%` |
| `heightvision_core/gpu/scheduler.py` | 5 模式双 GPU 调度器、RTMPose `2.44 GB` 显存闸门、懒加载、LRU 缓存、取消令牌与 OOM 降级 | 本地 RTX 4060 8GB（FP16 误差 `0.000975`、预估 `3250 MB`）与 T4 双端通过 |
| `heightvision_core/tests/` + `.github/workflows/ci.yml` | 52 项单元、融合、物理一致性与防泄露自动化测试 | 本地与 GitHub Actions Python 3.11 & 3.12 双绿通过 |

---

## 二、逐模块代码审计发现的 Phase 04 核心缺口（按严重度排序）

| 缺口编号 | 严重度 | 代码位置 / 数据域 | 审计发现与根因 | Phase 04 必须采取的改进措施 |
|---|---|---|---|---|
| **G-01** | **P0（最高）** | `Domain 2: real_photo_mode_a` | **真实摄影 Mode A 标定真值样本量为 `n=0`**。当前全部 Mode A 精度数字均来自合成 3D 针孔投影域，无法证明真实镜头畸变、自然光照与真人实拍下的 Mode A 绝对精度。 | 1. 深度审计所有公开实拍/多视角数据集并严格区分 5 类高度概念；2. 构建完整的自采实拍标定协议、`ground_truth_schema.json` 与 `GroundTruthCaptureKit`（可打印 ArUco/棋盘格、内参标定、地面平整与隐私本地化校验）。 |
| **G-02** | **P0（最高）** | `heightvision_core/head_foot/` + `Domain 1/3` | **无独立人工头顶/脚跟/脚尖/接地点像素标注体系**，且 1280×960 全体 P95 为头 `61.22 px` / 脚 `53.41 px`（尚未达 ≤10 px）。 | 开发专业 `HeightVisionAnnotationTool`（支持缩放、像素精标、轮廓多边形、双人盲标一致性、版本管理与 CSV/JSON 导出），并建立清晰/遮挡分组定位评测。 |
| **G-03** | **P1** | `foot_engine.py:224-306` | **膝下重度遮挡未识别/未拒识（Phase 03 OI-06）**：`t07_partial_occlusion` 膝下遮挡物截断腿部掩码造成 `77.7 px` 定位漂移与 `+8.02 cm` 身高误差，仍放行通过。 | 在 `FootLocalizationEngine` 新增膝下掩码截断/宽度突变与关键点缺失联合检测，强制输出 `invisible` 不可见状态、降低可信度或拒识，严禁靠固定比例伪造高置信度。 |
| **G-04** | **P1** | `foot_engine.py:479-510` | **鞋型分类缺厚底鞋 (`platform_thick_sole`) 且半斜正面偶发高跟鞋误报（OI-04）**：仅靠 2D 关键点斜率难以区分厚底鞋、高跟鞋与透视俯角。 | 新增足底轮廓拱形空隙率 + 脚跟局部形态/纹理特征，细化 `barefoot / sneaker_flat / platform_thick_sole / high_heel / boot_or_covered` 分类，并补全双脚深度不一致与复杂背景阴影抗扰。 |
| **G-05** | **P1** | `real_world_geometry.py:172-277` | **缺少显式误差传播与分方法适用前提矩阵**：当前 `unc_cm` 为分段累加，未按一阶误差传播分解像素定位误差、参照物尺寸误差、内参焦距误差与深度比误差的物理贡献。 | 在 `RealWorldGeometryEngine` 新增 `METHOD_PRECONDITIONS` 矩阵与解析/蒙特卡洛误差传播器 `propagate_measurement_error()`，并增强地面不平、非直立姿态与未知相机高度守卫。 |
| **G-06** | **P1** | `mode_b_estimator.py:171-349` | **缺少跨人群防误用守卫（成人比例误用于儿童/极端体型）与系统误差分解器**，且仅评估 2 种变体，未完成 5 模型对照（原始/异速/BodyM/融合/独立校准）。 | 新增儿童/异常头身比域外检测守卫、`ModeBErrorDecomposer`（按身高区间/姿态/鞋型/裁切/透视分解误差）与按 `person_id` 严格隔离的 5 模型对照实验。 |
| **G-07** | **P1** | `height_engine.py:40-163` | **Mode C 多视角仅停留在轻量 3 样本线性 DLT 辅助函数**：缺非线性 Bundle Adjustment、极线一致匹配、多视角轮廓融合、相机同步/运动残差检测以及**显式绝对尺度拒绝守卫（防无尺度 SfM 伪充身高）**。 | 建立独立 `MultiViewHeightMeasurementEngine`（`heightvision_core/geometry/multiview_engine.py`），并在 Colab 开展真实多视角相机标定（含同步误差/运动/不同焦距/遮挡/无尺度拒识）验证。 |
| **G-08** | **P1** | `quality_engine.py` | **模型置信度与真实测量误差的统计映射尚未校准**：当前 `overall` 仍为人工加权分，且等级枚举未完全对齐 Phase 04 `HIGH_CONFIDENCE / MEDIUM_CONFIDENCE / LOW_CONFIDENCE / UNRELIABLE / REJECTED`。 | 新建 `MeasurementReliabilityEngine`（`heightvision_core/quality/reliability_engine.py`），输出 8 项独立子可信度并通过独立验证集拟合保序统计误差曲线（Expected AE & P(|err|≤5cm)）。 |
| **G-09** | **P2** | `gpu/scheduler.py` | **尚未在本地 Windows 11 + RTX 4060 上验证多模型并发显存与卸载防泄漏**，且缺少面向未来桌面端 UI 的稳定统一 Facade API。 | 新建 `HeightVisionDesktopAPI`（`heightvision_core/api/desktop_api.py`）与显存生命周期卸载测试脚本，实测 RTX 4060 并发分配/卸载零泄漏。 |

---

## 三、Phase 04 保留资产与增量升级原则
- **100% 保留** Phase 01–03 所有源代码、52 项回归测试、历史报告（`reports/phase01*`, `phase02*`, `phase03*`）及全部 Notebooks；
- 所有 Phase 04 新能力以**增量扩展 + 向后兼容**方式集成，确保原有 52 项测试继续 100% 通过，并新增覆盖 Phase 04 全维度的独立自动化测试集。
