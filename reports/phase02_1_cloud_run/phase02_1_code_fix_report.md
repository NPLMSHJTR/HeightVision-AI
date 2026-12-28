# HeightVision AI — Phase 02.1 核心缺陷代码修复报告

> **开发原则**：严格保留 Phase 01 与 Phase 02 全部历史模型配置、数据集与实验记录，采用增量精准修复，所有修复均有独立单元测试、物理一致性测试及 Google Colab Pro (`Tesla T4`) 独立云端复测佐证。

---

## 一、修复清单与代码级变更定位

### 修复 1：相机离地高度几何计算、参照物接地状态核验与倾斜校正符号修复（Task 1）

| 文件位置 | 原缺陷根因 | Phase 02.1 精确修复 | 验证效果 |
|---|---|---|---|
| [schemas.py](../../heightvision_core/schemas.py) | 缺少参照物接地置信度、PnP 位姿有效性、相机高度来源与地平面不确定性标记 | 为 `ReferenceObjectResult` 新增 `is_grounded_on_floor`、`ground_contact_confidence`、`reference_pose_valid`、`reference_bottom_height_cm`、`pnp_intrinsics_verified`、`pnp_tvec_m`、`placement_type`；为 `CameraGeometryResult` 新增 `camera_height_source`、`camera_height_confidence`、`horizon_confidence`、`ground_plane_uncertain` | 全字段序列化至 JSON 报告，100% 可审计 |
| [reference_detector.py](../../heightvision_core/reference/reference_detector.py) | 所有参照物均未严格区分落地与悬浮；`solvePnP` 未校验内参真伪 | 强制默认 `a4_paper / bank_card / checkerboard / aruco_marker / handheld` 为 `is_grounded_on_floor=False, ground_contact_confidence=0.0`；仅 `door_frame / ruler_100cm` 具备落地先验；`solve_reference_pnp` 校验内参核验标志 (`intrinsics_verified`) 与退化四边形，显式注明「重投影误差为零不等同于身高测量正确」 | 单元测试 `test_01..test_05` 全通过；未核验内参时即使 `reproj=0.0px` 仍标 `reference_pose_valid=False` |
| [camera_geometry.py](../../heightvision_core/geometry/camera_geometry.py) | ① 第 248 行对所有参照物统一用 `bbox.y2 - horizon_y` 推算相机高度，导致悬浮 A4 纸把相机高度从 `1.40m` 坍缩至 `0.50m`；② `_build_rectification_homography` 中 `p_rad = -pitch_deg` 符号相反且 `Rz @ Rx` 顺序颠倒，反而将 `11°` 俯仰放大成 `22°` | ① 新增 `_validate_reference_ground_contacts`（利用地平线位置 + 站立人物交比不变量 `h_cam/H_p` 拦截错误接地标注并清零 `reference_bottom_height_cm`）；仅允许 `known_calibrated_input`、`grounded_reference_horizon` 或 `pnp_with_known_ref_elevation` 推算相机高度，悬浮未知参照物一律输出 `camera_height_m=None, camera_height_source="unknown"`；② 先估算 `roll_deg` 并旋正线段后再求竖直消失点，修正 `H = K @ Rx(+pitch_deg) @ Rz(-roll_deg) @ K^-1` | 物理一致性测试 `test_10` 通过（悬浮高度 `0.50–1.55m` 变化时相机高度严格不变）；云端 `t03` 从 `-114.53 cm` 降至 **`-3.06 cm`**、`t13a` 俯仰 `11°` 降至 **`-2.98 cm`**、`t13c` 俯仰 `11°+滚转 4°` 从 `+9.17 cm` 降至 **`-1.53 cm`** |
| [depth_estimator.py](../../heightvision_core/depth/depth_estimator.py) | ① `cam_h = geometry.estimated_camera_height_m or 1.40` 在相机高度未知时伪造 `1.40m`；② `geometric` 后端直接对悬浮参照物读取 `dmap[bbox.y2]` | ① 严格要求 `estimated_camera_height_m is not None` 且 `camera_height_source != "unknown"` 且 `reference_pose_valid` 才计算 `pnp_depth_ratio`；② 禁止在 `geometric` 模式下对非落地参照物按 `bbox.y2` 读取地平面深度 | `t15_suspended_a4_unknown_elev` 正确输出 `camera_height_source=unknown`、`pnp_depth_ratio=null`，不再伪造 `-89.43 cm` 标定 |
| [height_engine.py](../../heightvision_core/measurement/height_engine.py) & [quality_engine.py](../../heightvision_core/quality/quality_engine.py) | Criminisi 对非落地参照物宽松放行；倾斜后仍在未校正坐标系算 Criminisi；缺少几何不足质量上限 | ① Criminisi 严格要求 `is_grounded_on_floor and ground_contact_confidence >= 0.60`，并在倾斜场景自动使用校正后水平虚拟相机坐标；② 对手持/未知悬浮/地平面不确定场景严格降级或拒绝高精度标定，绝不给出 `HIGH` | `t15` 降级为 `ai_visual_estimation (LOW, -7.49 cm)`，无任何虚假 `HIGH` 输出 |

---

### 修复 2：属性驱动测试样本选择器与 A–F 显式分组（Task 2）

- **新增模块**：[sample_selector.py](../../heightvision_core/dataset/sample_selector.py)
- **消除固定下标 `cutouts[0]`**：`PersonSampleSelector` 基于全部 8 项属性（检测框、实例掩码面积、完整度、上下左右 4 边界接触、站立姿态、关键点可见率及头脚可见性）独立审计每位候选人物并按质量分确定性排序。
- **云端实测筛选结果（6 名候选人）**：
  - `real_bus_multiperson_cand_02`（score `0.9841`, `comp=1.0, vis=1.0, standing_straight`）与 `cand_03`（score `0.9588`）→ 选入 **Group A（完整站立标定组）** 与 **Group F（多人不同深度组）**。
  - `real_bus_multiperson_cand_01`（原 `cutouts[0]` 左边缘半身裁切 + 蹲姿）与 `cand_04`（右边缘裁切）→ **从 Group A 剔除，但完整保留于 Group B（边缘裁切压力组）与 Group E（非站立姿态压力组）**，绝不删除困难样本。
  - `real_zidane_sport_cand_01`（下边界脚裁切）→ **Group D**；`cand_02`（脚部不可见）→ `rejected_low_quality`。
- **样本可视化审计图**：已生成并保留 [phase02_1_sample_audit_grid.png](phase02_1_sample_audit_grid.png)。

---

### 修复 3：7 类解耦极端场景重构与保形区间宽度审计（Task 3 & Task 4）

- **重构文件**：[stress_test_builder.py](../../scripts/stress_test_builder.py)（新增 `build_phase02_1_revalidation_suite`，原 Phase 02 生成函数保持兼容）、[evaluator.py](../../heightvision_core/evaluation/evaluator.py)（升级 `ConformalIntervalCalibrator.audit_interval_performance` 与 6 分层 `phase02_1_reporting_strata`）、[12_phase02_1_independent_revalidation.ipynb](../../notebooks/phase02/12_phase02_1_independent_revalidation.ipynb)（新增多目标 IoU 匹配，杜绝多人场景 `person_id` 错配）。
- **独立 `val` 集重新拟合保形校准器（`n=6`, 零 `test` 泄露）**：
  - 修复 Bug #1 后，`scale_factor` 从 `10.1415` 收敛至 **`3.1189`**，`additive_floor_cm` 从 `55.41 cm` 骤降至 **`1.498 cm`**（`anomalous_calibration_interval_warning = False`）。
  - 独立测试集 95% 区间覆盖率达 **`94.74%`**（18/19，未校准 `1.96σ` 为 `89.47%`），平均区间宽度从 Phase 02 的 `~111 cm` 收缩至 **`23.92 cm`**（中位 **`23.82 cm`**），并如实报告 `5` 个宽于 `30 cm` 的异常宽区间样本。
