# HeightVision AI — Phase 03 Mode A 真实世界几何标定引擎报告 (`phase03_mode_a_geometry_report.md`)

---

## 一、`RealWorldGeometryEngine` 核心几何约束规则

1. **8 项结构化几何审计留痕**：每次测量输出 `camera_intrinsics`, `camera_extrinsics`, `reference_object_pose`, `ground_plane`, `calibration_method`, `calibration_residual`, `geometric_uncertainty`, `measurement_validity`。
2. **`solvePnP / SOLVEPNP_IPPE` 边界护栏**：明确只提供相机与已知三维参照物之间的 6-DoF 相对位姿；缺失参照物与地面坐标关系时，**严禁反推相机离地高度**。
3. **平面单应性共面限制**：`verify_coplanar_homography_allowed()` 严禁对不同深度平面的人物与参照物直接套用单应性矩阵；参照物平面倾角 `plane_normal_tilt_deg > 42°` 或相机俯仰 `> 28°` / 滚转 `> 20°` 时自动降级至 Mode B。
4. **PnP × 原始单目深度 × Criminisi 三向交叉验证**：保留 Phase 02.2 `raw_monocular_depth_ratio` 独立留存机制，并在 Phase 03 将足底地面断崖探针锚定至真实外鞋底轮廓（修复 Run 1 漏拦）。

---

## 二、Colab Tesla T4 Mode A & Mode C 实测结果

| 标定方法 / 场景 | 样本数 | MAE (cm) | RMSE (cm) | 95% 区间覆盖率 | 关键审计验证 |
|---|---:|---:|---:|---:|---|
| 全部 Mode A (`reference_calibrated`) 合成 3D | 17 | **2.118** | **2.788** | 88.2% | 含俯仰 11°、滚转 6°、低照度、运动模糊、跨深度 |
| 组 A 完整站立良好标定 (`A_complete_standing`) | 6/7 | **2.012** | **2.301** | 83.3% | 达标（≤3 cm / ≤5 cm）；`t05` 近距脚裁切正确拒识 |
| 跨深度地面 1m 标尺 (`t16_diff_depth_ground`) | 1 | **0.17** | 0.17 | 100.0% | Criminisi 地平面消除深度差，零误报 |
| 多人不同深度 (`t06_multiperson_diff_depth`) | 2 | **0.39** | 0.392 | 100.0% | 近/远两人独立标定（-0.43 cm / +0.35 cm） |
| 门框标定 (`t14_ref_doorframe`) | 1 | **0.90** | 0.90 | 100.0% | 接地门框准确恢复相机高度 |
| 棋盘格标定 (`t14_ref_checkerboard`) | 1 | **1.44** | 1.44 | 100.0% | 悬浮棋盘格未伪造相机高度，共面标定通过 |
| 俯仰 11° / 滚转 6° / 联合倾斜 (`t13a/b/c`) | 3 | **2.02** | 2.04 | 100.0% | 虚拟水平校正单应性有效恢复竖直尺度 |
| **Live ArUco DICT_4X4_50 + solvePnP** | 1 | - | - | - | 实测检测成功 `pixel_height=179.0`, `pnp_distance=1.0056m` (真值 1.00m), `reproj=0.0px`, `is_grounded=False` |
| 悬浮 A4 未知离地高度 (`t15_suspended_a4`) | 1 | 自动降级 | - | 100.0% | 拒绝伪精确 Mode A，安全降级至 Mode B |
| **脚部悬空/站台阶 (`t17_floating_feet`)** | 1 | **REJECTED** | - | - | 正确拒识（`floating_feet_or_non_floor_contact_contradiction`），零错误放行 |
| **Mode C 双视角 3D 三角测量 (`±1.2px` 噪声)** | 3 | **1.017** | **1.198** | **100.0%** | 均值偏差 `-0.03 cm`，平均区间宽 `3.23 cm` |

---

## 三、真实摄影 Mode A 缺口说明

当前公开免注册数据集尚无“真实 RGB 全身照 + 真实相机内参 + 场景标准参照物 + 测高仪身高真值”四要素齐全的基准（Domain 2 `real_photo_mode_a` 样本数为 `0`）。后续需通过合法注册 RICH / EgoBody 或按本地受控标定协议（棋盘格 + ArUco / 1m 标尺）实拍补齐，方可启动生产级定级评审。
