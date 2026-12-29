# HeightVision AI — Phase 04 Mode A 几何测量与误差传播报告 (`phase04_mode_a_geometry_report.md`)

## 一、Phase 04 Mode A 几何引擎升级（`RealWorldGeometryEngine`）

1. **分方法适用前提矩阵 (`METHOD_PRECONDITIONS`)**：明确界定 `aruco_calibration`、`checkerboard_calibration`、`solvepnp_ippe`、`criminisi_single_view`、`planar_homography`、`multiview_triangulation` 六大方法的硬前提；
2. **一阶解析误差传播 (`propagate_measurement_error`)**：按偏导数独立分解 9 项物理不确定度来源（头脚定位 px、参照物像素检测、参照物物理尺寸、深度对齐比、相机俯仰角、相机内参、PnP 残差、地面坡度、非直立姿态），输出总 `total_sigma_cm` 与 `dominant_error_source`；
3. **10 类现场难题守卫**：新增地面坡度 > 2.5° 拒绝 Criminisi、非直立姿态拒绝 Mode A、头/脚遮挡不可验证拒绝 Mode A、以及基于 `cv2.solvePnPGeneric(..., SOLVEPNP_IPPE)` 消除 ArUco 平面歧义（实测重投影误差 `< 0.01 px`）。

---

## 二、合成 3D 针孔标定域实测成绩（Tesla T4, commit `1dcd7c0`）

| 子集 | 样本数 | 测/拒 | MAE (cm) | RMSE (cm) | Median AE | P95 (cm) | 95% 区间覆盖率 | 均值宽 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **合成 3D 全体（Domain 1）** | 23 | 17/6 | **2.218** | **3.073** | 1.77 | 5.35 | **94.1%** | 10.44 cm |
| **Group A 完整站立良好标定** | 7 | 6/1 | **2.003** | **2.294** | 1.62 | 3.805 | 83.3% | 9.67 cm |
| **良好条件子集 (`good_subset`)** | 8 | 7/1 | **2.17** | **2.439** | 1.8 | 3.961 | 85.7% | 9.48 cm |

- 关键单项亮点：`t16_diff_depth_ground`（异深落地标尺）误差仅 **`+0.17 cm`**；`t06_multiperson_diff_depth` 双人误差 **`-0.37 cm` / `+0.44 cm`**；`t14_ref_doorframe` 误差 **`-0.90 cm`**；`t13c` 复合俯仰 11°+滚转 4° 误差 **`-1.74 cm`**；`t07` 膝下遮挡与 `t17` 站台阶 **100% 安全拒识**；
- **严格区分真实摄影域**：上述成绩属于 `calibrated_3d_pinhole_projection` 合成标定域；**Domain 2 真实摄影 Mode A 当前 `n=0`**（详见 `phase04_real_mode_a_dataset_report.md`），绝不将合成域 MAE 宣称为自然实拍准确率。
