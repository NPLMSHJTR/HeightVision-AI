# HeightVision AI — Phase 04 Mode C 多视角三维测量报告 (`phase04_mode_c_multiview_report.md`)

## 一、`MultiViewHeightMeasurementEngine` 核心技术架构

代码位置：`heightvision_core/geometry/multiview_engine.py`

1. **纯 NumPy Huber-LM 非线性 Bundle Adjustment**：线性 DLT 初始化后使用解析投影雅可比执行 Huber 鲁棒 Levenberg-Marquardt 非线性优化（零 SciPy ABI 依赖），并由 $(J^T J)^{-1} \sigma^2$ 一阶传播至 3D 身高标准差；
2. **多相机异构内参与畸变支持**：支持不同焦距、不同畸变系数多视角相机（`cv2.undistortPoints`）；
3. **成对极线 Sampson 一致性自动剔除遮挡异常视角**：当视角数 $N \ge 3$ 时自动识别并剔除与所有其他视角均不一致的遮挡/错误视角；
4. **多视角轮廓一致性校验**：将 3D 脊柱轴线回投影至各视角人体分割掩码计算 `contour_consistency_score`；
5. **绝对尺度强制红线**：对 `scale_verified=False` 或 `scale_source="unscaled_sfm"` 的无尺度三维重建 **100% 强制拒识**。

---

## 二、Colab Tesla T4 10 场景实测结果汇总

- **全 10 场景汇总（含无尺度 SfM 拒识）**：9 测 / 1 拒，总体 MAE = **`1.558 cm`**，RMSE = **`3.943 cm`**，覆盖率 = **`88.9%`**；
- **8 个正常/异构焦距/遮挡自动剔除/轻度同步偏斜场景**：MAE = **`0.279 cm`**，95% 区间覆盖率 = **`100.0%`（8/8）**；
- **关键几何边界发现（`mv08_2cam_severe_motion_reject` 如实记录）**：当仅有 **2 台相机** 且人物沿两相机水平基线方向（共极面内）水平位移 `0.35 m` 时，两条视线依然在极平面内精确相交（`Sampson = 1.68 px`, `ray_skew = 0.365 cm`），仅表现为虚假的深度前移从而导致 `+11.79 cm` 身高误差！这一结果实证了双目极线几何的内在盲区，明确要求真实多视角部署必须采用 **硬件时间同步（genlock / `timestamp_ms` 门限）或 ≥ 3 台非共线相机**。

| 测试场景 | 真值 (cm) | 实测 (cm) | 误差 (cm) | BA 重投影 (px) | Sampson (px) | 射线偏斜 (cm) | 自动剔除视角 | 状态 / 原因 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `mv01_2cam_clean` | 172.0 | 172.33 | 0.33 | 0.1236 | 0.1759 | 0.035 | — | OK |
| `mv02_3cam_hetero_focal` | 165.0 | 164.77 | 0.23 | 0.5624 | 0.6847 | 0.184 | — | OK |
| `mv03_4cam_contour_fusion` | 181.0 | 180.93 | 0.07 | 0.8571 | 0.7343 | 0.268 | — | OK |
| `mv04_3cam_high_noise` | 176.0 | 176.57 | 0.57 | 1.7552 | 1.7553 | 0.58 | — | OK |
| `mv05_3cam_view2_occluded_autodrop` | 169.0 | 168.4 | 0.6 | 0.7667 | 1.0913 | 0.219 | cam_2:epipolar_outlier(16.6px) | OK |
| `mv06_4cam_view1_occluded_autodrop` | 184.0 | 184.12 | 0.12 | 1.2067 | 0.7786 | 0.39 | cam_1:epipolar_outlier(14.7px) | OK |
| `mv07_3cam_mild_sync_skew_95ms` | 170.0 | 170.14 | 0.14 | 0.3552 | 0.2965 | 0.111 | — | OK (sync flag) |
| `mv08_2cam_severe_motion_reject` | 175.0 | 186.79 | 11.79 | 1.1706 | 1.6793 | 0.365 | — | OK |
| `mv09_unscaled_sfm_must_reject` | 173.0 | REJECTED | — | 0.0 | 0.0 | 0.0 | — | missing_absolute_metric_scale_sfm_rejected |
| `mv10_tall_subject_4cam` | 192.0 | 192.17 | 0.17 | 1.388 | 1.1749 | 0.427 | — | OK |
