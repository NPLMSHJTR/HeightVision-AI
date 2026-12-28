# HeightVision AI — Phase 02.1 尚未解决的问题清单（诚实审计）

本清单如实记录 Phase 02.1 独立云端复测中仍未达标或新暴露的真实问题，不作任何掩饰：

1. **脚底悬空 / 站在台阶上场景未自动拦截（`t17_floating_feet_intact_head`, `+58.03 cm`）**
   - **现象**：人物站在离地 `35 cm` 的木台上、头顶完整可见时，虽然质量引擎给出 `LOW (0.45)`，但仍输出 `233.53 cm`（真值 `175.5 cm`，误差 `+58.03 cm`，预测区间未覆盖）。
   - **根因**：`depth_estimator.py` 在 `pnp_depth_ratio` 存在时会用几何地平面深度比 `1.353` 覆盖 `depth.depth_ratio_person_to_ref`，导致 `height_engine.py` 中的浮脚冲突检测对比的恰好是同一个 `1.353`，未能发现与单目视觉深度（`person_med ≈ ref_med ≈ 1.0`）的矛盾。
   - **下一步修复**：保留原始单目视觉相对深度比 `raw_monocular_depth_ratio` 与 `pnp_depth_ratio` 双字段独立对比；当 `pnp_depth_ratio > 1.22` 而 `raw_monocular_depth_ratio <= 1.08` 时直接触发浮脚/非地面接触告警并拒绝地平面放大。

2. **行走迈步人像 `cand_03` 引起 ~30 px 脚底定位偏移与约 -9 cm 系统偏低**
   - **受影响样本**：`t02_side_standing_ruler` (`-8.96 cm`, foot `30.1 px`)、`t10_complex_background` (`-10.62 cm`, foot `34.3 px`)、`t11_low_light` (`-8.60 cm`, foot `26.8 px`)、`t13b_roll_only_6deg` (`-9.96 cm`, foot `31.8 px`)、`val_02` (`-10.23 cm`)。
   - **根因**：`real_bus_multiperson_cand_03` 原图处于向前迈步瞬间，左脚脚踝明显高于右脚（`y=777` vs `823`，差 `46 px`）；`HeadFootLocalizationEngine` 对左右脚取均值而非取更贴近地面的支撑脚，导致脚底系统性上移 `~30 px`，连带拉高 Group A 的 MAE 至 `3.33 cm`（距离 `≤3.0 cm` 仅差 `0.33 cm`，RMSE `4.20 cm` 已达 `≤5.0 cm`）。
   - **下一步修复**：在 `HeadFootLocalizationEngine` 中针对双脚高度差显著的站立/迈步人像优先锚定承重落地脚（`max(left_foot_y, right_foot_y)` 结合掩码底部），同时在 `PersonSampleSelector` 增加左右踝高度差阈值检测迈步姿态。

3. **近距离场景 `t05_near_distance_ruler` (`Z=2.7 m`) 脚部物理超出画面下边界导致拒识**
   - **现象**：在 `f=1050 px, h_cam=1.40 m, Z=2.7 m` 条件下，地面脚底投影坐标 `v_foot = 480 + 1050 × 1.40 / 2.70 = 1024.4 px > 960 px`，人物脚部在 3D 成像几何上已真正落出画幅底部，因此被系统安全拒识（`feet_cropped_at_bottom_border`）。
   - **说明**：这证明拒识护栏完全有效；若要测试「完整全身近距标定」，需将 `t05` 的拍摄距离设为 `Z=3.2 m` 或适当调低相机高度/广角使 `v_foot < 930 px`。

4. **头顶 / 脚底像素定位 P95 尚未达到 `≤ 10 px` 挑战目标**
   - **实测值**：Group A 头顶 Mean `13.16 px` / P95 `17.31 px`，脚底 Median `8.72 px` / P95 `55.70 px`（全量头/脚 P95 `62.29 / 66.59 px`）。
   - **根因**：① 头发外轮廓与真实颅顶偏移扣除参数在 `cand_02` 上存在约 `14–17 px` 系统偏低；② `cand_03` 迈步脚与 `t05` 触底拉高脚底 P95。

5. **仍有 5 个样本预测区间宽于 `30 cm` 阈值**
   - **清单**：`t02` (`34.79 cm`)、`t10` (`40.75 cm`)、`t11` (`31.67 cm`)、`t13b` (`40.91 cm`)（以上 4 例均由 `cand_03` 迈步脚致多估计器分歧增大 `sigma_cm`）以及 `t15` (`47.22 cm`, 无标定 B 模式估算宽区间属合理保守行为)。

6. **RTMPose 在 Colab 环境中仍受限于 `CPUExecutionProvider`**
   - Colab 默认预装 `onnxruntime 1.32.0` 不含 `CUDAExecutionProvider`（已如实标注 `ort_cuda_ep_available=false`），未将其伪造为 GPU 结果。

7. **真实摄影环境 (`real_photo`) 独立真值数据集尚未接入**
   - 本轮所有带真实物理身高误差的指标均来自 **`calibrated_3d_pinhole_projection`（合成 3D 针孔投影测试域）**，绝不能等同于真实拍摄环境下的泛化精度；2 张无标签公开照片（`real_bus_multiperson.jpg`、`real_zidane_sport.jpg`）已严格排除在 MAE/RMSE 之外。后续需采集带卷尺/测高仪实测身高的真实照片集并按身份严格划分后独立评测。
