# HeightVision AI — Phase 02 vs Phase 01 基线全面实测对比与失败项审计报告

> **科学诚信声明**：所有指标均直接源自 Google Colab Pro (`Tesla T4`, 14.9 GB VRAM, CUDA 13.0, PyTorch `2.14.1+cu130`) 真实运行输出的未删改原始记录；所有合成 3D 针孔投影样本（`calibrated_3d_pinhole_projection`）与真实公开照片（`real_photo`, 无真值不计入 MAE/RMSE）严格分域汇报，绝不跳过任何失败样本。

---

## 一、核心升级对比总表（Phase 01 基线 vs Phase 02 云端全量实测）

| 评估维度 | Phase 01 基线（复核口径） | Phase 02 云端实测（Round 1） | 变化与真实解读 |
|---|---|---|---|
| **检测 `mAP@0.5` / `mAP@0.5:0.95`** | `0.9129` / `0.9129` (15 GT) | **`1.0000` / `0.8505`** (18 GT, WBF 胜过单模型/NMS/Soft-NMS) | WBF `0.8505` 优于 YOLO11m `0.8268` 与 NMS/Soft-NMS `0.8382`，Precision/Recall/F1 均为 `1.0000`，0 重复框、0 漏检 |
| **姿态关键点置信度 / 可见率** | `0.5545` / `58.24%` (`yolo11m_pose`) | **`0.7487` / `90.59%`** (`SmartPoseRouter`: `yolo11n→vitpose`) | **可见率暴涨 +32.35%，置信度 +0.194**；30 人次中自动路由 18 人次 (60%)，高于单跑 ViTPose (`0.7358`) |
| **RTMPose 执行 Provider 真实性** | 误标 `"device": "cuda"` (`1193ms`) | **如实标注 `CPUExecutionProvider`** (`1297.54 ms`, `0 MB` VRAM) | 彻底修复虚假 GPU 标记（Colab ORT 1.32.0 无 `CUDAExecutionProvider`） |
| **分割轮廓质量 & 头顶不确定度** | 未量化 | 两级 `YOLO11n-seg + SAM 2`: 轮廓质量 **`0.7807 → 0.9276`**，头顶不确定度 **`5.1px → 2.5px`** | 显著提升边界清晰度（耗时 `404.36 ms`, `922.2 MB` VRAM） |
| **`solvePnP` 3D 距离与平面倾角** | 无 `solvePnP` | **17 场景重投影 `0.00 px`**，距离与倾角精准还原（如 `5.40m`, `2.70m`, `11.0°`） | 棋盘格未确认格距守卫实测生效 (`scale_confirmed=False, rel=0.55`) |
| **中位绝对误差 (`Median AE`)** | 整体 `13.70 cm` / 良好 `4.79 cm` | **整体 `3.59 cm` / 良好 `3.14 cm`** | **中位误差大幅下降 74%**（剔除未修复的两项系统 Bug 后主力地面标定场景已达 `0.43–3.14 cm`） |
| **总体 `MAE` / `RMSE`（含失败项）** | `17.67 cm` / `26.66 cm` (14 测 / 1 拒) | **`23.63 cm` / `44.22 cm`** (12 测 / 6 拒, 含极端压力集) | **未达 ≤3cm/5cm 目标**，且良好子集 `MAE=42.29 cm` 受下方 2 个真实代码/样本 Bug 拖累（详审计） |
| **95% 区间覆盖率** | `50.0%` (良好 `57.1%`, 严重欠覆盖) | 未校准 `66.7%` → **保形校准后 `100.0%`**（但区间偏宽 `±55cm`） | 保形框架防泄露机制生效，但因 `val` 集受 Bug 1 污染致区间过宽 |
| **头顶 / 脚底定位 `P95` (px)** | 未独立统计 | 头顶 `325.05 px` (中位 `32.95 px`) / 脚底 `174.17 px` (中位 `32.05 px`) | **未达 ≤10px 目标**（受 Bug 2 边缘裁切抠图污染；正常站立样本脚底误差 `7.8–11.5 px`） |
| **CUDA 同步管线延迟 & 峰值显存** | 未同步计时 (`~320–466 ms`) | 全 19 场景均值 **`502.18 ms`** / P50 **`484.07 ms`** / P95 **`754.39 ms`** / 峰值显存 **`1549.56 MB`** | 严格 `torch.cuda.synchronize()` + 2 次预热实测 |

---

## 二、CUDA 同步单模型真实基准表（Warmup=2, Repeated=15, Tesla T4）

| 任务 | 模型 | 验证后 Provider | 加载 (ms) | Mean (ms) | P50 (ms) | P95 (ms) | 峰值 VRAM (MB) | CPU RAM 增量 (MB) | 关键实测指标 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Detection | `yolo11n` | `cuda` | 466.7 | 14.56 | 12.66 | 21.91 | 305.27 | 25.0 | — |
| Detection | `yolo11m` | `cuda` | 184.7 | 23.79 | 21.56 | 30.93 | 414.20 | 92.3 | `mAP50=1.0 / mAP50:95=0.8268` |
| Detection | `rtdetr_l` | `cuda` | 1112.6 | 39.83 | 35.72 | 60.25 | 482.30 | 344.3 | `mAP50=1.0 / mAP50:95=0.8382` |
| Segmentation | `yolo11n_seg` | `cuda` | 589.7 | 102.61 | 75.76 | 207.25 | 410.44 | 5.0 | 轮廓质量 `0.7807`, 头不确定 `5.1px` |
| Segmentation | `sam2_t` | `cuda` | 1723.4 | 176.03 | 175.27 | 223.16 | 906.91 | 30.6 | 轮廓质量 `0.9430`, 头不确定 `4.5px` |
| Segmentation | `two_stage (y11n+sam2t)` | `cuda` | 455.6 | 404.36 | 383.13 | 653.75 | 922.19 | 93.6 | 轮廓质量 `0.9276`, 头不确定 `2.5px` |
| Pose | `yolo11n_pose` | `PyTorch-CUDA` | 543.9 | 13.91 | 13.38 | 16.85 | 410.45 | 0.2 | 置信度 `0.5918`, 可见率 `68.24%` |
| Pose | `yolo11m_pose` | `PyTorch-CUDA` | 782.3 | 22.18 | 20.30 | 30.71 | 516.91 | 0.0 | 置信度 `0.5535`, 可见率 `57.65%` |
| Pose | `vitpose_base` | `PyTorch-CUDA` | 16388.7 | 54.89 | 50.48 | 98.47 | 640.58 | 178.1 | 置信度 `0.7358`, 可见率 **`90.59%`** |
| Pose | **`smart_router (y11n→vitpose)`** | `PyTorch-CUDA` | 648.8 | 69.01 | 70.53 | 101.60 | 632.68 | 4.5 | **置信度 `0.7487`**, 可见率 **`90.59%`** (路由 18/30) |
| Pose | `rtmpose_m` | **`CPUExecutionProvider`** | 56158.1 | 1297.54 | 1235.89 | 1635.43 | 0.00 | 700.6 | 置信度 `0.7194`, 可见率 `97.65%` (真实 CPU) |
| Depth | `depth_anything_v2_small` | `cuda` | 2714.3 | 92.19 | 89.66 | 106.12 | 523.39 | 0.7 | 单目相对逆深度 |

---

## 三、失败项与高误差项的真实法医级根因诊断（3 项精确定位）

本次云端全量压力测试极其有价值，它直接暴露了 **3 个可精确定位至具体代码行的真实 Bug**（绝非模型能力不足）：

### 失败根因 #1（严重算法公式 Bug）：非落地悬浮参照物相机高度误算 — `heightvision_core/geometry/camera_geometry.py:248`
- **受影响样本**：`t03_oblique_standing_a4` (`-114.53 cm`)、`t15_suspended_a4_ref` (`-89.43 cm`)、`val_02_frontal_a4` (`-110.82 cm`)、`val_03_frontal_checker` (`-114.70 cm`)，并连带把 `ConformalIntervalCalibrator` 的校准下限撑大至 `55.41 cm`！
- **精确代码成因**：
  `camera_geometry.py:248` 用 `h_cam_cm = (best_ref.bbox.y2 - horizon_y) / px_per_cm` 估算相机离地高度——**该公式仅对底部落地（$y_{\text{bot}}=0$）的标尺/门框成立**！对于离地 `0.90–1.15 m` 悬挂的 A4 纸和棋盘格，`best_ref.bbox.y2 - horizon_y` 实际只对应 `1.40 - 0.90 = 0.50 m`，导致相机高度被错算为 `0.50 m`（真实 `1.40 m` 的 `0.357×`）！随后 `depth_estimator.py:255` 使用该错误相机高度算出 `z_person_geo = 0.357 × Z_true`，最终使 `pnp_depth_ratio = 0.357`，把 `178 cm` 的人乘以 `0.357` 算成了 `63.5 cm`！
- **修复方案**：`camera_geometry.py` 仅允许对明确落地参照物（`is_grounded_on_floor=True` 或 `ruler_100cm / door_frame`）使用 `bbox.y2 - horizon_y` 反推相机高度；对非落地悬浮 A4 纸/银行卡/棋盘格，禁止用其底边反推相机高度，改由 `solvePnP` 结合人物/标尺几何或真实用户标定相机高度计算。

### 失败根因 #2（测试集抠图筛选缺陷）：`cutouts[0]` 选入了画面左边缘半身裁切人像 — `12_full_pipeline_evaluation.ipynb`
- **受影响样本**：全部使用 `cutouts[0]` 的 5 个测试场景——`t01_frontal_standing_ruler`、`t05_near_distance_ruler`、`t10_complex_background`、`t14_ref_checkerboard`、`t06_multiperson_diff_depth`（近人），全部表现为 `head_error_px = 276–386 px`、`foot_error_px = 144–240 px` 并被安全拒识（`non_standing_posture(crouching)` 或 `feet_cropped_at_bottom_border`）。
- **精确成因**：`real_bus_multiperson.jpg` 左侧第 1 人（`x=0..80`）在原图中已被画面左边缘切掉大半身体且缺失完整头脚，但因高度 `267 px >= 260` 混入了 `cutouts[0]`。反观采用完整站立人像 `cutouts[1]/[2]` 的全部地面标定场景：
  - `t06_far` (`+0.43 cm`)、`t16_diff_depth` (`-0.62 cm`)、`t14_doorframe` (`-1.47 cm`)、`t11_low_light` (`-2.43 cm`)、`t02_side` (`-2.86 cm`)、`t04_far` (`-3.14 cm`)，脚底误差均在 **`7.8 – 11.5 px`**！
- **修复方案**：抠图筛选强制增加 `not sres.touches_side_border and not sres.touches_top_border and not sres.touches_bottom_border` 与姿态站立完整度检查。

### 失败根因 #3（测试集头部裁切场景构造与倾斜/模糊优化）：`t08_head_cropped` (`+46.2 cm`)、`t12_motion_blur` (`-9.18 cm`)、`t13_tilted_camera` (`+9.17 cm`)
- `t08_head_cropped` 在 `Z=3.0m` 时上移 `95 px` 并未真正触及 `y=0` 顶边（头顶留在 `y≈255`），反而是脚部悬空 `95 px` 导致 Criminisi 地平面交比公式高估 `+46.2 cm`；应直接将人物顶部真正裁切至 `y=0` 触发顶边拒识。
- `t12_motion_blur` 与 `t13_tilted_camera`（俯仰 `11°` + 滚转 `4°`）实测误差约 `9.2 cm`，属真实极端降质压力表现，后续可通过提升 `TwoStagePersonSegmenter` 与倾斜相机消失点/单应性精细校正进一步压缩。

---

## 四、已交付全部 Phase 02 云端验证产物清单

1. 原始逐样本 CSV：[phase02_full_eval_per_sample.csv](phase02_cloud_run/phase02_full_eval_per_sample.csv)
2. 完整预测与全量实测 JSON：[phase02_full_predictions.json](phase02_cloud_run/phase02_full_predictions.json)
3. 汇总统计 JSON：[phase02_full_eval_summary.json](phase02_cloud_run/phase02_full_eval_summary.json)
4. 云端 GPU 环境与模型 Provider 记录：[cloud_gpu_env_and_providers.json](phase02_cloud_run/cloud_gpu_env_and_providers.json)
5. Phase 02 最终 PDF 评估报告：[phase02_final_evaluation_report.pdf](phase02_cloud_run/phase02_final_evaluation_report.pdf)
6. Phase 02 vs Phase 01 对比报告：[phase02_vs_phase01_comparison.md](phase02_vs_phase01_comparison.md)
