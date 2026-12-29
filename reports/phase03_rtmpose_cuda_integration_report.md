# HeightVision AI — Phase 03 RTMPose CUDA 深度接入与多模型关键点融合报告 (`phase03_rtmpose_cuda_integration_report.md`)

> 实测环境：Google Colab Pro **Tesla T4**（CUDA 13.0, PyTorch 2.14.1+cu130, ONNX Runtime 1.32.0 `CUDAExecutionProvider`）+ 本地 Windows **NVIDIA RTX 4060 8GB** 显存闸门验证。

---

## 一、COCO-WholeBody-133 索引契约与上游检测框直传升级

1. **严格索引契约（禁止混淆 COCO-17 与 WholeBody-133）**：
   - 在 `heightvision_core/pose/pose_estimator.py` 显式导出 `WHOLEBODY133_SCHEMA` 与 `validate_wholebody_index_mapping(133)`，核验 `0–16` 身体、`17–22` 脚部（`left_big_toe=17`, `left_small_toe=18`, `left_heel=19`, `right_big_toe=20`, `right_small_toe=21`, `right_heel=22`）及 `23–90` 面部颅高锚点（`face_chin=31`, `left_eyebrow_top=42`, `right_eyebrow_top=47`）无越界、无重叠。
2. **消除冗余内部 YOLOX 瓶颈**：
   - Phase 02.2 中每次调用 `rtmlib.Wholebody(image_bgr)` 都会重复运行其内置 YOLOX，导致 4 人图 CUDA 耗时 `127.42 ms`；
   - Phase 03 改造为直接将上游 `YOLO11m + RT-DETR-L WBF` 融合框传入 `self._model.pose_model(image_bgr, bboxes=...)`，CUDA 4 人延迟降至 **`94.43–101.39 ms`**，单人 640p 仅 **`23.66–26.59 ms`**！

---

## 二、CPU EP vs CUDA EP 实测性能与分辨率扩展表

| 测试场景 | Active Session Providers | 人数 / 分辨率 | Mean Latency | P50 Latency | P95 Latency | 加速比 | VRAM 增量 | CPU-CUDA 最大 L2 误差 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| RTMPose CPU EP 基线 | `['CPUExecutionProvider']` | 4 人 / 810×1080 | 852.13 ms | - | 875.89 ms | 1.00× | 0 MB | 基准 |
| **RTMPose CUDA EP (直传框)** | `['CUDAExecutionProvider', 'CPUExecutionProvider']` | 4 人 / 810×1080 | **101.39 ms** | 101.34 ms | 105.3 ms | **8.4×** | +2280.0 MB | **0.0 px** |
| 单人 640p | `CUDAExecutionProvider` | 1 人 / 640×853 | **26.59 ms** | 26.3 ms | 28.36 ms | - | 同会话 | 100% 足部可见 |
| 多人 640p | `CUDAExecutionProvider` | 4 人 / 640×853 | 100.89 ms | 100.75 ms | 102.39 ms | - | 同会话 | 随人数线性扩展 |
| 多人 960p | `CUDAExecutionProvider` | 4 人 / 960×1280 | 102.67 ms | 102.39 ms | 105.69 ms | - | 同会话 | 与整图分辨率无关 |
| 多人 1280p | `CUDAExecutionProvider` | 4 人 / 1280×1707 | 98.51 ms | 96.83 ms | 105.83 ms | - | 同会话 | 裁剪缩放至固定输入 |

---

## 三、Run 1 → Run 2 深度物理调试：为什么直接平均 WholeBody 足点反而引入 `-3.4 cm` 偏差？

在 Phase 03 Run 1 接入 `PrecisionLandmarkFusionEngine` (`ViTPose-base + RTMPose-m WholeBody`) 后，我们观测到一个极其宝贵的真实物理现象：
1. **WholeBody 足点偏高现象**：RTMPose WholeBody 标注的 `heel` / `big_toe` 位于鞋内足部骨骼位置，比 SAM 2 分割出的鞋底接地外廓高约 6–14 px。Run 1 对二者取 45%/55% 加权平均，意外将 `foot_bottom_xy` 向上拉进鞋内，导致组 A 全体出现 `-3.4 cm` 负偏，并让 `t17` 的地面深度断崖探针落回鞋底自身。
2. **眉弓-下巴颅高系数修正**：Run 1 将 `eye_to_crown / brow_to_chin` 误设为 `0.705`（低估约 15%），导致短发样本误扣发顶；修正为真实人体测量比例 `0.83`（`0.062 / 0.075`）。
3. **正面脚尖透视误判高跟鞋**：正面拍照时脚尖朝向镜头自然比脚跟 `y` 更低，修正为仅在侧/斜向足廓（`|toe.x - heel.x| >= 0.14 * tibia` 且足弓倾角斜率 `>= 0.35`）下判定 `high_heel`。

**Run 2 修复后实测收益**：
- 合成 3D 全体（`n=23`, 18 测 / 5 拒识）：MAE 从 Phase 02.2 的 **4.84 cm** 骤降至 **2.531 cm**（RMSE `3.523 cm`）；
- 良好标定组 A（`n=7`, 6 测）：MAE 降至 **2.012 cm**（RMSE `2.301 cm`），双双优于 Phase 01/02/03 挑战目标（≤3 cm / ≤5 cm）；
- 脚底定位中位误差降至 **11.403 px**（1280×960 分辨率下仅占人高 3.6%，但含裁切/重遮挡极端样本时全体 P95 为 `53.409 px`，未达 ≤10 px 目标，已如实记录于开放问题清单）。

---

## 四、本地 RTX 4060 (8 GB) 显存保护验证

由于 RTMPose CUDA EP 单会话占用约 **+2280.0 MB** 显存，`UnifiedInferenceScheduler` 在本地 RTX 4060 实测（总显存 8,187.5 MB，空闲 7,107.0 MB）时自动执行显存预算闸门与 ORT Provider 核查：当缺少 `CUDAExecutionProvider` 或扣除安全余量后不足 2,500 MB 时，自动阻止 RTMPose 无条件驻留本地 GPU，安全回落至 `ViTPose-base`（~450 MB）确保零 OOM 与低延迟。
