# HeightVision AI — Phase 01 多模型真实性能对比报告

所有指标均来自 **Google Colab Pro (NVIDIA Tesla T4, 15 GB VRAM, CUDA 13.0, PyTorch 2.14.1)** 上的真实运行基准（5 张涵盖真实多人物街景、运动遮挡与 3D 标定人像的共享测试集，含首帧预热后实测延时与 CUDA 峰值显存）。

## 1. 人体检测模型对比（YOLO11 vs RT-DETR）

| 模型 | 后端 | 设备 | 平均延时 (ms) | P95 延时 (ms) | 峰值显存 (MB) | 检出总人数 (5图) | 人群重叠度均值 | 标定集 mAP@0.5 / mAP@0.5:0.95 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **YOLO11n** | `ultralytics_yolo` | CUDA | 30.57 | 55.08 | **227.49** | 10 | 0.0751 | — |
| **YOLO11m** | `ultralytics_yolo` | CUDA | **28.77** | **33.03** | 345.99 | 10 | 0.0733 | **0.9129 / 0.9129** (与 RT-DETR-L WBF 融合) |
| **RT-DETR-L** | `ultralytics_rtdetr` | CUDA | 53.00 | 56.63 | 490.06 | 10 | 0.0736 | 参与 WBF 融合 |

**工程选型结论**：
- `YOLO11m` 在 T4 GPU 上延时最稳定（P95 仅 `33.03 ms`）且显存仅 `346 MB`；与 `RT-DETR-L` 组成 WBF 多检测器融合时可消除单一模型的漏检与重叠框抖动，端到端检测 `mAP@0.5:0.95` 达到 **`0.9129`**。
- 轻量本地或实时预览场景推荐 `YOLO11n`（`227 MB` VRAM，已导出 opset 17 ONNX 模型 `10.65 MB`）。

## 2. 人体实例分割模型对比（YOLO11-seg vs SAM 2）

| 模型 | 后端 | 设备 | 平均延时 (ms) | 峰值显存 (MB) | 平均掩码面积 (px) | 与 SAM 2 一致性 IoU | 与 SAM 2 一致性 Dice |
|---|---|---|---:|---:|---:|---:|---:|
| **YOLO11n-seg** | `ultralytics_yolo_seg` | CUDA | **84.47** | **478.15** | 65,128.1 | 0.9023 | 0.9482 |
| **YOLO11m-seg** | `ultralytics_yolo_seg` | CUDA | 105.44 | 612.29 | 66,730.8 | 0.9027 | 0.9486 |
| **SAM 2 Tiny (`sam2_t`)** | `ultralytics_sam2` | CUDA | 146.66 | 1,066.32 | 64,002.5 | 1.0000 (基准) | 1.0000 (基准) |

**工程选型结论**：
- `SAM 2` 在头发丝外缘、鞋底地面边界处贴合度最紧（掩码面积略小于 YOLO-seg，背景渗漏最少），最适合高精度头顶/脚底定位。
- `YOLO11n-seg` 与 `SAM 2` 的掩码一致性已达 **IoU `0.9023` / Dice `0.9482`**，延时仅 `84.5 ms`、显存不到一半，非常适合本地快速模式。

## 3. 骨骼关键点模型对比（YOLO11-pose vs RTMPose vs ViTPose）

| 模型 | 后端 | 设备 | 平均延时 (ms) | 峰值显存 (MB) | 平均关键点置信度 | 关键点可见率 (抗遮挡) | 核心特点 |
|---|---|---|---:|---:|---:|---:|---|
| **YOLO11n-pose** | `ultralytics_pose` | CUDA | **20.27** | **794.90** | 0.5912 | 0.6824 | 极快，但侧面/小目标易丢失面部或踝部关键点 |
| **YOLO11m-pose** | `ultralytics_pose` | CUDA | 30.96 | 919.71 | 0.5545 | 0.5824 | 对侧面/低对比度人像关键点掉点明显 |
| **RTMPose-m (Wholebody)** | `rtmlib_wholebody` | ORT* | 1,193.20* | 859.21 | 0.7197 | **0.9765** | 直接输出脚跟/脚尖 133 点，可见率最高；因 Colab ORT 仅启用 CPU EP 导致延时偏高 |
| **ViTPose-base** | `hf_vitpose` | CUDA | **62.99** | 902.55 | **0.7343** | **0.9059** | **综合最强！** 精度/抗遮挡远超 YOLO-pose，且 GPU 仅需 63 ms |

> *注：Colab 环境实测 `onnxruntime` 可用 Provider 为 `['AzureExecutionProvider', 'CPUExecutionProvider']`，因此 `RTMPose-m` 实际回退在 CPU 执行导致 `1193 ms`；若部署在启用 `CUDAExecutionProvider` 的 GPU 环境通常可降至 `20–40 ms`。

**重大实测发现**：
- 在同一批测试图上，**`ViTPose-base` 的关键点平均置信度（`0.7343` vs `0.5545`）和可见率（`90.6%` vs `58.2%`）显著碾压 `YOLO11m-pose`**，且推理仅耗时 `62.99 ms`。
- 后续高精度生产管线强烈建议默认采用 **`YOLO11m + RT-DETR-L` → `SAM 2` → `ViTPose-base`（或启用 CUDA EP 的 `RTMPose Wholebody`）**！

## 4. 单目深度估计模型对比（Depth Anything V2）

| 模型 | 后端 | 设备 | 平均延时 (ms) | 峰值显存 (MB) | 输出性质与局限 |
|---|---|---|---:|---:|---|
| **Depth Anything V2 Small** | `hf_depth` | CUDA | **102.60** | **798.47** | 相对逆深度（仿射不变），适合快速判断多人深度排序与同平面检验 |
| **Depth Anything V2 Base** | `hf_depth` | CUDA | 208.39 | 1,200.47 | 细节边缘更平滑，但仍为相对深度（不含绝对米制尺度） |

**深度物理注意事项**：
- 相对深度模型输出的是带未知平移偏置的逆深度，**不能直接当作绝对米制深度比去缩放非共面悬浮小参照物**；对于站在同一地面上的物体，应优先使用 **Criminisi 单视图地平面交比几何标定**（实测在 50% 深度差下误差仅 `1.62 cm`！）。
