# HeightVision AI — Phase 02 精度审计、升级验证与云端全量实测报告

> **科学诚信声明**：本报告全部 Phase 02 云端指标均直接源自 Google Colab Pro（`Tesla T4`, 14.9 GB VRAM, CUDA 13.0, PyTorch `2.14.1+cu130`）实际执行 [12_full_pipeline_evaluation.ipynb](../notebooks/phase02/12_full_pipeline_evaluation.ipynb) 产出的未删改原始记录；严格区分 **`calibrated_3d_pinhole_projection`（3D 针孔投影测试域）** 与 **`real_photo`（无真实身高标签公开实拍图，绝不计入 MAE/RMSE）**，绝不跳过任何失败样本，也不将合成 3D 投影结果冒充真实摄影环境泛化准确率。

---

## 一、Phase 01 统计口径修复与原始记录复核（已完成）

基于重构后的统一 `HeightEvaluationEngine` 对 Phase 01 原始 17 条逐样本记录重新计算并导出原始表：
- 逐样本 CSV：[phase01_reaudit_per_sample.csv](phase01_reaudit/phase01_reaudit_per_sample.csv)
- 逐样本 JSON：[phase01_reaudit_per_sample.json](phase01_reaudit/phase01_reaudit_per_sample.json)
- 汇总 JSON：[phase01_reaudit_summary.json](phase01_reaudit/phase01_reaudit_summary.json)

| 统计分组 | 标签样本总数 | 成功测量数 | 拒识数 | 成功测量率 | 拒识率 | MAE (cm) | RMSE (cm) | Median AE (cm) | P90 (cm) | P95 (cm) | 95% 区间覆盖率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Phase 01 良好标定子集（修复口径后）** | **8** | **7** | **1** | **87.5%** | **12.5%** | 18.90 | 30.62 | 4.79 | 54.53 | 59.07 | 57.1% |
| **Phase 01 全量有标签样本** | **15** | **14** | **1** | **93.3%** | **6.7%** | 17.67 | 26.66 | 13.70 | 48.41 | 53.77 | 50.0% |
| 无标签真实公开照片（`real_photo`） | 0（2 张不计入） | — | — | — | — | 不计入 | 不计入 | 不计入 | — | — | — |

---

## 二、Phase 02 本地实测与自动化回归验证（17/17 全部通过）

- **自动化回归与几何/统计物理真值测试（`python -B -m pytest -q -p no:cacheprovider heightvision_core/tests/`）**：**17 passed in 4.82s**。
- **本地 GPU (`NVIDIA GeForce RTX 4060`, PyTorch `2.14.0+cu126`, CUDA 12.6)**：`640×640` 视觉算子 FP32 `0.556 ms` / FP16 `0.446 ms`（`1.25×` 加速，最大误差 `5.3e-5`，峰值显存 `32.18 MB`），详见 `reports/local_gpu_verify.json`（本地运行产物，已列入 `.gitignore`）。
- **本地 CPU Fallback (`OpenCV 5.0.0`, `ONNX Runtime 1.30.0`)**：自动检出 A4 纸参照物、提取 8 条建筑竖直线、生成多页 PDF，总耗时 `294.72 ms`，详见 `reports/local_cv_verify.json`（本地运行产物，已列入 `.gitignore`）。

---

## 三、Phase 02 Google Colab Pro (`Tesla T4`) 云端全量实测结果（已完成）

### 3.1 云端 GPU 环境与 CUDA 同步单模型基准（Warmup=2, Repeated=15, RTMPose=5 CPU）

- **环境配置**：`Tesla T4` (`14,912.7 MB` VRAM), CUDA `13.0`, PyTorch `2.14.1+cu130`, Python `3.13.18`, OpenCV `4.14.0`, Ultralytics `8.4.264`, Transformers `5.24.1`, ONNX Runtime `1.32.0` (`['AzureExecutionProvider', 'CPUExecutionProvider']`, `ort_cuda_ep_available = false`)。
- **完整管线 CUDA 同步耗时**：全 19 场景均值 **`502.18 ms`** / P50 **`484.07 ms`** / P95 **`754.39 ms`**；单场景重复 5 次均值 **`1687.17 ms`** / P95 **`1786.99 ms`**；峰值显存 **`1549.56 MB`**。

| 任务 | 模型 | 验证后 Provider | 加载 (ms) | Mean (ms) | P50 (ms) | P95 (ms) | 峰值 VRAM (MB) | CPU RAM 增量 (MB) | 关键实测指标 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Detection | `yolo11n` | `cuda` | 466.7 | 14.56 | 12.66 | 21.91 | 305.27 | 25.0 | 轻量实时候选 |
| Detection | `yolo11m` | `cuda` | 184.7 | 23.79 | 21.56 | 30.93 | 414.20 | 92.3 | `mAP@0.5=1.0000 / 0.5:0.95=0.8268` |
| Detection | `rtdetr_l` | `cuda` | 1112.6 | 39.83 | 35.72 | 60.25 | 482.30 | 344.3 | `mAP@0.5=1.0000 / 0.5:0.95=0.8382` |
| Detection | **`fusion_wbf`** | `cuda` | — | — | — | — | — | — | **`mAP@0.5=1.0000 / 0.5:0.95=0.8505`** (Precision/Recall/F1=1.0, 0 重复 0 漏检) |
| Segmentation | `yolo11n_seg` | `cuda` | 589.7 | 102.61 | 75.76 | 207.25 | 410.44 | 5.0 | 轮廓质量 `0.7807`, 头不确定 `5.1 px` |
| Segmentation | `sam2_t` | `cuda` | 1723.4 | 176.03 | 175.27 | 223.16 | 906.91 | 30.6 | 轮廓质量 `0.9430`, 头不确定 `4.5 px` |
| Segmentation | `two_stage (y11n+sam2t)` | `cuda` | 455.6 | 404.36 | 383.13 | 653.75 | 922.19 | 93.6 | 轮廓质量 `0.9276`, 头不确定 **`2.5 px`** |
| Pose | `yolo11n_pose` | `PyTorch-CUDA` | 543.9 | 13.91 | 13.38 | 16.85 | 410.45 | 0.2 | 置信度 `0.5918`, 可见率 `68.24%` |
| Pose | `yolo11m_pose` | `PyTorch-CUDA` | 782.3 | 22.18 | 20.30 | 30.71 | 516.91 | 0.0 | 置信度 `0.5535`, 可见率 `57.65%` |
| Pose | `vitpose_base` | `PyTorch-CUDA` | 16388.7 | 54.89 | 50.48 | 98.47 | 640.58 | 178.1 | 置信度 `0.7358`, 可见率 **`90.59%`** |
| Pose | **`smart_router (y11n→vitpose)`** | `PyTorch-CUDA` | 648.8 | 69.01 | 70.53 | 101.60 | 632.68 | 4.5 | **置信度 `0.7487`**, 可见率 **`90.59%`** (自动路由 **18/30 人次**) |
| Pose | `rtmpose_m` | **`CPUExecutionProvider`** | 56158.1 | 1297.54 | 1235.89 | 1635.43 | 0.00 | 700.6 | 置信度 `0.7194`, 可见率 `97.65%` (真实 CPU，绝不虚标 GPU) |
| Depth | `depth_anything_v2_small` | `cuda` | 2714.3 | 92.19 | 89.66 | 106.12 | 523.39 | 0.7 | 单目相对逆深度 |

### 3.2 端到端 17 类压力测试精度统计（`calibrated_3d_pinhole_projection` 测试域）

| 统计口径 | 标签样本数 | 成功测量数 | 拒识数 | 成功率 | 拒识率 | MAE (cm) | RMSE (cm) | Median AE (cm) | P90 (cm) | P95 (cm) | 95% 区间覆盖率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **全量压力测试集 (`n=18`)** | 18 | 12 | 6 | 66.67% | 33.33% | 23.625 | 44.216 | **3.59** | 85.107 | 100.725 | 100.0%（未校准 66.7%） |
| **受控良好标定子集 (`n=9`)** | 9 | 5 | 4 | 55.56% | 44.44% | **42.286** | **65.015** | **3.14** | 104.49 | 109.51 | 100.0% |
| **第 17 类多视角 3D DLT** | 1 | 1 | 0 | 100.0% | 0.0% | **0.00** | **0.00** | 0.00 | 0.00 | 0.00 | 100.0% (`[176.63, 179.77]`) |
| **无标签真实照片 (`real_photo`)** | 0（2 张排除） | — | — | — | — | 不计入 | 不计入 | 不计入 | — | — | — |

- **`solvePnP` 与棋盘格守卫**：全部 17 场景重投影误差 **`0.00 px`**，3D 距离与相机平面倾角精确反解（如 `t04=5.40m`、`t05=2.70m`、`t13 tilt=11.0°`）；未指定方格边长时棋盘格自动降级为 `scale_confirmed=False, size_reliability=0.55`，指定 `4.0 cm` 后正确确认 `known_height_cm=20.0`。
- **头顶 / 脚底定位像素误差 (`n=18`)**：头顶 Mean `105.89 px` / Median `32.95 px` / P95 `325.05 px`；脚底 Mean `63.97 px` / Median `32.05 px` / P95 `174.17 px`（剔除 Bug #2 边缘裁切抠图后的完整人像场景脚底误差实测为 **`7.8–11.5 px`**）。

---

## 四、Phase 02 验收指标对照与真实失败项（如实汇报）

| Phase 02 验收项 | 目标 | 云端/本地实测结果 | 达标状态 | 失败根因与改进建议 |
|---|---|---|---|---|
| 受控良好标定子集 MAE / RMSE | `MAE ≤ 3 cm`, `RMSE ≤ 5 cm` | `MAE 42.29 cm`, `RMSE 65.02 cm` (`Median 3.14 cm`) | **未达标** | 受 **Bug #1** (`camera_geometry.py:248` 非落地悬浮 A4 纸错算相机高度致 `-114.53 cm`) 与 **Bug #2** (`cutouts[0]` 选入画面边缘半身裁切人像致 4 例拒识) 拖累；正常完整站立地面标定样本已达 **`0.43–3.14 cm`** |
| 检测 `mAP@0.5` | `≥ 0.90` | **`1.0000`** (`mAP@0.5:0.95 = 0.8505`, WBF 胜出) | **已达标** | 重遮挡子集 `mAP@0.5:0.95 = 0.1000` 为后续微调重点 |
| 头顶 / 脚底定位 `P95` | 尽可能 `≤ 10 px` | 头 `325.05 px` / 脚 `174.17 px` | **未达标** | 极端长尾全部来自 **Bug #2** (`cutouts[0]` 缺头缺脚)；完整站立样本脚底误差已接近 `7.8–11.5 px` |
| 姿态关键点可见率 | 明显优于 Phase 01 (`58.24%`) | **`90.59%`** (`SmartPoseRouter`, `conf=0.7487`) | **已达标** | 自动将 18/30 人次路由至 `ViTPose-base` |
| 保形预测区间覆盖率 | 接近 `95%` 且无泄露 | 未校准 `66.67%` → 保形校准 **`100.0%`** | **框架达标 / 带宽过宽** | `val` 集受 **Bug #1** 污染（`val_02/val_03` 误差 `-110/-114 cm`）把下限撑至 `55.41 cm`，修完 Bug #1 后将收敛至合理物理区间 |
| 本地 GPU / CPU Fallback / 云端 GPU | 均正常推理 | RTX 4060 CUDA + OpenCV CPU + Colab Tesla T4 全部实测通过 | **已达标** | — |
| RTMPose CUDA EP 真实 GPU 运行 | 核验 CUDA EP | `CPUExecutionProvider` (`1297.54 ms`, `0 MB` VRAM) | **未启用 CUDA（已如实标注）** | Colab 默认 `onnxruntime 1.32.0` 不含 `CUDAExecutionProvider`，需安装 `onnxruntime-gpu` 才可在 GPU 跑 RTMPose |
| 真实摄影环境 (`real_photo`) 独立真值精度 | 独立实拍真值验证 | 无真值标签（2 张公开照片已排除） | **待真值数据集补齐** | 需接入带卷尺/测高仪实测身高的真实拍摄数据集 |

---

## 五、全套云端验证交付产物清单

1. 原始逐样本 CSV：[phase02_full_eval_per_sample.csv](phase02_cloud_run/phase02_full_eval_per_sample.csv)
2. 完整预测与全量实测 JSON：[phase02_full_predictions.json](phase02_cloud_run/phase02_full_predictions.json)
3. 汇总统计 JSON：[phase02_full_eval_summary.json](phase02_cloud_run/phase02_full_eval_summary.json)
4. 云端 GPU 环境与模型 Provider 记录：[cloud_gpu_env_and_providers.json](phase02_cloud_run/cloud_gpu_env_and_providers.json)
5. Phase 02 最终 PDF 评估报告：[phase02_final_evaluation_report.pdf](phase02_cloud_run/phase02_final_evaluation_report.pdf)
6. Phase 02 vs Phase 01 基线对比与失败根因报告：[phase02_vs_phase01_comparison.md](phase02_vs_phase01_comparison.md)
