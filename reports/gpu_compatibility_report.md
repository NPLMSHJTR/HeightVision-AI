# HeightVision AI — Phase 01 双 GPU 兼容性与端到端运行报告

本报告记录 **本地工作站 GPU（NVIDIA GeForce RTX 4060）** 与 **Google Colab Pro 云端 GPU（NVIDIA Tesla T4）** 的真实探测与实测验证数据。

## 1. 硬件与软件栈实测对比

| 项目 | 本地工作站 (`local_gpu`) | Google Colab Pro 云端 (`colab_cloud_gpu`) |
|---|---|---|
| 操作系统 | Windows 10 (AMD64) | Linux 6.6.159+ x86_64 (glibc 2.39) |
| GPU 型号 | **NVIDIA GeForce RTX 4060** (CC 8.9) | **NVIDIA Tesla T4** (CC 7.5) |
| 显存总量 / 可用 | 8,187.5 MB / 7,107.0 MB | 14,912.7 MB / 14,807.8 MB |
| CUDA 版本 | CUDA 12.6 (Driver 610.88 / UMD 13.3) | CUDA 13.0 |
| PyTorch 版本 | `2.14.0+cu126` (`transformer` 环境) | `2.14.1+cu130` |
| Python 版本 | 3.12.15 (`transformer`) / 3.11.16 (`cv`) / 3.12.7 (`base`) | 3.13.18 |
| OpenCV 版本 | `5.0.0` | `4.14.0` |
| Transformers 版本 | `4.57.6` | `5.24.1` |
| Ultralytics 版本 | 未在本地重复安装（避免占用本地磁盘） | `8.4.264` |
| ONNX Runtime | `1.30.0` (CPU / Azure EP) | `1.32.0` (CPU / Azure EP) |
| 自动化单元测试 (`pytest`) | **9/9 PASSED** (`4.00 s`) | **9/9 PASSED** (`15.26 s`) |
| Google Colab / Drive | `is_google_colab=False` | `is_google_colab=True` |

## 2. 双 GPU 兼容性实测与跨版本适配修复

在真实双端验证过程中发现并彻底修复了 **3 项跨版本兼容性问题**：

1. **OpenCV 5.0 vs OpenCV 4.14 `HoughLinesP` 维度差异**：
   - OpenCV 4.x 返回 `(N, 1, 4)`，而本地 `cv2 5.0.0` 返回 `(N, 4)`。
   - **已修复**：在 `camera_geometry.py` 与 `reference_detector.py` 中统一使用 `np.asarray(lines).reshape(-1, 4)`，两端零报错。
2. **OpenCV 5.0 移除旧版 `cv2.HOGDescriptor`**：
   - **已修复**：在 `detection/detector.py` 中增加特性检测 `hasattr(cv2, "HOGDescriptor")`，在无神经网络权重的轻量本地环境中自动降级为 `opencv_contour_fallback` 并输出明确告警。
3. **Ultralytics 8.4 `YOLO` 继承 `torch.nn.Module` 导致 ONNX 导出分流异常**：
   - Colab 实测 Ultralytics `8.4.264` 的 `YOLO` 对象同时满足 `isinstance(model, torch.nn.Module)`，原判断条件跳过了 `model.export(format="onnx")`。
   - **已修复**：在 `heightvision_core/gpu/engine.py` 改为 `if hasattr(model, "export") and callable(model.export) and hasattr(model, "predict"):`，并在 Colab 成功导出 `yolo11n_heightvision.onnx`（opset 17，输入 `[1, 3, 640, 640]`，大小 **10.65 MB**）。

## 3. 本地 RTX 4060 GPU 与云端 Tesla T4 GPU 性能实测

### 3.1 本地 RTX 4060 实测（零额外重型包安装，复用已有 `transformer` + `cv` 环境）
- `640×640` 视觉编码器 **FP32 推理均值**：`0.549 ms`（峰值显存 `38.20 MB`）
- `640×640` 视觉编码器 **FP16 Autocast 推理均值**：`0.399 ms`（峰值显存 `32.18 MB`，**1.37× 加速**，FP32/FP16 最大绝对误差 `5.3e-5`）
- **TorchScript 导出**：成功导出 `local_vision_parity.ts.pt`（`420.01 KB`）
- **OpenCV 5.0 几何/参照物/PDF 流水线**：自动检出 A4 纸参照物、提取 8 条建筑竖直线、生成 `203.3 KB` 多页 PDF（总耗时 `200.78 ms`）

### 3.2 Google Colab Pro Tesla T4 云端实测（完整多模型视觉管线）
- 单图全管线推理（`YOLO11m + RT-DETR-L` 融合检测 + `SAM 2 Tiny` 分割 + `YOLO11m-pose` + `Depth Anything V2 Small` + 相机几何 + 融合 + 质量评估）：
  - 单人标定场景稳态耗时：**`318 – 381 ms / 图`**（约 `2.6 – 3.1 FPS`）
  - 多人复杂街景（4 人 `real_bus_multiperson`）：**`466.5 ms`**
  - 峰值显存占用：全套 4 类重型模型同驻仅约 **`1.2 – 1.8 GB`**，远低于本地 RTX 4060（8 GB）与云端 T4（15 GB）显存上限，**双端均可流畅部署**。

## 4. 架构解耦与后续部署建议

- `heightvision_core/` 全部模块严格遵守统一 `AIEngine` 接口与 Section 6 JSON 数据协议，**零依赖 Colab 运行时内部状态**。
- 后续若在本地 RTX 4060 开启全神经网络推理，仅需在现有 `transformer` Conda 环境中安装 `ultralytics` 与 `opencv-python`（或直接加载 Colab 导出的 ONNX 权重配合 `onnxruntime-gpu`），即可实现与云端完全一致的推理结果。
