# HeightVision AI — macOS 兼容性说明 (Phase 02)

## 1. 硬件加速支持矩阵

| macOS 架构 | PyTorch 加速设备 | ONNX Runtime Provider | 推荐模型配置 |
|---|---|---|---|
| **Apple Silicon (M1 / M2 / M3 / M4)** | `mps` (Metal Performance Shaders) 或 `cpu` | `CoreMLExecutionProvider` / `CPUExecutionProvider` | `YOLO11n/m` + `YOLO11n-seg` + `ViTPose-base` (`mps`/`cpu`) + `Depth Anything V2 Small` |
| **Intel x86_64 Mac** | `cpu` | `CPUExecutionProvider` | `YOLO11n` + `YOLO11n-seg` + `YOLO11n-pose` (或委托授权云端 GPU) |

## 2. 跨平台代码兼容性核查要点
1. **无 Windows 硬编码路径**：`heightvision_core/` 内部全部使用 `pathlib.Path` 跨平台路径拼接；PDF 字体加载（`pdf_report.py`）在找不到中文字体时自动回退至 DejaVuSans / 默认字体（macOS 可选 `/System/Library/Fonts/PingFang.ttc`）。
2. **CUDA 不可用时的安全降级**：
   - `IntelligentGPUScheduler` 在 `cuda_available=False` 时自动进入 `local_cpu_fallback`（离线安全运行），绝不因缺失 NVIDIA 驱动崩溃。
   - `RTMPose` 通过 `check_onnxruntime_cuda_ep()` 严格检测 `CUDAExecutionProvider`，在 macOS 上如实上报 `CPUExecutionProvider` / `CoreMLExecutionProvider`。
3. **Apple Silicon MPS 注意事项**：
   - 若使用 `device="mps"`，建议设置环境变量 `PYTORCH_ENABLE_MPS_FALLBACK=1`，确保部分 PyTorch 稀疏/插值算子（如 `bicubic` 深度图上采样）平滑回退至 CPU 而非报错。
   - OpenCV 相机标定、Criminisi 单视图测量、`cv2.solvePnP`、多视角 DLT 三角测量与 `HeightEvaluationEngine` 均为纯 NumPy / OpenCV CPU 数值计算，在 macOS 与 Windows/Linux 上结果完全一致。

## 3. macOS 推荐安装命令
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Apple Silicon 启用 PyTorch + 核心视觉模型：
pip install torch torchvision ultralytics transformers onnxruntime gradio reportlab
PYTORCH_ENABLE_MPS_FALLBACK=1 pytest -v heightvision_core/tests/
```
