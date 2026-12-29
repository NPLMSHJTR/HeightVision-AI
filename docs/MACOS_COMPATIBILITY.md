# HeightVision AI — macOS 兼容性与部署指南 (Phase 03)

## 1. 硬件档位与加速支持矩阵

| macOS 架构 | 对应配置档位 | PyTorch 加速设备 | ONNX Runtime Provider | 推荐启用模块 |
|---|---|---|---|---|
| **Apple Silicon Pro/Max (≥ 16 GB 统一内存)** | 推荐档位（本地加速） | `mps` (Metal Performance Shaders) | `CoreMLExecutionProvider` / `CPUExecutionProvider` | `YOLO11m` + `SAM 2 Tiny` + `ViTPose-base` + `Depth Anything V2 Small` + 全部 Phase 03 几何/融合引擎 |
| **Apple Silicon 基础款 (M1/M2/M3/M4, 8 GB 内存)** | 最低/轻量档位 | `mps` / `cpu` | `CPUExecutionProvider` | `YOLO11n` + `YOLO11n-seg` + `YOLO11n-pose` + 全量 52 项单元测试与几何标定；大融合建议用 Colab T4 |
| **Intel x86_64 Mac** | 最低档位（纯 CPU） | `cpu` | `CPUExecutionProvider` | 纯 CPU 几何标定与轻量检测；全量视觉大模型建议在 Google Colab / Kaggle 免费 GPU 运行 |

---

## 2. Phase 03 跨平台兼容性核查要点
1. **零平台硬编码路径**：`heightvision_core/` 全部模块（含 Phase 03 新增的 `foot_engine.py`、`head_engine.py`、`landmark_fusion.py`、`real_world_geometry.py`、`mode_b_estimator.py`、`scheduler.py`、`real_photo_dataset.py`）均使用 `pathlib.Path` 跨平台路径拼接；PDF 报告自动兼容 macOS `/System/Library/Fonts/PingFang.ttc` 与通用 DejaVu 回退字体。
2. **无 CUDA 环境的诚实上报与安全回退**：
   - `UnifiedInferenceScheduler` 在 `cuda_available=False` 时自动落入 `CPU_FALLBACK`（或显式启用 Apple Silicon `mps`），不会因缺失 NVIDIA CUDA 崩溃。
   - `check_onnxruntime_cuda_ep()` 与 `inspect_rtmlib_active_providers()` 在 macOS 上严格上报 `CPUExecutionProvider` / `CoreMLExecutionProvider`，绝不伪装成 CUDA GPU。
3. **Apple Silicon MPS 注意事项**：
   - 建议设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，让尚未支持 MPS 的少量插值/双三次上采样算子平滑回退到 CPU。
   - `RealWorldGeometryEngine`（OpenCV ArUco/棋盘格/solvePnP/IPPE/Criminisi）、`AllometricModeBEstimator`、`FootLocalizationEngine`、`HeadTopLocalizationEngine` 与 `HeightEvaluationEngine` 均为纯 NumPy / OpenCV 数值计算，macOS 与 Windows / Linux 数值结果严格一致。

---

## 3. macOS 快速安装与 52 项测试命令
```bash
python3 -m venv .venv && source .venv/bin/activate

# 1. 安装核心依赖并运行 Phase 01–03 全部 52 项测试（Python 3.11 / 3.12）
pip install -r requirements.txt
python -B -m pytest -v -p no:cacheprovider heightvision_core/tests/

# 2. 按需安装 PyTorch 与视觉模型依赖（Apple Silicon 自动带 MPS）
pip install torch torchvision ultralytics transformers onnxruntime gradio reportlab
PYTORCH_ENABLE_MPS_FALLBACK=1 python -B -m pytest -v -p no:cacheprovider heightvision_core/tests/
```
