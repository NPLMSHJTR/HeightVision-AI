# HeightVision AI — Windows 本地部署与双 GPU 运行说明 (Phase 02)

## 1. 硬件与软件前置条件
- **操作系统**：Windows 10 / 11 (64-bit)
- **GPU（推荐）**：NVIDIA RTX 3060 / 4060 及以上（≥ 8 GB VRAM），已安装最新 NVIDIA 驱动（CUDA UMD ≥ 12.4）
- **CPU Fallback**：无独显或未安装 CUDA 版 PyTorch 时自动无缝切换至 `local_cpu_fallback`
- **Python**：3.11 或 3.12（推荐使用独立 Conda 环境隔离，避免污染系统环境）

## 2. 轻量离线安装（推荐，复用已有环境避免重复占用磁盘）
若本机已存在带 CUDA PyTorch 的 Conda 环境（例如已安装 CUDA 版 PyTorch 与 `transformers` 的独立环境）：
```powershell
conda activate transformer
pip install opencv-python-headless scipy Pillow PyYAML pytest
# 按需启用全神经网络本地推理（会下载约 300-600 MB 权重至本地缓存）：
# pip install ultralytics onnxruntime-gpu gradio reportlab
```

## 3. OpenCV 5.0 兼容性说明（已实测修复）
- 本项目已在 `camera_geometry.py` 与 `reference_detector.py` 中统一兼容 OpenCV 4.x `(N,1,4)` 与 OpenCV 5.0 `(N,4)` 的 `HoughLinesP` 返回格式。
- `detection/detector.py` 自动检测 OpenCV 5.0 是否移除 `HOGDescriptor` 并平滑降级。

## 4. 本地 GPU / CPU Fallback 与自动化测试命令
```powershell
cd <PROJECT_ROOT>
# 1. 运行全部 Phase 01 + Phase 02 + Phase 02.1 自动化回归测试
python -m pytest -v heightvision_core/tests/

# 2. 本地 RTX GPU FP32/FP16 与 TorchScript 实测（在已装 CUDA PyTorch 的环境中执行）
python scripts/local_gpu_verify.py --mode torch_gpu

# 3. 本地 OpenCV 几何/参照物/PDF 冒烟验证
python scripts/local_gpu_verify.py --mode cv_pipeline
```

## 5. 双 GPU 智能调度与离线隐私默认策略
- 默认调度模式 `IntelligentGPUScheduler(mode="AUTO")` **默认本地离线处理用户图片**；
- 除非显式传入 `user_cloud_upload_authorized=True`，否则绝不向任何云端发送图片；`CLOUD_GPU_ONLY` 在未授权时直接抛出 `PermissionError`。
