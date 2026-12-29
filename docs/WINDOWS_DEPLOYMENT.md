# HeightVision AI — Windows 本地部署与双 GPU 调度指南 (Phase 03)

## 1. Windows 硬件运行配置标准

| 配置档位 | 适用场景 | 推荐硬件 | 启用模型组合 |
|---|---|---|---|
| **最低配置（CPU 兜底）** | 跑通全部 52 项单元测试、相机几何/ArUco/PnP/Criminisi 标定与轻量 CPU 推理 | 4 核 CPU (i5/Ryzen 5) · 8 GB RAM · 无独显 | `YOLO11n` + `YOLO11n-seg` + `YOLO11n-pose` + 几何深度 |
| **推荐配置（本地高精度 GPU）** | 本地离线全流程高精度测量（**已在 RTX 4060 8GB 实测通过**） | 6 核+ CPU · 16 GB RAM · **NVIDIA RTX 3060 / 4060 (≥ 8 GB VRAM)** · CUDA 12.x | `YOLO11m + RT-DETR-L` + `SAM 2 Tiny` + `ViTPose-base` + `Depth Anything V2 Small`（~3.25 GB VRAM） |
| **发烧 / 科研全融合配置** | 含 RTMPose WholeBody-133 CUDA EP（`+2.44 GB` 显存）的全模型融合与批量评测 | 8 核+ CPU · 32 GB RAM · **RTX 4080 / 4090 (16–24 GB VRAM)** 或云端 T4/L4 | 上述全部 + `RTMPose-m WholeBody-133 (CUDA EP)` 联合融合（~5.6 GB VRAM） |

> 💡 **配置不够或不想占用本地硬盘？** 可直接使用免费的 **Google Colab (Tesla T4 16GB)** 或 **Kaggle Notebooks (T4×2)** 运行 `notebooks/phase03/`，云端完全运行在您自己的账号临时容器中，零本地空间占用。

---

## 2. Phase 03 本地 RTX 4060 8 GB 实测验证记录

已在 Windows 11 + NVIDIA GeForce RTX 4060 8 GB 环境下通过实测（记录文件：`reports/phase03_local_rtx4060_verify.json`）：
- **PyTorch / CUDA**：`PyTorch 2.14.0+cu126`，Compute Capability `8.9` (Ada Lovelace)
- **实测空闲显存**：`7107 MB / 8187.5 MB`
- **FP16 数值一致性**：支持 `FP16` 与 `BF16`，FP32 vs FP16 最大偏差 `0.000975`
- **智能调度决策**：`UnifiedInferenceScheduler(mode="AUTO")` 自动选择 `local_gpu`，规划 `YOLO11m + SAM2 + ViTPose-base + Depth Anything V2`（预估占用 `3250 MB`），并受 **RTMPose 显存闸门（3500 MB 余量门槛）** 保护防止 8 GB 卡并发 OOM。

---

## 3. 环境安装（Python 3.11 / 3.12）

建议使用独立 Conda 或 `venv` 虚拟环境：

```powershell
# 1. 创建隔离环境（Python 3.11 或 3.12 均已通过 CI 验证）
conda create -n heightvision python=3.11 -y
conda activate heightvision

# 2. 安装轻量核心与全部 52 项单元测试依赖
pip install -r requirements.txt

# 3. 安装本地 NVIDIA CUDA 版 PyTorch（按本机 CUDA 12.x 驱动选择对应索引）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. 按需启用视觉大模型（Ultralytics / Transformers / Gradio）
pip install ultralytics transformers accelerate gradio reportlab
```

### 可选：在 Windows 本地启用 RTMPose WholeBody ONNX Runtime CUDA EP
> ⚠️ Windows 上 `onnxruntime-gpu` 对本机 CUDA/cuDNN DLL 路径高度敏感；如未安装，系统会自动使用 `ViTPose-base (PyTorch CUDA)` 并绝不会将 CPU EP 伪标为 CUDA。

```powershell
pip install onnxruntime-gpu rtmlib
# 验证 CUDAExecutionProvider 是否真正激活（非静默回退 CPU）
python -c "from heightvision_core.pose.pose_estimator import check_onnxruntime_cuda_ep; print(check_onnxruntime_cuda_ep())"
```
若返回 `cuda_ep_available: False`，请检查本机是否安装了匹配版本的 CUDA 12.x Toolkit 与 cuDNN 9.x，并调用 `onnxruntime.preload_dlls()` 或参考 [reports/phase03_rtmpose_cuda_integration_report.md](../reports/phase03_rtmpose_cuda_integration_report.md)。

---

## 4. OpenCV 4.7+ / 5.0 兼容性说明
- `camera_geometry.py` 与 `reference_detector.py` 统一兼容 OpenCV 4.x `(N,1,4)` 与 OpenCV 5.0 `(N,4)` 的 `HoughLinesP` 返回形状。
- `real_world_geometry.py` 的 ArUco 检测同时兼容 OpenCV 4.7+ 新接口 `cv2.aruco.ArucoDetector` 与旧版 `cv2.aruco.detectMarkers`。
- `detection/detector.py` 自动检测 OpenCV 5.0 是否移除 `HOGDescriptor` 并平滑降级。

---

## 5. 本地验证命令

```powershell
cd <PROJECT_ROOT>

# 1. 运行 Phase 01–03 全部 52 项单元、融合与物理一致性测试（纯 CPU 即可，~5 秒）
python -B -m pytest -v -p no:cacheprovider heightvision_core/tests/

# 2. 验证本地 CUDA GPU (FP32/FP16) 与 UnifiedInferenceScheduler 路由决策
python scripts/local_gpu_verify.py --mode torch_gpu

# 3. 本地 OpenCV 几何 / ArUco / 参照物冒烟验证
python scripts/local_gpu_verify.py --mode cv_pipeline
```

---

## 6. UnifiedInferenceScheduler 5 种调度模式与隐私红线
- 支持：`LOCAL_GPU_ONLY`、`CLOUD_GPU_ONLY`、`AUTO`、`HYBRID`、`CPU_FALLBACK`。
- 内置 **模型懒加载、SHA-256 推理结果 LRU 缓存、`CancellationToken` 任务取消、OOM 自动降级、FP16 与可选 TensorRT 探测**。
- **默认 100% 本地离线处理图片**：除非调用方显式传入 `user_cloud_upload_authorized=True`，否则绝不向任何云端节点上传图片；未授权调用 `CLOUD_GPU_ONLY` 会立即抛出 `PermissionError`。
