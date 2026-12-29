"""Unified Dual-GPU AI Engine Interface (Phase 01 Section 9).

Design principles:
- Local GPU and Cloud GPU (Google Colab) share identical algorithm modules and JSON data schemas.
- Algorithm modules have ZERO hard dependency on Google Colab runtime internal state.
- Provides live hardware probing, model version registry, ONNX export & verification, and engine abstraction.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None  # type: ignore
import numpy as np

from heightvision_core.schemas import FrameAnalysisResult


def probe_hardware() -> Dict[str, Any]:
    """Inspect Python, CUDA, GPU model, VRAM, PyTorch, OpenCV, ONNXRuntime, Colab & Drive availability."""
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "cwd": os.getcwd(),
        "opencv_version": getattr(cv2, "__version__", "unavailable"),
        "numpy_version": getattr(np, "__version__", "unavailable"),
        "pytorch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_vram_total_mb": None,
        "gpu_vram_free_mb": None,
        "onnxruntime_version": None,
        "onnxruntime_providers": [],
        "ultralytics_version": None,
        "transformers_version": None,
        "is_google_colab": False,
        "google_drive_mounted": False,
    }

    try:
        import torch
        info["pytorch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_total_mb"] = round(props.total_memory / (1024 * 1024), 1)
            free_b, _ = torch.cuda.mem_get_info(0)
            info["gpu_vram_free_mb"] = round(free_b / (1024 * 1024), 1)
    except Exception:
        pass

    # Fallback nvidia-smi query when torch is absent in current Python interpreter
    if info["gpu_name"] is None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 3:
                    info["gpu_name"] = parts[0]
                    info["gpu_vram_total_mb"] = float(parts[1])
                    info["gpu_vram_free_mb"] = float(parts[2])
        except Exception:
            pass

    for pkg, key in [("onnxruntime", "onnxruntime_version"), ("ultralytics", "ultralytics_version"), ("transformers", "transformers_version")]:
        try:
            mod = __import__(pkg)
            info[key] = getattr(mod, "__version__", "installed")
            if pkg == "onnxruntime":
                info["onnxruntime_providers"] = mod.get_available_providers()
        except Exception:
            pass

    try:
        import google.colab  # type: ignore  # noqa: F401
        info["is_google_colab"] = True
        info["google_drive_mounted"] = os.path.isdir("/content/drive/MyDrive")
    except Exception:
        info["is_google_colab"] = False
        info["google_drive_mounted"] = False

    return info


class ModelVersionRegistry:
    """Tracks model versions, exported artifact paths, and target execution profiles."""

    def __init__(self, registry_path: Optional[str | Path] = None) -> None:
        self.registry_path = Path(registry_path) if registry_path else None
        self.entries: List[Dict[str, Any]] = []
        if self.registry_path and self.registry_path.is_file():
            self.entries = json.loads(self.registry_path.read_text(encoding="utf-8"))

    def register(
        self,
        model_id: str,
        task: str,
        version: str,
        backend: str,
        runtime_target: str,
        artifact_path: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        entry = {
            "model_id": model_id,
            "task": task,
            "version": version,
            "backend": backend,
            "runtime_target": runtime_target,
            "artifact_path": artifact_path,
            "metrics": metrics or {},
            "registered_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        self.entries.append(entry)
        if self.registry_path:
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            self.registry_path.write_text(json.dumps(self.entries, ensure_ascii=False, indent=2), encoding="utf-8")
        return entry


def export_torch_model_onnx(
    model: Any,
    dummy_input_shape: Tuple[int, ...],
    output_path: str | Path,
    opset: int = 17,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Export a PyTorch module (or Ultralytics model) to ONNX and verify output parity if onnxruntime exists."""
    import torch

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Ultralytics YOLO wrapper support (note: Ultralytics v8.4+ YOLO subclasses nn.Module!)
    if hasattr(model, "export") and callable(model.export) and hasattr(model, "predict"):
        exported = model.export(format="onnx", opset=opset, imgsz=dummy_input_shape[-1], simplify=False)
        exp_path = Path(str(exported))
        if exp_path.resolve() != out.resolve() and exp_path.is_file():
            out.write_bytes(exp_path.read_bytes())
        return {
            "status": "exported",
            "format": "onnx",
            "opset": opset,
            "path": str(out),
            "size_mb": round(out.stat().st_size / (1024 * 1024), 3) if out.is_file() else 0.0,
            "export_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Generic PyTorch nn.Module export + numerical parity verification
    model_eval = model.to(device).eval()
    dummy = torch.randn(*dummy_input_shape, device=device)
    with torch.no_grad():
        torch_out = model_eval(dummy)
        if isinstance(torch_out, (tuple, list)):
            torch_out = torch_out[0]
        torch_np = torch_out.detach().cpu().numpy()

    torch.onnx.export(
        model_eval,
        dummy,
        str(out),
        export_params=True,
        opset_version=opset,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )

    max_diff: Optional[float] = None
    ort_verified = False
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"input": dummy.detach().cpu().numpy()})[0]
        max_diff = float(np.max(np.abs(torch_np - ort_out)))
        ort_verified = True
    except Exception:
        pass

    return {
        "status": "exported",
        "format": "onnx",
        "opset": opset,
        "path": str(out),
        "size_mb": round(out.stat().st_size / (1024 * 1024), 3),
        "ort_verified": ort_verified,
        "max_abs_diff": round(max_diff, 7) if max_diff is not None else None,
        "export_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


class AIEngine(ABC):
    """Abstract interface shared identically by LocalGPUEngine and ColabCloudGPUEngine."""

    def __init__(self, runtime_mode: str, device: str = "auto") -> None:
        self.runtime_mode = runtime_mode
        self.device = device
        self.hardware_info = probe_hardware()

    @abstractmethod
    def analyze_image(
        self,
        image_bgr: np.ndarray,
        image_id: str = "frame_001",
        **kwargs: Any,
    ) -> FrameAnalysisResult:
        """Execute full height measurement pipeline and return unified FrameAnalysisResult."""

    def health_check(self) -> Dict[str, Any]:
        return {
            "runtime_mode": self.runtime_mode,
            "requested_device": self.device,
            "hardware": self.hardware_info,
        }


class LocalGPUEngine(AIEngine):
    """Local workstation GPU / CPU engine (e.g. RTX 4060 8GB)."""

    def __init__(
        self,
        detector_model: str = "yolo11n",
        segmenter_model: str = "yolo11n_seg",
        pose_model: str = "yolo11n_pose",
        depth_model: str = "depth_anything_v2_small",
        device: str = "auto",
        allow_fallback: bool = True,
    ) -> None:
        super().__init__(runtime_mode="local_gpu", device=device)
        from heightvision_core.pipeline import HeightVisionPipeline
        self.pipeline = HeightVisionPipeline(
            detector_model=detector_model,
            segmenter_model=segmenter_model,
            pose_model=pose_model,
            depth_model=depth_model,
            device=device,
            allow_fallback=allow_fallback,
            runtime_mode="local_gpu",
        )

    def analyze_image(self, image_bgr: np.ndarray, image_id: str = "frame_001", **kwargs: Any) -> FrameAnalysisResult:
        return self.pipeline.analyze(image_bgr=image_bgr, image_id=image_id, **kwargs)


class ColabCloudGPUEngine(AIEngine):
    """Cloud GPU engine profile (e.g. Google Colab Pro T4/L4/A100); has zero hard Colab state coupling."""

    def __init__(
        self,
        detector_model: str = "yolo11m",
        segmenter_model: str = "sam2_b",
        pose_model: str = "vitpose_base",
        depth_model: str = "depth_anything_v2_base",
        secondary_detector: Optional[str] = "rtdetr_l",
        device: str = "auto",
        allow_fallback: bool = True,
    ) -> None:
        super().__init__(runtime_mode="colab_cloud_gpu", device=device)
        from heightvision_core.pipeline import HeightVisionPipeline
        self.pipeline = HeightVisionPipeline(
            detector_model=detector_model,
            secondary_detector=secondary_detector,
            segmenter_model=segmenter_model,
            pose_model=pose_model,
            depth_model=depth_model,
            device=device,
            allow_fallback=allow_fallback,
            runtime_mode="colab_cloud_gpu",
        )

    def analyze_image(self, image_bgr: np.ndarray, image_id: str = "frame_001", **kwargs: Any) -> FrameAnalysisResult:
        return self.pipeline.analyze(image_bgr=image_bgr, image_id=image_id, **kwargs)


class IntelligentGPUScheduler:
    """Phase 02 Dual-GPU Intelligent Execution Scheduler (Section 13).

    Modes:
    - LOCAL_GPU_ONLY: Offline local CUDA / CPU fallback (never uploads images).
    - CLOUD_GPU_ONLY: Requires explicit `user_cloud_upload_authorized=True` + cloud endpoint/runtime.
    - AUTO: Routes based on GPU capability, free VRAM, task complexity, network, and user consent.
      Defaults to offline local processing when cloud upload is NOT explicitly authorized!
    - HYBRID: Fast local pre-screening; escalates complex multi-person / high-precision jobs to cloud
      ONLY with explicit user consent.
    """

    VALID_MODES = {"LOCAL_GPU_ONLY", "CLOUD_GPU_ONLY", "AUTO", "HYBRID"}

    def __init__(
        self,
        mode: str = "AUTO",
        min_vram_for_high_precision_mb: float = 3500.0,
        cloud_available: Optional[bool] = None,
    ) -> None:
        mode_u = mode.upper()
        if mode_u not in self.VALID_MODES:
            raise ValueError(f"Invalid scheduler mode '{mode}'. Choose from {self.VALID_MODES}.")
        self.mode = mode_u
        self.min_vram_for_high_precision_mb = min_vram_for_high_precision_mb
        self.hardware = probe_hardware()
        self.cloud_available = (
            bool(cloud_available) if cloud_available is not None else bool(self.hardware.get("is_google_colab"))
        )

    def decide(
        self,
        task_complexity: str = "standard",  # lightweight | standard | high_precision_multi_model
        user_cloud_upload_authorized: bool = False,
        network_online: bool = True,
    ) -> Dict[str, Any]:
        """Return deterministic routing decision with explicit audit justification."""
        has_local_cuda = bool(self.hardware.get("cuda_available"))
        free_vram = float(self.hardware.get("gpu_vram_free_mb") or 0.0)
        is_colab = bool(self.hardware.get("is_google_colab"))

        if self.mode == "LOCAL_GPU_ONLY":
            target = "local_gpu" if has_local_cuda else "local_cpu_fallback"
            return {
                "scheduler_mode": self.mode,
                "execution_target": target,
                "cloud_upload_permitted": False,
                "reason": "LOCAL_GPU_ONLY enforces offline local processing.",
            }

        if self.mode == "CLOUD_GPU_ONLY":
            if not user_cloud_upload_authorized and not is_colab:
                raise PermissionError(
                    "CLOUD_GPU_ONLY blocked: uploading user images to cloud requires explicit user_cloud_upload_authorized=True."
                )
            if not (self.cloud_available and network_online):
                raise RuntimeError("CLOUD_GPU_ONLY requested, but cloud GPU endpoint or network is unavailable.")
            return {
                "scheduler_mode": self.mode,
                "execution_target": "colab_cloud_gpu",
                "cloud_upload_permitted": True,
                "reason": "Explicitly authorized CLOUD_GPU_ONLY execution.",
            }

        # AUTO or HYBRID
        needs_heavy = task_complexity == "high_precision_multi_model"
        local_sufficient = has_local_cuda and (free_vram >= self.min_vram_for_high_precision_mb or not needs_heavy)

        if is_colab and has_local_cuda:
            return {
                "scheduler_mode": self.mode,
                "execution_target": "colab_cloud_gpu",
                "cloud_upload_permitted": True,
                "reason": "Running directly inside Google Colab GPU runtime.",
            }
        if local_sufficient and self.mode == "AUTO":
            return {
                "scheduler_mode": self.mode,
                "execution_target": "local_gpu",
                "cloud_upload_permitted": False,
                "reason": f"Local GPU ({self.hardware.get('gpu_name')}, free {free_vram:.0f}MB) meets task complexity '{task_complexity}'.",
            }
        if (needs_heavy or not has_local_cuda) and user_cloud_upload_authorized and self.cloud_available and network_online:
            return {
                "scheduler_mode": self.mode,
                "execution_target": "hybrid_local_plus_cloud" if self.mode == "HYBRID" else "colab_cloud_gpu",
                "cloud_upload_permitted": True,
                "reason": "Heavy task escalated to authorized cloud GPU.",
            }
        return {
            "scheduler_mode": self.mode,
            "execution_target": "local_gpu" if has_local_cuda else "local_cpu_fallback",
            "cloud_upload_permitted": False,
            "reason": "Defaulting to offline local execution (cloud upload not authorized or unavailable).",
        }
