"""Phase 03 UnifiedInferenceScheduler — VRAM-Aware Dual-GPU, Lazy-Load, Cache & Recovery Engine.

Implements Section 7 requirements:
- Supports all 5 modes:
  `LOCAL_GPU_ONLY`, `CLOUD_GPU_ONLY`, `AUTO`, `HYBRID`, `CPU_FALLBACK`
- Dynamic model profile selection based on live free GPU VRAM (explicitly accounting for
  RTMPose-m WholeBody CUDA EP's ~2,442 MB incremental allocation so it NEVER unconditionally
  saturates or OOMs an 8 GB local GPU like RTX 4060!).
- Model lazy loading & cache with explicit eviction.
- CUDA EP + PyTorch CUDA + FP16 + TensorRT availability probing.
- Multi-model pipeline execution with collaborative `CancellationToken`.
- Bounded LRU inference result cache keyed by image SHA-256 + request parameters.
- Real-time GPU VRAM monitoring & automatic OOM exception recovery to lightweight/CPU fallback.
- Strict privacy policy: local photos stay local by default; cloud upload requires explicit
  `user_cloud_upload_authorized=True`; Colab is explicitly marked as an experimental dev/eval
  environment and NEVER misrepresented as a permanent production server.
"""

from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from heightvision_core.gpu.engine import probe_hardware


def _probe_ort_cuda_ep() -> Tuple[bool, List[str]]:
    try:
        from heightvision_core.pose.pose_estimator import check_onnxruntime_cuda_ep
        return check_onnxruntime_cuda_ep()
    except Exception:
        try:
            import onnxruntime as ort
            provs = list(ort.get_available_providers())
            return ("CUDAExecutionProvider" in provs), provs
        except Exception:
            return False, []


VALID_SCHEDULER_MODES = frozenset({
    "LOCAL_GPU_ONLY",
    "CLOUD_GPU_ONLY",
    "AUTO",
    "HYBRID",
    "CPU_FALLBACK",
})

# Empirical VRAM budgets (MB) measured on Tesla T4 / RTX 4060 in Phase 02.2
MODEL_VRAM_BUDGET_MB: Dict[str, float] = {
    "yolo11n": 230.0,
    "yolo11m": 360.0,
    "rtdetr_l": 500.0,
    "yolo11n_seg": 480.0,
    "yolo11m_seg": 620.0,
    "sam2_t": 1080.0,
    "yolo11n_pose": 240.0,
    "yolo11m_pose": 360.0,
    "vitpose_base": 450.0,
    "rtmpose_m": 2500.0,     # Phase 02.2 measured +2,442 MB ORT CUDA EP increment!
    "depth_anything_v2_small": 380.0,
    "depth_anything_v2_base": 820.0,
}


class TaskCancelledError(RuntimeError):
    """Raised cleanly when a cooperative CancellationToken is triggered."""


class CancellationToken:
    """Thread-safe cooperative task cancellation token for multi-stage pipelines."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason: Optional[str] = None

    def cancel(self, reason: str = "user_requested") -> None:
        self.reason = reason
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check_cancelled(self, stage: str = "") -> None:
        if self._event.is_set():
            raise TaskCancelledError(f"Inference cancelled at stage '{stage}' (reason={self.reason}).")


@dataclass
class InferenceProfilePlan:
    scheduler_mode: str
    execution_target: str  # local_gpu | colab_cloud_gpu | hybrid_local_plus_cloud | cpu_fallback
    device: str            # cuda | cpu
    detector_model: str
    secondary_detector: Optional[str]
    segmenter_model: str
    use_two_stage_segmentation: bool
    pose_model: str
    secondary_pose_model: Optional[str]
    use_smart_pose_router: bool
    depth_model: str
    use_fp16: bool
    tensorrt_available: bool
    ort_cuda_ep_available: bool
    estimated_vram_mb: float
    free_vram_mb: float
    cloud_upload_permitted: bool
    environment_role_note: str
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def monitor_gpu_vram() -> Dict[str, Any]:
    """Read live GPU total/allocated/reserved/free VRAM in MB (PyTorch CUDA + nvidia-smi fallback)."""
    snap: Dict[str, Any] = {
        "cuda_available": False,
        "gpu_name": None,
        "total_mb": 0.0,
        "free_mb": 0.0,
        "used_mb": 0.0,
        "torch_allocated_mb": 0.0,
        "torch_reserved_mb": 0.0,
        "source": "none",
    }
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            total_mb = total_b / (1024 * 1024)
            free_mb = free_b / (1024 * 1024)
            snap.update({
                "cuda_available": True,
                "gpu_name": props.name,
                "total_mb": round(total_mb, 1),
                "free_mb": round(free_mb, 1),
                "used_mb": round(max(0.0, total_mb - free_mb), 1),
                "torch_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1),
                "torch_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1),
                "source": "pytorch_cuda",
            })
            return snap
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 4:
                snap.update({
                    "cuda_available": False,  # nvidia-smi sees GPU even if current Python lacks CUDA torch
                    "gpu_name": parts[0],
                    "total_mb": float(parts[1]),
                    "free_mb": float(parts[2]),
                    "used_mb": float(parts[3]),
                    "source": "nvidia_smi_only",
                })
    except Exception:
        pass
    return snap


def probe_acceleration_capabilities() -> Dict[str, Any]:
    """Check PyTorch CUDA, FP16 Tensor Core support, ONNX Runtime CUDA EP, and TensorRT."""
    has_torch_cuda = False
    fp16_supported = False
    bf16_supported = False
    compute_capability: Optional[Tuple[int, int]] = None
    try:
        import torch
        if torch.cuda.is_available():
            has_torch_cuda = True
            cc = torch.cuda.get_device_capability(0)
            compute_capability = (int(cc[0]), int(cc[1]))
            fp16_supported = cc[0] >= 7  # Volta/Turing (T4=7.5, RTX 4060=8.9)
            bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    except Exception:
        pass

    has_ort_cuda, ort_provs = _probe_ort_cuda_ep()
    has_trt_py = False
    trt_version = None
    try:
        import tensorrt as trt  # type: ignore
        has_trt_py = True
        trt_version = getattr(trt, "__version__", "installed")
    except Exception:
        pass
    has_ort_trt = "TensorrtExecutionProvider" in ort_provs

    return {
        "pytorch_cuda": has_torch_cuda,
        "compute_capability": list(compute_capability) if compute_capability else None,
        "fp16_supported": fp16_supported,
        "bf16_supported": bf16_supported,
        "onnxruntime_cuda_ep": has_ort_cuda,
        "onnxruntime_providers": ort_provs,
        "tensorrt_available": bool(has_trt_py or has_ort_trt),
        "tensorrt_version": trt_version,
        "onnxruntime_tensorrt_ep": has_ort_trt,
    }


class UnifiedInferenceScheduler:
    """Phase 03 VRAM-aware unified inference scheduler across RTX 4060 local, CPU, and Colab GPU."""

    def __init__(
        self,
        mode: str = "AUTO",
        vram_safety_margin_mb: float = 900.0,
        max_result_cache_entries: int = 32,
        cloud_available: Optional[bool] = None,
        hardware_override: Optional[Dict[str, Any]] = None,
        accel_override: Optional[Dict[str, Any]] = None,
    ) -> None:
        mode_u = mode.upper()
        if mode_u not in VALID_SCHEDULER_MODES:
            raise ValueError(f"Invalid mode '{mode}'. Valid modes: {sorted(VALID_SCHEDULER_MODES)}")
        self.mode = mode_u
        self.vram_safety_margin_mb = float(vram_safety_margin_mb)
        self.max_result_cache_entries = int(max(1, max_result_cache_entries))
        self.hardware = dict(hardware_override) if hardware_override is not None else probe_hardware()
        self.accel = dict(accel_override) if accel_override is not None else probe_acceleration_capabilities()
        self.cloud_available = (
            bool(cloud_available) if cloud_available is not None else bool(self.hardware.get("is_google_colab"))
        )
        self._model_cache: Dict[str, Any] = {}
        self._result_cache: "OrderedDict[str, Any]" = OrderedDict()
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._recovery_events: List[Dict[str, Any]] = []

    def select_profile(
        self,
        quality_tier: str = "high",  # lightweight | balanced | high | max_fusion
        enable_rtmpose_cuda: bool = True,
        user_cloud_upload_authorized: bool = False,
        network_online: bool = True,
        free_vram_override_mb: Optional[float] = None,
    ) -> InferenceProfilePlan:
        """Select optimal hardware target and model stack respecting VRAM headroom and privacy consent."""
        notes: List[str] = []
        has_cuda = bool(self.hardware.get("cuda_available"))
        is_colab = bool(self.hardware.get("is_google_colab"))
        free_vram = (
            float(free_vram_override_mb)
            if free_vram_override_mb is not None
            else float(self.hardware.get("gpu_vram_free_mb") or 0.0)
        )
        ort_cuda = bool(self.accel.get("onnxruntime_cuda_ep"))
        fp16_ok = bool(self.accel.get("fp16_supported"))
        trt_ok = bool(self.accel.get("tensorrt_available"))

        # 1. Execution target resolution with strict privacy & cloud consent gate
        cloud_permitted = False
        if self.mode == "CPU_FALLBACK":
            target = "cpu_fallback"
            device = "cpu"
            notes.append("模式设为 CPU_FALLBACK，强制在本地 CPU 执行离线推理。")
        elif self.mode == "LOCAL_GPU_ONLY":
            target = "local_gpu" if has_cuda else "cpu_fallback"
            device = "cuda" if has_cuda else "cpu"
            notes.append("LOCAL_GPU_ONLY：所有照片严格保留在本地处理，禁止上传云端。")
        elif self.mode == "CLOUD_GPU_ONLY":
            if not is_colab and not user_cloud_upload_authorized:
                raise PermissionError(
                    "CLOUD_GPU_ONLY 被隐私策略拦截：本地照片上传云端 GPU 必须显式传入 user_cloud_upload_authorized=True！"
                )
            if not (self.cloud_available and network_online):
                raise RuntimeError("CLOUD_GPU_ONLY 请求失败：当前无可用云端 GPU 节点或网络离线。")
            target = "colab_cloud_gpu"
            device = "cuda" if has_cuda else "cpu"
            cloud_permitted = True
        else:
            # AUTO or HYBRID
            if is_colab and has_cuda:
                target = "colab_cloud_gpu"
                device = "cuda"
                cloud_permitted = True
                notes.append("当前运行于 Google Colab GPU 实验环境（仅作开发与评测，不作为永久生产服务）。")
            elif has_cuda:
                if self.mode == "HYBRID" and quality_tier == "max_fusion" and free_vram < 5200.0 and user_cloud_upload_authorized and self.cloud_available and network_online:
                    target = "hybrid_local_plus_cloud"
                    device = "cuda"
                    cloud_permitted = True
                    notes.append("HYBRID 模式：本地剩余显存不足以承载全模型融合，已获用户授权协同云端 GPU。")
                else:
                    target = "local_gpu"
                    device = "cuda"
                    notes.append(f"本地 GPU 离线优先（可用显存 {free_vram:.0f} MB，默认不上传用户照片）。")
            else:
                if user_cloud_upload_authorized and self.cloud_available and network_online:
                    target = "colab_cloud_gpu"
                    device = "cuda"
                    cloud_permitted = True
                else:
                    target = "cpu_fallback"
                    device = "cpu"
                    notes.append("本地无可用 CUDA 设备且未授权云端上传，自动回退 CPU_FALLBACK。")

        # 2. VRAM-budgeted model selection (explicitly guards RTMPose 2.44 GB CUDA allocation!)
        usable_vram = max(0.0, free_vram - self.vram_safety_margin_mb) if device == "cuda" else 0.0

        if device == "cpu" or quality_tier == "lightweight":
            det, sec_det = "yolo11n", None
            seg, two_stage = "yolo11n_seg", False
            pose, sec_pose, smart_router = "yolo11n_pose", None, False
            depth = "depth_anything_v2_small"
            if device == "cpu":
                notes.append("CPU 模式自动选择轻量级模型组合以控制推理延迟。")
        else:
            # Start with strong baseline on GPU: YOLO11m + YOLO11n-seg + ViTPose-base + DepthAnythingV2-small (~1,670 MB)
            det = "yolo11m" if usable_vram >= 1500.0 else "yolo11n"
            sec_det = "rtdetr_l" if (quality_tier in ("high", "max_fusion") and usable_vram >= 2600.0) else None
            seg = "yolo11n_seg"
            two_stage = bool(quality_tier in ("high", "max_fusion") and usable_vram >= 3400.0)
            pose = "vitpose_base" if usable_vram >= 1400.0 else "yolo11n_pose"
            smart_router = bool(pose == "vitpose_base" and quality_tier == "balanced")
            depth = "depth_anything_v2_small"

            base_est = (
                MODEL_VRAM_BUDGET_MB[det]
                + (MODEL_VRAM_BUDGET_MB[sec_det] if sec_det else 0.0)
                + MODEL_VRAM_BUDGET_MB[seg]
                + (MODEL_VRAM_BUDGET_MB["sam2_t"] if two_stage else 0.0)
                + MODEL_VRAM_BUDGET_MB[pose]
                + MODEL_VRAM_BUDGET_MB[depth]
            )

            # RTMPose CUDA EP (~2,500 MB) VRAM gate: ONLY enable on GPU when headroom clearly permits!
            sec_pose = None
            if enable_rtmpose_cuda and quality_tier in ("high", "max_fusion"):
                if not ort_cuda:
                    notes.append("ONNX Runtime 未启用 CUDAExecutionProvider，跳过 RTMPose GPU 融合以防 CPU 1.7s 拖慢。")
                elif (usable_vram - base_est) >= MODEL_VRAM_BUDGET_MB["rtmpose_m"]:
                    sec_pose = "rtmpose_m"
                    notes.append(
                        f"可用显存裕量充足 ({usable_vram - base_est:.0f} MB >= 2500 MB)，启用 RTMPose-m WholeBody CUDA EP 联合融合。"
                    )
                else:
                    notes.append(
                        f"显存闸门保护触发：启用基础栈后剩余裕量 {usable_vram - base_est:.0f} MB < RTMPose CUDA 所需 2500 MB，"
                        "已自动抑制 RTMPose 无条件驻留本地 GPU，保留 ViTPose-base 高精度路线防 OOM！"
                    )

        est_vram = (
            MODEL_VRAM_BUDGET_MB.get(det, 300.0)
            + (MODEL_VRAM_BUDGET_MB.get(sec_det, 0.0) if sec_det else 0.0)
            + MODEL_VRAM_BUDGET_MB.get(seg, 450.0)
            + (MODEL_VRAM_BUDGET_MB["sam2_t"] if two_stage else 0.0)
            + MODEL_VRAM_BUDGET_MB.get(pose, 400.0)
            + (MODEL_VRAM_BUDGET_MB.get(sec_pose, 0.0) if sec_pose else 0.0)
            + MODEL_VRAM_BUDGET_MB.get(depth, 380.0)
        ) if device == "cuda" else 0.0

        env_note = (
            "Google Colab 仅用于研发、微调与可复现实验评测，不作为长期稳定的生产推理服务器。"
            if target == "colab_cloud_gpu"
            else "默认本地离线推理（Windows RTX GPU / CPU），用户图片不离开本地设备。"
        )

        return InferenceProfilePlan(
            scheduler_mode=self.mode,
            execution_target=target,
            device=device,
            detector_model=det,
            secondary_detector=sec_det,
            segmenter_model=seg,
            use_two_stage_segmentation=two_stage,
            pose_model=pose,
            secondary_pose_model=sec_pose,
            use_smart_pose_router=smart_router,
            depth_model=depth,
            use_fp16=bool(device == "cuda" and fp16_ok),
            tensorrt_available=trt_ok,
            ort_cuda_ep_available=ort_cuda,
            estimated_vram_mb=round(est_vram, 1),
            free_vram_mb=round(free_vram, 1),
            cloud_upload_permitted=cloud_permitted,
            environment_role_note=env_note,
            notes=notes,
        )

    def get_or_load_model(self, cache_key: str, factory: Callable[[], Any]) -> Any:
        """Lazy-load a model/pipeline once and reuse from cache."""
        if cache_key not in self._model_cache:
            self._model_cache[cache_key] = factory()
        return self._model_cache[cache_key]

    def clear_caches(self, release_cuda: bool = True) -> None:
        self._model_cache.clear()
        self._result_cache.clear()
        gc.collect()
        if release_cuda:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    @staticmethod
    def compute_request_key(image_bgr: np.ndarray, params: Dict[str, Any]) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(image_bgr).tobytes())
        h.update(json.dumps(params, sort_keys=True, default=str).encode("utf-8"))
        return h.hexdigest()

    def execute_with_cache_and_recovery(
        self,
        image_bgr: np.ndarray,
        request_params: Dict[str, Any],
        primary_fn: Callable[[], Any],
        fallback_fn: Optional[Callable[[], Any]] = None,
        cancel_token: Optional[CancellationToken] = None,
        use_result_cache: bool = True,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Run inference with SHA-256 LRU caching, cooperative cancellation, and OOM recovery."""
        if cancel_token is not None:
            cancel_token.check_cancelled("pre_execution")

        cache_key = self.compute_request_key(image_bgr, request_params)
        if use_result_cache and cache_key in self._result_cache:
            self._result_cache.move_to_end(cache_key)
            self._cache_hits += 1
            return self._result_cache[cache_key], {
                "cache_hit": True,
                "recovered_from_error": False,
                "vram_after": monitor_gpu_vram(),
            }

        self._cache_misses += 1
        t0 = time.perf_counter()
        recovered = False
        recovery_reason = None

        try:
            if cancel_token is not None:
                cancel_token.check_cancelled("primary_inference")
            result = primary_fn()
        except TaskCancelledError:
            raise
        except Exception as exc:
            err_str = str(exc)
            is_oom_or_gpu = ("out of memory" in err_str.lower()) or ("cuda" in err_str.lower()) or isinstance(exc, MemoryError)
            if fallback_fn is None or not is_oom_or_gpu:
                raise
            # Automatic OOM / CUDA exception recovery: flush GPU cache & run safe fallback!
            self.clear_caches(release_cuda=True)
            recovery_reason = f"GPU/OOM recovery triggered: {err_str[:160]}"
            self._recovery_events.append({"timestamp": time.time(), "reason": recovery_reason})
            if cancel_token is not None:
                cancel_token.check_cancelled("oom_fallback_inference")
            result = fallback_fn()
            recovered = True

        if cancel_token is not None:
            cancel_token.check_cancelled("post_execution")

        if use_result_cache:
            self._result_cache[cache_key] = result
            if len(self._result_cache) > self.max_result_cache_entries:
                self._result_cache.popitem(last=False)

        return result, {
            "cache_hit": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "recovered_from_error": recovered,
            "recovery_reason": recovery_reason,
            "cache_stats": {"hits": self._cache_hits, "misses": self._cache_misses, "entries": len(self._result_cache)},
            "vram_after": monitor_gpu_vram(),
        }
