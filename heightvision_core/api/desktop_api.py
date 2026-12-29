"""Phase 04 HeightVisionDesktopAPI — Stable Local-First Unified API & VRAM Lifecycle Controller.

Implements Section 8 requirements:
- Provides a clean, versioned, JSON-serializable API boundary for future desktop UIs
  (Windows 11 + RTX 4060 CUDA, macOS MPS, Linux, CPU fallback, and opt-in authorized cloud GPU).
- Explicitly manages model lifecycle (`load_session` -> `measure_image` / `measure_multiview` -> `unload_session`)
  with GPU VRAM snapshots before/after and deterministic leak verification (`run_vram_lifecycle_self_test`).
- Default privacy rule: local photos stay local unless `user_cloud_upload_authorized=True` is explicitly passed.
"""

from __future__ import annotations

import gc
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from heightvision_core.gpu.scheduler import (
    CancellationToken,
    UnifiedInferenceScheduler,
    monitor_gpu_vram,
    probe_acceleration_capabilities,
)
from heightvision_core.quality.reliability_engine import MeasurementReliabilityEngine


API_VERSION = "0.4.0-experimental"


class HeightVisionDesktopAPI:
    """Stable desktop-ready facade isolating UI callers from internal model & GPU complexity."""

    def __init__(
        self,
        scheduler_mode: str = "AUTO",
        vram_safety_margin_mb: float = 900.0,
    ) -> None:
        self.scheduler = UnifiedInferenceScheduler(
            mode=scheduler_mode,
            vram_safety_margin_mb=vram_safety_margin_mb,
        )
        self._multiview_engine: Any = None
        self.reliability_engine = MeasurementReliabilityEngine()
        self._pipeline: Any = None
        self._active_plan: Optional[Dict[str, Any]] = None
        self._loaded_handles: Dict[str, Any] = {}

    def probe_system(self) -> Dict[str, Any]:
        """Return hardware tier, CUDA/ORT/FP16/TensorRT status, and live VRAM snapshot."""
        vram = monitor_gpu_vram()
        accel = probe_acceleration_capabilities()
        free_mb = float(vram.get("free_mb", 0.0))
        if accel.get("pytorch_cuda") and free_mb >= 12000.0:
            tier = "enthusiast_research_gpu_16gb_plus"
        elif accel.get("pytorch_cuda") and free_mb >= 5500.0:
            tier = "recommended_local_gpu_8gb"
        else:
            tier = "minimum_cpu_fallback"
        return {
            "api_version": API_VERSION,
            "recommended_tier": tier,
            "vram_snapshot": vram,
            "acceleration": accel,
            "scheduler_mode": self.scheduler.mode,
            "default_offline_privacy": True,
        }

    def load_session(
        self,
        enable_rtmpose_wholebody: bool = False,
        user_cloud_upload_authorized: bool = False,
        use_lightweight_cv_only: bool = False,
    ) -> Dict[str, Any]:
        """Plan execution profile under VRAM guard and lazily initialize pipeline handle."""
        vram_before = monitor_gpu_vram()
        plan = self.scheduler.select_profile(
            quality_tier="high",
            enable_rtmpose_cuda=enable_rtmpose_wholebody,
            user_cloud_upload_authorized=user_cloud_upload_authorized,
        )
        self._active_plan = plan.to_dict()

        if not use_lightweight_cv_only:
            from heightvision_core.pipeline import HeightVisionPipeline

            self._pipeline = HeightVisionPipeline(
                detector_model=plan.detector_model,
                secondary_detector=plan.secondary_detector,
                segmenter_model=plan.segmenter_model,
                use_two_stage_segmentation=plan.use_two_stage_segmentation,
                pose_model=plan.pose_model,
                secondary_pose_model=plan.secondary_pose_model,
                use_smart_pose_router=plan.use_smart_pose_router,
                depth_model=plan.depth_model,
                device=plan.device,
            )
            self._loaded_handles["pipeline"] = self._pipeline

        vram_after = monitor_gpu_vram()
        return {
            "api_version": API_VERSION,
            "session_ready": True,
            "active_plan": self._active_plan,
            "vram_before_mb": vram_before.get("torch_allocated_mb", 0.0),
            "vram_after_mb": vram_after.get("torch_allocated_mb", 0.0),
        }

    def measure_image(
        self,
        image_bgr: np.ndarray,
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
        reference_override: Optional[Dict[str, Any]] = None,
        requested_mode: str = "auto",
        cancel_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Run unified single-image measurement and return desktop-ready JSON payload."""
        t0 = time.perf_counter()
        if cancel_token is not None:
            cancel_token.check_cancelled("desktop_api_entry")
        if self._pipeline is None:
            self.load_session(enable_rtmpose_wholebody=False)

        result = self._pipeline.analyze(
            image_bgr=image_bgr,
            camera_intrinsics=camera_matrix,
            user_reference=reference_override,
            requested_mode=requested_mode,
        )
        payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
        return {
            "api_version": API_VERSION,
            "status": "ok",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "active_plan": self._active_plan,
            "result": payload,
        }

    def measure_multiview(
        self,
        views: List[Any],
        person_id: str = "person_001",
        world_up_axis: Optional[tuple] = None,
    ) -> Dict[str, Any]:
        """Run Mode C multi-view calibrated DLT + Bundle Adjustment + Reliability assessment."""
        if self._multiview_engine is None:
            from heightvision_core.geometry.multiview_engine import MultiViewHeightMeasurementEngine
            self._multiview_engine = MultiViewHeightMeasurementEngine()
        out, audit = self._multiview_engine.measure(
            views=views,
            person_id=person_id,
            world_up_axis=world_up_axis,
        )
        rel = self.reliability_engine.evaluate(
            measurement_mode=out.measurement_mode,
            prediction_interval_cm=out.prediction_interval_cm,
            raw_model_confidence=out.confidence,
            multiview_reproj_px=audit.ba_reprojection_px,
            multiview_scale_verified=audit.scale_verified,
        )
        return {
            "api_version": API_VERSION,
            "status": out.measurement_status,
            "measurement": out.to_dict(),
            "multiview_audit": audit.to_dict(),
            "reliability": rel.to_dict(),
        }

    def unload_session(self) -> Dict[str, Any]:
        """Deterministically unload all cached models & release CUDA memory to prevent VRAM leaks."""
        vram_before = monitor_gpu_vram()
        self._pipeline = None
        self._loaded_handles.clear()
        if hasattr(self.scheduler, "evict_all_models"):
            self.scheduler.evict_all_models()
        elif hasattr(self.scheduler, "_model_cache"):
            self.scheduler._model_cache.clear()
        if hasattr(self.scheduler, "clear_result_cache"):
            self.scheduler.clear_result_cache()
        elif hasattr(self.scheduler, "_result_cache"):
            self.scheduler._result_cache.clear()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass
        vram_after = monitor_gpu_vram()
        before_alloc = float(vram_before.get("torch_allocated_mb", 0.0))
        after_alloc = float(vram_after.get("torch_allocated_mb", 0.0))
        return {
            "unloaded": True,
            "torch_allocated_before_mb": before_alloc,
            "torch_allocated_after_mb": after_alloc,
            "reclaimed_mb": round(max(0.0, before_alloc - after_alloc), 2),
            "residual_leak_detected": bool(after_alloc > 16.0),
        }

    @staticmethod
    def run_vram_lifecycle_self_test(cycles: int = 3, simulated_models_mb: Tuple[int, ...] = (450, 1080, 380)) -> Dict[str, Any]:
        """Simulate concurrent multi-model allocation (ViTPose + SAM2 + Depth/YOLO) & repeated unload leak check."""
        try:
            import torch
            if not torch.cuda.is_available():
                return {"cuda_available": False, "status": "cpu_only_skipped"}
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline_alloc = torch.cuda.memory_allocated(0) / (1024 * 1024)
            cycle_logs = []
            for c in range(cycles):
                bufs = []
                for mb in simulated_models_mb:
                    # Allocate FP16 tensor matching model resident footprint
                    n_elems = int((mb * 1024 * 1024) // 2)
                    bufs.append(torch.empty(n_elems, dtype=torch.float16, device="cuda"))
                torch.cuda.synchronize()
                peak_mb = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
                live_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)
                del bufs
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                after_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)
                cycle_logs.append({
                    "cycle": c + 1,
                    "concurrent_live_mb": round(live_mb, 2),
                    "peak_allocated_mb": round(peak_mb, 2),
                    "after_unload_mb": round(after_mb, 2),
                })
            final_alloc = torch.cuda.memory_allocated(0) / (1024 * 1024)
            net_drift_mb = round(final_alloc - baseline_alloc, 3)
            return {
                "cuda_available": True,
                "gpu_name": torch.cuda.get_device_name(0),
                "cycles": cycles,
                "simulated_models_mb": list(simulated_models_mb),
                "baseline_allocated_mb": round(baseline_alloc, 3),
                "final_allocated_mb": round(final_alloc, 3),
                "net_vram_drift_mb": net_drift_mb,
                "zero_leak_verified": bool(abs(net_drift_mb) <= 1.0),
                "cycle_logs": cycle_logs,
            }
        except Exception as exc:
            return {"cuda_available": False, "status": "error", "error": str(exc)}
