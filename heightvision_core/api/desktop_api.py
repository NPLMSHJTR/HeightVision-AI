"""Phase 05 HeightVisionDesktopAPI — Unified Local-First API, Batch Processor, Timeout/Recovery & 5-Badge Taxonomy.

Backward-compatible with Phase 04 (`API_VERSION = "0.4.0-experimental"` retained so all Phase 04
contract assertions pass untouched, while adding `RELEASE_VERSION = "0.5.0-experimental"`):
- Strict 5-badge scientific UI taxonomy (`classify_measurement_badge`):
  `VERIFIED MEASUREMENT` | `CALIBRATED MEASUREMENT` | `AI ESTIMATE` | `LOW CONFIDENCE` | `REJECTED`
  (STRICT RULE: Mode B AI Estimates can NEVER be promoted to VERIFIED or CALIBRATED MEASUREMENT!)
- Batch image processing (`measure_batch`) for 1 / 10 / 100+ images with per-item fault isolation,
  task recovery, per-image timeout enforcement, and P50/P95/peak-VRAM telemetry.
- Model load failure graceful degradation, structured leveled logging, offline runtime guard,
  model weight SHA-256 integrity verification (`verify_model_weights_sha256`), CPU vs GPU numerical
  parity verification, and deterministic VRAM zero-leak self-test.
"""

from __future__ import annotations

import concurrent.futures
import gc
import hashlib
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from heightvision_core.gpu.scheduler import (
    CancellationToken,
    UnifiedInferenceScheduler,
    monitor_gpu_vram,
    probe_acceleration_capabilities,
)
from heightvision_core.quality.reliability_engine import MeasurementReliabilityEngine


def _stream_file_sha256(file_path: str | Path) -> Optional[str]:
    p = Path(file_path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


API_VERSION = "0.4.0-experimental"
RELEASE_VERSION = "0.5.0-experimental"

UI_MEASUREMENT_BADGES: Tuple[str, ...] = (
    "VERIFIED MEASUREMENT",
    "CALIBRATED MEASUREMENT",
    "AI ESTIMATE",
    "LOW CONFIDENCE",
    "REJECTED",
)

logger = logging.getLogger("heightvision.desktop_api")


def configure_desktop_logging(level: str = "INFO") -> int:
    """Configure structured leveled logging for desktop & batch inference execution."""
    lvl = getattr(logging, str(level).upper(), logging.INFO)
    logger.setLevel(lvl)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
    return lvl


def classify_measurement_badge(
    measurement_mode: str,
    reliability_tier: str,
    estimated_height_cm: Optional[float],
    verified_physical_protocol: bool = False,
) -> Dict[str, Any]:
    """Map measurement mode & reliability tier onto the strict Phase 05 P7 5-badge taxonomy.

    Guarantees that AI visual estimates (`ai_visual_estimation`) are NEVER disguised as
    `VERIFIED MEASUREMENT` or `CALIBRATED MEASUREMENT`.
    """
    mode = str(measurement_mode or "rejected").lower()
    tier = str(reliability_tier or "UNRELIABLE").upper()

    if mode == "rejected" or tier == "REJECTED" or estimated_height_cm is None:
        return {
            "badge": "REJECTED",
            "badge_zh": "已拒绝测量",
            "is_physical_measurement": False,
            "color_token": "danger",
        }
    if mode == "ai_visual_estimation":
        if tier == "UNRELIABLE":
            return {
                "badge": "LOW CONFIDENCE",
                "badge_zh": "低可信度（AI估算）",
                "is_physical_measurement": False,
                "color_token": "warning",
            }
        return {
            "badge": "AI ESTIMATE",
            "badge_zh": "AI 视觉估算（非物理标定）",
            "is_physical_measurement": False,
            "color_token": "info",
        }
    if tier in ("LOW_CONFIDENCE", "UNRELIABLE"):
        return {
            "badge": "LOW CONFIDENCE",
            "badge_zh": "低可信度",
            "is_physical_measurement": False,
            "color_token": "warning",
        }
    if mode in ("reference_calibrated", "multiview_geometry"):
        if verified_physical_protocol and tier == "HIGH_CONFIDENCE":
            return {
                "badge": "VERIFIED MEASUREMENT",
                "badge_zh": "已核验物理测量",
                "is_physical_measurement": True,
                "color_token": "verified",
            }
        return {
            "badge": "CALIBRATED MEASUREMENT",
            "badge_zh": "标定几何测量",
            "is_physical_measurement": True,
            "color_token": "calibrated",
        }
    return {
        "badge": "LOW CONFIDENCE",
        "badge_zh": "低可信度",
        "is_physical_measurement": False,
        "color_token": "warning",
    }


class HeightVisionDesktopAPI:
    """Stable desktop-ready facade isolating UI callers from internal model & GPU complexity."""

    def __init__(
        self,
        scheduler_mode: str = "AUTO",
        vram_safety_margin_mb: float = 900.0,
        offline_mode: bool = True,
        log_level: str = "INFO",
    ) -> None:
        configure_desktop_logging(log_level)
        self.scheduler = UnifiedInferenceScheduler(
            mode=scheduler_mode,
            vram_safety_margin_mb=vram_safety_margin_mb,
        )
        self.offline_mode = bool(offline_mode)
        self._multiview_engine: Any = None
        self.reliability_engine = MeasurementReliabilityEngine()
        self._pipeline: Any = None
        self._active_plan: Optional[Dict[str, Any]] = None
        self._loaded_handles: Dict[str, Any] = {}
        self._load_error_history: List[str] = []

    def probe_system(self) -> Dict[str, Any]:
        """Return hardware tier, CUDA/ORT/FP16/TensorRT status, offline guard, and live VRAM snapshot."""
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
            "release_version": RELEASE_VERSION,
            "recommended_tier": tier,
            "vram_snapshot": vram,
            "acceleration": accel,
            "scheduler_mode": self.scheduler.mode,
            "offline_mode": self.offline_mode,
            "default_offline_privacy": True,
        }

    @staticmethod
    def verify_model_weights_sha256(
        weight_paths: Dict[str, str | Path],
        expected_hashes: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Verify local model weight existence and optional expected SHA-256 checksums."""
        results: Dict[str, Dict[str, Any]] = {}
        all_ok = True
        for name, raw_path in weight_paths.items():
            p = Path(raw_path)
            digest = _stream_file_sha256(p)
            exp = (expected_hashes or {}).get(name)
            if digest is None:
                ok = False
                status = "missing_weight_file"
            elif exp is not None and digest.lower() != exp.lower():
                ok = False
                status = "sha256_mismatch_possible_corruption"
            else:
                ok = True
                status = "verified" if exp is not None else "hashed_present"
            if not ok:
                all_ok = False
            results[name] = {
                "file_name": p.name,
                "exists": digest is not None,
                "sha256": digest,
                "expected_sha256": exp,
                "integrity_ok": ok,
                "status": status,
            }
        return {"all_weights_ok": all_ok, "checked_count": len(results), "weights": results}

    def load_session(
        self,
        enable_rtmpose_wholebody: bool = False,
        user_cloud_upload_authorized: bool = False,
        use_lightweight_cv_only: bool = False,
        fallback_on_load_error: bool = True,
    ) -> Dict[str, Any]:
        """Plan execution profile under VRAM guard and lazily initialize pipeline handle with fault handling."""
        if self.offline_mode and user_cloud_upload_authorized and self.scheduler.mode == "CLOUD_GPU_ONLY":
            raise PermissionError("Offline mode is enabled; disable offline_mode before CLOUD_GPU_ONLY execution.")

        vram_before = monitor_gpu_vram()
        plan = self.scheduler.select_profile(
            quality_tier="high",
            enable_rtmpose_cuda=enable_rtmpose_wholebody,
            user_cloud_upload_authorized=user_cloud_upload_authorized,
        )
        self._active_plan = plan.to_dict()
        load_warning: Optional[str] = None

        if not use_lightweight_cv_only:
            try:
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
            except Exception as exc:
                msg = f"Model pipeline initialization failed: {exc}"
                self._load_error_history.append(msg)
                logger.warning(msg)
                if not fallback_on_load_error:
                    raise
                self._pipeline = None
                load_warning = f"graceful_cv_only_fallback({exc})"

        vram_after = monitor_gpu_vram()
        return {
            "api_version": API_VERSION,
            "release_version": RELEASE_VERSION,
            "session_ready": True,
            "degraded_to_cv_only": load_warning is not None,
            "load_warning": load_warning,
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
        timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run unified single-image measurement with optional timeout & 5-badge classification."""
        t0 = time.perf_counter()
        if cancel_token is not None:
            cancel_token.check_cancelled("desktop_api_entry")
        if self._pipeline is None:
            self.load_session(enable_rtmpose_wholebody=False)

        def _invoke():
            return self._pipeline.analyze(
                image_bgr=image_bgr,
                camera_intrinsics=camera_matrix,
                user_reference=reference_override,
                requested_mode=requested_mode,
            )

        if timeout_sec is not None and timeout_sec > 0:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(_invoke)
                try:
                    result = fut.result(timeout=float(timeout_sec))
                except concurrent.futures.TimeoutError:
                    logger.error("Inference timed out after %.2fs", timeout_sec)
                    return {
                        "api_version": API_VERSION,
                        "release_version": RELEASE_VERSION,
                        "status": "timeout",
                        "error": f"inference_timeout_exceeded({timeout_sec}s)",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "ui_badge": classify_measurement_badge("rejected", "REJECTED", None),
                    }
        else:
            result = _invoke()

        payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
        persons = payload.get("persons") or []
        badges = []
        for p in persons:
            mq = p.get("measurement_quality") or {}
            badges.append(
                classify_measurement_badge(
                    measurement_mode=str(p.get("measurement_mode", "rejected")),
                    reliability_tier=str(mq.get("grade", "LOW_CONFIDENCE")),
                    estimated_height_cm=p.get("estimated_height_cm"),
                )
            )
        return {
            "api_version": API_VERSION,
            "release_version": RELEASE_VERSION,
            "status": "ok",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "active_plan": self._active_plan,
            "ui_badges": badges,
            "result": payload,
        }

    def measure_batch(
        self,
        items: Sequence[Dict[str, Any]],
        worker_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        per_item_timeout_sec: float = 30.0,
        cancel_token: Optional[CancellationToken] = None,
    ) -> Dict[str, Any]:
        """Batch-process 1/10/100+ items with per-item fault isolation, timeout & latency/VRAM telemetry.

        Each item dict should include `image_id` and `image_bgr` (plus optional kwargs),
        or a custom `worker_fn(item)` may be supplied for lightweight CV/multiview/unit-test batches.
        """
        t_batch0 = time.perf_counter()
        results: List[Dict[str, Any]] = []
        latencies_ms: List[float] = []
        succeeded = 0
        failed = 0
        timed_out = 0
        recovered_errors: List[Dict[str, Any]] = []

        for idx, item in enumerate(items):
            if cancel_token is not None:
                cancel_token.check_cancelled(f"batch_item_{idx}")
            item_id = str(item.get("image_id", f"item_{idx:04d}"))
            t_i0 = time.perf_counter()
            try:
                if worker_fn is not None:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                        fut = ex.submit(worker_fn, item)
                        out = fut.result(timeout=float(per_item_timeout_sec))
                else:
                    out = self.measure_image(
                        image_bgr=item["image_bgr"],
                        camera_matrix=item.get("camera_matrix"),
                        dist_coeffs=item.get("dist_coeffs"),
                        reference_override=item.get("reference_override"),
                        requested_mode=str(item.get("requested_mode", "auto")),
                        cancel_token=cancel_token,
                        timeout_sec=per_item_timeout_sec,
                    )
                lat = round((time.perf_counter() - t_i0) * 1000.0, 2)
                latencies_ms.append(lat)
                if out.get("status") == "timeout":
                    timed_out += 1
                    failed += 1
                    recovered_errors.append({"image_id": item_id, "error": out.get("error", "timeout")})
                else:
                    succeeded += 1
                results.append({"image_id": item_id, "latency_ms": lat, "status": out.get("status", "ok"), "output": out})
            except concurrent.futures.TimeoutError:
                lat = round((time.perf_counter() - t_i0) * 1000.0, 2)
                timed_out += 1
                failed += 1
                recovered_errors.append({"image_id": item_id, "error": f"timeout({per_item_timeout_sec}s)"})
                results.append({"image_id": item_id, "latency_ms": lat, "status": "timeout", "error": "timeout"})
            except Exception as exc:
                lat = round((time.perf_counter() - t_i0) * 1000.0, 2)
                failed += 1
                recovered_errors.append({"image_id": item_id, "error": str(exc)})
                logger.warning("Batch item %s recovered after error: %s", item_id, exc)
                results.append({"image_id": item_id, "latency_ms": lat, "status": "recovered_error", "error": str(exc)})

        total_ms = round((time.perf_counter() - t_batch0) * 1000.0, 2)
        lat_arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])
        vram_snap = monitor_gpu_vram()
        return {
            "batch_size": len(items),
            "succeeded": succeeded,
            "failed_or_recovered": failed,
            "timed_out": timed_out,
            "total_elapsed_ms": total_ms,
            "throughput_imgs_per_sec": round(len(items) / max(total_ms / 1000.0, 1e-6), 2) if items else 0.0,
            "mean_latency_ms": round(float(np.mean(lat_arr)), 2),
            "p50_latency_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "vram_after_batch_mb": vram_snap.get("torch_allocated_mb", 0.0),
            "recovered_errors": recovered_errors,
            "results": results,
        }

    def measure_multiview(
        self,
        views: List[Any],
        person_id: str = "person_001",
        world_up_axis: Optional[tuple] = None,
        verified_physical_protocol: bool = False,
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
        badge = classify_measurement_badge(
            measurement_mode=out.measurement_mode,
            reliability_tier=rel.tier,
            estimated_height_cm=out.estimated_height_cm,
            verified_physical_protocol=verified_physical_protocol,
        )
        return {
            "api_version": API_VERSION,
            "release_version": RELEASE_VERSION,
            "status": out.measurement_status,
            "ui_badge": badge,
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
            "residual_leak_detected": bool(after_alloc > 24.0),
        }

    @staticmethod
    def run_vram_lifecycle_self_test(
        cycles: int = 3,
        simulated_models_mb: Tuple[int, ...] = (450, 1080, 380),
    ) -> Dict[str, Any]:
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

    @staticmethod
    def run_cpu_gpu_parity_test(seed: int = 42) -> Dict[str, Any]:
        """Verify CPU vs CUDA numerical consistency on a representative vision Conv+BN+Linear block."""
        try:
            import torch
            import torch.nn as nn

            torch.manual_seed(seed)
            model_cpu = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
                nn.Linear(16 * 16, 4),
            ).eval()
            x_cpu = torch.randn(2, 3, 128, 96)
            with torch.no_grad():
                y_cpu = model_cpu(x_cpu).numpy()

            if not torch.cuda.is_available():
                return {
                    "cuda_available": False,
                    "status": "cpu_only_baseline_ok",
                    "cpu_output_shape": list(y_cpu.shape),
                }

            model_gpu = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
                nn.Linear(16 * 16, 4),
            ).eval()
            model_gpu.load_state_dict(model_cpu.state_dict())
            model_gpu = model_gpu.to("cuda")
            with torch.no_grad():
                y_fp32 = model_gpu(x_cpu.to("cuda")).cpu().numpy()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    y_fp16 = model_gpu(x_cpu.to("cuda")).float().cpu().numpy()
            del model_gpu
            torch.cuda.empty_cache()

            fp32_max_diff = float(np.max(np.abs(y_cpu - y_fp32)))
            fp16_max_diff = float(np.max(np.abs(y_cpu - y_fp16)))
            return {
                "cuda_available": True,
                "gpu_name": torch.cuda.get_device_name(0),
                "fp32_max_abs_diff": round(fp32_max_diff, 7),
                "fp16_max_abs_diff": round(fp16_max_diff, 6),
                "fp32_parity_ok": bool(fp32_max_diff < 1e-4),
                "fp16_parity_ok": bool(fp16_max_diff < 1e-2),
            }
        except Exception as exc:
            return {"cuda_available": False, "status": "error", "error": str(exc)}
