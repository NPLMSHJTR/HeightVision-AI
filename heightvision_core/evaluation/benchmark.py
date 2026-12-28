"""Unified Reproducible Model Benchmark Framework (Phase 02 Section 3).

Strictly measures and separates:
- Model load time (ms) vs warmup vs pure inference time (mean / P50 / P95 ms)
- Peak GPU VRAM (MB) and process CPU RSS memory (MB)
- True active Execution Provider (never labels CPU/Azure ORT EP as CUDA!)
- Model version, weight file SHA-256 hash (when local file exists), dependency versions, and device info.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from heightvision_core.gpu.engine import probe_hardware


def compute_file_sha256(path: Optional[str | Path]) -> Optional[str]:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def get_process_cpu_ram_mb() -> float:
    try:
        import psutil
        return float(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))
    except Exception:
        return 0.0


@dataclass
class BenchmarkRecord:
    task: str
    model_name: str
    backend: str
    reported_device: str
    verified_execution_provider: str
    precision: str = "fp32"
    input_resolution: Optional[List[int]] = None
    model_version: str = ""
    weights_sha256: Optional[str] = None
    load_time_ms: float = 0.0
    warmup_runs: int = 1
    measured_runs: int = 0
    mean_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    peak_vram_mb: float = 0.0
    cpu_ram_before_mb: float = 0.0
    cpu_ram_after_mb: float = 0.0
    cpu_ram_delta_mb: float = 0.0
    accuracy_metrics: Dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class UnifiedModelBenchmark:
    """Runs standardized load/warmup/inference/memory benchmarks with verified execution providers."""

    def __init__(self, warmup_runs: int = 2, precision: str = "fp32") -> None:
        self.warmup_runs = max(1, warmup_runs)
        self.precision = precision
        self.environment = probe_hardware()

    def run_benchmark(
        self,
        task: str,
        model_name: str,
        loader_fn: Callable[[], Any],
        infer_fn: Callable[[Any, Any], Any],
        inputs: List[Any],
        inspect_provider_fn: Optional[Callable[[Any], Dict[str, str]]] = None,
        post_metrics_fn: Optional[Callable[[List[Any]], Dict[str, Any]]] = None,
        weights_path: Optional[str | Path] = None,
        model_version: str = "",
        input_resolution: Optional[List[int]] = None,
    ) -> BenchmarkRecord:
        ram_before = get_process_cpu_ram_mb()
        try:
            t_load0 = time.perf_counter()
            model_obj = loader_fn()
            load_ms = (time.perf_counter() - t_load0) * 1000.0
        except Exception as exc:
            return BenchmarkRecord(
                task=task,
                model_name=model_name,
                backend="unavailable",
                reported_device="none",
                verified_execution_provider="none",
                status="unavailable",
                error=str(exc),
            )

        prov_info = (
            inspect_provider_fn(model_obj)
            if inspect_provider_fn
            else {
                "backend": getattr(model_obj, "backend", type(model_obj).__name__),
                "device": getattr(model_obj, "device", "cpu"),
                "execution_provider": getattr(model_obj, "execution_provider", getattr(model_obj, "device", "cpu")),
            }
        )
        device = prov_info.get("device", "cpu")
        ep = prov_info.get("execution_provider", device)
        backend = prov_info.get("backend", "unknown")

        # Warmup (strictly excluded from measured inference timing)
        if inputs:
            for w_idx in range(self.warmup_runs):
                _ = infer_fn(model_obj, inputs[w_idx % len(inputs)])

        # Reset CUDA peak VRAM before measured inference loop
        is_cuda = (device == "cuda") or ("CUDA" in ep.upper())
        if is_cuda:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        latencies: List[float] = []
        outputs: List[Any] = []
        for item in inputs:
            if is_cuda:
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                except Exception:
                    pass
            t0 = time.perf_counter()
            out = infer_fn(model_obj, item)
            if is_cuda:
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                except Exception:
                    pass
            latencies.append((time.perf_counter() - t0) * 1000.0)
            outputs.append(out)

        peak_vram = 0.0
        if is_cuda:
            try:
                import torch
                if torch.cuda.is_available():
                    peak_vram = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
            except Exception:
                pass

        ram_after = get_process_cpu_ram_mb()
        extra_metrics = post_metrics_fn(outputs) if post_metrics_fn else {}

        return BenchmarkRecord(
            task=task,
            model_name=model_name,
            backend=backend,
            reported_device=device,
            verified_execution_provider=ep,
            precision=self.precision,
            input_resolution=input_resolution,
            model_version=model_version,
            weights_sha256=compute_file_sha256(weights_path),
            load_time_ms=round(load_ms, 2),
            warmup_runs=self.warmup_runs,
            measured_runs=len(latencies),
            mean_latency_ms=round(float(np.mean(latencies)), 2) if latencies else 0.0,
            p50_latency_ms=round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
            p95_latency_ms=round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
            peak_vram_mb=round(peak_vram, 2),
            cpu_ram_before_mb=round(ram_before, 1),
            cpu_ram_after_mb=round(ram_after, 1),
            cpu_ram_delta_mb=round(max(0.0, ram_after - ram_before), 1),
            accuracy_metrics=extra_metrics,
            status="ok",
        )

    def summarize_suite(self, records: List[BenchmarkRecord]) -> Dict[str, Any]:
        return {
            "environment": self.environment,
            "warmup_runs": self.warmup_runs,
            "precision": self.precision,
            "records": [r.to_dict() for r in records],
        }
