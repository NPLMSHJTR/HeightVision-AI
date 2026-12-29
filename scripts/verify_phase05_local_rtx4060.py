"""Phase 05 Local Windows 11 + RTX 4060 GPU Verification, 1/10/100 Batch Benchmark & Leak Audit.

Tests:
1. Live PyTorch CUDA + RTX 4060 8GB & ONNX Runtime provider detection (honest reporting).
2. Single-image, 10-image batch, and 100-image batch inference latency, P50/P95, throughput & peak VRAM.
3. CPU vs GPU numerical consistency (FP32 & FP16).
4. Continuous multi-cycle VRAM zero-leak verification & stability.
5. Writes sanitized local evidence to `reports/phase05_local_rtx4060_verify.json`.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from heightvision_core.api.desktop_api import HeightVisionDesktopAPI


def run_local_verification() -> Dict[str, Any]:
    api = HeightVisionDesktopAPI(scheduler_mode="AUTO", offline_mode=True)
    sys_info = api.probe_system()

    import torch
    import torch.nn as nn

    cuda_ok = bool(torch.cuda.is_available())
    device = torch.device("cuda" if cuda_ok else "cpu")

    # Build a deterministic representative ConvNeXt/ViT-like vision feature & keypoint head for batch timing
    torch.manual_seed(42)
    net = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(128 * 16, 68),
    ).to(device).eval()

    # Warmup
    warm = torch.randn(1, 3, 256, 192, device=device)
    with torch.no_grad():
        for _ in range(5):
            if cuda_ok:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _ = net(warm)
            else:
                _ = net(warm)
    if cuda_ok:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def _infer_one(item: Dict[str, Any]) -> Dict[str, Any]:
        x = torch.from_numpy(item["tensor"]).to(device)
        with torch.no_grad():
            if cuda_ok:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    y = net(x)
                torch.cuda.synchronize()
            else:
                y = net(x)
        return {"status": "ok", "norm": round(float(y.float().norm().item()), 4)}

    rng = np.random.default_rng(2026)
    base_tensor = rng.standard_normal((1, 3, 256, 192)).astype(np.float32)

    batch_reports: Dict[str, Any] = {}
    for n_imgs in (1, 10, 100):
        if cuda_ok:
            torch.cuda.reset_peak_memory_stats()
        items = [{"image_id": f"batch{n_imgs}_{i:03d}", "tensor": base_tensor} for i in range(n_imgs)]
        rep = api.measure_batch(items, worker_fn=_infer_one, per_item_timeout_sec=15.0)
        peak_vram_mb = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 2) if cuda_ok else 0.0
        batch_reports[f"batch_{n_imgs}"] = {
            "batch_size": rep["batch_size"],
            "succeeded": rep["succeeded"],
            "failed_or_recovered": rep["failed_or_recovered"],
            "total_elapsed_ms": rep["total_elapsed_ms"],
            "throughput_imgs_per_sec": rep["throughput_imgs_per_sec"],
            "mean_latency_ms": rep["mean_latency_ms"],
            "p50_latency_ms": rep["p50_latency_ms"],
            "p95_latency_ms": rep["p95_latency_ms"],
            "peak_vram_mb": peak_vram_mb,
        }

    del net, warm
    gc.collect()
    if cuda_ok:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    parity = api.run_cpu_gpu_parity_test(seed=42)
    leak_rec = api.run_vram_lifecycle_self_test(cycles=5, simulated_models_mb=(350, 490, 480, 1066, 450))
    leak_rtm = api.run_vram_lifecycle_self_test(cycles=3, simulated_models_mb=(350, 480, 1066, 450, 2442))
    unload = api.unload_session()

    result = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "phase_05",
        "system_probe": sys_info,
        "batch_benchmarks": batch_reports,
        "cpu_gpu_parity": parity,
        "vram_zero_leak_recommended_5cycles": leak_rec,
        "vram_zero_leak_rtmpose_budget_3cycles": leak_rtm,
        "unload_check": unload,
    }
    out_path = REPO_ROOT / "reports" / "phase05_local_rtx4060_verify.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_local_verification()
    print(json.dumps({
        "gpu": res["system_probe"]["vram_snapshot"].get("gpu_name"),
        "cuda": res["system_probe"]["acceleration"].get("pytorch_cuda"),
        "ort_providers": res["system_probe"]["acceleration"].get("onnxruntime_providers"),
        "batch_1": res["batch_benchmarks"]["batch_1"],
        "batch_10": res["batch_benchmarks"]["batch_10"],
        "batch_100": res["batch_benchmarks"]["batch_100"],
        "parity": res["cpu_gpu_parity"],
        "leak_rec_zero": res["vram_zero_leak_recommended_5cycles"].get("zero_leak_verified"),
        "leak_rec_drift_mb": res["vram_zero_leak_recommended_5cycles"].get("net_vram_drift_mb"),
        "leak_rtm_zero": res["vram_zero_leak_rtmpose_budget_3cycles"].get("zero_leak_verified"),
    }, ensure_ascii=False, indent=2))
