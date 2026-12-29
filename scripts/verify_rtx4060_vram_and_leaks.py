"""Phase 04 Local Windows 11 + RTX 4060 Simultaneous Multi-Model VRAM & Leak Verification."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from heightvision_core.api import HeightVisionDesktopAPI  # noqa: E402
from heightvision_core.gpu.scheduler import monitor_gpu_vram, probe_acceleration_capabilities  # noqa: E402


def main() -> None:
    api = HeightVisionDesktopAPI(scheduler_mode="AUTO")
    sys_probe = api.probe_system()
    vram_start = monitor_gpu_vram()
    accel = probe_acceleration_capabilities()

    # Test 1: Multi-model concurrent VRAM footprint (ViTPose 450MB + SAM2 1080MB + Depth 380MB + YOLO/RTDETR 860MB)
    # repeated across 3 load/unload cycles to verify zero VRAM leak on RTX 4060 8 GB!
    leak_test_recommended = HeightVisionDesktopAPI.run_vram_lifecycle_self_test(
        cycles=3,
        simulated_models_mb=(450, 1080, 380, 860),
    )

    # Test 2: Full-stack + RTMPose CUDA EP budget simulation (adding +2442 MB -> 5212 MB total)
    leak_test_with_rtmpose = HeightVisionDesktopAPI.run_vram_lifecycle_self_test(
        cycles=2,
        simulated_models_mb=(450, 1080, 380, 860, 2442),
    )

    # Test 3: FP32 vs FP16 numerical parity on live GPU
    fp16_parity = {"tested": False}
    try:
        import torch
        if torch.cuda.is_available():
            x = torch.randn((1, 3, 256, 256), device="cuda", dtype=torch.float32)
            conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1).cuda().eval()
            with torch.no_grad():
                y32 = conv(x)
                y16 = conv.half()(x.half()).float()
                max_diff = float((y32 - y16).abs().max().item())
            del x, conv, y32, y16
            torch.cuda.empty_cache()
            fp16_parity = {
                "tested": True,
                "pytorch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "fp16_max_diff": round(max_diff, 6),
            }
    except Exception as exc:
        fp16_parity = {"tested": False, "error": str(exc)}

    sess = api.load_session(enable_rtmpose_wholebody=False, use_lightweight_cv_only=True)
    unload = api.unload_session()
    vram_end = monitor_gpu_vram()

    report = {
        "phase": "04",
        "verification_type": "windows_rtx4060_simultaneous_vram_and_leak_audit",
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "system_probe": sys_probe,
        "acceleration": accel,
        "vram_start": vram_start,
        "vram_end": vram_end,
        "fp16_parity": fp16_parity,
        "concurrent_recommended_stack_leak_test": leak_test_recommended,
        "concurrent_with_rtmpose_budget_leak_test": leak_test_with_rtmpose,
        "desktop_api_session": sess,
        "desktop_api_unload": unload,
    }
    out_path = ROOT / "reports" / "phase04_local_rtx4060_verify.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "saved": out_path.name,
        "tier": sys_probe["recommended_tier"],
        "gpu": vram_start.get("gpu_name"),
        "free_mb": vram_start.get("free_mb"),
        "recommended_zero_leak": leak_test_recommended.get("zero_leak_verified"),
        "rtmpose_budget_zero_leak": leak_test_with_rtmpose.get("zero_leak_verified"),
        "fp16_max_diff": fp16_parity.get("fp16_max_diff"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
