"""Phase 05 Scientific Five-Domain Evaluation System, Selective Risk-Coverage & Full Provenance Auditor.

Implements Section 8 (P6) requirements:
- Strictly isolates all 5 mandatory evaluation domains (NEVER computes a mixed cross-domain MAE!):
  1. `Domain_1_Synthetic_3D`
  2. `Domain_2_Real_World_Mode_A` (explicitly reports `WAITING_FOR_REAL_DATA` when n=0!)
  3. `Domain_3_Real_World_Mode_B`
  4. `Domain_4_Multi_View_Mode_C`
  5. `Domain_5_Occlusion_and_Difficult_Poses`
- Reports all 12 core metrics per domain: total_samples, measured_count, rejected_count, success_rate,
  rejection_rate, mae_cm, rmse_cm, median_ae_cm, p90_error_cm, p95_error_cm, mean_bias_cm,
  interval_95_coverage_rate, mean_interval_width_cm.
- Adds Selective Risk-Coverage Curve (AURC + coverage points 20/40/60/80/100%), per-difficulty breakdown,
  deterministic Bootstrap 95% confidence intervals, dataset version, Git commit, model weight SHA-256
  registry, runtime environment capture, and raw CSV/JSON audit preservation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from heightvision_core.evaluation.evaluator import EvaluationSample, HeightEvaluationEngine


FIVE_DOMAIN_KEYS: Tuple[str, ...] = (
    "Domain_1_Synthetic_3D",
    "Domain_2_Real_World_Mode_A",
    "Domain_3_Real_World_Mode_B",
    "Domain_4_Multi_View_Mode_C",
    "Domain_5_Occlusion_and_Difficult_Poses",
)


def compute_file_sha256(file_path: str | Path) -> Optional[str]:
    """Stream-compute SHA-256 hex digest for model weights or dataset bundles."""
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


def collect_runtime_provenance(
    repo_root: Optional[str | Path] = None,
    dataset_version: str = "hv_eval_v0.5.0",
    weight_paths: Optional[Dict[str, str | Path]] = None,
) -> Dict[str, Any]:
    """Capture reproducible runtime metadata: git commit, dataset version, weight SHA-256, and environment."""
    git_commit = "unknown"
    git_branch = "unknown"
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        git_branch = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass

    env_info: Dict[str, Any] = {
        "os": platform.system(),
        "os_release": platform.release(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pytorch_version": None,
        "cuda_available": False,
        "gpu_name": None,
        "opencv_version": None,
        "onnxruntime_version": None,
        "onnxruntime_providers": [],
    }
    try:
        import cv2
        env_info["opencv_version"] = cv2.__version__
    except Exception:
        pass
    try:
        import torch
        env_info["pytorch_version"] = torch.__version__
        env_info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            env_info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import onnxruntime as ort
        env_info["onnxruntime_version"] = ort.__version__
        env_info["onnxruntime_providers"] = list(ort.get_available_providers())
    except Exception:
        pass

    weights_sha: Dict[str, Optional[str]] = {}
    for name, wp in (weight_paths or {}).items():
        weights_sha[name] = compute_file_sha256(wp)

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "git_commit": git_commit,
        "git_branch": git_branch,
        "model_weights_sha256": weights_sha,
        "runtime_environment": env_info,
    }


def compute_selective_risk_curve(
    samples: Sequence[EvaluationSample],
    coverage_grid: Tuple[float, ...] = (0.20, 0.40, 0.60, 0.80, 1.00),
) -> Dict[str, Any]:
    """Compute Selective Risk-Coverage Curve (MAE & RMSE vs coverage sorted by descending confidence) + AURC."""
    measured = [
        s for s in samples
        if s.actual_height_cm is not None
        and s.predicted_height_cm is not None
        and s.measurement_mode != "rejected"
    ]
    n = len(measured)
    if n == 0:
        return {"measured_n": 0, "aurc_mae_cm": None, "points": []}

    # Sort descending by confidence (fallback 0.5 when absent)
    ranked = sorted(
        measured,
        key=lambda s: float(s.confidence_score) if s.confidence_score is not None else 0.5,
        reverse=True,
    )
    abs_errs = np.array([abs(float(s.predicted_height_cm) - float(s.actual_height_cm)) for s in ranked], dtype=np.float64)
    sq_errs = abs_errs ** 2

    # Exact discrete AURC = (1/n) * sum_{k=1..n} risk(k/n)
    cum_mae = np.cumsum(abs_errs) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(cum_mae))

    points: List[Dict[str, Any]] = []
    for cov in coverage_grid:
        k = max(1, min(n, int(math.ceil(cov * n))))
        min_conf = ranked[k - 1].confidence_score
        points.append({
            "target_coverage": round(float(cov), 2),
            "actual_coverage": round(k / n, 4),
            "samples_retained": int(k),
            "confidence_threshold": round(float(min_conf), 4) if min_conf is not None else None,
            "selective_mae_cm": round(float(np.mean(abs_errs[:k])), 3),
            "selective_rmse_cm": round(float(math.sqrt(float(np.mean(sq_errs[:k])))), 3),
        })

    return {
        "measured_n": n,
        "aurc_mae_cm": round(aurc, 3),
        "full_coverage_mae_cm": round(float(np.mean(abs_errs)), 3),
        "risk_reduction_at_60pct_cm": (
            round(float(np.mean(abs_errs)) - points[2]["selective_mae_cm"], 3) if len(points) >= 3 else 0.0
        ),
        "points": points,
    }


def _bootstrap_domain_ci95(
    signed_errs: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    n = len(signed_errs)
    if n < 3:
        return {"n": n, "sufficient_for_ci": False, "mae_ci95_cm": None, "rmse_ci95_cm": None, "bias_ci95_cm": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = signed_errs[idx]
    b_mae = np.mean(np.abs(bs), axis=1)
    b_rmse = np.sqrt(np.mean(bs ** 2, axis=1))
    b_bias = np.mean(bs, axis=1)
    return {
        "n": n,
        "n_bootstrap": n_boot,
        "sufficient_for_ci": True,
        "mae_ci95_cm": [round(float(np.percentile(b_mae, 2.5)), 3), round(float(np.percentile(b_mae, 97.5)), 3)],
        "rmse_ci95_cm": [round(float(np.percentile(b_rmse, 2.5)), 3), round(float(np.percentile(b_rmse, 97.5)), 3)],
        "bias_ci95_cm": [round(float(np.percentile(b_bias, 2.5)), 3), round(float(np.percentile(b_bias, 97.5)), 3)],
    }


class Phase05ScientificEvaluator:
    """Five-domain strictly isolated scientific evaluation engine (ZERO cross-domain MAE mixing!)."""

    def evaluate_single_domain(
        self,
        domain_name: str,
        samples: Sequence[EvaluationSample],
    ) -> Dict[str, Any]:
        """Compute all 12 core metrics + selective risk curve + difficulty breakdown + Bootstrap CI for ONE domain."""
        sample_list = list(samples)
        if not sample_list:
            return {
                "domain": domain_name,
                "status": "WAITING_FOR_REAL_DATA" if "Real_World_Mode_A" in domain_name else "EMPTY",
                "total_samples": 0,
                "measured_count": 0,
                "rejected_count": 0,
                "success_rate": None,
                "rejection_rate": None,
                "mae_cm": None,
                "rmse_cm": None,
                "median_ae_cm": None,
                "p90_error_cm": None,
                "p95_error_cm": None,
                "mean_bias_cm": None,
                "interval_95_coverage_rate": None,
                "mean_interval_width_cm": None,
                "rejection_reasons": {},
                "bootstrap_ci95": {"n": 0, "sufficient_for_ci": False, "mae_ci95_cm": None, "rmse_ci95_cm": None, "bias_ci95_cm": None},
                "selective_risk_curve": {"measured_n": 0, "aurc_mae_cm": None, "points": []},
                "by_difficult_scenario": {},
                "integrity_audit": HeightEvaluationEngine.audit_sample_integrity(sample_list),
            }

        reg = HeightEvaluationEngine._compute_regression_stats(sample_list)
        measured = [
            s for s in sample_list
            if s.actual_height_cm is not None
            and s.predicted_height_cm is not None
            and s.measurement_mode != "rejected"
        ]
        signed_errs = np.array(
            [float(s.predicted_height_cm) - float(s.actual_height_cm) for s in measured],
            dtype=np.float64,
        )

        # Stratified difficulty breakdown (never drops high-error or rejected samples!)
        cond_groups: Dict[str, List[EvaluationSample]] = {}
        for s in sample_list:
            cond_groups.setdefault(str(s.measurement_condition or "unspecified"), []).append(s)
        by_scenario = {
            cond: HeightEvaluationEngine._compute_regression_stats(rows)
            for cond, rows in sorted(cond_groups.items())
        }

        return {
            "domain": domain_name,
            "status": "EVALUATED",
            "total_samples": int(reg["total_labeled_samples"]),
            "measured_count": int(reg["measured_count"]),
            "rejected_count": int(reg["rejected_with_gt_count"]),
            "success_rate": reg["success_measurement_rate"],
            "rejection_rate": reg["rejection_rate"],
            "mae_cm": reg["mae_cm"],
            "rmse_cm": reg["rmse_cm"],
            "median_ae_cm": reg["median_ae_cm"],
            "p90_error_cm": reg["p90_error_cm"],
            "p95_error_cm": reg["p95_error_cm"],
            "mean_bias_cm": reg["mean_signed_bias_cm"],
            "interval_95_coverage_rate": reg["interval_coverage_rate"],
            "mean_interval_width_cm": reg["mean_interval_width_cm"],
            "median_interval_width_cm": reg["median_interval_width_cm"],
            "rejection_reasons": reg["rejection_reasons"],
            "bootstrap_ci95": _bootstrap_domain_ci95(signed_errs),
            "selective_risk_curve": compute_selective_risk_curve(sample_list),
            "by_difficult_scenario": by_scenario,
            "integrity_audit": HeightEvaluationEngine.audit_sample_integrity(sample_list),
        }

    def evaluate_five_domains(
        self,
        domain_samples: Dict[str, Sequence[EvaluationSample]],
        dataset_version: str = "hv_eval_v0.5.0",
        weight_paths: Optional[Dict[str, str | Path]] = None,
        repo_root: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Evaluate all 5 mandatory domains independently — strictly forbids any pooled cross-domain MAE."""
        domains_report: Dict[str, Any] = {}
        for key in FIVE_DOMAIN_KEYS:
            domains_report[key] = self.evaluate_single_domain(key, domain_samples.get(key, []))

        return {
            "evaluation_protocol": "Phase05_Five_Domain_Isolated_v1",
            "cross_domain_mae_pooled": False,
            "cross_domain_policy": (
                "五大评测域严格独立统计，严禁混合计算跨域总 MAE/RMSE；"
                "严禁删除高误差样本或隐藏拒识率；Domain 2 在采集真实身高尺真值前保持 n=0 (WAITING_FOR_REAL_DATA)。"
            ),
            "provenance": collect_runtime_provenance(
                repo_root=repo_root,
                dataset_version=dataset_version,
                weight_paths=weight_paths,
            ),
            "domains": domains_report,
        }

    def export_five_domain_audit(
        self,
        domain_samples: Dict[str, Sequence[EvaluationSample]],
        output_dir: str | Path,
        dataset_version: str = "hv_eval_v0.5.0",
        weight_paths: Optional[Dict[str, str | Path]] = None,
        repo_root: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Export summary JSON plus raw per-domain CSV/JSON records for full audit reproducibility."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        report = self.evaluate_five_domains(
            domain_samples=domain_samples,
            dataset_version=dataset_version,
            weight_paths=weight_paths,
            repo_root=repo_root,
        )
        summary_path = out / "phase05_five_domain_summary.json"
        summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        exported_files: Dict[str, str] = {"summary_json": summary_path.name}
        for key in FIVE_DOMAIN_KEYS:
            rows = [s.to_flat_dict() for s in domain_samples.get(key, [])]
            slug = key.lower()
            csv_p = out / f"{slug}_raw.csv"
            json_p = out / f"{slug}_raw.json"
            json_p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            if rows:
                with csv_p.open("w", newline="", encoding="utf-8-sig") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
            else:
                csv_p.write_text("", encoding="utf-8")
            exported_files[f"{slug}_csv"] = csv_p.name
            exported_files[f"{slug}_json"] = json_p.name

        return {"report": report, "exported_files": exported_files}
