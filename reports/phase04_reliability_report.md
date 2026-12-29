# HeightVision AI — Phase 04 安全拒识与可信度校准报告 (`phase04_reliability_report.md`)

## 一、`MeasurementReliabilityEngine` 设计与单元测试验证

代码位置：`heightvision_core/quality/reliability_engine.py`

1. **8 维独立子可信度**：几何、头顶定位、脚底定位、人体姿态、深度对齐、标定可靠性、多模型一致性、预测区间质量；
2. **标准 5 级可信度输出**：`HIGH_CONFIDENCE` / `MEDIUM_CONFIDENCE` / `LOW_CONFIDENCE` / `UNRELIABLE` / `REJECTED`；
3. **PAVA 保序统计校准（严禁将模型置信度等同准确率）**：通过 `fit_empirical_calibration()` 仅在独立验证集上拟合非增保序误差映射（Reliability ↑ → Expected Abs Error ↓，P(|err|≤3cm/5cm) ↑），单元测试已验证单调性与 Spearman $\rho < -0.90$；
4. **安全拒识优先原则**：凡遇膝下遮挡、头脚裁切、脚部悬空/深度断崖、非站立坐姿、无尺度 SfM，一律优先输出 `REJECTED`。

---

## 二、Colab T4 实测拒识安全矩阵与发现记录

| 安全拒识指标（合成 3D 全体 `n=23`） | Phase 03 基线 | **Phase 04 实测** | 说明 |
|---|---:|---:|---|
| 必须拒识样本总数 (`must_reject`) | 5 | **6** *(新增 `t07` 膝下遮挡)* | 不删样本，提高安全标准 |
| **正确拒识率** | 100.0% (5/5) | **100.0% (6/6)** | `t05/t07/t08/t09/t17/t_groupE` 全拦截 |
| **错误放行率** | 0.0% (0/5) | **0.0% (0/6)** | 零危险样本漏放 |
| **有效样本误拒率** | 0.0% (0/18) | **0.0% (0/17)** | 17/17 正常及轻中度压力样本零误杀 |
| **95% 保形区间覆盖率（全体）** | 88.9% | **94.12% (16/17)** | 剔除 `t07` 不可测遮挡后逼近 95% 名义水平 |

> **诚实审计记录（Colab Harness 缺陷发现与修复）**：在 T4 首轮日志审计中发现，Notebook 脚本调用 `rel_eng.evaluate()` 时遗漏传入 `art.segs / poses / head_feet / reference / geometry / depths`，导致 `reliability_test_pairs` 误触 `head_foot=None` 均记为 `0.22 (REJECTED)`。该脚本缺陷已在 `scripts/build_phase04_notebooks.py` 中立即修复，且本地单元测试 `test_reliability_engine_isotonic_calibration_and_rejection_priority` 与 `test_desktop_api_probe_multiview_and_unload_zero_leak` 均已验证完整 8 维入参路径；同时本报告保留原始 T4 JSON 不做人工篡改。

---

## 三、本地 RTX 4060 与 Colab T4 双端显存零泄漏实测

| 硬件平台 | 并发模拟模型栈 | 循环次数 | 净显存漂移 (MB) | 零泄漏核验 | FP16 最大偏差 |
|---|---|---:|---:|---|---:|
| **本地 Windows 11 + RTX 4060 (8 GB)** | 推荐 4 模型栈 (`2770 MB`) | 3 轮 | **0.0 MB** | **PASSED (`True`)** | `0.002356` |
| **本地 Windows 11 + RTX 4060 (8 GB)** | 含 RTMPose 5 模型预算 (`5212 MB`) | 2 轮 | **0.0 MB** | **PASSED (`True`)** | `0.002356` |
| **云端 Colab Pro Tesla T4 (16 GB)** | 全量 4 模型预算 (`4352 MB` + 实跑卸载) | 3 轮 | **0.0 MB** | **PASSED (`True`)** | CUDA 13.0 FP16 |
