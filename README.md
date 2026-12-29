<div align="center">

# HeightVision AI — 专业级 AI 视觉人体身高测量引擎

**简体中文** | [English](README_EN.md)

[![Status](https://img.shields.io/badge/Status-Experimental_%E5%AE%9E%E9%AA%8C%E4%B8%AD%C2%B7%E5%BE%85%E6%9B%B4%E6%96%B0-orange)](PHASE05_FINAL_REPORT.md#11-未解决问题诚实披露)
[![Version](https://img.shields.io/badge/Tag-v0.5.0--experimental-yellow)](https://github.com/NPLMSHJTR/HeightVision-AI/releases/tag/v0.5.0-experimental)
[![Tests](https://img.shields.io/badge/Unit_Tests-75%2F75_Passed-brightgreen)](heightvision_core/tests/)
[![Python](https://img.shields.io/badge/Python-3.11_%7C_3.12-blue)](.github/workflows/ci.yml)
[![Compute](https://img.shields.io/badge/Compute-RTX_4060_441fps_%7C_Colab_T4_CUDA_12.65x_%7C_CPU-blueviolet)](docs/WINDOWS_DEPLOYMENT.md)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

</div>

> [!WARNING]
> **实验预发布声明（`v0.5.0-experimental` — 实验中·待更新，非 Production Ready）**  
> 本项目已完成 **Phase 05：真实世界验证基础设施、18 点双人边界标注与仲裁体系、五域科学评测与 Apple Aurora White 桌面实验室升级**，严格遵守科学诚信披露以下现状：
> 1. **Domain 2（真实摄影 Mode A 实拍标定域）保持 `n = 0 (WAITING FOR REAL DATA)`**：30–50 人真实身高尺实拍是现场采集目标而非代码自动生成成果；已完整交付 P0 采集质控套件与 Schema，**绝不将合成 3D 成绩冒充实拍 Mode A 准确率，也不在获得独立实测集前提前承诺真实摄影 MAE 达到 2 cm**；
> 2. **双人实拍人工像素边界集保持 `WAITING FOR HUMAN ANNOTATION`**：已优先交付 18 点边界双人盲标、第三方仲裁与 6× 放大镜离线工作台（分离解剖头顶 vs 发顶、鞋底/接地点 vs 脚踝），待真实图像标注完成后驱动头顶/脚底 P95 ≤ 10 px 优化；
> 3. **真实摄影 Mode B（无参照物 AI 估算）**：`UniqueData` 21 真人（19 有效 / 2 裁切拒识）5 折 `person_id` 隔离 OOF MAE 为 **`6.866 cm`**（95% Bootstrap CI **`[4.215, 10.019] cm`**，Split-Conformal ECE **`0.0268`**），界面强制标记 **`AI ESTIMATE`**，绝不包装为物理测量。

---

## 一、📊 Phase 05 五域隔离实测与硬件可视化直览（无需依赖 PDF 在线渲染）

![Phase 05 Five-Domain & Selective Risk Curve](reports/phase05_charts/phase05_five_domain_and_risk_curve.png)

![Phase 05 Mode B Calibration & RTX 4060 Batch Performance](reports/phase05_charts/phase05_calibration_and_rtx4060_batch.png)

> 严格执行 **`cross_domain_mae_pooled = false`**（绝不混合计算跨域总 MAE），本地与 Colab Tesla T4 数值 100% 复算一致。详见 **[PHASE05_FINAL_REPORT.md](PHASE05_FINAL_REPORT.md)** 与 [2 页高清 PDF](reports/phase05_full_evaluation_report.pdf)（若 GitHub 网页提示 PDF 渲染超时，请直接点击页面右上角 **Download / Raw** 或浏览上方 PNG 图表）。

| 独立评测域 | 状态 | 样本数 | 成功/拒识 | MAE (cm) | 95% Bootstrap CI | RMSE (cm) | 95% 覆盖率 | AURC (cm) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **Domain 1: Synthetic 3D** | `EVALUATED` | 23 | 17 / 6 | **2.218** | `[1.357, 3.269]` | **3.073** | **94.12%** | **2.238** |
| **Domain 2: Real-World Mode A** | **`WAITING_FOR_REAL_DATA`** | **0** | 0 / 0 | N/A | N/A | N/A | N/A | N/A |
| **Domain 3: Real-World Mode B** *(UniqueData 5折隔离)* | `EVALUATED` *(AI Estimate)* | 21 | 19 / 2 | **6.866** | `[4.215, 10.019]` | **9.284** | **94.74%** | **7.419** |
| **Domain 4: Multi-View Mode C** *(Phase 05 Live)* | `EVALUATED` | 10 | 6 / 4 | **0.092** | `[0.013, 0.198]` | **0.148** | **100.0%** | **0.033** |
| **Domain 5: Occlusion & Difficult Poses** | `EVALUATED` | 6 | 1 / 5 | **0.920** | N/A (`n=1`) | **0.920** | **100.0%** | **0.920** |

---

## 二、🎮 硬件与运行配置标准（类 PC 游戏配置表）

| 配置档位 | 🟢 最低配置（CPU 轻量体验 / 审计测试） | 🔵 推荐配置（本地离线 GPU — **RTX 4060 实测**） | 🟣 发烧 / 科研全模型融合配置（**Colab T4 实测**） |
|---|---|---|---|
| **适用目标** | 跑通全部 **75 项测试**、18 点离线标注台、10 页面实验室 UI 与几何/BA 引擎 | 本地 **100% 离线**批处理（1/10/100 张）与桌面 API，5 轮并发 **0.0 MB 显存泄漏** | 全栈视觉模型 + **RTMPose WholeBody-133 CUDA EP (`12.65×` 提速)** 五域验证 |
| **处理器 (CPU)** | 4 核及以上（i5 / Ryzen 5 / Apple M1+） | 6 核及以上（i5-12400 / Ryzen 5 5600+） | 8 核及以上 / 云端 vCPU |
| **内存 (RAM)** | **8 GB** | **16 GB** | **32 GB**（云端 ≥ 12 GB RAM） |
| **显卡 (GPU)** | 无需独显（CPU Fallback / Apple MPS） | **NVIDIA RTX 3060 / RTX 4060 (≥ 8 GB VRAM)** | **RTX 4080 / 4090 (16–24 GB)** 或 **Tesla T4 / L4** |
| **Phase 05 实测记录** | Windows / Linux / macOS 纯 CPU（75 测试 `7.03s`） | **RTX 4060 8GB**：Batch 100 **`2.26 ms/img` (`441.4 img/s`)**，FP32/FP16 误差 `1e-7 / 6.2e-5`，5 轮显存漂移 **`0.0 MB`** | **Colab T4 16GB**：ORT `1.32.0` CUDA EP 实测 RTMPose **`69.0 ms` (`12.65×`)**，75 测试 `14.03s`，5 轮显存漂移 **`0.0 MB`** |
| **软件环境** | Python 3.11 / 3.12 + NumPy / OpenCV | Windows 10/11 或 Linux + CUDA 12.x + PyTorch CUDA | CUDA 12.x/13.0 + PyTorch CUDA + `onnxruntime-gpu` |

### ☁️ 电脑配置不够 / 没有独显 / 不想占硬盘？一键免费云端 GPU

1. **Google Colab（首选，零本地空间占用）**：免费版自带 **Tesla T4 (16 GB)**。直接打开 [`notebooks/phase05/01_phase05_full_validation.ipynb`](notebooks/phase05/01_phase05_full_validation.ipynb) 选择 T4 GPU 并按 `Ctrl+F9` 即可复现全部 75 测试、RTMPose CUDA EP `12.65×` 提速与五域评测；
2. **Kaggle Notebooks（免费备选）**：每周约 30 小时免费 **Tesla T4 × 2 / P100 GPU**。

> [!NOTE]
> **🔒 隐私与 Colab 账号隔离说明**：点击仓库内公开 Colab 链接时，Google 会为每位访客在其**自己的 Google 账号下启动完全独立的临时虚拟机**，绝不会访问仓库作者或其他人的 Google 账号、Drive 或本地文件。本项目的采集工具、18 点标注器与 10 页面桌面实验室 UI 默认 **100% 本地离线运行**，严禁私照未经授权上传或入库 Git。

---

## 三、🗺️ 分阶段研发历程导航（Phase 01 → Phase 05）

完整编年史见 **[docs/PHASE_ROADMAP.md](docs/PHASE_ROADMAP.md)**：

| 阶段 | 版本标签 | 核心里程碑与排障突破 | 报告与复现入口 |
|---|---|---|---|
| **Phase 01–02.2** | `phase01` → `v0.2.2-experimental` | 15 模块基线 → 抓出 3 大几何/选样 Bug → 三向深度交叉验证（100% 拦 `t17`）→ 首建实拍隔离域 | [Phase 02.2 PDF](reports/phase02_2_cloud_run/phase02_2_final_evaluation_report.pdf) |
| **Phase 03** | `v0.3.0-experimental` | RTMPose WholeBody-133 CUDA 正式融合、`RealWorldGeometryEngine`、BodyM 现场审计与 Mode B 重构（3D MAE `2.531 cm`） | [Phase 03 PDF](reports/phase03_full_evaluation_report.pdf) |
| **Phase 04** | `v0.4.0-experimental` | 18 字段 Schema、本地 HTML5 标注台、`t07` 膝下遮挡 100% 拦截、Mode C 纯 NumPy BA、8 维 PAVA 可信度与 RTX4060/T4 零泄漏 | [Phase 04 PDF](reports/phase04_full_evaluation_report.pdf) |
| **Phase 05** *(当前)* | **`v0.5.0-experimental`** | **P0 匿名受试者/身高尺重复性 QC/防模型反填/撤销删除/SHA-256 采集体系；P1 18 点边界双人盲标/第三方仲裁/6× 放大镜标注台；P2 7 字段单点证据契约与 OI-04B 修复；P3–P5 4 类参照物、Mode B 校准曲线 ECE (`0.0268`) & Bootstrap CI、Mode C `mv08` 双目共极线盲区与动态姿态 100% 拦截；P6 五域 AURC 科学评测器；P7/P8 5 级严格徽章、1/10/100 批处理（`441 img/s`）与 Apple Aurora White 10 页面桌面实验室；Colab T4 ORT CUDA EP `12.65×` 实证与 75/75 测试全绿** | **[PHASE05_FINAL_REPORT.md](PHASE05_FINAL_REPORT.md)** · **[Phase 05 PDF](reports/phase05_full_evaluation_report.pdf)** · **[Phase 05 Colab](notebooks/phase05/01_phase05_full_validation.ipynb)** · **[离线桌面实验室 UI](docs/desktop_lab/heightvision_desktop_lab.html)** |

---

## 四、🚀 快速开始与离线实验室入口

```bash
# 1. 克隆并运行全部 75 项自动化测试（任意电脑 CPU 约 7 秒完成）
git clone https://github.com/NPLMSHJTR/HeightVision-AI.git
cd HeightVision-AI
pip install -r requirements.txt
python -B -m pytest -v -p no:cacheprovider heightvision_core/tests/

# 2. 直接在浏览器打开本地离线 10 页面 Apple Aurora White 实验室 / 18 点 6× 放大镜标注器
#    docs/desktop_lab/heightvision_desktop_lab.html
#    docs/desktop_lab/heightvision_annotator_v05.html

# 3. 本地 NVIDIA GPU 执行 1/10/100 批处理、CPU/GPU 一致性与 5 轮显存零泄漏实测
python scripts/verify_phase05_local_rtx4060.py

# 4. 重新生成五域严格隔离评测包、高清 PNG 图表与 2 页 PDF 报告
python scripts/generate_phase05_deliverables.py
```

- **Windows 部署与 RTX 调优**：[docs/WINDOWS_DEPLOYMENT.md](docs/WINDOWS_DEPLOYMENT.md)
- **macOS (Apple Silicon MPS / Intel) 指南**：[docs/MACOS_COMPATIBILITY.md](docs/MACOS_COMPATIBILITY.md)
- **Phase 05 最终综合报告（全 12 节）**：[PHASE05_FINAL_REPORT.md](PHASE05_FINAL_REPORT.md)
