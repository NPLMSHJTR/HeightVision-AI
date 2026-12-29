# HeightVision AI — Phase 05 技术实施计划

- **目标阶段**：Phase 05 — Real-World Validation & Precision Calibration
- **开发分支**：`phase05-real-world-validation`
- **发布目标**：`v0.5.0-experimental`（保持实验状态，未获得充分真实 Mode A 数据前严禁宣称 Production Ready）

## 分阶段执行矩阵

| 阶段 | 优先级 | 涉及核心文件 | 关键交付与验证标准 |
|---|---|---|---|
| **Stage 2** | **P0** | `data/ground_truth_schema.json`<br>`heightvision_core/dataset/ground_truth_capture.py`<br>`heightvision_core/dataset/__init__.py` | 匿名受试者注册（禁止 PII）、身高尺校准与重复测量偏差质控（禁止模型反填）、多照片/多相机/多测量数据仓、图像与重复校验、知情同意导出/撤销/删除、全集 SHA-256 完整性清单。 |
| **Stage 3** | **P1** | `heightvision_core/annotation/annotation_tool.py`<br>`heightvision_core/annotation/__init__.py` | 扩展 17 点位关键边界协议（解剖头顶 vs 可见头发最高点 vs 遮挡；双耳/足跟/脚尖/脚踝/膝/髋/鞋底边界/地面接触点）；双人 IAA（欧氏距离、平均偏差、P50/P90/P95、自动分歧标记）、第三方仲裁与防算法覆盖共识 GT；升级离线高精度实验室标注器（局部放大镜、实时像素坐标、撤销/重做、自动保存、导入导出、冲突高亮）。 |
| **Stage 4** | **P2** | `heightvision_core/head_foot/head_engine.py`<br>`heightvision_core/head_foot/foot_engine.py`<br>`heightvision_core/head_foot/localizer.py`<br>`heightvision_core/schemas.py` | 统一单点结构化定位契约（坐标、置信度、误差估计 px、证据来源、遮挡状态、异常标记、`allow_height_calculation`）；修复 OI-04B 厚底鞋偏保守判定；加入运动模糊/清晰度与低分辨率评估、地面阴影剔除、解剖头顶 vs 头发外轮廓分离、鞋底边缘 vs 地面接触点 vs 脚踝分离与鞋底厚度不可冒充解剖身高警示。 |
| **Stage 5** | **P3/P4/P5** | `heightvision_core/geometry/real_world_geometry.py`<br>`heightvision_core/measurement/mode_b_estimator.py`<br>`heightvision_core/geometry/multiview_engine.py` | Mode A：4 类参照物显式分类 + 11 字段完整输出契约 + 真实数据 `n=0 / WAITING FOR REAL DATA` 严格守护；Mode B：距离/焦距/身高/姿态/鞋型全维度分解 + 自适应 Conformal + 可靠性校准曲线（ECE）+ 小样本 Bootstrap CI；Mode C：针对 `mv08` 的双目共极线盲区检测、跨视角动态姿态检查、每视角质量评分与重投影分布。 |
| **Stage 6** | **P6/P7** | `heightvision_core/evaluation/phase05_evaluator.py`<br>`heightvision_core/api/desktop_api.py`<br>`heightvision_core/visualization/desktop_lab_ui.py` | 五域严格隔离评测器（12 项核心指标 + 选择性风险覆盖曲线 AURC + Bootstrap CI + Commit/数据集版本/权重 SHA-256 溯源）；升级 `HeightVisionDesktopAPI`（批处理 1/10/100、超时与异常恢复、分级日志、离线模式、权重 SHA-256 校验、5 级测量徽章）；打造 Apple Aurora White + Bento Grid + Fluid Glass 10 页面 AI 实验室桌面工作台。 |
| **Stage 7** | **P8** | `heightvision_core/tests/test_phase05_validation_and_calibration.py`<br>`scripts/verify_phase05_local_rtx4060.py` | 新增全面单测/集成/Schema/回归测试（覆盖 P0–P8 所有需求）；本地 Win11 RTX 4060 实测单张 / 10 张 / 100 张批处理、峰值显存、零泄漏连续循环、CPU vs GPU 数值一致性、ONNX Runtime EP 核验。 |
| **Stage 8** | **Cloud** | `notebooks/phase05/01_phase05_full_validation.ipynb`<br>`scripts/build_phase05_notebooks.py` | 在 Colab Pro Tesla T4 执行五域独立验证、RTMPose CUDA EP 核验与性能基准，落盘原始 CSV/JSON。 |
| **Stage 9** | **Release** | `PHASE05_FINAL_REPORT.md`<br>`reports/phase05_*.md` & PDF<br>`README.md`, `README_EN.md`, `docs/PHASE_ROADMAP.md` | 汇总全部 12 节最终报告与中英文双语文档，全历史隐私扫描，推送 `phase05-real-world-validation` + `main` + `v0.5.0-experimental`，验证 Python 3.11/3.12 CI 全绿并发布 Pre-release。 |
