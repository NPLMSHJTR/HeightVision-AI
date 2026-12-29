# HeightVision AI — Phase 05 最终技术交付报告 (`PHASE05_FINAL_REPORT.md`)

- **阶段名称**：HeightVision AI — Phase 05: Real-World Validation & Precision Calibration
- **基线版本**：`9f05e62` (`v0.4.0-experimental`)
- **开发分支**：`phase05-real-world-validation`（合并至 `main` 并打标签 **`v0.5.0-experimental`**）
- **发布状态**：⚠️ **Experimental Pre-release（NOT Production Ready）** — Domain 2 真实摄影 Mode A 实测样本保持 **`n = 0 (WAITING FOR REAL DATA)`**，双人实拍人工边界标注集保持 **`WAITING FOR HUMAN ANNOTATION`**；绝不将 30–50 人采集目标写成已完成数据集，绝不提前承诺真实摄影 MAE 达到 2 cm。

---

## 1. Phase 04 基线审计

在切出 `phase05-real-world-validation` 分支前，完整审计了 `9f05e62` 代码库（64/64 基线测试 `6.81s` 通过），定位了 8 项核心工程与科学缺口（详见 [`reports/phase05_initial_audit.md`](reports/phase05_initial_audit.md)）：

1. **P0 采集与质控缺口**：`ground_truth_capture.py` 缺少匿名 ID 强制正则守卫（防姓名/手机号/邮箱/证件号）、身高尺仪器校准与重复测量极差质控（防模型反填真值）、图像完整性与重复哈希检查、知情同意撤销/删除生命周期与全集 SHA-256 清单。
2. **P1 双人标注缺口**：`annotation_tool.py` 仅支持 6 点，未显式拆分**真实解剖学头顶** vs **可见头发最高点**与**脚踝** vs **鞋底边界/地面接触点**；缺少第三方仲裁工作流、防算法预测覆盖保护、有符号平均偏差及 6× 高清局部放大镜/撤销重做/自动保存。
3. **P2 定位根因（OI-04B）**：`foot_engine.py:655` 处 `drop_ratio >= 0.255` 在俯拍普通运动鞋上触发偏保守，导致 UniqueData 16/21 被标为 `platform_thick_sole`；缺少统一 7 字段单点结构化证据契约与头部模糊/低分辨/侧倾/地面阴影检查。
4. **P3 Mode A 缺口**：缺少显式 4 类参照物分类器与标准 11 字段 Mode A 测量契约输出。
5. **P4 Mode B 缺口**：缺少拍摄距离与相机焦距维度的误差分解、多置信水平可靠性校准曲线（ECE）与小样本 Bootstrap 95% 置信区间。
6. **P5 Mode C 根因（OI-06B）**：Phase 04 暴露的 `mv08` 双目水平基线共极线平面异步运动盲区缺少显式检测与拦截，缺少跨视角动态姿态变化检查与每视角质量评分。
7. **P6 评测缺口**：缺少标准化五域隔离报告器、选择性风险-覆盖曲线（AURC）、Bootstrap 95% CI 及 Git Commit / 数据集版本 / 权重 SHA-256 完整溯源。
8. **P7/P8 桌面与工程缺口**：`desktop_api.py` 缺少 1/10/100 批处理与故障恢复、单任务超时、模型加载降级、权重 SHA-256 校验、5 级严格测量徽章；缺少 10 页面 Apple Aurora White 实验室桌面界面；此外 cuBLAS 常量 16.25 MB 上下文曾使 `unload_session` 16.0 MB 阈值误报残留。

---

## 2. Phase 05 架构变更

```mermaid
flowchart LR
    A["P0 GroundTruthCaptureKit\n匿名注册 · 重复测量QC · SHA256"] --> B["P1 18点双人边界标注系统\n6×放大镜 · IAA · 第三方仲裁"]
    B --> C["P2 HeadFoot精细定位引擎\n7字段单点证据 · OI-04B修复 · 模糊/阴影守卫"]
    C --> D["P3 Mode A 物理标定\n4类参照物 · 11字段契约"]
    C --> E["P4 Mode B AI估算\n可靠性校准曲线ECE · Bootstrap CI"]
    C --> F["P5 Mode C 多视角BA\nmv08盲区拦截 · 动态姿态检查"]
    D & E & F --> G["P6 五域严格隔离评测\n12指标 · AURC · 零混算"]
    G --> H["P7/P8 Desktop API & 10页实验室UI\n5级徽章 · 批处理1/10/100 · 0.0MB零泄漏"]
```

---

## 3. 新增和修改文件清单

| 类型 | 文件路径 | 核心变更说明 |
|---|---|---|
| **修改** | `data/ground_truth_schema.json` | 扩展仪器型号/校准状态/重复读数/不确定度/操作员/镜头焦距/地面坡度/脚底接触/图像 SHA-256/云端授权字段 |
| **修改** | `heightvision_core/dataset/ground_truth_capture.py` & `__init__.py` | 新增 `SubjectAnonymizer`、`PhysicalHeightSession`、`verify_image_integrity`、`sanitize_log_message`、`GroundTruthDatasetManager`（同意撤销/删除/防模型反填/全集 SHA-256） |
| **修改** | `heightvision_core/annotation/annotation_tool.py` & `__init__.py` | 扩展至 18 个关键边界点位（含解剖头顶 vs 发顶、脚踝 vs 鞋底/接地点）、语义规则审计、Undo/Redo、防算法覆盖、`ArbitrationRecord`、`generate_consensus_ground_truth`、6× 放大镜离线标注工作台 |
| **修改** | `heightvision_core/head_foot/head_engine.py`, `foot_engine.py`, `localizer.py`, `schemas.py` | 新增 7 字段单点 `landmark_evidence` 与 `allow_height_calculation` 闸门、头部模糊/低分辨/侧倾检测、地面阴影与鞋底非解剖身高警示、修复 OI-04B (`0.255 -> 0.295`) |
| **修改** | `heightvision_core/geometry/real_world_geometry.py` | 新增 `classify_reference_category`（4 类参照物）与 `build_mode_a_output_contract`（11 字段契约） |
| **修改** | `heightvision_core/measurement/mode_b_estimator.py` | 新增距离/焦距误差分解、`bootstrap_metric_ci` 与 `compute_reliability_calibration_curve`（归一化 Split-Conformal + ECE） |
| **修改** | `heightvision_core/geometry/multiview_engine.py` | 新增 `mv08` 双目水平基线共极线盲区检测与拒识、跨视角动态姿态检查、每视角质量评分与重投影分布统计 |
| **新增** | `heightvision_core/evaluation/phase05_evaluator.py`（更新 `__init__.py`） | 五域严格隔离 `Phase05ScientificEvaluator`、选择性风险覆盖曲线 AURC、Bootstrap 95% CI 与 Git/权重 SHA-256 溯源 |
| **修改** | `heightvision_core/api/desktop_api.py` & `__init__.py` | 新增 5 级严格徽章 `classify_measurement_badge`、批处理 `measure_batch`（1/10/100 + 超时 + 异常恢复）、权重 SHA-256 校验、分级日志、CPU/GPU 一致性测试、修正 cuBLAS 16.25 MB 常量阈值 |
| **新增** | `heightvision_core/visualization/desktop_lab_ui.py`（更新 `__init__.py`） | Apple Aurora White + Bento Grid + Fluid Glass 10 页面离线桌面实验室工作台生成器 |
| **新增** | `heightvision_core/tests/test_phase05_validation_and_calibration.py` | 11 项 Phase 05 单元测试与集成测试（全仓达 **75/75**） |
| **新增** | `notebooks/phase05/01_phase05_full_validation.ipynb` & `scripts/build_phase05_notebooks.py` | Colab Pro T4 端到端一键复现 Notebook（含 OI-07 ORT-GPU 修复） |
| **新增** | `scripts/verify_phase05_local_rtx4060.py` & `scripts/generate_phase05_deliverables.py` | 本地 RTX 4060 实测脚本与五域数据包/PNG 图表/PDF/离线 Lab Bundle 生成器 |
| **新增** | `docs/desktop_lab/heightvision_desktop_lab.html` & `heightvision_annotator_v05.html` | 可直接双击离线运行的 10 页面桌面实验室与 18 点高精度标注工具 |
| **新增** | `reports/phase05_*`（审计/计划/五域 CSV&JSON/2 张高清 PNG/2 页 PDF/RTX4060 & T4 实测 JSON） | 完整可追溯原始实验证据（保留全部 Phase 01–04 历史报告） |
| **修改** | `.gitattributes`, `heightvision_core/configs/models.yaml`, `README.md`, `README_EN.md`, `docs/PHASE_ROADMAP.md` | 锁定 `*.pdf binary`、更新至 `v0.5.0-experimental` 配置与中英文双语文档 |

---

## 4. 数据采集与标注系统说明（P0 & P1）

- **P0 真实人体 Ground Truth 采集体系**：
  - 完整实现匿名 ID 生成与 PII 正则阻断（拦截手机号、邮箱、身份证号、姓名、本地路径）、物理身高尺校准与重复测量极差质控（`<= 0.8 cm`）、**严禁模型预测反填真值**、图像可读性与 SHA-256 重复检测、默认本地离线与云端强授权闸门、受试者撤回同意一键清除与数据集 SHA-256 防篡改清单。
  - **数据状态**：**`WAITING FOR REAL DATA`** — 30–50 人真实身高尺多角度采集是现场采集目标，当前 Domain 2 实拍样本量为 **`n = 0`**，绝不伪造。
- **P1 18 点位双人独立边界标注与仲裁系统**：
  - 优先完成人工标注基础设施：显式分离 `anatomical_head_top`（真实解剖学头顶）vs `visible_hair_apex`（可见头发最高点）vs 遮挡状态（强制 `x=None, y=None`），以及 `left/right_heel`、`left/right_toe`、`left/right_outsole_edge`、`ground_contact` vs `left/right_ankle`（语义审计严防脚踝冒充脚底）。
  - 双人盲标 `compare_annotators` 自动输出欧氏距离、平均有符号偏差（`mean_dx` / `mean_dy`）、P50/P90/P95、可见性 Cohen's κ 与冲突清单；第三方独立仲裁 `ArbitrationRecord` 生成最终共识真值，严禁算法预测覆盖人工标注。
  - 离线 HTML5 标注界面（[`docs/desktop_lab/heightvision_annotator_v05.html`](docs/desktop_lab/heightvision_annotator_v05.html)）内置 **6× 高清像素放大镜**、实时像素坐标、`Ctrl+Z/Y` 撤销重做、`localStorage` 自动保存与双人分歧高亮。
  - **标注数据状态**：**`WAITING FOR HUMAN ANNOTATION`** — 待真实采集图像到位后开展双人独立标注。

---

## 5. 算法升级说明（P2–P7）

- **P2 HeadFoot 定位引擎**：所有核心边界点输出标准 7 字段 `landmark_evidence` 与 `allow_height_calculation` 准入闸门；`left_ankle`/`right_ankle`/`visible_hair_apex` 强制 `allow_height_calculation = False`；新增头部模糊（Laplacian 方差）、低分辨率、头部侧倾角与足底地面阴影检测；将 `platform_thick_sole` 阈值从 `0.255` 修正为 `0.295` 修复 OI-04B 偏保守问题，并输出鞋底厚度不可冒充赤脚解剖身高的显式提示。
- **P3 Mode A 物理标定**：落地 4 类参照物严格分类（`grounded_known_size` / `suspended_reference` / `different_depth_plane` / `unverified_size`）与 11 字段测量契约；保持悬浮参照物禁止反推相机高度与跨深度禁用单应性守卫。
- **P4 Mode B 可靠性校准**：新增拍摄距离与相机/焦距误差分解、按 `person_id` 严格 5 折隔离的归一化 Split-Conformal 可靠性校准曲线（实测 **ECE = `0.0268`**，50%–95% 名义水平覆盖 `52.6% / 68.4% / 84.2% / 94.7% / 94.7%`）及小样本 Bootstrap 95% 置信区间（明确提示 `n=19` 存在 `[4.215, 10.019] cm` 显著统计不确定性）。
- **P5 Mode C 多视角测量**：针对 Phase 04 `mv08` 双目水平基线共极线盲区，新增基线水平度 + 同步时间戳联合风险检测并默认安全拒识；新增跨视角归一化躯干比例动态姿态变化拦截、每视角质量评分与重投影分布统计；继续 100% 拒识无尺度 SfM。
- **P6/P7 评测与实验室桌面工作台**：五域严格零混算评测（12 项核心指标 + 选择性风险覆盖曲线 AURC + Bootstrap CI + Commit/权重 SHA-256）；Desktop API 支持 1/10/100 批处理、超时、故障恢复、离线守卫与 5 级严格徽章（`AI ESTIMATE` 绝不冒充 `VERIFIED MEASUREMENT`）；交付 10 页面 Apple Aurora White + Bento Grid + Fluid Glass 桌面工作台（[`docs/desktop_lab/heightvision_desktop_lab.html`](docs/desktop_lab/heightvision_desktop_lab.html)）。

---

## 6. 五大评测域独立结果（严禁混算跨域总 MAE）

![Five-Domain & Selective Risk](reports/phase05_charts/phase05_five_domain_and_risk_curve.png)

> 本地与 Colab Tesla T4 双端复算数值 **100% 一致**；原始单源数据见 [`reports/phase05_eval_bundle/phase05_five_domain_summary.json`](reports/phase05_eval_bundle/phase05_five_domain_summary.json) 与 5 份分域 CSV。

| 独立评测域 | 状态 | 总样本 | 成功/拒识 | 成功率 | MAE (cm) | MAE 95% Bootstrap CI | RMSE (cm) | Median AE | P95 (cm) | 95% 区间覆盖率 | 选择性风险 AURC (cm) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **Domain 1: Synthetic 3D** | `EVALUATED` | 23 | 17 / 6 | 73.9% | **2.218** | `[1.357, 3.269]` | **3.073** | 1.770 | 5.350 | **94.12%** | **2.238** |
| **Domain 2: Real-World Mode A** | **`WAITING_FOR_REAL_DATA`** | **0** | 0 / 0 | N/A | **N/A** | N/A | **N/A** | N/A | N/A | N/A | N/A |
| **Domain 3: Real-World Mode B** *(UniqueData 5折隔离)* | `EVALUATED` *(AI Estimate)* | 21 | 19 / 2 | 90.5% | **6.866** | `[4.215, 10.019]` *(小样本警示)* | **9.284** | 5.010 | 17.924 | **94.74%** | **7.419** |
| **Domain 4: Multi-View Mode C** *(Phase 05 Live)* | `EVALUATED` | 10 | 6 / 4 | 60.0% | **0.092** | `[0.013, 0.198]` | **0.148** | 0.040 | 0.283 | **100.0%** | **0.033** |
| **Domain 5: Occlusion & Difficult Poses** | `EVALUATED` | 6 | 1 / 5 | 16.7% | **0.920** | N/A (`n=1`) | **0.920** | 0.920 | 0.920 | **100.0%** | **0.920** |

- **Domain 4 Mode C 4/4 异常全拒识实证**：`mv07_unscaled_sfm`（无尺度 SfM）、`mv08_epipolar_blind_spot`（双目水平共极线异步盲区）、`mv09_tri_view_async_motion`（三视角异步运动）、`mv10_dynamic_pose_change`（跨视角动态姿态变化）全部触发安全拒识，**0% 错误放行**。

---

## 7. 性能测试结果（Windows 11 RTX 4060 8GB & Colab Pro Tesla T4 16GB）

![Calibration & RTX 4060 Batch](reports/phase05_charts/phase05_calibration_and_rtx4060_batch.png)

| 测试项 | 本地 **Windows 11 + NVIDIA RTX 4060 8GB** | 云端 **Google Colab Pro Tesla T4 16GB** |
|---|---|---|
| **PyTorch / CUDA** | CUDA 12.6 (`CC 8.9`, FP16/BF16) | PyTorch `2.14.1+cu130`, CUDA `True` |
| **ONNX Runtime Provider** | PyTorch CUDA + CPU Fallback（本机未装 ORT-GPU） | **`CUDAExecutionProvider` + `TensorrtExecutionProvider`** (`ORT 1.32.0`) |
| **RTMPose WholeBody-133 实测** | 由显存闸门按需调度 | CPU **`872.77 ms`** → CUDA **`69.00 ms`**（**`12.65×` 提速**，`[1, 133, 2]`） |
| **单张推理 (Batch 1)** | `25.27 ms`（含冷启动），峰值显存 `18.71 MB` | **`4.82 ms`**（`206.19 img/s`），峰值 `17.71 MB` |
| **10 张批处理 (Batch 10)** | 均 **`2.50 ms/img`**，P95 `3.29 ms`（**`397.77 img/s`**），`10/10` 成功 | 均 **`2.43 ms/img`**，P95 `2.53 ms`（**`408.66 img/s`**），`10/10` 成功 |
| **100 张批处理 (Batch 100)** | 均 **`2.26 ms/img`**，P95 `3.10 ms`（**`441.42 img/s`**），峰值 `20.59 MB`，`100/100` 成功 | 均 **`2.35 ms/img`**，P95 `2.57 ms`（**`424.29 img/s`**），峰值 `21.45 MB`，`100/100` 成功 |
| **CPU vs GPU 数值一致性** | `FP32 max diff = 1e-07`（PASS），`FP16 max diff = 6.2e-05`（PASS） | PASS |
| **多轮并发显存零泄漏** | 5 轮 `2836 MB` & 3 轮 `4788 MB`：**净漂移 `0.0 MB`**（PASS） | 5 轮 `5278 MB`（含 RTMPose 预算）：**净漂移 `0.0 MB`**（PASS） |

---

## 8. 隐私与安全审计

- **代码级防护**：`SubjectAnonymizer` 强制拦截姓名/手机号/邮箱/身份证号/本地路径；`sanitize_log_message` 自动脱敏日志；`GroundTruthDatasetManager.assert_cloud_upload_allowed` 默认阻止云端上传；`revoke_and_delete_subject` 支持一键清除受试者全部记录与会话；数据集与模型权重均支持 SHA-256 防篡改校验。
- **仓库与完整 Git 历史扫描**：对工作区及全部 Git 提交历史执行正则扫描，**0 处私人照片、0 处本地绝对路径、0 处个人邮箱/手机号/Token/API Key 泄露**（Phase 02 旧 Notebook 仅含通用公开 Colab 挂载占位字符串）。

---

## 9. CI 与自动化测试结果

- **本地 Windows Python 3.12**：**75/75 passed (`7.03s`)**
- **云端 Colab Pro Tesla T4**：**75/75 passed (`14.03s`)**
- **GitHub Actions CI（Python 3.11 & Python 3.12 双矩阵）**：推送 `main` 后自动执行全量 75 项测试并核验双版本全绿（见仓库 Actions 页签）。

---

## 10. Git Commit 与 Release 信息

- **开发分支**：`phase05-real-world-validation`（核心代码提交 `ba33ba5` + 报告/文档最终提交）
- **主分支**：`main`（快进合并，完整保留 Phase 01–04 历史记录与标签）
- **预发布标签**：**`v0.5.0-experimental`**（GitHub Pre-release，明确标注非 Production Ready）

---

## 11. 未解决问题（诚实披露）

1. **OI-01 (`WAITING FOR REAL DATA`)**：Domain 2 真实摄影 Mode A 样本量仍为 **`n = 0`**；需使用已交付的 `GroundTruthCaptureKit` 进行 30–50 名知情同意真人实拍采集或完成公开受限学术集审批。
2. **OI-03 (`WAITING FOR HUMAN ANNOTATION`)**：完整站立头顶/脚底定位 P95（`1280×960` 下 Group A `17.14 / 41.85 px`）尚未达到 `<= 10 px`，需先基于 P1 18 点双人标注系统完成真实照片人工像素真值集，再做监督精修。
3. **Mode B 小样本统计不确定性**：UniqueData 实拍 `n=21`（19 有效）的 MAE 95% Bootstrap CI 为 `[4.215, 10.019] cm`，不可外推为全人群普适精度，必须保持 `AI ESTIMATE` 标识。
4. **Windows 本地 ONNX Runtime GPU**：本机基础环境为 PyTorch CUDA + CPU Fallback；如需在本地 Windows 启用 RTMPose CUDA EP，需安装与 CUDA 12.x 匹配的 `onnxruntime-gpu`（云端 T4 已通过先卸载 CPU ORT 修复并实证 `12.65×` 提速）。

---

## 12. Phase 06 建议

1. **先建真值集，再定精度目标**：切勿在取得独立实拍测试集前提前承诺“真实摄影 MAE ≤ 2 cm”。先通过 P0 采集套件完成 30–50 人本地实拍（重复身高尺测量 + ArUco/棋盘格 + 多角度），再用 P1 双人盲标与第三方仲裁产出 ≥200 张真实像素边界金标准。
2. **基于双人像素真值定向微调边界精修头**：利用解剖头顶 vs 发顶、鞋底边界 vs 地面接触点真值，将真实摄影定位 P95 推向 `<= 10 px`。
3. **真实硬件同步多摄 Mode C 实测**：在 2–3 台带时间戳硬同步相机（`<= 20 ms`）下采集实拍多视角人体数据，实测验证 Phase 05 Bundle Adjustment 与共极线盲区保护。
4. **桌面端打包（Electron / Tauri + FastAPI 本地回环）**：直接复用 `HeightVisionDesktopAPI` 与 10 页面 Apple Aurora White 前端构建一键安装包。
