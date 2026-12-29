# HeightVision AI — Phase 04 基线完整代码审计报告（Phase 05 初始审计）

- **审计基线提交**：`9f05e62`（Tag: `v0.4.0-experimental`）
- **开发新分支**：`phase05-real-world-validation`（自 `main` 切出，保留全部 Phase 01–04 历史提交与实验记录）
- **基线自动化测试实测**：`64 passed in 6.81s`（本地 Python 3.12 CPU 回归全绿，0 跳过）

---

## 1. 现有模块代码审计结论

| 模块路径 | 已具备能力（保留） | 审计发现的根因与缺口（Phase 05 修复/升级目标） |
|---|---|---|
| `data/ground_truth_schema.json` & `heightvision_core/dataset/ground_truth_capture.py` | 18 字段 Schema、5 类高度概念隔离、ArUco/棋盘格打印生成、`SOLVEPNP_IPPE` 质检、本地路径隐私拦截 | 缺少：① 匿名受试者 ID 规范生成器（禁止姓名/手机号/邮箱）；② 身高尺设备型号/校准日期/重复测量读数与重复性偏差（`max-min`）核验；③ 操作员/拍摄时间/镜头焦距/地面平整度/脚底接触状态/关联标注与图像 SHA-256；④ 多照片/多设备/多次测量数据仓、图像完整性与重复检测、知情同意撤销/导出/删除生命周期、全集 SHA-256 校验清单。 |
| `heightvision_core/annotation/annotation_tool.py` | 6 个核心点位、不可见强制 `x=None, y=None`、版本历史与 SHA-256、双人一致性、基础深色 HTML5 标注器 | 缺少：① 扩展关键点协议——明确区分**真实解剖学头顶** vs **可见头发最高点** vs **遮挡不可确定**，以及**左右耳、足跟、脚尖、脚踝、膝盖、髋部、鞋底边界、地面接触点**；② 双人一致性中的平均有符号偏差、完整 P50/P90/P95、第三方仲裁工作流（`ArbitrationRecord`）与最终共识真值生成器（严格禁止算法预测覆盖人工标注）；③ 标注前端缺少高清局部放大镜（Loupe）、撤销/重做栈、自动保存与冲突可视化。 |
| `heightvision_core/head_foot/foot_engine.py`, `head_engine.py`, `localizer.py`, `schemas.py` | 14 场景自适应、OI-06 膝下遮挡生物力学拦截（T4 100% 拒识）、OI-04 高跟鞋误报 `9/21 → 2/21` | ① **OI-04B 根因**：`foot_engine.py:655` 处 `drop_ratio >= 0.255` 在俯拍视角普通运动鞋上偏保守，导致 16/21 实拍被标为 `platform_thick_sole`；② 缺少统一单点结构化输出契约（坐标、置信度、误差估计 px、证据来源、遮挡状态、异常标记、`allow_height_calculation`）；③ `head_engine.py` 缺少运动模糊/清晰度与低分辨率退化评估，未显式分离解剖头顶与可见头发最高点及鞋底边界与地面接触点。 |
| `heightvision_core/geometry/real_world_geometry.py` | 8 字段几何审计、9 源解析雅可比误差传播、方法前置条件矩阵、单应性共面护栏 | 缺少显式 4 类参照物分类器（落地已知尺寸 / 悬浮参照物 / 异深度平面 / 未核验尺寸）与标准 11 字段 Mode A 测量契约汇总器；真实摄影 Mode A 仍为 `n=0`，必须继续标记 `WAITING FOR REAL DATA`。 |
| `heightvision_core/measurement/mode_b_estimator.py` | 有界异速生长贝叶斯收缩、BodyM-train 对齐、儿童/非典型 OOD 护栏、5 折 `person_id` 隔离 OOF 对比 | 缺少：① 拍摄距离与相机/焦距维度的分层误差拆解；② 可靠性校准曲线（Nominal vs Empirical Coverage + ECE）；③ 自适应/分组 Conformal Prediction 区间与小样本 Bootstrap 95% 置信区间（避免将 `n=19` 探索结果夸大为普适精度）。 |
| `heightvision_core/geometry/multiview_engine.py` | 纯 NumPy Huber-LM Bundle Adjustment、异构焦距、成对极线离群视角剔除、无尺度 SfM 100% 拒识 | **OI-06B 根因**：双目 Rig 在 `mv08`（沿基线极线平面水平异步位移）下 Sampson 仅 `1.68px`，存在经典双目共极线盲区。Phase 05 需新增：① 共极线盲区风险评估器（检测双目缺少硬件时间戳或缺少第 3 非共线视角）；② 跨视角动态姿态一致性检测（比较归一化躯干/肢体比例与单视角投影高度比异常）；③ 每视角质量评分与重投影误差分布统计。 |
| `heightvision_core/evaluation/evaluator.py` | 单源 CSV/JSON 复算、防泄漏审计、Conformal 区间审计、基础 6 分层 | 缺少：① 标准化五域独立评测报告器（Domain 1–5 严禁混算）；② 选择性风险-覆盖曲线（Selective Risk-Coverage Curve / AURC）；③ 指标 Bootstrap 95% CI；④ 数据集版本、Git commit、模型权重 SHA-256 与运行环境完整溯源字段。 |
| `heightvision_core/api/desktop_api.py` & `heightvision_core/visualization/` | `HeightVisionDesktopAPI` 生命周期与 RTX 4060 / T4 零泄漏自检、Phase 01 Gradio 原型 | API 缺少批量处理（1/10/100 张）、推理超时与单任务故障恢复、模型加载失败降级、分级日志、离线运行断言、权重 SHA-256 校验与 5 级严格徽章分类；缺少面向 Phase 05 的 10 页面 **Apple Aurora White + Bento Grid + Fluid Glass** 桌面实验室界面。 |

---

## 2. 真实数据状态核实（严禁虚构）

- **Domain 1（Synthetic 3D）**：`n=23`（17 测 / 6 拒），Group A MAE `2.003 cm`，RMSE `2.294 cm`。
- **Domain 2（Real-World Mode A）**：**`n = 0`（WAITING FOR REAL DATA）** — 30–50 人真实采集为采集目标，非代码可自动生成成果。
- **Domain 3（Real-World Mode B）**：UniqueData `n=21`（19 有效 / 2 裁切拒识），5 折 `person_id` OOF 校准 MAE `6.866 cm`，仅作小样本探索基线。
- **Domain 4（Multi-View Mode C）**：`n=10`（含无尺度 SfM、单视角离群、异步运动与双目共极线盲区测试）。
- **Domain 5（Occlusion & Difficult Poses）**：`n=6`（1 有效 / 5 致命拒识）。
- **人工像素标注集**：当前真实双人实拍像素标注集为 **`n = 0`（WAITING FOR REAL DATA）**，Phase 05 优先完成双人标注与仲裁系统。
