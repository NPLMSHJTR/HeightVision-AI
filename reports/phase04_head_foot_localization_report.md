# HeightVision AI — Phase 04 场景自适应头顶与足底定位报告 (`phase04_head_foot_localization_report.md`)

## 一、14 类复杂场景定向优化落地

在 `FootLocalizationEngine`（`foot_engine.py`）与 `HeadTopLocalizationEngine`（`head_engine.py`）中落地了全部 14 类定向策略，并严守 **「关键点不可见时绝不靠固定比例伪造高置信度」** 红线：

1. **膝下遮挡彻底拦截（关闭 Phase 03 OI-06）**：引入股骨-胫骨解剖比例守卫（直立状态 `knee_to_sole / thigh < 0.72` 或宽平遮挡截断 + 弱踝部），在 Colab T4 实测中 **`t07_partial_occlusion` 100% 识别为 `below_knee_occluded` 并安全拒识**（消除 Phase 03 漏放 `+8.02 cm` 误差与 `77.66 px` 足底漂移），同时 17/17 有效站立样本 **0 例误拒**；
2. **高跟鞋 vs 厚底鞋 vs 平底/赤脚细化（缓解 Phase 03 OI-04）**：引入足弓空隙率（`_measure_under_arch_hollow`）与严格侧向足弓倾角阈值，在 `UniqueData` 21 名真人正面照上将高跟鞋误报从 Phase 03 的 **`9/21` 大幅压降至 `2/21`（-77.8%）**；同时如实记录有 `16/21` 被判入 `platform_thick_sole`（因正面俯视下脚踝至前掌边缘投影 `drop_ratio >= 0.255`，已登记为 OI-04B 待下阶段引入视觉外观分类头）；
3. **长发/蓬松卷发/帽子分离 + 低头/抬头/侧脸适配**：细分为 `short_hair / long_hair / puffy_curly_hair / hat_or_headgear`，头部遮挡或无面部关键点时硬上限 `quality <= 0.35` 并输出 `invisible_landmarks`；
4. **双足深度不一致 + 复杂背景边缘杂波**：`dual_foot_depth_mismatch` 禁止平均不同深度双脚，`_compute_boundary_clutter` 在复杂背景时主动放大 `head_uncertainty_px / foot_uncertainty_px`。

---

## 二、Colab Tesla T4 像素定位实测（图像分辨率 `1280 × 960`）

| 评测子集与部位 | 样本数 | MAE (px) | Median (px) | P90 (px) | P95 (px) | P95 ≤ 10 px 目标状态 |
|---|---:|---:|---:|---:|---:|---|
| **全体 23 场景 — 头顶 (`head_top`)** | 23 | 26.819 | 16.515 | 44.367 | 61.224 | **未达标**（含顶部裁切/坐姿） |
| **全体 23 场景 — 脚底 (`foot_bottom`)** | 23 | 18.214 | 11.403 | 46.37 | 53.409 | **未达标**（含膝下遮挡/底部裁切） |
| **完整站立无遮挡 Group A — 头顶** | 7 | 12.454 | 14.034 | 17.077 | 17.136 | **未达标**（距 10px 仍差 7.1px） |
| **完整站立无遮挡 Group A — 脚底** | 7 | 17.225 | 11.836 | 29.734 | 41.853 | **未达标**（`t05` 边缘裁切拉高至 41.9px，其余 6 例中位 11.8px） |

> 诚实结论：虽然膝下遮挡安全拒识与身高误差（Group A MAE `2.003 cm`）表现优秀，但 `1280×960` 像素下头顶/脚底 P95 尚未达到 `≤ 10 px`，必须借助本阶段交付的 `HeightVisionAnnotationTool` 建立 200+ 张双盲人工头顶/足跟/脚尖标注集微调边界回归头。
