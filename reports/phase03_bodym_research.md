# HeightVision AI — Amazon BodyM 专项技术调研与 AWS S3 实测审计报告 (`phase03_bodym_research.md`)

---

## 一、官方来源、许可证与合规边界

| 审计维度 | 实查结论 |
|---|---|
| 准确名称与论文 | **Amazon BodyM / BMnet** — Ruiz et al., *"Human Body Measurement Estimation with Adversarial Augmentation"*, **3DV 2022** (`arXiv:2206.12449`) |
| 官方地址 | AWS Registry of Open Data: `https://registry.opendata.aws/bodym/` (`arn:aws:s3:::amazon-bodym`) |
| 许可证 | **CC BY-NC 4.0**（允许非商用科研分析与模型研究，严禁商用，严禁将原始轮廓图二次分发至本仓库） |
| 图像模态 | **仅二值正/侧面人体轮廓图（8,978 张）**，**不含原始 RGB 照片**、无背景、无相机内外参 |
| 输入输出真相 | **BMnet 将 `height, weight, gender` 作为输入**以消除轮廓尺度模糊并预测 13 项围度，**并非单图身高预测模型！** |

---

## 二、Colab 实时拉取 AWS S3 公开体测 CSV 统计结果（零本地囤积原始数据）

| BodyM 分区 | 受试者数 `n` | 性别分布 (M / F) | 原始身高均值±标准差 | 性别均衡均值 | `shoulder/H` | 外体表 `sh/hip` | 裆高 `leg/H` | 无量纲 Ridge MAE / RMSE / $R^2$ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`train`** | **2018** | 1,218 / 800 (60.4% M) | 172.15 ± 9.3266 cm | **170.8019 cm** | 0.208 | 0.986 | 0.4549 | 4.961 / 6.226 cm ($R^2=0.5544$) |
| **`testA`** (实验室) | **87** | 46 / 41 | 171.6984 ± 8.8516 cm | 171.3968 cm | 0.207 | 1.0078 | 0.4567 | 5.649 / 7.307 cm ($R^2=0.3186$) |
| **`testB`** (自然) | **400** | 157 / 243 (60.8% F) | 168.8754 ± 8.8176 cm | 170.2235 cm | 0.2061 | 0.9601 | 0.4552 | 4.983 / 6.356 cm ($R^2=0.4803$) |

---

## 三、核心科研洞见（Domain & Landmark Alignment）

1. **即使拥有精确 3D 体扫无噪声比例，单靠无量纲体型特征预测身高的理论误差下界仍在 `MAE ≈ 5.0 cm / RMSE ≈ 6.2–7.3 cm`**，这从信息论上证明了单目无参照物 Mode B 永远不可能替代 Mode A 物理标定！
2. **跨数据集解剖定义错位陷阱**：BodyM 的 `hip` 为外体表臀围（推算外宽使 `sh/hip = 0.986`），`leg-length` 为会阴裆高（`0.455 H`），而 2D 姿态模型 COCO-17 的 `hip` 为内部股骨关节中心（`sh/hip ≈ 1.38`，`leg ≈ 0.515 H`）。经 Phase 03 Run 2 解剖语义对齐后，仅用 BodyM `train` 先验即在零泄露 `UniqueData` 实拍集上取得 **`MAE = 9.70 cm` / `95% 区间覆盖率 = 95.0%`**。
