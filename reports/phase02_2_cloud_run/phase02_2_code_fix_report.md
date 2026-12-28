# HeightVision AI — Phase 02.2 核心算法修复、RTMPose CUDA 实测与真实摄影评测报告

> **科学诚信声明**：本文全部实测数据源自 Google Colab Pro (`Tesla T4 15 GB`, `CUDA 13.0`, `PyTorch 2.14.1+cu130`, `onnxruntime-gpu 1.32.0`) 单一数据源 `reports/phase02_2_cloud_run/phase02_2_full_predictions.json`，已通过独立 CSV 重算校验；**严格零删除困难样本、零修改测试集标签、零用测试集反向调参**，且 `calibrated_3d_pinhole_projection` 与 `real_photo` 域误差**完全隔离**。

---

## 一、核心算法根因修复清单

### 1. `raw_monocular_depth_ratio` 独立保留与 `t17` 脚部悬空/站台阶三向交叉验证拦截
- **涉及代码**：
  - `heightvision_core/schemas.py`（`DepthAnalysisResult` 新增 `raw_monocular_depth_ratio`, `effective_monocular_depth_ratio`, `foot_floor_depth_jump`, `pnp_vs_monocular_discrepancy`, `cross_validation_status`, `floating_feet_suspected`, `cross_validation_notes`）
  - `heightvision_core/depth/depth_estimator.py`
  - `heightvision_core/measurement/height_engine.py`
  - `heightvision_core/quality/quality_engine.py`
- **根因诊断**：
  1. Phase 02.1 中 `depth_estimator.py` 直接以地面假设反推的 `pnp_depth_ratio` 覆盖了原始单目深度比，导致 `height_engine.py` 将地面假设 Criminisi 与地面假设 PnP 自我对比，形成循环自洽，放过 `t17`（踩 35 cm 木箱）输出 `+58.03 cm` 离群高估。
  2. 在真实 Tesla T4 `Depth Anything V2 Small` 实测中进一步发现：**单目深度网络同样会受物体在画面中垂向升高（地面接触先验）的影响**（`t17` 上 `raw_monocular_depth_ratio = 1.5021`），但在足底与垫高台阶/周围地面交界处会出现剧烈的**双边深度断崖**：
     - 全量 18 例正常落地人物的 `|foot_floor_depth_jump|` 全部位于 `0.005 ~ 0.096`（`< 10%`）；
     - 唯独 `t17_floating_feet_intact_head` 出现 **`foot_floor_depth_jump = -0.4265`（`42.7%` 断崖，高出所有落地场景 4.5 倍）**！
- **修复机制**：
  - 永久独立保留 `raw_monocular_depth_ratio`（绝不被 `pnp_depth_ratio` 覆盖）；新增无信号近常数深度图保护与细长落地标尺后墙混叠基座采样保护。
  - 建立 **PnP × 原始单目深度 × Criminisi × 足底-地面深度断崖 (`|jump| >= 0.22`) × 解剖先验** 独立交叉验证；检测到严重物理矛盾时直接触发安全拒识（`measurement_mode="rejected"`, `estimated_height_cm=None`, `rejection_reason="floating_feet_or_non_floor_contact_contradiction"`）。
- **云端 T4 实测验证**：
  - `t17_floating_feet_intact_head`：**100% 拦截拒识**（Phase 02.1 `+58.03 cm` → Phase 02.2 `REJECTED`, `grade="REJECTED"`, `foot_floor_depth_jump=-0.4265`）。
  - `t16_diff_depth_ground`（真人落地 4.8 m vs 落地标尺 3.2 m）：**零误报**，误差仅 **`+0.34 cm`**（`182.34 cm` vs `182.0 cm`，`jump=-0.0884`）。

### 2. `HeadFootLocalizationEngine` 斜向头顶与迈步承重足升级
- **涉及代码**：`heightvision_core/head_foot/localizer.py`, `heightvision_core/schemas.py`
- **改进内容**：
  - **偏航不变颅高尺度（`cranial_scale_source`）**：优先采用垂向躯干/眼肩锚点，仅在正面左右对称核验通过时融合水平跨度，避免斜向站立时水平缩窄引发的误判戴帽与额顶下沉。
  - **连续穹顶头顶提取**：以最小有效头宽连通行的最高行替代易受面积偏置的 `percentile(1%)`。
  - **生物力学迈步承重足锁定（`stride_detected`, `weight_bearing_side`, `foot_vertical_asymmetry_px`）**：逐侧独立估计小腿长度并按连通域滤除足下孤立阴影噪点，足底纵差 `< 2.5%` 取双足中点，`2.5%~5.0%` 加权偏向承重足，`>= 5.0%` 严格锁定着地承重足。
- **云端 T4 实测效果**：
  - Group A (`A_complete_standing_well_calibrated`, n=6/7) **MAE 从 `2.38 cm` 降至 `2.19 cm`（达标 ≤ 3 cm）**，**RMSE 从 `3.59 cm` 降至 `3.38 cm`（达标 ≤ 5 cm）**，**中位误差从 `1.14 cm` 降至 `0.86 cm`**；
  - `t01` 正面误差 **`0.72 cm`**、`t04` 远距 **`0.77 cm`**、`t14` 棋盘格 **`0.72 cm`**、`t14` 门框 **`0.95 cm`**、`t13c` 俯仰+滚转 **`0.82 cm`**。

### 3. RTMPose-m Wholebody `onnxruntime-gpu` CUDA EP 真实验证
- **涉及代码**：`heightvision_core/pose/pose_estimator.py`（新增 `ort.preload_dlls()` 与直接探查 `rtmlib` 内部 `session.get_providers()` 的 `inspect_rtmlib_active_providers()`）
- **实测对比（Colab Tesla T4, `real_bus_multiperson.jpg`, 同 4 个人体检测框, warmup=2, CUDA 同步计时）**：

| 姿态模型 / 执行后端 | 实测 `session.get_providers()` | 平均延迟 (ms) | P50 / P95 (ms) | 加速比 | GPU 显存占用 (`nvidia-smi` / PyTorch) | COCO17 可见率 | 平均置信度 |
|---|---|---:|---:|---:|---:|---:|---:|
| **RTMPose-m Wholebody (CPU EP)** | `['CPUExecutionProvider']` | **1696.51** | 1726.75 / 1971.80 | 1.00× | 0 MB 增量 (276 MB 基线) | **100.0%** | 0.7440 |
| **RTMPose-m Wholebody (`onnxruntime-gpu 1.32.0` CUDA EP)** | `['CUDAExecutionProvider', 'CPUExecutionProvider']` | **127.42** | 127.53 / 129.11 | **13.31×** | **+2,442 MB** (进程 2,718 MB) | **100.0%** | 0.7440 |
| **ViTPose-base (PyTorch-CUDA, 同 4 框对照)** | `PyTorch-CUDA` | **133.75** | 138.10 / 142.42 | 12.68× | **415.98 MB** (PyTorch 峰值) | **97.06%** | 0.7885 |

- **关键结论**：
  - `CUDAExecutionProvider` 在 Colab Tesla T4 (`CUDA 13.0`) 上 **100% 实测生效**（结论：`VERIFIED_CUDA_EP_ACTIVE`），相对 CPU EP 提速 **`13.31×`**，CPU vs CUDA 68 个可见关键点数值一致性 **`0.0000 px`**！
  - RTMPose CUDA EP 速度略快于 ViTPose-base（`127.42 ms` vs `133.75 ms`）且关键点可见率达到 `100%`（含脚跟/脚尖 133 点），但 ORT CUDA 显存开销显著高于 PyTorch ViTPose（`2,442 MB` vs `416 MB`）；因此 **低显存本地 GPU（≤4 GB）仍推荐 ViTPose-base，中高端 GPU（≥6 GB）可启用 RTMPose Wholebody CUDA EP**。

### 4. 公开真实摄影数据集调研与独立 `F_real_photo_domain` 评测
- **涉及代码**：`heightvision_core/dataset/real_photo_catalog.py`, `heightvision_core/evaluation/evaluator.py`, `data/REAL_PHOTO_DATASETS_SURVEY.md`, `data/real_photo_datasets_survey.json`
- 共系统调研 11 个公开/学术数据集，严格标注身高真值来源、相机标定外参、人物身份隔离与授权协议；明确剔除无标签 CV 数据集（COCO/CrowdHuman/MPII/Open Images）与网传明星数据（VIP_attribute），拒绝将纯轮廓集（Amazon BodyM）冒充 RGB 实拍精度。
- 在 Colab 现场合法拉取公开 Hugging Face 样本集 **`UniqueData/body-measurements-dataset`（CC BY-NC-ND 4.0，仓库不二次分发原图）**，解析出 **21 名独立真人正面全身照**，在**完全无参照物 Mode B** 下进行独立评测：
  - `F_real_photo_domain`（完全独立于合成 3D，`synthetic_and_real_mixed_in_domain_strata = False`）：
    - 标注样本 `21` 例（`20` 例 Mode B 输出，`1` 例 `real_ud_02` 因脚底贴边正确拒识，`2` 例无标签实拍图严格排除）；
    - **Mode B 实测误差**：**MAE = `21.636 cm`**，**RMSE = `25.145 cm`**，**Median AE = `24.365 cm`**，**均值偏差 = `+21.451 cm`**，**95% 区间覆盖率 = `50.0%`**，**Mode A 标定样本数 = `0`**。
  - **高价值误差诊断**：20 例中 5 例身高 155–170 cm 的实拍人物全部触顶 Mode B 人体比例上限 `197.45 cm`，暴露出现有基于男性均值先验的无参照物比例公式在手机竖屏近景与偏瘦/女性样本上存在 `+21.45 cm` 系统正偏——这直接证明了系统坚持将 Mode B 标定为 `LOW`/`UNRELIABLE`、绝不允许冒充 Mode A 真实测量的必要性！

---

## 二、自动化单元测试与物理一致性验证
- 本地 Windows Python 3.12：**34 / 34 passed**（`6.14 s`）
- 云端 Colab Tesla T4 Python 3.13：**34 / 34 passed**（`18.54 s`）
- 涵盖全部 Phase 01 (9 项) + Phase 02 (8 项) + Phase 02.1 (12 项) + Phase 02.2 (5 项：原始单目深度比不覆盖、`t17` 正/负向足底深度断崖拦截、`t16` 不同深度落地零误报、迈步承重足锁定与偏航不变头顶定位、`real_photo` 严格域隔离)。
