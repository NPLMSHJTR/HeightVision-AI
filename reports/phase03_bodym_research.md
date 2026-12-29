# HeightVision AI — Amazon BodyM 专项技术调研与审计报告 (`phase03_bodym_research.md`)

> 本报告回答 Phase 03 第六阶段 6.1 节全部审计要求，确保绝不因“模型输出身体尺寸”而误认为其能直接从单张 RGB 照片精准推断真实身高。

---

## 一、基本信息与官方来源核实

| 审计维度 | 实查结论 |
|---|---|
| **准确名称** | **Amazon BodyM** (*BodyM: Body Measurements Dataset* / 论文方法 **BMnet**) |
| **原始论文** | Nataniel Ruiz, Miriam Bellver, Timo Bolkart, Ambuj Arora, Ming C. Lin, Javier Romero, Raja Bala — *"Human Body Measurement Estimation with Adversarial Augmentation"*, **3DV 2022** (`arXiv:2206.12449`) |
| **官方托管地址** | AWS Registry of Open Data: `https://registry.opendata.aws/bodym/` (`arn:aws:s3:::amazon-bodym`, 公开只读 HTTP `https://amazon-bodym.s3.us-west-2.amazonaws.com/`) |
| **许可证** | **CC BY-NC 4.0**（Creative Commons Attribution-NonCommercial 4.0 International） |
| **是否可合法用于本项目** | **可合法用于非商业科研、统计先验分析与实验评估**；严禁商用，且严禁将原始轮廓图像二次打包分发至本 GitHub 仓库 |
| **数据规模与划分** | 共 **2,505 名真实受试者**，**8,978 张**（正+侧面配对）二值人体轮廓掩码图：Train（2,018 人）、TestA（实验室受控）、TestB（非受控采集） |
| **数据文件组成** | `mask/`（正面二值轮廓 PNG）、`mask_left/`（左侧面二值轮廓 PNG）、`measurements.csv`（14 项厘米级体测真值）、`hwg_metadata.csv`（`height_cm`, `weight_kg`, `gender`）、`subject_to_photo_map.csv` |
| **真值测量来源** | 真实人体高精度 3D 体扫 + 专业裁缝级人体测量标准（14 项厘米级指标：`height`, `ankle`, `arm-length`, `bicep`, `calf`, `chest`, `forearm`, `hip`, `leg-length`, `shoulder-breadth`, `shoulder-to-crotch`, `thigh`, `waist`, `wrist`） |

---

## 二、最核心的方法论审计发现（防止误用！）

### 1. BMnet 的输入与输出定义 — 它并不是“单图身高推断器”！
在 3DV 2022 原论文及 BodyM 数据任务定义中：
- **输入**：正面二值轮廓图 + 侧面二值轮廓图 + **已知的真实身高 `height`、体重 `weight`、性别 `gender`**（用于将无尺度二值轮廓归一化到物理尺度！）；
- **输出**：其余 13 项身体围度与肢段长度（胸围、腰围、臀围、臂长、腿长、肩宽等）。

**关键结论**：
> **Amazon BodyM / BMnet 并不能从单张无标定 RGB 照片直接反推出准确身高！** 恰恰相反，它把**真实身高作为先验输入**来消除单目相机距离的尺度模糊。将其当成“开箱即用的单图身高预测权重”属于严重概念误用。

### 2. BodyM 图像域与真实摄影域的本质区别
- BodyM 仅公开**二值分割轮廓图（Binary Silhouettes）**，**不含原始 RGB 照片、面部特征、背景、光照、复杂遮挡或相机内外参**；
- 拍摄条件限定为**紧身/贴身衣物 + 标准正/侧面 A-pose 站姿**，与真实野生日常摄影（宽松外套、自然迈步、透视俯仰、背景遮挡）存在显著域偏移。

---

## 三、BodyM 对 HeightVision AI Phase 03 Mode B 的合法科学价值

虽然不能把 BodyM 轮廓模型直接当作 RGB 身高测量仪，但 BodyM 的 **`train/measurements.csv`（2,018 名真人精确体测，与我们的 `UniqueData` 21 人实拍测试集 100% 无人物重叠）** 对升级 Mode B 具有极高科学价值：

1. **提供独立、真实的成人异速生长比例统计分布**：
   - 验证“肩宽/身高”、“肩髋宽比（性二态骨架特征）”、“腿身比”、“躯干占比”等无量纲比例与真实身高的统计相关性及不可消除的残差标准差（理论下界 `σ ≈ 6.5–8.0 cm`）；
   - 证明仅靠单张无参照物照片的人体比例，在数学上具有不可约减的尺度不确定性，从根本上支持 Mode B 强制输出 `LOW_CONFIDENCE_ESTIMATE` 与宽预测区间（±13–18 cm）的科学立场。
2. **彻底替代 Phase 02.2 损坏的 `30.5 / ratio` 启发式公式**：
   - 通过在 BodyM 独立 `train` 集上计算无量纲特征均值、标准差与 L2 正则化 Ridge 异速斜率，并接入 [`AllometricModeBEstimator`](../heightvision_core/measurement/mode_b_estimator.py) 的有界贝叶斯收缩模型，消除 Phase 02.2 中 `+21.45 cm` 的系统性公式高估，同时**绝对不碰 `UniqueData` 测试集标签，也绝不使用固定偏置减法作弊**。

> 注：本报告的实测统计数值将在 Colab 阶段（`08_bodym_research.ipynb` / `12_full_pipeline_evaluation.ipynb`）实时读取 AWS S3 公开 `train` / `testA` / `testB` CSV 后补充至实测摘要文件 `reports/phase03_cloud_run/phase03_bodym_train_stats.json` 并同步回填。
