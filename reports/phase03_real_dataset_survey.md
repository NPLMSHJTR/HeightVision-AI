# HeightVision AI — Phase 03 真实摄影数据集深度合规审计报告 (`phase03_real_dataset_survey.md`)

> 审计依据：官方数据门户与论文一手核查，严格执行 **SMPL/3D 网格身高 ≠ 独立测高仪真值**、**相对三维坐标 ≠ 绝对米制尺寸**、**严禁无授权批量下载或二次分发**、**严禁混合计算合成域与真实摄影域 MAE**。

---

## 一、核心候选数据集全维度合规矩阵（14 项）

| 数据集 | 官方来源与入口 | 许可证与限制 | 商业用途 | 允许训练 | 二次分发 | 需申请 | 真实 RGB | 内参 | 外参 | 3D 坐标 | 独立测高仪真值 | 绝对尺度可恢复 | 适用模式与分层 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **RICH** | MPI-IS (CVPR 2022) `rich.is.tue.mpg.de` | MPI 非商用科研许可 | 否 | 是 | 否 | 是 | 是 (4K) | 是 | 是 | 是 (3D 扫描+SMPL-X) | 否 (体扫/SMPL-X) | 是 | Mode A 地面接触 / Mode C 多视角 (`real_photo_multiview`) |
| **EgoBody** | ETH Zurich (ECCV 2022) `egobody.inf.ethz.ch` | CC BY-NC-SA 4.0 + ETH 协议 | 否 | 是 | 否 | 是 | 是 (RGB-D) | 是 | 是 | 是 (SMPL-X+场景) | 否 (SMPL-X 拟合) | 是 | Mode C 多视角 / RGB-D 几何 (`real_photo_multiview`) |
| **Human3.6M** | IMAR (TPAMI 2014) `vision.imar.ro/human3.6m` | IMAR 严格学术 DUA | 否 | 是 | 否 | 是 | 是 (4 视角) | 是 | 是 | 是 (动捕关节点 mm) | **否** | 是 | Mode C 3D 骨架验证 (`real_photo_multiview`) |
| **MPI-INF-3DHP** | MPI-INF (3DV 2017) `vcai.mpi-inf.mpg.de/3dhp-dataset` | MPI 非商用学术许可 | 否 | 是 | 否 | 是 | 是 (14 视角) | 是 | 是 | 是 (无标记 3D mm) | **否** | 是 | Mode C / 室外遮挡 (`real_photo_occlusion`) |
| **Amazon BodyM** | Amazon (3DV 2022) `registry.opendata.aws/bodym` | **CC BY-NC 4.0** (公开 S3) | 否 | 是 | 否 | **否** | **否 (仅二值轮廓)** | 否 | 否 | 否 | **是 (2,505 人体测)** | 否 | 仅限 Mode B 异速比例先验训练 (`real_photo_mode_b`) |
| **UniqueData HF** | Hugging Face `UniqueData/body-measurements-dataset` | CC BY-NC-ND 4.0 | 否 | 否 | 否 | **否** | **是 (21 真人)** | 否 | 否 | 否 | **是 (卷尺实测)** | 否 | Mode B 独立实拍测试集 (`real_photo_mode_b`) |
| **SHAPY / HBW** | MPI-IS (CVPR 2022) `shapy.is.tue.mpg.de` | MPI 非商用科研许可 | 否 | 是 | 否 | 是 | 是 (野生照片) | 否 | 否 | 是 (体扫) | **是 (3D 体扫真值)** | 否 | Mode B 野生实拍基准 (`real_photo_mode_b`) |
| **FIT3D** | IMAR `fit3d.imar.ro` | IMAR 非商用许可 | 否 | 是 | 否 | 是 | 是 (4 视角) | 是 | 是 | 是 (Vicon+SMPL-X) | 否 (动捕/网格) | 是 | Mode C / 运动姿态拒识 (`real_photo_multiview`) |
| **3DPW** | MPI-INF (ECCV 2018) `virtualhumans.mpi-inf.mpg.de/3DPW` | MPI 非商用许可 | 否 | 是 | 否 | 是 | 是 (动态街拍) | 是 | 是 | 是 (IMU+SMPL) | 否 (SMPL 拟合) | 是 | 相机几何与野外姿态 (`real_photo_occlusion`) |
| **Depth2Height** | `depth2height.github.io` | 学术非商用 | 否 | 是 | 否 | 是 | 是 (Kinect) | 是 | 否 | 是 (RGB-D) | **是 (实测身高)** | 是 | RGB-D 公制深度基准 (`real_photo_mode_a`) |
| **Barrington & Farid** | UC Berkeley GitHub `height_weight_estimation_data` | 仅公开匿名 CSV | 否 | 否 | 否 | 否 | **否 (图未公开)** | 否 | 否 | 否 | 是 (CSV) | 否 | 人类/专家基线文献对照 (`real_photo_unlabeled`) |
| **VIP_attribute** | 明星网图属性集 | 学术非商用 | 否 | 否 | 否 | 是 | 是 (肖像为主) | 否 | 否 | 否 | **否 (网传自报)** | 否 | **明确排除 (EXCLUDED)** |
| **COCO / CrowdHuman / MPII / Open Images** | 公开视觉基准 | CC BY 4.0 等 | 部分是 | 是 | 否 | 否 | 是 | 否 | 否 | 否 | **否** | 否 | 仅限检测/姿态/拒识定性审计 (`real_photo_unlabeled`) |
| **自建标定实拍协议** | 本地合规采集（不入公库） | 用户自有隐私受控 | 是 | 否 | 否 | 否 | 是 | 是 | 是 | 否 | **是 (测高仪+标尺/ArUco)** | **是** | **Mode A 真实物理标定终极验收 (`real_photo_mode_a`)** |

---

## 二、重点数据深审与物理/方法论边界警告

1. **RICH vs EgoBody vs Human3.6M vs MPI-INF-3DHP**：
   - **共性优势**：均具备真实摄影图像 + 标定相机内参/外参 + 真实米制 3D 尺度，是验证 **Mode C 多视角 3D 三角测量** 和 **地面接触检测（RICH 顶点级接触标签）** 的合法权威来源。
   - **关键限制**：全部属于 **受控学术注册数据集（non-commercial gated registration）**，严禁绕过官网注册抓取或在公开 GitHub 仓库二次分发！且 Human3.6M 与 MPI-INF-3DHP 仅有 3D 骨架关节点而无测高仪身高真值，SMPL-X 拟合身高（RICH / EgoBody）存在 ~1–2 cm 网格拟合残差，评估时必须明确区分。
2. **UniqueData (HF) 与 Amazon BodyM 的互补角色**：
   - `UniqueData`（21 名带真实体测标签的真人全身 RGB 照片）是当前**无需人工审批即可在 Colab 合法拉取**的独立 `real_photo_mode_b` 实拍测试集（必须严格保持零训练泄露！）。
   - `Amazon BodyM`（2,505 名真人精确 3D 扫描 14 项体测真值，AWS Open Data CC BY-NC 4.0 公开免密读取）**不含原始 RGB 照片（仅有二值轮廓图）**，但它的 `train/measurements.csv`（2,018 人）极其适合用于合法推导无泄露的人类异速比例统计先验，支撑 Mode B 升级！
3. **当前实拍 Mode A 的诚实空白**：
   - 公开免注册数据集中，目前**尚无同时具备“真实 RGB 全身照 + 已知标定相机内参 + 场景内标准物理参照物（标尺/ArUco/棋盘格）+ 裸足测高仪真值”的零门槛开放集**。
   - 因此，在获得已注册学术多视角数据（RICH / EgoBody）或受控实拍标定集之前，本项目**严格拒绝将 `v0.3.0-experimental` 标记为 Production Ready**！

---

## 三、Phase 03 五层数据架构与防泄露工程实现

已在 [`heightvision_core/dataset/real_photo_dataset.py`](../heightvision_core/dataset/real_photo_dataset.py) 建立统一 `real_photo_dataset` 数据层与强校验器 `validate_real_photo_dataset_integrity()`：
1. 五层严格隔离：`real_photo_mode_a`、`real_photo_mode_b`、`real_photo_multiview`、`real_photo_occlusion`、`real_photo_unlabeled`；
2. **人物身份防泄露**：任一 `person_id` 严禁跨 `train / val / test` 出现；
3. **视频时序防泄露**：任一 `video_sequence_id` 的连续帧严禁随机拆分到 `train / val / test`；
4. **跨域零混算**：`synthetic_3d` 域记录不可进入 `real_photo_*`，`real_photo_unlabeled` 记录强制 `actual_height_cm = None`，绝不污染 MAE/RMSE。
