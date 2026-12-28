# HeightVision AI — Phase 02.2 公开真实摄影身高数据集调研报告

> **核心合规与科学诚信原则**：  
> 1. 严禁将只有人体照片、没有真实物理身高真值的数据集（COCO、CrowdHuman、MPII、Open Images）或明星网传自报身高数据集（VIP_attribute）当作真实身高测量精度测试集；  
> 2. 严禁将仅含二值轮廓、无原始 RGB 照片的数据集（BodyM）冒充端到端 RGB 视觉测量精度；  
> 3. 所有真实摄影样本强制归入独立 `F_real_photo_domain`（`data_domain = "real_photo"`）评测分层，**绝不与合成 3D 针孔投影数据（`E_synthetic_3d_pinhole_domain`）混合计算 MAE/RMSE**，且进一步区分 **Mode A（有可靠标定/参照物）** 与 **Mode B（无参照物 AI 视觉估算）**。

---

## 一、11 个公开数据集全景调研矩阵

| 数据集 | 授权协议 | 下载方式 | 模态与规模 | 真实身高真值 (cm) | 相机标定内参/外参 | 画面内标准参照物 | 人物身份 (`person_id`) | HeightVision 允许用途 |
|---|---|---|---|---|---|---|---|---|
| **[UniqueData/body-measurements-dataset](https://huggingface.co/datasets/UniqueData/body-measurements-dataset)** | `CC BY-NC-ND 4.0`（HF 公开样板；全量商用） | **公开直下**（Hugging Face） | 315 条真人正/侧全身照 + 卷尺测量证明照 + JSON | **有**（卷尺实测身高 + 14 项体围） | **无** | **无** | **有**（按受试者目录分） | **`real_photo` Mode B（无参照物 AI 估算）& 实拍头脚/分割/姿态独立评测**（不可宣称 Mode A 标定精度） |
| **[SHAPY / HBW](https://shapy.is.tue.mpg.de/)** | MPI-IS / ETH 非商用科研许可 | 需学术注册审核 | 验证集 10 人 / 781 张野生实拍 + 3D 体扫真值；测试集 25 人 / 1762 张（真值封闭评测） | **有**（3D 扫描真实物理身高） | **无** | **无** | **有** | 野生实拍 Mode B 身高与体型基准（需注册获取） |
| **[Amazon BodyM](https://registry.opendata.aws/bodym/)** | `CC BY-NC 4.0`（AWS Open Data） | **公开直下**（AWS S3 免密） | 2,505 名真人、8,978 张正/侧**二值轮廓图** | **有**（真实体测身高 + 14 项体围） | **无** | **无** | **有** | **仅限轮廓比例先验建模**（无原始 RGB 照片，**禁止**算入端到端 RGB 检测/姿态/标定精度） |
| **[Barrington & Farid (2022)](https://github.com/sbarrington/height_weight_estimation_data)** | GitHub 仓未声明 SPDX | 仅公开 CSV（无照片） | 1,145 图、58 人的门框/标定棚/无参照棚误差对比表 | 有（CSV 真值） | 无 | 论文有（图未公开） | 有 | **仅作文献人类专家/AI 误差参照**（经源码核实，因隐私限制原始照片未公开托管） |
| **[EgoBody](https://egobody.inf.ethz.ch/)** | ETH 非商用科研许可 | 需学术注册审核 | 36 人、125 序列、多视角标定 Kinect RGB-D + HoloLens | **有**（多视角深度融合米制 SMPL-X） | **有**（完整内外参） | 无 | **有** | **Mode C 多视角 3D 三角测量 & 公制深度实拍验证**（需注册） |
| **[RICH](https://rich.is.tue.mpg.de/)** | MPI 非商用科研许可 | 需学术注册审核 | 22 人、142 组 4K 真实室内外多视角 + 3D 场景扫描 + 地面接触标注 | **有**（3D 体扫米制真值） | **有**（完整内外参） | 无 | **有** | **真实地面接触校验 + 多视角 3D 标定实拍顶级基准**（需注册） |
| **[FIT3D](https://fit3d.imar.ro/)** | IMAR 学术非商用许可 | 需学术注册审核 | 13 人、4 路标定 RGB + 12 路 Vicon 动捕 | **有**（Vicon / SMPL-X 米制真值） | **有**（4 路内外参） | 无 | **有** | 室内多视角标定与非站立运动姿态拒识验证（需注册） |
| **[3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/)** | MPI 非商用科研许可 | 需学术注册审核 | 60 序列、7 名演员，移动相机实拍 + IMU | 间接（SMPL 拟合米制身高） | **有**（逐帧内参） | 无 | **有** | 室外动态相机几何与姿态辅助验证（演员人数少，非测高仪真值） |
| **[Depth2Height](https://depth2height.github.io/)** | 学术非商用许可 | 需项目页申请 | >2,100 帧 Kinect RGB-D、10 种姿态（158–184 cm） | **有**（实测身高） | **有**（Kinect 内参） | 无 | **有** | RGB-D 深度估计与多姿态身高回归对照 |
| **VIP_attribute** | 学术非商用 | 学术申请 | ~1,026 张明星网络肖像 | **否**（明星网传自报身高，失真严重） | 无 | 无 | 有 | **明确排除！** 多为非全身照且标签不可信，禁止作为测高真值 |
| **COCO / CrowdHuman / MPII / Open Images** | CC BY 4.0 / BSD 等 | **公开直下** | 百万级真实 RGB 图像 | **否** | **否** | 部分含门/尺类别 | 否 | **仅用于检测/分割/关键点/异常拒识测试，严格排除出 MAE/RMSE** |

---

## 二、关键调研结论（为什么当前开源界缺少“一站式”单图物理标定测高真值集）

1. **真实 RGB 全身照 + 实测身高（cm）+ 相机标定内参/已知物理参照物** 三者同时具备且允许免注册公开直下的数据集，在当前公开学术界几乎为空白（隐私合规 + 摄影测量标定成本极高）。
2. **近期可直接落地的实拍验证分层路径**：
   - **立即可在 Colab 拉取验证（免注册公开）**：尝试拉取 Hugging Face 上的 **`UniqueData/body-measurements-dataset`** 公开样本，筛选完整站立正面/侧面真人照片，按 `person_id` 去重后纳入独立 **`F_real_photo_domain` → `mode_b_ai_visual_estimation`** 分层实测（诚实检验真实摄影下的检测、分割、头脚定位、无标定自动降级与 Mode B 视觉估算误差，绝不冒充 Mode A 物理标定精度）。
   - **中期高精度标定实拍补齐**：① 向 ETH/MPI 申请学术注册接入 **RICH / EgoBody / SHAPY-HBW**；② 采集项目自有、带 **卷尺/测高仪实测身高 + 画面内 1m 标尺/A4 纸/标准门框 + 棋盘格相机标定** 的脱敏实拍验证集（严格私有隔离，绝不泄露个人隐私）。

> 结构化机器可读调研档案由 `heightvision_core/dataset/real_photo_catalog.py` 导出并受自动化单元测试校验。
