# HeightVision AI — 真实摄影 Mode A 与多视角公开数据集深度审计报告 (`phase04_real_mode_a_dataset_report.md`)

> 科学诚信声明：本报告基于 Phase 04 实际联网检索与许可证核查结果撰写。**对于需学术审批、不公开原图或缺少独立测高仪真值的数据集，一律如实标注阻塞原因，绝不将 SMPL 推断身高或合成 3D 渲染图伪装为真实摄影 Mode A 物理身高真值。**

---

## 一、核心审计结论（为什么公开实拍 Mode A 至今仍是行业稀缺瓶颈）

在 Phase 03（14 个数据集）基础上，Phase 04 进一步扩展审计了 **18 个公开视觉、人体测量与多视角数据集**，核查核心四要件：
**(1) 真实摄影 RGB 图像 + (2) 独立物理测高仪真值 + (3) 相机标定内/外参或画面物理参照物 + (4) 免人工审批可直接合法下载评测**。

**诚实审计结论**：
- **目前全球公开免审批资源中，同时满足全部 4 项要件的真实摄影 Mode A 数据集仍为 `0` 个**；
- 现有主流数据集天然分裂为三类孤岛：
  1. **有真实测高仪身高 + 真实 RGB，但无相机内参/物理参照物（仅适于 Mode B）**：`UniqueData/body-measurements-dataset`（21 名公开真人正面照，CC BY-NC-ND 4.0）、`Amazon BodyM`（2,505 人公开轮廓图与 14 项实测体围，AWS Open Data，非彩色自然 RGB 场景）；
  2. **有真实摄影 RGB + 真实标定相机内外参（米制绝对尺度），但无独立测高仪身高（仅有 SMPL-X 网格或 3D 动捕关节点，适用于 Mode C 几何验证而非 Mode A 测高仪误差宣称）**：`RICH`、`EgoBody`、`Human3.6M`、`MPI-INF-3DHP`、`FIT3D`、`Hi4D`、`DNA-Rendering`、`AIST++`、`EPFL Campus / TUM Shelf`；
  3. **有真实摄影 RGB + 测高仪真值 + 深度/参照物，但严格受邮件/学术门户审批或未公开原图**：`Depth2Height`（2,136 张 Kinect RGB-D，14 名志愿者，需发邮件申请）、`SHAPY-HBW`（MPI 门户学术注册）、`AnthroVision`（儿科临床，受限）、`sbarrington/height_weight_estimation_data`（UC Berkeley *Nature Scientific Reports* 走廊门框/参照物研究，GitHub 仅公开 58 人 1,145 条估计对比 CSV，**因受试者隐私不分发原始照片**）。

---

## 二、重点数据集五类高度概念与合规性逐项审计表

| 数据集 | 真实 RGB | 高度真值类别（严格区分5类） | 相机内/外参 | 物理参照物 | 绝对尺度来源 | 许可证与获取门槛 | 可否用于本项目 Mode A / B / C |
|---|---|---|---|---|---|---|---|
| **RICH** (MPI-IS) | 是 (4K 多视角) | **#2 SMPL-X 扫描网格**（非独立测高仪标定表） | 有 (`K, R, t`) | 3D 场景扫描 | 激光场景扫描 (m) | 学术非商注册审批 (`rich.is.tue.mpg.de`)，禁二次分发 | 审批后可用于 **Mode C / 几何验证**（须注明网格真值非测高仪） |
| **EgoBody** (ETH) | 是 (Kinect + HoloLens) | **#2 SMPL-X 拟合**（非独立测高仪） | 有 (`Color.json`) | 标定室内场景 | RGB-D / 标定外参 (m) | CC BY-NC-SA 4.0 变体 + 官网签协议 (`egobody.inf.ethz.ch`) | 审批后可用于 **Mode C / RGB-D 深度验证** |
| **Human3.6M** (IMAR) | 是 (4 视角) | **#3 动捕 3D 关节点**（缺颅顶/鞋底） | 有 (`K, R, t, dist`) | 动捕室标定 | Vicon 光学动捕 (mm) | 严格学术机构邮箱审批 (`vision.imar.ro`) | 审批后仅用于 **Mode C 骨骼三角验证**，禁当身高真值 |
| **MPI-INF-3DHP** | 是 (14 视角) | **#3 无标记 3D 关节点** | 有 (`K, R, t, dist`) | 绿幕/多视角标定 | 多相机标定 (mm) | 官网签非商研究协议 (`gvv.mpi-inf.mpg.de`) | 审批后用于 **多视角几何验证** |
| **FIT3D** (IMAR) | 是 (4 RGB + 12 Vicon) | **#2 GHUM/SMPL-X + #3 3D 关键点** | 有 | Vicon 标定 | 光学动捕 (m) | 官网非商注册 (`fit3d.imar.ro`) | 审批后可用于 **复杂运动姿态 Mode C** |
| **Hi4D** (ETH) | 是 (多视角) | **#2 4D 扫描纹理网格 + SMPL** | 有 | 多相机棚 | 4D 扫描标定 (m) | 需机构邮箱申请 (`ait.ethz.ch/Hi4D`) | 审批后可用于 **近距离双人遮挡测试** |
| **AIST++** (Google) | 视频须遵 AIST 协议 | **#3 多视角 3D 关节点 (CC BY 4.0)** | **公开 JSON (`K, R, t`)** | 9 相机棚 | 标定多视角 (cm) | 标注 CC BY 4.0，原视频遵 AIST 条款 (`google.github.io/aistplusplus_dataset`) | **可直接用于 Mode C 相机外参/三角测量管线验证**（禁当测高仪身高） |
| **EPFL Campus / TUM Shelf** | 是 (3 / 5 视角) | **#3 多人 3D 骨架关节点** | **公开 JSON (`K, R, t`)** | 室外/室内标定 | 标定多相机 (m) | 学术研究开放 (`epfl.ch/labs/cvlab`) | **可用于 Mode C 多人跨视角遮挡与极线匹配验证**（禁当测高仪身高） |
| **Depth2Height** (CVPR) | 是 (Kinect RGB-D) | **#1 真实测高仪身高** (14 人, 158–184 cm) | 含深度传感器 | Kinect 深度 | 深度传感器 (m) | 无直链，须邮件联系作者 (`depth2height.github.io`) | 申请获批后可作为 **RGB-D 标定身高对照集** |
| **SHAPY / HBW** (MPI) | 是 (自然实拍) | **#1/#2 3D 全身扫描体测身高** | 无标定相机 | 无 | 3D 人体扫描 (m) | MPI 非商研究注册 (`shapy.is.tue.mpg.de`) | 审批后极适合 **Mode B 跨人群泛化验证** |
| **sbarrington (UC Berkeley)** | **不公开原图** | **#1 真实测量身高** (58 人, 走廊门框/参照物) | 无原图 | 门框/标定物（仅 CSV） | 实测 (cm) | GitHub 公开 CSV（仅作人类/专家误差基线参考） | 不可运行视觉管线，仅作 **人机误差对标参考** |
| **UniqueData (HF)** | **是 (直接公开)** | **#1 真实实测身高 + 14 项体围** (21 人) | 无相机内参 | 无参照物 | 独立体测 (cm) | CC BY-NC-ND 4.0，禁二次分发原图 | **已接入 Domain 3 真实摄影 Mode B 独立评测** |
| **Amazon BodyM** | 仅黑白剪影（非 RGB） | **#1 3D 扫描体测真值** (`2,505` 人) | 无自然相机 | 无 | 3D 扫描 (cm) | AWS Open Data 公开研究 | **已接入 Mode B 训练集先验对齐（零测试集泄露）** |
| **AnthroVision** | 是 (儿科多视角) | **#1 临床实测身高** (2,100+ 儿童) | 无公开直链 | 部分临床标尺 | 临床测高仪 (cm) | 学术/临床受控审批 | 明确警示 **不可将成人 Mode B 比例直接应用于儿童** |

---

## 三、Phase 04 务实推进策略（拒绝造假，双轨并行）

鉴于公开免审批的真实摄影 Mode A 数据集确实为 `n=0`，Phase 04 严格采取**双轨合规推进策略**：
1. **轨道 A（可立即可执行的工程闭环）**：
   - 完整落地 `data/ground_truth_schema.json`（18 字段标准规范）与 `heightvision_core/dataset/ground_truth_capture.py`（自采标定板生成、内参标定、地面平整与采集质检、隐私本地化校验）；
   - 在 Colab T4 上对 **真实标定多视角相机几何（Mode C）** 开展包含同步误差、不同焦距、局部遮挡与无尺度 SfM 拒识的全面验证，并对 **`UniqueData` 真实摄影 Mode B** 开展多维误差分解与 5 模型 person-isolated 对照；
2. **轨道 B（透明列出真实阻塞项与下一步采集动作）**：
   - 如实报告 Domain 2 `real_photo_mode_a` 仍待受试者知情同意的 30–50 人本地实拍采集（使用本阶段交付的 `GroundTruthCaptureKit`）或 `RICH`/`EgoBody`/`Depth2Height` 学术门户人工审批，**绝不拿合成 3D 或 SMPL 网格冒充实拍测高仪 Mode A 成绩**。
