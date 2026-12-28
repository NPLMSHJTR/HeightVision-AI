# HeightVision AI — Phase 01 测试数据集说明与合规档案

## 1. 公开计算机视觉数据集调研结论

完整结构化 JSON 档案见 [dataset_research_catalog.json](dataset_research_catalog.json)（由 `heightvision_core/dataset/catalog.py` 生成）。

| 数据集 | 主要任务 | 许可证 | 是否含真实物理身高真值 | 是否含相机标定内参 | 在 HeightVision 中的定位 |
|---|---|---|---|---|---|
| **COCO 2017** | 人体检测、实例分割、17点姿态 | 标注 CC BY 4.0；图像 Flickr ToS | **否** | 否 | 评估与优化人体检测/分割/骨骼关键点与遮挡鲁棒性，**严禁当作真实身高真值集** |
| **CrowdHuman** | 密集人群检测（全身/可见区/头部三框） | 学术非商用许可 | **否** | 否 | 验证高密度人群重叠、遮挡比例估计与全身完整性判断 |
| **Human3.6M** | 3D 姿态、4视角标定相机几何 | 学术研究许可（需机构申请） | **否**（3D骨骼不等同脱鞋测高仪真值） | **是** | 验证多视角 3D 三角测量几何与相机外参标定一致性 |
| **MPII Human Pose** | 16点 2D 姿态（含 `head_top` 标注） | Simplified BSD | **否** | 否 | 专项验证独立 `head_foot_localization` 模块的头顶定位像素误差 |
| **Open Images V7** | 600 类检测与分割（含门、鞋、帽、尺） | 标注 CC BY 4.0；图像 CC BY 2.0 | **否** | 否 | 辅助扩展参照物检测与穿鞋/戴帽状态分类 |

## 2. 独立真实身高测量数据集规范（12 项核心字段 + 零泄露隔离）

`heightvision_core/dataset/manager.py`（`HeightDatasetManager`）强制实现以下 12 项字段并支持 JSON 与 SQLite 双存储：

`image_id`、`person_id`、`actual_height_cm`、`camera_distance`、`camera_height`、`camera_angle`、`reference_object`、`reference_size`、`body_pose`、`occlusion_level`、`image_resolution`、`measurement_condition`，并附加 `data_source`、`license`、`annotation_basis`、`split`。

**强约束保障（均由 `pytest` 自动验证）**：
1. 无法真实获得的字段允许为 `null`，**严禁编造标注**。
2. `validate_no_person_leakage()` 严格禁止同一 `person_id` 同时出现在 `train / val / test` 中，违者直接抛出 `DataLeakageError`。
3. `HeightEvaluationEngine` 自动过滤所有 `actual_height_cm == null` 的图片，绝不将无标签照片计入 MAE/RMSE。

## 3. Phase 01 实测基准分区说明

- **分区 A（无标签真实公开照片）**：Ultralytics/COCO 官方公开街景与运动人像（`bus.jpg`、`zidane.jpg`），`actual_height_cm = null`，仅用于真实人物检测、分割、姿态、遮挡/裁切拒识及多人相对高度告警验证。
- **分区 B（3D 针孔相机精确投影标定基准）**：从真实照片中提取真实人体轮廓与纹理，按精确针孔相机成像方程 $u = K[R|t]X$ 投射到带建筑竖直线与地面网格的 3D 透视空间中，并配对精确 3D 投影的 A4 纸、1m 标尺、棋盘格、门框参照物，覆盖水平、10° 俯仰、50% 深度差、多人不同深度、无参照物、脚部遮挡与头部裁切共 14 组 15 人次，清晰标注 `annotation_basis = "exact_3d_pinhole_camera_projection"`。
- **后续真实采集合并接口**：用户实拍带卷尺/测高仪实测真值的照片，只需填入 `HeightDatasetRecord` 并设置 `annotation_basis = "stadiometer_tape_measurement"`，即可无缝复用同一套隔离划分与评测模块。
