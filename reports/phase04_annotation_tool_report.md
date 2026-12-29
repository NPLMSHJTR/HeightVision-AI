# HeightVision AI — 人工像素标注工具与双人盲标协议报告 (`phase04_annotation_tool_report.md`)

## 一、核心能力总览（`HeightVisionAnnotationTool`）

代码位置：`heightvision_core/annotation/annotation_tool.py`

为解决 Phase 03 缺少独立人工像素真值（头顶、左右脚跟、左右脚尖、地面接触点、足底与遮挡轮廓）的问题，Phase 04 开发了全栈本地化标注体系，完整满足以下 13 项功能规范：

| 功能要求 | 实现位置与机制 |
|---|---|
| 图片缩放与平移 | 零依赖纯本地 HTML5 Canvas 标注工作台（`build_standalone_html_annotator`），支持 0.3×–12× 鼠标滚轮以光标为中心无损缩放 + 右键平移 |
| 精细像素定位 | 实时亚像素坐标 HUD 十字准星（精确至 `0.1 px`） |
| 多边形轮廓标注 | 支持人体实例轮廓 `contour_polygon` 与可见足底轮廓 `visible_sole_contour` 逐点绘制 |
| 人体实例选择 | 按 `(image_id, person_id)` 独立隔离每个人物实例与外接框 `instance_bbox` |
| 头顶与四足点+接地点 | 独立标注 `head_top`、`left_heel`、`right_heel`、`left_toe`、`right_toe`、`ground_contact` 六大物理位点 |
| 遮挡范围与不可见状态 | 支持 `OcclusionRegion` 多边形标注；**强制规则**：标为 `occluded` 或 `cropped_out_of_frame` 时自动清空 `(x, y)=None`，严禁虚构像素坐标或拿脚踝替代脚底 |
| 标注可信度与版本管理 | `AnnotationStore` 保留每次修改的不可变历史列表（`v1, v2, ...`）与 SHA-256 校验和 |
| 多标注员一致性对比 | `compare_annotators()` 计算逐关键点欧氏像素差（Mean / Median / P90 / P95 / Max / 归一化图高）、可见性一致率、**Cohen's κ**、轮廓多边形 **IoU / Dice**，并自动标记超过阈值的争议样本交由复核裁决 |
| CSV / JSON 导入导出 | `AnnotationStore.export_json()` / `import_json()` / `export_csv()` 全量字段可逆读写 |

---

## 二、头顶与脚部人工标注协议（零歧义规范）

1. **头顶 (`head_top`)**：人物真实头部及可见头发外轮廓最高点；若佩戴帽子/头盔须在 `notes` 与 `occlusion_regions` 标明，并优先在可辨识时标注帽子外顶与评估颅顶状态；若被画面上边缘裁切则标为 `cropped_out_of_frame`（不填坐标）。
2. **左右脚跟与左右脚尖 (`left/right_heel`, `left/right_toe`)**：必须定位鞋底/赤脚后跟与前掌外缘对应点；**严禁使用脚踝坐标代替脚底**；被遮挡时必须标为 `occluded`（`x=None, y=None`）。
3. **地面接触点 (`ground_contact`)**：人物承重着地足底与真实地平面的实际接触位置；单脚迈步或抬脚时只标记承重接地足；踩台阶/悬空时在 `notes` 明确记录非基准地面状态。
4. **双人盲标质量门禁**：两名标注员独立完成同一批样本后运行 `compare_annotators(adjudication_threshold_px=8.0)`；凡分歧 > 8 px 或可见性状态不一致的样本自动进入复核队列（`flagged_for_adjudication`），经第三人裁决后方可进入 `adjudicated_gold` 测试集。

---

## 三、诚实状态说明
- `HeightVisionAnnotationTool` 核心引擎、双人盲标一致性算法、版本化导入导出及本地离线 HTML5 交互工作台均已**实现并通过自动化单元测试验证**；
- 独立真人双盲人工像素真值数据集（建议 200+ 张，覆盖清晰站立与遮挡分层）仍需后续安排两名人工标注员基于本工具对已获知情同意的实拍照片实际点标完成，**本阶段绝不把模型自动输出或合成投影点伪装成“双人人工标注真值”**。
