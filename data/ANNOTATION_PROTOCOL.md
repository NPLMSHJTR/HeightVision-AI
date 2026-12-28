# HeightVision AI — 独立人工标注协议与真值采集规范 (Phase 02)

为确保不同标注员在检测、分割、头顶定位、脚底定位和参照物标注上使用完全一致的几何定义，特制定以下强制协议。

## 1. 头顶标注定义 (`head_top_xy` vs `hair_outer_top_xy`)
- **`hair_outer_top_xy`（外轮廓顶点）**：图像中头发或帽子最外缘轮廓的最高像素点（仅用于外轮廓分割与发厚/帽高分析）。
- **`head_top_xy`（真实颅顶顶点 — 身高测算基准）**：
  1. 沿双耳连线垂直中线向上延伸至颅骨最高穹窿点。
  2. 普通短发：从头发外缘向下内收约 `0.8–1.5 cm`（或依眼-耳-肩解剖比例估计）。
  3. 蓬松卷发 / 丸子头 / 帽子：严禁标在发顶或帽檐最高处，必须标在推断颅骨顶面位置，并在属性字段中标记 `hat_detected=true` 或 `hair_volume=high`。
  4. 若头顶被画面裁切或前景遮挡：必须标为 `null` 并设置 `head_occluded=true`，禁止猜测不可见区域。

## 2. 脚底标注定义 (`left_foot_xy`, `right_foot_xy`, `foot_bottom_xy`)
- **严禁将脚踝（Ankle）作为脚底真值！**
- **`left_foot_xy` / `right_foot_xy`**：分别标注左、右足鞋底（或赤脚足底）与支撑地面的**真实接触中心点**（鞋跟后缘与前掌接地面的中点底部边缘，排除地面投射阴影！）。
- **`foot_bottom_xy`**：双脚自然平踩同一水平面时取双脚接地点连线中点；若前后迈步，以承重主足接地点为主并标记 `stance=stride`。
- 若鞋底穿厚底鞋/高跟鞋，需额外记录 `shoes_detected=true` 及实测鞋底厚度（cm），明确区分「含鞋身高」与「脱鞋净身高」。
- 若双脚被裁切或完全遮挡，必须标为 `null` 并标记 `feet_occluded=true`。

## 3. 人体分割标注 (`person_mask`)
- 精细勾勒头发外缘、躯干、四肢及鞋底边缘，**严格排除地面阴影、手持大型道具、背包突出部与背景杂物**。
- 宽松大衣/裙摆需在备注字段标记 `loose_clothing=true`。

## 4. 参照物四角标注 (`reference_corners_xy`)
- 按顺时针顺序精确标注 4 个角点：`[Top-Left, Top-Right, Bottom-Right, Bottom-Left]`。
- 棋盘格必须同时记录**实测单格边长（cm）**及内角点行列数 `(cols, rows)`，禁止不填格距。
- 必须记录参照物是否与待测人物处于同一深度平面（`coplanar_with_person: true/false`）以及是否落地直立（`grounded_on_floor: true/false`）。

## 5. 数据域隔离与防泄露原则
- `data_domain` 必须明确填写以下三类之一并分域评测：`real_photo`、`synthetic`、`calibrated_3d_pinhole_projection`。
- 同一受试者（`person_id`）的全部照片只能归属 `train`、`val` 或 `test` 之一，由 `HeightDatasetManager.validate_no_person_leakage()` 强制校验。
