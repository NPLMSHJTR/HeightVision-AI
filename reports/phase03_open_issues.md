# HeightVision AI — Phase 03 尚未解决的问题与下阶段攻关清单 (`phase03_open_issues.md`)

> 坚持工程透明与科学诚信：明确列出当前所有未达标项、阻塞原因与真实改进路径，**本版本定级 `v0.3.0-experimental`，非 Production Ready**。

| 编号 | 未解决问题 / 局限 | 当前实测表现 | 根本原因 | 下阶段（Phase 04）建议方案 |
|---|---|---|---|---|
| **OI-01** | **真实摄影 Mode A 实拍标定集为空 (`n=0`)** | `2_real_photo_mode_a` 无可用公开免注册样本 | 公开零门槛数据集缺少“真 RGB + 标定相机内参 + 场景标准参照物 + 测高仪身高真值”四合一数据；RICH / EgoBody / Human3.6M 均需人工学术审批 | 1. 走正规学术通道注册接入 RICH / EgoBody；2. 按本地隐私受控协议采集 30–50 人棋盘格+1m标尺/ArUco 真实标定集（不上传公开库） |
| **OI-02** | **头顶与脚底定位全体 P95 尚未达到 ≤10 px** | 1280×960 全体头顶 P95=`61.224 px`（中位 `16.515 px`），脚底 P95=`53.409 px`（中位 `11.403 px`） | 极端裁切（`t08`/`t09`）、重遮挡（`t07`）与坐姿（`t_groupE`）拉高全体 P95；同时缺少带手工标注 `heel` / `toe` 像素真值的独立评测集 | 1. 建立 200+ 张人工双盲标注的头顶/足跟/脚尖像素真值评测集；2. 引入专门的头部发际/颅顶分割微调头 |
| **OI-03** | **真实摄影 Mode B 仍受人群均值与单目尺度模糊限制** | UniqueData 21 人 MAE=`9.33–9.70 cm`，残余偏差 `+6.6–7.1 cm`，区间宽 `~40 cm` | 单张无参照物照片存在不可消除的物理尺度模糊（H ∝ Z/f），且不同地区/性别分布均值不同 | 保持 `LOW_CONFIDENCE_ESTIMATE` 定位；若允许用户可选输入鞋码/门框/常见物体或两张不同角度照片，优先引导升级至 Mode A / Mode C |
| **OI-04** | **正面微斜足部偶发高跟鞋分类误报** | UniqueData 21 人中 `sneaker_flat=12`, `high_heel=9` | 部分半斜角站姿在 2D 投影下足弓斜率偏大，仅靠关键点几何难以与细跟高跟鞋完全区分 | 增加足部局部图像纹理/鞋跟外观分类头，而非仅依赖 2D 关键点斜率 |
| **OI-05** | **Windows 本地环境 ONNX Runtime CUDA EP 与 TensorRT 尚未默认预装** | 本地 RTX 4060 PyTorch CUDA 12.6 / FP16 正常，但 `onnxruntime-gpu` CUDA EP 未安装 | Windows 本地 CUDA/cuDNN DLL 路径与 pip `onnxruntime-gpu` 版本强耦合 | 在 `docs/WINDOWS_DEPLOYMENT.md` 提供精确匹配的 CUDA 12.x + `onnxruntime-gpu` 安装校验脚本；`UnifiedInferenceScheduler` 已自动守护防退化 |
| **OI-06** | **重度遮挡样本 `t07_partial_occlusion` 误差 8.02 cm** | 测量通过但误差 `+8.02 cm`，区间未覆盖 | 膝下遮挡物使脚底掩码偏移 `77.7 px`，尚未自动触发重度遮挡拒识或扩大不确定度 | 在 `FootLocalizationEngine` 中对膝下掩码断裂/遮挡物接触边缘增加遮挡惩罚与不确定度放大 |
