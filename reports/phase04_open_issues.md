# HeightVision AI — Phase 04 尚未解决的问题与阻塞清单 (`phase04_open_issues.md`)

> 科学诚信声明：本版本严格发布为 **`v0.4.0-experimental`**，**非 Production Ready**。以下 7 项未达标项与真实阻塞原因全部如实登记：

| 编号 | 问题 / 阻塞项 | 当前实测表现 | 根因分析 | 后续解决路径 |
|---|---|---|---|---|
| **OI-01** | **Domain 2 真实摄影 Mode A 标定集仍为 `n=0`** | 公开免审批实拍测高仪+标定数据集仍为 0 | 公开研究集（RICH/EgoBody/Depth2Height/SHAPY-HBW）均需机构审批或仅有 SMPL 网格非测高仪真值 | 使用本阶段已交付的 `GroundTruthCaptureKit` + `ground_truth_schema.json` 按隐私协议本地采集 30–50 名知情同意真人实拍标定集，或等待学术门户审批 |
| **OI-02** | **独立双人人工头顶/脚跟/脚尖标注集尚待人工点标** | 工具与一致性协议已完成，但真实人工点标样本待采 | 需两名人工标注员在本地对真人照片独立盲标，不可用模型伪造 | 启动 200+ 张双盲人工标注任务，计算实拍环境下的头顶/足跟/脚尖 P95 |
| **OI-03** | **头顶与脚底定位 P95 尚未达到 ≤ 10 px** | `1280×960` Group A 头顶 P95=`17.136 px`、脚底 P95=`41.853 px`（全体 `61.22 / 53.41 px`） | 头发边界、鞋底外缘与掩码分辨率误差仍高于 10 px 门槛 | 基于双盲人工像素真值集微调头部发际与足底外缘精修头 |
| **OI-04B** | **正面鞋型判别将多数平底鞋归入 `platform_thick_sole`** | `UniqueData` 高跟误报已从 `9/21` 降至 **`2/21`**，但 `platform_thick_sole` 占 `16/21` | 正面视角脚踝到前掌底缘的 2D 透视投影拉大了 `drop_ratio` | 引入专门的鞋底局部外观纹理分类头，结合视角俯仰补偿 `drop_ratio` 阈值 |
| **OI-05** | **Colab 默认预装 CPU `onnxruntime` 覆盖 `onnxruntime-gpu`** | 本轮 T4 实测 `onnxruntime_cuda_ep = False`（延时 `720.8 ms` vs Phase 03 CUDA EP `523.97 ms`） | Colab 预装 CPU 版 `onnxruntime` 未先 `uninstall` 即安装 `onnxruntime-gpu` | 已在 `scripts/build_phase04_notebooks.py` 首行加入 `pip uninstall -y onnxruntime` 防止静默退化，且代码诚实上报 `CPUExecutionProvider` |
| **OI-06B** | **双相机共极面平行运动不可仅凭重投影检测 (`mv08`)** | `mv08_2cam_severe_motion_reject` 未被 2 视角重投影拦截（误差 `+11.79 cm`） | 2 视角下沿基线方向位移仍在极平面内，物理上等价于深度平移 | 真实多视角部署强制启用硬件时间同步（`timestamp_ms` 校验）或 ≥ 3 台非共线相机 |
| **OI-07** | **Colab 首轮运行中 `rel_eng.evaluate` 遗漏完整 8 维入参** | `PHASE04_FINAL_RESULTS.json` 中 `reliability_test_pairs` 误记为 `0.22` | Notebook 评测循环未传入 `art.segs/poses/head_feet/reference/geometry/depths` | 已在 `scripts/build_phase04_notebooks.py` 修复完整传参并通过 64/64 单元测试验证 |
