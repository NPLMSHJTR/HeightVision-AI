"""Interactive Experimental Workbench (Gradio) for HeightVision AI Phase 01.

Runs identically on Google Colab (with public share link) or Local GPU workstation.
Zero fake data — every output, overlay, chart, telemetry readout, and PDF comes
from live HeightVisionPipeline execution.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from heightvision_core.pipeline import HeightVisionPipeline, PipelineArtifacts
from heightvision_core.visualization.pdf_report import generate_measurement_pdf
from heightvision_core.visualization.renderer import (
    LayerConfig,
    render_multi_person_chart,
    render_multilayer_overlay,
    render_perspective_comparison,
)


def build_gradio_workbench():
    """Construct and return a Gradio Blocks app unifying all Phase 01 controls & displays."""
    import gradio as gr

    state_cache: Dict[str, Any] = {"pipeline": None, "key": None, "last_image": None, "last_artifacts": None}

    def _get_pipeline(det_m: str, seg_m: str, pose_m: str, dep_m: str, rt_mode: str) -> HeightVisionPipeline:
        key = (det_m, seg_m, pose_m, dep_m, rt_mode)
        if state_cache["pipeline"] is None or state_cache["key"] != key:
            state_cache["pipeline"] = HeightVisionPipeline(
                detector_model=det_m,
                segmenter_model=seg_m,
                pose_model=pose_m,
                depth_model=dep_m,
                runtime_mode=rt_mode,
                allow_fallback=True,
            )
            state_cache["key"] = key
        return state_cache["pipeline"]

    def run_analysis(
        img_rgb: Optional[np.ndarray],
        runtime_mode: str,
        det_model: str,
        seg_model: str,
        pose_model: str,
        depth_model: str,
        meas_mode: str,
        use_manual_ref: bool,
        ref_type: str,
        ref_h_cm: float,
        ref_w_cm: float,
        ref_box_csv: str,
        l_orig: bool,
        l_bbox: bool,
        l_mask: bool,
        l_skel: bool,
        l_hf: bool,
        l_meas: bool,
        l_ref: bool,
        l_persp: bool,
        adj_person_id: str,
        adj_head_xy: str,
        adj_lfoot_xy: str,
        adj_rfoot_xy: str,
    ):
        if img_rgb is None:
            return None, None, None, "请先上传图片。", "{}", None

        image_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        pipe = _get_pipeline(det_model, seg_model, pose_model, depth_model, runtime_mode)

        user_ref = None
        if use_manual_ref and ref_box_csv.strip():
            vals = [float(x.strip()) for x in ref_box_csv.split(",")]
            if len(vals) == 4:
                user_ref = {
                    "object_type": ref_type,
                    "bbox_xyxy": vals,
                    "known_height_cm": ref_h_cm if ref_h_cm > 0 else None,
                    "known_width_cm": ref_w_cm if ref_w_cm > 0 else None,
                }

        manual_overrides = None
        if adj_person_id.strip() and (adj_head_xy.strip() or adj_lfoot_xy.strip() or adj_rfoot_xy.strip()):
            ov: Dict[str, Any] = {}
            for key_name, raw_s in [("head_top", adj_head_xy), ("left_foot", adj_lfoot_xy), ("right_foot", adj_rfoot_xy)]:
                if raw_s.strip():
                    parts = [float(v.strip()) for v in raw_s.split(",")]
                    if len(parts) == 2:
                        ov[key_name] = parts
            if ov:
                manual_overrides = {adj_person_id.strip(): ov}

        artifacts = pipe.analyze_with_artifacts(
            image_bgr=image_bgr,
            image_id="workbench_upload",
            user_reference=user_ref,
            requested_mode=meas_mode,
            manual_overrides=manual_overrides,
        )
        state_cache["last_image"] = image_bgr
        state_cache["last_artifacts"] = artifacts

        layers = LayerConfig(
            show_original=l_orig,
            show_bbox=l_bbox,
            show_mask=l_mask,
            show_skeleton=l_skel,
            show_head_foot=l_hf,
            show_measurement=l_meas,
            show_reference=l_ref,
            show_perspective=l_persp,
        )
        ov_rgb = cv2.cvtColor(render_multilayer_overlay(image_bgr, artifacts, layers), cv2.COLOR_BGR2RGB)
        persp_rgb = cv2.cvtColor(render_perspective_comparison(image_bgr, artifacts), cv2.COLOR_BGR2RGB)
        chart_rgb = cv2.cvtColor(
            render_multi_person_chart(artifacts.frame_result.multi_person_comparison or {}), cv2.COLOR_BGR2RGB
        )

        # Build concise Markdown summary for right panel
        fr = artifacts.frame_result
        md_lines = [f"### 检测人数: {len(fr.persons)} | 总耗时: {fr.total_processing_time_ms:.1f} ms"]
        for p in fr.persons:
            q = p.measurement_quality or {}
            h_disp = f"**{p.estimated_height_cm:.2f} cm**" if p.estimated_height_cm is not None else "**拒绝测量**"
            iv_disp = f"{p.prediction_interval_cm}" if p.prediction_interval_cm else "N/A"
            md_lines.append(
                f"- **{p.person_id}** | 模式: `{p.measurement_mode}` | 身高: {h_disp} | 区间: {iv_disp} | "
                f"可信度: `{q.get('grade_zh', '未知')}` ({p.confidence})"
            )
            md_lines.append(f"  - 依据: {p.calibration_basis}")
            if p.ai_estimation_disclaimer:
                md_lines.append(f"  - ⚠️ {p.ai_estimation_disclaimer}")
            if p.warnings:
                md_lines.append(f"  - 提示: {'；'.join(p.warnings[:3])}")

        tel = fr.runtime_telemetry
        md_lines.append(
            f"\n**运行状态**: `{tel.get('runtime_mode')}` | GPU: `{tel.get('gpu_name') or 'CPU'}` | "
            f"分阶段耗时(ms): `{tel.get('stage_latency_ms')}`"
        )

        tmp_pdf = Path(tempfile.gettempdir()) / "heightvision_workbench_report.pdf"
        generate_measurement_pdf(image_bgr, artifacts, tmp_pdf)

        return (
            ov_rgb,
            persp_rgb,
            chart_rgb,
            "\n".join(md_lines),
            json.dumps(fr.to_dict(), ensure_ascii=False, indent=2),
            str(tmp_pdf),
        )

    with gr.Blocks(title="HeightVision AI — Phase 01 Experimental Workbench") as demo:
        gr.Markdown("# HeightVision AI — Phase 01 专业级 AI 身高测量算法实验工作台")
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(type="numpy", label="上传待测图片")
                runtime_mode = gr.Radio(["colab_cloud_gpu", "local_gpu"], value="colab_cloud_gpu", label="运行模式 (云端/本地)")
                det_model = gr.Dropdown(["yolo11n", "yolo11m", "rtdetr_l", "opencv_hog"], value="yolo11n", label="人体检测模型")
                seg_model = gr.Dropdown(["yolo11n_seg", "yolo11m_seg", "sam2_t", "sam2_b", "grabcut_fallback"], value="yolo11n_seg", label="人体分割模型")
                pose_model = gr.Dropdown(["yolo11n_pose", "yolo11m_pose", "rtmpose_m", "vitpose_base"], value="yolo11n_pose", label="骨骼姿态模型")
                depth_model = gr.Dropdown(["depth_anything_v2_small", "depth_anything_v2_base", "geometric_ground_depth"], value="depth_anything_v2_small", label="深度估计模型")
                meas_mode = gr.Radio(["auto", "reference_calibrated", "ai_visual_estimation"], value="auto", label="测量模式")

                with gr.Accordion("参照物管理 (可选人工标注)", open=False):
                    use_ref = gr.Checkbox(False, label="启用手动参照物框")
                    ref_type = gr.Dropdown(["a4_paper", "bank_card", "door_frame", "ruler_100cm", "ruler_30cm", "custom"], value="a4_paper", label="参照物类型")
                    ref_h = gr.Number(29.7, label="已知高度 (cm)")
                    ref_w = gr.Number(21.0, label="已知宽度 (cm)")
                    ref_box = gr.Textbox("", label="参照物框 x1,y1,x2,y2 (px)")

                with gr.Accordion("图层显示控制 (6+2 独立图层)", open=True):
                    l_orig = gr.Checkbox(True, label="1. 原始图片")
                    l_bbox = gr.Checkbox(True, label="2. 人体检测框")
                    l_mask = gr.Checkbox(True, label="3. 人体分割蒙版")
                    l_skel = gr.Checkbox(True, label="4. 骨骼关键点")
                    l_hf = gr.Checkbox(True, label="5. 头顶与脚底定位")
                    l_meas = gr.Checkbox(True, label="6. 最终身高测量线")
                    l_ref = gr.Checkbox(True, label="参照物标注")
                    l_persp = gr.Checkbox(False, label="透视辅助线与地平线")

                with gr.Accordion("人工修正关键点 (重新执行测量)", open=False):
                    adj_pid = gr.Textbox("person_001", label="待修正人物 ID")
                    adj_head = gr.Textbox("", label="手动头顶坐标 x,y")
                    adj_lf = gr.Textbox("", label="手动左脚底坐标 x,y")
                    adj_rf = gr.Textbox("", label="手动右脚底坐标 x,y")

                run_btn = gr.Button("执行 AI 视觉测量", variant="primary")

            with gr.Column(scale=2):
                out_overlay = gr.Image(label="多层叠加分析视图")
                with gr.Tabs():
                    with gr.Tab("测量结果与可信度说明"):
                        out_md = gr.Markdown()
                    with gr.Tab("透视校正可视化对比"):
                        out_persp = gr.Image(label="原始透视线 vs 透视校正图")
                    with gr.Tab("多人身高对比图"):
                        out_chart = gr.Image(label="柱状图与横向对比")
                    with gr.Tab("完整结构化 JSON 协议"):
                        out_json = gr.Code(language="json")
                    with gr.Tab("PDF 测量报告导出"):
                        out_pdf = gr.File(label="下载 PDF 报告")

        run_btn.click(
            run_analysis,
            inputs=[
                img_in, runtime_mode, det_model, seg_model, pose_model, depth_model, meas_mode,
                use_ref, ref_type, ref_h, ref_w, ref_box,
                l_orig, l_bbox, l_mask, l_skel, l_hf, l_meas, l_ref, l_persp,
                adj_pid, adj_head, adj_lf, adj_rf,
            ],
            outputs=[out_overlay, out_persp, out_chart, out_md, out_json, out_pdf],
        )
    return demo


if __name__ == "__main__":
    app = build_gradio_workbench()
    app.launch()
