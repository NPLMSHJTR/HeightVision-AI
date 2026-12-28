"""PDF Measurement Report Generator (ReportLab primary + pure-PIL zero-dependency fallback)."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from heightvision_core.pipeline import PipelineArtifacts
from heightvision_core.visualization.renderer import (
    LayerConfig,
    render_multi_person_chart,
    render_multilayer_overlay,
    render_perspective_comparison,
)


def generate_measurement_pdf(
    image_bgr: np.ndarray,
    artifacts: PipelineArtifacts,
    output_pdf_path: str | Path,
) -> Path:
    """Generate a professional multi-page visual & tabular PDF measurement report."""
    out = Path(output_pdf_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    overlay_bgr = render_multilayer_overlay(image_bgr, artifacts, LayerConfig())
    persp_bgr = render_perspective_comparison(image_bgr, artifacts)
    chart_bgr = render_multi_person_chart(artifacts.frame_result.multi_person_comparison or {})

    # Render clean high-DPI A4 pages (1240 x 1754 at 150 DPI) via PIL -> native multi-page PDF
    # Works identically in both lightweight local Python and Google Colab without font encoding breakage!
    page_w, page_h = 1240, 1754
    pages: List[Image.Image] = []

    font_title = _load_font(30)
    font_h2 = _load_font(22)
    font_body = _load_font(16)
    font_small = _load_font(14)

    # --- Page 1: Executive Summary + Multi-Layer Visual Detection ---
    p1 = Image.new("RGB", (page_w, page_h), (248, 250, 252))
    d1 = ImageDraw.Draw(p1)
    d1.rectangle([0, 0, page_w, 108], fill=(15, 23, 42))
    d1.text((40, 24), "HeightVision AI — Phase 01 Visual Metrology Report", fill=(255, 255, 255), font=font_title)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    res_info = artifacts.frame_result
    d1.text(
        (40, 68),
        f"Image ID: {res_info.image_id} | Resolution: {res_info.image_resolution[0]}x{res_info.image_resolution[1]} | "
        f"Persons: {len(res_info.persons)} | Total Time: {res_info.total_processing_time_ms:.1f} ms | Generated: {ts}",
        fill=(148, 163, 184),
        font=font_small,
    )

    # Embed annotated overlay image
    y_cur = 126
    d1.text((40, y_cur), "1. Multi-Layer Human Segmentation, Pose, Head/Foot & Measurement Overlay", fill=(15, 23, 42), font=font_h2)
    y_cur += 34
    y_cur = _paste_bgr_fit(p1, overlay_bgr, 40, y_cur, page_w - 80, 640) + 20

    # Per-person measurement summary table
    d1.text((40, y_cur), "2. Per-Person Dual-Mode Measurement Results", fill=(15, 23, 42), font=font_h2)
    y_cur += 34
    d1.rectangle([40, y_cur, page_w - 40, y_cur + 32], fill=(30, 41, 59))
    headers = ["Person", "Mode", "Height (cm)", "95% Interval", "Conf", "Quality", "Posture", "Status"]
    cols_x = [50, 155, 365, 505, 680, 765, 935, 1085]
    for cx, htxt in zip(cols_x, headers):
        d1.text((cx, y_cur + 7), htxt, fill=(255, 255, 255), font=font_small)
    y_cur += 34

    for idx, p in enumerate(res_info.persons[:8]):
        bg = (255, 255, 255) if idx % 2 == 0 else (241, 245, 249)
        d1.rectangle([40, y_cur, page_w - 40, y_cur + 30], fill=bg)
        h_txt = f"{p.estimated_height_cm:.2f}" if p.estimated_height_cm is not None else "REJECTED"
        iv_txt = (
            f"[{p.prediction_interval_cm[0]:.1f}, {p.prediction_interval_cm[1]:.1f}]"
            if p.prediction_interval_cm
            else "N/A"
        )
        q_grade = (p.measurement_quality or {}).get("grade", "unknown")
        posture = (p.pose or {}).get("posture", "unknown")
        vals = [
            p.person_id,
            p.measurement_mode,
            h_txt,
            iv_txt,
            f"{p.confidence:.2f}" if p.confidence is not None else "N/A",
            str(q_grade),
            str(posture),
            p.measurement_status,
        ]
        for cx, val in zip(cols_x, vals):
            d1.text((cx, y_cur + 6), val[:24], fill=(15, 23, 42), font=font_small)
        y_cur += 30

    y_cur += 20
    # Calibration & Dual-mode Audit Notes
    d1.text((40, y_cur), "3. Calibration Basis, Error Sources & Runtime Telemetry", fill=(15, 23, 42), font=font_h2)
    y_cur += 32
    lines: List[str] = []
    tel = res_info.runtime_telemetry
    lines.append(
        f"Runtime Mode: {tel.get('runtime_mode')} | GPU: {tel.get('gpu_name') or 'CPU'} | "
        f"CUDA: {tel.get('cuda_available')} | Colab: {tel.get('is_google_colab')}"
    )
    models = tel.get("models_loaded", {})
    lines.append(
        f"Models: Det={models.get('detector')} | Seg={models.get('segmenter')} | "
        f"Pose={models.get('pose')} | Depth={models.get('depth')}"
    )
    geo = res_info.camera_geometry or {}
    lines.append(
        f"Geometry: Intrinsics={'Calibrated' if geo.get('has_real_intrinsics') else 'Uncalibrated Prior'} | "
        f"Pitch={geo.get('estimated_pitch_deg')}deg | Roll={geo.get('estimated_roll_deg')}deg | "
        f"Distortion={geo.get('perspective_distortion_level')}"
    )
    for p in res_info.persons[:3]:
        lines.append(f"[{p.person_id}] Basis: {p.calibration_basis}")
        if p.warnings:
            lines.append(f"[{p.person_id}] Warnings: {' | '.join(p.warnings[:2])}")

    for ln in lines:
        for wrapped in _wrap_text(ln, 118):
            if y_cur < page_h - 45:
                d1.text((48, y_cur), wrapped, fill=(51, 65, 85), font=font_small)
                y_cur += 22
    pages.append(p1)

    # --- Page 2: Perspective Correction Comparison + Multi-Person Chart + Quality Breakdown ---
    p2 = Image.new("RGB", (page_w, page_h), (248, 250, 252))
    d2 = ImageDraw.Draw(p2)
    d2.rectangle([0, 0, page_w, 72], fill=(15, 23, 42))
    d2.text((40, 22), "HeightVision AI — Geometry, Multi-Person Comparison & Quality Audit", fill=(255, 255, 255), font=font_h2)

    y2 = 94
    d2.text((40, y2), "4. Perspective Geometry & Rectification Comparison", fill=(15, 23, 42), font=font_h2)
    y2 += 32
    y2 = _paste_bgr_fit(p2, persp_bgr, 40, y2, page_w - 80, 500) + 24

    d2.text((40, y2), "5. Multi-Person Height Comparison (Depth & Perspective Guarded)", fill=(15, 23, 42), font=font_h2)
    y2 += 32
    y2 = _paste_bgr_fit(p2, chart_bgr, 40, y2, page_w - 80, 390) + 24

    d2.text((40, y2), "6. Algorithmic Quality Breakdown & Shooting Guidance", fill=(15, 23, 42), font=font_h2)
    y2 += 32
    if res_info.persons:
        comp = (res_info.persons[0].measurement_quality or {}).get("component_scores", {})
        if comp:
            comp_str = " | ".join(f"{k}={v:.2f}" for k, v in comp.items())
            for wrapped in _wrap_text("Primary Person Quality Factors: " + comp_str, 118):
                d2.text((48, y2), wrapped, fill=(30, 41, 59), font=font_small)
                y2 += 22
    sg = res_info.shooting_guidance or {}
    d2.text((48, y2), f"Image Suitable for Metric Calibration: {sg.get('image_suitable')}", fill=(15, 23, 42), font=font_body)
    y2 += 26
    for iss in (sg.get("issues_detected") or [])[:6]:
        for wrapped in _wrap_text(f"- Issue: {iss}", 116):
            if y2 < page_h - 40:
                d2.text((54, y2), wrapped, fill=(180, 40, 40), font=font_small)
                y2 += 21
    for tip in (sg.get("actionable_tips") or [])[:5]:
        for wrapped in _wrap_text(f"* Tip: {tip}", 116):
            if y2 < page_h - 40:
                d2.text((54, y2), wrapped, fill=(20, 100, 60), font=font_small)
                y2 += 21
    pages.append(p2)

    pages[0].save(str(out), "PDF", resolution=150.0, save_all=True, append_images=pages[1:])
    return out


def _paste_bgr_fit(
    page: Image.Image,
    bgr: np.ndarray,
    x: int,
    y: int,
    max_w: int,
    max_h: int,
) -> int:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    scale = min(max_w / max(1, im.width), max_h / max(1, im.height))
    nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
    im_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
    px = x + (max_w - nw) // 2
    page.paste(im_r, (px, y))
    return y + nh


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "arial.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_text(text: str, width: int) -> List[str]:
    out: List[str] = []
    cur = text
    while len(cur) > width:
        out.append(cur[:width])
        cur = cur[width:]
    if cur:
        out.append(cur)
    return out
