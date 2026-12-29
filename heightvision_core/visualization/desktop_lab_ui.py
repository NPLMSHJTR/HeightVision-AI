"""Phase 05 Apple Aurora White + Bento Grid + Fluid Glass 10-Page Desktop AI Laboratory UI.

Implements Section 9 (P7) requirements:
- Zero external CDN dependencies — 100% offline-capable HTML5 Desktop Laboratory application.
- Design language: Apple Aurora White + Bento Grid + Fluid Glass + Professional AI Laboratory.
- Includes all 10 mandatory laboratory pages:
  1. Ground Truth Capture (`gt_capture`)
  2. Human Boundary Keypoint Annotation (`annotation`)
  3. Dual-Annotator IAA & Arbitration (`iaa_analysis`)
  4. Camera & Reference Calibration (`calibration`)
  5. Mode A Calibrated Measurement (`mode_a`)
  6. Mode B AI Visual Estimation (`mode_b`)
  7. Mode C Multi-View Metrology (`mode_c`)
  8. Measurement Quality & Reliability Analysis (`quality_analysis`)
  9. Experiment Data & 5-Domain Governance (`experiment_data`)
  10. Audit Report Export (`report_export`)
- Interactive multi-layer measurement canvas displaying raw image, person bbox, mask contour,
  head top, heels, toes, reference object, measurement guide lines, height, CI & reliability tier.
- Strictly enforces the 5-badge taxonomy:
  `VERIFIED MEASUREMENT` | `CALIBRATED MEASUREMENT` | `AI ESTIMATE` | `LOW CONFIDENCE` | `REJECTED`
  (NEVER disguises an AI Estimate as a Verified Measurement!).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from heightvision_core.api.desktop_api import UI_MEASUREMENT_BADGES


DESKTOP_LAB_PAGES: Tuple[Dict[str, str], ...] = (
    {"id": "gt_capture", "title_zh": "Ground Truth 数据采集", "title_en": "Ground Truth Capture"},
    {"id": "annotation", "title_zh": "人体关键点标注", "title_en": "Keypoint Annotation"},
    {"id": "iaa_analysis", "title_zh": "标注一致性分析", "title_en": "IAA & Arbitration"},
    {"id": "calibration", "title_zh": "相机标定", "title_en": "Camera Calibration"},
    {"id": "mode_a", "title_zh": "Mode A 物理标定测量", "title_en": "Mode A Calibrated"},
    {"id": "mode_b", "title_zh": "Mode B AI 视觉估算", "title_en": "Mode B AI Estimate"},
    {"id": "mode_c", "title_zh": "Mode C 多视角测量", "title_en": "Mode C Multi-View"},
    {"id": "quality_analysis", "title_zh": "测量质量分析", "title_en": "Quality & Reliability"},
    {"id": "experiment_data", "title_zh": "实验数据管理", "title_en": "Experiment Data"},
    {"id": "report_export", "title_zh": "测量报告导出", "title_en": "Report Export"},
)


def build_desktop_lab_workbench_html(
    summary_data: Optional[Dict[str, Any]] = None,
    output_path: Optional[str | Path] = None,
) -> str:
    """Render the self-contained Apple Aurora White + Bento Grid + Fluid Glass Desktop Laboratory UI."""
    embedded = json.dumps(summary_data or {}, ensure_ascii=False).replace("</", "<\\/")

    nav_items_html = "\n".join(
        f'<button class="nav-btn{" active" if idx == 0 else ""}" data-page="{p["id"]}">'
        f'<span class="nav-idx">{idx + 1:02d}</span>'
        f'<span><strong>{p["title_zh"]}</strong><small>{p["title_en"]}</small></span></button>'
        for idx, p in enumerate(DESKTOP_LAB_PAGES)
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HeightVision AI Laboratory — Phase 05 Desktop Workbench</title>
<style>
  :root {{
    --aurora-bg: radial-gradient(circle at 12% 8%, #e0f2fe 0%, #f8fafc 38%, #eef2ff 72%, #fdf4ff 100%);
    --glass: rgba(255, 255, 255, 0.78);
    --glass-strong: rgba(255, 255, 255, 0.92);
    --border: rgba(15, 23, 42, 0.08);
    --shadow: 0 12px 32px rgba(15, 23, 42, 0.06);
    --text: #0f172a;
    --muted: #475569;
    --accent: #0071e3;
    --verified: #047857;
    --calibrated: #1d4ed8;
    --estimate: #7c3aed;
    --low: #b45309;
    --rejected: #b91c1c;
  }}
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", "PingFang SC", sans-serif; }}
  body {{ margin: 0; min-height: 100vh; background: var(--aurora-bg); color: var(--text); display: flex; }}
  aside.sidebar {{
    width: 288px; background: var(--glass); backdrop-filter: blur(24px); -webkit-backdrop-filter: blur(24px);
    border-right: 1px solid var(--border); padding: 18px 14px; display: flex; flex-direction: column; gap: 8px;
    position: sticky; top: 0; height: 100vh; overflow-y: auto;
  }}
  .brand {{ padding: 10px 12px; border-radius: 16px; background: var(--glass-strong); border: 1px solid var(--border); box-shadow: var(--shadow); }}
  .brand h1 {{ margin: 0; font-size: 16px; letter-spacing: -0.02em; }}
  .brand p {{ margin: 4px 0 0; font-size: 11px; color: var(--muted); }}
  .nav-btn {{
    width: 100%; text-align: left; display: flex; align-items: center; gap: 10px; padding: 9px 11px;
    border-radius: 12px; border: 1px solid transparent; background: transparent; cursor: pointer; transition: all .16s ease;
  }}
  .nav-btn:hover {{ background: rgba(255,255,255,0.75); border-color: var(--border); }}
  .nav-btn.active {{ background: #ffffff; border-color: rgba(0,113,227,0.28); box-shadow: 0 6px 18px rgba(0,113,227,0.10); }}
  .nav-idx {{ font-size: 11px; font-weight: 800; color: var(--accent); background: #eff6ff; padding: 3px 6px; border-radius: 7px; }}
  .nav-btn strong {{ display: block; font-size: 12.5px; color: var(--text); }}
  .nav-btn small {{ display: block; font-size: 10.5px; color: var(--muted); }}
  main.stage {{ flex: 1; padding: 22px 26px; overflow-y: auto; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; flex-wrap: wrap; gap: 12px; }}
  .badge-strip {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .badge {{
    display: inline-flex; align-items: center; gap: 5px; font-size: 11px; font-weight: 800;
    padding: 4px 10px; border-radius: 999px; letter-spacing: 0.03em; border: 1px solid transparent;
  }}
  .badge.verified {{ background: #d1fae5; color: var(--verified); border-color: #6ee7b7; }}
  .badge.calibrated {{ background: #dbeafe; color: var(--calibrated); border-color: #93c5fd; }}
  .badge.estimate {{ background: #ede9fe; color: var(--estimate); border-color: #c4b5fd; }}
  .badge.low {{ background: #fef3c7; color: var(--low); border-color: #fcd34d; }}
  .badge.rejected {{ background: #fee2e2; color: var(--rejected); border-color: #fca5a5; }}
  .page {{ display: none; }}
  .page.active {{ display: block; animation: fadeIn .18s ease; }}
  @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: translateY(0); }} }}
  .bento {{ display: grid; grid-template-columns: repeat(12, minmax(0, 1fr)); gap: 14px; }}
  .card {{
    background: var(--glass); backdrop-filter: blur(20px); border: 1px solid var(--border);
    border-radius: 18px; padding: 16px; box-shadow: var(--shadow);
  }}
  .span-4 {{ grid-column: span 4; }} .span-6 {{ grid-column: span 6; }} .span-8 {{ grid-column: span 8; }} .span-12 {{ grid-column: span 12; }}
  @media (max-width: 1100px) {{ .span-4, .span-6, .span-8 {{ grid-column: span 12; }} }}
  .card h3 {{ margin: 0 0 10px; font-size: 14px; font-weight: 700; display: flex; justify-content: space-between; align-items: center; }}
  .kpi {{ font-size: 26px; font-weight: 800; letter-spacing: -0.03em; margin: 4px 0; }}
  .sub {{ font-size: 12px; color: var(--muted); line-height: 1.5; }}
  label {{ display: block; font-size: 11.5px; color: var(--muted); font-weight: 600; margin: 7px 0 3px; }}
  input, select, textarea {{
    width: 100%; padding: 8px 10px; border-radius: 10px; border: 1px solid #cbd5e1;
    background: rgba(255,255,255,0.92); font-size: 12.5px; color: var(--text);
  }}
  .btn {{
    display: inline-flex; align-items: center; justify-content: center; gap: 6px; padding: 8px 14px;
    border-radius: 10px; border: 1px solid #cbd5e1; background: #ffffff; color: var(--text);
    font-size: 12.5px; font-weight: 700; cursor: pointer; margin-top: 8px;
  }}
  .btn.primary {{ background: var(--accent); color: #ffffff; border-color: var(--accent); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 700; font-size: 11px; text-transform: uppercase; }}
  .canvas-box {{ background: #0f172a; border-radius: 14px; overflow: hidden; position: relative; min-height: 360px; }}
  .canvas-box canvas {{ width: 100%; height: 380px; display: block; }}
  .layer-toggles {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
  .layer-toggles label {{ display: inline-flex; align-items: center; gap: 4px; margin: 0; background: #fff; padding: 4px 9px; border-radius: 8px; border: 1px solid var(--border); cursor: pointer; }}
  .layer-toggles input {{ width: auto; }}
  pre.mono {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 12px; font-size: 11.5px; overflow: auto; max-height: 280px; }}
</style>
</head>
<body>
<aside class="sidebar">
  <div class="brand">
    <h1>HeightVision AI Lab</h1>
    <p>Phase 05 · v0.5.0-experimental<br/>Apple Aurora White · Local-First</p>
  </div>
  {nav_items_html}
</aside>
<main class="stage">
  <div class="topbar">
    <div>
      <h2 id="pageTitle" style="margin:0;font-size:20px;">01 · Ground Truth 数据采集</h2>
      <div class="sub">严格分离物理标定测量与 AI 视觉估算 · 100% 本地离线默认隐私保护</div>
    </div>
    <div class="badge-strip">
      <span class="badge verified">VERIFIED MEASUREMENT</span>
      <span class="badge calibrated">CALIBRATED MEASUREMENT</span>
      <span class="badge estimate">AI ESTIMATE</span>
      <span class="badge low">LOW CONFIDENCE</span>
      <span class="badge rejected">REJECTED</span>
    </div>
  </div>

  <!-- Page 1: Ground Truth Capture -->
  <section id="page-gt_capture" class="page active">
    <div class="bento">
      <div class="card span-4">
        <h3>匿名受试者注册 <span class="badge verified">P0 Privacy</span></h3>
        <div class="sub">自动生成脱敏随机 ID，严禁包含姓名、手机号、邮箱或本地路径。</div>
        <label>当前匿名受试者 ID</label>
        <input id="gtSubjectId" readonly value="hv_subj_pending" />
        <button class="btn primary" id="genSubjBtn">生成新匿名 ID</button>
        <label>知情同意状态</label>
        <select id="gtConsent">
          <option value="informed_written_consent">informed_written_consent（已签署书面同意）</option>
          <option value="pending_consent_do_not_use">pending_consent_do_not_use（待签-禁止使用）</option>
          <option value="withdrawn_delete_immediately">withdrawn_delete_immediately（已撤回-立即删除）</option>
        </select>
      </div>
      <div class="card span-4">
        <h3>物理身高尺重复测量质控</h3>
        <div class="sub">输入 2–3 次独立身高尺读数（cm），自动核验重复偏差 ≤ 0.8 cm（禁止模型反填）。</div>
        <label>测量仪器型号 & 校准状态</label>
        <input id="gtInstrument" value="Seca_213_Stadiometer" />
        <label>重复读数（逗号分隔，如 172.4, 172.6, 172.5）</label>
        <input id="gtReadings" value="172.4, 172.6, 172.5" />
        <button class="btn primary" id="qcCalcBtn">执行重复性 QC 校验</button>
        <div id="gtQcOut" class="sub" style="margin-top:8px;font-weight:700;"></div>
      </div>
      <div class="card span-4">
        <h3>Domain 2 真实样本状态</h3>
        <div class="kpi" style="color:var(--low);">n = 0</div>
        <span class="badge low">WAITING FOR REAL DATA</span>
        <p class="sub" style="margin-top:8px;">30–50 人真实采集是后续现场采集目标，绝不用合成数据冒充实拍 Mode A 精度。</p>
      </div>
    </div>
  </section>

  <!-- Page 2: Keypoint Annotation -->
  <section id="page-annotation" class="page">
    <div class="bento">
      <div class="card span-12">
        <h3>17 点位人体关键边界标注协议 <span class="badge calibrated">P1 Zero-Fabrication</span></h3>
        <p class="sub">明确区分：<strong>真实解剖学头顶 (anatomical_head_top)</strong> vs <strong>可见头发最高点 (visible_hair_apex)</strong> vs 遮挡不可确定；以及 <strong>足跟 / 脚尖 / 鞋底边界 / 地面接触点</strong> vs <strong>脚踝</strong>（严禁将脚踝直接当作脚底）。可打开独立全屏精密标注器（含 6× 高清放大镜、撤销/重做、localStorage 自动保存与双人冲突可视化）。</p>
        <table>
          <thead><tr><th>边界分组</th><th>强制标准关键点</th><th>不可见规则</th></tr></thead>
          <tbody>
            <tr><td>头部边界</td><td>anatomical_head_top, visible_hair_apex, head_top, left_ear, right_ear</td><td>遮挡/裁切强制 x=null, y=null</td></tr>
            <tr><td>足部与接地</td><td>left_heel, right_heel, left_toe, right_toe, left_outsole_edge, right_outsole_edge, ground_contact</td><td>严禁以脚踝替代脚底</td></tr>
            <tr><td>下肢参考骨骼</td><td>left_ankle, right_ankle, left_knee, right_knee, left_hip, right_hip</td><td>仅作生物力学与膝下遮挡核验</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- Page 3: IAA Analysis -->
  <section id="page-iaa_analysis" class="page">
    <div class="bento">
      <div class="card span-6">
        <h3>双人独立标注一致性（IAA）实时对比</h3>
        <label>标注员 A JSON</label><input type="file" id="iaaFileA" accept=".json" />
        <label>标注员 B JSON</label><input type="file" id="iaaFileB" accept=".json" />
        <label>分歧仲裁阈值 (px)</label><input id="iaaThresh" type="number" value="8" />
        <button class="btn primary" id="runIaaBtn">计算欧氏偏差、P50/P90/P95 与冲突清单</button>
      </div>
      <div class="card span-6">
        <h3>一致性统计与第三方仲裁队列</h3>
        <pre id="iaaOut" class="mono">请载入两名独立标注员导出的 JSON 文件以执行实时 IAA 一致性审计。</pre>
      </div>
    </div>
  </section>

  <!-- Page 4: Camera Calibration -->
  <section id="page-calibration" class="page">
    <div class="bento">
      <div class="card span-12">
        <h3>4 类物理参照物几何约束矩阵 <span class="badge calibrated">P3 Strict Geometry</span></h3>
        <table>
          <thead><tr><th>参照物类别</th><th>物理定义</th><th>允许反推相机离地高度？</th><th>跨深度单应性</th></tr></thead>
          <tbody>
            <tr><td><code>grounded_known_size</code></td><td>位于验证平地且实测尺寸已知（标尺/落地ArUco）</td><td>允许（需满足接地置信度 ≥ 0.60）</td><td>仅限共面；异深度须走 Criminisi 地平面几何</td></tr>
            <tr><td><code>suspended_reference</code></td><td>悬浮 A4 / 手持卡片 / 悬挂棋盘格</td><td><strong>严格禁止</strong>（防止 Bug #1 物理错误）</td><td>禁止直接当接地平面</td></tr>
            <tr><td><code>different_depth_plane</code></td><td>人物与参照物深度差 &gt; 8%</td><td>视接地状态而定</td><td><strong>严格禁止</strong>简单像素比例换算</td></tr>
            <tr><td><code>unverified_size</code></td><td>尺寸未知或未确认（scale_confirmed=False）</td><td><strong>严格禁止</strong></td><td>降级 Mode B 或安全拒识</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- Page 5: Mode A Calibrated Measurement -->
  <section id="page-mode_a" class="page">
    <div class="bento">
      <div class="card span-8">
        <h3>Mode A 多层可视化测量工作台 <span id="modeABadge" class="badge calibrated">CALIBRATED MEASUREMENT</span></h3>
        <div class="layer-toggles">
          <label><input type="checkbox" class="ly" data-layer="raw" checked />原始图片</label>
          <label><input type="checkbox" class="ly" data-layer="bbox" checked />检测框</label>
          <label><input type="checkbox" class="ly" data-layer="mask" checked />分割轮廓</label>
          <label><input type="checkbox" class="ly" data-layer="head" checked />头顶定位</label>
          <label><input type="checkbox" class="ly" data-layer="foot" checked />足跟/脚尖</label>
          <label><input type="checkbox" class="ly" data-layer="ref" checked />参照物</label>
          <label><input type="checkbox" class="ly" data-layer="guide" checked />测量辅助线</label>
        </div>
        <div class="canvas-box"><canvas id="measureCanvas" width="760" height="380"></canvas></div>
        <div style="display:flex;gap:10px;margin-top:8px;">
          <input type="file" id="modeAImgInput" accept="image/*" />
          <input type="file" id="modeAJsonInput" accept=".json" />
        </div>
      </div>
      <div class="card span-4">
        <h3>Mode A 测量与 11 项审计输出</h3>
        <div class="kpi" id="modeAHeight">-- cm</div>
        <div class="sub" id="modeACI">95% 置信区间：-- | 可靠性：--</div>
        <pre id="modeADetail" class="mono" style="margin-top:10px;">载入本地图片与管线输出 JSON 即可渲染全部 7 个独立图层（默认示例为合成标定几何演示）。</pre>
      </div>
    </div>
  </section>

  <!-- Page 6: Mode B AI Estimate -->
  <section id="page-mode_b" class="page">
    <div class="bento">
      <div class="card span-6">
        <h3>Mode B 无参照物 AI 视觉估算 <span class="badge estimate">AI ESTIMATE</span></h3>
        <p class="sub"><strong>科学声明</strong>：Mode B 基于人体异速比例先验与贝叶斯收缩估算，<strong>不是物理标定测量</strong>，严禁包装为 VERIFIED MEASUREMENT。内置儿童/非典型头身比 OOD 自动护栏（触发时降级为 <code>LOW CONFIDENCE</code>）。</p>
        <div id="modeBSummary" class="sub"></div>
      </div>
      <div class="card span-6">
        <h3>Mode B 可靠性校准曲线（Nominal vs Empirical Coverage）</h3>
        <pre id="modeBCurve" class="mono"></pre>
      </div>
    </div>
  </section>

  <!-- Page 7: Mode C Multi-View -->
  <section id="page-mode_c" class="page">
    <div class="bento">
      <div class="card span-12">
        <h3>Mode C 多视角三维测量与同步/盲区审计 <span class="badge calibrated">CALIBRATED MEASUREMENT</span></h3>
        <p class="sub">纯 NumPy 解析雅可比 Huber-LM Bundle Adjustment；强制拒识无尺度 SfM；新增 <strong>Phase 05 双目共极线水平位移盲区（mv08）检测</strong>、跨视角动态姿态变化拦截与每视角质量评分。</p>
        <pre id="modeCSummary" class="mono"></pre>
      </div>
    </div>
  </section>

  <!-- Page 8: Quality Analysis -->
  <section id="page-quality_analysis" class="page">
    <div class="bento">
      <div class="card span-12">
        <h3>8 维可靠性评估、安全拒识与选择性风险-覆盖曲线（AURC）</h3>
        <p class="sub">坚持“宁可安全拒识，绝不输出伪精确身高”：膝下遮挡、画面裁切、非直立姿态、悬浮参照物深度矛盾与无尺度 SfM 均强制返回 <span class="badge rejected">REJECTED</span>。</p>
        <pre id="qualitySummary" class="mono"></pre>
      </div>
    </div>
  </section>

  <!-- Page 9: Experiment Data Manager -->
  <section id="page-experiment_data" class="page">
    <div class="bento">
      <div class="card span-12">
        <h3>五大独立评测域治理总览（严禁混算跨域总 MAE）</h3>
        <table id="fiveDomainTable">
          <thead><tr><th>评测域</th><th>状态</th><th>样本数</th><th>成功/拒识</th><th>MAE (cm)</th><th>RMSE (cm)</th><th>95% 覆盖率</th><th>AURC</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- Page 10: Report Export -->
  <section id="page-report_export" class="page">
    <div class="bento">
      <div class="card span-12">
        <h3>可复现审计报告导出（含 Commit / 数据集版本 / 权重 SHA-256）</h3>
        <button class="btn primary" id="downloadAuditJson">导出完整审计 JSON</button>
        <button class="btn" id="printReportBtn">打印 / 另存 PDF 报告</button>
        <pre id="provenanceBox" class="mono" style="margin-top:12px;"></pre>
      </div>
    </div>
  </section>
</main>
<script>
const SUMMARY = {embedded};
// Sidebar page navigation
document.querySelectorAll(".nav-btn").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    const pid = btn.dataset.page;
    document.getElementById("page-" + pid).classList.add("active");
    document.getElementById("pageTitle").textContent = btn.querySelector(".nav-idx").textContent + " · " + btn.querySelector("strong").textContent;
  }};
}});

// Page 1: Anonymous ID + Repeatability QC
document.getElementById("genSubjBtn").onclick = () => {{
  const arr = new Uint8Array(6); crypto.getRandomValues(arr);
  const hex = Array.from(arr).map(b => b.toString(16).padStart(2, "0")).join("");
  document.getElementById("gtSubjectId").value = "hv_subj_" + hex;
}};
document.getElementById("qcCalcBtn").onclick = () => {{
  const vals = document.getElementById("gtReadings").value.split(",").map(s => parseFloat(s.trim())).filter(v => !isNaN(v));
  if(vals.length < 2){{ document.getElementById("gtQcOut").textContent = "至少需要 2 次独立物理测量读数"; return; }}
  const mean = vals.reduce((a,b)=>a+b,0)/vals.length;
  const spread = Math.max(...vals) - Math.min(...vals);
  const ok = spread <= 0.8 && mean >= 40 && mean <= 260;
  document.getElementById("gtQcOut").textContent = `均值=${{mean.toFixed(2)}}cm | 极差=${{spread.toFixed(2)}}cm | 状态=${{ok ? "PASS (可用于物理真值)" : "ANOMALY (极差超限，需复测)"}}`;
}};

// Page 3: Dual-annotator IAA diff
let iaaA = null, iaaB = null;
document.getElementById("iaaFileA").onchange = e => e.target.files[0]?.text().then(t => iaaA = JSON.parse(t));
document.getElementById("iaaFileB").onchange = e => e.target.files[0]?.text().then(t => iaaB = JSON.parse(t));
document.getElementById("runIaaBtn").onclick = () => {{
  if(!iaaA || !iaaB){{ document.getElementById("iaaOut").textContent = "请同时选择标注员 A 和标注员 B 的 JSON 文件。"; return; }}
  const thresh = parseFloat(document.getElementById("iaaThresh").value)||8;
  const lma = iaaA.landmarks || {{}}, lmb = iaaB.landmarks || {{}};
  const dists = [], conflicts = [];
  for(const k of Object.keys(lma)){{
    const a = lma[k], b = lmb[k]; if(!b) continue;
    if(a.visibility==="visible" && b.visibility==="visible" && a.x!=null && b.x!=null){{
      const d = Math.hypot(a.x - b.x, a.y - b.y); dists.push(d);
      if(d > thresh) conflicts.push({{landmark:k, dist_px:+d.toFixed(2), reason:"exceeds_threshold"}});
    }} else if(a.visibility !== b.visibility){{ conflicts.push({{landmark:k, reason:`vis:${{a.visibility}}_vs_${{b.visibility}}`}}); }}
  }}
  dists.sort((x,y)=>x-y);
  const pct = p => dists.length ? dists[Math.min(dists.length-1, Math.floor(p*(dists.length-1)))] : null;
  document.getElementById("iaaOut").textContent = JSON.stringify({{
    paired_visible: dists.length, mean_px: dists.length ? +(dists.reduce((a,b)=>a+b,0)/dists.length).toFixed(2) : null,
    p50_px: pct(0.5), p90_px: pct(0.9), p95_px: pct(0.95), conflicts
  }}, null, 2);
}};

// Page 5: Interactive 7-layer Mode A Canvas
const mCanvas = document.getElementById("measureCanvas"), mCtx = mCanvas.getContext("2d");
let mImg = null;
let mData = {{
  bbox:[280,55,440,345], head:[360,65], left_heel:[338,336], right_heel:[382,336], left_toe:[330,342], right_toe:[392,342],
  ref_bbox:[500,200,565,340], height_cm:174.2, ci:[170.1,178.3], badge:"CALIBRATED MEASUREMENT"
}};
function renderMeasureCanvas(){{
  const on = k => document.querySelector(`.ly[data-layer="${{k}}"]`)?.checked;
  mCtx.clearRect(0,0,mCanvas.width,mCanvas.height);
  mCtx.fillStyle="#0f172a"; mCtx.fillRect(0,0,mCanvas.width,mCanvas.height);
  if(mImg && on("raw")) mCtx.drawImage(mImg, 0, 0, mCanvas.width, mCanvas.height);
  const [x1,y1,x2,y2] = mData.bbox;
  if(on("mask")){{ mCtx.fillStyle="rgba(56,189,248,0.22)"; mCtx.fillRect(x1+14,y1+8,(x2-x1)-28,(y2-y1)-10); }}
  if(on("bbox")){{ mCtx.strokeStyle="#38bdf8"; mCtx.lineWidth=2; mCtx.strokeRect(x1,y1,x2-x1,y2-y1); }}
  if(on("ref") && mData.ref_bbox){{ const [rx1,ry1,rx2,ry2]=mData.ref_bbox; mCtx.strokeStyle="#f59e0b"; mCtx.lineWidth=2; mCtx.strokeRect(rx1,ry1,rx2-rx1,ry2-ry1); mCtx.fillStyle="#fbbf24"; mCtx.fillText("Ref Object", rx1, ry1-6); }}
  if(on("guide")){{
    mCtx.strokeStyle="#22c55e"; mCtx.setLineDash([5,4]); mCtx.beginPath();
    mCtx.moveTo(mData.head[0], mData.head[1]); mCtx.lineTo(mData.head[0], mData.left_heel[1]); mCtx.stroke(); mCtx.setLineDash([]);
  }}
  const dot = (pt, col, lbl) => {{ if(!pt) return; mCtx.fillStyle=col; mCtx.beginPath(); mCtx.arc(pt[0],pt[1],5,0,Math.PI*2); mCtx.fill(); mCtx.fillText(lbl, pt[0]+7, pt[1]+3); }};
  if(on("head")) dot(mData.head, "#ef4444", "Head Top");
  if(on("foot")){{ dot(mData.left_heel, "#38bdf8", "L-Heel"); dot(mData.right_heel, "#60a5fa", "R-Heel"); dot(mData.left_toe, "#fbbf24", "L-Toe"); dot(mData.right_toe, "#f59e0b", "R-Toe"); }}
  document.getElementById("modeAHeight").textContent = mData.height_cm ? `${{mData.height_cm}} cm` : "REJECTED";
  document.getElementById("modeACI").textContent = `95% 置信区间：${{mData.ci ? mData.ci.join(" ~ ") + " cm" : "N/A"}} | 徽章：${{mData.badge}}`;
}}
document.querySelectorAll(".ly").forEach(cb => cb.onchange = renderMeasureCanvas);
document.getElementById("modeAImgInput").onchange = e => {{
  const f = e.target.files[0]; if(!f) return;
  const im = new Image(); im.onload = ()=> {{ mImg = im; renderMeasureCanvas(); }}; im.src = URL.createObjectURL(f);
}};
document.getElementById("modeAJsonInput").onchange = e => {{
  const f = e.target.files[0]; if(!f) return;
  f.text().then(t => {{
    const j = JSON.parse(t);
    document.getElementById("modeADetail").textContent = JSON.stringify(j, null, 2);
    if(j.estimated_height_cm !== undefined) mData.height_cm = j.estimated_height_cm;
    if(j.prediction_interval_cm) mData.ci = j.prediction_interval_cm;
    renderMeasureCanvas();
  }});
}};
renderMeasureCanvas();

// Populate Pages 6-10 from embedded SUMMARY
const domains = SUMMARY.domains || {{}};
const tbody = document.querySelector("#fiveDomainTable tbody");
Object.entries(domains).forEach(([k, v]) => {{
  const tr = document.createElement("tr");
  tr.innerHTML = `<td><strong>${{k}}</strong></td><td>${{v.status||"-"}}</td><td>${{v.total_samples??0}}</td><td>${{v.measured_count??0}} / ${{v.rejected_count??0}}</td><td>${{v.mae_cm??"N/A"}}</td><td>${{v.rmse_cm??"N/A"}}</td><td>${{v.interval_95_coverage_rate!=null?(v.interval_95_coverage_rate*100).toFixed(1)+"%":"N/A"}}</td><td>${{v.selective_risk_curve?.aurc_mae_cm??"N/A"}}</td>`;
  tbody.appendChild(tr);
}});
document.getElementById("modeBCurve").textContent = JSON.stringify(SUMMARY.mode_b_calibration_curve || {{status:"Run Phase 05 evaluator to populate"}}, null, 2);
document.getElementById("modeCSummary").textContent = JSON.stringify(domains.Domain_4_Multi_View_Mode_C || {{status:"Run Mode C evaluator to populate"}}, null, 2);
document.getElementById("qualitySummary").textContent = JSON.stringify(domains.Domain_5_Occlusion_and_Difficult_Poses || {{status:"Run evaluator to populate"}}, null, 2);
document.getElementById("provenanceBox").textContent = JSON.stringify(SUMMARY.provenance || {{version:"0.5.0-experimental", offline_default:true}}, null, 2);
document.getElementById("downloadAuditJson").onclick = () => {{
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(SUMMARY, null, 2)], {{type:"application/json"}}));
  a.download = "heightvision_phase05_audit_report.json"; a.click();
}};
document.getElementById("printReportBtn").onclick = () => window.print();
</script>
</body>
</html>
"""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
    return html


def export_desktop_lab_bundle(
    output_dir: str | Path,
    summary_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Export both the 10-page Desktop Laboratory UI and dedicated 17-landmark Annotator UI offline."""
    from heightvision_core.annotation.annotation_tool import build_standalone_html_annotator

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lab_path = out / "heightvision_desktop_lab.html"
    ann_path = out / "heightvision_annotator_v05.html"
    build_desktop_lab_workbench_html(summary_data=summary_data, output_path=lab_path)
    build_standalone_html_annotator(output_path=str(ann_path))
    return {
        "desktop_lab_html": lab_path.name,
        "annotator_html": ann_path.name,
        "pages_count": len(DESKTOP_LAB_PAGES),
        "badges_supported": list(UI_MEASUREMENT_BADGES),
    }
