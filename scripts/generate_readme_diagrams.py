#!/usr/bin/env python3
"""Generate standalone publication-grade EN & ZH architecture SVGs for READMEs.

Reuses the exact visual design, lane geometry, pill hierarchy, and color palette
of `frontend/src/console/HarnessFlowView.tsx` with self-contained inline styles
and solid light canvas so GitHub renders them crisply in both Light and Dark modes.
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = REPO_ROOT / "assets" / "readme" / "diagrams"

SHARED_STYLE = """
  text {
    font-family: "Inter", "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
  }
  .mono {
    font-family: "JetBrains Mono", "DejaVu Sans Mono", ui-monospace, SFMono-Regular, monospace;
  }
  .canvas-bg { fill: #f4f7fb; stroke: #d8e1ec; stroke-width: 1.5; }
  .canvas-hdr-eyebrow { font-size: 11px; font-weight: 800; letter-spacing: 0.06em; fill: #0369a1; }
  .canvas-hdr-title { font-size: 18px; font-weight: 800; fill: #0f172a; }
  .canvas-hdr-sub { font-size: 11.5px; font-weight: 500; fill: #475569; }
  .flow-lane { stroke-width: 1.8; }
  .lane-external { fill: #f8fafc; stroke: #b9c8db; stroke-width: 1.4; stroke-dasharray: 6 4; }
  .lane-core-s2 { fill: #f5f3ff; stroke: #c4b5fd; stroke-width: 2; }
  .lane-core-s1 { fill: #f0fdf4; stroke: #86efac; stroke-width: 2; }
  .lane-core-s0 { fill: #fef3c7; stroke: #f59e0b; stroke-width: 2; }
  .lane-pill-bg-ext { fill: #ffffff; stroke: #b9c8db; stroke-width: 1.2; }
  .lane-pill-bg-s2 { fill: #7c3aed; stroke: #7c3aed; stroke-width: 1.2; }
  .lane-pill-bg-s1 { fill: #15803d; stroke: #15803d; stroke-width: 1.2; }
  .lane-pill-bg-s0 { fill: #b45309; stroke: #b45309; stroke-width: 1.2; }
  .lane-pill-text { font-size: 11px; font-weight: 800; fill: #334155; }
  .lane-pill-text-inv { font-size: 11px; font-weight: 800; fill: #ffffff; }
  .edge-main { fill: none; stroke: #64748b; stroke-width: 2; }
  .edge-s0 { fill: none; stroke: #d97706; stroke-width: 2.2; }
  .edge-prompt { fill: none; stroke: #7c3aed; stroke-width: 2; }
  .edge-cycle { fill: none; stroke: #0284c7; stroke-width: 2; stroke-dasharray: 6 4; }
  .pill-bg-main { fill: #ffffff; stroke: #b9c8db; stroke-width: 1.1; }
  .pill-bg-s0 { fill: #fef3c7; stroke: #f59e0b; stroke-width: 1.1; }
  .pill-bg-prompt { fill: #f5f3ff; stroke: #c4b5fd; stroke-width: 1.1; }
  .pill-bg-cycle { fill: #e0f2fe; stroke: #7dd3fc; stroke-width: 1.1; }
  .pill-txt-main { font-size: 10px; font-weight: 700; fill: #334155; }
  .pill-txt-s0 { font-size: 10px; font-weight: 700; fill: #92400e; }
  .pill-txt-prompt { font-size: 10px; font-weight: 700; fill: #4c1d95; }
  .pill-txt-cycle { font-size: 10px; font-weight: 700; fill: #0369a1; }
  .card-box { fill: #ffffff; stroke: #b9c8db; stroke-width: 1.5; }
  .card-entry { fill: #ffffff; stroke: #94a3b8; stroke-width: 1.6; }
  .card-s2 { fill: #ffffff; stroke: #a78bfa; stroke-width: 1.7; }
  .card-prompt { fill: #f5f3ff; stroke: #7c3aed; stroke-width: 2.2; }
  .card-llm { fill: #ffffff; stroke: #8b5cf6; stroke-width: 1.8; }
  .card-tool { fill: #ffffff; stroke: #38bdf8; stroke-width: 1.7; }
  .card-s1 { fill: #ffffff; stroke: #22c55e; stroke-width: 1.8; }
  .card-s0 { fill: #ffffff; stroke: #f59e0b; stroke-width: 1.9; }
  .card-infra { fill: #ffffff; stroke: #94a3b8; stroke-width: 1.4; }
  .card-exit-ok { fill: #dcfce7; stroke: #22c55e; stroke-width: 1.8; }
  .card-exit-warn { fill: #fef3c7; stroke: #f59e0b; stroke-width: 1.8; }
  .card-exit-err { fill: #fee2e2; stroke: #ef4444; stroke-width: 2; }
  .badge-entry { fill: #e2e8f0; }
  .badge-s2 { fill: #ede9fe; }
  .badge-prompt { fill: #7c3aed; }
  .badge-llm { fill: #ede9fe; }
  .badge-tool { fill: #e0f2fe; }
  .badge-s1 { fill: #dcfce7; }
  .badge-s0 { fill: #fef3c7; }
  .badge-infra { fill: #e2e8f0; }
  .badge-exit-ok { fill: #15803d; }
  .badge-exit-warn { fill: #b45309; }
  .badge-exit-err { fill: #dc2626; }
  .badge-txt { font-size: 10px; font-weight: 800; fill: #1e293b; }
  .badge-txt-inv { font-size: 10px; font-weight: 800; fill: #ffffff; }
  .card-title { font-size: 13px; font-weight: 800; fill: #0f172a; }
  .card-title-hero { font-size: 14.5px; font-weight: 800; fill: #3b0764; }
  .card-sub { font-size: 10.2px; fill: #475569; }
  .cta-bg { fill: #7c3aed; }
  .cta-txt { font-size: 10.2px; font-weight: 700; fill: #ffffff; }
"""

MARKERS = """
  <defs>
    <marker id="arrMain" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
    </marker>
    <marker id="arrS0" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
    </marker>
    <marker id="arrPrompt" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed"/>
    </marker>
    <marker id="arrCycle" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0284c7"/>
    </marker>
    <marker id="arrRt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
    </marker>
  </defs>
"""


def build_diagram_0(lang: str) -> str:
    is_en = lang == "en"
    y_off = 96
    body = f"""
  <g transform="translate(0, {y_off})">
    <!-- Legend bar -->
    <g transform="translate(28, 0)">
      <line x1="0" y1="8" x2="26" y2="8" stroke="#d97706" stroke-width="2.4"/>
      <text x="34" y="12" class="card-sub" style="font-weight:700;fill:#92400e;">{html.escape("Sync Blocking Call" if is_en else "实线：同步阻塞调用")}</text>
      <line x1="210" y1="8" x2="236" y2="8" stroke="#0284c7" stroke-width="2.2" stroke-dasharray="5 3.5"/>
      <text x="244" y="12" class="card-sub" style="font-weight:700;fill:#0369a1;">{html.escape("Async Event / Non-Blocking" if is_en else "虚线：异步事件 / 非阻塞派发")}</text>
      <line x1="470" y1="6" x2="496" y2="6" stroke="#dc2626" stroke-width="1.8"/>
      <line x1="470" y1="10" x2="496" y2="10" stroke="#dc2626" stroke-width="1.8"/>
      <text x="504" y="12" class="card-sub" style="font-weight:700;fill:#b91c1c;">{html.escape("Hard Real-Time Signal (<1ms / <35ms)" if is_en else "红双线：硬实时无锁信号 (<1ms / <35ms)")}</text>
    </g>

    <!-- 4 Horizontal Swimlanes -->
    <rect x="20" y="24" width="1080" height="72" rx="12" class="lane-external"/>
    <text x="34" y="54" class="card-title">{html.escape("Thin Front" if is_en else "薄前厅/路由")}</text>
    <text x="34" y="73" class="card-sub">16/24 kHz · 0 Hz Vis</text>

    <rect x="20" y="106" width="1080" height="114" rx="12" class="lane-core-s2"/>
    <text x="34" y="148" class="card-title" style="fill:#5b21b6;">System 2</text>
    <text x="34" y="167" class="card-sub" style="font-weight:700;fill:#6d28d9;">{html.escape("True ReAct" if is_en else "真具身 ReAct")}</text>
    <text x="34" y="184" class="card-sub">0.5-1 Hz + 5 Hz</text>

    <rect x="20" y="230" width="1080" height="72" rx="12" class="lane-core-s1"/>
    <text x="34" y="260" class="card-title" style="fill:#15803d;">System 1</text>
    <text x="34" y="279" class="card-sub">30 Hz VLA / 1 Hz</text>

    <rect x="20" y="312" width="1080" height="72" rx="12" class="lane-core-s0"/>
    <text x="34" y="342" class="card-title" style="fill:#b45309;">System 0</text>
    <text x="34" y="361" class="card-sub">&lt;1ms / &lt;35ms</text>

    <!-- Left Hard-RT Bypass Rail -->
    <path d="M 212 60 L 172 60 L 172 348 L 208 348" fill="none" stroke="#dc2626" stroke-width="4.4" stroke-linejoin="round"/>
    <path d="M 212 60 L 172 60 L 172 348 L 208 348" fill="none" stroke="#f4f7fb" stroke-width="1.6" stroke-linejoin="round"/>
    <path d="M 212 60 L 172 60 L 172 348 L 208 348" fill="none" stroke="none" marker-end="url(#arrRt)"/>
    <rect x="148" y="204" width="48" height="20" rx="5" fill="#fef2f2" stroke="#dc2626" stroke-width="1.2"/>
    <text x="172" y="218" text-anchor="middle" class="mono" style="font-size:11px;font-weight:800;fill:#dc2626;">&lt;1ms</text>

    <!-- Lane 0 Boxes -->
    {card(212, 32, 260, 56, "VOICE · INC-1130", 112, "Thin Voice Front-End" if is_en else "语音薄前厅 (INC-1130)", ["16/24 kHz audio · 0 Hz vision · 3 bridge tools" if is_en else "16/24 kHz 音频 · 0 Hz 视觉 · 禁物理工具"], "entry", compact=True)}
    {card(522, 32, 270, 56, "HYBRID ROUTER", 104, "System2ProviderRouter" if is_en else "本地/云端混合路由 + VRAM 仲裁", ["Ollama 4B/2B ⇄ gpt-5.4-mini / deepseek-flash" if is_en else "Ollama 4B/2B ⇄ gpt-5.4-mini / deepseek-flash"], "entry", compact=True)}
    {card(842, 32, 242, 56, "UI & LEDGER", 86, "3D/Naive UI & RunRecorder" if is_en else "双模 UI & Session 飞参录档", ["WS 12Hz · Video/Joints 10Hz · Per-VLM Hz" if is_en else "WS 12Hz · 视频/关节 10Hz · 分模型 Hz"], "infra", compact=True)}

    <!-- Lane 1 Boxes (System 2) -->
    {card(212, 116, 260, 94, "2A/2B · WORLD", 104, "WorldStateEngine (SSOT)" if is_en else "2A/2B · 连续世界状态引擎",
          ["2A Sentinel: 5 Hz CPU (<12ms, 0 VRAM)", "2B VLM: 0.5-1.0 Hz adaptive (0 Hz quiet)", "Mat diff · Hand <200ms · Zone FK · vN"] if is_en else
          ["2A 哨兵：5 Hz CPU (<12ms, 0 显存)", "2B VLM：0.5–1.0 Hz 自适应 (静止 0Hz)", "绿垫差分 · 手闯入<200ms · 分区 FK · vN"], "s2")}
    {card(522, 116, 270, 94, "2C · REACT", 88, "Embodied ReAct (<=12R)" if is_en else "2C · 1-Hop 真具身 ReAct (<=12 轮)",
          ["1-Hop native multimodal + Fast/Slow", "Genuine multi-round reasoning (no glue)", "world_version fence · parallel=False"] if is_en else
          ["1-Hop 原生附帧 · 本地<1s / 云端~2.8s", "真多轮自主规划与异常复盘（绝非胶水）", "版本护栏防陈旧 · 强制 parallel=False"], "prompt")}
    {card(842, 116, 242, 94, "SUPERVISOR", 88, "SkillSupervisor (10 Hz)" if is_en else "SkillSupervisor (10 Hz 异步)",
          ["Collision -> Hard Lock + Human Help", "Non-collision -> 3-signal grip check", "Mat release / Carry-to-mat release"] if is_en else
          ["撞击卡阻 → 原地锁死求助人工", "非撞击 → <35ms 停 + 三信号判持物", "绿垫松爪 / 错仓带回绿垫再放物"], "tool")}

    <!-- Lane 2 Boxes (System 1) -->
    {card(212, 238, 260, 56, "SHM · 15 Hz", 84, "CameraHub / /dev/shm" if is_en else "CameraHub / /dev/shm 零拷贝", ["15 Hz lock-free TOP+WRIST (MAIN excluded)" if is_en else "15 Hz 零拷贝 TOP+WRIST（MAIN 隔离）"], "s1", compact=True)}
    {card(522, 238, 270, 56, "S1 · 30 Hz", 82, "Native LeRobot 0.6.1 VLA" if is_en else "System 1 · VLA 小脑 (30Hz/1Hz)", ["SmolVLA / Pi0.5 / GR00T · Zero-clip pass" if is_en else "SmolVLA / π₀.₅ / GR00T · 原生零限幅"], "s1", compact=True)}
    {card(842, 238, 242, 56, "IPC · 10 Hz", 84, "Worker IPC + PreHold Latch" if is_en else "Worker IPC + 预持位锁存", ["10 Hz joints/load · <35ms cancel_task" if is_en else "10 Hz 关节/负载 · <35ms 抢占"], "s1", compact=True)}

    <!-- Lane 3 Boxes (System 0) -->
    {card(212, 320, 412, 56, "SYSTEM 0 · ISO 10218", 138, "Deterministic Safety Spine & Zone Release" if is_en else "硬实时安全脊髓 & 分区防复夹放物", ["E-Stop/Collision never opens · Zone release 62 deg -> 3-WP Rest" if is_en else "急停/撞击永不松爪 · 绿垫/回垫 62° 放物防复夹 → 3 路点回 Rest"], "s0", compact=True)}
    {card(668, 320, 416, 56, "HARDWARE / 3D", 104, "SO-101 Single-Owner Serial / 3D Twin" if is_en else "SO-101 单线程串口 Actor / 3D 数字孪生", ["30 Hz native servo passthrough · Dual-mode 3D Factory & Naive" if is_en else "30 Hz 原生舵机透传 · 3D Factory & Naive 双模同步"], "s0", compact=True)}

    <!-- Async / Sync / Hard-RT Edges -->
    <path d="M 472 60 L 519 60" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 657 88 L 657 113" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 342 238 L 342 213" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 472 266 L 519 266" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 472 163 L 519 163" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 792 148 L 839 148" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 842 178 L 795 178" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 963 116 L 963 91" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 936 210 L 936 235" fill="none" stroke="#dc2626" stroke-width="4.2"/>
    <path d="M 936 210 L 936 235" fill="none" stroke="#f4f7fb" stroke-width="1.5"/>
    <path d="M 936 210 L 936 235" fill="none" stroke="none" marker-end="url(#arrRt)"/>
    <path d="M 984 238 L 984 213" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 842 266 L 795 266" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 700 294 L 700 317" class="edge-s0" marker-end="url(#arrS0)"/>
    <path d="M 624 348 L 664 348" fill="none" stroke="#dc2626" stroke-width="4.2"/>
    <path d="M 624 348 L 664 348" fill="none" stroke="#f4f7fb" stroke-width="1.5"/>
    <path d="M 624 348 L 664 348" fill="none" stroke="none" marker-end="url(#arrRt)"/>
  </g>
"""
    return wrap_svg(
        1120,
        504,
        "Alice Sorting Factory v2.0.0 — System 2/1/0 Real-Time Hz, Call-Flow & Sync/Async Topology" if is_en else "Alice Sorting Factory v2.0.0 — System 2/1/0 实时频率、调用流程与同步/异步结构总图",
        "Real-time frequency (Hz), call-flow, and synchronous vs asynchronous vs hard-RT boundaries across Thin Voice Front-End, Embodied System 2 ReAct, System 1 30Hz VLA, and System 0 ISO 10218 Spine.",
        "ALICE SORTING FACTORY v2.0.0 · DIAGRAM 00 / HZ · CALL-FLOW · SYNC VS ASYNC" if is_en else "ALICE SORTING FACTORY v2.0.0 · 图 ⓪ 频率 (Hz) · 调用流程 · 同步/异步总图",
        "Real-Time Frequency (Hz), Call-Flow & Sync vs Async Boundary" if is_en else "System 2 / 1 / 0 实时频率（Hz）· 调用流程 · 同步/异步边界结构总图",
        "5 Hz CPU Sentinel (0 VRAM) · 0.5-1.0 Hz Adaptive VLM (Local Ollama / Cloud Edge) · 30 Hz Zero-Clip VLA · <1ms E-Stop / <35ms Preempt" if is_en else "5 Hz CPU 哨兵（0 显存）· 0.5–1.0 Hz 自适应 VLM（本地 Ollama / 云端兜底）· 30 Hz 零限幅 VLA · <1ms 急停 / <35ms 抢占",
        body,
    )


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def edge_pill(cx: float, cy: float, text: str, w: float, tone: str = "main") -> str:
    return (
        f'<g>'
        f'<rect x="{cx - w / 2:.1f}" y="{cy - 10:.1f}" width="{w:.1f}" height="20" rx="10" class="pill-bg-{tone}"/>'
        f'<text x="{cx:.1f}" y="{cy + 3.6:.1f}" text-anchor="middle" class="mono pill-txt-{tone}">{esc(text)}</text>'
        f'</g>'
    )


def lane_pill(x: float, y: float, w: float, text: str, tone: str) -> str:
    txt_cls = "lane-pill-text" if tone == "ext" else "lane-pill-text-inv"
    return (
        f'<g>'
        f'<rect x="{x}" y="{y}" width="{w}" height="24" rx="12" class="lane-pill-bg-{tone}"/>'
        f'<text x="{x + 12}" y="{y + 16}" class="mono {txt_cls}">{esc(text)}</text>'
        f'</g>'
    )


def card(
    x: float,
    y: float,
    w: float,
    h: float,
    badge: str,
    badge_w: float,
    title: str,
    lines: Iterable[str],
    layer: str,
    *,
    compact: bool = False,
    hero: bool = False,
    cta: str | None = None,
) -> str:
    rx = 14 if hero else 11
    inv_badge = layer in ("prompt", "exit-ok", "exit-warn", "exit-err")
    b_txt_cls = "badge-txt-inv" if inv_badge else "badge-txt"
    t_cls = "card-title-hero" if hero else "card-title"
    title_y = y + (48 if hero else (39 if compact else 46))
    first_y = y + (70 if hero else (56 if compact else 65))
    gap = 19 if hero else (15.5 if compact else 18)

    parts = [
        f'<g>',
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" class="card-{layer}"/>',
        f'<rect x="{x + 11}" y="{y + 9}" width="{badge_w}" height="19" rx="9.5" class="badge-{layer}"/>',
        f'<text x="{x + 11 + badge_w / 2:.1f}" y="{y + 22}" text-anchor="middle" class="mono {b_txt_cls}">{esc(badge)}</text>',
        f'<text x="{x + 12}" y="{title_y}" class="{t_cls}">{esc(title)}</text>',
    ]
    for idx, ln in enumerate(lines):
        parts.append(
            f'<text x="{x + 12}" y="{first_y + idx * gap:.1f}" class="mono card-sub">{esc(ln)}</text>'
        )
    if cta:
        parts.append(
            f'<rect x="{x + 12}" y="{y + h - 34}" width="{w - 24}" height="24" rx="12" class="cta-bg"/>'
            f'<text x="{x + w / 2:.1f}" y="{y + h - 18.2:.1f}" text-anchor="middle" class="mono cta-txt">{esc(cta)}</text>'
        )
    parts.append("</g>")
    return "\n  ".join(parts)


def wrap_svg(w: int, h: int, title: str, desc: str, eyebrow: str, heading: str, sub: str, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="svg-title svg-desc">
  <title id="svg-title">{esc(title)}</title>
  <desc id="svg-desc">{esc(desc)}</desc>
  <style>{SHARED_STYLE}</style>
  {MARKERS}
  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="18" class="canvas-bg"/>
  <text x="28" y="30" class="mono canvas-hdr-eyebrow">{esc(eyebrow)}</text>
  <text x="28" y="54" class="canvas-hdr-title">{esc(heading)}</text>
  <text x="28" y="73" class="canvas-hdr-sub">{esc(sub)}</text>
  <line x1="24" y1="86" x2="{w - 24}" y2="86" stroke="#d8e1ec" stroke-width="1.2"/>
  {body}
</svg>
"""


def build_diagram_1(lang: str) -> str:
    y_off = 96
    is_en = lang == "en"
    edges = f"""
  <g transform="translate(0, {y_off})">
    <path d="M 995 48 L 995 18 L 404 18 L 404 46" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 224 143 L 284 143" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 522 143 L 594 143" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 828 143 L 892 143" class="edge-s0" marker-end="url(#arrS0)"/>
    <path d="M 124 238 L 124 300 L 995 300 L 995 240" class="edge-s0" marker-end="url(#arrS0)"/>
    <path d="M 760 300 L 760 240" class="edge-s0" marker-end="url(#arrS0)"/>

    {edge_pill(698, 18, "Closed-Loop Obs: Real 6-DOF Joints / stop_reason / Dual-Cam VLM → System 2" if is_en else "闭环观测：真实 6 关节角 / 结束原因 / 双摄 VLM → System 2 决策下一轮或回 Rest", 540 if is_en else 506, "cycle")}
    {edge_pill(254, 118, "Prompt" if is_en else "自然语言", 58, "main")}
    {edge_pill(559, 118, "30Hz VLA" if is_en else "原生透传", 66 if is_en else 64, "prompt")}
    {edge_pill(861, 118, "3-WP" if is_en else "3 路点", 52 if is_en else 56, "s0")}
    {edge_pill(442, 300, "Zero-LLM Fast Bus: Esc/E-Stop <1ms SIGUSR1 · Direct Pick / Return-Rest / Pause <35ms" if is_en else "零 LLM 直通总线：急停 <1ms SIGUSR1 · 直抓单品 / ↩回Rest / ⏸暂停 <35ms 直达 Actor", 584 if is_en else 532, "s0")}

    {card(24, 48, 200, 190, "3D FACTORY / NAIVE" if is_en else "3D 工厂 / 朴素模式", 132 if is_en else 128, "3D Factory & Naive Mode" if is_en else "3D 工厂 & 朴素模式",
          ["· 3D Gate/Workshop + Alice VRM", "· Zero-WebGL Naive Mode + Compare", "· 4-tier voice & SSE text chat", "· Zero-LLM direct / E-Stop (Esc)"] if is_en else ["· 3D 闸门/车间 + Alice VRM", "· 零 WebGL 朴素模式 + 三模型对比", "· 四档实时语音 & SSE 文字", "· 零 LLM 直控 / 持位急停 (Esc)"], "entry")}

    {card(286, 48, 236, 190, "SYSTEM 2 · VLM REACT" if is_en else "SYSTEM 2 · 真具身中枢", 148 if is_en else 140, "Async Embodied ReAct Brain" if is_en else "异步真具身 ReAct 大脑",
          ["· 5Hz Sentinel + 0.5-1Hz VLM", "· 6 atomic tools + SkillSupv", "· Hybrid Ollama / Cloud Edge"] if is_en else ["· 5Hz 哨兵 + 0.5–1Hz VLM", "· 6 原子工具 + 10Hz 异步监督", "· 本地 Ollama / 云端混合路由"], "prompt", hero=True,
          cta="Live System Prompt & WorldState" if is_en else "实时编译 Prompt + 世界状态 SSOT")}

    {card(596, 48, 232, 190, "SYSTEM 1 · 30 Hz", 124, "3-Model VLA Cerebellum" if is_en else "三模型 VLA 原生小脑",
          ["· SmolVLA / π₀.₅ / GR00T N1.7", "· LeRobot 0.6.1 zero-clip pass", "· 0ms IDLE hot-switch & Compare", "· PreHold stall latch + 10Hz IPC"] if is_en else ["· SmolVLA / π₀.₅ / GR00T N1.7", "· 原生 LeRobot 0.6.1 零限幅透传", "· IDLE 零掉力矩热切 & 同帧对比", "· 预持位负载锁存 + 10Hz 遥测"], "s1")}

    {card(894, 48, 202, 190, "SYSTEM 0 · <35 ms", 128, "Physical Safety Spine" if is_en else "物理安全兜底脊髓",
          ["· Collision Lock -> Human Help", "· Zone release 62° -> 3-WP Rest", "· SIGUSR1 hold-position lock", "· 0 ms torque-drop switching"] if is_en else ["· 撞击卡阻 → 锁死求助人工", "· 分区 62° 放物 → 3 路点回位", "· SIGUSR1 原地持位急停锁", "· 全向热切换 · 0 ms 掉力矩"], "s0")}
  </g>
"""
    return wrap_svg(
        1120,
        438,
        "Alice Sorting Factory v2.0.0 — Three-Layer Embodied Architecture Overview" if is_en else "Alice Sorting Factory v2.0.0 — 三层具身架构总览图",
        "Three-layer embodied architecture pairing 3D Factory Mode / Naive Mode and decoupled Voice+VLM System 2 with 3-model native LeRobot 0.6.1 passthrough and a 3-waypoint safety spine.",
        "ALICE SORTING FACTORY v2.0.0 · DIAGRAM 01 / THREE-LAYER OVERVIEW" if is_en else "ALICE SORTING FACTORY v2.0.0 · 图 ① 三层具身总览",
        "Three-Layer Embodied Architecture (System 2 / System 1 / System 0)" if is_en else "三层具身架构总览（System 2 / System 1 / System 0）",
        "3 Physical Minimal Invariants: Single-Owner SOFollower Handle (0 ms torque drop) · SIGUSR1 Hold-Position E-Stop · Exclusive /dev/shm V4L2 Relay" if is_en else "严守 3 条物理最小不变量：单句柄 0 ms 掉力矩切换 · SIGUSR1 持位急停 · /dev/shm 独占双摄零 EBUSY 中继",
        edges,
    )


def build_diagram_2(lang: str) -> str:
    y_off = 96
    is_en = lang == "en"
    body = f"""
  <g transform="translate(0, {y_off})">
    <rect x="52" y="16" width="1056" height="118" rx="14" class="flow-lane lane-external"/>
    <rect x="52" y="166" width="1056" height="556" rx="16" class="flow-lane lane-core-s2"/>
    <rect x="52" y="746" width="1056" height="142" rx="14" class="flow-lane lane-external"/>

    <path d="M 384 89 L 424 89" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 752 89 L 792 89" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 943 122 L 943 150 L 580 150 L 580 206" class="edge-prompt" marker-end="url(#arrPrompt)"/>
    <path d="M 1092 89 L 1136 89 L 1136 836 L 1093 836" class="edge-s0" marker-end="url(#arrS0)"/>
    <path d="M 580 326 L 580 356" class="edge-prompt" marker-end="url(#arrPrompt)"/>

    <path d="M 970 267 L 1084 267 L 1084 784 L 165 784 L 165 798" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 372 784 L 372 798" class="edge-s0" marker-end="url(#arrS0)"/>
    <path d="M 579 784 L 579 798" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 786 784 L 786 798" class="edge-s0" marker-end="url(#arrS0)"/>

    <path d="M 580 430 L 580 446" class="edge-main"/>
    <path d="M 187 446 L 949 446" class="edge-main"/>
    <path d="M 187 446 L 187 462" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 441 446 L 441 462" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 695 446 L 695 462" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 949 446 L 949 462" class="edge-s0" marker-end="url(#arrS0)"/>

    <path d="M 187 612 L 187 626" class="edge-main"/>
    <path d="M 441 612 L 441 626" class="edge-main"/>
    <path d="M 695 612 L 695 626" class="edge-main"/>
    <path d="M 949 612 L 949 626" class="edge-main"/>
    <path d="M 187 626 L 949 626" class="edge-main"/>
    <path d="M 580 626 L 580 638" class="edge-cycle" marker-end="url(#arrCycle)"/>
    <path d="M 190 675 L 26 675 L 26 267 L 188 267" class="edge-cycle" marker-end="url(#arrCycle)"/>

    {lane_pill(66, 24, 536 if is_en else 454, "ENTRY GATES · Dual-Path Routing (Chat → ReAct · Direct/E-Stop → Fast Bus)" if is_en else "ENTRY GATES · S0 双通道分流（自然语言入环 · 直控/急停旁路）", "ext")}
    {lane_pill(66, 174, 598 if is_en else 516, "REACT CORE LOOP · Minimalist Standard Tool-Calling (<=12 Rounds · Zero Hidden Traps)" if is_en else "REACT CORE LOOP · 极简标准 Tool-Calling（上限 12 轮 · 零隐藏拦截）", "s2")}
    {lane_pill(66, 754, 554 if is_en else 476, "EXIT STATES · Clean Convergence, <35ms Preemption & SIGUSR1 Hard Interrupt" if is_en else "EXIT STATES · 清晰终态收敛与 <35ms 热抢占 / 急停出口", "ext")}

    {edge_pill(762, 150, "Natural Language → Loop (No Key → Direct)" if is_en else "自然语言进入循环（无 Key 直接诚实提示用直控）", 312 if is_en else 296, "prompt")}
    {edge_pill(1044, 150, "E-Stop <1ms" if is_en else "急停旁路 <1ms", 104, "s0")}
    {edge_pill(580, 342, "Emit function_call" if is_en else "发出 function_call", 136, "prompt")}
    {edge_pill(1036, 242, "Converge" if is_en else "收敛退出", 78, "main")}
    {edge_pill(108, 244, "round + 1 Reason" if is_en else "round + 1 继续推理", 138, "cycle")}
    {edge_pill(952, 734, "No tool_call / Cap / Preempt → Exit" if is_en else "无 tool_call / 满轮 / 抢占 → 退出", 232 if is_en else 214, "main")}

    {card(68, 56, 316, 66, "ENTRY · DUAL", 96, "Chat Input vs Zero-LLM Direct Bar" if is_en else "对话输入 vs 零 LLM 直控条",
          ["Chat/Templates → ReAct · Direct buttons → REST"] if is_en else ["对话/模板入 ReAct · 按钮直控/回Rest走 REST"], "entry", compact=True)}
    {card(426, 56, 326, 66, "S0 · PREEMPT", 104, "Busy-Session Preemption (<35 ms)" if is_en else "忙碌会话抢占前置 (<35 ms)",
          ["cancel_turn + cancel_task hold immediately"] if is_en else ["会话忙碌先 cancel_turn + cancel_task 原地持位"], "s0", compact=True)}
    {card(794, 56, 298, 66, "S0 · INIT", 84, "Compile Prompt & Live Snapshot" if is_en else "编译极简 Prompt & 实时快照",
          ["Sample 6-DOF + Rest envelope · round=1"] if is_en else ["采样 6 关节+Rest包络 · round=1 · 零隐式预算锁"], "s2", compact=True)}

    {card(190, 208, 780, 118, "S1 · REASON (System-2 Decoupled Voice / LLM Decision Hub)" if is_en else "S1 · REASON (System 2 解耦语音 / LLM 决策中枢)", 352 if is_en else 318,
          "Situational Reasoning & Single-Purpose Tool Orchestration (WorldSnapshot Refreshed Each Round)" if is_en else "态势推理与单职责工具编排（每轮头部动态刷新 WorldSnapshot 实况）",
          [
              "1. Occlusion & freshness check: retract to Rest if blocking TOP; rescan via T2 whenever inventory is stale",
              "2. Native VLA pick: call T3 (30 Hz zero-clip LeRobot, 20 s cap); inventory marks stale after every attempt",
              "3. Honest convergence: report real stop_reason & timeouts verbatim; never auto-retry blindly out of Rest",
          ] if is_en else [
              "① 遮挡与新鲜度检查：若机械臂挡住 TOP 先调 T4 归位；凡库存标记 stale 先调 T2 双摄重盘点",
              "② 原生 VLA 抓放：调 T3 运行原生 30Hz 零限幅 LeRobot（上限 20s）；每次执行后库存自动标 stale",
              "③ 诚实收敛汇报：如实回报 stop_reason 与超时状态，机械臂未归位超时严禁盲目重抓",
          ], "prompt", hero=True)}

    {card(250, 358, 660, 72, "S2 · DISPATCH GATE", 142,
          "ToolExecutor Non-Blocking Safety Gate (Schema + E-Stop + Motion/Timeout Guards)" if is_en else "ToolExecutor 非阻塞安全闸门（Schema 校验 + 急停互锁 + 运动/超时守卫）",
          ["Exact call_id dedup · Motion scan lock · Post-timeout Rest guard · Unified tool_exec trace"] if is_en else ["精确 call_id 去重 · 运动中拦截扫台 · 超时未归位拦截盲重抓 · 全量写入 tool_exec 追踪"], "tool", compact=True)}

    {card(68, 464, 238, 148, "TOOL 1 · STATE" if is_en else "TOOL 1 · 世界实况", 112 if is_en else 122, "get_world_state / pose",
          ["Role: Read SSOT & 6-DOF", "Args: {} (<2 ms)", "Exec: Zone FK + version", "Obs: mat/bins/lock/Hz"] if is_en else ["职责：只读世界状态与 6 关节", "参数：{ }（无参 · <2 ms）", "执行：分区 FK + 版本号", "观测：绿垫/三仓/碰撞锁/Hz"], "s2")}
    {card(322, 464, 238, 148, "TOOL 2 · VISION" if is_en else "TOOL 2 · 双摄视觉", 122, "inspect_sorting_station",
          ["Role: Scan or mid-run check", "Args: { mode, reason? }", "Exec: TOP+WRIST (0.5-1Hz)", "Obs: SKUs/grip/anomaly"] if is_en else ["职责：扫台 / 运动中实时监督", "参数：{ mode, reason? }", "执行：TOP+WRIST（0.5–1Hz）", "观测：绿垫/持物/错包/手闯入"], "s2")}
    {card(576, 464, 238, 148, "TOOL 3 · VLA" if is_en else "TOOL 3 · 监督抓放", 112 if is_en else 122, "execute_vla_pick_and_place",
          ["Role: Supervised 30Hz VLA", "Args: { sku_id, world_ver }", "Exec: Zero-clip + 10Hz Supv", "Obs: stop_reason/anomaly"] if is_en else ["职责：受监督原生 30Hz VLA", "参数：{ sku_id, world_ver }", "执行：零限幅 + 10Hz 异步监督", "观测：stop_reason/异常/持物"], "s1")}
    {card(830, 464, 238, 148, "TOOL 4 · RELEASE" if is_en else "TOOL 4 · 分区放物回位", 128, "pause_hold / return_rest",
          ["Role: Hold / Zone Release", "Args: { release_mode }", "Exec: 62° release -> 3-WP", "Obs: Collision NEVER opens"] if is_en else ["职责：原地停 / 分区安全放物", "参数：{ release_mode }", "执行：62° 防复夹放物 → 3 路点", "观测：撞击锁止永不自动松爪"], "s0")}

    {card(190, 640, 780, 70, "S4 · OBSERVE", 110,
          "Verbatim Single-Purpose Observation Loopback (role='tool' · Zero Hidden VLM Nesting)" if is_en else "单职责真实观测封装回流（追加 role='tool' / function_call_output · 无隐式 VLM 嵌套）",
          ["No guessing: real joints, stop_reason, and explicit VLM JSON flow back into the next S1_REASON round"] if is_en else ["严禁空口猜测：将实测关节角、stop_reason 与显式双摄盘点 JSON 送回左侧闭环总线进入下一轮 S1_REASON"], "tool", compact=True)}

    {card(68, 800, 195, 76, "DONE · COMPLETE" if is_en else "DONE · 自然完成", 112 if is_en else 104, "Goal Complete Exit" if is_en else "目标达成正常收敛",
          ["No tool_call emitted", "Concise operator summary"] if is_en else ["无 tool_call 结束循环", "输出简洁口语结果汇报"], "exit-ok", compact=True)}
    {card(275, 800, 195, 76, "REST · PARKED" if is_en else "REST · 安全归位", 104, "3-WP Retract Done" if is_en else "3 路点回 Rest 完成",
          ["T4 or Direct Return-Rest", "Parked or lag-safe hover"] if is_en else ["T4 或直控 ↩回Rest 达成", "停泊 Rest 或肩滞后悬停"], "exit-warn", compact=True)}
    {card(482, 800, 195, 76, "CAP · TIMEOUT" if is_en else "CAP · 超时 / 满轮", 108 if is_en else 112, "20s Cap / 12 Rounds" if is_en else "满 20s 或满 12 轮",
          ["Holds real pose cleanly", "Zero mid-air heuristics"] if is_en else ["原生持位返回真实关节角", "不强行半空截停或注入"], "entry", compact=True)}
    {card(689, 800, 195, 76, "HOT · PREEMPT" if is_en else "HOT · 热切 / 暂停", 108 if is_en else 110, "<35ms Hot-Switch" if is_en else "<35ms 抢占切任务",
          ["New SKU / Pause to IDLE", "Generation-guarded state"] if is_en else ["直控换 SKU / ⏸ 暂停持位", "世代守卫杜绝状态污染"], "exit-warn", compact=True)}
    {card(896, 800, 195, 76, "E-STOP · LOCK" if is_en else "E-STOP · 硬中断", 104, "SIGUSR1 Hold Lock" if is_en else "SIGUSR1 持位急停",
          ["Esc / Red Button (<1ms)", "Holds pose · Freezes chat"] if is_en else ["Esc / 急停按钮 (<1 ms)", "原地锁死 · 冻结对话"], "exit-err", compact=True)}
  </g>
"""
    return wrap_svg(
        1160,
        1002,
        "Alice Sorting Factory v2.0.0 — Closed-Loop ReAct State Machine & 4 Single-Purpose Tools" if is_en else "Alice Sorting Factory v2.0.0 — 闭环 ReAct 状态机与 4 大单职责工具调用图",
        "Standalone ReAct Tool-Calling state machine with busy preemption, non-blocking ToolExecutor, 4 atomic single-purpose tools, staleness/timeout guards, and 5 clean exit states.",
        "ALICE SORTING FACTORY v2.0.0 · DIAGRAM 02 / REACT STATE MACHINE & 4 TOOLS" if is_en else "ALICE SORTING FACTORY v2.0.0 · 图 ② 独立 ReAct 状态机与 4 工具专图",
        "Closed-Loop ReAct State Machine & 4 Single-Purpose Registered Tools" if is_en else "闭环 ReAct 具身状态机 & 4 大单职责注册工具调用全景图",
        "Single-purpose atomic tools · Post-pick stale rescan · Post-timeout anti-ghost-pick guard · Full <35 ms preemption" if is_en else "单职责原子工具 · 抓后库存标 stale 重扫 · 超时未归位防盲重抓 · 全向 <35 ms 零掉臂热切换",
        body,
    )


def build_diagram_3(lang: str) -> str:
    y_off = 96
    is_en = lang == "en"
    body = f"""
  <g transform="translate(0, {y_off})">
    <rect x="44" y="10" width="1064" height="144" rx="14" class="flow-lane lane-external"/>
    <rect x="44" y="186" width="1064" height="430" rx="16" class="flow-lane lane-core-s2"/>
    <rect x="44" y="654" width="1064" height="172" rx="16" class="flow-lane lane-core-s1"/>
    <rect x="44" y="862" width="1064" height="164" rx="16" class="flow-lane lane-core-s0"/>
    <rect x="44" y="1064" width="1064" height="120" rx="14" class="flow-lane lane-external"/>

    <path d="M 358 95 L 400 95" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 702 95 L 776 95" class="edge-s0" marker-end="url(#arrS0)"/>
    <path d="M 1090 95 L 1134 95 L 1134 959 L 1092 959" class="edge-s0" marker-end="url(#arrS0)"/>
    <path d="M 1134 755 L 1092 755" class="edge-s0" marker-end="url(#arrS0)"/>
    <path d="M 1090 543 L 1134 543" class="edge-s0"/>
    <path d="M 560 140 L 560 242" class="edge-prompt" marker-end="url(#arrPrompt)"/>
    <path d="M 560 231 L 194 231 L 194 242" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 332 290 L 372 290" class="edge-prompt" marker-end="url(#arrPrompt)"/>
    <path d="M 332 394 L 372 394" class="edge-prompt" marker-end="url(#arrPrompt)"/>
    <path d="M 734 342 L 770 342" class="edge-prompt" marker-end="url(#arrPrompt)"/>
    <path d="M 930 440 L 930 484" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 812 486 L 812 463 L 204 463 L 204 484" class="edge-prompt" marker-end="url(#arrPrompt)"/>
    <path d="M 772 543 L 736 543" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 560 600 L 560 690 L 296 690 L 296 698" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 542 755 L 590 755" class="edge-main" marker-end="url(#arrMain)"/>
    <path d="M 841 810 L 841 904" class="edge-s0" marker-end="url(#arrS0)"/>
    <path d="M 592 959 L 544 959" class="edge-s0" marker-end="url(#arrS0)" marker-start="url(#arrS0)"/>
    <path d="M 841 1012 L 841 1045 L 20 1045 L 20 634 L 472 634 L 472 602" class="edge-cycle" marker-end="url(#arrCycle)"/>

    {lane_pill(58, 18, 496 if is_en else 448, "EXTERNAL ENTRY & DIRECT ROUTING · Outside Core Layers (UI & REST)" if is_en else "外部接入与直控/抢占路由 · Outside Core Layers（Chatbot & REST）", "ext")}
    {lane_pill(58, 195, 538 if is_en else 498, "SYSTEM 2 · Minimalist Cognitive Planning & Tool-Calling (<=12 Rounds · VLM)" if is_en else "SYSTEM 2 · 极简认知规划与标准 Tool-Calling（≤12 轮 · VLM）", "s2")}
    {lane_pill(58, 663, 528 if is_en else 488, "SYSTEM 1 · 30Hz Native Zero-Clip Cerebellum (LeRobot 0.6.1 · 20s Cap)" if is_en else "SYSTEM 1 · 30Hz 原生零限幅透传小脑（LeRobot 0.6.1 · 上限 20s）", "s1")}
    {lane_pill(58, 871, 538 if is_en else 488, "SYSTEM 0 · Zero-Drop Physical Safety Spine (3-WP Retract · SIGUSR1 E-Stop)" if is_en else "SYSTEM 0 · 物理安全零掉臂兜底层（3 路点防刮板 · SIGUSR1 急停）", "s0")}
    {lane_pill(58, 1072, 428 if is_en else 386, "OBSERVABILITY & KEY ISOLATION · Outside Core Layers" if is_en else "外部可观测性与安全基建 · Outside Core Layers", "ext")}

    {edge_pill(740, 72, "Direct" if is_en else "直控/急停", 66, "s0")}
    {edge_pill(560, 170, "Chat → ReAct" if is_en else "自然语言入 ReAct", 124, "prompt")}
    {edge_pill(1018, 170, "Zero-LLM Bus <35ms → S1/S0" if is_en else "零 LLM 直达总线 <35ms → S1/S0", 214, "s0")}
    {edge_pill(930, 463, "tool_calls", 78, "main")}
    {edge_pill(495, 463, "role=tool Verbatim Obs → Next REASON" if is_en else "role=tool 真实观测回流下一轮 REASON", 252, "prompt")}
    {edge_pill(560, 634, "Canonical English Task" if is_en else "原生 30Hz 规范英文指令", 166, "main")}
    {edge_pill(246, 634, "Explicit Dual-Cam VLM" if is_en else "显式双摄 VLM 复检回路", 176, "cycle")}
    {edge_pill(841, 844, "<35ms Bidirectional Hot-Switch" if is_en else "双向 <35ms 热切 ↔ System 0 回 Rest", 236, "s0")}
    {edge_pill(445, 1045, "Feedback Loop: System 1/0 Real Joints & Stop Reason → System 2 Next Decision" if is_en else "闭环 Cycle：System 1/0 真实关节与结束原因 → System 2 显式复检或下一轮决策", 548 if is_en else 532, "cycle")}

    {card(60, 50, 298, 90, "1", 26, "3D Factory Mode & Naive Mode" if is_en else "3D 工厂模式 & 朴素模式入口",
          ["3D Gate/Workshop + Alice VRM + 3-Screen", "4-tier voice · 🧰 Naive Switch · 3-VLA"] if is_en else ["3D 闸门/车间 + Alice VRM + 三屏台", "四档语音 · 🧰 朴素模式切换 · 三模型对比"], "entry")}
    {card(402, 50, 300, 90, "2", 26, "E-Stop Bypass & Busy Preempt" if is_en else "急停旁路 & 忙碌抢占分流",
          ["E-Stop <1ms · Busy → cancel_task hold", "Honest missing-key prompt · Direct bar live"] if is_en else ["纯急停 <1ms 穿透 · 忙碌先 cancel_task", "无 Key 诚实提示（零 LLM 直控始终可用）"], "entry")}
    {card(778, 50, 312, 90, "2A", 32, "Direct REST & SIGUSR1 Fast Bus" if is_en else "零 LLM 直控 & SIGUSR1 快车道",
          ["E-Stop <1ms SIGUSR1 holds live joints", "SKU switch / Retract / Pause <35ms"] if is_en else ["急停 <1ms SIGUSR1 锁死原地", "↩回Rest / ⏸暂停 / 换SKU <35ms 热切"], "s0")}

    {card(60, 244, 272, 92, "3A", 32, "WorldSnapshot Live Sampler" if is_en else "WorldSnapshot 实时真机采样",
          ["lerobot-rollout · live worker_state", "6-DOF joints + Rest env + stale flag"] if is_en else ["lerobot-rollout · 实时真机进程态", "6 关节 + Rest 包络 + 库存新鲜度"], "s2")}
    {card(60, 348, 272, 92, "3B", 32, "6 Atomic ReAct Tool Schemas" if is_en else "6 大具身 ReAct 工具 Schema",
          ["world_state / inspect / pick", "pause_hold / return_rest / wait"] if is_en else ["world_state / inspect / pick", "pause_hold / return_rest / wait"], "s2")}
    {card(374, 244, 360, 196, "3C · LIVE SYSTEM PROMPT", 168, "Compiled System Prompt" if is_en else "实时编译 System Prompt",
          [
              "Refreshes 6-DOF, Rest & staleness each round",
              "Strict closed-loop rules (rescan / honest timeout)",
              "TOP + WRIST only (MAIN strictly excluded)",
              "Synced EN / ZH + natural-sentence ASR prompt",
          ] if is_en else [
              "每轮重采样 6 关节、Rest 包络与库存状态",
              "闭环守卫条款（陈旧重扫 / 诚实报超时）",
              "仅 TOP+WRIST 可见（MAIN 严格隔离）",
              "中英双语同步 + 自然句领域 ASR 提示",
          ], "prompt", hero=True, cta="Inspected Live via /api/harness/inspect" if is_en else "控制台内支持实时弹窗全文查看与复制")}
    {card(772, 244, 318, 196, "S1", 32, "ReAct S1 · Unified VLM Brain" if is_en else "ReAct S1 · 统一 VLM 编排中枢",
          [
              "Sole System-2 owner (settings.vlm)",
              "Voice front-end: thin bridge only",
              "Standard Tool-Calling · <=12 rounds",
              "Precondition stale/absent/Rest gate",
              "Draft-transaction live switch in UI",
          ] if is_en else [
              "唯一 System-2 编排（settings.vlm）",
              "语音前端仅保留薄桥接（禁物理工具）",
              "标准 Tool-Calling · 上限 12 轮",
              "陈旧/缺物/未归位三重前置门禁",
              "设置中心草稿事务实时热切模型",
          ], "llm")}

    {card(60, 486, 294, 114, "S4", 32, "S4 Observation & Clean Exit" if is_en else "S4 观测回流 & 自然收敛",
          ["Appends verbatim role=tool JSON", "Natural exit when no tool_call", "Unified tool_exec in DebugTraceLedger"] if is_en else ["原样封装 role=tool 真实物理/视觉结果", "支持自由多轮组合，无 tool_call 即结束", "全量工具调用写入 DebugTraceLedger"], "llm")}
    {card(384, 486, 350, 114, "T2", 32, "T2 Dual-Cam VLM (Independent vlm:)" if is_en else "T2 双摄 VLM 盘点（独立 vlm:）",
          ["TOP high-detail + WRIST (384–1280px)", "Independent provider/model from voice", "Counts 3 SKUs, 3 bins & foreign items"] if is_en else ["TOP 高细节 + WRIST（384–1280px）", "独立于语音/对话厂商与模型自由混搭", "自排除机械臂本体 · 返回绿垫/三仓/异物"], "s2")}
    {card(772, 486, 318, 114, "S2", 32, "S2 ToolExecutor Safety Gate" if is_en else "S2 ToolExecutor 非阻塞闸门",
          ["Pydantic strict schema · E-Stop gate", "Exact call_id dedup · Motion scan lock", "Post-timeout out-of-Rest retry guard"] if is_en else ["Pydantic 强校验 · E-Stop 互锁门禁", "精确 call_id 去重 · 运动中锁扫台", "超时未归位拦截盲目重抓"], "tool")}

    {card(60, 700, 482, 110, "T3", 32, "System 1 · 3-Model Native 30Hz Zero-Clip Actor" if is_en else "System 1 · 三模型原生 30Hz 零限幅单主控 Actor",
          [
              "SmolVLA / π₀.₅ / GR00T N1.7 · 0ms IDLE hot-switch + 16GB Compare",
              "Direct SOFollower.send_action (zero slew clipping, full PD pinch)",
              "_active_op_id generation guard · 4-state single thread · /dev/shm relay",
          ] if is_en else [
              "SmolVLA / π₀.₅ / GR00T N1.7 · IDLE 零掉力矩热切 + 16GB 同帧对比",
              "直通 SOFollower.send_action（零软件限幅，完整夹紧预载与硬件保护）",
              "_active_op_id 世代守卫 · 4 态单线程 Actor（0 跨线程串口违例）",
          ], "s1")}
    {card(592, 700, 498, 110, "8A", 32, "PassiveRestWatcher Optional Auto-Finish" if is_en else "PassiveRestWatcher 被动回位早停",
          [
              "Never interrupts mid-air with heuristic grasp-attempt or stall aborts",
              "stop_on_rest=true: finishes only after excursion >=20° & Rest settle 0.6s",
              "20.0s native rollout cap; set stop_on_rest=false for fixed-duration run",
          ] if is_en else [
              "不引入启发式抓空或半空停滞中断，保持原生 VLA 夹持完整性",
              "stop_on_rest=true：离位 ≥20° 后回 Rest 静止 0.6s 才收尾",
              "默认超时上限 20.0s；设 stop_on_rest=false 可退化为固定时长裸跑",
          ], "s1")}

    {card(60, 906, 482, 106, "8C", 32, "SIGUSR1 Hold-Position E-Stop & Broadcast Torque Release" if is_en else "SIGUSR1 无锁自管道持位急停 & 断连卸力",
          [
              "Async-signal-safe os.pipe wakeup (<1 ms) → Goal = Present mid-air lock",
              "Freezes chat (Resume / Disconnect); disconnect broadcasts Torque=0",
              "All-UI-tabs-closed grace auto-parks & releases serial + all V4L2 handles",
          ] if is_en else [
              "异步信号安全 pipe 唤醒（<1 ms）· 写入 Goal=Present 原地锁死",
              "急停冻结对话提供「恢复 / 断开卸力」；断连广播 Torque_Enable=0",
              "所有网页标签关闭超宽限期后自动归位/卸力并释放全部 V4L2 句柄",
          ], "s0")}
    {card(592, 906, 498, 106, "T4", 32, "System 0 · Zone-Aware Safe Release + 3-WP Retract" if is_en else "System 0 · 分区防复夹放物 + 3 路点防刮回位",
          [
              "Collision lock -> NEVER opens jaws; Non-collision -> zone release 62°",
              "Bin/outside loaded -> carry_to_mat_and_release; Mat -> open_and_lift",
              "Closed-loop shoulder barrier at z=+98mm · 1.2°/tick @ 30Hz (<35ms)",
          ] if is_en else [
              "物理撞击锁止永不自动松爪；非撞击按分区安全放物（62° 防复夹）",
              "仓内/越界持物 → 闭爪带回绿垫再放；绿垫持物 → 张开 62° 抬离",
              "路点 2 (z=+98mm) 肩轴收敛栅栏 · 1.2°/tick @ 30Hz（<35ms 抢占）",
          ], "s0")}

    {card(60, 1102, 498, 68, "10", 32, "RunRecorder & DebugTraceLedger (Per-Run Flight Recorder)" if is_en else "RunRecorder 全链路飞行记录仪 & 脱敏账本",
          ["Structured logs + VLM frames always saved · Optional rolling MP4"] if is_en else ["每轮结构化日志+VLM原图完整留档 · 三摄录像按上限手动滚删"], "infra", compact=True)}
    {card(592, 1102, 498, 68, "11", 32, "Isolated API Key Vault (.api.key 0600 + Env)" if is_en else "共享风险隔离 API Key 管理系统（.api.key 0600）",
          ["Memory-only load · Active Voice+VLM key protection · Never echoed"] if is_en else ["只读内存加载 (.api.key 0600) · 保护激活语音/VLM 密钥 · 永不回传明文"], "infra", compact=True)}
  </g>
"""
    return wrap_svg(
        1160,
        1296,
        "Alice Sorting Factory v2.0.0 — Full 16-Node Engineering Orchestration & Concurrency Safety Graph" if is_en else "Alice Sorting Factory v2.0.0 — 完整 16 节点工程编排与并发安全架构图",
        "Full 5-lane 16-node engineering graph covering 3D Factory/Naive entry routing, decoupled Voice+VLM System 2 loop, System 1 3-model native 30Hz passthrough actor, System 0 safety spine, and observability.",
        "ALICE SORTING FACTORY v2.0.0 · DIAGRAM 03 / 16-NODE ENGINEERING GRAPH" if is_en else "ALICE SORTING FACTORY v2.0.0 · 图 ③ 16 节点完整工程编排图",
        "Full 16-Node Engineering Orchestration & Concurrency Safety Architecture" if is_en else "完整 16 节点工程编排与并发安全架构图",
        "Zero software action clipping · Zero EBUSY camera races · Zero cross-thread serial violations · Generation-guarded <35 ms hot-switching" if is_en else "零软件动作限幅 · 零 V4L2 抢占死锁 · 零跨线程串口违例 · 世代守卫全向 <35 ms 热切换",
        body,
    )


def main() -> int:
    for lang in ("en", "zh"):
        out_dir = OUT_BASE / lang
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "00-hz-sync-async-topology.svg").write_text(build_diagram_0(lang), encoding="utf-8")
        (out_dir / "01-three-layer-overview.svg").write_text(build_diagram_1(lang), encoding="utf-8")
        (out_dir / "02-react-state-machine.svg").write_text(build_diagram_2(lang), encoding="utf-8")
        (out_dir / "03-engineering-orchestration.svg").write_text(build_diagram_3(lang), encoding="utf-8")
        print(f"[diagrams] Generated 4 SVGs in {out_dir.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
