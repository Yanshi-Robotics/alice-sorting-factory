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
  </defs>
"""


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

    {card(24, 48, 200, 190, "CONSOLE · ENTRY" if is_en else "CHATBOT · 直控", 112, "Chat & Direct Shell" if is_en else "对话 & 零 LLM 直控壳",
          ["· Natural-language chat", "· Zero-LLM direct pick/rest", "· Hold-position E-Stop (Esc)", "· Startup Gate + VLM picker"] if is_en else ["· 自由对话 + 语义动作模板", "· 直抓单品 / ↩回Rest / ⏸暂停", "· 持位急停物理按钮 (Esc)", "· 门禁切 VLM 模型 + 9/9 体检"], "entry")}

    {card(286, 48, 236, 190, "SYSTEM 2 · REACT" if is_en else "SYSTEM 2 · 极简ReAct", 136, "Harness & Vision Brain" if is_en else "Harness & 视觉大脑",
          ["· Standard Tool-Calling (<=8)", "· 4 single-purpose atomic tools", "· TOP + WRIST only (no MAIN)"] if is_en else ["· 标准 Tool-Calling（≤8 轮）", "· 4 原子单职责工具（无嵌套）", "· 仅 TOP+WRIST 视觉闭环"], "prompt", hero=True,
          cta="Live System Prompt & Snapshot" if is_en else "实时编译 System Prompt + 实况快照")}

    {card(596, 48, 232, 190, "SYSTEM 1 · 30 Hz", 124, "Native SmolVLA Cerebellum" if is_en else "SmolVLA 原生小脑",
          ["· LeRobot 0.6.1 zero-clip pass", "· Full PD pinch + HW torque reg", "· 20s cap + opt. stop_on_rest", "· 4-state single-owner Actor"] if is_en else ["· 原生 LeRobot 0.6.1 零限幅透传", "· 完整夹爪 PD 预载 + 硬件保护", "· 上限 20s · 可选被动回位早停", "· 4 态单线程 Actor · 零半空误杀"], "s1")}

    {card(894, 48, 202, 190, "SYSTEM 0 · <35 ms", 128, "Physical Safety Spine" if is_en else "物理安全兜底脊髓",
          ["· Zero AI / zero FK engine", "· 3-WP retract + lag barrier", "· SIGUSR1 hold-position lock", "· 0 ms torque-drop switching"] if is_en else ["· 零 AI / 零 URDF 矩阵依赖", "· 3 路点防刮板 + 肩轴收敛栅栏", "· SIGUSR1 原地持位急停锁", "· 全向热切换 · 0 ms 掉力矩"], "s0")}
  </g>
"""
    return wrap_svg(
        1120,
        438,
        "Alice Sorting Factory Harness v1.3.1 — Three-Layer Embodied Architecture Overview" if is_en else "Alice Sorting Factory Harness v1.3.1 — 三层具身架构总览图",
        "Minimalist 3-layer embodied architecture with zero-LLM direct bus, native LeRobot 0.6.1 passthrough, and 3-waypoint anti-scrape safety spine.",
        "ALICE SORTING FACTORY HARNESS v1.3.1 · DIAGRAM 01 / THREE-LAYER OVERVIEW" if is_en else "ALICE SORTING FACTORY HARNESS v1.3.1 · 图 ① 三层具身总览",
        "Three-Layer Embodied Architecture (System 2 / System 1 / System 0)" if is_en else "极简三层具身架构总览（System 2 / System 1 / System 0）",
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
    {lane_pill(66, 174, 598 if is_en else 516, "REACT CORE LOOP · Minimalist Standard Tool-Calling (<=8 Rounds · Zero Hidden Traps)" if is_en else "REACT CORE LOOP · 极简标准 Tool-Calling（上限 8 轮 · 零隐藏拦截）", "s2")}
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

    {card(190, 208, 780, 118, "S1 · REASON (System-2 VLM / LLM Decision Hub)" if is_en else "S1 · REASON (System 2 VLM / LLM 决策中枢)", 310 if is_en else 286,
          "Situational Reasoning & Single-Purpose Tool Orchestration (WorldSnapshot Refreshed Each Round)" if is_en else "态势推理与单职责工具编排（每轮头部动态刷新 WorldSnapshot 实况）",
          [
              "1. Occlusion check: if arm_in_rest_envelope=False may block TOP → call T4 return_arm_to_rest before T2 scan",
              "2. Native VLA pick: call T3 (30 Hz zero-clip LeRobot, 20 s cap); explicitly call T2 verify or T4 retract if needed",
              "3. Clean convergence: zero X1-X7 bureaucracy or retry locks; stop emitting tool_calls and report concise facts",
          ] if is_en else [
              "① 视觉先判遮挡：若 arm_in_rest_envelope=False 可能挡 TOP → 先调 T4 回 Rest，再显式调 T2 双摄盘点",
              "② 原生 VLA 抓放：调 T3 跑原生 30Hz 零限幅 LeRobot（默认 20s）；结束后按需显式调 T2 复检或 T4 归位",
              "③ 简洁收敛退出：移除 X1–X7 官僚状态机与重试硬封顶，确认结果后不再发 tool_call 直接口语汇报",
          ], "prompt", hero=True)}

    {card(250, 358, 660, 72, "S2 · DISPATCH GATE", 142,
          "ToolExecutor Non-Blocking Safety Gate (Schema + E-Stop Interlock + Exact call_id Dedup)" if is_en else "ToolExecutor 非阻塞安全闸门（Schema 校验 + E-Stop 互锁 + 精确 call_id 去重）",
          ["Removed 3s semantic dedup (repeated picks never swallowed) · Leaf-only lock · E-Stop blocks motion"] if is_en else ["已移除 3s 语义去重窗（连续抓同 SKU 不吞单） · 急停锁死拦截运动 · 非阻塞叶锁"], "tool", compact=True)}

    {card(68, 464, 238, 148, "TOOL 1 · POSE" if is_en else "TOOL 1 · 姿态感知", 112 if is_en else 122, "get_arm_pose_status",
          ["Role: Read-only pose check", "Args: {} (<2 ms)", "Exec: Read 6-DOF & Rest", "Obs: in_rest, delta deg"] if is_en else ["职责：只读自检当前姿态", "参数：{ }（无参 · <2 ms）", "执行：读取 6 关节与包络", "观测：in_rest_envelope, 偏差°"], "s2")}
    {card(322, 464, 238, 148, "TOOL 2 · VISION" if is_en else "TOOL 2 · 双摄视觉", 122, "inspect_sorting_station",
          ["Role: Explicit scan/verify", "Args: { reason? }", "Exec: TOP+WRIST VLM only", "Obs: 3 SKUs + 3 bins + unk"] if is_en else ["职责：显式扫台 / 抓后复检", "参数：{ reason? }", "执行：TOP+WRIST 双摄盘点", "观测：绿垫3料 + 三仓 + 异物"], "s2")}
    {card(576, 464, 238, 148, "TOOL 3 · VLA" if is_en else "TOOL 3 · 原生 VLA", 112 if is_en else 122, "execute_vla_pick_and_place",
          ["Role: One native 30Hz run", "Args: { sku_id, 20.0s }", "Exec: Zero-clip passthrough", "Obs: dur/Hz/stop_reason"] if is_en else ["职责：只跑一次原生 30Hz VLA", "参数：{ sku_id, 20.0s }", "执行：零限幅透传（无隐藏VLM）", "观测：耗时/Hz/stop_reason/关节"], "s1")}
    {card(830, 464, 238, 148, "TOOL 4 · RETRACT" if is_en else "TOOL 4 · 3 路点归位", 126, "return_arm_to_rest",
          ["Role: Preempt & park Rest", "Args: { reason? }", "Exec: 3-WP + shoulder gate", "Obs: reached_rest/lag_hold"] if is_en else ["职责：抢占并安全归位 Rest", "参数：{ reason? }", "执行：3 路点防刮板+肩轴栅栏", "观测：reached_rest / lag_hold"], "s0")}

    {card(190, 640, 780, 70, "S4 · OBSERVE", 110,
          "Verbatim Single-Purpose Observation Loopback (role='tool' · Zero Hidden VLM Nesting)" if is_en else "单职责真实观测封装回流（追加 role='tool' / function_call_output · 无隐式 VLM 嵌套）",
          ["No guessing: real joints, stop_reason, and explicit VLM JSON flow back into the next S1_REASON round"] if is_en else ["严禁空口猜测：将实测关节角、stop_reason 与显式双摄盘点 JSON 送回左侧闭环总线进入下一轮 S1_REASON"], "tool", compact=True)}

    {card(68, 800, 195, 76, "DONE · COMPLETE" if is_en else "DONE · 自然完成", 112 if is_en else 104, "Goal Complete Exit" if is_en else "目标达成正常收敛",
          ["No tool_call emitted", "Concise operator summary"] if is_en else ["无 tool_call 结束循环", "输出简洁口语结果汇报"], "exit-ok", compact=True)}
    {card(275, 800, 195, 76, "REST · PARKED" if is_en else "REST · 安全归位", 104, "3-WP Retract Done" if is_en else "3 路点回 Rest 完成",
          ["T4 or Direct Return-Rest", "Parked or lag-safe hover"] if is_en else ["T4 或直控 ↩回Rest 达成", "停泊 Rest 或肩滞后悬停"], "exit-warn", compact=True)}
    {card(482, 800, 195, 76, "CAP · TIMEOUT" if is_en else "CAP · 超时 / 满轮", 108 if is_en else 112, "20s Cap / 8 Rounds" if is_en else "满 20s 或满 8 轮",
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
        "Alice Sorting Factory Harness v1.3.1 — Minimalist ReAct State Machine & 4 Single-Purpose Tools" if is_en else "Alice Sorting Factory Harness v1.3.1 — 极简 ReAct 闭环状态机与 4 大单职责工具调用图",
        "Standalone ReAct Tool-Calling state machine with busy preemption, non-blocking ToolExecutor, 4 atomic single-purpose tools, and 5 clean exit states.",
        "ALICE SORTING FACTORY HARNESS v1.3.1 · DIAGRAM 02 / REACT STATE MACHINE & 4 TOOLS" if is_en else "ALICE SORTING FACTORY HARNESS v1.3.1 · 图 ② 独立 ReAct 状态机与 4 工具专图",
        "Minimalist ReAct Loop & 4 Single-Purpose Registered Tools" if is_en else "极简 ReAct 具身闭环状态机 & 4 大单职责注册工具调用全景图",
        "Zero hidden checkpoint_vlm callbacks · Zero 3s semantic dedup · Zero X1-X7 exit bureaucracy · Full <35 ms preemption" if is_en else "零隐式 checkpoint_vlm 嵌套 · 零 3s 语义去重吞单 · 零 X1–X7 官僚状态机 · 全向 <35 ms 零掉臂热切换",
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
    {lane_pill(58, 195, 538 if is_en else 498, "SYSTEM 2 · Minimalist Cognitive Planning & Tool-Calling (<=8 Rounds · VLM)" if is_en else "SYSTEM 2 · 极简认知规划与标准 Tool-Calling（≤8 轮 · VLM）", "s2")}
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

    {card(60, 50, 298, 90, "1", 26, "Console & Zero-LLM Direct Shell" if is_en else "Chatbot & 零 LLM 直控外壳",
          ["Direct SKU / Return-Rest / Pause / Scan", "Gate VLM switcher + EN/ZH toggle"] if is_en else ["直抓单品 / ↩回Rest / ⏸暂停 / 扫描", "门禁切 VLM 模型 + 中英双语切换"], "entry")}
    {card(402, 50, 300, 90, "2", 26, "E-Stop Bypass & Busy Preempt" if is_en else "急停旁路 & 忙碌抢占分流",
          ["E-Stop <1ms · Busy → cancel_task hold", "No offline regex router (honest missing key)"] if is_en else ["纯急停 <1ms 穿透 · 忙碌先 cancel_task", "已删除离线正则路由器（缺 Key 诚实提示）"], "entry")}
    {card(778, 50, 312, 90, "2A", 32, "Direct REST & SIGUSR1 Fast Bus" if is_en else "零 LLM 直控 & SIGUSR1 快车道",
          ["E-Stop <1ms SIGUSR1 holds live joints", "SKU switch / Retract / Pause <35ms"] if is_en else ["急停 <1ms SIGUSR1 锁死原地", "↩回Rest / ⏸暂停 / 换SKU <35ms 热切"], "s0")}

    {card(60, 244, 272, 92, "3A", 32, "WorldSnapshot Live Sampler" if is_en else "WorldSnapshot 实时真机采样",
          ["lerobot-rollout · live worker_state", "6-DOF joints + Rest env + inventory"] if is_en else ["lerobot-rollout · 实时真机进程态", "6 关节 + Rest 包络 + 双摄库存"], "s2")}
    {card(60, 348, 272, 92, "3B", 32, "4 Single-Purpose Tool Schemas" if is_en else "4 大单职责原子工具 Schema",
          ["get_pose / inspect_station", "vla_pick(20s) / return_rest"] if is_en else ["get_pose / inspect_station", "vla_pick(20s) / return_rest"], "s2")}
    {card(374, 244, 360, 196, "3C · LIVE SYSTEM PROMPT", 168, "Minimal Compiled System Prompt" if is_en else "极简实时 System Prompt",
          [
              "Refreshes 6-DOF & Rest envelope every round",
              "Single-purpose tools · Zero X1-X7 bloat",
              "TOP + WRIST only (MAIN strictly excluded)",
              "Synced EN / ZH prompt compilation",
          ] if is_en else [
              "每轮重采样 6 关节与 Rest 包络实况",
              "单职责工具调用 · 零 X1–X7 官僚条款",
              "仅 TOP+WRIST 可见（MAIN 严格隔离）",
              "支持中/英双语即时同步编译",
          ], "prompt", hero=True, cta="Inspected Live via /api/harness/inspect" if is_en else "控制台内支持实时弹窗全文查看与复制")}
    {card(772, 244, 318, 196, "S1", 32, "ReAct S1 · REASON Hub" if is_en else "ReAct S1 · REASON 多轮中枢",
          [
              "OpenAI / DeepSeek / Gemini / Ollama",
              "Standard Tool-Calling · <=8 rounds",
              "Checks Rest occlusion before TOP scan",
              "Zero retry ceiling / zero fake guardrails",
              "Live model & effort switch in UI",
          ] if is_en else [
              "OpenAI / DeepSeek / Gemini / Ollama",
              "标准 Tool-Calling · 上限 8 轮",
              "拍照前自检 Rest 包络防遮挡镜头",
              "无隐藏重试锁 / 无伪造用户护栏注入",
              "支持门禁与主控台一键切换模型",
          ], "llm")}

    {card(60, 486, 294, 114, "S4", 32, "S4 Observation & Clean Exit" if is_en else "S4 观测回流 & 自然收敛",
          ["Appends verbatim role=tool JSON", "Natural exit when no tool_call", "Writes full CoT to DebugTraceLedger"] if is_en else ["原样封装 role=tool 真实物理/视觉结果", "支持自由多轮组合，无 tool_call 即结束", "完整步骤与 CoT 写入 DebugTraceLedger"], "llm")}
    {card(384, 486, 350, 114, "T2", 32, "T2 Dual-Cam VLM (Explicit Only)" if is_en else "T2 双摄 VLM 盘点（显式单职责）",
          ["TOP + WRIST only (MAIN never passed)", "Called explicitly by S2 or Direct button", "Counts 3 SKUs, 3 bins, foreign objects"] if is_en else ["仅 TOP+WRIST 机器人视角（严禁 MAIN）", "由 S2 显式调用或直控按钮触发（无嵌套）", "自排除机械臂本体 · 返回绿垫/三仓/异物"], "s2")}
    {card(772, 486, 318, 114, "S2", 32, "S2 ToolExecutor Safety Gate" if is_en else "S2 ToolExecutor 非阻塞闸门",
          ["Pydantic strict schema · E-Stop gate", "Exact call_id dedup & coalescing", "No 3s semantic dedup swallow"] if is_en else ["Pydantic 强校验 · E-Stop 互锁门禁", "精确 call_id 去重与并发合并", "已删除 3s 语义去重窗（连抓不吞单）"], "tool")}

    {card(60, 700, 482, 110, "T3", 32, "System 1 · Native 30Hz Zero-Clip Single-Owner Actor" if is_en else "System 1 · 原生 30Hz 零限幅单主控 Actor",
          [
              "Direct SOFollower.send_action (zero anti_whip clip, full PD pinch)",
              "Native STS3215 gripper HW protection · 4-state single thread (0 races)",
              "_active_op_id generation guard · 256KiB stderr drain · /dev/shm relay",
          ] if is_en else [
              "直通 SOFollower.send_action（零 anti_whip 限幅，完整夹紧预载）",
              "依赖原生夹爪硬件保护寄存器 · 4 态单线程 Actor（0 跨线程违例）",
              "_active_op_id 世代守卫防热切竞态 · 持续排空 stderr 防死锁",
          ], "s1")}
    {card(592, 700, 498, 110, "8A", 32, "PassiveRestWatcher Optional Auto-Finish (Zero False Stops)" if is_en else "PassiveRestWatcher 被动回位早停（零误杀）",
          [
              "Deleted grasp-attempt counter & 4s stall abort — never interrupts mid-air",
              "stop_on_rest=true: finishes only after excursion >=20° & Rest settle 0.6s",
              "20.0s cap (72-demo max 14.07s); set false for fixed-duration rollout",
          ] if is_en else [
              "彻底删除抓空计数器与 4s 非 Rest 停滞拦截，永不半空误停",
              "stop_on_rest=true：离位 ≥20° 后回 Rest 静止 0.6s 才收尾",
              "默认超时上限 20.0s（覆盖 72 轨最大 14.07s），可一键固定时长裸跑",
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
    {card(592, 906, 498, 106, "T4", 32, "System 0 · 3-Waypoint Anti-Scrape + Shoulder-Settle Barrier" if is_en else "System 0 · 3 路点防刮板 + 肩轴收敛栅栏",
          [
              "Zero URDF FK: opt. release → pan-locked lift → hover → park",
              "Closed-loop shoulder barrier at z=+98mm (lag >6° holds shoulder_lag_hold)",
              "1.2°/tick @ 30Hz · <35ms preemption by E-Stop / new VLA task / Pause",
          ] if is_en else [
              "删除 518 行 URDF 矩阵引擎：可选轻放 → 锁 pan 抬高收腕 → 悬停 → 落腕",
              "路点 2 (z=+98mm) 闭环等肩轴物理收敛，滞后 >6° 安全悬停 shoulder_lag_hold",
              "每 tick 1.2° @ 30Hz · <35 ms 随时响应急停/新任务/暂停热切换",
          ], "s0")}

    {card(60, 1102, 498, 68, "10", 32, "DebugTraceLedger Redacted Audit Trail (Isolated Test Logs)" if is_en else "DebugTraceLedger 脱敏追踪账本（测试日志隔离）",
          ["Records tools, E-Stop & CoT · JSONL reload · Auto-redacts keys/paths"] if is_en else ["记录工具链、急停快车道与 CoT · JSONL 回载 · 自动脱敏路径与密钥"], "infra", compact=True)}
    {card(592, 1102, 498, 68, "11", 32, "Isolated API Key Vault (.api.key 0600 + Env)" if is_en else "共享风险隔离 API Key 管理系统（.api.key 0600）",
          ["Memory-only load · Per-provider proxy cache · Never returned in plaintext"] if is_en else ["只读内存加载 (.api.key 0600) · 代理链路缓存 · 接口永不回传明文"], "infra", compact=True)}
  </g>
"""
    return wrap_svg(
        1160,
        1296,
        "Alice Sorting Factory Harness v1.3.1 — Full 16-Node Engineering Orchestration & Concurrency Safety Graph" if is_en else "Alice Sorting Factory Harness v1.3.1 — 完整 16 节点工程编排与并发安全架构图",
        "Full 5-lane 16-node engineering graph covering entry routing, System 2 cognitive loop, System 1 native 30Hz passthrough actor, System 0 safety spine, and observability.",
        "ALICE SORTING FACTORY HARNESS v1.3.1 · DIAGRAM 03 / 16-NODE ENGINEERING GRAPH" if is_en else "ALICE SORTING FACTORY HARNESS v1.3.1 · 图 ③ 16 节点完整工程编排图",
        "Full 16-Node Engineering Orchestration & Concurrency Safety Architecture" if is_en else "完整 16 节点 Harness 工程编排与并发安全架构图",
        "Zero software action clipping · Zero EBUSY camera races · Zero cross-thread serial violations · Generation-guarded <35 ms hot-switching" if is_en else "零软件动作限幅 · 零 V4L2 抢占死锁 · 零跨线程串口违例 · 世代守卫全向 <35 ms 热切换",
        body,
    )


def main() -> int:
    for lang in ("en", "zh"):
        out_dir = OUT_BASE / lang
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "01-three-layer-overview.svg").write_text(build_diagram_1(lang), encoding="utf-8")
        (out_dir / "02-react-state-machine.svg").write_text(build_diagram_2(lang), encoding="utf-8")
        (out_dir / "03-engineering-orchestration.svg").write_text(build_diagram_3(lang), encoding="utf-8")
        print(f"[diagrams] Generated 3 SVGs in {out_dir.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
