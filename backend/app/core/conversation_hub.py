"""Minimal UnifiedConversationHub: <1 ms E-Stop fast-path, <35 ms busy preemption, and standard Tool-Calling loop."""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import re
import time
import uuid

logger = logging.getLogger(__name__)
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from factory_harness import (
    build_context_budget_snapshot,
    build_deterministic_compaction_summary,
    compact_tool_result_for_llm,
    compute_context_breakdown,
    detect_language_drift,
    estimate_messages_tokens,
    is_estop_intent,
    is_reset_estop_intent,
    prune_in_turn_tool_messages,
)
from app.core.debug_tracer import sanitize_for_debug_trace
from app.core.expression_tags import (
    build_expression_event,
    emotion_to_mood,
    extract_expression_tags,
    infer_expression_from_text,
)
from app.core.harness_runtime import FactoryHarnessRuntime
from app.core.station_agent_bridge import resolve_vlm_orchestrator_for_settings
from app.core.tool_executor import ToolExecutionContext, ToolExecutor
from app.infra.secrets import check_key_readiness
from app.infra.settings import AppRuntimeSettings, SettingsStore, effective_ollama_num_ctx
from app.providers.system2_router import lookup_model_capability


class TurnCancelledError(RuntimeError):
    pass


DEFAULT_HYDRATION_MAX_TURNS = 12
MAX_HISTORY_MESSAGES = 24
MAX_REACT_ROUNDS = 12


def split_sentences_for_tts(text: str) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?\.])\s*", clean) if p.strip()]
    return parts or [clean]


def _active_provider_for_settings(settings: AppRuntimeSettings) -> tuple[str, str]:
    """Dragon-Level Invariant: System-2 ReAct orchestration ALWAYS uses the configured VLM (`settings.vlm`)."""
    provider, model, _ = resolve_vlm_orchestrator_for_settings(settings)
    return provider, model


def _summarize_tool_result(tool_name: str, res: dict[str, Any]) -> str:
    if tool_name == "get_world_state":
        wv = res.get("world_version", 0)
        zone = res.get("workspace_zone", "ZONE_REST")
        hand = "有手闯入" if res.get("hand_present") else "无手"
        col = "碰撞锁止!" if res.get("collision_hard_locked") else "正常"
        return f"世界状态 v{wv} · 区域 {zone} · {hand} · {col}"
    if tool_name == "pause_arm_hold":
        stall = res.get("pre_hold_gripper_stall_deg", 0.0)
        zone = res.get("workspace_zone", "ZONE_TRANSIT")
        return f"已原地锁位持矩（区域 {zone} · 夹爪停前阻滞差 {stall}°）"
    if tool_name == "wait_for_workspace_event":
        if res.get("timed_out"):
            return f"等待工作台事件超时（v{res.get('world_version', 0)}）"
        ev = res.get("event") or {}
        return f"收到工作台事件 {ev.get('event_type', 'event')}（v{res.get('world_version', 0)}）"
    if tool_name == "query_run_logs":
        return f"已按需检索运行日志（{res.get('scope', 'recent_turns')} · {res.get('count', 0)} 条）"
    if tool_name == "get_arm_pose_status":
        in_r = bool(res.get("in_rest_envelope", True))
        delta = res.get("max_rest_delta_deg", 0.0)
        return f"Rest {'在位' if in_r else '偏离'} (偏差 {delta}°, 状态 {res.get('worker_state', 'unknown')})"
    if tool_name == "return_arm_to_rest":
        if res.get("ok"):
            phases = " → ".join(res.get("phases_executed") or ["rest"])
            rm = res.get("release_mode_executed")
            err = res.get("max_rest_error_deg")
            gerr = res.get("gripper_rest_error_deg")
            g_note = f"，夹爪偏差 {gerr}°" if isinstance(gerr, (int, float)) and gerr > 3.0 else ""
            rm_note = f" [{rm}]" if rm and rm != "auto" else ""
            return f"已回到 Rest{rm_note}（{phases}{f'，臂误差 {err}°' if err is not None else ''}{g_note}）。"
        return str(res.get("message") or res.get("error") or res.get("reason") or "回 Rest 未完成。")
    if tool_name == "inspect_sorting_station":
        if res.get("ok"):
            inv = res.get("inventory") or {}
            unk = inv.get("unknown_objects") or []
            notes = str(inv.get("notes") or "").strip()
            base = (
                f"双摄扫描完成：绿垫 果仁 {inv.get('guoren', 0)} / 南瓜 {inv.get('nangua', 0)} / 麻花 {inv.get('mahua', 0)}；"
                f"三仓 左 {inv.get('bin_left', 0)} / 中 {inv.get('bin_middle', 0)} / 右 {inv.get('bin_right', 0)}"
                + (f"；异物：{'、'.join(unk)}" if unk else "")
            )
            return f"{base}｜视觉分析：{notes}" if notes else base
        return f"视觉扫描失败：{res.get('error') or res.get('reason') or '请检查相机或 VLM 配置'}。"
    if tool_name == "execute_vla_pick_and_place":
        name_zh = str(res.get("name_zh") or res.get("sku_id") or "目标物料")
        bin_zh = str(res.get("bin_label_zh") or res.get("target_bin") or "对应仓")
        sr = str(res.get("stop_reason") or "")
        dur = res.get("duration_s")
        hz = res.get("avg_hz")
        pol = str(res.get("policy_id") or "")
        dur_s = f" ({dur}s{f' @ {hz}Hz' if hz else ''})" if dur is not None else ""
        pol_s = f" [{pol}]" if pol else ""
        if res.get("ok"):
            return f"已完成 {name_zh} → {bin_zh}{dur_s} [{sr}]{pol_s}。"
        if res.get("message"):
            return str(res["message"])
        return str(res.get("reason") or res.get("error") or f"{name_zh} 结束 [{sr}]{dur_s}{pol_s}。")
    return str(res.get("reason") or res.get("message") or res.get("error") or "指令已执行。")


def _build_tool_step_enrichment(
    tool_name: str,
    parsed_args: dict[str, Any],
    res: dict[str, Any],
) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    """Build transparent human-readable detail, visual_analysis, and telemetry for a tool step."""
    visual_analysis: dict[str, Any] | None = None
    telemetry: dict[str, Any] | None = None

    if tool_name == "inspect_sorting_station":
        inv = res.get("inventory") if isinstance(res.get("inventory"), dict) else {}
        meta = res.get("meta") if isinstance(res.get("meta"), dict) else {}
        views = [str(v).upper() for v in (meta.get("camera_views") or ["top", "wrist"])]
        excluded = [str(v).upper() for v in (meta.get("excluded_views") or ["main"])]
        notes = str(inv.get("notes") or meta.get("reasoning_content") or "").strip()
        conf = inv.get("confidence")
        unk = list(inv.get("unknown_objects") or [])
        frame_urls = meta.get("frame_urls") if isinstance(meta.get("frame_urls"), dict) else {}
        visual_analysis = {
            "inspection_id": meta.get("inspection_id") or inv.get("scan_id"),
            "run_id": meta.get("run_id"),
            "model": meta.get("model"),
            "provider": meta.get("provider"),
            "tier": meta.get("tier") or "inspect",
            "measured_rolling_hz": meta.get("measured_rolling_hz"),
            "instant_hz": meta.get("instant_hz"),
            "latency_ms": meta.get("latency_ms"),
            "world_version": res.get("world_version", meta.get("world_version")),
            "arm_moving": bool(res.get("arm_moving", False)),
            "camera_views": views,
            "excluded_views": excluded,
            "frame_urls": frame_urls,
            "on_mat": {
                "guoren": inv.get("guoren", 0),
                "nangua": inv.get("nangua", 0),
                "mahua": inv.get("mahua", 0),
            },
            "bins": {
                "left": inv.get("bin_left", 0),
                "middle": inv.get("bin_middle", 0),
                "right": inv.get("bin_right", 0),
            },
            "unknown_objects": unk,
            "confidence": conf,
            "notes": notes,
            "arm_in_rest_envelope": res.get("arm_in_rest_envelope"),
            "max_rest_delta_deg": res.get("max_rest_delta_deg"),
            "occlusion_warning": res.get("occlusion_warning"),
        }
        if res.get("ok"):
            conf_str = f" · 置信度 {round(float(conf) * 100)}%" if isinstance(conf, (int, float)) else ""
            parts = [
                f"查看画面：{'+'.join(views)}（不含 {'/'.join(excluded)}）{conf_str}",
                f"绿垫统计：果仁 {inv.get('guoren', 0)} / 南瓜 {inv.get('nangua', 0)} / 麻花 {inv.get('mahua', 0)}；三仓：左 {inv.get('bin_left', 0)} / 中 {inv.get('bin_middle', 0)} / 右 {inv.get('bin_right', 0)}",
            ]
            if unk:
                parts.append(f"异物：{'、'.join(str(x) for x in unk)}")
            if notes:
                parts.append(f"画面分析：{notes}")
            if res.get("occlusion_warning"):
                parts.append(f"姿态提醒：{res['occlusion_warning']}")
            detail = "\n".join(parts)
        else:
            detail = f"视觉扫描失败：{res.get('error') or res.get('message') or res.get('reason') or '未知错误'}"
        return detail, visual_analysis, None

    if tool_name == "execute_vla_pick_and_place":
        rw = res.get("rest_watcher") if isinstance(res.get("rest_watcher"), dict) else None
        telemetry = {
            "pick_id": res.get("pick_id"),
            "policy_id": res.get("policy_id"),
            "policy_family": res.get("policy_family"),
            "sku_id": res.get("sku_id") or parsed_args.get("sku_id"),
            "target_bin": res.get("target_bin"),
            "canonical_instruction": res.get("canonical_instruction"),
            "duration_s": res.get("duration_s"),
            "max_duration_s": res.get("max_duration_s"),
            "avg_hz": res.get("avg_hz"),
            "stop_reason": res.get("stop_reason") or res.get("reason"),
            "stop_on_rest": res.get("stop_on_rest"),
            "in_rest_envelope": res.get("in_rest_envelope"),
            "max_rest_delta_deg": res.get("max_rest_delta_deg"),
            "rest_watcher": rw,
            "required_action": res.get("required_action"),
            "supervision_tick_count": res.get("supervision_tick_count", 0),
            "supervision_action": res.get("supervision_action"),
            "anomaly_class": res.get("anomaly_class"),
            "human_help_required": bool(res.get("human_help_required", False)),
            "gripper_estimate": res.get("gripper_estimate"),
            "recommended_release_mode": res.get("recommended_release_mode"),
            "workspace_zone_after": res.get("workspace_zone_after"),
            "world_version_after": res.get("world_version_after"),
        }
        if str(res.get("reason") or "").startswith("precondition_"):
            detail = f"前置门禁拦截 [{res.get('reason')}]：{res.get('message') or ''}"
        else:
            lines = [
                f"执行目标：{res.get('name_zh') or res.get('sku_id')} → {res.get('bin_label_zh') or res.get('target_bin')} | 策略：{res.get('policy_id') or 'active'}",
                f"下发指令：{res.get('canonical_instruction') or '—'}",
                f"结果：{'成功' if res.get('ok') else '未完成/中止'} [{res.get('stop_reason') or res.get('reason')}] · 耗时 {res.get('duration_s')}s / 上限 {res.get('max_duration_s')}s · {res.get('avg_hz')} Hz · 结束Rest={'在位' if res.get('in_rest_envelope') else '偏离'} (Δ={res.get('max_rest_delta_deg')}°)",
            ]
            if rw:
                lines.append(
                    f"Rest 自动停机诊断：最大离位 {rw.get('max_excursion_deg')}° · 曾回Rest={rw.get('entered_rest_after_excursion')} (最近 {rw.get('min_rest_delta_after_excursion_deg')}°) · 稳态驻留 {rw.get('peak_rest_hold_s')}s / {rw.get('stable_hold_target_s')}s · 触发={rw.get('triggered')}"
                )
            lines.append("动作后已自动将库存置为待复检（stale），下一轮抓取前必须重新双摄扫描。")
            detail = "\n".join(lines)
        return detail, None, telemetry

    if tool_name == "return_arm_to_rest":
        telemetry = {
            "ok": res.get("ok"),
            "reason": res.get("reason"),
            "phases_executed": res.get("phases_executed"),
            "elapsed_s": res.get("elapsed_s"),
            "max_rest_error_deg": res.get("max_rest_error_deg"),
            "gripper_rest_error_deg": res.get("gripper_rest_error_deg"),
            "in_rest_envelope": res.get("in_rest_envelope"),
            "max_rest_delta_deg": res.get("max_rest_delta_deg"),
        }
        phases = " → ".join(res.get("phases_executed") or [])
        detail = (
            f"回 Rest {'成功' if res.get('ok') else '异常'} [{res.get('reason')}]"
            + (f" · 阶段：{phases}" if phases else "")
            + (f" · 耗时 {res.get('elapsed_s')}s" if res.get("elapsed_s") is not None else "")
            + (f" · 5轴误差 {res.get('max_rest_error_deg')}°" if res.get("max_rest_error_deg") is not None else "")
            + (f" · 夹爪偏差 {res.get('gripper_rest_error_deg')}°" if res.get("gripper_rest_error_deg") is not None else "")
        )
        return detail, None, telemetry

    return _summarize_tool_result(tool_name, res), None, None


@dataclass
class TimelineEvent:
    session_id: str
    seq: int
    source: str
    role: str
    event_type: str
    text: str = ""
    turn_id: str | None = None
    tool_name: str | None = None
    call_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp_iso: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def _is_raw_tool_json_echo(text: str, tool_calls: list[dict[str, Any]]) -> bool:
    """Detect models (e.g. deepseek-flash) that echo raw JSON tool arguments in assistant content."""
    if not tool_calls:
        return False
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
    if not (stripped.startswith("{") and stripped.endswith("}")) and not (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        return False
    try:
        parsed = json.loads(stripped)
    except Exception:
        return False
    if isinstance(parsed, dict):
        arg_keys = {"sku_id", "reason", "max_duration_s", "release_mode", "name", "arguments", "tool", "function"}
        if set(parsed.keys()) & arg_keys:
            return True
        for tc in tool_calls:
            try:
                tc_args = json.loads(tc.get("arguments") or "{}")
            except Exception:
                tc_args = {}
            if isinstance(tc_args, dict) and tc_args and tc_args == parsed:
                return True
    return isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed)


class UnifiedConversationHub:
    """Thin multi-round Tool-Calling loop + <1 ms E-Stop bypass + <35 ms turn preemption."""

    def __init__(
        self,
        *,
        settings_store: SettingsStore,
        tool_executor: ToolExecutor,
        llm_provider: Any,
        robot_worker: Any,
        harness: FactoryHarnessRuntime,
        debug_tracer: Any | None = None,
        run_recorder: Any | None = None,
        world_state: Any | None = None,
        adaptive_supervisor: Any | None = None,
        camera_hub: Any | None = None,
        event_bus: Any | None = None,
        system2_router: Any | None = None,
        max_sessions: int = 32,
    ) -> None:
        self._settings_store = settings_store
        self._tool_executor = tool_executor
        self._llm_provider = llm_provider
        self._robot_worker = robot_worker
        self._harness = harness
        self._debug_tracer = debug_tracer
        self._run_recorder = run_recorder
        self._world_state = world_state
        self._adaptive_supervisor = adaptive_supervisor
        self._camera_hub = camera_hub
        self._event_bus = event_bus
        self._system2_router = system2_router
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, list[TimelineEvent]] = OrderedDict()
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._busy_sessions: set[str] = set()
        self._active_cancels: dict[str, asyncio.Event] = {}
        self._live_supervision_handlers: dict[str, Callable[[Any], Awaitable[None]]] = {}
        self._drift_sessions: set[str] = set()
        self._session_summaries: dict[str, str] = {}
        self._session_compacted_seq: dict[str, int] = {}
        self._session_compaction_counts: dict[str, int] = {}
        self._session_last_context_budget: dict[str, dict[str, Any]] = {}
        self._last_react_round_ms: float | None = None
        self._last_react_turn_ms: float | None = None
        self._tool_executor.set_event_recorder(self.record_event)

    def get_live_supervision_handler(self, session_id: str) -> Callable[[Any], Awaitable[None]] | None:
        sid = (session_id or "default").strip() or "default"
        return self._live_supervision_handlers.get(sid)

    def _emit_react_loop_state(
        self,
        *,
        stage: str,
        active: bool,
        session_id: str,
        turn_id: str | None = None,
        round_idx: int = 0,
        provider: str = "",
        model: str = "",
        note: str = "",
    ) -> None:
        """Broadcast compact real-time System 2/1/0 ReAct loop state for the left-panel Mini HUD."""
        if self._event_bus is None:
            return
        pub = getattr(self._event_bus, "publish_nowait", None)
        if not callable(pub):
            return
        ws_snap = self._world_state.snapshot_dict() if self._world_state is not None else {}
        sentinel = ws_snap.get("sentinel") if isinstance(ws_snap.get("sentinel"), dict) else {}
        sup_rates = (
            self._robot_worker.get_runtime_rates()
            if hasattr(self._robot_worker, "get_runtime_rates")
            else {}
        )
        vlm_hz = 0.0
        if self._adaptive_supervisor is not None:
            pm = self._adaptive_supervisor.per_model_stats()
            if pm:
                vlm_hz = max(float(v.get("effective_hz") or 0.0) for v in pm.values())
        settings_now = self._settings_store.get()
        safety_lvl = str(getattr(getattr(settings_now, "system2", None), "safety_level", "balanced") or "balanced")
        pub(
            {
                "type": "react_loop_state",
                "active": active,
                "stage": stage,  # observe | think | act | supervise | idle
                "session_id": session_id,
                "turn_id": turn_id,
                "round_idx": round_idx,
                "provider": provider,
                "model": model,
                "note": note,
                "safety_level": safety_lvl,
                "degraded": bool(getattr(self, "_last_route_degraded", False)),
                "degradation_reason": str(getattr(self, "_last_route_degradation_reason", "")),
                "world_version": int(ws_snap.get("world_version") or 0),
                "workspace_zone": ws_snap.get("workspace_zone", "ZONE_REST"),
                "hand_present": bool(ws_snap.get("hand_present", False)),
                "collision_hard_locked": bool(ws_snap.get("collision_hard_locked", False)),
                "estop_latched": bool(getattr(self._robot_worker, "estop_latched", False)),
                "worker_state": getattr(self._robot_worker, "worker_state", "unknown"),
                "rates": {
                    "s2_vlm_hz": round(vlm_hz, 2),
                    "s2_sentinel_hz": round(float(sentinel.get("sentinel_hz") or 0.0), 1),
                    "s1_vla_hz": round(float(sup_rates.get("vla_last_avg_hz") or 0.0), 1),
                    "s0_estop_ms": float(sup_rates.get("estop_signal_ms") or 1.0),
                },
            }
        )

    def get_runtime_stats(self) -> dict[str, Any]:
        return {
            "active_sessions": len(self._busy_sessions),
            "last_round_latency_ms": self._last_react_round_ms,
            "last_turn_latency_ms": self._last_react_turn_ms,
        }

    def set_run_recorder(self, recorder: Any | None) -> None:
        self._run_recorder = recorder

    def _get_lock(self, session_id: str) -> asyncio.Lock:
        sid = (session_id or "default").strip() or "default"
        lock = self._session_locks.get(sid)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[sid] = lock
        return lock

    def allocate_turn_id(self, prefix: str = "turn") -> str:
        return f"{prefix}-{uuid.uuid4().hex[:8]}"

    def is_session_busy(self, session_id: str) -> bool:
        return session_id in self._busy_sessions

    def cancel_turn(self, session_id: str, turn_id: str | None = None) -> None:
        sid = (session_id or "default").strip() or "default"
        ev = self._active_cancels.get(sid)
        if ev is not None:
            ev.set()

    def cancel_all_turns(self) -> None:
        for ev in list(self._active_cancels.values()):
            ev.set()

    async def preempt_session(self, session_id: str, reason: str = "operator_preempt") -> dict[str, Any]:
        sid = (session_id or "default").strip() or "default"
        was_busy = self.is_session_busy(sid)
        self.cancel_turn(sid)
        aborted = await self._robot_worker.abort_active_vla_task(reason=reason)
        return {"ok": True, "session_id": sid, "was_busy": was_busy, **aborted}

    def reset_session(self, session_id: str) -> bool:
        sid = (session_id or "default").strip() or "default"
        existed = sid in self._sessions
        self._sessions.pop(sid, None)
        self._drift_sessions.discard(sid)
        self._session_summaries.pop(sid, None)
        self._session_compacted_seq.pop(sid, None)
        self._session_compaction_counts.pop(sid, None)
        self._session_last_context_budget.pop(sid, None)
        self.cancel_turn(sid)
        self._tool_executor.clear_session(sid)
        return existed

    def record_event(
        self,
        session_id: str,
        *,
        source: str,
        role: str,
        event_type: str = "message",
        text: str = "",
        turn_id: str | None = None,
        tool_name: str | None = None,
        call_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> TimelineEvent:
        sid = (session_id or "default").strip() or "default"
        buf = self._sessions.get(sid)
        if buf is None:
            buf = []
            self._sessions[sid] = buf
            while len(self._sessions) > self._max_sessions:
                evicted_sid, _ = self._sessions.popitem(last=False)
                if evicted_sid not in self._busy_sessions:
                    self._session_locks.pop(evicted_sid, None)
        else:
            self._sessions.move_to_end(sid)
        clean_text = text
        if role == "assistant" and isinstance(text, str) and text:
            clean_text, _ = extract_expression_tags(text)
        ev = TimelineEvent(
            session_id=sid,
            seq=len(buf) + 1,
            source=source,
            role=role,
            event_type=event_type,
            text=clean_text,
            turn_id=turn_id,
            tool_name=tool_name,
            call_id=call_id,
            payload=dict(payload or {}),
        )
        buf.append(ev)
        if len(buf) > 120:
            del buf[: len(buf) - 120]
        return ev

    def get_session_summary(self, session_id: str) -> dict[str, Any]:
        sid = (session_id or "default").strip() or "default"
        buf = self._sessions.get(sid, [])
        return {
            "ok": True,
            "session_id": sid,
            "count": len(buf),
            "busy": self.is_session_busy(sid),
            "events": [
                {
                    "seq": e.seq,
                    "source": e.source,
                    "role": e.role,
                    "event_type": e.event_type,
                    "text": e.text,
                    "tool_name": e.tool_name,
                    "call_id": e.call_id,
                    "payload": e.payload,
                    "timestamp_iso": e.timestamp_iso,
                }
                for e in buf[-60:]
            ],
        }

    def _history_messages(self, session_id: str) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        for ev in self._sessions.get(session_id, [])[-MAX_HISTORY_MESSAGES:]:
            if ev.role in ("user", "assistant") and ev.event_type in ("message", "proactive") and ev.text.strip():
                msgs.append({"role": ev.role, "content": ev.text.strip()})
        return msgs

    def _active_uncompacted_events(self, session_id: str) -> list[TimelineEvent]:
        sid = (session_id or "default").strip() or "default"
        floor_seq = self._session_compacted_seq.get(sid, 0)
        out: list[TimelineEvent] = []
        for ev in self._sessions.get(sid, []):
            if ev.seq <= floor_seq:
                continue
            if ev.payload.get("stateless_history"):
                continue
            if ev.role in ("user", "assistant") and ev.event_type in ("message", "proactive") and ev.text.strip():
                out.append(ev)
        return out[-MAX_HISTORY_MESSAGES:]

    @staticmethod
    def _format_event_for_llm_history(ev: TimelineEvent) -> dict[str, str]:
        content = ev.text.strip()
        if ev.role == "assistant":
            tool_sum = str(ev.payload.get("tool_summary") or "").strip()
            if tool_sum:
                content = f"[{tool_sum}]\n{content}"
        return {"role": ev.role, "content": content}

    def _build_llm_memory_messages(
        self,
        session_id: str,
        settings: AppRuntimeSettings,
        *,
        stateless_history: bool = False,
    ) -> list[dict[str, str]]:
        sid = (session_id or "default").strip() or "default"
        eff_mode = "stateless_logs" if stateless_history else str(getattr(settings.system2, "memory_mode", "stateless_logs"))
        if eff_mode == "stateless_logs":
            return []
        msgs: list[dict[str, str]] = []
        summary = self._session_summaries.get(sid, "").strip()
        if summary:
            msgs.append({"role": "user", "content": summary})
        active_evs = self._active_uncompacted_events(sid)
        if eff_mode == "rolling_compact":
            keep_n = min(2, int(getattr(settings.system2, "context_keep_recent_messages", 4)))
            active_evs = active_evs[-keep_n:]
        for ev in active_evs:
            msgs.append(self._format_event_for_llm_history(ev))
        return msgs

    def _resolve_effective_context_limit(
        self,
        settings: AppRuntimeSettings,
        provider: str,
        model: str,
    ) -> tuple[int, bool, str, int]:
        if provider == "ollama":
            requested = int(settings.ollama.num_ctx)
            is_lan = str(getattr(settings.system2, "profile", "")) == "remote_lan_vlm"
            eff, clamped, reason = effective_ollama_num_ctx(settings, model=model, is_remote_lan=is_lan)
            return eff, clamped, reason, requested
        cap = lookup_model_capability(provider, model)
        return int(cap.max_context_tokens), False, "", int(cap.max_context_tokens)

    def compact_session(
        self,
        session_id: str,
        *,
        force: bool = True,
        reason: str = "manual",
        keep_recent: int | None = None,
    ) -> dict[str, Any]:
        """Compact active session memory into a structured poison-filtered summary (zero-latency deterministic)."""
        sid = (session_id or "default").strip() or "default"
        settings = self._settings_store.get()
        bundle = self._harness.compile_prompt(self._settings_store, self._robot_worker, target="chat_sse")
        provider, model, _ = resolve_vlm_orchestrator_for_settings(settings)
        limit_tokens, clamped, clamp_reason, req_limit = self._resolve_effective_context_limit(settings, provider, model)
        memory_mode = str(getattr(settings.system2, "memory_mode", "stateless_logs"))

        before_msgs = self._build_llm_memory_messages(sid, settings, stateless_history=False)
        before_tokens = estimate_messages_tokens(
            [{"role": "system", "content": bundle.static_instructions or bundle.instructions}, *before_msgs],
            bundle.tools,
        )

        active_evs = self._active_uncompacted_events(sid)
        if memory_mode == "stateless_logs" and not active_evs and not self._session_summaries.get(sid):
            ctx_state = self.get_context_state(sid)
            return {
                "ok": True,
                "compacted": False,
                "dropped_messages": 0,
                "summary": "",
                "reason": "stateless_logs_zero_memory",
                "before_tokens": before_tokens,
                "after_tokens": before_tokens,
                "compaction_count": self._session_compaction_counts.get(sid, 0),
                "context_state": ctx_state,
                **ctx_state,
            }

        if keep_recent is not None:
            keep_tail = max(0, int(keep_recent))
        else:
            keep_tail = 2 if force else max(2, int(getattr(settings.system2, "context_keep_recent_messages", 4)))
        if keep_tail == 0:
            drop_evs = list(active_evs)
        elif force and len(active_evs) <= keep_tail:
            drop_evs = list(active_evs)
        elif len(active_evs) > keep_tail:
            drop_evs = active_evs[:-keep_tail]
        else:
            drop_evs = []

        compacted = False
        if drop_evs:
            dropped_dicts = [self._format_event_for_llm_history(e) for e in drop_evs]
            new_summary = build_deterministic_compaction_summary(
                dropped_dicts,
                existing_summary=self._session_summaries.get(sid, ""),
                language=bundle.language,
            )
            self._session_summaries[sid] = new_summary
            self._session_compacted_seq[sid] = max(e.seq for e in drop_evs)
            self._session_compaction_counts[sid] = self._session_compaction_counts.get(sid, 0) + 1
            compacted = True
            if self._run_recorder is not None:
                self._run_recorder.record_event(
                    category="react",
                    event_type="context_compacted",
                    summary=f"Compacted {len(drop_evs)} messages ({reason}) -> summary {len(new_summary)} chars",
                    payload={
                        "session_id": sid,
                        "reason": reason,
                        "dropped_count": len(drop_evs),
                        "summary_chars": len(new_summary),
                        "compaction_count": self._session_compaction_counts[sid],
                    },
                )

        after_msgs = self._build_llm_memory_messages(sid, settings, stateless_history=False)
        after_tokens = estimate_messages_tokens(
            [{"role": "system", "content": bundle.static_instructions or bundle.instructions}, *after_msgs],
            bundle.tools,
        )
        # Invalidate cached last_context_budget so get_context_state recomputes cleanly
        self._session_last_context_budget.pop(sid, None)
        ctx_state = self.get_context_state(sid)
        return {
            "ok": True,
            "compacted": compacted,
            "dropped_messages": len(drop_evs) if compacted else 0,
            "summary": self._session_summaries.get(sid, ""),
            "reason": reason,
            "before_tokens": before_tokens,
            "after_tokens": after_tokens,
            "summary_chars": len(self._session_summaries.get(sid, "")),
            "compaction_count": self._session_compaction_counts.get(sid, 0),
            "limit_tokens": limit_tokens,
            "clamped_for_vram": clamped,
            "clamp_reason": clamp_reason,
            "requested_limit_tokens": req_limit,
            "context_state": ctx_state,
            **ctx_state,
        }

    def get_context_state(self, session_id: str) -> dict[str, Any]:
        """Return live DSH-style Context Occupancy + Memory & Log inspection state for the chat panel."""
        sid = (session_id or "default").strip() or "default"
        settings = self._settings_store.get()
        bundle = self._harness.compile_prompt(self._settings_store, self._robot_worker, target="chat_sse")
        provider, model, _ = resolve_vlm_orchestrator_for_settings(settings)
        limit_tokens, clamped, clamp_reason, req_limit = self._resolve_effective_context_limit(settings, provider, model)
        memory_mode: Any = str(getattr(settings.system2, "memory_mode", "stateless_logs"))
        static_sys = bundle.static_instructions or bundle.instructions

        mem_msgs = self._build_llm_memory_messages(sid, settings, stateless_history=False)
        sample_turn_msgs = (
            [{"role": "user", "content": f"{bundle.live_state_block}\n{bundle.rule_reminder}"}]
            if bundle.live_state_block
            else []
        )
        breakdown = compute_context_breakdown(
            system_text=static_sys,
            tools=bundle.tools,
            memory_messages=mem_msgs,
            turn_messages=sample_turn_msgs,
        )

        cached = self._session_last_context_budget.get(sid)
        use_cached = (
            isinstance(cached, dict)
            and cached.get("provider") == provider
            and cached.get("model") == model
            and cached.get("memory_mode") == memory_mode
            and int(cached.get("limit_tokens") or 0) == limit_tokens
        )
        if use_cached:
            budget_dict = dict(cached)
        else:
            snap = build_context_budget_snapshot(
                breakdown=breakdown,
                limit_tokens=limit_tokens,
                memory_mode=memory_mode,
                soft_threshold_ratio=float(getattr(settings.system2, "context_compact_soft_ratio", 0.75)),
                hard_threshold_ratio=float(getattr(settings.system2, "context_compact_hard_ratio", 0.88)),
                compaction_count=self._session_compaction_counts.get(sid, 0),
                requested_limit_tokens=req_limit,
                clamped_for_vram=clamped,
                clamp_reason=clamp_reason,
                model=model,
                provider=provider,
            )
            budget_dict = snap.to_dict()

        active_evs = self._active_uncompacted_events(sid)
        retained_items = (
            []
            if memory_mode == "stateless_logs"
            else [
                {
                    "role": e.role,
                    "preview": e.text.strip()[:120],
                    "tool_summary": str(e.payload.get("tool_summary") or ""),
                    "ts": e.timestamp_iso[:19],
                }
                for e in active_evs[-6:]
            ]
        )
        archive_logs = (
            self._run_recorder.get_archive_counts()
            if self._run_recorder is not None and hasattr(self._run_recorder, "get_archive_counts")
            else {"run_id": None, "active": False, "turns": 0, "rollouts": 0, "inspections": 0, "events": 0}
        )
        return {
            "ok": True,
            "session_id": sid,
            "memory_mode": memory_mode,
            "context_budget": budget_dict,
            "memory_preview": {
                "active_summary": "" if memory_mode == "stateless_logs" else self._session_summaries.get(sid, ""),
                "active_history_messages": len(mem_msgs),
                "total_session_messages": len(self._history_messages(sid)),
                "compaction_count": self._session_compaction_counts.get(sid, 0),
                "retained_items": retained_items,
            },
            "live_state_preview": bundle.live_state_block,
            "rule_reminder": bundle.rule_reminder,
            "archive_logs": archive_logs,
        }

    def turn_count(self, session_id: str) -> int:
        sid = (session_id or "default").strip() or "default"
        return len(self._history_messages(sid))

    def get_hydration_messages(self, session_id: str, max_turns: int = DEFAULT_HYDRATION_MAX_TURNS) -> list[dict[str, str]]:
        return self._history_messages(session_id)[-(max_turns * 2) :]

    async def _run_estop_fastpath(
        self,
        session_id: str,
        user_text: str,
        *,
        source: str,
        turn_id: str,
        is_reset: bool,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        on_tool_call: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_tool_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_expression: Callable[[dict[str, str]], Awaitable[None]] | None = None,
        on_harness_step: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_meta: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Privileged <1 ms E-Stop / Reset E-Stop bypass (never waits behind session lock or LLM)."""
        t0 = time.monotonic()
        self.record_event(session_id, source=source, role="user", event_type="message", text=user_text, turn_id=turn_id)
        if on_meta is not None:
            await on_meta({"provider": "safety_fastpath", "model": "sigusr1", "turn_id": turn_id})

        action = "reset_estop" if is_reset else "trigger_estop"
        call_id = f"estop_{uuid.uuid4().hex[:8]}"
        args = {"reason": f"user_text:{user_text}"}
        if on_tool_call is not None:
            await on_tool_call({"call_id": call_id, "name": action, "arguments": args, "silent": False})

        if is_reset:
            tool_res = await self._robot_worker.reset_estop()
            reply = "急停已解除，机械臂恢复待命。"
            emotion, gesture = "warm_smile", "nod"
        else:
            tool_res = await self._robot_worker.trigger_estop(reason=f"user_text:{user_text}")
            reply = "已触发持位急停（SIGUSR1），机械臂原地锁死当前关节角。"
            emotion, gesture = "alert_warning", "scan_console"

        ms = round((time.monotonic() - t0) * 1000.0, 1)
        step = {"step": 1, "stage": "safety_fastpath", "label": f"急停快车道 · {action}", "status": "ok", "latency_ms": ms, "detail": reply}
        if on_harness_step is not None:
            await on_harness_step(step)
        tc_ev = {"call_id": call_id, "name": action, "arguments": args, "result": tool_res, "duration_ms": ms, "silent": False}
        if on_tool_event is not None:
            await on_tool_event(tc_ev)
        if on_text_delta is not None:
            await on_text_delta(reply)
        if on_expression is not None:
            await on_expression(build_expression_event(emotion, gesture))

        meta = {"provider": "safety_fastpath", "model": "sigusr1", "latency_ms": ms, "total_latency_ms": ms, "react_rounds": 0, "fallback_used": False}
        self.record_event(session_id, source=source, role="assistant", event_type="message", text=reply, turn_id=turn_id, payload={"action": action, "llm_meta": meta})
        if self._debug_tracer is not None:
            self._debug_tracer.record(
                kind="llm_turn",
                title=f"急停快车道 · {action}",
                direction="Chat → SIGUSR1",
                status="ok",
                summary=reply[:120],
                latency_ms=ms,
                provider="safety_fastpath",
                model="sigusr1",
                session_id=session_id,
                turn_id=turn_id,
                payload={"user_text": user_text, "action": action, "tool_result": tool_res},
            )
        return {
            "ok": True,
            "turn_id": turn_id,
            "session_id": session_id,
            "reply": reply,
            "reasoning": "",
            "harness_steps": [step],
            "emotion": emotion,
            "gesture": gesture,
            "mood": emotion_to_mood(emotion),
            "action": action,
            "tool_result": tool_res,
            "order_result": tool_res,
            "tool_events": [tc_ev],
            "llm_meta": meta,
        }

    @staticmethod
    def _classify_llm_failure(reason: str) -> str:
        low = reason.lower()
        if any(
            tok in low
            for tok in (
                "api key",
                "未配置",
                "filenotfounderror",
                "http 401",
                "http 403",
                "invalid_api_key",
                "unauthorized",
                "authentication",
            )
        ):
            return "auth_or_key"
        if any(
            tok in low
            for tok in (
                "connecttimeout",
                "readtimeout",
                "writetimeout",
                "pooltimeout",
                "connecterror",
                "timeoutexception",
                "remoteprotocolerror",
                "proxyerror",
                "timed out",
                "timeout",
                "connection",
            )
        ):
            return "network_timeout"
        return "api_error"

    async def _reply_llm_unavailable(
        self,
        session_id: str,
        user_text: str,
        *,
        source: str,
        turn_id: str,
        provider: str,
        reason: str,
        latency_ms: float | None = None,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        on_expression: Callable[[dict[str, str]], Awaitable[None]] | None = None,
        on_harness_step: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        clean_reason = str(sanitize_for_debug_trace(reason)).strip()
        measured_ms = round(max(0.5, float(latency_ms)), 1) if latency_ms is not None else 0.5
        err_kind = self._classify_llm_failure(clean_reason)

        if err_kind == "network_timeout":
            elapsed_s = measured_ms / 1000.0
            label = f"云端网络连接超时 ({provider})"
            reply = (
                f"云端大模型网络连接超时或中断（{clean_reason}，耗时 {elapsed_s:.1f} s）。"
                "此次失败属于网络握手/连接超时，并非本地 API 密钥或配置错误，也未影响本地相机与机械臂状态；"
                "请检查代理或网络后直接重发指令，或直接使用下方零 LLM 直控按钮（直抓单品 / ↩ 回 Rest / ⏸ 暂停 / 🛑 急停）。"
            )
        elif err_kind == "auth_or_key":
            label = f"API 密钥未配置或鉴权失败 ({provider})"
            reply = (
                f"大模型 API 密钥未配置或鉴权失败（{clean_reason}）。请在右上角「🔑 密钥」或 .api.key/ 检查配置；"
                "如需绕开大模型直接操控真机，请直接使用下方零 LLM 直控按钮（直抓单品 / ↩ 回 Rest / ⏸ 暂停 / 🛑 急停）。"
            )
        else:
            elapsed_s = measured_ms / 1000.0
            label = f"云端大模型接口异常 ({provider})"
            reply = (
                f"云端大模型接口返回异常（{clean_reason}，耗时 {elapsed_s:.1f} s），本地相机与机械臂状态未受影响；"
                "可稍后重发指令，或直接使用下方零 LLM 直控按钮（直抓单品 / ↩ 回 Rest / ⏸ 暂停 / 🛑 急停）。"
            )

        step = {
            "step": 1,
            "stage": "llm_unavailable",
            "label": label,
            "status": "warning",
            "latency_ms": measured_ms,
            "detail": clean_reason,
        }
        if on_harness_step is not None:
            await on_harness_step(step)
        if on_text_delta is not None:
            await on_text_delta(reply)
        if on_expression is not None:
            await on_expression(build_expression_event("apologetic", "bow"))
        meta = {
            "provider": "unavailable",
            "model": "none",
            "latency_ms": measured_ms,
            "total_latency_ms": measured_ms,
            "react_rounds": 0,
            "fallback_used": True,
            "fallback_from": provider,
            "fallback_reason": clean_reason,
            "error_category": err_kind,
        }
        self.record_event(session_id, source=source, role="assistant", event_type="message", text=reply, turn_id=turn_id, payload={"action": "none", "llm_meta": meta})
        return {
            "ok": False,
            "turn_id": turn_id,
            "session_id": session_id,
            "reply": reply,
            "reasoning": "",
            "harness_steps": [step],
            "emotion": "apologetic",
            "gesture": "bow",
            "mood": emotion_to_mood("apologetic"),
            "action": "none",
            "tool_result": None,
            "order_result": None,
            "tool_events": [],
            "llm_meta": meta,
        }

    async def _run_single_llm_stream(
        self,
        *,
        provider: str,
        model: str | None = None,
        reasoning_effort: str | None = None,
        messages: list[dict[str, Any]],
        settings: AppRuntimeSettings,
        tools: list[dict[str, Any]],
        cancel_event: asyncio.Event,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        on_reasoning_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        first_token_ms: float | None = None
        chunks: list[str] = []
        reasoning_chunks: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        meta: dict[str, Any] = {}
        temp = settings.ollama.temperature if provider == "ollama" else 0.35

        stream_kwargs: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "tools": tools or None,
            "tool_choice": "auto",
            "temperature": temp,
            "cancel_event": cancel_event,
        }
        if tools:
            try:
                sig = inspect.signature(self._llm_provider.stream_chat)
                if "parallel_tool_calls" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    stream_kwargs["parallel_tool_calls"] = False
            except (TypeError, ValueError):
                pass

        async for delta in self._llm_provider.stream_chat(
            messages,
            settings,
            **stream_kwargs,
        ):
            if cancel_event.is_set():
                raise TurnCancelledError("Turn cancelled during LLM stream")
            if delta.kind == "reasoning" and delta.text:
                if first_token_ms is None:
                    first_token_ms = round((time.monotonic() - t0) * 1000.0, 1)
                reasoning_chunks.append(delta.text)
                if on_reasoning_delta is not None:
                    await on_reasoning_delta(delta.text)
            elif delta.kind == "text" and delta.text:
                if first_token_ms is None:
                    first_token_ms = round((time.monotonic() - t0) * 1000.0, 1)
                chunks.append(delta.text)
                if on_text_delta is not None:
                    await on_text_delta(delta.text)
            elif delta.kind == "tool_call" and delta.tool_call is not None:
                tool_calls.append(delta.tool_call)
            elif delta.kind == "done":
                meta = dict(delta.meta or {})
            elif delta.kind == "structured_json" and delta.parsed_json is not None:
                raw_reply = str(delta.parsed_json.get("reply_zh") or delta.parsed_json.get("reply") or "")
                if raw_reply:
                    chunks.append(raw_reply)
                    if on_text_delta is not None:
                        await on_text_delta(raw_reply)
                meta = dict(delta.meta or {})

        if first_token_ms is not None and "ttft_ms" not in meta:
            meta["ttft_ms"] = first_token_ms
        if "latency_ms" not in meta:
            meta["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 1)

        clean_text, _ = extract_expression_tags("".join(chunks).strip())
        return {"text": clean_text, "reasoning": "".join(reasoning_chunks).strip(), "tool_calls": tool_calls, "meta": meta}

    async def stream_turn(
        self,
        session_id: str,
        user_text: str,
        *,
        source: str = "text_chat",
        turn_id: str | None = None,
        task_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
        on_sentence: Callable[[str, int, bool], Awaitable[None]] | None = None,
        on_tool_call: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_tool_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        on_reasoning_delta: Callable[[str], Awaitable[None]] | None = None,
        on_harness_step: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_expression: Callable[[dict[str, str]], Awaitable[None]] | None = None,
        on_meta: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        allow_offline_fallback: bool = True,
        stateless_history: bool = False,
        send_client: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        sid = (session_id or "default").strip() or "default"
        clean_user = user_text.strip()
        tid = turn_id or self.allocate_turn_id()
        cev = cancel_event or asyncio.Event()

        # Fast-path 0: <1 ms E-Stop / Reset E-Stop bypasses session lock & LLM
        if is_estop_intent(clean_user) or is_reset_estop_intent(clean_user):
            self.cancel_turn(sid)
            return await self._run_estop_fastpath(
                sid,
                clean_user,
                source=source,
                turn_id=tid,
                is_reset=is_reset_estop_intent(clean_user),
                on_text_delta=on_text_delta,
                on_tool_call=on_tool_call,
                on_tool_event=on_tool_event,
                on_expression=on_expression,
                on_harness_step=on_harness_step,
                on_meta=on_meta,
            )

        # Fast-path 1: Busy-session preemption (<35 ms) before acquiring session lock
        if self.is_session_busy(sid):
            await self.preempt_session(sid, reason="preempted_by_new_turn")

        async with self._get_lock(sid):
            self._active_cancels[sid] = cev
            self._busy_sessions.add(sid)
            settings_pre = self._settings_store.get()
            eff_memory_mode: Any = (
                "stateless_logs"
                if stateless_history
                else str(getattr(settings_pre.system2, "memory_mode", "stateless_logs"))
            )
            prior_history = self._build_llm_memory_messages(
                sid, settings_pre, stateless_history=stateless_history
            )
            self.record_event(
                sid,
                source=source,
                role="user",
                event_type="message",
                text=clean_user,
                turn_id=tid,
                payload={"stateless_history": True} if stateless_history else {},
            )
            try:
                settings = self._settings_store.get()
                drift_flag = sid in self._drift_sessions
                bundle = self._harness.compile_prompt(
                    self._settings_store, self._robot_worker, target="chat_sse", drift_reinforcement=drift_flag
                )
                self._drift_sessions.discard(sid)
                provider, configured_model, vlm_reasoning_effort = resolve_vlm_orchestrator_for_settings(settings)
                requested_provider, requested_model = provider, configured_model
                route_degraded = False
                route_degradation_reason = ""
                if self._system2_router is not None:
                    s2_profile = str(getattr(settings.system2, "profile", "local_first_hybrid") or "local_first_hybrid")
                    if provider == "ollama" or s2_profile in ("remote_lan_vlm", "cloud_api_edge"):
                        vla_loaded_now = (
                            bool(self._robot_worker.is_hardware_connected())
                            if hasattr(self._robot_worker, "is_hardware_connected")
                            else False
                        )
                        r_dec = self._system2_router.resolve_route(
                            "fast_react",
                            settings,
                            require_vision=True,
                            vla_already_loaded=vla_loaded_now,
                        )
                        if r_dec.degraded or s2_profile == "remote_lan_vlm":
                            provider = r_dec.provider
                            configured_model = r_dec.model
                            vlm_reasoning_effort = r_dec.reasoning_effort
                            if r_dec.degraded:
                                route_degraded = True
                                route_degradation_reason = str(r_dec.degradation_reason or "system2_router_failover")
                                logger.warning(
                                    "[ConversationHub] System-2 failover %s:%s -> %s:%s (%s)",
                                    requested_provider,
                                    requested_model,
                                    provider,
                                    configured_model,
                                    route_degradation_reason,
                                )
                self._last_route_degraded = route_degraded
                self._last_route_degradation_reason = route_degradation_reason

                ctx_limit_tokens, ctx_clamped, ctx_clamp_reason, ctx_req_limit = self._resolve_effective_context_limit(
                    settings, provider, configured_model
                )
                soft_ratio = float(getattr(settings.system2, "context_compact_soft_ratio", 0.75))
                hard_ratio = float(getattr(settings.system2, "context_compact_hard_ratio", 0.88))
                static_sys = bundle.static_instructions or bundle.instructions

                # Auto-compact older cross-turn history if running in a stateful memory mode and >= soft_ratio
                pre_turn_compacted = False
                if eff_memory_mode != "stateless_logs" and prior_history:
                    pre_est = estimate_messages_tokens(
                        [{"role": "system", "content": static_sys}, *prior_history, {"role": "user", "content": clean_user}],
                        bundle.tools,
                    )
                    if pre_est >= int(ctx_limit_tokens * soft_ratio):
                        c_res = self.compact_session(sid, force=False, reason="auto_pressure_pre_turn")
                        if c_res.get("compacted"):
                            pre_turn_compacted = True
                            prior_history = self._build_llm_memory_messages(
                                sid, settings, stateless_history=stateless_history
                            )

                r1_user_content = clean_user
                if bundle.live_state_block:
                    tail_bits = [bundle.live_state_block]
                    if bundle.rule_reminder:
                        tail_bits.append(bundle.rule_reminder)
                    r1_user_content = f"{clean_user}\n\n" + "\n".join(tail_bits)

                init_breakdown = compute_context_breakdown(
                    system_text=static_sys,
                    tools=bundle.tools,
                    memory_messages=prior_history,
                    turn_messages=[{"role": "user", "content": r1_user_content}],
                )
                init_ctx_budget = build_context_budget_snapshot(
                    breakdown=init_breakdown,
                    limit_tokens=ctx_limit_tokens,
                    memory_mode=eff_memory_mode,
                    soft_threshold_ratio=soft_ratio,
                    hard_threshold_ratio=hard_ratio,
                    compacted=pre_turn_compacted,
                    compaction_count=self._session_compaction_counts.get(sid, 0),
                    requested_limit_tokens=ctx_req_limit,
                    clamped_for_vram=ctx_clamped,
                    clamp_reason=ctx_clamp_reason,
                    model=configured_model,
                    provider=provider,
                ).to_dict()

                if on_meta is not None:
                    await on_meta(
                        {
                            "provider": provider,
                            "model": configured_model,
                            "requested_provider": requested_provider,
                            "requested_model": requested_model,
                            "fallback_used": route_degraded,
                            "degradation_reason": route_degradation_reason,
                            "orchestrator_role": "system2_vlm_react",
                            "harness_fingerprint": bundle.fingerprint,
                            "tools_count": len(bundle.tools),
                            "language": bundle.language,
                            "memory_mode": eff_memory_mode,
                            "context_budget": init_ctx_budget,
                            "turn_id": tid,
                            "task_id": task_id,
                        }
                    )

                if provider != "ollama" and not check_key_readiness(provider).get("ready"):
                    reason = f"{provider} API Key 未配置"
                    if not allow_offline_fallback:
                        raise RuntimeError(reason)
                    return await self._reply_llm_unavailable(
                        sid, clean_user, source=source, turn_id=tid, provider=provider, reason=reason,
                        on_text_delta=on_text_delta, on_expression=on_expression, on_harness_step=on_harness_step,
                    )

                # Static immutable messages[0] for KV Prefix Cache hits; dynamic live state & rule review at tail!
                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": static_sys},
                    *prior_history,
                    {"role": "user", "content": r1_user_content},
                ]
                turn_msg_start_idx = 1 + len(prior_history)
                in_turn_pruned = False
                last_round_input_tokens: int | None = None
                consecutive_silent_only_rounds = 0
                t_turn0 = time.monotonic()
                harness_steps: list[dict[str, Any]] = []
                tool_events: list[dict[str, Any]] = []
                reply_segments: list[str] = []
                reasoning_parts: list[str] = []
                action = "none"
                last_tool_result: dict[str, Any] | None = None
                emotion, gesture = "warm_smile", "none"
                total_usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
                has_usage = False
                llm_meta: dict[str, Any] = {
                    "provider": provider,
                    "model": configured_model,
                    "requested_provider": requested_provider,
                    "requested_model": requested_model,
                    "harness_fingerprint": bundle.fingerprint,
                    "fallback_used": route_degraded,
                    "degradation_reason": route_degradation_reason,
                }

                async def _step(
                    stage: str,
                    label: str,
                    detail: str,
                    *,
                    status: str = "ok",
                    latency_ms: float = 0.0,
                    thought: str | None = None,
                    visual_analysis: dict[str, Any] | None = None,
                    tool_name: str | None = None,
                    tool_args: dict[str, Any] | None = None,
                    telemetry: dict[str, Any] | None = None,
                ) -> None:
                    obj: dict[str, Any] = {
                        "step": len(harness_steps) + 1,
                        "stage": stage,
                        "label": label,
                        "status": status,
                        "latency_ms": round(latency_ms, 1),
                        "detail": detail,
                    }
                    if thought:
                        obj["thought"] = thought
                    if visual_analysis:
                        obj["visual_analysis"] = visual_analysis
                    if tool_name:
                        obj["tool_name"] = tool_name
                    if tool_args:
                        obj["tool_args"] = tool_args
                    if telemetry:
                        obj["telemetry"] = telemetry
                    harness_steps.append(obj)
                    if on_harness_step is not None:
                        await on_harness_step(obj)

                # Step 1: Transparent initial hardware & epistemic state snapshot
                init_pose = (
                    self._robot_worker.get_arm_pose_status()
                    if hasattr(self._robot_worker, "get_arm_pose_status")
                    else {}
                )
                init_inv = getattr(self._robot_worker, "inventory", None)
                init_ver = getattr(init_inv, "verification_state", "stale") if init_inv is not None else "stale"
                init_stale_reason = getattr(init_inv, "stale_reason", "") if init_inv is not None else ""
                active_pol_id = (
                    getattr(getattr(self._robot_worker, "vla_capabilities", None), "policy_id", None)
                    or getattr(settings.robot, "policy_id", "unknown")
                )
                await _step(
                    "context_snapshot",
                    "工位初始状态快照",
                    (
                        f"机械臂：{getattr(self._robot_worker, 'worker_state', 'unknown')} · "
                        f"Rest={'在位' if init_pose.get('in_rest_envelope', True) else '偏离'} (Δ={init_pose.get('max_rest_delta_deg', 0)}°) · "
                        f"VLA策略：{active_pol_id} · "
                        f"库存状态：{init_ver}{f' ({init_stale_reason})' if init_stale_reason else ''}"
                    ),
                    telemetry={
                        "worker_state": getattr(self._robot_worker, "worker_state", "unknown"),
                        "policy_id": active_pol_id,
                        "in_rest_envelope": init_pose.get("in_rest_envelope", True),
                        "max_rest_delta_deg": init_pose.get("max_rest_delta_deg", 0),
                        "inventory_verification_state": init_ver,
                        "stale_reason": init_stale_reason,
                    },
                )

                round_idx = 0
                persisted_turn = False
                interrupted_reason: str | None = None
                turn_run_id: str | None = (
                    self._run_recorder.current_run_id if self._run_recorder is not None else None
                )
                try:
                    while round_idx < MAX_REACT_ROUNDS:
                        if cev.is_set() or self._robot_worker.estop_latched:
                            interrupted_reason = "estop_latched" if self._robot_worker.estop_latched else "cancelled"
                            break
                        round_idx += 1
                        self._emit_react_loop_state(
                            stage="think",
                            active=True,
                            session_id=sid,
                            turn_id=tid,
                            round_idx=round_idx,
                            provider=provider,
                            model=configured_model,
                            note=f"Round {round_idx} ReAct 推理规划",
                        )
                        if round_idx == 1 and pre_turn_compacted:
                            await _step(
                                "context_compacted",
                                "跨轮记忆自动压缩",
                                f"上下文逼近 {int(soft_ratio * 100)}% 软阈值，已将较早历史折叠为结构化摘要（累计压缩 {self._session_compaction_counts.get(sid, 0)} 次）。",
                            )
                        if round_idx >= 2:
                            # Keep messages[0] 100% static for KV Prefix Cache hits; fold older tool blobs if >= soft_ratio!
                            messages, did_prune = prune_in_turn_tool_messages(
                                messages,
                                tools=bundle.tools,
                                max_tokens=ctx_limit_tokens,
                                soft_ratio=soft_ratio,
                                keep_recent_tool_rounds=1,
                            )
                            if did_prune:
                                in_turn_pruned = True
                                await _step(
                                    "context_compacted",
                                    f"Round {round_idx} · 轮内上下文自动折叠",
                                    f"单轮多步上下文接近 {int(soft_ratio * 100)}%（窗口 {ctx_limit_tokens} tok），已自动折叠较早工具返回并完整保留最新观测。",
                                )

                        emitted_txt = False

                        async def _on_txt(d: str) -> None:
                            nonlocal emitted_txt
                            if reply_segments and not emitted_txt:
                                emitted_txt = True
                                if on_text_delta is not None:
                                    await on_text_delta("\n")
                            else:
                                emitted_txt = True
                            if on_text_delta is not None:
                                await on_text_delta(d)

                        try:
                            cur = await self._run_single_llm_stream(
                                provider=provider,
                                model=configured_model,
                                reasoning_effort=vlm_reasoning_effort,
                                messages=messages,
                                settings=settings,
                                tools=bundle.tools,
                                cancel_event=cev,
                                on_text_delta=_on_txt,
                                on_reasoning_delta=on_reasoning_delta,
                            )
                        except TurnCancelledError:
                            interrupted_reason = "estop_latched" if self._robot_worker.estop_latched else "cancelled"
                            break
                        except Exception as exc:
                            if round_idx == 1 and not tool_events:
                                raise
                            llm_meta["followup_error"] = sanitize_for_debug_trace(str(exc))
                            interrupted_reason = f"followup_error:{exc}"
                            break

                        pmeta = cur.get("meta") or {}
                        for k_m in ("provider", "api", "model", "proxy", "reasoning_effort"):
                            if pmeta.get(k_m):
                                llm_meta[k_m] = pmeta[k_m]
                        if round_idx == 1 and pmeta.get("ttft_ms") is not None:
                            llm_meta["ttft_ms"] = pmeta["ttft_ms"]
                        round_usage = pmeta.get("usage") if isinstance(pmeta.get("usage"), dict) else None
                        if round_usage:
                            has_usage = True
                            if int(round_usage.get("input_tokens") or 0) > 0:
                                last_round_input_tokens = int(round_usage["input_tokens"])
                            for uk in ("input_tokens", "output_tokens", "reasoning_tokens"):
                                total_usage[uk] += int(round_usage.get(uk) or 0)

                        if pmeta.get("latency_ms") is not None:
                            self._last_react_round_ms = float(pmeta["latency_ms"])

                        round_reasoning = str(cur.get("reasoning") or "").strip()

                        pass_tcs = list(cur["tool_calls"])
                        silent_tcs = [tc for tc in pass_tcs if self._tool_executor.is_silent(str(tc.get("name") or ""))]
                        non_silent_tcs = [tc for tc in pass_tcs if not self._tool_executor.is_silent(str(tc.get("name") or ""))]

                        if cur["text"] and not _is_raw_tool_json_echo(cur["text"], non_silent_tcs):
                            reply_segments.append(cur["text"])

                        silent_results: list[tuple[dict[str, Any], dict[str, Any]]] = []
                        for stc in silent_tcs:
                            s_call_id = str(stc.get("id") or f"tc_{uuid.uuid4().hex[:6]}")
                            stc_norm = {**stc, "id": s_call_id}
                            s_ctx = ToolExecutionContext(
                                session_id=sid,
                                call_id=s_call_id,
                                source=source,
                                turn_id=tid,
                                task_id=task_id,
                                allowed_scope="react",
                                send_client=send_client,
                            )
                            sres = await self._tool_executor.execute(str(stc.get("name") or ""), stc.get("arguments") or "{}", s_ctx)
                            silent_results.append((stc_norm, sres))
                            if sres.get("ok"):
                                emotion = str(sres.get("emotion") or emotion)
                                gesture = str(sres.get("gesture") or gesture)

                        # Build transparent decision rationale for this round (model CoT + explicit tool args/reasons)
                        call_descs: list[str] = []
                        call_reasons: list[str] = []
                        for tc in non_silent_tcs:
                            tname_i = str(tc.get("name") or "")
                            raw_a = tc.get("arguments") or "{}"
                            try:
                                pa = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a if isinstance(raw_a, dict) else {})
                            except Exception:
                                pa = {}
                            arg_bits = []
                            if pa.get("sku_id"):
                                arg_bits.append(f"sku={pa['sku_id']}")
                            if pa.get("max_duration_s") is not None:
                                arg_bits.append(f"max={pa['max_duration_s']}s")
                            rsn = str(pa.get("reason") or "").strip()
                            arg_s = f"({', '.join(arg_bits)})" if arg_bits else ""
                            call_descs.append(f"{tname_i}{arg_s}" + (f" — {rsn}" if rsn else ""))
                            if rsn:
                                call_reasons.append(f"{tname_i}: {rsn}")

                        thought_blocks: list[str] = []
                        if round_reasoning:
                            thought_blocks.append(round_reasoning)
                        if cur["text"] and non_silent_tcs:
                            thought_blocks.append(f"阶段性说明：{cur['text'].strip()}")
                        if call_reasons and not round_reasoning:
                            thought_blocks.append("决策依据：" + "；".join(call_reasons))
                        step_thought = "\n".join(thought_blocks).strip() or None
                        if step_thought:
                            reasoning_parts.append(f"[Round {round_idx} · {llm_meta.get('model') or configured_model}]\n{step_thought}")

                        tok_note = ""
                        if round_usage:
                            tok_note = f" · in:{round_usage.get('input_tokens', 0)} cot:{round_usage.get('reasoning_tokens', 0)} out:{round_usage.get('output_tokens', 0)}"
                        round_detail = (
                            f"决策调用：{'；'.join(call_descs)}{tok_note}"
                            if non_silent_tcs
                            else f"汇总回复（{len(cur['text'])} 字）{tok_note}"
                        )
                        await _step(
                            f"round_{round_idx}",
                            f"Round {round_idx} · {llm_meta.get('model') or configured_model} 决策",
                            round_detail,
                            latency_ms=float(pmeta.get("latency_ms") or 0.0),
                            thought=step_thought,
                            telemetry={"usage": round_usage, "reasoning_effort": pmeta.get("reasoning_effort")} if round_usage else None,
                        )

                        if not non_silent_tcs:
                            # Fix silent-tool-only premature exit (e.g. parallel_tool_calls=False emitting set_avatar_expression first)
                            if silent_results and not cur["text"].strip() and consecutive_silent_only_rounds < 2:
                                consecutive_silent_only_rounds += 1
                                silent_assistant_msg: dict[str, Any] = {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": stc_n["id"],
                                            "type": "function",
                                            "function": {
                                                "name": str(stc_n.get("name") or ""),
                                                "arguments": stc_n.get("arguments") or "{}",
                                            },
                                        }
                                        for stc_n, _ in silent_results
                                    ],
                                }
                                messages.append(silent_assistant_msg)
                                for stc_n, sres_n in silent_results:
                                    messages.append(
                                        {
                                            "role": "tool",
                                            "tool_call_id": stc_n["id"],
                                            "name": str(stc_n.get("name") or ""),
                                            "content": json.dumps(sres_n, ensure_ascii=False, default=str),
                                        }
                                    )
                                continue
                            break
                        consecutive_silent_only_rounds = 0

                        assistant_msg: dict[str, Any] = {
                            "role": "assistant",
                            "content": cur["text"] or None,
                            "tool_calls": [
                                {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc.get("arguments") or "{}"}}
                                for tc in non_silent_tcs
                            ],
                        }
                        if provider == "deepseek" and cur.get("reasoning"):
                            assistant_msg["reasoning_content"] = cur["reasoning"]
                        messages.append(assistant_msg)

                        for tc in non_silent_tcs:
                            if cev.is_set() or self._robot_worker.estop_latched:
                                interrupted_reason = "estop_latched" if self._robot_worker.estop_latched else "cancelled"
                                break
                            tname = str(tc.get("name") or "")
                            tc_id = str(tc.get("id") or f"tc_{uuid.uuid4().hex[:6]}")
                            raw_args = tc.get("arguments") or "{}"
                            try:
                                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                            except Exception:
                                parsed_args = {}

                            if on_tool_call is not None:
                                await on_tool_call({"call_id": tc_id, "name": tname, "arguments": parsed_args, "silent": False})

                            self._emit_react_loop_state(
                                stage=(
                                    "observe"
                                    if tname in ("inspect_sorting_station", "get_world_state", "get_arm_pose_status", "wait_for_workspace_event")
                                    else ("supervise" if tname == "execute_vla_pick_and_place" else "act")
                                ),
                                active=True,
                                session_id=sid,
                                turn_id=tid,
                                round_idx=round_idx,
                                provider=provider,
                                model=configured_model,
                                note=f"Tool · {tname}",
                            )
                            t_t0 = time.monotonic()
                            tc_ctx = ToolExecutionContext(
                                session_id=sid,
                                call_id=tc_id,
                                source=source,
                                turn_id=tid,
                                task_id=task_id,
                                allowed_scope="react",
                                send_client=send_client,
                            )
                            live_emitted_tick_ids: set[str] = set()
                            live_tick_counter = 0

                            async def _emit_supervision_tick_step(tk: dict[str, Any]) -> None:
                                nonlocal live_tick_counter
                                tid_k = str(tk.get("tick_id") or "")
                                if tid_k and tid_k in live_emitted_tick_ids:
                                    return
                                if tid_k:
                                    live_emitted_tick_ids.add(tid_k)
                                live_tick_counter += 1
                                tk_va = {
                                    "tick_id": tid_k or f"supv-{live_tick_counter}",
                                    "observation_kind": "supervision_tick",
                                    "provider": tk.get("provider"),
                                    "model": tk.get("model"),
                                    "tier": tk.get("tier") or "supervise",
                                    "configured_hz": tk.get("configured_hz"),
                                    "measured_rolling_hz": tk.get("measured_rolling_hz"),
                                    "instant_hz": tk.get("instant_hz"),
                                    "latency_ms": tk.get("latency_ms"),
                                    "world_version": tk.get("world_version"),
                                    "anomaly_class": tk.get("anomaly_class"),
                                    "gripper_loaded": tk.get("gripper_loaded"),
                                    "gripped_sku": tk.get("gripped_sku"),
                                    "recommended_stop": tk.get("recommended_stop"),
                                    "frame_urls": tk.get("frame_urls") or {},
                                    "camera_views": ["TOP", "WRIST"],
                                    "notes": str(tk.get("summary") or ""),
                                }
                                tk_hz = tk.get("measured_rolling_hz") or tk.get("instant_hz") or 0.0
                                await _step(
                                    "vlm_observe",
                                    f"视觉监督 #{live_tick_counter} · {tk.get('model') or 'vlm'} ({tk_hz} Hz)",
                                    f"[{tk.get('status')}/{tk.get('anomaly_class')}] {tk.get('summary') or '过程监督正常'}",
                                    status="warning" if tk.get("status") == "anomaly" else "ok",
                                    latency_ms=float(tk.get("latency_ms") or 0.0),
                                    visual_analysis=tk_va,
                                    telemetry={"world_version": tk.get("world_version"), "recommended_stop": tk.get("recommended_stop")},
                                )
                                if self._debug_tracer is not None:
                                    self._debug_tracer.record(
                                        kind="vlm_supervise",
                                        title=f"Supervise #{live_tick_counter} · {tk.get('model') or 'vlm'} ({tk_hz} Hz)",
                                        direction=f"SkillSupervisor → {str(tk.get('provider') or 'vlm').upper()}",
                                        status="warning" if tk.get("status") == "anomaly" else "ok",
                                        summary=str(tk.get("summary") or "")[:180],
                                        latency_ms=float(tk.get("latency_ms") or 0.0),
                                        provider=str(tk.get("provider") or ""),
                                        model=str(tk.get("model") or ""),
                                        reasoning=str(tk.get("summary") or ""),
                                        session_id=sid,
                                        turn_id=tid,
                                        payload=tk,
                                    )
                                self._emit_react_loop_state(
                                    stage="supervise",
                                    active=True,
                                    session_id=sid,
                                    turn_id=tid,
                                    round_idx=round_idx,
                                    provider=str(tk.get("provider") or provider),
                                    model=str(tk.get("model") or configured_model),
                                    note=f"Supervise #{live_tick_counter} · {tk.get('anomaly_class') or 'none'}",
                                )

                            async def _on_live_tick_obj(tick_obj: Any) -> None:
                                tk_dict = tick_obj.to_dict() if hasattr(tick_obj, "to_dict") else (dict(tick_obj) if isinstance(tick_obj, dict) else None)
                                if tk_dict is not None:
                                    await _emit_supervision_tick_step(tk_dict)

                            if tname == "execute_vla_pick_and_place":
                                self._live_supervision_handlers[sid] = _on_live_tick_obj
                            try:
                                res = await self._tool_executor.execute(tname, raw_args, tc_ctx)
                            finally:
                                if tname == "execute_vla_pick_and_place":
                                    self._live_supervision_handlers.pop(sid, None)
                            tool_ms = round((time.monotonic() - t_t0) * 1000.0, 1)
                            action = tname
                            last_tool_result = res
                            tc_ev = {"call_id": tc_id, "name": tname, "arguments": parsed_args, "result": res, "duration_ms": tool_ms, "round": round_idx, "silent": False}
                            tool_events.append(tc_ev)

                            # Catch-up emit any in-motion supervision ticks not already streamed live
                            if tname == "execute_vla_pick_and_place" and isinstance(res.get("supervision_ticks"), list):
                                for tk in res["supervision_ticks"]:
                                    if isinstance(tk, dict):
                                        await _emit_supervision_tick_step(tk)

                            summary = _summarize_tool_result(tname, res)
                            rich_detail, visual_analysis, telemetry = _build_tool_step_enrichment(tname, parsed_args if isinstance(parsed_args, dict) else {}, res)
                            if tname == "inspect_sorting_station" and visual_analysis and visual_analysis.get("notes"):
                                reasoning_parts.append(
                                    f"[Round {round_idx} · VLM 双摄视觉分析 ({'+'.join(visual_analysis.get('camera_views') or [])})]\n"
                                    f"{visual_analysis['notes']}"
                                )
                            await _step(
                                "tool_exec",
                                f"Tool · {tname} (R{round_idx})",
                                rich_detail,
                                status="ok" if res.get("ok") is not False else "warning",
                                latency_ms=tool_ms,
                                visual_analysis=visual_analysis,
                                tool_name=tname,
                                tool_args=parsed_args if isinstance(parsed_args, dict) else {},
                                telemetry=telemetry,
                            )
                            if self._debug_tracer is not None:
                                self._debug_tracer.record(
                                    kind="tool_exec",
                                    title=f"R{round_idx} · {tname}",
                                    direction=f"ToolExecutor → {tname}",
                                    status="ok" if res.get("ok") is not False else "warning",
                                    summary=summary[:180],
                                    latency_ms=tool_ms,
                                    reasoning=str((visual_analysis or {}).get("notes") or parsed_args.get("reason") or "") if isinstance(parsed_args, dict) else "",
                                    session_id=sid,
                                    turn_id=tid,
                                    payload={
                                        "round": round_idx,
                                        "call_id": tc_id,
                                        "arguments": parsed_args,
                                        "result": res,
                                        "visual_analysis": visual_analysis,
                                        "telemetry": telemetry,
                                    },
                                )
                            if on_tool_event is not None:
                                await on_tool_event(tc_ev)

                            refreshed_obs = self._harness.compile_prompt(
                                self._settings_store, self._robot_worker, target="chat_sse"
                            )
                            llm_obs = compact_tool_result_for_llm(
                                tname,
                                res,
                                live_state_block=refreshed_obs.live_state_block,
                                rule_reminder=refreshed_obs.rule_reminder,
                            )
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc_id,
                                    "name": tname,
                                    "content": json.dumps(llm_obs, ensure_ascii=False, default=str),
                                }
                            )
                except Exception as exc:
                    if not allow_offline_fallback:
                        raise
                    elapsed_ms = round((time.monotonic() - t_turn0) * 1000.0, 1)
                    persisted_turn = True
                    return await self._reply_llm_unavailable(
                        sid, clean_user, source=source, turn_id=tid, provider=provider, reason=f"{provider} 调用失败: {exc}",
                        latency_ms=elapsed_ms,
                        on_text_delta=on_text_delta, on_expression=on_expression, on_harness_step=on_harness_step,
                    )

                if interrupted_reason:
                    await _step(
                        "turn_interrupted",
                        "本轮执行中止",
                        f"中止原因：{interrupted_reason}（已保留全部前置观测与工具记录）",
                        status="warning",
                    )

                reply_text = "\n".join(s for s in reply_segments if s.strip()).strip()
                if not reply_text:
                    if cev.is_set() or self._robot_worker.estop_latched:
                        reply_text = "当前对话已中断，机械臂保持原地安全持位。"
                    elif tool_events:
                        reply_text = _summarize_tool_result(tool_events[-1]["name"], tool_events[-1]["result"])
                    else:
                        reply_text = "收到，已处理。"
                    if on_text_delta is not None and not cev.is_set():
                        await on_text_delta(reply_text)

                if detect_language_drift(reply_text, bundle.language):
                    self._drift_sessions.add(sid)
                    llm_meta["language_drift_detected"] = True

                if emotion == "warm_smile" and gesture == "none":
                    emotion, gesture = infer_expression_from_text(reply_text)

                full_reasoning = "\n\n".join(p for p in reasoning_parts if p.strip()).strip()
                if has_usage:
                    llm_meta["usage"] = total_usage
                llm_meta["react_rounds"] = round_idx
                llm_meta["latency_ms"] = round((time.monotonic() - t_turn0) * 1000.0, 1)
                llm_meta["total_latency_ms"] = llm_meta["latency_ms"]
                llm_meta["memory_mode"] = eff_memory_mode
                if interrupted_reason:
                    llm_meta["interrupted_reason"] = interrupted_reason

                final_breakdown = compute_context_breakdown(
                    system_text=static_sys,
                    tools=bundle.tools,
                    memory_messages=prior_history,
                    turn_messages=messages[turn_msg_start_idx:],
                )
                final_ctx_budget = build_context_budget_snapshot(
                    breakdown=final_breakdown,
                    limit_tokens=ctx_limit_tokens,
                    memory_mode=eff_memory_mode,
                    soft_threshold_ratio=soft_ratio,
                    hard_threshold_ratio=hard_ratio,
                    provider_input_tokens=last_round_input_tokens,
                    in_turn_pruned=in_turn_pruned,
                    compacted=pre_turn_compacted,
                    compaction_count=self._session_compaction_counts.get(sid, 0),
                    requested_limit_tokens=ctx_req_limit,
                    clamped_for_vram=ctx_clamped,
                    clamp_reason=ctx_clamp_reason,
                    model=str(llm_meta.get("model") or configured_model),
                    provider=provider,
                ).to_dict()
                llm_meta["context_budget"] = final_ctx_budget
                self._session_last_context_budget[sid] = final_ctx_budget

                tool_summary_bits = [
                    f"{te['name']}({'ok' if (te.get('result') or {}).get('ok', True) else 'fail'})"
                    for te in tool_events
                    if isinstance(te, dict) and te.get("name")
                ]
                tool_summary_str = (
                    ("工具记录: " if bundle.language != "en-US" else "Tools: ") + " → ".join(tool_summary_bits)
                    if tool_summary_bits
                    else ""
                )
                self.record_event(
                    sid,
                    source=source,
                    role="assistant",
                    event_type="message",
                    text=reply_text,
                    turn_id=tid,
                    payload={
                        "action": action,
                        "react_rounds": round_idx,
                        "reasoning": full_reasoning,
                        "llm_meta": llm_meta,
                        "tool_summary": tool_summary_str,
                        **({"stateless_history": True} if stateless_history else {}),
                    },
                )
                if eff_memory_mode == "rolling_compact" and not stateless_history:
                    self.compact_session(sid, force=False, reason="rolling_post_turn")
                if self._run_recorder is not None:
                    self._run_recorder.record_react_turn(
                        session_id=sid,
                        turn_id=tid,
                        task_id=task_id,
                        source=source,
                        user_text=clean_user,
                        reply_text=reply_text,
                        reasoning=full_reasoning,
                        action=action,
                        react_rounds=round_idx,
                        prompt_fingerprint=bundle.fingerprint,
                        harness_steps=harness_steps,
                        tool_events=tool_events,
                        llm_meta=llm_meta,
                    )
                if self._debug_tracer is not None:
                    self._debug_tracer.record(
                        kind="llm_turn",
                        title=f"Agent ({round_idx}R) · {llm_meta.get('model') or configured_model}" + (f" → {action}" if action != "none" else ""),
                        direction=f"Chat → {provider.upper()} ({round_idx}R)",
                        status="warning" if (llm_meta.get("followup_error") or interrupted_reason) else "ok",
                        summary=reply_text[:180],
                        latency_ms=llm_meta["total_latency_ms"],
                        provider=str(llm_meta.get("provider") or provider),
                        model=str(llm_meta.get("model") or configured_model),
                        reasoning=full_reasoning,
                        session_id=sid,
                        turn_id=tid,
                        payload={"user_text": clean_user, "reply": reply_text, "action": action, "react_rounds": round_idx, "harness_steps": harness_steps, "tool_events": tool_events, "llm_meta": llm_meta},
                    )
                persisted_turn = True
                if on_expression is not None:
                    await on_expression(build_expression_event(emotion, gesture))

                return {
                    "ok": True,
                    "turn_id": tid,
                    "session_id": sid,
                    "reply": reply_text,
                    "reasoning": full_reasoning,
                    "harness_steps": harness_steps,
                    "emotion": emotion,
                    "gesture": gesture,
                    "mood": emotion_to_mood(emotion),
                    "action": action,
                    "react_rounds": round_idx,
                    "tool_result": last_tool_result,
                    "order_result": last_tool_result,
                    "tool_events": tool_events,
                    "llm_meta": llm_meta,
                }
            finally:
                if not locals().get("persisted_turn", True) and (locals().get("harness_steps") or locals().get("tool_events")):
                    # Guarantee partial ReAct turn persistence even if cancelled mid-stream by E-Stop or client disconnect
                    _hs = list(locals().get("harness_steps") or [])
                    _te = list(locals().get("tool_events") or [])
                    _rp = list(locals().get("reasoning_parts") or [])
                    _lm = dict(locals().get("llm_meta") or {})
                    _t0 = locals().get("t_turn0")
                    _elapsed = round((time.monotonic() - _t0) * 1000.0, 1) if isinstance(_t0, float) else 0.0
                    _lm["react_rounds"] = int(locals().get("round_idx") or 0)
                    _lm["latency_ms"] = _elapsed
                    _lm["total_latency_ms"] = _elapsed
                    _lm["interrupted_reason"] = "estop_or_stream_disconnect"
                    _fr = "\n\n".join(p for p in _rp if p.strip()).strip()
                    _act = str(locals().get("action") or "none")
                    _hs.append({
                        "step": len(_hs) + 1,
                        "stage": "turn_interrupted",
                        "label": "本轮中途中断（已自动留档）",
                        "status": "warning",
                        "latency_ms": 0.0,
                        "detail": "对话在流式推理阶段被急停或连接断开打断，已自动保全全部前置步骤与观测。",
                    })
                    if self._run_recorder is not None:
                        with contextlib.suppress(Exception):
                            self._run_recorder.record_react_turn(
                                session_id=sid,
                                turn_id=tid,
                                task_id=task_id,
                                source=source,
                                user_text=clean_user,
                                reply_text="（本轮中途中断，已自动留档全部前置步骤）",
                                reasoning=_fr,
                                action=_act,
                                react_rounds=_lm["react_rounds"],
                                prompt_fingerprint=str(_lm.get("harness_fingerprint") or ""),
                                harness_steps=_hs,
                                tool_events=_te,
                                llm_meta=_lm,
                                run_id=locals().get("turn_run_id"),
                            )
                    if self._debug_tracer is not None:
                        with contextlib.suppress(Exception):
                            self._debug_tracer.record(
                                kind="llm_turn",
                                title=f"Agent ({_lm['react_rounds']}R · 中断) · {_lm.get('model') or 'vlm'}" + (f" → {_act}" if _act != "none" else ""),
                                direction=f"Chat → {str(_lm.get('provider') or 'vlm').upper()} (INTERRUPTED)",
                                status="warning",
                                summary="（本轮中途中断，已自动留档全部前置步骤）",
                                latency_ms=_elapsed,
                                provider=str(_lm.get("provider") or ""),
                                model=str(_lm.get("model") or ""),
                                reasoning=_fr,
                                session_id=sid,
                                turn_id=tid,
                                payload={"user_text": clean_user, "reply": "（本轮中途中断，已自动留档全部前置步骤）", "action": _act, "react_rounds": _lm["react_rounds"], "harness_steps": _hs, "tool_events": _te, "llm_meta": _lm},
                            )
                self._busy_sessions.discard(sid)
                if self._active_cancels.get(sid) is cev:
                    self._active_cancels.pop(sid, None)
                self._emit_react_loop_state(
                    stage="idle",
                    active=False,
                    session_id=sid,
                    turn_id=tid,
                    round_idx=int(locals().get("round_idx") or 0),
                    note="ReAct 回合结束，进入待命",
                )

    async def run_turn(
        self,
        session_id: str,
        user_text: str,
        *,
        source: str = "text_chat",
        speak: bool = False,
        stateless_history: bool = False,
        speech_synthesizer: Any | None = None,
    ) -> dict[str, Any]:
        res = await self.stream_turn(
            session_id,
            user_text,
            source=source,
            allow_offline_fallback=True,
            stateless_history=stateless_history,
        )
        if speak and speech_synthesizer and res.get("reply"):
            audio_b64, eng, sr, err = await speech_synthesizer(res["reply"], self._settings_store.get())
            res["audio_wav_base64"] = audio_b64
            res["tts_engine"] = eng
            res["tts_sample_rate"] = sr
            res["tts_error"] = err
        return res
