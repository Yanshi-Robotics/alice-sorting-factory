"""Minimal UnifiedConversationHub: <1 ms E-Stop fast-path, <35 ms busy preemption, and standard Tool-Calling loop."""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from factory_harness import detect_language_drift, is_estop_intent, is_reset_estop_intent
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
from app.infra.settings import AppRuntimeSettings, SettingsStore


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
    if tool_name == "get_arm_pose_status":
        in_r = bool(res.get("in_rest_envelope", True))
        delta = res.get("max_rest_delta_deg", 0.0)
        return f"Rest {'在位' if in_r else '偏离'} (偏差 {delta}°, 状态 {res.get('worker_state', 'unknown')})"
    if tool_name == "return_arm_to_rest":
        if res.get("ok"):
            phases = " → ".join(res.get("phases_executed") or ["rest"])
            err = res.get("max_rest_error_deg")
            return f"已回到 Rest（{phases}{f'，误差 {err}°' if err is not None else ''}）。"
        return str(res.get("message") or res.get("error") or res.get("reason") or "回 Rest 未完成。")
    if tool_name == "inspect_sorting_station":
        if res.get("ok"):
            inv = res.get("inventory") or {}
            unk = inv.get("unknown_objects") or []
            return (
                f"双摄扫描完成：绿垫 果仁 {inv.get('guoren', 0)} / 南瓜 {inv.get('nangua', 0)} / 麻花 {inv.get('mahua', 0)}；"
                f"三仓 左 {inv.get('bin_left', 0)} / 中 {inv.get('bin_middle', 0)} / 右 {inv.get('bin_right', 0)}"
                + (f"；异物：{'、'.join(unk)}" if unk else "")
            )
        return f"视觉扫描失败：{res.get('error') or res.get('reason') or '请检查相机或 VLM 配置'}。"
    if tool_name == "execute_vla_pick_and_place":
        name_zh = str(res.get("name_zh") or res.get("sku_id") or "目标物料")
        bin_zh = str(res.get("bin_label_zh") or res.get("target_bin") or "对应仓")
        sr = str(res.get("stop_reason") or "")
        dur = res.get("duration_s")
        dur_s = f" ({dur}s)" if dur is not None else ""
        if res.get("ok"):
            return f"已完成 {name_zh} → {bin_zh}{dur_s} [{sr}]。"
        return str(res.get("reason") or res.get("error") or f"{name_zh} 结束 [{sr}]{dur_s}。")
    return str(res.get("reason") or res.get("message") or res.get("error") or "指令已执行。")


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
        max_sessions: int = 32,
    ) -> None:
        self._settings_store = settings_store
        self._tool_executor = tool_executor
        self._llm_provider = llm_provider
        self._robot_worker = robot_worker
        self._harness = harness
        self._debug_tracer = debug_tracer
        self._run_recorder = run_recorder
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, list[TimelineEvent]] = OrderedDict()
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._busy_sessions: set[str] = set()
        self._active_cancels: dict[str, asyncio.Event] = {}
        self._drift_sessions: set[str] = set()
        self._tool_executor.set_event_recorder(self.record_event)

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

    async def _reply_llm_unavailable(
        self,
        session_id: str,
        user_text: str,
        *,
        source: str,
        turn_id: str,
        provider: str,
        reason: str,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        on_expression: Callable[[dict[str, str]], Awaitable[None]] | None = None,
        on_harness_step: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        clean_reason = str(sanitize_for_debug_trace(reason))
        reply = (
            f"当前无法调用大模型（{clean_reason}）。请在右上角「🔑 密钥」或 config/config.yaml 完成配置；"
            "如需直接操控真机，请直接使用下方直控按钮（直抓单品 / ↩ 回 Rest / ⏸ 暂停 / 🛑 急停）。"
        )
        step = {"step": 1, "stage": "llm_unavailable", "label": f"LLM 不可用 ({provider})", "status": "warning", "latency_ms": 0.5, "detail": clean_reason}
        if on_harness_step is not None:
            await on_harness_step(step)
        if on_text_delta is not None:
            await on_text_delta(reply)
        if on_expression is not None:
            await on_expression(build_expression_event("apologetic", "bow"))
        meta = {
            "provider": "unavailable",
            "model": "none",
            "latency_ms": 0.5,
            "total_latency_ms": 0.5,
            "react_rounds": 0,
            "fallback_used": True,
            "fallback_from": provider,
            "fallback_reason": clean_reason,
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

        async for delta in self._llm_provider.stream_chat(
            messages,
            settings,
            provider=provider,
            model=model,
            reasoning_effort=reasoning_effort,
            tools=tools or None,
            tool_choice="auto",
            temperature=temp,
            cancel_event=cancel_event,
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
            prior_history = self._history_messages(sid)
            self.record_event(sid, source=source, role="user", event_type="message", text=clean_user, turn_id=tid)
            try:
                settings = self._settings_store.get()
                drift_flag = sid in self._drift_sessions
                bundle = self._harness.compile_prompt(
                    self._settings_store, self._robot_worker, target="chat_sse", drift_reinforcement=drift_flag
                )
                self._drift_sessions.discard(sid)
                provider, configured_model, vlm_reasoning_effort = resolve_vlm_orchestrator_for_settings(settings)

                if on_meta is not None:
                    await on_meta(
                        {
                            "provider": provider,
                            "model": configured_model,
                            "orchestrator_role": "system2_vlm_react",
                            "harness_fingerprint": bundle.fingerprint,
                            "tools_count": len(bundle.tools),
                            "language": bundle.language,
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

                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": bundle.instructions},
                    *prior_history,
                    {"role": "user", "content": clean_user},
                ]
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
                    "harness_fingerprint": bundle.fingerprint,
                    "fallback_used": False,
                }

                async def _step(stage: str, label: str, detail: str, *, status: str = "ok", latency_ms: float = 0.0) -> None:
                    obj = {"step": len(harness_steps) + 1, "stage": stage, "label": label, "status": status, "latency_ms": round(latency_ms, 1), "detail": detail}
                    harness_steps.append(obj)
                    if on_harness_step is not None:
                        await on_harness_step(obj)

                round_idx = 0
                try:
                    while round_idx < MAX_REACT_ROUNDS:
                        if cev.is_set() or self._robot_worker.estop_latched:
                            break
                        round_idx += 1
                        if round_idx >= 2:
                            refreshed = self._harness.compile_prompt(self._settings_store, self._robot_worker, target="chat_sse")
                            messages[0] = {"role": "system", "content": refreshed.instructions}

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
                            break
                        except Exception as exc:
                            if round_idx == 1 and not tool_events:
                                raise
                            llm_meta["followup_error"] = sanitize_for_debug_trace(str(exc))
                            break

                        pmeta = cur.get("meta") or {}
                        for k_m in ("provider", "api", "model", "proxy", "reasoning_effort"):
                            if pmeta.get(k_m):
                                llm_meta[k_m] = pmeta[k_m]
                        if round_idx == 1 and pmeta.get("ttft_ms") is not None:
                            llm_meta["ttft_ms"] = pmeta["ttft_ms"]
                        if pmeta.get("usage"):
                            has_usage = True
                            for uk in ("input_tokens", "output_tokens", "reasoning_tokens"):
                                total_usage[uk] += int(pmeta["usage"].get(uk) or 0)

                        if cur["text"]:
                            reply_segments.append(cur["text"])
                        if cur.get("reasoning"):
                            reasoning_parts.append(cur["reasoning"])

                        pass_tcs = list(cur["tool_calls"])
                        silent_tcs = [tc for tc in pass_tcs if self._tool_executor.is_silent(str(tc.get("name") or ""))]
                        non_silent_tcs = [tc for tc in pass_tcs if not self._tool_executor.is_silent(str(tc.get("name") or ""))]

                        for stc in silent_tcs:
                            s_ctx = ToolExecutionContext(
                                session_id=sid,
                                call_id=str(stc.get("id") or f"tc_{uuid.uuid4().hex[:6]}"),
                                source=source,
                                turn_id=tid,
                                task_id=task_id,
                                allowed_scope="react",
                                send_client=send_client,
                            )
                            sres = await self._tool_executor.execute(str(stc.get("name") or ""), stc.get("arguments") or "{}", s_ctx)
                            if sres.get("ok"):
                                emotion = str(sres.get("emotion") or emotion)
                                gesture = str(sres.get("gesture") or gesture)

                        await _step(
                            f"round_{round_idx}",
                            f"Round {round_idx} · {llm_meta.get('model') or configured_model}",
                            f"调用工具：{', '.join(str(t.get('name')) for t in non_silent_tcs)}" if non_silent_tcs else f"回复完成 ({len(cur['text'])} 字)",
                            latency_ms=float(pmeta.get("latency_ms") or 0.0),
                        )

                        if not non_silent_tcs:
                            break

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
                            res = await self._tool_executor.execute(tname, raw_args, tc_ctx)
                            tool_ms = round((time.monotonic() - t_t0) * 1000.0, 1)
                            action = tname
                            last_tool_result = res
                            tc_ev = {"call_id": tc_id, "name": tname, "arguments": parsed_args, "result": res, "duration_ms": tool_ms, "round": round_idx, "silent": False}
                            tool_events.append(tc_ev)

                            summary = _summarize_tool_result(tname, res)
                            await _step("tool_exec", f"Tool · {tname} (R{round_idx})", summary[:140], status="ok" if res.get("ok") is not False else "warning", latency_ms=tool_ms)
                            if self._debug_tracer is not None:
                                self._debug_tracer.record(
                                    kind="tool_exec",
                                    title=f"R{round_idx} · {tname}",
                                    direction=f"ToolExecutor → {tname}",
                                    status="ok" if res.get("ok") is not False else "warning",
                                    summary=summary[:120],
                                    latency_ms=tool_ms,
                                    session_id=sid,
                                    turn_id=tid,
                                    payload={"round": round_idx, "call_id": tc_id, "arguments": parsed_args, "result": res},
                                )
                            if on_tool_event is not None:
                                await on_tool_event(tc_ev)

                            llm_obs = {k: v for k, v in res.items() if k != "_expression"}
                            messages.append({"role": "tool", "tool_call_id": tc_id, "name": tname, "content": json.dumps(llm_obs, ensure_ascii=False, default=str)})
                except Exception as exc:
                    if not allow_offline_fallback:
                        raise
                    return await self._reply_llm_unavailable(
                        sid, clean_user, source=source, turn_id=tid, provider=provider, reason=f"{provider} 调用失败: {exc}",
                        on_text_delta=on_text_delta, on_expression=on_expression, on_harness_step=on_harness_step,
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

                self.record_event(sid, source=source, role="assistant", event_type="message", text=reply_text, turn_id=tid, payload={"action": action, "react_rounds": round_idx, "reasoning": full_reasoning, "llm_meta": llm_meta})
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
                        status="warning" if llm_meta.get("followup_error") else "ok",
                        summary=reply_text[:120],
                        latency_ms=llm_meta["total_latency_ms"],
                        provider=str(llm_meta.get("provider") or provider),
                        model=str(llm_meta.get("model") or configured_model),
                        reasoning=full_reasoning,
                        session_id=sid,
                        turn_id=tid,
                        payload={"user_text": clean_user, "reply": reply_text, "action": action, "react_rounds": round_idx, "harness_steps": harness_steps, "tool_events": tool_events, "llm_meta": llm_meta},
                    )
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
                self._busy_sessions.discard(sid)
                if self._active_cancels.get(sid) is cev:
                    self._active_cancels.pop(sid, None)

    async def run_turn(
        self,
        session_id: str,
        user_text: str,
        *,
        source: str = "text_chat",
        speak: bool = False,
        speech_synthesizer: Any | None = None,
    ) -> dict[str, Any]:
        res = await self.stream_turn(session_id, user_text, source=source, allow_offline_fallback=True)
        if speak and speech_synthesizer and res.get("reply"):
            audio_b64, eng, sr, err = await speech_synthesizer(res["reply"], self._settings_store.get())
            res["audio_wav_base64"] = audio_b64
            res["tts_engine"] = eng
            res["tts_sample_rate"] = sr
            res["tts_error"] = err
        return res
