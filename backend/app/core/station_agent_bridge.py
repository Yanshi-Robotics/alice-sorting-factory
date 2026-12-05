"""StationAgentBridge: Non-blocking bridge from Thin Voice Front-Ends to the SOLE VLM System-2 ReAct Brain.

Restores the canonical embodied architecture (INC-20261130-ALICE-REALTIME-HIJACK-VLM-REACT):
- Voice front-ends (OpenAI Realtime / Gemini Live / auto-sort button) delegate ALL embodied goals here.
- `dispatch_task` returns `<5 ms` (`status="accepted"`) so voice channels stay ultra-responsive while
  `UnifiedConversationHub` runs the full multi-round VLM ReAct loop (`inspect -> pick -> inspect -> ...`).
- Every step and verified final outcome is broadcast via `EventBus` (`station_agent_progress`,
  `station_agent_completed`) and logged with unified IDs into `RunRecorder`.
"""
from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from app.core.debug_tracer import sanitize_for_debug_trace
from app.infra.settings import SettingsStore


def resolve_vlm_orchestrator_for_settings(settings: Any) -> tuple[str, str, str]:
    """Single source of truth resolving the System-2 VLM ReAct orchestrator `(provider, model, reasoning_effort)`."""
    backend = str(getattr(settings.vlm, "backend", "openai") or "openai")
    if backend == "openai":
        return (
            "openai",
            str(settings.vlm.openai_model or "gpt-6.2-astra"),
            str(settings.vlm.reasoning_effort or "low"),
        )
    if backend == "gemini":
        return ("gemini", str(settings.vlm.gemini_model or "gemini-3.8-flash"), "default")
    if backend == "deepseek":
        return ("deepseek", str(settings.vlm.deepseek_model or "deepseek-flash"), "default")
    return ("ollama", str(settings.ollama.vlm_model or "qwen3-vl:4b-instruct"), "off")


@dataclass
class ActiveStationTask:
    task_id: str
    session_id: str
    turn_id: str
    goal: str
    source: str
    started_monotonic: float
    orchestrator_vlm: str
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    async_task: asyncio.Task[Any] | None = None
    last_stage: str = "accepted"
    rounds_completed: int = 0


class StationAgentBridge:
    """Manages background System-2 VLM ReAct tasks delegated from voice/API front-ends."""

    def __init__(
        self,
        *,
        settings_store: SettingsStore,
        conversation_hub: Any,
        robot_worker: Any,
        event_bus: Any | None = None,
        debug_tracer: Any | None = None,
        run_recorder: Any | None = None,
    ) -> None:
        self._settings_store = settings_store
        self._hub = conversation_hub
        self._robot_worker = robot_worker
        self._event_bus = event_bus
        self._debug_tracer = debug_tracer
        self._run_recorder = run_recorder
        self._active: dict[str, ActiveStationTask] = {}

    def set_run_recorder(self, recorder: Any | None) -> None:
        self._run_recorder = recorder

    def is_busy(self, session_id: str | None = None) -> bool:
        if session_id is not None:
            sid = (session_id or "default").strip() or "default"
            cur = self._active.get(sid)
            return bool(cur is not None and cur.async_task is not None and not cur.async_task.done())
        return any(t.async_task is not None and not t.async_task.done() for t in self._active.values())

    def active_task_snapshot(self, session_id: str | None = None) -> dict[str, Any] | None:
        if session_id is not None:
            sid = (session_id or "default").strip() or "default"
            cur = self._active.get(sid)
            if cur is None or cur.async_task is None or cur.async_task.done():
                return None
            return {
                "task_id": cur.task_id,
                "session_id": cur.session_id,
                "turn_id": cur.turn_id,
                "goal": cur.goal,
                "source": cur.source,
                "orchestrator_vlm": cur.orchestrator_vlm,
                "stage": cur.last_stage,
                "elapsed_s": round(time.monotonic() - cur.started_monotonic, 2),
            }
        for sid in list(self._active.keys()):
            snap = self.active_task_snapshot(sid)
            if snap is not None:
                return snap
        return None

    async def _publish(self, event: dict[str, Any]) -> None:
        if self._event_bus is not None:
            await self._event_bus.publish(event)

    @staticmethod
    def _autosort_session_id(sid: str) -> str:
        clean = (sid or "default").strip() or "default"
        return clean if clean.endswith(":autosort") else f"{clean}:autosort"

    async def dispatch_task(
        self,
        *,
        session_id: str,
        goal: str,
        source: str = "voice_front",
        turn_id: str | None = None,
    ) -> dict[str, Any]:
        sid = (session_id or "default").strip() or "default"
        clean_goal = (goal or "").strip()
        if not clean_goal:
            return {"ok": False, "reason": "empty_goal", "message": "未提供具体工位任务目标。"}

        if getattr(self._robot_worker, "estop_latched", False):
            return {
                "ok": False,
                "estop_latched": True,
                "reason": "急停已锁死，请先解除急停后再委派工位任务。",
            }

        # Preempt any in-flight VLM task for this session (<35 ms)
        if self.is_busy(sid):
            await self.cancel_task(sid, reason="preempted_by_new_goal")

        # Dual-lane concurrency guard: if the paired background Auto-Sort lane
        # (`${sid}:autosort`) is active, yield it immediately before dispatching
        # an explicit operator physical task so SO-101 hardware never collides.
        autosort_sid = self._autosort_session_id(sid)
        if autosort_sid != sid:
            is_hub_busy = getattr(self._hub, "is_session_busy", None)
            hub_preempt = getattr(self._hub, "preempt_session", None)
            if self.is_busy(autosort_sid):
                await self.cancel_task(autosort_sid, reason="preempted_by_operator_task")
            elif callable(is_hub_busy) and is_hub_busy(autosort_sid) and callable(hub_preempt):
                await hub_preempt(autosort_sid, reason="preempted_by_operator_task")

        settings = self._settings_store.get()
        vlm_provider, vlm_model, _ = resolve_vlm_orchestrator_for_settings(settings)
        orch_label = f"{vlm_provider}:{vlm_model}"
        task_id = f"task-{uuid.uuid4().hex[:8]}"
        tid = turn_id or self._hub.allocate_turn_id("vlm")
        cancel_ev = asyncio.Event()

        active = ActiveStationTask(
            task_id=task_id,
            session_id=sid,
            turn_id=tid,
            goal=clean_goal,
            source=source,
            started_monotonic=time.monotonic(),
            orchestrator_vlm=orch_label,
            cancel_event=cancel_ev,
        )
        self._active[sid] = active

        run_id = self._run_recorder.current_run_id if self._run_recorder is not None else None
        if self._run_recorder is not None:
            self._run_recorder.record_event(
                category="react",
                event_type="station_task_dispatched",
                turn_id=tid,
                task_id=task_id,
                summary=f"Dispatched to VLM ({orch_label}): {clean_goal[:100]}",
                payload={
                    "session_id": sid,
                    "source": source,
                    "goal": clean_goal,
                    "orchestrator_vlm": orch_label,
                },
            )

        await self._publish(
            {
                "type": "station_agent_progress",
                "run_id": run_id,
                "session_id": sid,
                "task_id": task_id,
                "turn_id": tid,
                "stage": "accepted",
                "tool_name": None,
                "status": "running",
                "orchestrator_vlm": orch_label,
                "goal": clean_goal,
                "summary": f"VLM 编排大脑 ({vlm_model}) 已接管任务：{clean_goal[:60]}",
            }
        )

        async def _runner() -> None:
            try:
                async def _on_tool_call(tc: dict[str, Any]) -> None:
                    if tc.get("silent"):
                        return
                    tname = str(tc.get("name") or "")
                    active.last_stage = f"tool:{tname}"
                    await self._publish(
                        {
                            "type": "station_agent_progress",
                            "run_id": self._run_recorder.current_run_id if self._run_recorder else run_id,
                            "session_id": sid,
                            "task_id": task_id,
                            "turn_id": tid,
                            "stage": "tool_start",
                            "tool_name": tname,
                            "call_id": tc.get("call_id"),
                            "arguments": tc.get("arguments") or {},
                            "status": "running",
                            "orchestrator_vlm": orch_label,
                            "summary": f"VLM 正在执行 {tname}",
                        }
                    )

                async def _on_tool_event(ev: dict[str, Any]) -> None:
                    if ev.get("silent"):
                        return
                    tname = str(ev.get("name") or "")
                    res = ev.get("result") or {}
                    active.rounds_completed = int(ev.get("round") or active.rounds_completed)
                    await self._publish(
                        {
                            "type": "station_agent_progress",
                            "run_id": self._run_recorder.current_run_id if self._run_recorder else run_id,
                            "session_id": sid,
                            "task_id": task_id,
                            "turn_id": tid,
                            "stage": "tool_done",
                            "round": ev.get("round"),
                            "tool_name": tname,
                            "call_id": ev.get("call_id"),
                            "status": "ok" if res.get("ok") is not False else "warning",
                            "orchestrator_vlm": orch_label,
                            "summary": str(res.get("message") or res.get("reason") or res.get("status") or tname)[:120],
                        }
                    )

                async def _on_harness_step(step_obj: dict[str, Any]) -> None:
                    await self._publish(
                        {
                            "type": "station_agent_step",
                            "run_id": self._run_recorder.current_run_id if self._run_recorder else run_id,
                            "session_id": sid,
                            "task_id": task_id,
                            "turn_id": tid,
                            "orchestrator_vlm": orch_label,
                            "step": step_obj,
                            "step_data": step_obj,
                        }
                    )

                result = await self._hub.stream_turn(
                    sid,
                    clean_goal,
                    source=f"{source}_vlm_bridge",
                    turn_id=tid,
                    task_id=task_id,
                    cancel_event=cancel_ev,
                    on_tool_call=_on_tool_call,
                    on_tool_event=_on_tool_event,
                    on_harness_step=_on_harness_step,
                    allow_offline_fallback=True,
                )
                cancelled = bool(cancel_ev.is_set())
                tool_summaries = [
                    {
                        "round": e.get("round"),
                        "name": e.get("name"),
                        "ok": (e.get("result") or {}).get("ok", True),
                        "stop_reason": (e.get("result") or {}).get("stop_reason"),
                        "reason": (e.get("result") or {}).get("reason"),
                        "duration_ms": e.get("duration_ms"),
                    }
                    for e in (result.get("tool_events") or [])
                    if not e.get("silent")
                ]
                inv_dict = (
                    self._robot_worker.inventory.to_dict()
                    if hasattr(self._robot_worker, "inventory") and self._robot_worker.inventory is not None
                    else {}
                )
                elapsed_ms = round((time.monotonic() - active.started_monotonic) * 1000.0, 1)
                completed_ev = {
                    "type": "station_agent_completed",
                    "run_id": self._run_recorder.current_run_id if self._run_recorder else run_id,
                    "session_id": sid,
                    "task_id": task_id,
                    "turn_id": tid,
                    "ok": bool(result.get("ok", True)) and not cancelled,
                    "cancelled": cancelled,
                    "goal": clean_goal,
                    "reply": str(result.get("reply") or ""),
                    "action": str(result.get("action") or "none"),
                    "react_rounds": int(result.get("react_rounds") or 0),
                    "orchestrator_vlm": orch_label,
                    "elapsed_ms": elapsed_ms,
                    "tool_events_summary": tool_summaries,
                    "inventory": inv_dict,
                    "llm_meta": result.get("llm_meta") or {},
                }
                if self._run_recorder is not None:
                    self._run_recorder.record_event(
                        category="react",
                        event_type="station_task_completed",
                        turn_id=tid,
                        task_id=task_id,
                        summary=f"VLM task finished ({completed_ev['react_rounds']}R, ok={completed_ev['ok']}): {completed_ev['reply'][:100]}",
                        payload=completed_ev,
                    )
                await self._publish(completed_ev)
            except asyncio.CancelledError:
                cancelled_ev = {
                    "type": "station_agent_completed",
                    "run_id": self._run_recorder.current_run_id if self._run_recorder else run_id,
                    "session_id": sid,
                    "task_id": task_id,
                    "turn_id": tid,
                    "ok": False,
                    "cancelled": True,
                    "goal": clean_goal,
                    "reply": "当前后台分拣与视觉任务已取消，机械臂保持安全持位。",
                    "action": "cancelled",
                    "react_rounds": active.rounds_completed,
                    "orchestrator_vlm": orch_label,
                    "elapsed_ms": round((time.monotonic() - active.started_monotonic) * 1000.0, 1),
                    "tool_events_summary": [],
                    "inventory": (
                        self._robot_worker.inventory.to_dict()
                        if hasattr(self._robot_worker, "inventory") and self._robot_worker.inventory is not None
                        else {}
                    ),
                }
                if self._run_recorder is not None:
                    self._run_recorder.record_event(
                        category="react",
                        event_type="station_task_cancelled",
                        turn_id=tid,
                        task_id=task_id,
                        summary="VLM task cancelled",
                        payload=cancelled_ev,
                    )
                await self._publish(cancelled_ev)
            except Exception as exc:
                err_txt = str(sanitize_for_debug_trace(str(exc)))
                failed_ev = {
                    "type": "station_agent_completed",
                    "run_id": self._run_recorder.current_run_id if self._run_recorder else run_id,
                    "session_id": sid,
                    "task_id": task_id,
                    "turn_id": tid,
                    "ok": False,
                    "cancelled": False,
                    "goal": clean_goal,
                    "reply": f"后台 VLM 编排任务执行异常：{err_txt}",
                    "error": err_txt,
                    "action": "error",
                    "react_rounds": active.rounds_completed,
                    "orchestrator_vlm": orch_label,
                    "elapsed_ms": round((time.monotonic() - active.started_monotonic) * 1000.0, 1),
                    "tool_events_summary": [],
                    "inventory": (
                        self._robot_worker.inventory.to_dict()
                        if hasattr(self._robot_worker, "inventory") and self._robot_worker.inventory is not None
                        else {}
                    ),
                }
                if self._run_recorder is not None:
                    self._run_recorder.record_event(
                        category="react",
                        event_type="station_task_error",
                        turn_id=tid,
                        task_id=task_id,
                        summary=f"VLM task failed: {err_txt[:100]}",
                        payload=failed_ev,
                    )
                await self._publish(failed_ev)
            finally:
                if self._active.get(sid) is active:
                    self._active.pop(sid, None)

        active.async_task = asyncio.create_task(_runner(), name=f"station-vlm-{task_id}")
        return {
            "ok": True,
            "status": "accepted",
            "task_id": task_id,
            "turn_id": tid,
            "run_id": run_id,
            "orchestrator_vlm": orch_label,
            "message": (
                f"已交由后端统一 VLM 编排大脑（{vlm_model}）接管处理。"
                "请立刻用一句简短自然的话告诉操作员已开始处理，严禁猜测或编造桌面内容，等待系统推送核验结果后再汇报。"
            ),
        }

    async def cancel_task(self, session_id: str, *, reason: str = "operator_cancel") -> dict[str, Any]:
        sid = (session_id or "default").strip() or "default"
        active = self._active.get(sid)
        was_running = bool(active is not None and active.async_task is not None and not active.async_task.done())
        if active is not None:
            active.cancel_event.set()
        preempt_res = await self._hub.preempt_session(sid, reason=reason)
        if active is not None and active.async_task is not None and not active.async_task.done():
            active.async_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(active.async_task), timeout=1.0)

        # Also preempt paired background Auto-Sort lane (`${sid}:autosort`) when operator cancels
        autosort_preempted = False
        autosort_sid = self._autosort_session_id(sid)
        if autosort_sid != sid:
            auto_active = self._active.get(autosort_sid)
            is_hub_busy = getattr(self._hub, "is_session_busy", None)
            hub_preempt = getattr(self._hub, "preempt_session", None)
            auto_busy = bool(
                (auto_active is not None and auto_active.async_task is not None and not auto_active.async_task.done())
                or (callable(is_hub_busy) and is_hub_busy(autosort_sid))
            )
            if auto_active is not None:
                auto_active.cancel_event.set()
            if auto_busy:
                autosort_preempted = True
                if callable(hub_preempt):
                    await hub_preempt(autosort_sid, reason=reason)
                if auto_active is not None and auto_active.async_task is not None and not auto_active.async_task.done():
                    auto_active.async_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await asyncio.wait_for(asyncio.shield(auto_active.async_task), timeout=1.0)

        return {
            "ok": True,
            "cancelled": was_running or autosort_preempted,
            "autosort_preempted": autosort_preempted,
            "session_id": sid,
            "reason": reason,
            **preempt_res,
        }

    def get_status(self, session_id: str) -> dict[str, Any]:
        sid = (session_id or "default").strip() or "default"
        settings = self._settings_store.get()
        vlm_provider, vlm_model, _ = resolve_vlm_orchestrator_for_settings(settings)
        pose = (
            self._robot_worker.get_arm_pose_status()
            if hasattr(self._robot_worker, "get_arm_pose_status")
            else {}
        )
        inv = (
            self._robot_worker.inventory.to_dict()
            if hasattr(self._robot_worker, "inventory") and self._robot_worker.inventory is not None
            else {}
        )
        active = self.active_task_snapshot(sid)
        return {
            "ok": True,
            "session_id": sid,
            "worker_state": getattr(self._robot_worker, "worker_state", "disconnected"),
            "estop_latched": bool(getattr(self._robot_worker, "estop_latched", False)),
            "arm_in_rest_envelope": bool(pose.get("in_rest_envelope", True)),
            "max_rest_delta_deg": pose.get("max_rest_delta_deg", 0.0),
            "orchestrator_vlm": f"{vlm_provider}:{vlm_model}",
            "active_vlm_task": active,
            "cached_inventory": inv,
            "cached_inventory_warning": (
                "缓存库存当前为 stale/未扫描，不可当作实时台面事实；如需查看台面请调用 dispatch_station_task。"
                if inv.get("verification_state") != "verified"
                else "缓存库存为上次双摄 VLM 实测结果；如有物品变动请调用 dispatch_station_task 重新扫描。"
            ),
        }

    async def aclose(self) -> None:
        for sid in list(self._active.keys()):
            with contextlib.suppress(Exception):
                await self.cancel_task(sid, reason="gateway_shutdown")
