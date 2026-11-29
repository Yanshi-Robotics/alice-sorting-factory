"""Backend harness runtime & ProactiveHostEngine (with Alice Cyber Sorting Factory opening greeting)."""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict, deque
from typing import Any

from factory_harness import (
    OPENING_GREETINGS,
    LanguagePolicy,
    PromptCompiler,
    PromptTarget,
    WorldSnapshot,
    resolve_effective_language,
)
from app.core.expression_tags import build_expression_event
from app.infra.settings import SettingsStore

_FACTORY_IDLE_REMARKS_ZH: tuple[tuple[str, str, str], ...] = (
    ("三联监控墙信号稳定，机械臂正在停泊位持位待命——随时把物品放上绿垫叫我开始分拣哦。", "warm_smile", "point_wall"),
    ("SmolVLA 策略随时可以开工，要不要试试先让我用顶视视觉扫一眼工作台？", "curious", "scan_console"),
    ("Station-01 运行顺畅！放几包零食到绿垫上，看看左中右三个分拣仓怎么被我安排得明明白白～", "playful", "nod"),
)
_FACTORY_IDLE_REMARKS_EN: tuple[tuple[str, str, str], ...] = (
    ("All three telemetry feeds look crisp—drop any items onto the green mat and tell me to start sorting!", "warm_smile", "point_wall"),
    ("Station-01 is standing by. Want me to scan the sorting bench with overhead vision first?", "curious", "scan_console"),
)


class FactoryHarnessRuntime:
    def __init__(self) -> None:
        self.compiler = PromptCompiler()

    def build_snapshot(self, settings_store: SettingsStore, supervisor: Any | None) -> WorldSnapshot:
        settings = settings_store.get()
        if supervisor is None:
            return WorldSnapshot(robot_backend=settings.robot.backend, task_protocol=settings.robot.task_protocol)
        active_q = sum(
            1 for i in getattr(supervisor, "queue", ()) if getattr(i, "status", "") in ("queued", "scanning", "sorting", "verifying")
        )
        pose_info = supervisor.get_arm_pose_status() if hasattr(supervisor, "get_arm_pose_status") else {}
        return WorldSnapshot(
            inventory=supervisor.inventory,
            active_queue_count=active_q,
            robot_backend=settings.robot.backend,
            worker_state=supervisor.worker_state,
            task_protocol=settings.robot.task_protocol,
            estop_latched=supervisor.estop_latched,
            arm_in_rest_envelope=bool(pose_info.get("in_rest_envelope", True)),
            max_rest_delta_deg=float(pose_info.get("max_rest_delta_deg", 0.0)),
            arm_layer=str(pose_info.get("layer", "idle")),
            joints_deg=dict(pose_info.get("joints_deg") or {}),
            vla_capabilities=supervisor.vla_capabilities,
        )

    def compile_prompt(
        self,
        settings_store: SettingsStore,
        supervisor: Any | None,
        *,
        target: PromptTarget,
        drift_reinforcement: bool = False,
    ):
        settings = settings_store.get()
        snap = self.build_snapshot(settings_store, supervisor)
        return self.compiler.compile(
            target=target,
            language_policy=LanguagePolicy(mode=settings.language, drift_policy=settings.language_drift_policy),
            snapshot=snap,
            drift_reinforcement=drift_reinforcement,
        )


class ProactiveHostEngine:
    """Fires Alice's locked Cyber Sorting Factory opening greeting & varied factory idle remarks."""

    def __init__(
        self,
        *,
        settings_store: SettingsStore,
        conversation_hub: Any,
        speech_engine: Any,
        robot_worker: Any,
        event_bus: Any | None = None,
    ) -> None:
        self._settings_store = settings_store
        self._hub = conversation_hub
        self._speech_engine = speech_engine
        self._robot_worker = robot_worker
        self._event_bus = event_bus
        self._greeted_sessions: set[str] = set()
        self._idle_idx: dict[str, int] = {}
        self._recent: OrderedDict[str, deque[str]] = OrderedDict()

    def reset_session(self, session_id: str) -> None:
        sid = (session_id or "default").strip() or "default"
        self._greeted_sessions.discard(sid)
        self._idle_idx.pop(sid, None)
        self._recent.pop(sid, None)

    async def trigger(
        self,
        *,
        session_id: str = "default",
        trigger: str = "greeting",
        idle_count: int = 0,
        speak: bool = True,
        context: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        sid = (session_id or "default").strip() or "default"
        norm = (trigger or "idle").strip().lower()
        settings = self._settings_store.get()
        lang = resolve_effective_language(LanguagePolicy(mode=settings.language))

        is_greeting = norm in ("greeting", "entry", "open", "welcome", "guest_arrive")
        if is_greeting:
            if sid in self._greeted_sessions and not force:
                return {"ok": True, "skipped": True, "reason": "already_greeted", "session_id": sid}
            self._greeted_sessions.add(sid)
            text = OPENING_GREETINGS[lang]
            emotion, gesture, mood = "warm_smile", "wave", "speaking"
            realtime_cue = (
                f"Greet the operator warmly right now using this exact meaning in {lang}: {text}"
            )
        else:
            if not force and settings.proactive_mode == "off":
                return {"ok": True, "skipped": True, "reason": "proactive_mode_off", "session_id": sid}
            if getattr(self._robot_worker, "estop_latched", False):
                return {"ok": True, "skipped": True, "reason": "estop_latched", "session_id": sid}
            pool = _FACTORY_IDLE_REMARKS_EN if lang == "en-US" else _FACTORY_IDLE_REMARKS_ZH
            idx = self._idle_idx.get(sid, 0) % len(pool)
            self._idle_idx[sid] = idx + 1
            text, emotion, gesture = pool[idx]
            mood = "speaking"
            realtime_cue = f"Say a brief warm factory status check-in in {lang}: {text}"

        if self._hub is not None:
            self._hub.record_event(sid, source="proactive", role="assistant", event_type="proactive", text=text)
        if self._event_bus is not None:
            await self._event_bus.publish(build_expression_event(emotion, gesture))

        audio_b64: str | None = None
        sample_rate: int | None = None
        tts_engine: str | None = None
        if speak and settings.interaction_mode != "text" and self._speech_engine is not None:
            has_local = bool(
                getattr(self._speech_engine, "is_kokoro_available", lambda: False)()
                or getattr(self._speech_engine, "is_matcha_available", lambda: False)()
            )
            if has_local:
                try:
                    tts_res = await asyncio.to_thread(
                        self._speech_engine.synthesize,
                        text,
                        engine="kokoro_v1_1",
                        kokoro_sid=settings.kokoro_speaker_id,
                        speed=settings.tts_speed,
                        pitch_semitones=settings.tts_pitch_semitones,
                    )
                    audio_b64 = base64.b64encode(tts_res["wav_bytes"]).decode("ascii")
                    sample_rate = int(tts_res["sample_rate"])
                    tts_engine = str(tts_res["engine"])
                except Exception:
                    pass

        return {
            "ok": True,
            "skipped": False,
            "session_id": sid,
            "trigger": norm,
            "language": lang,
            "text": text,
            "realtime_cue": realtime_cue,
            "emotion": emotion,
            "gesture": gesture,
            "mood": mood,
            "audio_wav_b64": audio_b64,
            "audio_wav_base64": audio_b64,
            "sample_rate": sample_rate,
            "tts_engine": tts_engine,
            "cost_usd": 0.0,
        }
