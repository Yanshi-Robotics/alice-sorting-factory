"""Backend harness runtime & ProactiveHostEngine (with Alice Cyber Sorting Factory opening greeting)."""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict, deque
from typing import Any

from dataclasses import dataclass

from factory_harness import (
    OPENING_GREETINGS,
    LanguagePolicy,
    PromptCompiler,
    PromptTarget,
    WorldSnapshot,
    detect_language_drift,
    resolve_effective_language,
)
from app.core.expression_tags import build_expression_event
from app.infra.settings import SettingsStore


@dataclass(frozen=True)
class DriftRecoveryDirective:
    kind: str = "none"
    instructions: str = ""
    tools: list[dict[str, Any]] | None = None
    retry_cue: str = ""


@dataclass(frozen=True)
class TurnDriftInspection:
    drifted: bool
    target_language: str
    directive: DriftRecoveryDirective

_FACTORY_IDLE_REMARKS_ZH: tuple[tuple[str, str, str], ...] = (
    ("三联监控墙信号稳定，机械臂正在停泊位持位待命——随时把物品放上绿垫叫我开始分拣哦。", "warm_smile", "point_wall"),
    ("VLA 策略随时可以开工，要不要试试先让我用双摄视觉扫一眼工作台？", "curious", "scan_console"),
    ("Station-01 运行顺畅！放几件物品到绿垫上，看看各个分拣仓怎么被我安排得明明白白～", "playful", "nod"),
    ("俯视 TOP 和腕部 WRIST 两路镜头清晰在线，放好待分拣物品后直接喊我就行。", "warm_smile", "scan_console"),
    ("各个分拣位都排好队等着投料啦，需要我先扫一下台面吗？", "playful", "point_wall"),
    ("悄悄说一句，按一下 Esc 就能在 35 毫秒内原地持位急停，做实验完全不用紧张。", "warm_smile", "nod"),
    ("机械臂现在稳稳停在 Rest 包络里，完全不挡俯视镜头，想随时扫描台面都可以。", "curious", "scan_console"),
    ("要不要来一轮多步连贯测试？把几件物品摆上绿垫，看 VLM 大脑自主盘点再逐件归仓。", "playful", "wave"),
    ("双摄 VLM 视觉与 ReAct 编排大脑统一在线，随时可以帮咱们数清楚绿垫和分拣仓里的数量。", "focused_dispatch", "scan_console"),
    ("工位串口心跳一切正常，需要我先帮机械臂做一次回 Rest 确认吗？", "warm_smile", "nod"),
    ("如果你刚好在调整摄像头或补货，不用着急，等你摆好跟我说一声「开始分拣」就好。", "warm_smile", "wave"),
    ("三屏监控可以点击放大细看俯视、腕部和第三视角，想切回去随时按 Esc 就行。", "curious", "point_wall"),
)
_FACTORY_IDLE_REMARKS_EN: tuple[tuple[str, str, str], ...] = (
    ("All three telemetry feeds look crisp—drop any items onto the green mat and tell me to start sorting!", "warm_smile", "point_wall"),
    ("Station-01 is standing by. Want me to scan the sorting bench with dual robot cameras first?", "curious", "scan_console"),
    ("The 30 Hz VLA policy is warm and ready—place target items on the mat anytime to start a run.", "playful", "nod"),
    ("All sorting bins are aligned and waiting for your next batch on the green mat.", "warm_smile", "point_wall"),
    ("TOP and WRIST cameras are crystal clear, and the SO-101 arm is parked cleanly in its Rest envelope.", "focused_dispatch", "scan_console"),
    ("Quick reminder: hitting Esc triggers a sub-35 ms hold-position E-Stop anytime you need instant safety.", "warm_smile", "nod"),
    ("Want to test a full multi-step scan-and-sort loop? Place a few items on the green mat whenever you're ready.", "playful", "wave"),
    ("Our unified VLM orchestrator and vision brain is standing by to count both the green mat and all bins on command.", "curious", "scan_console"),
    ("Click the tri-monitor wall anytime to zoom into TOP, WRIST, or MAIN feeds—press Esc to return.", "warm_smile", "point_wall"),
    ("Serial heartbeat and torque hold look rock solid. Just say 'start sorting' once you've replenished the mat!", "warm_smile", "nod"),
    ("Take your time arranging the bench—I'll hold position quietly until you call me.", "warm_smile", "wave"),
    ("Curious what's currently on the bench? Just ask me to inspect the sorting station!", "curious", "scan_console"),
)


async def broadcast_harness_session_update(
    app_state: Any,
    *,
    reason: str = "settings_updated",
    session_id: str = "default",
) -> None:
    """Broadcast freshly compiled instructions/tools/ASR hints to live voice channels over event_bus."""
    event_bus = getattr(app_state, "event_bus", None)
    harness: FactoryHarnessRuntime | None = getattr(app_state, "harness", None)
    store: SettingsStore | None = getattr(app_state, "settings_store", None)
    robot_worker = getattr(app_state, "robot_worker", None)
    if event_bus is None or harness is None or store is None:
        return
    settings = store.get()
    bundle = harness.compile_prompt(store, robot_worker, target="openai_realtime")
    await event_bus.publish(
        {
            "type": "harness.session_update",
            "reason": reason,
            "session_id": session_id,
            "language": bundle.language,
            "language_policy": settings.language,
            "instructions": bundle.instructions,
            "tools": bundle.tools,
            "asr_language": bundle.asr_language,
            "asr_prompt": bundle.asr_prompt,
            "fingerprint": bundle.fingerprint,
        }
    )


class FactoryHarnessRuntime:
    def __init__(
        self,
        *,
        station_profile: Any | None = None,
        station_bridge: Any | None = None,
        run_recorder: Any | None = None,
        world_state: Any | None = None,
    ) -> None:
        self.station_profile = station_profile
        self.station_bridge = station_bridge
        self.run_recorder = run_recorder
        self.world_state = world_state
        self.compiler = PromptCompiler(profile=station_profile)

    def set_station_bridge(self, bridge: Any | None) -> None:
        self.station_bridge = bridge

    def set_run_recorder(self, recorder: Any | None) -> None:
        self.run_recorder = recorder

    def set_world_state(self, world_state: Any | None) -> None:
        self.world_state = world_state

    def build_snapshot(self, settings_store: SettingsStore, supervisor: Any | None) -> WorldSnapshot:
        settings = settings_store.get()
        from app.core.station_agent_bridge import resolve_vlm_orchestrator_for_settings

        vlm_prov, vlm_model, _ = resolve_vlm_orchestrator_for_settings(settings)
        active_task_snap = self.station_bridge.active_task_snapshot() if self.station_bridge is not None else None
        active_task_label = str(active_task_snap.get("goal") or "")[:80] if active_task_snap else None
        active_run_id = self.run_recorder.current_run_id if self.run_recorder is not None else None
        if supervisor is None:
            return WorldSnapshot(
                robot_backend=settings.robot.backend,
                task_protocol=settings.robot.task_protocol,
                active_agent_task=active_task_label,
                active_run_id=active_run_id,
                orchestrator_vlm_label=f"{vlm_prov}:{vlm_model}",
            )
        active_q = sum(
            1 for i in getattr(supervisor, "queue", ()) if getattr(i, "status", "") in ("queued", "scanning", "sorting", "verifying")
        )
        pose_info = supervisor.get_arm_pose_status() if hasattr(supervisor, "get_arm_pose_status") else {}
        ws_snap = self.world_state.snapshot_dict() if self.world_state is not None else {}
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
            last_motion_outcome=getattr(supervisor, "last_motion_outcome", "none"),
            inventory_age_s=ws_snap.get("inventory_age_s"),
            active_agent_task=active_task_label,
            active_run_id=active_run_id,
            orchestrator_vlm_label=f"{vlm_prov}:{vlm_model}",
            world_version=int(ws_snap.get("world_version") or 0),
            occlusion_state=str(ws_snap.get("occlusion_state") or "clear"),
            workspace_zone=str(ws_snap.get("workspace_zone") or "ZONE_REST"),
            human_intrusion=bool(ws_snap.get("human_intrusion", False)),
            collision_locked=bool(ws_snap.get("collision_locked", False)),
            collision_reason=str(ws_snap.get("collision_reason") or ""),
            recent_events=tuple(ws_snap.get("recent_events") or ()),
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

    def inspect_assistant_turn(
        self,
        settings_store: SettingsStore,
        supervisor: Any | None,
        *,
        text: str,
        target: PromptTarget = "openai_realtime",
    ) -> TurnDriftInspection:
        settings = settings_store.get()
        policy = LanguagePolicy(mode=settings.language, drift_policy=settings.language_drift_policy)
        eff_lang = resolve_effective_language(policy)
        if settings.language == "auto" or not detect_language_drift(text, eff_lang):
            return TurnDriftInspection(drifted=False, target_language=eff_lang, directive=DriftRecoveryDirective())
        bundle = self.compile_prompt(
            settings_store,
            supervisor,
            target=target,
            drift_reinforcement=True,
        )
        retry_cue = (
            "Please repeat your last reply strictly in Simplified Chinese only."
            if eff_lang == "zh-CN"
            else "Please repeat your last reply strictly in English only."
        )
        kind = "cancel_and_retry" if settings.language_drift_policy == "hard" else "reinforce"
        return TurnDriftInspection(
            drifted=True,
            target_language=eff_lang,
            directive=DriftRecoveryDirective(
                kind=kind,
                instructions=bundle.instructions,
                tools=bundle.tools,
                retry_cue=retry_cue,
            ),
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
            worker_st = str(getattr(self._robot_worker, "worker_state", "") or "")
            if not force and worker_st in ("running_sort", "returning_rest", "warming_up"):
                return {"ok": True, "skipped": True, "reason": f"robot_busy:{worker_st}", "session_id": sid}
            pool = _FACTORY_IDLE_REMARKS_EN if lang == "en-US" else _FACTORY_IDLE_REMARKS_ZH
            recent = self._recent.setdefault(sid, deque(maxlen=max(4, len(pool) // 2)))
            start_idx = self._idle_idx.get(sid, 0) % len(pool)
            chosen_idx = start_idx
            for offset in range(len(pool)):
                cand_idx = (start_idx + offset) % len(pool)
                if pool[cand_idx][0] not in recent:
                    chosen_idx = cand_idx
                    break
            self._idle_idx[sid] = (chosen_idx + 1) % len(pool)
            text, emotion, gesture = pool[chosen_idx]
            recent.append(text)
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
