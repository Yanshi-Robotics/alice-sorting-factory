"""Comprehensive v2.0.1 regression & integration tests for:
- Default stateless-log Markovian memory (`memory_mode="stateless_logs"`) + anti-echo verification
- On-demand `query_run_logs` tool + INC-1130 voice firewall isolation
- 256K `num_ctx` ceiling + policy-aware VRAM guard (`smolvla` / `pi05` / `groot`)
- Ollama streaming token usage capture + shared effective `num_ctx` across ReAct & VLM
- OpenAI Responses API `function_call_arguments.done` & `response.completed.response.output` fallback
- Silent-tool-only round continuation (`set_avatar_expression` does not terminate ReAct early)
- `ToolExecutor` unknown tool `valid_tools` recovery + `RunRecorder` audit event
- `SkillSupervisor` 2-frame consecutive confirmation for `WRONG_SKU_GRASPED` (`KI-20261205-03`)
- Context & Memory HTTP APIs (`/api/conversation/{sid}/context`, `/api/conversation/{sid}/compact`)
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from fastapi.testclient import TestClient

from app.core.conversation_hub import UnifiedConversationHub
from app.core.event_bus import EventBus
from app.core.harness_runtime import FactoryHarnessRuntime
from app.core.run_recorder import RunRecorder
from app.core.skill_supervisor import SkillSupervisor
from app.core.station_agent_bridge import StationAgentBridge
from app.core.tool_executor import ToolExecutionContext, ToolExecutor
from app.core.world_state import WorldStateEngine
from app.domains.factory.domain import register_factory_tools
from app.infra.settings import (
    AppRuntimeSettings,
    OllamaNativeConfig,
    SettingsStore,
    effective_ollama_num_ctx,
)
from app.main import create_app
from app.providers.llm.base import StreamDelta
from app.providers.llm.openai_compat import OpenAICompatLLMProvider
from app.providers.vision.adaptive_supervisor import AdaptiveVisualRateController, SupervisionTickResult
from factory_harness import StationInventorySnapshot, VlaCapabilities


class _RecordingLLMProvider:
    """Deterministic stub LLM that records every message list sent by UnifiedConversationHub."""

    def __init__(self, scripted_rounds: list[list[StreamDelta]]) -> None:
        self._script = list(scripted_rounds)
        self.calls: list[dict[str, Any]] = []

    def supports_streaming(self) -> bool:
        return True

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        settings: AppRuntimeSettings,
        *,
        provider: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        parallel_tool_calls: bool | None = None,
        json_schema: dict[str, Any] | None = None,
        json_system_prompt: str | None = None,
        temperature: float = 0.75,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamDelta]:
        self.calls.append({"messages": json.loads(json.dumps(messages)), "tools": list(tools or [])})
        events = self._script.pop(0) if self._script else [
            StreamDelta(kind="text", text="ok"),
            StreamDelta(kind="done", meta={"provider": "ollama_native", "model": settings.ollama.chat_model}),
        ]
        for ev in events:
            yield ev


class _MinimalRobotWorker:
    def __init__(self, world_state: WorldStateEngine) -> None:
        self.worker_state = "ready_holding"
        self.estop_latched = False
        self.last_pick_failed_out_of_rest = False
        self.inventory = StationInventorySnapshot(guoren=1, nangua=0, mahua=0, verification_state="verified")
        self.vla_capabilities = VlaCapabilities()
        self._ws = world_state
        self.retract_calls: list[tuple[str, str]] = []
        self.pause_calls: list[str] = []
        self.abort_calls: list[str] = []
        self.pick_cancelled = asyncio.Event()
        self.pre_hold_stall = 16.0
        self.hold_loads: dict[str, dict[str, float]] = {"gripper.pos": {"load": 310.0, "current": 190.0}}

    def get_arm_pose_status(self) -> dict[str, Any]:
        return {"in_rest_envelope": True, "max_rest_delta_deg": 0.6, "worker_state": self.worker_state}

    def snapshot_dict(self) -> dict[str, Any]:
        return {
            "worker_state": self.worker_state,
            "estop_latched": self.estop_latched,
            "inventory": self.inventory.to_dict(),
            "arm_pose": {"in_rest_envelope": True, "max_rest_delta_deg": 0.6},
        }

    async def set_avatar_mood(self, _mood: str) -> None:
        return None

    async def set_inventory(self, inv: StationInventorySnapshot) -> None:
        self.inventory = inv

    async def pause_arm_hold(self, reason: str = "pause") -> dict[str, Any]:
        self.pause_calls.append(reason)
        self.pick_cancelled.set()
        return {
            "ok": True,
            "reason": reason,
            "pre_hold_gripper_stall_deg": self.pre_hold_stall,
            "hold_joint_loads": self.hold_loads,
        }

    async def abort_active_vla_task(self, reason: str = "abort") -> dict[str, Any]:
        self.abort_calls.append(reason)
        self.pick_cancelled.set()
        return {"ok": True, "aborted": True, "reason": reason}

    async def trigger_return_to_rest(self, reason: str = "retract", *, release_mode: str = "auto") -> dict[str, Any]:
        self.retract_calls.append((reason, release_mode))
        return {"ok": True, "reached_rest": True, "release_mode_executed": release_mode}

    async def execute_single_vla_pick(
        self,
        sku_id: str,
        *,
        max_duration_s: float | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        try:
            await asyncio.wait_for(self.pick_cancelled.wait(), timeout=0.35)
            return {
                "ok": False,
                "sku_id": sku_id,
                "stop_reason": "cancelled",
                "in_rest_envelope": False,
                "pre_hold_gripper_stall_deg": self.pre_hold_stall,
                "hold_joint_loads": self.hold_loads,
            }
        except asyncio.TimeoutError:
            return {"ok": True, "sku_id": sku_id, "stop_reason": "early_stop_rest", "in_rest_envelope": True}


def test_num_ctx_256k_ceiling_and_policy_aware_vram_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_default = OllamaNativeConfig()
    assert cfg_default.num_ctx == 8192
    assert cfg_default.auto_clamp_num_ctx is True

    cfg_256k = OllamaNativeConfig(num_ctx=262144)
    assert cfg_256k.num_ctx == 262144

    with pytest.raises(Exception):
        OllamaNativeConfig(num_ctx=1024)
    with pytest.raises(Exception):
        OllamaNativeConfig(num_ctx=300000)

    # Simulate 16 GB RTX 5070 Ti GPU
    monkeypatch.setattr("app.infra.settings._probe_cached_gpu_total_vram_gb", lambda: (11.0, 16.0))

    s_smol = AppRuntimeSettings()
    s_smol.ollama.num_ctx = 262144
    s_smol.robot.policy_family = "smolvla"
    eff, clamped, reason = effective_ollama_num_ctx(s_smol)
    assert eff == 32768
    assert clamped is True
    assert "smolvla" in reason

    s_pi05 = AppRuntimeSettings()
    s_pi05.ollama.num_ctx = 16384
    s_pi05.robot.policy_family = "pi05"
    s_pi05.vram_guardrail.enforce_ollama_cpu_with_pi05 = False
    eff_pi, clamped_pi, reason_pi = effective_ollama_num_ctx(s_pi05)
    assert eff_pi == 8192
    assert clamped_pi is True
    assert "pi05" in reason_pi

    s_groot = AppRuntimeSettings()
    s_groot.ollama.num_ctx = 16384
    s_groot.robot.policy_family = "groot"
    s_groot.vram_guardrail.enforce_ollama_cpu_with_pi05 = False
    eff_gr, clamped_gr, reason_gr = effective_ollama_num_ctx(s_groot)
    assert eff_gr == 8192
    assert clamped_gr is True
    assert "groot" in reason_gr

    # When enforce_ollama_cpu_with_pi05=True, Ollama offloads to CPU (num_gpu=0), so VRAM clamp does not trigger
    s_pi05_cpu = AppRuntimeSettings()
    s_pi05_cpu.ollama.num_ctx = 16384
    s_pi05_cpu.robot.policy_family = "pi05"
    s_pi05_cpu.vram_guardrail.enforce_ollama_cpu_with_pi05 = True
    eff_cpu, clamped_cpu, _ = effective_ollama_num_ctx(s_pi05_cpu)
    assert eff_cpu == 16384
    assert clamped_cpu is False

    # Opt-out bypasses clamp
    s_pi05.ollama.auto_clamp_num_ctx = False
    eff_off, clamped_off, _ = effective_ollama_num_ctx(s_pi05)
    assert eff_off == 16384
    assert clamped_off is False

    # Remote LAN Ollama is never clamped by local GPU VRAM
    s_lan = AppRuntimeSettings()
    s_lan.ollama.base_url = "http://192.168.1.99:11434"
    s_lan.ollama.num_ctx = 131072
    eff_lan, clamped_lan, _ = effective_ollama_num_ctx(s_lan)
    assert eff_lan == 131072
    assert clamped_lan is False

    # 48 GB server GPU supports 65536 even with pi05 without clamping
    monkeypatch.setattr("app.infra.settings._probe_cached_gpu_total_vram_gb", lambda: (40.0, 48.0))
    s_48g = AppRuntimeSettings()
    s_48g.ollama.num_ctx = 65536
    s_48g.robot.policy_family = "pi05"
    eff_48, clamped_48, _ = effective_ollama_num_ctx(s_48g)
    assert eff_48 == 65536
    assert clamped_48 is False


@pytest.mark.asyncio
async def test_stateless_logs_default_prevents_poisoned_echo_and_keeps_static_prefix(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    store.update({"ai_provider": "ollama", "ollama": {"chat_model": "alice-sys2-qwen3vl-4b-instruct:v1"}})
    assert store.get().system2.memory_mode == "stateless_logs"

    bus = EventBus()
    ws = WorldStateEngine(event_bus=bus)
    worker = _MinimalRobotWorker(ws)
    executor = ToolExecutor()
    recorder = RunRecorder(store, runs_root=tmp_path / "runs")
    register_factory_tools(
        executor,
        {"robot_worker": worker, "vlm_service": None, "world_state": ws, "run_recorder": recorder},
    )

    poisoned_reply = '检测到误识别工具名“scanning”，已按安全铁律拒绝执行。'
    script = [
        [
            StreamDelta(kind="text", text=poisoned_reply),
            StreamDelta(kind="done", meta={"provider": "ollama_native", "model": "alice-sys2-qwen3vl-4b-instruct:v1", "usage": {"input_tokens": 1100, "output_tokens": 30}}),
        ],
        [
            StreamDelta(kind="text", text="绿垫有 1 包果仁酥，立即分拣。"),
            StreamDelta(kind="done", meta={"provider": "ollama_native", "model": "alice-sys2-qwen3vl-4b-instruct:v1", "usage": {"input_tokens": 1120, "output_tokens": 20}}),
        ],
        [
            StreamDelta(kind="text", text="绿垫已清空。"),
            StreamDelta(kind="done", meta={"provider": "ollama_native", "model": "alice-sys2-qwen3vl-4b-instruct:v1", "usage": {"input_tokens": 1110, "output_tokens": 12}}),
        ],
    ]
    llm = _RecordingLLMProvider(script)
    hub = UnifiedConversationHub(
        settings_store=store,
        harness=FactoryHarnessRuntime(),
        tool_executor=executor,
        robot_worker=worker,
        world_state=ws,
        llm_provider=llm,
        run_recorder=recorder,
    )

    patrol = "自动分拣巡检：请先用双摄（TOP+WRIST）盘点绿垫上的可分拣零食"
    for _ in range(3):
        await hub.run_turn("s-patrol", patrol, source="text_chat")

    assert len(llm.calls) == 3
    # Every single turn in stateless_logs sends ONLY [system, user] — ZERO cross-turn history!
    for call in llm.calls:
        msgs = call["messages"]
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        assert poisoned_reply not in msgs[1]["content"]
        # Tail-injected live WorldState + compact rule reminder present in every observation!
        assert "【当前工位实态】" in msgs[1]["content"]
        assert "【每步规则复核】" in msgs[1]["content"]

    # Static system prompt prefix is byte-identical across all 3 turns -> 100% KV cache hit!
    assert llm.calls[0]["messages"][0]["content"] == llm.calls[1]["messages"][0]["content"]
    assert llm.calls[1]["messages"][0]["content"] == llm.calls[2]["messages"][0]["content"]

    # UI hydration still retains the conversation timeline for display (3 user + 3 assistant = 6 messages).
    assert hub.turn_count("s-patrol") == 6
    assert len(hub.get_hydration_messages("s-patrol")) == 6


@pytest.mark.asyncio
async def test_silent_tool_only_round_continues_instead_of_generic_reply(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    store.update({"ai_provider": "ollama"})
    bus = EventBus()
    ws = WorldStateEngine(event_bus=bus)
    worker = _MinimalRobotWorker(ws)
    executor = ToolExecutor()
    register_factory_tools(executor, {"robot_worker": worker, "vlm_service": None, "world_state": ws})

    # Round 1 emits ONLY silent `set_avatar_expression` and empty text; Round 2 replies naturally.
    script = [
        [
            StreamDelta(
                kind="tool_call",
                tool_call={
                    "id": "c-expr",
                    "name": "set_avatar_expression",
                    "arguments": {"emotion": "focused_serving", "gesture": "dispatch"},
                },
            ),
            StreamDelta(kind="done", meta={"provider": "ollama_native", "model": "alice-sys2-qwen3vl-4b-instruct:v1"}),
        ],
        [
            StreamDelta(kind="text", text="好的，机械臂已在 Rest 待命，随时可以开始分拣。"),
            StreamDelta(kind="done", meta={"provider": "ollama_native", "model": "alice-sys2-qwen3vl-4b-instruct:v1"}),
        ],
    ]
    llm = _RecordingLLMProvider(script)
    hub = UnifiedConversationHub(
        settings_store=store,
        harness=FactoryHarnessRuntime(),
        tool_executor=executor,
        robot_worker=worker,
        world_state=ws,
        llm_provider=llm,
    )

    out = await hub.run_turn("s-silent", "机械臂状态怎么样？")
    assert len(llm.calls) == 2
    assert "收到，已处理" not in out["reply"]
    assert "待命" in out["reply"]


@pytest.mark.asyncio
async def test_query_run_logs_tool_and_unknown_tool_valid_list_and_inc1130(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    recorder = RunRecorder(store, runs_root=tmp_path / "runs")
    recorder.start_run(trigger="test_v201", start_video=False)
    recorder.record_react_turn(
        session_id="s-log",
        turn_id="t-1",
        source="text_chat",
        user_text="抓南瓜仁酥放中盒",
        reply_text="已把南瓜仁酥放入 2 号中仓。",
        reasoning="",
        action="execute_vla_pick_and_place",
        react_rounds=2,
        prompt_fingerprint="fp-test",
        harness_steps=[],
        tool_events=[{"name": "execute_vla_pick_and_place", "ok": True}],
        llm_meta={"provider": "ollama_native", "model": "alice-sys2-qwen3vl-4b-instruct:v1"},
    )
    recorder.record_robot_rollout(
        {
            "sku_id": "nangua",
            "target_bin": "middle",
            "ok": True,
            "stop_reason": "early_stop_rest",
            "duration_s": 11.2,
        }
    )
    recorder.record_vlm_inspection(
        inspection_id="insp-1",
        provider="ollama",
        model="alice-sys2-qwen3vl-4b-instruct:v1",
        prompt_fingerprint="fp-vlm",
        camera_views=["top", "wrist"],
        latency_ms=780.0,
        ok=True,
        inventory={"guoren": 0, "nangua": 0, "mahua": 1, "verification_state": "verified"},
    )

    ws = WorldStateEngine()
    worker = _MinimalRobotWorker(ws)
    executor = ToolExecutor(run_recorder=recorder)
    register_factory_tools(executor, {"robot_worker": worker, "vlm_service": None, "world_state": ws, "run_recorder": recorder})

    react_ctx = ToolExecutionContext(session_id="s-log", source="text_chat", allowed_scope="react")
    res_turns = await executor.execute("query_run_logs", {"scope": "recent_turns", "limit": 5}, react_ctx)
    assert res_turns["ok"] is True
    assert res_turns["count"] >= 1
    assert any("南瓜仁酥" in str(e) for e in res_turns["entries"])

    res_rollouts = await executor.execute("query_run_logs", {"scope": "rollouts", "keyword": "nangua"}, react_ctx)
    assert res_rollouts["ok"] is True
    assert res_rollouts["count"] == 1
    assert res_rollouts["entries"][0]["sku_id"] == "nangua"

    # INC-1130 firewall: voice_front CANNOT invoke query_run_logs!
    voice_ctx = ToolExecutionContext(session_id="s-log", source="openai_realtime", allowed_scope="voice_front")
    res_blocked = await executor.execute("query_run_logs", {"scope": "recent_turns"}, voice_ctx)
    assert res_blocked["ok"] is False
    assert res_blocked.get("reason") == "tool_scope_forbidden"
    assert "forbidden" in str(res_blocked.get("error", "")).lower()

    # Unknown tool returns explicit valid_tools list & logs guard/unknown_tool event!
    res_unk = await executor.execute("scanning", {}, react_ctx)
    assert res_unk["ok"] is False
    assert res_unk["reason"] == "unknown_tool"
    assert "inspect_sorting_station" in res_unk["valid_tools"]
    assert "query_run_logs" in res_unk["valid_tools"]
    assert "valid tools" in res_unk["error"]

    res_events = await executor.execute("query_run_logs", {"scope": "events", "keyword": "scanning"}, react_ctx)
    assert res_events["ok"] is True
    assert res_events["count"] >= 1


@pytest.mark.asyncio
async def test_ollama_stream_usage_and_openai_responses_done_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeStreamResp:
        def __init__(self, lines: list[str], status_code: int = 200) -> None:
            self._lines = lines
            self.status_code = status_code

        async def __aenter__(self) -> "_FakeStreamResp":
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def aiter_lines(self) -> AsyncIterator[str]:
            for line in self._lines:
                yield line

        async def aread(self) -> bytes:
            return b""

    class _FakeHttpClient:
        def __init__(self, lines: list[str]) -> None:
            self._lines = lines
            self.last_json: dict[str, Any] = {}

        async def __aenter__(self) -> "_FakeHttpClient":
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        def stream(self, _method: str, _url: str, **kwargs: Any) -> _FakeStreamResp:
            self.last_json = kwargs.get("json", {})
            return _FakeStreamResp(self._lines)

    # 1. Verify Ollama native streaming extracts prompt_eval_count & eval_count and applies effective num_ctx
    ollama_ndjson = [
        json.dumps({"message": {"role": "assistant", "content": "你好"}, "done": False}),
        json.dumps(
            {
                "message": {"role": "assistant", "content": "！"},
                "done": True,
                "prompt_eval_count": 2150,
                "eval_count": 18,
            }
        ),
    ]
    fake_ollama_http = _FakeHttpClient(ollama_ndjson)
    prov_ollama = OpenAICompatLLMProvider(client_factory=lambda *args, **kwargs: fake_ollama_http)
    s = AppRuntimeSettings()
    s.ai_provider = "ollama"
    s.ollama.chat_model = "alice-sys2-qwen3vl-4b-instruct:v1"
    s.ollama.num_ctx = 8192
    deltas_ollama = [
        ev
        async for ev in prov_ollama.stream_chat(
            [{"role": "user", "content": "hi"}],
            s,
            provider="ollama",
        )
    ]
    done_evs = [ev for ev in deltas_ollama if ev.kind == "done"]
    assert len(done_evs) == 1
    assert done_evs[0].meta["usage"]["input_tokens"] == 2150
    assert done_evs[0].meta["usage"]["output_tokens"] == 18
    assert fake_ollama_http.last_json["options"]["num_ctx"] == 8192

    # 2. Verify OpenAI Responses API emits tool_call from function_call_arguments.done + completed output fallback
    responses_sse = [
        'data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"call_1","name":"inspect_sorting_station"}}',
        'data: {"type":"response.function_call_arguments.done","output_index":0,"call_id":"call_1","name":"inspect_sorting_station","arguments":"{\\"reason\\":\\"verify\\"}"}',
        'data: {"type":"response.completed","response":{"output":[{"type":"function_call","call_id":"call_1","name":"inspect_sorting_station","arguments":"{\\"reason\\":\\"verify\\"}"},{"type":"message","content":[{"type":"output_text","text":"正在盘点。"}]}],"usage":{"input_tokens":500,"output_tokens":20}}}',
        "data: [DONE]",
    ]
    monkeypatch.setattr("app.providers.llm.openai_compat.load_key_in_memory", lambda _p: "sk-test-dummy")
    monkeypatch.setattr("app.providers.llm.openai_compat.resolve_proxy_candidates", lambda *_a, **_kw: [None])
    fake_oai_http = _FakeHttpClient(responses_sse)
    prov_oai = OpenAICompatLLMProvider(client_factory=lambda *args, **kwargs: fake_oai_http)
    s_oai = AppRuntimeSettings()
    s_oai.ai_provider = "openai"
    s_oai.openai_chat_model = "gpt-5.4"
    oai_deltas = [
        ev
        async for ev in prov_oai.stream_chat(
            [{"role": "user", "content": "盘点"}],
            s_oai,
            provider="openai",
            model="gpt-5.4",
        )
    ]
    tc_events = [ev for ev in oai_deltas if ev.kind == "tool_call"]
    assert len(tc_events) == 1  # Deduplicated across done + completed fallback!
    assert tc_events[0].tool_call["name"] == "inspect_sorting_station"
    assert json.loads(tc_events[0].tool_call["arguments"]) == {"reason": "verify"}
    text_events = [ev for ev in oai_deltas if ev.kind == "text"]
    assert "".join(ev.text for ev in text_events) == "正在盘点。"


@pytest.mark.asyncio
async def test_wrong_sku_two_frame_confirmation_debounce_ki20261205_03(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    bus = EventBus()
    ws = WorldStateEngine(event_bus=bus)
    worker = _MinimalRobotWorker(ws)
    ws.update_kinematics(
        {
            "shoulder_pan.pos": -8.0,
            "shoulder_lift.pos": 25.0,
            "elbow_flex.pos": -30.0,
            "wrist_flex.pos": 35.0,
            "wrist_roll.pos": 0.0,
            "gripper.pos": 24.0,
        },
        in_rest=False,
        worker_state="running_sort",
    )

    sup = SkillSupervisor(
        robot_worker=worker,
        world_state=ws,
        settings_store=store,
        adaptive_supervisor=AdaptiveVisualRateController(active_hz=20.0),
        event_bus=bus,
        monitor_hz=40.0,
    )

    # 1. Under `balanced`, a SINGLE transient WRONG_SKU_GRASPED flicker followed by `ok` MUST NOT abort pick!
    call_idx = 0

    def _mk_tick(
        tick_id: str,
        status: str,
        anomaly_class: str,
        *,
        gripper_loaded: bool = True,
        gripped_sku: str | None = "nangua",
        summary: str = "",
    ) -> SupervisionTickResult:
        return SupervisionTickResult(
            tick_id=tick_id,
            provider="ollama",
            model="qwen3-vl:4b",
            tier="supervise",
            configured_hz=20.0,
            measured_rolling_hz=18.0,
            instant_hz=20.0,
            latency_ms=40.0,
            status=status,  # type: ignore[arg-type]
            anomaly_class=anomaly_class,  # type: ignore[arg-type]
            gripper_loaded=gripper_loaded,
            gripped_sku=gripped_sku,
            world_version=ws.world_version,
            summary=summary,
        )

    async def _single_flicker_vlm(_ctx: dict[str, Any]) -> SupervisionTickResult:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return _mk_tick(
                "tk-flicker",
                "anomaly",
                "WRONG_SKU_GRASPED",
                gripper_loaded=True,
                gripped_sku="guoren",
                summary="single frame glare flicker",
            )
        return _mk_tick(f"tk-ok-{call_idx}", "ok", "none", gripper_loaded=True, gripped_sku="nangua")

    res_ok = await sup.execute_supervised_pick(
        sku_id="nangua",
        target_bin="middle",
        visual_supervise_fn=_single_flicker_vlm,
        auto_safe_release_on_anomaly=True,
    )
    assert res_ok["ok"] is True
    assert worker.retract_calls == []

    # 2. Under `balanced`, HAND_INTRUSION STILL preempts immediately on frame 1 (zero delay on human safety!).
    worker.pick_cancelled.clear()
    sup._adaptive._last_tick_mono = None
    hand_calls = 0

    async def _hand_vlm(_ctx: dict[str, Any]) -> SupervisionTickResult:
        nonlocal hand_calls
        hand_calls += 1
        return _mk_tick(
            "tk-hand-1",
            "anomaly",
            "HAND_INTRUSION",
            gripper_loaded=False,
            gripped_sku=None,
            summary="hand detected on frame 1",
        )

    res_hand = await sup.execute_supervised_pick(
        sku_id="nangua",
        target_bin="middle",
        visual_supervise_fn=_hand_vlm,
        auto_safe_release_on_anomaly=True,
    )
    assert res_hand["ok"] is False
    assert res_hand["anomaly_class"] == "HAND_INTRUSION"
    assert hand_calls == 1

    # 3. Under `strict`, WRONG_SKU_GRASPED preempts on frame 1 (`wrong_sku_confirm_frames == 1`).
    store.update({"system2": {"safety_level": "strict"}})
    worker.pick_cancelled.clear()
    sup._adaptive._last_tick_mono = None
    strict_calls = 0

    async def _strict_wrong_vlm(_ctx: dict[str, Any]) -> SupervisionTickResult:
        nonlocal strict_calls
        strict_calls += 1
        return _mk_tick(
            "tk-strict-1",
            "anomaly",
            "WRONG_SKU_GRASPED",
            gripper_loaded=True,
            gripped_sku="guoren",
        )

    res_strict = await sup.execute_supervised_pick(
        sku_id="nangua",
        target_bin="middle",
        visual_supervise_fn=_strict_wrong_vlm,
        auto_safe_release_on_anomaly=True,
    )
    assert res_strict["ok"] is False
    assert res_strict["anomaly_class"] == "WRONG_SKU_GRASPED"
    assert strict_calls == 1


def test_context_and_compact_http_endpoints(tmp_path: Path) -> None:
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    with TestClient(app) as tc:
        # 1. Default stateless_logs inspection via GET /api/conversation/{sid}/context
        r = tc.get("/api/conversation/s-ctx/context")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["memory_mode"] == "stateless_logs"
        assert body["context_budget"]["breakdown"]["system_tokens"] > 0
        assert body["context_budget"]["breakdown"]["tools_tokens"] > 0
        assert body["context_budget"]["breakdown"]["memory_tokens"] == 0
        assert body["memory_preview"]["active_history_messages"] == 0
        assert "archive_logs" in body
        assert body["live_state_preview"]

        # 2. Switch to full_with_auto_compact, seed history, and manually trigger POST /compact
        r_upd = tc.put("/api/settings", json={"system2": {"memory_mode": "full_with_auto_compact"}})
        assert r_upd.status_code == 200
        hub = app.state.conversation_hub
        for idx in range(5):
            hub.record_event("s-ctx", source="text", role="user", text=f"请分拣第 {idx + 1} 包零食")
            hub.record_event(
                "s-ctx",
                source="text",
                role="assistant",
                text=f"已完成第 {idx + 1} 包归仓。",
                payload={"tool_summary": "execute_vla_pick_and_place(ok)"},
            )

        r_ctx_before = tc.get("/api/conversation/s-ctx/context").json()
        assert r_ctx_before["memory_mode"] == "full_with_auto_compact"
        assert r_ctx_before["memory_preview"]["active_history_messages"] == 10

        r_cmp = tc.post("/api/conversation/s-ctx/compact", json={"keep_recent_messages": 2, "reason": "test_ui"})
        assert r_cmp.status_code == 200
        cmp_body = r_cmp.json()
        assert cmp_body["ok"] is True
        assert cmp_body["compacted"] is True
        assert cmp_body["dropped_messages"] == 8
        assert cmp_body["summary"]
        assert cmp_body["context_state"]["memory_preview"]["compaction_count"] == 1

        # 3. Verify /api/harness/inspect exposes v2.0.1 context_memory metadata
        insp = tc.get("/api/harness/inspect").json()
        assert insp["context_memory"]["memory_mode"] == "full_with_auto_compact"
        assert insp["context_memory"]["max_ollama_num_ctx"] == 262144


@pytest.mark.asyncio
async def test_dual_lane_autosort_concurrency_and_operator_preemption(tmp_path: Path) -> None:
    """Verify dual-lane isolation (`station-01` small talk vs `station-01:autosort` sorting)
    and immediate preemption when an operator dispatches or cancels a physical task."""
    store = SettingsStore(tmp_path / "settings.json")
    store.update({"ai_provider": "ollama"})
    bus = EventBus()
    ws = WorldStateEngine(event_bus=bus)
    worker = _MinimalRobotWorker(ws)
    executor = ToolExecutor()
    register_factory_tools(executor, {"robot_worker": worker, "vlm_service": None, "world_state": ws})

    autosort_entered = asyncio.Event()
    autosort_cancelled = asyncio.Event()

    class _DualLaneLLMProvider:
        def supports_streaming(self) -> bool:
            return True

        async def stream_chat(
            self,
            messages: list[dict[str, Any]],
            settings: AppRuntimeSettings,
            *,
            cancel_event: asyncio.Event | None = None,
            **_kwargs: Any,
        ) -> AsyncIterator[StreamDelta]:
            user_content = str(messages[-1].get("content") or "")
            if "自动分拣巡检" in user_content:
                autosort_entered.set()
                yield StreamDelta(kind="text", text="开始巡检")
                # Hold open until preempted by operator physical task or cancel
                for _ in range(100):
                    if cancel_event is not None and cancel_event.is_set():
                        autosort_cancelled.set()
                        return
                    await asyncio.sleep(0.01)
                yield StreamDelta(kind="done", meta={"provider": "ollama_native", "model": settings.ollama.chat_model})
                return
            yield StreamDelta(kind="text", text="我在呢，今天状态不错！")
            yield StreamDelta(kind="done", meta={"provider": "ollama_native", "model": settings.ollama.chat_model})

    hub = UnifiedConversationHub(
        settings_store=store,
        harness=FactoryHarnessRuntime(),
        tool_executor=executor,
        robot_worker=worker,
        world_state=ws,
        llm_provider=_DualLaneLLMProvider(),
    )
    bridge = StationAgentBridge(
        settings_store=store,
        conversation_hub=hub,
        robot_worker=worker,
        event_bus=bus,
    )

    # 1. Start continuous Auto-Sort turn on isolated `:autosort` lane
    autosort_task = asyncio.create_task(
        hub.stream_turn(
            "s-dual:autosort",
            "自动分拣巡检：请先双摄盘点",
            source="autosort_3d",
            stateless_history=True,
        )
    )
    await asyncio.wait_for(autosort_entered.wait(), timeout=2.0)
    assert hub.is_session_busy("s-dual:autosort") is True

    # 2. Small talk on `s-dual` runs concurrently WITHOUT blocking or cancelling `s-dual:autosort`!
    chat_res = await asyncio.wait_for(
        hub.stream_turn("s-dual", "Alice 你今天开心吗？", source="text_chat"),
        timeout=2.0,
    )
    assert "今天状态不错" in chat_res["reply"]
    assert hub.is_session_busy("s-dual:autosort") is True
    assert autosort_cancelled.is_set() is False

    # 3. Operator dispatches an explicit physical goal on `s-dual` -> MUST preempt `s-dual:autosort`!
    disp = await bridge.dispatch_task(session_id="s-dual", goal="只把果仁酥放到 1 号左仓", source="voice_front")
    assert disp["ok"] is True
    await asyncio.wait_for(autosort_cancelled.wait(), timeout=2.0)
    await asyncio.wait_for(autosort_task, timeout=2.0)
    assert "preempted_by_operator_task" in worker.abort_calls

    # Clean up active operator task
    await bridge.cancel_task("s-dual", reason="test_cleanup")

    # 4. Restart `:autosort` and verify `bridge.cancel_task("s-dual")` also preempts `:autosort`!
    autosort_entered.clear()
    autosort_cancelled.clear()
    autosort_task2 = asyncio.create_task(
        hub.stream_turn(
            "s-dual:autosort",
            "自动分拣巡检：第二轮",
            source="autosort_3d",
            stateless_history=True,
        )
    )
    await asyncio.wait_for(autosort_entered.wait(), timeout=2.0)
    cancel_res = await bridge.cancel_task("s-dual", reason="voice_stop")
    assert cancel_res["ok"] is True
    assert cancel_res["cancelled"] is True
    assert cancel_res["autosort_preempted"] is True
    await asyncio.wait_for(autosort_cancelled.wait(), timeout=2.0)
    await asyncio.wait_for(autosort_task2, timeout=2.0)
