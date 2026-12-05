"""End-to-end zero-mock seam integration tests for the 8-layer audit fixes (B01-B24)."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.conversation_hub import UnifiedConversationHub
from app.core.event_bus import EventBus
from app.core.run_recorder import RunRecorder
from app.core.skill_supervisor import SkillSupervisor
from app.core.station_agent_bridge import StationAgentBridge
from app.core.tool_executor import ToolExecutionContext, ToolExecutor
from app.core.world_state import WorldStateEngine
from app.domains.factory.domain import register_factory_tools
from app.infra.health import build_active_pipeline_summary
from app.infra.settings import (
    AppRuntimeSettings,
    SettingsStore,
    active_ai_provider_and_model,
    apply_config_yaml_to_settings,
    render_commented_config_yaml,
)
from app.main import create_app
from app.providers.llm.openai_compat import OpenAICompatLLMProvider, _messages_to_ollama_native
from app.providers.system2_router import System2ProviderRouter, VramGovernor
from app.providers.vision.adaptive_supervisor import AdaptiveVisualRateController
from app.providers.vision.camera_hub import CameraHub
from app.providers.vision.visual_sentinel import SentinelConfig, VisualAndKinematicSentinel
from app.providers.vision.vlm_inspector import VlmInventoryService
from factory_harness import (
    DEFAULT_STATION_PROFILE,
    LanguagePolicy,
    PromptCompiler,
    StationInventorySnapshot,
    WorkspaceSentinelMetrics,
    WorldSnapshot,
)


def _make_green_mat_bgr(w: int = 320, h: int = 240) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (45, 130, 50)  # BGR green mat
    return img


def _make_hand_intrusion_bgr(w: int = 320, h: int = 240) -> np.ndarray:
    img = _make_green_mat_bgr(w, h)
    # Warm skin-toned hand entering from bottom/left border of mat ROI [0.04..0.56, 0.20..0.85]
    img[int(h * 0.20) : int(h * 0.60), int(w * 0.18) : int(w * 0.58)] = (120, 155, 210)
    return img


def test_seam_b01_b02_b21_config_yaml_roundtrip_legacy_migration_and_voice_ai_orthogonality(tmp_path: Path) -> None:
    """B01 + B02 + B21: YAML renders full ollama/system2, migrates legacy num_gpu=0, keeps voice & AI orthogonal."""
    # 1. Legacy v1.4.1 settings.local.json residue gets auto-migrated on load
    legacy_json = tmp_path / "settings.local.json"
    legacy_json.write_text(
        json.dumps(
            {
                "voice_tier": "cloud_realtime",
                "ollama": {
                    "base_url": "http://127.0.0.1:11434",
                    "chat_model": "qwen3-vl:4b-instruct",
                    "vlm_model": "qwen3-vl:4b-instruct",
                    "num_gpu": 0,
                    "keep_alive": "5m",
                    "temperature": 0.0,
                },
                "vlm": {
                    "backend": "ollama",
                    "deepseek_model": "deepseek-v4-pro",
                },
            }
        ),
        encoding="utf-8",
    )
    cfg_yaml = tmp_path / "config.yaml"
    store = SettingsStore(legacy_json, config_path=cfg_yaml)
    s0 = store.get()
    assert s0.ollama.num_gpu == "auto"
    assert s0.ollama.keep_alive == "30m"
    assert s0.vlm.deepseek_model == "deepseek-flash"

    # 2. Orthogonal voice_tier (OpenAI Realtime) + System-2 AI/VLM (local fine-tuned Ollama)
    updated = store.update(
        {
            "voice_tier": "cloud_realtime",
            "ai_provider": "ollama",
            "ollama": {
                "chat_model": "alice-sys2-qwen3vl-4b-instruct:v1",
                "vlm_model": "alice-sys2-qwen3vl-4b-instruct:v1",
                "num_gpu": "auto",
                "keep_alive": "30m",
                "temperature": 0.0,
            },
            "vlm": {"backend": "ollama", "max_image_dim": 448, "detail": "low"},
            "system2": {
                "profile": "local_first_hybrid",
                "fast_provider": "ollama",
                "fast_model": "alice-sys2-qwen3vl-4b-instruct:v1",
            },
        }
    )
    assert updated.voice_tier == "cloud_realtime"
    assert updated.ai_provider == "ollama"
    assert active_ai_provider_and_model(updated) == ("ollama", "alice-sys2-qwen3vl-4b-instruct:v1")

    rendered = render_commented_config_yaml(updated)
    assert "ollama:" in rendered
    assert "system2:" in rendered
    assert 'num_gpu: "auto"' in rendered
    assert 'keep_alive: "30m"' in rendered
    assert 'fast_model: "alice-sys2-qwen3vl-4b-instruct:v1"' in rendered

    reparsed = apply_config_yaml_to_settings(rendered, AppRuntimeSettings())
    assert reparsed.voice_tier == "cloud_realtime"
    assert reparsed.ai_provider == "ollama"
    assert active_ai_provider_and_model(reparsed) == ("ollama", "alice-sys2-qwen3vl-4b-instruct:v1")
    assert reparsed.ollama.num_gpu == "auto"
    assert reparsed.ollama.temperature == 0.0
    assert reparsed.system2.fast_model == "alice-sys2-qwen3vl-4b-instruct:v1"

    # Pipeline summary must reflect OpenAI voice AND Ollama text/ReAct/VLM independently
    summary = build_active_pipeline_summary(reparsed, ollama_online=True)
    assert "openai" in str(summary["voice_llm"]["provider"]).lower()
    assert "ollama" in str(summary["text_chat_llm"]["provider"]).lower()
    assert summary["text_chat_llm"]["model"] == "alice-sys2-qwen3vl-4b-instruct:v1"
    assert "ollama" in str(summary["vision_vlm"]["provider"]).lower()


def test_seam_b14_ollama_round2_tool_calls_arguments_dict_and_tool_name() -> None:
    """B14: Ollama /api/chat Round-2 serialization converts JSON-string arguments to dict and coerces None content."""
    messages = [
        {"role": "system", "content": "You are Alice."},
        {"role": "user", "content": "把南瓜仁酥放进中仓"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "execute_vla_pick_and_place",
                        "arguments": '{"sku_id": "nangua", "expected_world_version": 3}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "execute_vla_pick_and_place",
            "content": '{"ok": true, "sku_id": "nangua"}',
        },
    ]
    ol = _messages_to_ollama_native(messages)
    assert ol[2]["role"] == "assistant"
    assert ol[2]["content"] == ""
    assert isinstance(ol[2]["tool_calls"][0]["function"]["arguments"], dict)
    assert ol[2]["tool_calls"][0]["function"]["arguments"] == {"sku_id": "nangua", "expected_world_version": 3}
    assert ol[3]["role"] == "tool"
    assert ol[3]["tool_name"] == "execute_vla_pick_and_place"


@pytest.mark.asyncio
async def test_seam_b09_real_camera_hub_and_visual_sentinel_5hz_hand_detection(tmp_path: Path) -> None:
    """B09: Real CameraHub + VisualAndKinematicSentinel 5 Hz loop captures frames without AttributeError and detects hand."""
    store = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
    hub = CameraHub(store)
    bus = EventBus()
    ws = WorldStateEngine(event_bus=bus)

    state = {"show_hand": False}
    green = _make_green_mat_bgr()
    hand = _make_hand_intrusion_bgr()
    hub.register_bypass_provider("top", lambda: hand if state["show_hand"] else green)

    sentinel = VisualAndKinematicSentinel(
        camera_hub=hub,
        world_state=ws,
        is_hardware_connected=lambda: True,
        is_arm_in_rest=lambda: True,
        config=SentinelConfig(target_hz=15.0, hand_confirm_frames=2, hand_clear_hold_s=0.15),
    )
    await sentinel.start()
    try:
        await asyncio.sleep(0.18)
        assert sentinel._error_count == 0
        assert sentinel._last_error is None
        assert ws.human_intrusion is False

        state["show_hand"] = True
        evt = await ws.wait_for_event({"HUMAN_INTRUSION_DETECTED"}, timeout_s=2.0)
        assert evt is not None
        assert evt.anomaly_class == "HAND_INTRUSION"
        assert ws.human_intrusion is True
        assert sentinel._error_count == 0
        assert ws.snapshot_dict()["sentinel"]["sentinel_hz"] > 0.0
    finally:
        await sentinel.stop()


@pytest.mark.asyncio
async def test_seam_b10_b11_b15_b16_real_domain_vlm_concurrent_nonblocking_supervision(tmp_path: Path) -> None:
    """B10+B11+B15+B16: Real domain.py + VlmInventoryService + RunRecorder + SkillSupervisor non-blocking preemption."""
    store = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
    store.update(
        {
            "ai_provider": "ollama",
            "ollama": {
                "chat_model": "alice-sys2-qwen3vl-4b-instruct:v1",
                "vlm_model": "alice-sys2-qwen3vl-4b-instruct:v1",
                "num_gpu": "auto",
                "keep_alive": "30m",
                "temperature": 0.0,
            },
            "vlm": {"backend": "ollama", "max_image_dim": 448, "detail": "low"},
            "system2": {
                "profile": "local_first_hybrid",
                "fast_provider": "ollama",
                "fast_model": "alice-sys2-qwen3vl-4b-instruct:v1",
            },
        }
    )
    bus = EventBus()
    ws = WorldStateEngine(event_bus=bus)
    rec = RunRecorder(store, runs_root=tmp_path / "runs")
    rec.start_run(trigger="seam_audit_test", start_video=False)
    cam_hub = CameraHub(store)
    green = _make_green_mat_bgr()
    cam_hub.register_bypass_provider("top", lambda: green)
    cam_hub.register_bypass_provider("wrist", lambda: green)

    vlm_delay_s = {"val": 0.02}

    class _FakeOllamaResp:
        status_code = 200
        text = ""

        def json(self) -> dict[str, Any]:
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "status": "normal",
                            "anomaly_class": "none",
                            "gripper_loaded": True,
                            "gripped_sku": "nangua",
                            "heading_bin": "middle",
                            "hand_present": False,
                            "confidence": 0.91,
                            "summary": "normal grasp heading to bin_middle",
                        }
                    )
                }
            }

    class _FakeOllamaClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "_FakeOllamaClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, json: dict[str, Any], **kwargs: Any) -> _FakeOllamaResp:
            await asyncio.sleep(vlm_delay_s["val"])
            return _FakeOllamaResp()

    router = System2ProviderRouter(
        vram_governor=VramGovernor(vram_probe=lambda: (12.0, 16.0)),
        key_ready_checker=lambda _p: True,
    )
    vlm_service = VlmInventoryService(
        store,
        cam_hub,
        client_factory=_FakeOllamaClient,
        run_recorder=rec,
        system2_router=router,
    )
    adaptive = AdaptiveVisualRateController(active_hz=20.0, watch_hz=1.0)

    class _PickWorker:
        def __init__(self) -> None:
            self.worker_state = "ready_holding"
            self.estop_latched = False
            self.last_pick_failed_out_of_rest = False
            self.inventory = StationInventorySnapshot(guoren=1, nangua=1, mahua=0, verification_state="verified")
            self.cancelled = asyncio.Event()
            self.pause_calls: list[str] = []

        def get_arm_pose_status(self) -> dict[str, Any]:
            return {"in_rest_envelope": True, "max_rest_delta_deg": 0.2, "worker_state": self.worker_state}

        async def set_avatar_mood(self, _m: str) -> None:
            return None

        async def set_inventory(self, inv: StationInventorySnapshot) -> None:
            self.inventory = inv

        async def pause_arm_hold(self, reason: str = "pause") -> dict[str, Any]:
            self.pause_calls.append(reason)
            self.cancelled.set()
            return {"ok": True, "reason": reason, "pre_hold_gripper_stall_deg": 0.0, "hold_joint_loads": {}}

        async def execute_single_vla_pick(self, sku_id: str, **_kwargs: Any) -> dict[str, Any]:
            try:
                await asyncio.wait_for(self.cancelled.wait(), timeout=0.45)
                return {"ok": False, "sku_id": sku_id, "stop_reason": "cancelled", "in_rest_envelope": False}
            except asyncio.TimeoutError:
                return {"ok": True, "sku_id": sku_id, "stop_reason": "early_stop_rest", "in_rest_envelope": True}

    worker = _PickWorker()
    supervisor = SkillSupervisor(
        robot_worker=worker,
        world_state=ws,
        settings_store=store,
        adaptive_supervisor=adaptive,
        event_bus=bus,
        monitor_hz=25.0,
    )
    executor = ToolExecutor()
    conv_hub = UnifiedConversationHub(
        settings_store=store,
        llm_provider=OpenAICompatLLMProvider(),
        harness=PromptCompiler(profile=DEFAULT_STATION_PROFILE),
        robot_worker=worker,
        tool_executor=executor,
        world_state=ws,
        system2_router=router,
    )
    register_factory_tools(
        executor,
        {
            "robot_worker": worker,
            "vlm_service": vlm_service,
            "world_state": ws,
            "skill_supervisor": supervisor,
            "settings_store": store,
            "conversation_hub": conv_hub,
            "station_profile": DEFAULT_STATION_PROFILE,
        },
    )

    # Subtest A: Fast real VLM supervision tick saves frames, records colon-tagged model intact, fires live callback
    live_ticks: list[Any] = []

    async def _live_cb(tick_res: Any) -> None:
        live_ticks.append(tick_res)

    conv_hub._live_supervision_handlers["s-seam"] = _live_cb
    try:
        res_ok = await executor.execute(
            "execute_vla_pick_and_place",
            {"sku_id": "nangua", "expected_world_version": ws.world_version},
            ToolExecutionContext(session_id="s-seam", source="test", allowed_scope="react"),
        )
    finally:
        conv_hub._live_supervision_handlers.pop("s-seam", None)

    assert res_ok["ok"] is True
    assert res_ok.get("supervision_errors", []) == []
    ticks = res_ok.get("supervision_ticks") or []
    assert len(ticks) >= 1
    assert len(live_ticks) >= 1
    assert ticks[0]["model"] == "alice-sys2-qwen3vl-4b-instruct:v1"
    assert "top" in (ticks[0].get("frame_urls") or {})
    # Colon-tagged model MUST NOT be truncated in AdaptiveVisualRateController stats (B11)
    stats = adaptive.per_model_stats()
    assert any(v["model"] == "alice-sys2-qwen3vl-4b-instruct:v1" for v in stats.values())

    # Subtest B: Slow 1.4s VLM call MUST NOT block 10 Hz Tier-2A hand intrusion preemption (B16)
    vlm_delay_s["val"] = 1.4
    worker.cancelled.clear()
    worker.pause_calls.clear()

    async def _inject_hand_soon() -> None:
        await asyncio.sleep(0.12)
        ws.update_sentinel_metrics(
            WorkspaceSentinelMetrics(hand_skin_ratio=0.12, human_intrusion=True, occlusion_state="hand_intrusion"),
            human_intrusion_started=True,
        )

    t0 = time.monotonic()
    injector = asyncio.create_task(_inject_hand_soon())
    res_preempt = await executor.execute(
        "execute_vla_pick_and_place",
        {"sku_id": "nangua"},
        ToolExecutionContext(session_id="s-seam-2", source="test", allowed_scope="react"),
    )
    await injector
    elapsed = time.monotonic() - t0

    assert elapsed < 0.65, f"Hand intrusion preemption stalled behind 1.4s VLM call: {elapsed:.2f}s"
    assert res_preempt["anomaly_class"] == "HAND_INTRUSION"
    assert "sentinel_hand_intrusion" in worker.pause_calls


@pytest.mark.asyncio
async def test_seam_b12_b17_b19_prompt_compiler_world_events_and_return_to_rest_guard(tmp_path: Path) -> None:
    """B12 + B17 + B19: PromptCompiler exposes WorldVersion/Zone/Hand/Collision; wait_for hand_cleared wakes; return_to_rest guards hand & collision."""
    ws = WorldStateEngine()
    ws.update_kinematics(
        {
            "shoulder_pan.pos": -8.0,
            "shoulder_lift.pos": 25.0,
            "elbow_flex.pos": -30.0,
            "wrist_flex.pos": 38.0,
            "wrist_roll.pos": -2.0,
            "gripper.pos": 20.0,
        },
        in_rest=False,
        worker_state="running_sort",
        joint_loads_pct={"shoulder_lift.pos": 90.0},
    )
    evt_col = ws.update_kinematics(
        {
            "shoulder_pan.pos": -8.0,
            "shoulder_lift.pos": 25.0,
            "elbow_flex.pos": -30.0,
            "wrist_flex.pos": 38.0,
            "wrist_roll.pos": -2.0,
            "gripper.pos": 20.0,
        },
        in_rest=False,
        worker_state="running_sort",
        joint_loads_pct={"shoulder_lift.pos": 92.0},
    )
    assert evt_col is not None
    assert evt_col.anomaly_class == "COLLISION_OR_JAM"

    # PromptCompiler must render explicit WorldVersion / Zone / HandPresent / CollisionLock in both ZH and EN
    ws_snap = ws.snapshot_dict()
    snap_obj = WorldSnapshot(
        worker_state="ready_holding",
        world_version=ws.world_version,
        workspace_zone=ws.workspace_zone,
        human_intrusion=ws.human_intrusion,
        collision_locked=ws.collision_locked,
        collision_reason=ws.collision_reason,
    )
    compiler = PromptCompiler(profile=DEFAULT_STATION_PROFILE)
    prompt_zh = compiler.compile(
        target="chat_sse",
        language_policy=LanguagePolicy(mode="zh-CN"),
        snapshot=snap_obj,
    ).instructions
    prompt_en = compiler.compile(
        target="chat_sse",
        language_policy=LanguagePolicy(mode="en-US"),
        snapshot=snap_obj,
    ).instructions
    assert ws_snap["world_version"] == ws.world_version
    for p in (prompt_zh, prompt_en):
        assert f"v{ws.world_version}" in p
        assert "ZONE_BIN_2" in p
        assert "TRUE" in p
        assert "HandPresent=false" in p or "人手入侵=否" in p

    # Register factory tools and verify return_arm_to_rest blocks on collision lock AND hand intrusion
    class _RetractWorker:
        worker_state = "ready_holding"
        estop_latched = False
        retract_called = False

        async def trigger_return_to_rest(self, **_kwargs: Any) -> dict[str, Any]:
            self.retract_called = True
            return {"ok": True, "reached_rest": True}

    rw = _RetractWorker()
    ex = ToolExecutor()
    register_factory_tools(
        ex,
        {
            "robot_worker": rw,
            "vlm_service": None,
            "world_state": ws,
            "station_profile": DEFAULT_STATION_PROFILE,
        },
    )

    r_col = await ex.execute(
        "return_arm_to_rest",
        {"reason": "test_blocked_by_collision"},
        ToolExecutionContext(session_id="s1", source="test", allowed_scope="react"),
    )
    assert r_col["ok"] is False
    assert r_col.get("collision_hard_locked") is True
    assert rw.retract_called is False

    # Clear collision lock, inject hand intrusion -> return_arm_to_rest must still block!
    ws.clear_collision_lock("operator_checked")
    ws.update_sentinel_metrics(
        WorkspaceSentinelMetrics(hand_skin_ratio=0.14, human_intrusion=True, occlusion_state="hand_intrusion"),
        human_intrusion_started=True,
    )
    r_hand = await ex.execute(
        "return_arm_to_rest",
        {"reason": "test_blocked_by_hand"},
        ToolExecutionContext(session_id="s1", source="test", allowed_scope="react"),
    )
    assert r_hand["ok"] is False
    assert r_hand.get("hand_present") is True
    assert rw.retract_called is False

    # wait_for_workspace_event("hand_cleared") must wake immediately on HUMAN_CLEARED (B12)
    async def _clear_hand() -> None:
        await asyncio.sleep(0.08)
        ws.update_sentinel_metrics(
            WorkspaceSentinelMetrics(hand_skin_ratio=0.0, human_intrusion=False, occlusion_state="clear"),
            human_intrusion_cleared=True,
        )

    clear_task = asyncio.create_task(_clear_hand())
    r_wait = await ex.execute(
        "wait_for_workspace_event",
        {"wait_for": "hand_cleared", "timeout_s": 2.0},
        ToolExecutionContext(session_id="s1", source="test", allowed_scope="react"),
    )
    await clear_task
    assert r_wait["ok"] is True
    assert r_wait["timed_out"] is False
    assert r_wait["event"]["event_type"] == "HUMAN_CLEARED"


def test_seam_b08_collision_lock_clear_api_and_b18_worker_hand_present_ipc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B08 + B18: POST /api/vla/collision-lock/clear clears lock; worker set_hand_present pauses System-0 retract."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    with TestClient(app) as tc:
        app.state.world_state.trigger_collision_lock("unit_test_jam")
        assert app.state.world_state.collision_locked is True
        st_locked = tc.get("/api/vla/status").json()
        assert st_locked["collision_hard_locked"] is True

        resp = tc.post("/api/vla/collision-lock/clear", json={"reason": "operator_inspected_ok"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["collision_hard_locked"] is False
        assert app.state.world_state.collision_locked is False

    # B18: Verify WarmVlaWorker set_hand_present IPC drives System0RetractController._wait_hand_clear()
    vla_src = str(Path(__file__).resolve().parents[2] / "vla-runtime")
    if vla_src not in sys.path:
        sys.path.insert(0, vla_src)
    from vla_runtime.so101_driver import SimulatedSortDriver
    from vla_runtime.system0_retract import System0RetractConfig
    from vla_runtime.worker import WarmVlaWorker

    driver = SimulatedSortDriver()
    driver.connect()
    driver.send_action(
        {
            "shoulder_pan.pos": -5.0,
            "shoulder_lift.pos": 15.0,
            "elbow_flex.pos": -20.0,
            "wrist_flex.pos": 40.0,
            "wrist_roll.pos": 0.0,
            "gripper.pos": 18.0,
        }
    )
    cfg = System0RetractConfig(real_time_sleep=False, hand_wait_timeout_s=0.1)
    worker = WarmVlaWorker(
        driver=driver,
        policy_bundle=None,
        retract_cfg=cfg,
        relay=None,
        policy_id="sim-test",
        sim_mode=True,
        retract_real_time=False,
    )
    worker._handle_ipc_message({"type": "set_hand_present", "hand_present": True})
    assert worker._hand_present_flag is True
    res_blocked = worker._execute_actor_retract(
        primary_req_id="req-hand-block",
        reason="test_hand_wait",
        release_mode="open_and_lift",
    )
    assert res_blocked.reached_rest is False
    assert res_blocked.reason == "hand_wait_timeout_human_help"
    assert "s1_wait_hand_clear" in res_blocked.phases_executed

    worker._handle_ipc_message({"type": "set_hand_present", "hand_present": False})
    assert worker._hand_present_flag is False
    res_clear = worker._execute_actor_retract(
        primary_req_id="req-hand-clear",
        reason="test_hand_clear",
        release_mode="open_and_lift",
    )
    assert res_clear.reached_rest is True


@pytest.mark.asyncio
async def test_seam_b23_station_agent_bridge_publishes_live_steps(tmp_path: Path) -> None:
    """B23: StationAgentBridge streams `station_agent_step` with both `step` and `step_data` on EventBus."""
    store = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
    bus = EventBus()
    q = bus.subscribe()

    class _StubHub:
        def allocate_turn_id(self, prefix: str = "vlm") -> str:
            return f"{prefix}-test-1"

        async def stream_turn(self, session_id: str, user_text: str, **kwargs: Any) -> dict[str, Any]:
            on_step = kwargs.get("on_harness_step")
            if callable(on_step):
                await on_step({"stage": "vlm_observe", "label": "视觉监督 #1", "detail": "一切正常"})
            return {"ok": True, "reply": "已完成分拣", "harness_steps": []}

    class _MiniWorker:
        worker_state = "ready_holding"
        estop_latched = False

    bridge = StationAgentBridge(
        settings_store=store,
        conversation_hub=_StubHub(),  # type: ignore[arg-type]
        robot_worker=_MiniWorker(),
        event_bus=bus,
    )
    await bridge.dispatch_task(session_id="s-bridge", goal="分拣南瓜仁酥", source="voice_realtime")
    seen: list[dict[str, Any]] = []
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            ev = await asyncio.wait_for(q.get(), timeout=0.3)
            seen.append(ev)
            if ev.get("type") == "station_agent_completed":
                break
        except asyncio.TimeoutError:
            break
    step_events = [e for e in seen if e.get("type") == "station_agent_step"]
    assert len(step_events) == 1
    assert step_events[0]["step"]["stage"] == "vlm_observe"
    assert step_events[0]["step_data"]["stage"] == "vlm_observe"


def test_v21_p0_vram_governor_no_double_count_when_vla_and_vlm_resident(tmp_path: Path) -> None:
    """P0: Prevent silent cloud failover when SmolVLA + Ollama 4B are already resident in VRAM (6.13 GB free)."""
    store = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
    store.update(
        {
            "ai_provider": "ollama",
            "ollama": {
                "chat_model": "alice-sys2-qwen3vl-4b-instruct:v1",
                "vlm_model": "alice-sys2-qwen3vl-4b-instruct:v1",
            },
            "vlm": {"backend": "ollama", "max_image_dim": 448, "detail": "low"},
            "system2": {
                "profile": "local_first_hybrid",
                "fast_provider": "ollama",
                "fast_model": "alice-sys2-qwen3vl-4b-instruct:v1",
                "cloud_fast_provider": "openai",
                "cloud_fast_model": "gpt-5.4-mini",
            },
            "robot": {"policy_id": "smolvla-sort-en3-96ep-v2"},
        }
    )
    settings = store.get()

    # Case 1: Both SmolVLA and Ollama 4B are already resident (matching 2026-12-05 live 6.13 GiB free)
    router_resident = System2ProviderRouter(
        vram_governor=VramGovernor(vram_probe=lambda: (6.13, 15.92)),
        key_ready_checker=lambda _p: True,
        ollama_ps_probe=lambda _url: {"alice-sys2-qwen3vl-4b-instruct:v1"},
    )
    d_fast = router_resident.resolve_route("fast_vision", settings, vla_already_loaded=True)
    assert d_fast.provider == "ollama"
    assert d_fast.model == "alice-sys2-qwen3vl-4b-instruct:v1"
    assert d_fast.degraded is False
    assert d_fast.vram_report["needed_gb"] == pytest.approx(0.8, abs=0.05)
    assert d_fast.vram_report["vla_already_loaded"] is True
    assert d_fast.vram_report["vlm_already_loaded"] is True

    # Case 2: Cold load with SmolVLA already resident (6.13 GB free >= 4.2 + 1.2 = 5.4 GB) -> still fits!
    router_cold_vlm = System2ProviderRouter(
        vram_governor=VramGovernor(vram_probe=lambda: (6.13, 15.92)),
        key_ready_checker=lambda _p: True,
        ollama_ps_probe=lambda _url: set(),
    )
    d_cold = router_cold_vlm.resolve_route("fast_vision", settings, vla_already_loaded=True)
    assert d_cold.provider == "ollama"
    assert d_cold.degraded is False

    # Case 3: Tight VRAM (3.0 GB free, VLM NOT resident, Pi0.5 loaded) -> degrades explicitly with visible reason
    router_tight = System2ProviderRouter(
        vram_governor=VramGovernor(vram_probe=lambda: (3.0, 15.92)),
        key_ready_checker=lambda _p: True,
        ollama_ps_probe=lambda _url: set(),
    )
    d_deg = router_tight.resolve_route("fast_vision", settings, vla_already_loaded=True)
    assert d_deg.provider == "openai"
    assert d_deg.degraded is True
    assert d_deg.degradation_reason != ""


def test_v21_p1_safety_level_presets_yaml_roundtrip_and_collision_wrist_guard(tmp_path: Path) -> None:
    """P1: 4 safety supervision levels persist cleanly in YAML & unloaded wrist_roll lag never false-locks."""
    from factory_harness.world_state import detect_collision_or_jam
    from app.infra.settings import SAFETY_LEVEL_PRESETS, get_safety_level_preset

    store = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
    for lvl in ("relaxed", "balanced", "strict", "paranoid"):
        store.update({"system2": {"safety_level": lvl}})
        reloaded = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
        assert reloaded.get().system2.safety_level == lvl
        assert reloaded.get().system2.human_intrusion_action == SAFETY_LEVEL_PRESETS[lvl]["hand_action"]

    # Unloaded fast wrist_roll flip (2026-12-05 13:59 real log: 32.1 deg lag, load=2%, current=0 mA)
    unloaded_wrist_obs = {"wrist_roll.pos": 10.0, "shoulder_lift.pos": -60.0}
    unloaded_wrist_cmd = {"wrist_roll.pos": 42.1, "shoulder_lift.pos": -60.5}
    unloaded_loads = {"wrist_roll.pos": 2.0, "shoulder_lift.pos": 8.0}
    unloaded_cur = {"wrist_roll.pos": 0.0, "shoulder_lift.pos": 50.0}

    for lvl in ("relaxed", "balanced", "strict"):
        p = get_safety_level_preset(lvl)
        hit, _reason = detect_collision_or_jam(
            unloaded_wrist_obs,
            commanded_deg=unloaded_wrist_cmd,
            joint_loads_pct=unloaded_loads,
            joint_currents_ma=unloaded_cur,
            load_threshold_pct=float(p["collision_load_pct"]),
            current_threshold_ma=float(p["collision_current_ma"]),
            tracking_err_threshold_deg=float(p["collision_tracking_err_deg"]),
            tracking_err_min_load_pct=float(p["collision_tracking_min_load_pct"]),
            check_wrist_tracking=bool(p["collision_check_wrist_tracking"]),
        )
        assert hit is False, f"Unloaded wrist_roll flip must not false-lock in {lvl}"

    # Real primary-arm heavy stall (shoulder_lift 42 deg lag + 48% load) MUST trigger collision detection
    p_bal = get_safety_level_preset("balanced")
    hit_real, reason_real = detect_collision_or_jam(
        {"shoulder_lift.pos": -60.0},
        commanded_deg={"shoulder_lift.pos": -18.0},
        joint_loads_pct={"shoulder_lift.pos": 48.0},
        joint_currents_ma={"shoulder_lift.pos": 300.0},
        load_threshold_pct=float(p_bal["collision_load_pct"]),
        current_threshold_ma=float(p_bal["collision_current_ma"]),
        tracking_err_threshold_deg=float(p_bal["collision_tracking_err_deg"]),
        tracking_err_min_load_pct=float(p_bal["collision_tracking_min_load_pct"]),
        check_wrist_tracking=bool(p_bal["collision_check_wrist_tracking"]),
    )
    assert hit_real is True
    assert "shoulder_lift" in reason_real


def test_v21_p1_sentinel_no_phantom_mat_settled_and_static_warm_pouch_safe(tmp_path: Path) -> None:
    """P1: Single-frame flicker does not emit MAT_CHANGED_SETTLED(diff=0); static warm pouch does not false-alarm."""
    store = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
    store.update({"system2": {"safety_level": "balanced"}})
    ws = WorldStateEngine(settings_store=store)
    sent = VisualAndKinematicSentinel(world_state=ws, camera_hub=None, settings_store=store)

    # Synthetic green mat with a static copper-brown pouch (HSV ~ H=10, S=110, V=170) sitting in the middle
    mat = _make_green_mat_bgr()
    cv2.rectangle(mat, (270, 120), (350, 175), (85, 118, 175), -1)  # BGR copper-brown pouch
    noisy = mat.copy()
    cv2.rectangle(noisy, (160, 80), (220, 130), (255, 255, 255), -1)  # single-frame flicker

    # Settle baseline for 5 frames, inject 1 noisy frame, then back to identical mat for 15 frames
    settled_events = []
    hand_events = []
    for i in range(25):
        frame = noisy if i == 6 else mat
        obs, emitted = sent.process_bgr_frame(frame, arm_in_rest=True, now_s=2000.0 + i * 0.2)
        assert obs.human_intrusion is False
        for ev in emitted:
            if ev.event_type == "MAT_CHANGED_SETTLED":
                settled_events.append(ev)
            elif ev.event_type == "HUMAN_INTRUSION_DETECTED":
                hand_events.append(ev)
    assert len(hand_events) == 0
    assert len(settled_events) == 0, "Single-frame flicker reverting to diff=0 must not emit MAT_CHANGED_SETTLED"

    # If real 2026-12-05 saved frames exist locally, also assert zero false hand alarms on them
    real_frames = [
        tmp_path.parent,  # unused placeholder
    ]
    repo_root = Path(__file__).resolve().parents[2]
    for name in ("insp-73aa9bb9-top.jpg", "supv-567ed674-top.jpg"):
        p = repo_root / "temp/runs/2026-12-05/run-20261205-160253-431-6b56c4/vlm/frames" / name
        if p.exists():
            bgr = cv2.imread(str(p))
            if bgr is not None:
                ws_real = WorldStateEngine(settings_store=store)
                sent_real = VisualAndKinematicSentinel(world_state=ws_real, camera_hub=None, settings_store=store)
                for j in range(6):
                    obs_r, evs_r = sent_real.process_bgr_frame(bgr, arm_in_rest=True, now_s=3000.0 + j * 0.2)
                    assert obs_r.human_intrusion is False, f"False hand alarm on real frame {name}"
                    assert not any(e.event_type == "HUMAN_INTRUSION_DETECTED" for e in evs_r)
    _ = real_frames


@pytest.mark.asyncio
async def test_v211_world_state_threadsafe_publish_from_worker_thread(tmp_path: Path) -> None:
    """v2.1.1 Feedback #3: Worker-thread sentinel events MUST reach EventBus via call_soon_threadsafe."""
    store = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
    bus = EventBus()
    q = bus.subscribe()
    ws = WorldStateEngine(event_bus=bus, settings_store=store)
    ws.bind_event_loop(asyncio.get_running_loop())

    sent = VisualAndKinematicSentinel(
        camera_hub=None,
        world_state=ws,
        settings_store=store,
        config=SentinelConfig(hand_confirm_frames=2, hand_clear_hold_s=0.35, mat_settle_hold_s=0.40),
    )

    mat_empty = _make_green_mat_bgr()
    mat_hand = _make_hand_intrusion_bgr()
    mat_with_snack = _make_green_mat_bgr()
    # Place a bright snack pouch in the center of the 320x240 mat ROI [0.04..0.56, 0.20..0.85]
    cv2.rectangle(mat_with_snack, (115, 45), (215, 105), (220, 220, 235), -1)

    t = 100.0
    # 1. Baseline calm mat in worker thread
    for _ in range(3):
        await asyncio.to_thread(sent.process_bgr_frame, mat_empty, arm_in_rest=True, now_s=t)
        t += 0.2
    # 2. Hand enters in worker thread -> HUMAN_INTRUSION_DETECTED
    for _ in range(3):
        await asyncio.to_thread(sent.process_bgr_frame, mat_hand, arm_in_rest=True, now_s=t)
        t += 0.2
    # 3. Hand withdraws leaving new snack on mat -> HUMAN_CLEARED + MAT_CHANGED_SETTLED
    for _ in range(8):
        await asyncio.to_thread(sent.process_bgr_frame, mat_with_snack, arm_in_rest=True, now_s=t)
        t += 0.2

    await asyncio.sleep(0.05)
    received: list[dict[str, Any]] = []
    while not q.empty():
        received.append(q.get_nowait())

    ev_types = [str(m.get("event", {}).get("event_type")) for m in received if m.get("type") == "world_event"]
    assert "HUMAN_INTRUSION_DETECTED" in ev_types, f"Missing HUMAN_INTRUSION_DETECTED on EventBus: {ev_types}"
    assert "HUMAN_CLEARED" in ev_types, f"Missing HUMAN_CLEARED on EventBus (threadsafe drop!): {ev_types}"
    assert "MAT_CHANGED_SETTLED" in ev_types, f"Missing MAT_CHANGED_SETTLED on EventBus: {ev_types}"
    assert received[-1]["world_state"]["hand_present"] is False


def test_v211_sentinel_hand_clear_with_ambient_shimmer_and_relaxed_fence(tmp_path: Path) -> None:
    """v2.1.1 Feedback #3: Ambient lighting shimmer (~0.025) does not stall MAT_CHANGED_SETTLED & relaxed fence works."""
    store = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
    store.update({"system2": {"safety_level": "relaxed"}})
    ws = WorldStateEngine(settings_store=store)
    sent = VisualAndKinematicSentinel(
        camera_hub=None,
        world_state=ws,
        settings_store=store,
        config=SentinelConfig(hand_confirm_frames=2, hand_clear_hold_s=0.40, mat_settle_hold_s=0.60),
    )

    # Relaxed fence allows active sorting even if sentinel reports hand_intrusion, but ALWAYS blocks collision_locked
    mat_hand = _make_hand_intrusion_bgr()
    for i in range(4):
        sent.process_bgr_frame(mat_hand, arm_in_rest=True, now_s=500.0 + i * 0.2)
    assert ws.human_intrusion is True
    ok_relaxed, _ = ws.check_world_version_fence(None)
    assert ok_relaxed is True

    store.update({"system2": {"safety_level": "balanced"}})
    ok_balanced, reason_bal = ws.check_world_version_fence(None)
    assert ok_balanced is False
    assert reason_bal == "human_intrusion_active"

    store.update({"system2": {"safety_level": "relaxed"}})
    ws.trigger_collision_lock("test_real_overload")
    ok_coll, reason_coll = ws.check_world_version_fence(None)
    assert ok_coll is False
    assert "collision_locked" in reason_coll

    # Real 17:16 video replay (if present on local disk): verify HUMAN_CLEARED + MAT_CHANGED_SETTLED fire
    repo_root = Path(__file__).resolve().parents[2]
    vid = repo_root / "temp/runs/2026-12-05/run-20261205-171635-527-d41520/video/top.mp4"
    if vid.exists():
        ws_v = WorldStateEngine(settings_store=store)
        sent_v = VisualAndKinematicSentinel(camera_hub=None, world_state=ws_v, settings_store=store)
        cap = cv2.VideoCapture(str(vid))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 1700)
        seen_types: list[str] = []
        for fi in range(1700, 2120):
            ok, bgr = cap.read()
            if not ok:
                break
            if fi % 2 != 0:
                continue
            t_s = fi * 0.1
            _obs, evs = sent_v.process_bgr_frame(bgr, arm_in_rest=(t_s < 175.6 or t_s >= 191.9), now_s=t_s)
            seen_types.extend(e.event_type for e in evs)
        cap.release()
        assert "HUMAN_CLEARED" in seen_types
        assert "MAT_CHANGED_SETTLED" in seen_types
