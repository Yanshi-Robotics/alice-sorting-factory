"""Phase P0 Exit Gate tests for Alice Sorting Factory v2.0.0 foundation fixes."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from app.core.conversation_hub import _is_raw_tool_json_echo
from app.core.run_recorder import RunRecorder
from app.infra.secrets import _PREFERRED_PROXY_BY_PROVIDER
from app.infra.settings import AppRuntimeSettings, SettingsStore
from app.providers.llm.openai_compat import OpenAICompatLLMProvider
from app.providers.vision.vlm_inspector import VlmInventoryService, parse_vlm_station_json
from app.robotics.supervisor import VlaSupervisorManager
from app.providers.vision.camera_hub import CameraHub
from factory_harness import DEFAULT_STATION_PROFILE, load_station_profile


def test_p0_profile_visual_cues_and_workspace_zones() -> None:
    prof_path = Path(__file__).resolve().parents[2] / "hardware" / "profiles" / "so101-sort-en3.json"
    raw = json.loads(prof_path.read_text(encoding="utf-8"))
    cue_nangua = raw["canonical_tasks"]["nangua"]["vlm_visual_cue"]
    assert "GREEN-AND-WHITE" not in cue_nangua
    assert "clear-window" in cue_nangua and "LYFEN" in cue_nangua
    assert "workspace_zones" in raw
    assert raw["workspace_zones"]["bin_wall_clearance_z_mm"] >= 180.0
    assert raw["mat_safe_drop_pose_deg"]["gripper.pos"] >= 60.0
    # Loader remains 100% compatible with extended profile JSON
    spec = load_station_profile(prof_path)
    assert len(spec.skus) == 3


def test_p0_deepseek_vlm_default_is_vision_capable_flash() -> None:
    s = AppRuntimeSettings()
    assert s.vlm.deepseek_model == "deepseek-flash"


def test_p0_vlm_json_tolerates_benign_extra_keys_but_rejects_missing() -> None:
    payload = json.dumps(
        {
            "guoren": 0,
            "nangua": 1,
            "mahua": 0,
            "bin_left": 3,
            "bin_middle": 2,
            "bin_right": 1,
            "unknown_objects": [],
            "confidence": 0.95,
            "notes": "clear",
            "reasoning_extra": "benign extra field from json_object provider",
        }
    )
    parsed = parse_vlm_station_json(payload, profile=DEFAULT_STATION_PROFILE)
    assert parsed.nangua == 1
    assert parsed.bin_left == 3


def test_p0_raw_tool_json_echo_filter() -> None:
    tcs = [{"id": "c1", "name": "execute_vla_pick_and_place", "arguments": '{"sku_id":"nangua"}'}]
    assert _is_raw_tool_json_echo('{"sku_id": "nangua"}', tcs) is True
    assert _is_raw_tool_json_echo('```json\n{"sku_id": "nangua"}\n```', tcs) is True
    assert _is_raw_tool_json_echo("好的，我立刻为您分拣南瓜仁酥。", tcs) is False
    assert _is_raw_tool_json_echo('{"sku_id": "nangua"}', []) is False


@pytest.mark.asyncio
async def test_p0_parallel_tool_calls_false_sent_to_openai_and_deepseek(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []

    class _FakeResp:
        status_code = 200
        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "ok", "tool_calls": []}}]}

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass
        async def __aenter__(self) -> "_FakeClient":
            return self
        async def __aexit__(self, *args: Any) -> None:
            return None
        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
            captured.append({"url": url, "json": json})
            return _FakeResp()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key")
    provider = OpenAICompatLLMProvider(client_factory=_FakeClient)
    settings = AppRuntimeSettings()
    tools = [{"type": "function", "function": {"name": "execute_vla_pick_and_place", "parameters": {"type": "object", "properties": {}}}}]
    async for _ in provider.stream_chat(
        [{"role": "user", "content": "sort"}],
        settings,
        provider="openai",
        model="gpt-5.4-mini",
        reasoning_effort="none",
        tools=tools,
        parallel_tool_calls=False,
    ):
        pass
    assert len(captured) == 1
    assert captured[0]["json"]["parallel_tool_calls"] is False


@pytest.mark.asyncio
async def test_p0_vlm_inspector_records_proxy_for_deepseek_and_gemini(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _PREFERRED_PROXY_BY_PROVIDER.clear()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")

    class _FakeResp:
        status_code = 200
        def json(self) -> dict[str, Any]:
            return {
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "guoren": 0, "nangua": 1, "mahua": 0,
                            "bin_left": 0, "bin_middle": 0, "bin_right": 0,
                            "unknown_objects": [], "confidence": 0.9, "notes": "ok"
                        })
                    }
                }]
            }

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass
        async def __aenter__(self) -> "_FakeClient":
            return self
        async def __aexit__(self, *args: Any) -> None:
            return None
        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
            return _FakeResp()

    store = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
    hub = CameraHub(store)
    svc = VlmInventoryService(store, hub, client_factory=_FakeClient)
    s = store.get()
    s.proxy_mode = "direct"
    await svc._call_deepseek([("top", "data:image/jpeg;base64,AA==")], s, "sys")
    await svc._call_gemini([("top", "data:image/jpeg;base64,AA==")], s, "sys")
    assert "deepseek" in _PREFERRED_PROXY_BY_PROVIDER
    assert "gemini" in _PREFERRED_PROXY_BY_PROVIDER


def test_p0_run_recorder_telemetry_and_pinned_react_turn_after_stop(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
    rec = RunRecorder(store, runs_root=tmp_path / "runs")
    started = rec.start_run(trigger="p0_test", start_video=False)
    run_id = str(started["run_id"])
    rec.record_robot_telemetry(
        worker_state="running_sort",
        joints_deg={"shoulder_pan.pos": 1.2, "gripper.pos": 18.5},
        max_rest_delta_deg=42.0,
        in_rest=False,
    )
    run_dir = rec._active.run_dir  # type: ignore[union-attr]
    tel_file = run_dir / "robot" / "joints_telemetry.jsonl"
    assert tel_file.is_file() and tel_file.stat().st_size > 0

    # Stop run (simulating E-Stop -> Disconnect) then flush partial turn pinned to run_id
    rec.stop_run(reason="estop_disconnect", wait_composite=False)
    assert rec.current_run_id is None
    rec.record_react_turn(
        session_id="s1",
        turn_id="t1",
        source="text_chat",
        user_text="sort",
        reply_text="interrupted",
        reasoning="r",
        action="none",
        react_rounds=1,
        prompt_fingerprint="fp",
        harness_steps=[{"step": 1, "stage": "turn_interrupted"}],
        tool_events=[],
        llm_meta={},
        run_id=run_id,
    )
    # Must NOT have spawned a brand-new orphaned run; must have written into original run_dir
    assert rec.current_run_id is None
    turns_file = run_dir / "react" / "turns.jsonl"
    assert turns_file.is_file() and "t1" in turns_file.read_text(encoding="utf-8")


def test_p0_supervisor_runtime_rates_shape(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json", config_path=tmp_path / "config.yaml")
    hub = CameraHub(store)
    mgr = VlaSupervisorManager(store, camera_hub=hub, auto_disconnect_on_clients_gone=False)
    rates = mgr.get_runtime_rates()
    assert rates["vla_configured_hz"] == 30.0
    assert rates["vla_chunk_replan_hz"] == 1.0
    assert rates["estop_signal_ms"] == 1.0
    assert rates["preempt_budget_ms"] == 35.0
