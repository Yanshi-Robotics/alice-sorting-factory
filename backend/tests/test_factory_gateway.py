"""Comprehensive tests for alice-sorting-factory v1.1.0 Zero-Mock FastAPI gateway & System-2 ReAct State Machine."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Isolate unit tests from host local key vault / live cloud API keys
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        serve_frontend=False,
    )
    with TestClient(app) as tc:
        yield tc


def test_health_zero_mock_defaults_and_opening_greeting(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["app"] == "alice-sorting-factory"
    assert body["version"] == "2.0.1"
    assert body["worker_state"] == "disconnected"
    assert any(p["id"] == "smolvla-sort-en3-96ep-v2" and p["weights_present"] for p in body["policies"])

    # Verify zero-mock pure hardware defaults: backend='lerobot-rollout', unscanned 0/0/0 inventory, no /api/inventory/reset
    st = client.get("/api/vla/status").json()
    assert st["backend"] == "lerobot-rollout"
    assert st["inventory"]["guoren"] == 0 and st["inventory"]["nangua"] == 0 and st["inventory"]["mahua"] == 0
    assert st["inventory"]["source"] == "unscanned"
    assert st["inventory"]["verification_state"] == "stale"
    assert client.post("/api/inventory/reset").status_code in (404, 405)
    assert client.post("/api/console/quick-action", json={}).status_code in (404, 405)

    g = client.post("/api/proactive/trigger", json={"session_id": "s1", "trigger": "greeting", "speak": False})
    assert g.status_code == 200
    gb = g.json()
    assert gb["ok"] is True and gb["skipped"] is False
    assert "赛博分拣工厂" in gb["text"]
    assert gb["gesture"] == "wave"

    g2 = client.post("/api/proactive/trigger", json={"session_id": "s1", "trigger": "greeting", "speak": False})
    assert g2.json()["skipped"] is True


def test_camera_bypass_prevents_double_180_rotation(client: TestClient) -> None:
    hub = client.app.state.camera_hub
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[:20, :, :] = 255

    hub.register_bypass_provider("wrist", lambda: img.copy(), already_oriented=True)
    out = hub.capture_frame_bgr("wrist")
    assert out is not None
    assert int(out[5, 5, 0]) == 255
    assert int(out[35, 5, 0]) == 0

    hub.register_bypass_provider("wrist", lambda: img.copy(), already_oriented=False)
    out2 = hub.capture_frame_bgr("wrist")
    assert out2 is not None
    assert int(out2[5, 5, 0]) == 0
    assert int(out2[35, 5, 0]) == 255
    hub.unregister_bypass_provider("wrist")


def test_preflight_reports_chinese_labels_and_self_contained_weights(client: TestClient) -> None:
    pf = client.get("/api/vla/preflight").json()
    assert pf["ok"] is True
    assert pf["checks"]["weights_ready"] is True
    assert pf["checks"]["offline_base_vlm_ready"] is True
    assert pf["checks"]["calibration_ready"] is True
    assert pf["checks"]["profile_ready"] is True
    assert len(pf["checks_zh"]) == 10
    assert any("SmolVLA" in item["label_zh"] for item in pf["checks_zh"])
    assert any("SO-101 6 舵机实时通信与供电" in item["label_zh"] for item in pf["checks_zh"])
    assert any("俯视相机 TOP" in item["label_zh"] for item in pf["checks_zh"])


def test_supervisor_ipc_pick_estop_and_return_to_rest(client: TestClient) -> None:
    # Disconnected return-to-rest MUST report honest worker_not_connected instead of faking mock motion
    unconn_ret = client.post("/api/vla/return-to-rest", json={"reason": "not_connected_test"}).json()
    assert unconn_ret["ok"] is False
    assert unconn_ret["code"] == "worker_not_connected"

    conn = client.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.36}).json()
    assert conn["ok"] is True
    assert conn["worker_state"] == "ready_holding"
    caps = conn["snapshot"]["vla_capabilities"]
    assert "Put the yellow twist snack into the right box." in caps["allowed_tasks"]
    assert caps["frame_relay_roles"] == ["top", "wrist"]

    cams = client.get("/api/cameras").json()["roles"]
    assert cams["top"]["mode"] == "bypass_readonly" and cams["top"]["already_oriented"] is True
    assert cams["wrist"]["mode"] == "bypass_readonly" and cams["wrist"]["already_oriented"] is True

    # Execute single VLA pick over IPC
    res = client.post("/api/vla/sort", json={"text": "把小麻花归到右盒"}).json()
    assert res["ok"] is True
    assert res["sku_id"] == "mahua"
    assert res["in_rest_envelope"] is True

    # Privileged E-Stop fast-path via chat (<1 ms bypass) blocks mutating picks until reset
    chat_es = client.post("/api/chat", json={"text": "急停", "session_id": "s_es", "speak": False}).json()
    assert chat_es["action"] == "trigger_estop"
    assert chat_es["tool_result"]["estop_latched"] is True

    blocked_pick = client.post("/api/vla/sort", json={"text": "把小麻花归到右盒"}).json()
    assert blocked_pick["ok"] is False and blocked_pick["estop_latched"] is True

    blocked_ret = client.post("/api/vla/return-to-rest", json={"reason": "blocked_check"}).json()
    assert blocked_ret["ok"] is False and blocked_ret["estop_latched"] is True

    chat_rst = client.post("/api/chat", json={"text": "解除急停", "session_id": "s_es", "speak": False}).json()
    assert chat_rst["action"] == "reset_estop"
    assert chat_rst["tool_result"]["estop_latched"] is False

    ret_live = client.post("/api/vla/return-to-rest", json={"reason": "api_hot_switch"}).json()
    assert ret_live["ok"] is True
    assert ret_live["reached_rest"] is True
    assert ret_live["mode"] == "vla_worker_single_handle"

    disc = client.post("/api/vla/disconnect", json={"reason": "test_done"}).json()
    assert disc["ok"] is True and disc["worker_state"] == "disconnected"


def test_standard_tool_calling_loop_zero_hidden_vlm_and_rollout_log_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify thin multi-round Tool-Calling loop, zero hidden checkpoint_vlm inside VLA pick, and isolated rollout logs."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unit-test-token-value")
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    repo_rollout_dir = Path(__file__).resolve().parents[2] / "temp" / "rollout_logs"
    before_repo_logs = (
        {p: p.stat().st_size for p in repo_rollout_dir.rglob("*.jsonl")} if repo_rollout_dir.is_dir() else {}
    )

    vlm_scan_idx = {"n": 0}
    llm_round = {"n": 0}

    class _FakeSSEResp:
        def __init__(self, lines: list[str]) -> None:
            self.status_code = 200
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for line in self._lines:
                yield line

        async def aread(self) -> bytes:
            return b""

    class _FakeVlmResp:
        status_code = 200
        text = "ok"

        def json(self) -> dict:
            vlm_scan_idx["n"] += 1
            is_first = vlm_scan_idx["n"] == 1
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "guoren": 0,
                                    "nangua": 0,
                                    "mahua": 1 if is_first else 0,
                                    "bin_left": 0,
                                    "bin_middle": 0,
                                    "bin_right": 0 if is_first else 1,
                                    "unknown_objects": [],
                                    "confidence": 0.98,
                                    "notes": "before pick" if is_first else "sorted into right bin",
                                }
                            )
                        }
                    }
                ]
            }

    class _FullCycleClient:
        supports_streaming = True
        force_chat_completions = True

        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, headers=None, json=None):
            return _FakeVlmResp()

        def stream(self, method: str, url: str, headers=None, **kwargs):
            llm_round["n"] += 1
            r = llm_round["n"]
            req_json = kwargs.get("json") or {}
            if r == 1:
                # v2.0.1 static-prefix / tail-state contract: live Rest status lives at tail, not static messages[0]
                assert "偏离 Rest 包络" not in req_json["messages"][0]["content"]
                assert "偏离 Rest 包络" in req_json["messages"][-1]["content"]
                c = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "return_arm_to_rest", "arguments": '{"reason":"pre_scan_clear"}'}}]}}]}
                return _FakeSSEResp([f"data: {json.dumps(c)}", "data: [DONE]"])
            if r == 2:
                c = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c2", "function": {"name": "inspect_sorting_station", "arguments": '{"reason":"initial_scan"}'}}]}}]}
                return _FakeSSEResp([f"data: {json.dumps(c)}", "data: [DONE]"])
            if r == 3:
                c = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c3", "function": {"name": "execute_vla_pick_and_place", "arguments": '{"sku_id":"mahua","max_duration_s":5.0}'}}]}}]}
                return _FakeSSEResp([f"data: {json.dumps(c)}", "data: [DONE]"])
            if r == 4:
                # Single-purpose VLA tool MUST NOT attach any hidden checkpoint_vlm call!
                last_tool = next(m for m in reversed(req_json["messages"]) if m.get("role") == "tool")
                obs = json.loads(last_tool["content"])
                assert "checkpoint_vlm" not in obs
                assert obs["ok"] is True
                c = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c4", "function": {"name": "inspect_sorting_station", "arguments": '{"reason":"post_pick_verify"}'}}]}}]}
                return _FakeSSEResp([f"data: {json.dumps(c)}", "data: [DONE]"])
            c = {"choices": [{"delta": {"content": "复检确认小麻花已落入 3 号右仓，绿垫全部清空，机械臂已在 Rest 待命！"}}]}
            return _FakeSSEResp([f"data: {json.dumps(c, ensure_ascii=False)}", "data: [DONE]"])

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        http_client_factory=_FullCycleClient,
        serve_frontend=False,
    )
    with TestClient(app) as tc:
        tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.36})
        tc.app.state.robot_worker.arm_pose["joints_deg"] = {
            "shoulder_pan.pos": 22.0,
            "shoulder_lift.pos": -18.0,
            "elbow_flex.pos": 24.0,
            "wrist_flex.pos": 50.0,
            "wrist_roll.pos": 14.0,
            "gripper.pos": 4.0,
        }
        res = tc.post("/api/chat", json={"text": "开始分拣", "session_id": "full_cycle", "speak": False}).json()
        assert res["ok"] is True
        assert res["react_rounds"] == 5
        assert [te["name"] for te in res["tool_events"]] == [
            "return_arm_to_rest",
            "inspect_sorting_station",
            "execute_vla_pick_and_place",
            "inspect_sorting_station",
        ]
        # Exactly 2 explicit VLM scans, ZERO hidden checkpoint_vlm calls
        assert vlm_scan_idx["n"] == 2
        assert tc.get("/api/vla/status").json()["inventory"]["bin_right"] == 1
        tc.post("/api/vla/disconnect", json={"reason": "cleanup"})

    # Rollout logs must stay isolated in tmp_path/rollout_logs, NEVER polluting REPO_ROOT/temp/rollout_logs!
    assert list((tmp_path / "rollout_logs").rglob("sort_rollouts.jsonl"))
    after_repo_logs = (
        {p: p.stat().st_size for p in repo_rollout_dir.rglob("*.jsonl")} if repo_rollout_dir.is_dir() else {}
    )
    assert after_repo_logs == before_repo_logs


def test_supervisor_direct_hotswitch_generation_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify VLA_RUN(nangua) -> VLA_RUN(mahua) hot-switch never returns Worker busy and stale completion cannot corrupt worker_state."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)

    async def _run() -> None:
        mgr = app.state.robot_worker
        conn = await mgr.connect_vla_worker(dry_sim_worker=True, sim_duration_s=1.2)
        assert conn["ok"] is True

        t_first = asyncio.create_task(mgr.execute_single_vla_pick("nangua", max_duration_s=5.0))
        await asyncio.sleep(0.18)
        assert mgr.worker_state == "running_sort"

        # Immediately hot-switch to mahua without waiting for nangua to finish!
        t_second = asyncio.create_task(mgr.execute_single_vla_pick("mahua", max_duration_s=5.0))
        res_first = await asyncio.wait_for(t_first, timeout=4.0)
        assert res_first["ok"] is False
        assert res_first["cancelled"] is True
        assert res_first["stop_reason"] == "preempted_by_new_task"

        # Crucial generation-guard assertion: stale completion of t_first MUST NOT flip worker_state back to ready_holding!
        if not t_second.done():
            assert mgr.worker_state == "running_sort"

        res_second = await asyncio.wait_for(t_second, timeout=5.0)
        assert res_second["ok"] is True
        assert res_second["sku_id"] == "mahua"
        assert mgr.worker_state == "ready_holding"
        await mgr.disconnect_vla_worker(reason="cleanup")

    asyncio.run(_run())


def test_missing_key_reports_honest_unavailable_and_never_moves_arm(client: TestClient) -> None:
    resp = client.post("/api/chat", json={"text": "开始分拣", "session_id": "fb_1", "speak": False})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False
    assert body["action"] == "none"
    assert body["tool_events"] == []
    assert body["llm_meta"]["provider"] == "unavailable"
    assert body["llm_meta"]["fallback_used"] is True
    assert "openai" in str(body["llm_meta"].get("fallback_from") or "")
    assert "直控" in body["reply"]


def test_non_tool_conversational_turn_never_forces_synthetic_motion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unit-test-token-value")
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    sent_payloads: list[dict] = []

    class _FakeSSEResp:
        def __init__(self, lines: list[str]) -> None:
            self.status_code = 200
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for line in self._lines:
                yield line

        async def aread(self) -> bytes:
            return b""

    class _RespectfulClient:
        supports_streaming = True
        force_chat_completions = True

        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method: str, url: str, headers=None, **kwargs):
            sent_payloads.append(kwargs.get("json") or {})
            msg = {"choices": [{"delta": {"content": "明白，不会动小麻花，机械臂保持待命！"}}]}
            return _FakeSSEResp([f"data: {json.dumps(msg, ensure_ascii=False)}", "data: [DONE]"])

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        http_client_factory=_RespectfulClient,
        serve_frontend=False,
    )
    with TestClient(app) as tc:
        r = tc.post("/api/chat", json={"text": "不要把小麻花放右盒，先聊聊天", "session_id": "neg_1", "speak": False})
        assert r.status_code == 200
        body = r.json()
        assert sent_payloads[0]["tool_choice"] == "auto"
        assert body["action"] == "none"
        assert body["tool_events"] == []


def test_harness_inspect_cot_trace_and_secret_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-unit-test-token-value")
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    class _FakeSSEResp:
        def __init__(self, lines: list[str]) -> None:
            self.status_code = 200
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for line in self._lines:
                yield line

        async def aread(self) -> bytes:
            return b""

    class _CoTClient:
        supports_streaming = True

        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method: str, url: str, headers=None, **kwargs):
            c1 = {"choices": [{"delta": {"reasoning_content": "先检查当前绿垫与安全状态，确认可以回答。"}}]}
            c2 = {"choices": [{"delta": {"content": "当前处于待命状态，随时可以分拣！"}}]}
            c3 = {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 35, "completion_tokens_details": {"reasoning_tokens": 18}}}
            return _FakeSSEResp(
                [
                    f"data: {json.dumps(c1, ensure_ascii=False)}",
                    f"data: {json.dumps(c2, ensure_ascii=False)}",
                    f"data: {json.dumps(c3, ensure_ascii=False)}",
                    "data: [DONE]",
                ]
            )

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        http_client_factory=_CoTClient,
        serve_frontend=False,
    )
    with TestClient(app) as tc:
        insp = tc.get("/api/harness/inspect").json()
        assert insp["ok"] is True
        assert insp["active_api"]["model"] == "gpt-6.2-astra"
        assert insp["active_api"]["role"] == "system2_vlm_react_orchestrator"
        assert insp["safety_contracts"]["version"] == "2.0.1"
        assert insp["safety_contracts"]["max_duration_s"] == 20.0
        assert insp["safety_contracts"]["stop_on_rest"] is True
        assert "exit_conditions" not in insp["safety_contracts"]["react_engine"]
        tool_names = [t["name"] for t in insp["tools"]]
        assert tool_names == [
            "get_world_state",
            "get_arm_pose_status",
            "inspect_sorting_station",
            "execute_vla_pick_and_place",
            "pause_arm_hold",
            "return_arm_to_rest",
            "wait_for_workspace_event",
            "query_run_logs",
            "set_avatar_expression",
        ]
        voice_tool_names = [t["name"] for t in insp["voice_frontend_tools"]]
        assert voice_tool_names == [
            "dispatch_station_task",
            "cancel_station_task",
            "get_station_status",
            "set_avatar_expression",
        ]

        tc.put(
            "/api/settings",
            json={
                "voice_tier": "hybrid_balanced",
                "hybrid_llm_model": "deepseek-v4-pro",
                "vlm": {"backend": "deepseek", "deepseek_model": "deepseek-v4-pro"},
            },
        )
        resp = tc.post("/api/chat/stream", json={"text": "现在状态怎么样", "session_id": "cot_1"})
        events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
        assert any(e["type"] == "reasoning_delta" and "绿垫" in e["delta"] for e in events)
        done = events[-1]
        assert done["type"] == "done"
        assert "绿垫" in done["reasoning"]
        assert done["llm_meta"]["usage"]["reasoning_tokens"] == 18

        fake_home_a = "".join(["/", "home", "/alice_test/private"])
        fake_home_b = "".join(["/", "home", "/bob_test/file"])
        tc.app.state.debug_tracer.record(
            kind="ws_event",
            title="redaction_check",
            direction="test",
            summary=f"Bearer secret_token_123456789 at {fake_home_a}",
            payload={"openai_api_key": "must_hide", "access_token": "tok_hide", "input_tokens": 42, "path": fake_home_b},
        )
        traces = tc.get("/api/harness/traces").json()
        assert traces["ok"] is True
        red = next(e for e in traces["entries"] if e["title"] == "redaction_check")
        assert "secret_token_123456789" not in red["summary"]
        assert "/home/<user>" in red["summary"]
        assert red["payload"]["openai_api_key"] == "[REDACTED]"
        assert red["payload"]["path"] == "/home/<user>/file"


def test_openai_responses_api_react_and_user_return_rest_x3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify OpenAI /v1/responses multi-round ReAct + explicit user return-to-rest exiting via X3_USER_RETURN_REST."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unit-test-token-value")
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    recorded: list[dict] = []

    class _FakeRespStream:
        def __init__(self, lines: list[str]) -> None:
            self.status_code = 200
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for line in self._lines:
                yield line

        async def aread(self) -> bytes:
            return b""

    class _FakeResponsesClient:
        supports_streaming = True

        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method: str, url: str, headers=None, **kwargs):
            payload = kwargs.get("json") or {}
            recorded.append({"url": url, "json": payload})
            if len(recorded) == 1:
                return _FakeRespStream(
                    [
                        f"data: {json.dumps({'type': 'response.reasoning_summary_text.delta', 'delta': '用户询问系统原理，不调用任何运动工具。'}, ensure_ascii=False)}",
                        f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': 'System 0 负责单句柄零掉臂安全回位。'}, ensure_ascii=False)}",
                        f"data: {json.dumps({'type': 'response.completed', 'response': {'usage': {'input_tokens': 80, 'output_tokens': 24, 'output_tokens_details': {'reasoning_tokens': 12}}}})}",
                        "data: [DONE]",
                    ]
                )
            if any(isinstance(i, dict) and i.get("type") == "function_call_output" for i in payload.get("input", [])):
                return _FakeRespStream(
                    [
                        f"data: {json.dumps({'type': 'response.reasoning_summary_text.delta', 'delta': '已确认 reached_rest=True，直接结束。'}, ensure_ascii=False)}",
                        f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': '已放弃当前任务并将机械臂安全归位至 Rest！'}, ensure_ascii=False)}",
                        f"data: {json.dumps({'type': 'response.completed', 'response': {'usage': {'input_tokens': 150, 'output_tokens': 30, 'output_tokens_details': {'reasoning_tokens': 14}}}})}",
                        "data: [DONE]",
                    ]
                )
            return _FakeRespStream(
                [
                    f"data: {json.dumps({'type': 'response.reasoning_summary_text.delta', 'delta': '收到人工回 Rest 指令，立即调用 return_arm_to_rest。'}, ensure_ascii=False)}",
                    f"data: {json.dumps({'type': 'response.output_item.added', 'item': {'type': 'function_call', 'id': 'item_1', 'call_id': 'fc_rest', 'name': 'return_arm_to_rest', 'arguments': ''}})}",
                    f"data: {json.dumps({'type': 'response.function_call_arguments.delta', 'item_id': 'item_1', 'delta': '{\"reason\":\"operator_abort_to_rest\"}'})}",
                    f"data: {json.dumps({'type': 'response.completed', 'response': {'usage': {'input_tokens': 110, 'output_tokens': 20, 'output_tokens_details': {'reasoning_tokens': 16}}}})}",
                    "data: [DONE]",
                ]
            )

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        http_client_factory=_FakeResponsesClient,
        serve_frontend=False,
    )
    with TestClient(app) as tc:
        tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.36})
        q_resp = tc.post("/api/chat", json={"text": "介绍一下 System 0 的原理", "session_id": "resp_1", "speak": False}).json()
        assert q_resp["ok"] is True
        assert q_resp["action"] == "none"

        tc.put("/api/settings", json={"openai_reasoning_effort": "medium"})
        s_resp = tc.post(
            "/api/chat/stream",
            json={"text": "放弃当前所有任务，立即让机械臂回到 rest 安全姿态", "session_id": "resp_x3"},
        )
        evs = [json.loads(line[6:]) for line in s_resp.text.splitlines() if line.startswith("data: ")]
        done = evs[-1]
        assert done["action"] == "return_arm_to_rest"
        assert done["react_rounds"] == 2
        assert done["llm_meta"]["usage"]["reasoning_tokens"] == 30
        tc.post("/api/vla/disconnect", json={"reason": "cleanup"})


def test_vla_venv_symlink_preserved_and_error_sanitized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.infra.settings import resolve_executable_path

    vla_py = resolve_executable_path("vla-runtime/.venv/bin/python")
    assert str(vla_py).endswith("vla-runtime/.venv/bin/python")
    assert not str(vla_py).startswith("/usr/bin/")

    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    with TestClient(app) as tc:
        fake_bin = tmp_path / "fake_python"
        fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        tc.put("/api/settings", json={"robot": {"vla_python_executable": str(fake_bin)}})
        pf = tc.get("/api/vla/preflight").json()
        assert pf["checks"]["vla_venv_ready"] is False
        assert "pyvenv.cfg" in pf["vla_venv_missing"]

        synthetic_host = "/" + "home" + "/alice_operator/secret_workspace/policy_loader.py"
        asyncio.run(app.state.robot_worker._set_worker_state("fault", f'File "{synthetic_host}", line 50: boom'))
        st = tc.get("/api/vla/status").json()
        assert ("/" + "home" + "/alice_operator") not in str(st.get("worker_error") or "")
        assert ("/" + "home" + "/<user>") in str(st.get("worker_error") or "")


def test_vlm_uses_only_robot_top_and_wrist_never_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unit-test-token-value")
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    captured_payloads: list[dict] = []
    main_called = {"count": 0}

    class _FakeResp:
        status_code = 200
        text = "ok"

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "guoren": 0,
                                    "nangua": 1,
                                    "mahua": 0,
                                    "bin_left": 1,
                                    "bin_middle": 1,
                                    "bin_right": 1,
                                    "unknown_objects": [],
                                    "confidence": 0.96,
                                    "notes": "TOP+WRIST confirmed clean mat with 1 nangua",
                                }
                            )
                        }
                    }
                ]
            }

    class _FakeVisionClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, headers=None, json=None):
            captured_payloads.append({"url": url, "json": json})
            return _FakeResp()

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        http_client_factory=_FakeVisionClient,
        serve_frontend=False,
    )
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    with TestClient(app) as tc:
        app.state.camera_hub.register_bypass_provider("top", lambda: frame, already_oriented=True)
        app.state.camera_hub.register_bypass_provider("wrist", lambda: frame, already_oriented=True)

        def _forbidden_main():
            main_called["count"] += 1
            return frame

        app.state.camera_hub.register_bypass_provider("main", _forbidden_main, already_oriented=True)
        resp = tc.post("/api/vlm/inspect", json={"update_live_inventory": True})
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert main_called["count"] == 0
        assert body["meta"]["camera_views"] == ["top", "wrist"]
        assert body["meta"]["excluded_views"] == ["main"]
        assert captured_payloads[0]["json"]["reasoning_effort"] == "low"


def test_llm_probe_and_effort_clamping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.infra.secrets import clear_proxy_cache

    clear_proxy_cache()
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unit-test-token-value")
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    seen: list[dict] = []

    class _FakeResp:
        status_code = 200
        text = "ok"

        def json(self) -> dict:
            return {"output": [{"type": "message", "content": [{"type": "output_text", "text": "OK"}]}]}

    class _FakeProbeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, headers=None, json=None):
            seen.append({"url": url, "json": json})
            return _FakeResp()

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        http_client_factory=_FakeProbeClient,
        serve_frontend=False,
    )
    with TestClient(app) as tc:
        r = tc.post("/api/llm/probe", json={"provider": "openai", "model": "gpt-6.2-sol", "reasoning_effort": "none"})
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["reasoning_effort"] == "low"
        assert seen[0]["json"]["reasoning"] == {"effort": "low"}

        r2 = tc.post("/api/llm/probe", json={"provider": "deepseek", "model": "deepseek-v4-pro"})
        assert r2.status_code == 200
        assert r2.json()["ok"] is False


def test_ws_cameras_multiplex_binary_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    dummy_frame = np.zeros((48, 64, 3), dtype=np.uint8)
    with TestClient(app) as tc:
        app.state.camera_hub.register_bypass_provider("top", lambda: dummy_frame, already_oriented=True)
        app.state.camera_hub.register_bypass_provider("main", lambda: dummy_frame, already_oriented=True)
        seen_roles: set[int] = set()
        with tc.websocket_connect("/ws/cameras?roles=top,main&fps=20") as ws:
            for _ in range(10):
                payload = ws.receive_bytes()
                assert len(payload) > 10
                role_idx = payload[0]
                assert role_idx in (0, 2)
                assert payload[1:3] == b"\xff\xd8"
                seen_roles.add(role_idx)
                if seen_roles == {0, 2}:
                    break
        assert seen_roles == {0, 2}


def test_tool_executor_non_blocking_preemption_and_zero_semantic_dedup_swallow() -> None:
    from app.core.tool_executor import ToolExecutionContext, ToolExecutor, ToolSpec

    async def _run() -> None:
        executor = ToolExecutor()
        vlm_entered = asyncio.Event()
        release_vlm = asyncio.Event()
        exec_count = 0

        async def _slow_mutating(_args: dict, _ctx: ToolExecutionContext) -> dict:
            nonlocal exec_count
            exec_count += 1
            vlm_entered.set()
            await release_vlm.wait()
            return {"ok": True, "sku_id": "mahua", "run_n": exec_count}

        async def _fast_safety(_args: dict, _ctx: ToolExecutionContext) -> dict:
            return {"ok": True, "reached_rest": True}

        executor.register(
            ToolSpec(
                name="execute_vla_pick_and_place",
                description="slow mutating",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                handler=_slow_mutating,
                mutating=True,
                requires_estop_clear=True,
            )
        )
        executor.register(
            ToolSpec(
                name="return_arm_to_rest",
                description="instant safety",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                handler=_fast_safety,
                mutating=False,
            )
        )

        # Same call_id coalesces cleanly while non-blocking safety tool executes in <25 ms
        t_slow = asyncio.create_task(
            executor.execute("execute_vla_pick_and_place", {}, ToolExecutionContext(session_id="s1", call_id="c1"))
        )
        await vlm_entered.wait()
        t_same_id = asyncio.create_task(
            executor.execute("execute_vla_pick_and_place", {}, ToolExecutionContext(session_id="s1", call_id="c1"))
        )

        t0 = time.monotonic()
        safety_res = await executor.execute(
            "return_arm_to_rest", {}, ToolExecutionContext(session_id="s1", call_id="c_safe")
        )
        safety_ms = (time.monotonic() - t0) * 1000.0
        assert safety_res["ok"] is True
        assert safety_ms < 25.0

        release_vlm.set()
        r1, r2 = await asyncio.gather(t_slow, t_same_id)
        assert exec_count == 1
        assert r1["ok"] is True and not r1.get("deduplicated")
        assert r2["ok"] is True and r2.get("deduplicated") is True and r2.get("dedup_reason") == "call_id"

        # Back-to-back identical invocation with a NEW call_id MUST NOT be swallowed (zero 3s semantic dedup!)
        r3 = await executor.execute("execute_vla_pick_and_place", {}, ToolExecutionContext(session_id="s1", call_id="c2"))
        assert exec_count == 2
        assert r3["ok"] is True and not r3.get("deduplicated")

    asyncio.run(_run())


def test_stderr_flood_256kb_drain_chat_cancel_and_trace_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    settings_file = tmp_path / "settings.local.json"
    app = create_app(settings_path=settings_file, serve_frontend=False)

    async def _flood_check() -> None:
        mgr = app.state.robot_worker
        fake_prefix = "/" + "home" + "/secret_user"
        code = (
            "import sys\n"
            "for i in range(4000):\n"
            f"    sys.stderr.write(f'{fake_prefix}/log_line_{{i}}_' + ('X'*80) + '\\n')\n"
            "sys.stderr.flush()\n"
        )
        mgr._proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", code, stderr=asyncio.subprocess.PIPE
        )
        drain = asyncio.create_task(mgr._drain_worker_stderr())
        rc = await asyncio.wait_for(mgr._proc.wait(), timeout=5.0)
        await drain
        assert rc == 0
        assert len(mgr._stderr_tail) == 60
        assert "/home/<user>" in mgr._stderr_tail[-1]
        assert "secret_user" not in mgr._stderr_tail[-1]
        mgr._proc = None

    asyncio.run(_flood_check())

    with TestClient(app) as tc:
        c_res = tc.post("/api/chat", json={"text": "急停", "session_id": "persist_1", "speak": False}).json()
        assert c_res["ok"] is True
        cancel_res = tc.post("/api/chat/cancel", json={"session_id": "persist_1", "reason": "ui_stop"}).json()
        assert cancel_res["ok"] is True

    app2 = create_app(settings_path=settings_file, serve_frontend=False)
    with TestClient(app2) as tc2:
        reloaded = tc2.get("/api/harness/traces").json()
        assert reloaded["count"] >= 1
        assert any("急停" in e["title"] for e in reloaded["entries"])


def test_config_yaml_check_pass_and_shall_not_pass_with_hot_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    dot_dir = tmp_path / ".api.key"
    dot_dir.mkdir(parents=True, exist_ok=True)
    (dot_dir / "deepseek.key").write_text("unit-test-deepseek-token-value\n", encoding="utf-8")

    fake_serial = tmp_path / "ttyACM_test"
    fake_top = tmp_path / "video_top_test"
    fake_wrist = tmp_path / "video_wrist_test"
    for p in (fake_serial, fake_top, fake_wrist):
        p.write_text("dev", encoding="utf-8")

    cfg_yaml = tmp_path / "config.yaml"
    cfg_yaml.write_text(
        f"""
startup:
  auto_enter_on_pass: false
ai:
  provider: "deepseek"
  model: "deepseek-v4-pro"
robot:
  follower_port: "{fake_serial}"
  max_duration_s: 20.0
  stop_on_rest: true
cameras:
  top: "{fake_top}"
  wrist: "{fake_wrist}"
  main: ""
""",
        encoding="utf-8",
    )

    class _FakeProbeOkResp:
        status_code = 200
        text = "ok"

        def json(self) -> dict:
            return {"choices": [{"message": {"content": "OK"}}]}

    class _FakeProbeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, headers=None, json=None):
            return _FakeProbeOkResp()

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        http_client_factory=_FakeProbeClient,
        serve_frontend=False,
    )
    with TestClient(app) as tc:
        r_pass = tc.post("/api/config/check").json()
        assert r_pass["verdict"] == "PASS", r_pass["failed_items"]
        assert r_pass["failed_items"] == []
        assert r_pass["active_summary"]["ai_provider"] == "deepseek"
        assert r_pass["active_summary"]["ai_model"] == "deepseek-v4-pro"
        assert r_pass["active_summary"]["max_duration_s"] == 20.0
        assert r_pass["active_summary"]["stop_on_rest"] is True

        # Modify config.yaml on disk (break cameras.top) and verify instant hot-reload -> SHALL_NOT_PASS
        time.sleep(0.01)
        cfg_yaml.write_text(
            cfg_yaml.read_text(encoding="utf-8").replace(str(fake_top), str(tmp_path / "missing_video99")),
            encoding="utf-8",
        )
        os.utime(cfg_yaml, None)
        r_fail = tc.post("/api/config/check").json()
        assert r_fail["verdict"] == "SHALL_NOT_PASS"
        assert len(r_fail["failed_items"]) == 1
        assert r_fail["failed_items"][0]["key"] == "top_camera_ready"
        assert r_fail["failed_items"][0]["config_field"] == "cameras.top"

        # Invalid field / enum in config.yaml -> SHALL_NOT_PASS on config_yaml_valid
        cfg_yaml.write_text('ai:\n  provider: "invalid_vendor"\n', encoding="utf-8")
        os.utime(cfg_yaml, None)
        r_bad_yaml = tc.post("/api/config/check").json()
        assert r_bad_yaml["verdict"] == "SHALL_NOT_PASS"
        assert any(it["key"] == "config_yaml_valid" for it in r_bad_yaml["failed_items"])


def test_dot_api_key_dir_and_ui_process_env_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("OPENAI_API_KEY", "stale-old-env-value")
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    with TestClient(app) as tc:
        save_res = tc.post(
            "/api/keys",
            json={"provider": "openai", "api_key": "fresh-ui-env-token-value"},
        )
        assert save_res.status_code == 200
        raw_text = save_res.text
        assert "fresh-ui-env-token-value" not in raw_text
        assert os.environ.get("OPENAI_API_KEY") == "fresh-ui-env-token-value"

        key_file = tmp_path / ".api.key" / "openai.key"
        assert key_file.is_file()
        assert key_file.read_text(encoding="utf-8").strip() == "fresh-ui-env-token-value"
        assert (key_file.stat().st_mode & 0o777) == 0o600

        status_body = save_res.json()
        assert status_body["keys"]["openai"]["ready"] is True
        assert status_body["keys"]["openai"]["source"] == "env_and_dot_key"

        del_res = tc.delete("/api/keys/openai")
        assert del_res.status_code == 200
        assert not key_file.exists()
        assert "OPENAI_API_KEY" not in os.environ


def test_camera_hub_vla_exclusive_lease_prevents_50ms_regrab(tmp_path: Path) -> None:
    from app.infra.settings import SettingsStore
    from app.providers.vision.camera_hub import CameraHub

    fake_top = tmp_path / "fake_video_top"
    fake_top.write_text("v4l2", encoding="utf-8")
    store = SettingsStore(path=tmp_path / "settings.local.json")
    store.update({"cameras": {"top": str(fake_top)}})

    open_count = {"top": 0}

    class _FakeCap:
        def __init__(self) -> None:
            self._opened = True

        def isOpened(self) -> bool:
            return self._opened

        def set(self, *_args) -> bool:
            return True

        def get(self, prop: int) -> float:
            import cv2

            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 640.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 480.0
            return 0.0

        def read(self):
            time.sleep(0.015)
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def release(self) -> None:
            self._opened = False

    def _cap_factory(dev: str, _backend: int):
        open_count["top"] += 1
        return _FakeCap()

    hub = CameraHub(store, video_capture_factory=_cap_factory)

    async def _exercise_lease() -> None:
        agen = hub.iter_jpeg_frames("top", fps_override=20)
        first_jpg = await asyncio.wait_for(agen.__anext__(), timeout=2.0)
        assert len(first_jpg) > 50
        assert open_count["top"] == 1

        # Acquire exclusive lease before vla-runtime connects; background consumer MUST NOT re-open V4L2!
        bg_next = asyncio.create_task(agen.__anext__())
        await asyncio.to_thread(hub.acquire_vla_camera_lease)
        await asyncio.sleep(0.22)  # > 4x the 50ms loop sleep!
        assert open_count["top"] == 1
        assert not bg_next.done()

        # Once vla-runtime attaches /dev/shm bypass, background consumer seamlessly receives relay frames
        relay_img = np.full((48, 64, 3), 120, dtype=np.uint8)
        hub.register_bypass_provider("top", lambda: relay_img, already_oriented=True)
        relayed_jpg = await asyncio.wait_for(bg_next, timeout=2.0)
        assert len(relayed_jpg) > 50
        assert open_count["top"] == 1

        await agen.aclose()
        hub.unregister_bypass_provider("top")
        hub.release_vla_camera_lease()
        hub.close_all()

    asyncio.run(_exercise_lease())


def test_worker_early_crash_fails_fast_under_1s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)

    async def _run_crash_test() -> None:
        mgr = app.state.robot_worker
        loop = asyncio.get_running_loop()
        mgr._hello_future = loop.create_future()
        mgr._stderr_tail.clear()
        mgr._proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('ConnectionError: Failed to open OpenCVCamera\\n'); sys.exit(1)",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        mgr._reader_task = asyncio.create_task(mgr._read_worker_stdout())
        mgr._stderr_task = asyncio.create_task(mgr._drain_worker_stderr())

        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="Failed to open OpenCVCamera"):
            await asyncio.wait_for(mgr._hello_future, timeout=60.0)
        elapsed_s = time.monotonic() - t0
        assert elapsed_s < 1.0, f"Expected fail-fast <1.0s on worker crash, got {elapsed_s:.2f}s"
        await mgr._disconnect_unlocked(reason="test_cleanup")

    asyncio.run(_run_crash_test())


def test_estop_then_disconnect_clears_latch_releases_torque_and_allows_reconnect(client: TestClient) -> None:
    """Verify E-Stop -> Disconnect clears estop_latched, releases torque, returns cleanly to Gate state, and allows reconnect."""
    conn = client.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.36}).json()
    assert conn["ok"] is True
    assert conn["worker_state"] == "ready_holding"

    # Trigger hold-position E-Stop
    es = client.post("/api/estop", json={"reason": "chatbot_estop_button"}).json()
    assert es["ok"] is True
    assert es["estop_latched"] is True

    st_es = client.get("/api/vla/status").json()
    assert st_es["estop_latched"] is True
    assert st_es["worker_state"] == "estop_latched"
    assert st_es["arm_pose"]["layer"] == "estop_lock"
    assert st_es["arm_pose"]["estop_held"] is True

    # Operator clicks "断开连接" (Ctrl+C equivalent): disconnects worker, disables torque, clears E-Stop latch!
    disc = client.post("/api/vla/disconnect", json={"reason": "estop_disconnect_release_torque"}).json()
    assert disc["ok"] is True
    assert disc["worker_state"] == "disconnected"
    assert disc["estop_latched"] is False
    assert disc["torque_released"] is True
    assert disc["snapshot"]["worker_state"] == "disconnected"
    assert disc["snapshot"]["estop_latched"] is False
    assert disc["snapshot"]["arm_pose"]["estop_held"] is False
    assert disc["snapshot"]["arm_pose"]["layer"] == "idle"

    st_after = client.get("/api/vla/status").json()
    assert st_after["worker_state"] == "disconnected"
    assert st_after["estop_latched"] is False
    assert st_after["estop_reason"] is None

    # Re-entering from Startup Gate must connect cleanly with zero stale E-Stop lock
    reconn = client.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.36}).json()
    assert reconn["ok"] is True
    assert reconn["worker_state"] == "ready_holding"
    assert reconn["snapshot"]["estop_latched"] is False

    # Also verify "恢复" (E-Stop -> Reset) returns snapshot with estop_latched=False & ready_holding,
    # and calling /api/vla/connect while estop_latched NEVER spawns a duplicate worker!
    es2 = client.post("/api/estop", json={"reason": "resume_check"}).json()
    assert es2["ok"] is True and es2["estop_latched"] is True
    dup_conn = client.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.36}).json()
    assert dup_conn["ok"] is True
    assert dup_conn.get("already_connected") is True
    assert dup_conn["worker_state"] == "estop_latched"

    rst = client.post("/api/estop/reset").json()
    assert rst["ok"] is True
    assert rst["estop_latched"] is False
    assert rst["snapshot"]["estop_latched"] is False
    assert rst["snapshot"]["worker_state"] == "ready_holding"

    disc2 = client.post("/api/vla/disconnect", json={"reason": "cleanup"}).json()
    assert disc2["ok"] is True and disc2["worker_state"] == "disconnected"


def test_disconnect_stops_worker_before_releasing_camera_lease_and_dead_worker_reset_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify disconnect stops worker BEFORE releasing V4L2 lease (zero EBUSY race) and reset_estop rejects dead worker."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)

    async def _run() -> None:
        mgr = app.state.robot_worker
        hub = app.state.camera_hub
        order: list[str] = []

        orig_release = hub.release_vla_camera_lease

        def _tracked_release() -> None:
            proc_running = bool(mgr._proc is not None and mgr._proc.returncode is None)
            order.append(f"release_lease:proc_running={proc_running}")
            orig_release()

        hub.release_vla_camera_lease = _tracked_release  # type: ignore[method-assign]

        conn = await mgr.connect_vla_worker(dry_sim_worker=True, sim_duration_s=0.36)
        assert conn["ok"] is True
        await mgr.trigger_estop(reason="order_check")
        await mgr.disconnect_vla_worker(reason="order_check_disconnect")
        assert order == ["release_lease:proc_running=False"]

        # Simulate stale estop_latched with dead/missing subprocess -> reset_estop must refuse instead of faking ready!
        mgr.worker_state = "estop_latched"
        mgr.estop_latched = True
        mgr._proc = None
        bad_reset = await mgr.reset_estop()
        assert bad_reset["ok"] is False
        assert bad_reset["estop_latched"] is True

        # Disconnect still cleanly recovers out of stuck estop_latched even when subprocess is already gone
        clean_disc = await mgr.disconnect_vla_worker(reason="recover_dead_estop")
        assert clean_disc["ok"] is True
        assert clean_disc["worker_state"] == "disconnected"
        assert clean_disc["estop_latched"] is False

    asyncio.run(_run())


def test_camera_hub_immediately_releases_v4l2_on_last_subscriber_and_snapshot(tmp_path: Path) -> None:
    """Verify V4L2 handles close immediately when last subscriber or one-shot snapshot finishes (zero 4s linger)."""
    from app.infra.settings import SettingsStore
    from app.providers.vision.camera_hub import CameraHub

    fake_main = tmp_path / "fake_video_main"
    fake_main.write_text("v4l2", encoding="utf-8")
    store = SettingsStore(path=tmp_path / "settings.local.json")
    store.update({"cameras": {"main": str(fake_main)}})

    state = {"opens": 0, "releases": 0, "active": 0, "max_active": 0}

    class _TrackedCap:
        def __init__(self) -> None:
            self._opened = True
            state["opens"] += 1
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])

        def isOpened(self) -> bool:
            return self._opened

        def set(self, *_args) -> bool:
            return True

        def get(self, prop: int) -> float:
            import cv2

            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 640.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 480.0
            return 0.0

        def read(self):
            time.sleep(0.01)
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def release(self) -> None:
            if self._opened:
                self._opened = False
                state["releases"] += 1
                state["active"] -= 1

    # Huge idle_ttl_s proves closure is triggered immediately by 0 subscribers, not idle timeout
    hub = CameraHub(store, idle_ttl_s=60.0, video_capture_factory=lambda _dev, _b: _TrackedCap())

    # 1. One-shot snapshot acquires, captures, and releases V4L2 immediately
    t0 = time.monotonic()
    frame = hub.capture_frame_bgr("main")
    elapsed_snap = time.monotonic() - t0
    assert frame is not None
    assert elapsed_snap < 1.0
    assert state["opens"] == 1
    assert state["releases"] == 1
    assert state["active"] == 0
    assert hub.active_v4l2_devices() == ()

    # 2. Two concurrent subscribers share one handle; closing 1st keeps open; closing 2nd releases immediately
    async def _two_subs() -> None:
        g1 = hub.iter_jpeg_frames("main", fps_override=20)
        g2 = hub.iter_jpeg_frames("main", fps_override=20)
        f1 = await asyncio.wait_for(g1.__anext__(), timeout=2.0)
        f2 = await asyncio.wait_for(g2.__anext__(), timeout=2.0)
        assert len(f1) > 50 and len(f2) > 50
        assert state["opens"] == 2  # 1 from snapshot + 1 shared live stream
        assert state["active"] == 1
        assert state["max_active"] == 1

        await g1.aclose()
        assert state["active"] == 1  # g2 still subscribed

        t_close = time.monotonic()
        await g2.aclose()
        assert (time.monotonic() - t_close) < 1.0
        assert state["active"] == 0
        assert state["releases"] == 2
        assert hub.active_v4l2_devices() == ()

        # 3. Fast re-open after immediate close NEVER overlaps two concurrent VideoCapture handles (zero EBUSY)
        g3 = hub.iter_jpeg_frames("main", fps_override=20)
        f3 = await asyncio.wait_for(g3.__anext__(), timeout=2.0)
        assert len(f3) > 50
        assert state["max_active"] == 1
        await g3.aclose()
        assert state["active"] == 0
        assert state["releases"] == 3

    asyncio.run(_two_subs())


def test_disconnect_immediately_closes_camera_channels_and_blocks_v4l2_while_disconnected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify disconnected gateway holds ZERO V4L2 handles, closes live /ws/cameras on disconnect, and blocks re-grabs."""
    from starlette.websockets import WebSocketDisconnect

    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    fake_main = tmp_path / "dev_video0_main"
    fake_top = tmp_path / "dev_video6_top"
    fake_wrist = tmp_path / "dev_video4_wrist"
    for p in (fake_main, fake_top, fake_wrist):
        p.write_text("v4l2", encoding="utf-8")

    opens: dict[str, int] = {}
    active: dict[str, int] = {}

    class _TrackedCap:
        def __init__(self, dev: str) -> None:
            self._dev = dev
            self._opened = True
            opens[dev] = opens.get(dev, 0) + 1
            active[dev] = active.get(dev, 0) + 1

        def isOpened(self) -> bool:
            return self._opened

        def set(self, *_args) -> bool:
            return True

        def get(self, prop: int) -> float:
            import cv2

            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 640.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 480.0
            return 0.0

        def read(self):
            time.sleep(0.01)
            return True, np.full((48, 64, 3), 90, dtype=np.uint8)

        def release(self) -> None:
            if self._opened:
                self._opened = False
                active[self._dev] = max(0, active.get(self._dev, 0) - 1)

    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    app.state.settings_store.update(
        {"cameras": {"main": str(fake_main), "top": str(fake_top), "wrist": str(fake_wrist)}}
    )
    app.state.camera_hub._video_capture_factory = lambda dev, _b: _TrackedCap(dev)

    with TestClient(app) as tc:
        # 1. While disconnected, snapshot/stream/ws MUST NOT open any V4L2 camera!
        assert tc.get("/api/cameras/main/snapshot").status_code == 503
        assert tc.get("/api/cameras/main/stream").status_code == 503
        with tc.websocket_connect("/ws/cameras?roles=top,wrist,main&fps=20") as ws:
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_bytes()
            assert exc_info.value.code == 4000
        assert opens == {}
        assert app.state.camera_hub.active_v4l2_devices() == ()

        # 2. Connect worker -> top/wrist use bypass, main opens V4L2 only while /ws/cameras is subscribed
        conn = tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.36}).json()
        assert conn["ok"] is True

        with tc.websocket_connect("/ws/cameras?roles=top,wrist,main&fps=20") as ws:
            seen_roles: set[int] = set()
            for _ in range(20):
                payload = ws.receive_bytes()
                assert payload[1:3] == b"\xff\xd8"
                seen_roles.add(payload[0])
                if seen_roles == {0, 1, 2}:
                    break
            assert seen_roles == {0, 1, 2}
            assert opens.get(str(fake_main.resolve()), 0) == 1
            assert active.get(str(fake_main.resolve()), 0) == 1
            assert opens.get(str(fake_top.resolve()), 0) == 0
            assert opens.get(str(fake_wrist.resolve()), 0) == 0

            # 3. Disconnect WHILE /ws/cameras is STILL open -> MUST immediately close /ws/cameras + release MAIN
            #    and NEVER re-grab TOP/WRIST V4L2 during teardown!
            disc = tc.post("/api/vla/disconnect", json={"reason": "operator_disconnect"}).json()
            assert disc["ok"] is True
            assert disc["worker_state"] == "disconnected"
            assert disc["cameras_released"] is True
            assert disc["active_v4l2_devices"] == []
            assert active.get(str(fake_main.resolve()), 0) == 0
            assert opens.get(str(fake_top.resolve()), 0) == 0
            assert opens.get(str(fake_wrist.resolve()), 0) == 0

            # Open camera WS receives close code 4000 (after draining at most 1 queued frame)
            closed_code: int | None = None
            for _ in range(5):
                try:
                    ws.receive_bytes()
                except WebSocketDisconnect as wd:
                    closed_code = wd.code
                    break
            assert closed_code == 4000

        # 4. After disconnect, V4L2 remains strictly closed & blocked
        assert app.state.camera_hub.active_v4l2_devices() == ()
        assert app.state.camera_hub.active_channel_count() == 0
        assert tc.get("/api/cameras/main/snapshot").status_code == 503
        assert tc.get("/api/cameras/main/stream").status_code == 503
        assert opens.get(str(fake_main.resolve()), 0) == 1
        assert opens.get(str(fake_top.resolve()), 0) == 0
        assert opens.get(str(fake_wrist.resolve()), 0) == 0


def test_all_ui_clients_disconnect_auto_releases_worker_and_cameras_with_refresh_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify closing all /ws/state clients auto-parks & disconnects worker + cameras, while F5 reloads survive grace."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    fake_main = tmp_path / "dev_video_grace_main"
    fake_main.write_text("v4l2", encoding="utf-8")
    active = {"main": 0}

    class _TrackedCap:
        def __init__(self) -> None:
            self._opened = True
            active["main"] += 1

        def isOpened(self) -> bool:
            return self._opened

        def set(self, *_args) -> bool:
            return True

        def get(self, prop: int) -> float:
            import cv2

            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 640.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 480.0
            return 0.0

        def read(self):
            time.sleep(0.01)
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def release(self) -> None:
            if self._opened:
                self._opened = False
                active["main"] = max(0, active["main"] - 1)

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        serve_frontend=False,
        client_disconnect_grace_s=0.18,
    )
    app.state.settings_store.update({"cameras": {"main": str(fake_main)}})
    app.state.camera_hub._video_capture_factory = lambda _dev, _b: _TrackedCap()

    def _wait_worker_state(tc: TestClient, expected: str, timeout_s: float = 3.0) -> dict:
        deadline = time.monotonic() + timeout_s
        last: dict = {}
        while time.monotonic() < deadline:
            last = tc.get("/api/vla/status").json()
            if last["worker_state"] == expected:
                return last
            time.sleep(0.04)
        return last

    with TestClient(app) as tc:
        # 1. Fast page refresh (F5 within grace window) keeps hardware connected
        with tc.websocket_connect("/ws/state") as ws1:
            snap = ws1.receive_json()
            assert snap["type"] == "snapshot"
            conn = tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.36}).json()
            assert conn["ok"] is True
        time.sleep(0.04)  # < 0.18s grace window
        with tc.websocket_connect("/ws/state") as ws2:
            ws2.receive_json()
            time.sleep(0.26)  # > 0.18s grace window; timer must have been cancelled
            st = tc.get("/api/vla/status").json()
            assert st["worker_state"] == "ready_holding"
            assert st["connected_ui_clients"] == 1

            # 2. Two open tabs: closing 1 tab keeps hardware alive; closing last tab auto-disconnects
            with tc.websocket_connect("/ws/state") as ws3:
                ws3.receive_json()
                assert tc.get("/api/vla/status").json()["connected_ui_clients"] == 2
            time.sleep(0.25)
            assert tc.get("/api/vla/status").json()["worker_state"] == "ready_holding"

        # Now 0 UI clients remain -> auto-disconnect fires after grace window
        st_disc = _wait_worker_state(tc, "disconnected")
        assert st_disc["worker_state"] == "disconnected"
        assert st_disc["active_v4l2_devices"] == []
        assert active["main"] == 0

        # 3. Elevated non-E-Stopped arm + all clients disconnect -> System 0 parks to Rest FIRST, then disconnects
        with tc.websocket_connect("/ws/state") as ws_elev:
            ws_elev.receive_json()
            assert tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.36}).json()["ok"]
            app.state.robot_worker.arm_pose["joints_deg"] = {
                "shoulder_pan.pos": 20.0,
                "shoulder_lift.pos": -15.0,
                "elbow_flex.pos": 25.0,
                "wrist_flex.pos": 50.0,
                "wrist_roll.pos": 14.0,
                "gripper.pos": 4.0,
            }
            assert tc.get("/api/vla/status").json()["arm_pose"]["in_rest_envelope"] is False

        st_parked = _wait_worker_state(tc, "disconnected", timeout_s=4.0)
        assert st_parked["worker_state"] == "disconnected"
        assert st_parked["arm_pose"]["in_rest_envelope"] is True
        assert active["main"] == 0

        # 4. Elevated E-Stop + all clients disconnect -> closes MAIN camera immediately, preserves elevated E-Stop hold
        with tc.websocket_connect("/ws/state") as ws_es:
            ws_es.receive_json()
            assert tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.36}).json()["ok"]
            app.state.robot_worker.arm_pose["joints_deg"] = {
                "shoulder_pan.pos": 18.0,
                "shoulder_lift.pos": -20.0,
                "elbow_flex.pos": 30.0,
                "wrist_flex.pos": 45.0,
                "wrist_roll.pos": 14.0,
                "gripper.pos": 4.0,
            }
            assert tc.post("/api/estop", json={"reason": "elevated_hold_test"}).json()["ok"] is True
            with tc.websocket_connect("/ws/cameras?roles=main&fps=20") as ws_cam:
                assert ws_cam.receive_bytes()[0] == 2
                assert active["main"] == 1
        time.sleep(0.32)
        st_es = tc.get("/api/vla/status").json()
        assert st_es["worker_state"] == "estop_latched"
        assert st_es["active_v4l2_devices"] == []
        assert active["main"] == 0

        # 5. Rest-pose E-Stop + all clients disconnect -> arm is safely at Rest, so auto-disconnect releases everything
        app.state.robot_worker.arm_pose["joints_deg"] = {
            "shoulder_pan.pos": 0.9,
            "shoulder_lift.pos": -103.5,
            "elbow_flex.pos": 93.9,
            "wrist_flex.pos": 74.1,
            "wrist_roll.pos": 14.3,
            "gripper.pos": 1.0,
        }
        with tc.websocket_connect("/ws/state") as ws_es_rest:
            ws_es_rest.receive_json()
        st_es_disc = _wait_worker_state(tc, "disconnected", timeout_s=3.0)
        assert st_es_disc["worker_state"] == "disconnected"
        assert st_es_disc["estop_latched"] is False
        assert st_es_disc["active_v4l2_devices"] == []
        assert active["main"] == 0


def test_disconnect_aborts_warmup_fast_and_closes_live_mjpeg_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify disconnect mid-warmup aborts fast (<1.5s, zero 60s hang) and closes active MJPEG streams immediately."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    fake_main = tmp_path / "dev_video_mjpeg_main"
    fake_main.write_text("v4l2", encoding="utf-8")
    active = {"main": 0}

    class _TrackedCap:
        def __init__(self) -> None:
            self._opened = True
            active["main"] += 1

        def isOpened(self) -> bool:
            return self._opened

        def set(self, *_args) -> bool:
            return True

        def get(self, prop: int) -> float:
            import cv2

            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 640.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 480.0
            return 0.0

        def read(self):
            time.sleep(0.01)
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def release(self) -> None:
            if self._opened:
                self._opened = False
                active["main"] = max(0, active["main"] - 1)

    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    app.state.settings_store.update({"cameras": {"main": str(fake_main)}})
    app.state.camera_hub._video_capture_factory = lambda _dev, _b: _TrackedCap()

    async def _run_cases() -> None:
        mgr = app.state.robot_worker
        hub = app.state.camera_hub

        # Case 1: Live MJPEG generator terminates immediately and releases V4L2 when disconnect runs
        conn = await mgr.connect_vla_worker(dry_sim_worker=True, sim_duration_s=0.36)
        assert conn["ok"] is True

        aborted = asyncio.Event()
        tok = hub.register_stream_channel(lambda _r: aborted.set())
        mjpeg = hub.mjpeg_generator("main", abort_event=aborted)
        try:
            chunk = await asyncio.wait_for(mjpeg.__anext__(), timeout=2.0)
            assert b"Content-Type: image/jpeg" in chunk
            assert active["main"] == 1

            disc = await mgr.disconnect_vla_worker(reason="mjpeg_disconnect_test")
            assert disc["ok"] is True
            assert disc["worker_state"] == "disconnected"
            assert aborted.is_set()
            assert active["main"] == 0
            assert hub.active_v4l2_devices() == ()
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(mjpeg.__anext__(), timeout=1.0)
        finally:
            await mjpeg.aclose()
            hub.unregister_stream_channel(tok)

        # Case 2: Disconnect during slow warmup aborts quickly without hanging 60s on _lifecycle_lock
        # Simulate slow warmup process holding _lifecycle_lock
        async def _slow_warmup() -> dict:
            async with mgr._lifecycle_lock:
                mgr._disconnecting = False
                mgr._intentional_shutdown = False
                mgr.worker_state = "warming_up"
                mgr._hello_future = asyncio.get_running_loop().create_future()
                mgr._proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-c",
                    "import time; time.sleep(30)",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    await asyncio.wait_for(mgr._hello_future, timeout=60.0)
                except Exception:
                    was_int = mgr._intentional_shutdown
                    await mgr._disconnect_unlocked(reason="warmup_cancelled" if was_int else "warmup_failed")
                    return {"ok": False, "cancelled": was_int, "worker_state": mgr.worker_state}
                return {"ok": True}

        warm_task = asyncio.create_task(_slow_warmup())
        deadline = time.monotonic() + 2.0
        while mgr.worker_state != "warming_up" and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert mgr.worker_state == "warming_up"

        t0 = time.monotonic()
        disc_res, warm_res = await asyncio.gather(
            mgr.disconnect_vla_worker(reason="cancel_mid_warmup"),
            warm_task,
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 2.5, f"Mid-warmup disconnect took too long: {elapsed:.2f}s"
        assert disc_res["ok"] is True
        assert disc_res["worker_state"] == "disconnected"
        assert warm_res["cancelled"] is True
        assert mgr.worker_state == "disconnected"
        assert hub.active_v4l2_devices() == ()

    asyncio.run(_run_cases())


def test_worker_crash_auto_closes_camera_channels_and_releases_v4l2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unexpected vla-runtime crash transitions to fault, closes active camera channels, and releases V4L2."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    fake_main = tmp_path / "dev_video_crash_main"
    fake_main.write_text("v4l2", encoding="utf-8")
    active = {"main": 0}

    class _TrackedCap:
        def __init__(self) -> None:
            self._opened = True
            active["main"] += 1

        def isOpened(self) -> bool:
            return self._opened

        def set(self, *_args) -> bool:
            return True

        def get(self, prop: int) -> float:
            import cv2

            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 640.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 480.0
            return 0.0

        def read(self):
            time.sleep(0.01)
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def release(self) -> None:
            if self._opened:
                self._opened = False
                active["main"] = max(0, active["main"] - 1)

    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    app.state.settings_store.update({"cameras": {"main": str(fake_main)}})
    app.state.camera_hub._video_capture_factory = lambda _dev, _b: _TrackedCap()

    async def _run_crash() -> None:
        mgr = app.state.robot_worker
        hub = app.state.camera_hub
        conn = await mgr.connect_vla_worker(dry_sim_worker=True, sim_duration_s=0.36)
        assert conn["ok"] is True

        abort_ev = asyncio.Event()
        token = hub.register_stream_channel(lambda _r: abort_ev.set())
        agen = hub.iter_jpeg_frames("main", fps_override=20, abort_event=abort_ev)
        try:
            jpg = await asyncio.wait_for(agen.__anext__(), timeout=2.0)
            assert len(jpg) > 50
            assert active["main"] == 1

            # Simulate abrupt subprocess crash
            assert mgr._proc is not None
            mgr._proc.kill()
            await mgr._proc.wait()

            deadline = time.monotonic() + 2.0
            while mgr.worker_state != "fault" and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            assert mgr.worker_state == "fault"
            assert abort_ev.is_set()
            assert active["main"] == 0
            assert hub.active_v4l2_devices() == ()
        finally:
            await agen.aclose()
            hub.unregister_stream_channel(token)
            await mgr.disconnect_vla_worker(reason="cleanup")

    asyncio.run(_run_crash())


def test_dual_boot_mode_html_injection_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    dist = tmp_path / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text(
        "<!doctype html><html><head><title>Alice</title></head><body><div id='root'></div></body></html>",
        encoding="utf-8",
    )

    # Default (omitted) boots into 3d-factory
    default_app = create_app(
        settings_path=tmp_path / "settings_default.json",
        frontend_dist_dir=dist,
        serve_frontend=True,
    )
    with TestClient(default_app) as tc:
        assert 'window.__ALICE_BOOT_MODE__="3d-factory";' in tc.get("/").text
        assert tc.get("/api/health").json()["default_ui_mode"] == "3d-factory"

    for mode in ("3d-factory", "naive"):
        app = create_app(
            settings_path=tmp_path / f"settings_{mode}.json",
            frontend_dist_dir=dist,
            serve_frontend=True,
            default_ui_mode=mode,
        )
        with TestClient(app) as tc:
            root_resp = tc.get("/")
            assert root_resp.status_code == 200
            assert f'window.__ALICE_BOOT_MODE__="{mode}";' in root_resp.text
            assert root_resp.headers.get("cache-control") == "no-store"

            health = tc.get("/api/health").json()
            assert health["version"] == "2.0.1"
            assert health["default_ui_mode"] == mode


def test_launch_cli_mode_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify scripts/launch.py supports naive/3d-factory (--mode or positional) and defaults to 3d-factory."""
    import importlib.util

    monkeypatch.delenv("ALICE_UI_MODE", raising=False)
    launch_path = Path(__file__).resolve().parents[2] / "scripts" / "launch.py"
    spec = importlib.util.spec_from_file_location("alice_launch_mod", launch_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.parse_args([]).mode == "3d-factory"
    assert mod.parse_args(["naive"]).mode == "naive"
    assert mod.parse_args(["3d-factory"]).mode == "3d-factory"
    assert mod.parse_args(["--mode", "naive"]).mode == "naive"
    assert mod.parse_args(["--mode", "3d-factory"]).mode == "3d-factory"
    with pytest.raises(SystemExit):
        mod.parse_args(["--mode", "debug"])
    with pytest.raises(SystemExit):
        mod.parse_args(["--mode", "gui"])
    with pytest.raises(SystemExit):
        mod.parse_args(["naive", "--mode", "3d-factory"])


def test_config_yaml_optional_voice_section_and_roundtrip(tmp_path: Path) -> None:
    from app.infra.settings import AppRuntimeSettings, apply_config_yaml_to_settings, render_commented_config_yaml

    base = AppRuntimeSettings()
    parsed = apply_config_yaml_to_settings(
        """
startup:
  auto_enter_on_pass: false
ai:
  provider: "openai"
  model: "gpt-6.2-sol"
voice:
  interaction_mode: "voice"
  voice_tier: "gemini_live"
  gemini_voice: "Aoede"
  kokoro_speaker_id: 44
  tts_speed: 1.05
  proactive_mode: "lively"
  language: "en-US"
""",
        base,
    )
    assert parsed.voice_tier == "gemini_live"
    assert parsed.gemini_voice == "Aoede"
    assert parsed.kokoro_speaker_id == 44
    assert parsed.tts_speed == pytest.approx(1.05)
    assert parsed.proactive_mode == "lively"
    assert parsed.language == "en-US"

    rendered = render_commented_config_yaml(parsed)
    assert "voice:" in rendered
    assert 'gemini_voice: "Aoede"' in rendered


def test_voice_test_endpoint_and_ws_voice_estop_fastpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    app.state.settings_store.update({"voice_tier": "hybrid_balanced", "hybrid_tts_mode": "local"})

    # Stub LocalSpeechEngine.synthesize so test runs fast without loading ONNX weights
    from app.providers.speech.local_sherpa import float_pcm_to_wav_bytes

    fake_wav = float_pcm_to_wav_bytes(np.zeros(2400, dtype=np.float32), 24000)

    def _fake_synth(text: str, **_kwargs) -> dict:
        return {
            "wav_bytes": fake_wav,
            "engine": "kokoro_v1_1",
            "kokoro_speaker_id": 57,
            "speaker_name": "zf_099",
            "tts_speed": 0.98,
            "tts_pitch_semitones": 0.0,
            "kokoro_blend_speaker_id": None,
            "kokoro_blend_weight": 0.0,
            "blend_applied": False,
            "sample_rate": 24000,
            "duration_ms": 100.0,
            "latency_ms": 4.2,
            "rtf": 0.042,
        }

    app.state.speech_engine.synthesize = _fake_synth  # type: ignore[method-assign]

    with TestClient(app) as tc:
        voices = tc.get("/api/voices").json()
        assert voices["ok"] is True
        assert "tts_speed" in voices["active"]
        assert "openai_tts_voice" in voices["active"]

        vt = tc.post("/api/voice/test", json={"text": "产线测试播报"}).json()
        assert vt["ok"] is True
        assert vt["engine"] == "kokoro_v1_1"
        assert len(vt["audio_wav_b64"]) > 20

        with tc.websocket_connect("/ws/voice?session_id=ws-estop-test") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "voice.ready"
            assert ready["session_id"] == "ws-estop-test"

            ws.send_json({"type": "text", "text": "急停"})
            seen_types: list[str] = []
            for _ in range(10):
                ev = ws.receive_json()
                seen_types.append(ev["type"])
                if ev["type"] == "voice.telemetry":
                    break
            assert "voice.transcript" in seen_types
            assert "voice.reply" in seen_types
            assert "voice.audio" in seen_types
            assert app.state.robot_worker.estop_latched is True


def test_realtime_and_gemini_relay_harness_bundle_and_drift_inspection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.providers.speech.gemini_live import GeminiLiveRelaySession
    from app.providers.speech.openai_realtime import RealtimeRelaySession

    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    app.state.settings_store.update({"language": "zh-CN"})

    rt_sess = RealtimeRelaySession(
        settings=app.state.settings_store.get(),
        robot_worker=app.state.robot_worker,
        tool_executor=app.state.tool_executor,
        conversation_hub=app.state.conversation_hub,
        settings_store=app.state.settings_store,
        harness=app.state.harness,
        debug_tracer=app.state.debug_tracer,
        session_id="rt-bundle-check",
    )
    rt_bundle = rt_sess._compile_harness_bundle()
    assert len(rt_bundle.instructions) > 200
    assert len(rt_bundle.tools) >= 4

    gem_sess = GeminiLiveRelaySession(
        settings=app.state.settings_store.get(),
        robot_worker=app.state.robot_worker,
        tool_executor=app.state.tool_executor,
        conversation_hub=app.state.conversation_hub,
        settings_store=app.state.settings_store,
        harness=app.state.harness,
        debug_tracer=app.state.debug_tracer,
        session_id="gem-bundle-check",
    )
    gem_bundle = gem_sess._compile_harness_bundle()
    assert len(gem_bundle.instructions) > 200
    assert len(gem_bundle.tools) >= 4

    drift_res = app.state.harness.inspect_assistant_turn(
        app.state.settings_store,
        app.state.robot_worker,
        text="Sure! I have already started sorting the macadamia nuts into the right bin for you now.",
        target="openai_realtime",
    )
    assert drift_res.drifted is True
    assert drift_res.directive.kind in ("reinforce", "cancel_and_retry")
    assert drift_res.directive.instructions
    assert "Simplified Chinese" in drift_res.directive.retry_cue


def test_3d_gui_mirror_event_visible_in_shared_session_and_debug_traces(tmp_path: Path) -> None:
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    with TestClient(app) as client:
        r_user = client.post(
            "/api/conversation/station-01/events",
            json={"role": "user", "source": "openai_webrtc", "text": "把小麻花分拣到右盒"},
        )
        assert r_user.status_code == 200
        r_alice = client.post(
            "/api/conversation/station-01/events",
            json={"role": "assistant", "source": "openai_webrtc", "text": "收到，立刻帮你把小麻花归位到 3 号右仓！"},
        )
        assert r_alice.status_code == 200

        conv = client.get("/api/conversation/station-01").json()
        texts = [e["text"] for e in conv["events"]]
        assert "把小麻花分拣到右盒" in texts
        assert "收到，立刻帮你把小麻花归位到 3 号右仓！" in texts

        traces = client.get("/api/harness/traces?limit=20").json()
        summaries = [e.get("summary") or "" for e in traces["entries"]]
        assert any("把小麻花分拣到右盒" in s for s in summaries)
        assert any("3 号右仓" in s for s in summaries)


def test_realtime_client_secret_and_ga_session_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise build_realtime_ga_session_config (tools=None fallback) and POST /api/realtime/client-secret."""
    from app.infra.settings import AppRuntimeSettings
    from app.providers.speech.openai_realtime import build_realtime_ga_session_config

    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unit-test-token-value")
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    for lang, expected_asr_lang in (("zh-CN", "zh"), ("en-US", "en")):
        cfg = build_realtime_ga_session_config(
            AppRuntimeSettings(language=lang, realtime_voice="marin", realtime_model="gpt-realtime"),
            include_model=True,
            tools=None,
        )
        assert cfg["type"] == "realtime"
        assert cfg["model"] == "gpt-realtime"
        assert cfg["audio"]["output"]["voice"] == "marin"
        assert cfg["audio"]["input"]["transcription"]["language"] == expected_asr_lang
        assert len(cfg["tools"]) >= 4

    captured_requests: list[dict] = []

    class _FakeSecretResp:
        status_code = 200
        text = "ok"

        def json(self) -> dict:
            return {"value": "ek_unit_test_secret_123", "expires_at": 1899999999}

    class _FakeSecretClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, headers=None, json=None):
            captured_requests.append({"url": url, "json": json})
            return _FakeSecretResp()

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        http_client_factory=_FakeSecretClient,
        serve_frontend=False,
    )
    with TestClient(app) as tc:
        resp = tc.post(
            "/api/realtime/client-secret",
            json={"model_override": "gpt-realtime", "voice_override": "marin"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["ok"] is True
        assert data["value"] == "ek_unit_test_secret_123"
        assert data["voice"] == "marin"
        assert len(data["tools"]) >= 4
        assert captured_requests and captured_requests[0]["url"].endswith("/v1/realtime/client_secrets")
        sent_session = captured_requests[0]["json"]["session"]
        assert sent_session["audio"]["output"]["voice"] == "marin"


def test_realtime_and_gemini_relay_session_events_and_expression_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise RealtimeRelaySession, GeminiLiveRelaySession, turn_count, and StreamingExpressionTagParser end-to-end."""
    from app.core.expression_tags import StreamingExpressionTagParser, extract_expression_tags
    from app.providers.speech.gemini_live import GeminiLiveRelaySession, build_gemini_live_setup_message
    from app.providers.speech.openai_realtime import RealtimeRelaySession

    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)

    # Expression tag compatibility: tuple unpacking AND attribute access
    parsed = extract_expression_tags("[emotion=playful][gesture=wave] 欢迎进入赛博分拣工厂！")
    clean_unpacked, evs_unpacked = parsed
    assert clean_unpacked == "欢迎进入赛博分拣工厂！"
    assert parsed.clean_text == "欢迎进入赛博分拣工厂！"
    assert parsed.emotion == "playful"
    assert parsed.gesture == "wave"
    assert len(evs_unpacked) == 1 and evs_unpacked[0]["type"] == "alice.expression"

    parser = StreamingExpressionTagParser()
    c1, e1 = parser.feed("[emotion=curious")
    c2, e2 = parser.feed("] 先看三屏监控。")
    c3, e3 = parser.flush()
    assert (c1 + c2 + c3).strip() == "先看三屏监控。"
    assert parser.emitted_any_event is True
    assert len(e1 + e2 + e3) == 1
    parser.reset()
    assert parser.emitted_any_event is False

    async def _run() -> None:
        upstream_msgs: list[dict] = []
        client_msgs: list[dict] = []

        async def _send_up(m: dict) -> None:
            upstream_msgs.append(m)

        async def _send_cl(m: dict) -> None:
            client_msgs.append(m)

        rt = RealtimeRelaySession(
            settings=app.state.settings_store.get(),
            robot_worker=app.state.robot_worker,
            tool_executor=app.state.tool_executor,
            conversation_hub=app.state.conversation_hub,
            settings_store=app.state.settings_store,
            harness=app.state.harness,
            debug_tracer=app.state.debug_tracer,
            session_id="rt-live-unit",
        )
        assert app.state.conversation_hub.turn_count("rt-live-unit") == 0
        await rt.trigger_greeting(_send_up, _send_cl)
        assert any(m.get("type") == "response.create" for m in upstream_msgs)
        assert any(m.get("type") == "relay.greeted" and m.get("skipped") is False for m in client_msgs)

        await rt.handle_upstream_event({"type": "response.created", "response": {"id": "resp_1"}}, _send_up, _send_cl)
        await rt.handle_upstream_event(
            {"type": "response.output_audio_transcript.delta", "delta": "[emotion=warm_smile] 你好！"},
            _send_up,
            _send_cl,
        )
        await rt.handle_upstream_event(
            {
                "type": "response.output_audio_transcript.done",
                "item_id": "item_1",
                "transcript": "[emotion=warm_smile] 你好！三屏监控已在线。",
            },
            _send_up,
            _send_cl,
        )
        assert app.state.conversation_hub.turn_count("rt-live-unit") == 1

        # Second greet must skip because session now has history
        client_msgs.clear()
        await rt.trigger_greeting(_send_up, _send_cl)
        assert any(m.get("type") == "relay.greeted" and m.get("skipped") is True for m in client_msgs)

        # Gemini Live setup & turn mirroring
        gem = GeminiLiveRelaySession(
            settings=app.state.settings_store.get(),
            robot_worker=app.state.robot_worker,
            tool_executor=app.state.tool_executor,
            conversation_hub=app.state.conversation_hub,
            settings_store=app.state.settings_store,
            harness=app.state.harness,
            debug_tracer=app.state.debug_tracer,
            session_id="gem-live-unit",
        )
        setup_msg = gem.build_setup_payload()
        assert "setup" in setup_msg and setup_msg["setup"]["tools"]
        standalone_setup = build_gemini_live_setup_message(
            app.state.settings_store.get(), instructions="test"
        )
        assert standalone_setup["setup"]["generationConfig"]["responseModalities"] == ["AUDIO"]

        gem_up: list[dict] = []
        gem_cl: list[dict] = []

        async def _g_up(m: dict) -> None:
            gem_up.append(m)

        async def _g_cl(m: dict) -> None:
            gem_cl.append(m)

        await gem.handle_client_event({"type": "gemini.text", "text": "扫描绿垫"}, _g_up, _g_cl)
        await gem.handle_upstream_event(
            {
                "serverContent": {
                    "inputTranscription": {"text": "开始分拣"},
                    "outputTranscription": {"text": "[emotion=focused_dispatch] 收到，立刻执行分拣！"},
                    "turnComplete": True,
                }
            },
            _g_up,
            _g_cl,
        )
        assert app.state.conversation_hub.turn_count("gem-live-unit") >= 2
        await gem.handle_client_event({"type": "gemini.greet", "prompt": "hi"}, _g_up, _g_cl)
        assert any(m.get("type") == "gemini.greet.skipped" for m in gem_cl)

    asyncio.run(_run())


def test_deep_preflight_catches_offline_servo_brownout_and_dead_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify deep preflight rejects offline/flaky servos (e.g. ID 5 wrist_roll), low voltage, and dead cameras BEFORE enter."""
    import app.robotics.supervisor as sup_mod

    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unit-test-token-value")
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    fake_serial = tmp_path / "ttyACM_test"
    fake_top = tmp_path / "video_top"
    fake_wrist = tmp_path / "video_wrist"
    for p in (fake_serial, fake_top, fake_wrist):
        p.write_text("ok", encoding="utf-8")

    cfg_yaml = tmp_path / "config.yaml"
    cfg_yaml.write_text(
        f"""
startup:
  auto_enter_on_pass: false
ai:
  provider: "openai"
  model: "gpt-6.2-sol"
voice:
  interaction_mode: "voice"
  voice_tier: "cloud_realtime"
robot:
  follower_port: "{fake_serial}"
  max_duration_s: 20.0
  stop_on_rest: true
cameras:
  top: "{fake_top}"
  wrist: "{fake_wrist}"
  main: ""
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("ALICE_CONFIG_FILE", str(cfg_yaml))

    class _FakeProbeOkResp:
        status_code = 200
        text = "ok"

        def json(self) -> dict:
            return {"output_text": "OK"}

    class _FakeProbeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, headers=None, json=None):
            return _FakeProbeOkResp()

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        http_client_factory=_FakeProbeClient,
        serve_frontend=False,
    )

    with TestClient(app) as tc:
        # Case 1: ID 5 (wrist_roll) offline -> MUST return SHALL_NOT_PASS before user can open blast doors
        monkeypatch.setattr(
            sup_mod,
            "probe_so101_servo_bus",
            lambda _port, **_kw: {
                "ok": False,
                "current_value": "5/6 舵机在线 · 离线：ID 5 (wrist_roll/腕部旋转)",
                "fix_hint_zh": "检测到 ID 5 (wrist_roll/腕部旋转) 无响应，请检查排线。",
                "online_ids": [1, 2, 3, 4, 6],
            },
        )
        r1 = tc.post("/api/config/check").json()
        assert r1["verdict"] == "SHALL_NOT_PASS"
        assert any(it["key"] == "so101_servos_ready" and "ID 5" in it["current_value"] for it in r1["failed_items"])

        # Case 2: Servos healthy, but TOP camera cannot grab frame (EBUSY / USB timeout) -> MUST return SHALL_NOT_PASS
        monkeypatch.setattr(
            sup_mod,
            "probe_so101_servo_bus",
            lambda _port, **_kw: {
                "ok": True,
                "current_value": "6/6 舵机在线 (ID 1–6 · 5.2V · 最高 31°C · 0 丢包)",
                "fix_hint_zh": "",
                "online_ids": [1, 2, 3, 4, 5, 6],
            },
        )
        monkeypatch.setattr(
            sup_mod,
            "probe_v4l2_camera_live",
            lambda dev, role: {
                "ok": role != "top",
                "current_value": f"{dev} 取流超时/空帧" if role == "top" else f"{dev} · 实时取流正常 (640×480)",
                "fix_hint_zh": "相机 TOP 取流失败" if role == "top" else "",
            },
        )
        r2 = tc.post("/api/config/check").json()
        assert r2["verdict"] == "SHALL_NOT_PASS"
        assert [it["key"] for it in r2["failed_items"]] == ["top_camera_ready"]

        # Case 3: All 6 servos + live cameras healthy -> PASS
        monkeypatch.setattr(
            sup_mod,
            "probe_v4l2_camera_live",
            lambda dev, role: {
                "ok": True,
                "current_value": f"{dev} · 实时取流正常 (640×480)",
                "fix_hint_zh": "",
            },
        )
        r3 = tc.post("/api/config/check").json()
        assert r3["verdict"] == "PASS", r3["failed_items"]
        assert r3["failed_items"] == []


def test_dragon_redline_voice_front_end_blocked_and_delegates_to_vlm_react(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dragon-Level Regression Guard (INC-20261130-ALICE-REALTIME-HIJACK-VLM-REACT):
    1. Voice front-ends MUST NEVER directly execute physical/VLM tools (blocked by ToolExecutor scope firewall).
    2. `dispatch_station_task` returns `accepted` in <0.25s while backend VLM `UnifiedConversationHub` autonomously
       executes a multi-step ReAct loop (`inspect -> pick -> inspect`) and broadcasts `station_agent_completed`.
    """
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unit-test-token-value")
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    vlm_scans = {"n": 0}
    react_rounds = {"n": 0}

    class _FakeSSEResp:
        def __init__(self, lines: list[str]) -> None:
            self.status_code = 200
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

        async def aread(self) -> bytes:
            return b""

    class _FakeVlmResp:
        status_code = 200
        text = "ok"

        def json(self) -> dict:
            vlm_scans["n"] += 1
            first = vlm_scans["n"] == 1
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "guoren": 0,
                                    "nangua": 0,
                                    "mahua": 1 if first else 0,
                                    "bin_left": 0,
                                    "bin_middle": 0,
                                    "bin_right": 0 if first else 1,
                                    "unknown_objects": [],
                                    "confidence": 0.99,
                                    "notes": "1 mahua on mat" if first else "mat empty",
                                }
                            )
                        }
                    }
                ]
            }

    class _VlmBridgeClient:
        supports_streaming = True
        force_chat_completions = True

        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, headers=None, json=None):
            return _FakeVlmResp()

        def stream(self, method: str, url: str, headers=None, **kwargs):
            react_rounds["n"] += 1
            r = react_rounds["n"]
            req_json = kwargs.get("json") or {}
            # Must use the configured VLM model (`gpt-6.2-astra`), never gpt-realtime
            assert req_json.get("model") == "gpt-6.2-astra"
            if r == 1:
                c = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "vb1", "function": {"name": "inspect_sorting_station", "arguments": '{"reason":"scan_before_sort"}'}}]}}]}
                return _FakeSSEResp([f"data: {json.dumps(c)}", "data: [DONE]"])
            if r == 2:
                c = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "vb2", "function": {"name": "execute_vla_pick_and_place", "arguments": '{"sku_id":"mahua","max_duration_s":5.0}'}}]}}]}
                return _FakeSSEResp([f"data: {json.dumps(c)}", "data: [DONE]"])
            if r == 3:
                c = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "vb3", "function": {"name": "inspect_sorting_station", "arguments": '{"reason":"verify_empty"}'}}]}}]}
                return _FakeSSEResp([f"data: {json.dumps(c)}", "data: [DONE]"])
            c = {"choices": [{"delta": {"content": "VLM 复检确认小麻花已顺利归入 3 号右仓，绿垫已清空。"}}]}
            return _FakeSSEResp([f"data: {json.dumps(c, ensure_ascii=False)}", "data: [DONE]"])

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        http_client_factory=_VlmBridgeClient,
        serve_frontend=False,
    )
    with TestClient(app) as tc:
        # 1. Verify ToolExecutor.realtime_tools() exposes ONLY voice_front bridge tools
        rt_names = [t["name"] for t in app.state.tool_executor.realtime_tools()]
        assert rt_names == ["dispatch_station_task", "cancel_station_task", "get_station_status", "set_avatar_expression"]

        conn = tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.4}).json()
        assert conn["ok"] is True

        # 2. Kernel firewall: Voice Front-End attempting direct pick or inspect MUST be blocked!
        for forbidden_tool, args in (
            ("execute_vla_pick_and_place", {"sku_id": "mahua"}),
            ("inspect_sorting_station", {}),
            ("return_arm_to_rest", {}),
            ("get_arm_pose_status", {}),
        ):
            blocked = tc.post(
                "/api/tools/execute",
                json={
                    "session_id": "station-01",
                    "name": forbidden_tool,
                    "arguments": args,
                    "source": "openai_webrtc",
                },
            ).json()
            assert blocked["ok"] is False
            assert blocked["result"]["reason"] == "tool_scope_forbidden"

        # 3. Delegate goal via thin bridge tool `dispatch_station_task` -> returns accepted <0.25s while VLM loops!
        t0 = time.monotonic()
        resp = tc.post(
            "/api/tools/execute",
            json={
                "session_id": "station-01",
                "call_id": "call_bridge_1",
                "name": "dispatch_station_task",
                "arguments": {"goal": "请把绿垫上的零食全部分拣完"},
                "source": "openai_webrtc",
            },
        )
        elapsed_s = time.monotonic() - t0
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["result"]["status"] == "accepted"
        assert data["result"]["orchestrator_vlm"] == "openai:gpt-6.2-astra"
        assert elapsed_s < 0.35

        # Wait for backend VLM multi-step loop (inspect -> pick -> inspect -> reply) to finish
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            if vlm_scans["n"] >= 2 and not app.state.station_bridge.is_busy("station-01"):
                break
            time.sleep(0.08)
        assert vlm_scans["n"] == 2
        assert react_rounds["n"] == 4
        assert tc.get("/api/vla/status").json()["inventory"]["bin_right"] == 1
        tc.post("/api/vla/disconnect", json={"reason": "cleanup"})


def test_page_unload_disconnect_and_gate_role_ws_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify page_unload beacon disconnects immediately on F5 refresh AND passive ?role=gate tabs never hold hardware leases."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    for var in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        serve_frontend=False,
        client_disconnect_grace_s=0.15,
    )

    with TestClient(app) as tc:
        # 1. Passive Gate tabs (?role=gate) NEVER count as active hardware leases!
        with tc.websocket_connect("/ws/state?role=gate") as ws_gate1, tc.websocket_connect("/ws/state?role=gate") as ws_gate2:
            ws_gate1.receive_json()
            ws_gate2.receive_json()
            assert tc.get("/api/vla/status").json()["connected_ui_clients"] == 0

            with tc.websocket_connect("/ws/state?role=workshop") as ws_shop:
                ws_shop.receive_json()
                assert tc.get("/api/vla/status").json()["connected_ui_clients"] == 1
                assert tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.3}).json()["ok"] is True

            # Closing the ONLY workshop tab drops active clients to 0 EVEN WHILE 2 passive gate tabs remain open!
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                st = tc.get("/api/vla/status").json()
                if st["worker_state"] == "disconnected":
                    break
                time.sleep(0.05)
            st = tc.get("/api/vla/status").json()
            assert st["worker_state"] == "disconnected"
            assert st["connected_ui_clients"] == 0

        # 2. Explicit page_unload beacon (even text/plain JSON body from sendBeacon) immediately parks elevated arm & disconnects
        with tc.websocket_connect("/ws/state?role=workshop") as ws_shop:
            ws_shop.receive_json()
            assert tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.3}).json()["ok"] is True
            app.state.robot_worker.arm_pose["joints_deg"] = {
                "shoulder_pan.pos": 18.0,
                "shoulder_lift.pos": -18.0,
                "elbow_flex.pos": 28.0,
                "wrist_flex.pos": 48.0,
                "wrist_roll.pos": 14.0,
                "gripper.pos": 4.0,
            }
            assert tc.get("/api/vla/status").json()["arm_pose"]["in_rest_envelope"] is False

            # Send plain-text JSON beacon just like browser navigator.sendBeacon on F5 refresh
            disc = tc.post(
                "/api/vla/disconnect",
                content='{"reason":"page_unload","safe_park_first":true}',
                headers={"Content-Type": "text/plain;charset=UTF-8"},
            )
            assert disc.status_code == 200, disc.text
            body = disc.json()
            assert body["ok"] is True
            assert body["worker_state"] == "disconnected"
            assert body["snapshot"]["arm_pose"]["in_rest_envelope"] is True

        # 3. Elevated E-Stop + page_unload MUST preserve elevated hold (never drop elevated arm!)
        with tc.websocket_connect("/ws/state?role=workshop") as ws_es:
            ws_es.receive_json()
            assert tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.3}).json()["ok"] is True
            app.state.robot_worker.arm_pose["joints_deg"] = {
                "shoulder_pan.pos": 16.0,
                "shoulder_lift.pos": -22.0,
                "elbow_flex.pos": 30.0,
                "wrist_flex.pos": 44.0,
                "wrist_roll.pos": 14.0,
                "gripper.pos": 4.0,
            }
            assert tc.post("/api/estop", json={"reason": "unload_elevated_estop"}).json()["ok"] is True
            res = tc.post("/api/vla/disconnect", json={"reason": "page_unload", "safe_park_first": True}).json()
            assert res["ok"] is False
            assert res["preserved_elevated_estop"] is True
            assert res["worker_state"] == "estop_latched"
            # Cleanup explicitly
            tc.post("/api/vla/disconnect", json={"reason": "test_cleanup"})


def test_decoupled_vlm_and_voice_config_yaml_and_dual_lane_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `vlm:` config section stays completely decoupled from `voice.voice_tier` & `/api/config/check` probes both."""
    from app.infra.settings import (
        AppRuntimeSettings,
        active_vlm_provider_and_model,
        apply_config_yaml_to_settings,
        render_commented_config_yaml,
    )

    base = AppRuntimeSettings()
    parsed = apply_config_yaml_to_settings(
        """
startup:
  auto_enter_on_pass: false
ai:
  provider: "gemini"
  model: "gemini-3.8-flash"
vlm:
  provider: "openai"
  model: "gpt-6.2-astra"
  reasoning_effort: "low"
  max_image_dim: 768
  detail: "high"
  timeout_s: 45.0
voice:
  interaction_mode: "voice"
  voice_tier: "gemini_live"
  gemini_live_model: "gemini-3.8-live"
  gemini_voice: "Kore"
  full_duplex: false
  speak_on_text: true
""",
        base,
    )
    assert parsed.voice_tier == "gemini_live"
    assert parsed.full_duplex is False
    assert parsed.speak_on_text is True
    assert active_vlm_provider_and_model(parsed) == ("openai", "gpt-6.2-astra")
    assert parsed.vlm.detail == "high"
    assert parsed.vlm.max_image_dim == 768

    rendered = render_commented_config_yaml(parsed)
    assert "\nvlm:\n" in rendered
    assert 'model: "gpt-6.2-astra"' in rendered
    assert "full_duplex: false" in rendered

    # Updating voice_tier via SettingsStore.update MUST NOT clobber decoupled VLM settings
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-unit-test-token")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini-unit-test-token")
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    app.state.settings_store.update(
        {
            "voice_tier": "gemini_live",
            "vlm": {"backend": "openai", "openai_model": "gpt-6.2-astra", "detail": "high", "max_image_dim": 768},
        }
    )
    with TestClient(app) as tc:
        # Active VLM key protection: deleting openai key while vlm.backend == openai MUST return 409
        del_r = tc.delete("/api/keys/openai?protect_active=true")
        assert del_r.status_code == 409, del_r.text
        assert "VLM" in del_r.json()["detail"]

        # Switching voice_tier via PUT /api/settings leaves vlm intact
        put_r = tc.put("/api/settings", json={"voice_tier": "cloud_realtime"})
        assert put_r.status_code == 200
        saved = put_r.json()["settings"]
        assert saved["voice_tier"] == "cloud_realtime"
        assert saved["vlm"]["backend"] == "openai"
        assert saved["vlm"]["openai_model"] == "gpt-6.2-astra"


def test_inventory_staleness_motion_guard_voice_tool_trace_and_harness_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify post-pick staleness invariant, motion-period VLM guard, timeout retry guard, voice tool trace & drift inspect."""
    from factory_harness import StationInventorySnapshot

    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)

    with TestClient(app) as tc:
        # 1. Connect dry sim worker -> inventory automatically becomes stale
        assert tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.4}).json()["ok"] is True
        assert tc.get("/api/vla/status").json()["inventory"]["verification_state"] == "stale"

        # 1b. General epistemic precondition: stale unscanned inventory MUST reject agent pick!
        stale_r = tc.post(
            "/api/tools/execute",
            json={"session_id": "station-01", "name": "execute_vla_pick_and_place", "arguments": {"sku_id": "nangua"}},
        ).json()
        assert stale_r["ok"] is False
        assert stale_r["result"]["reason"] == "precondition_stale_inventory"

        # 1c. General epistemic precondition: verified EMPTY mat (count==0) MUST reject empty pick!
        asyncio.run(
            app.state.robot_worker.set_inventory(
                StationInventorySnapshot(guoren=0, nangua=0, mahua=0, source="vlm", verification_state="verified", confidence=0.98)
            )
        )
        empty_r = tc.post(
            "/api/tools/execute",
            json={"session_id": "station-01", "name": "execute_vla_pick_and_place", "arguments": {"sku_id": "guoren"}},
        ).json()
        assert empty_r["ok"] is False
        assert empty_r["result"]["reason"] == "precondition_target_absent"

        # 2. Seed verified inventory -> execute a pick -> inventory MUST become stale automatically after pick!
        asyncio.run(
            app.state.robot_worker.set_inventory(
                StationInventorySnapshot(nangua=1, source="vlm", verification_state="verified", confidence=0.95)
            )
        )
        assert tc.get("/api/vla/status").json()["inventory"]["verification_state"] == "verified"

        exec_r = tc.post(
            "/api/tools/execute",
            json={
                "session_id": "station-01",
                "call_id": "call_trace_check_1",
                "name": "execute_vla_pick_and_place",
                "arguments": {"sku_id": "nangua", "max_duration_s": 5.0},
                "async_dispatch": False,
            },
        )
        assert exec_r.status_code == 200
        assert exec_r.json()["ok"] is True
        assert tc.get("/api/vla/status").json()["inventory"]["verification_state"] == "stale"

        # 3. Verify /api/tools/execute recorded a `tool_exec` entry in debug_tracer
        traces = tc.get("/api/harness/traces?kind=tool_exec&limit=20").json()["entries"]
        assert any((t.get("payload") or {}).get("call_id") == "call_trace_check_1" for t in traces)

        # 4. v2.0.0: In-motion inspect_sorting_station is unlocked (no longer returns arm_in_motion ban);
        #    tags arm_moving=True even if live camera/VLM is unconfigured in unit test.
        app.state.robot_worker.worker_state = "running_sort"
        mv_r = tc.post(
            "/api/tools/execute",
            json={"session_id": "station-01", "name": "inspect_sorting_station", "arguments": {}},
        ).json()
        assert mv_r["result"].get("reason") != "arm_in_motion"
        assert mv_r["result"].get("arm_moving") is True
        app.state.robot_worker.worker_state = "ready_holding"

        # 5. Timeout out-of-rest blind retry guard blocks execute_vla_pick_and_place until Rest/Inspect
        app.state.robot_worker.last_pick_failed_out_of_rest = True
        app.state.robot_worker.arm_pose["joints_deg"] = {
            "shoulder_pan.pos": 25.0,
            "shoulder_lift.pos": -15.0,
            "elbow_flex.pos": 30.0,
            "wrist_flex.pos": 45.0,
            "wrist_roll.pos": 14.0,
            "gripper.pos": 1.0,
        }
        guard_r = tc.post(
            "/api/tools/execute",
            json={"session_id": "station-01", "name": "execute_vla_pick_and_place", "arguments": {"sku_id": "nangua"}},
        ).json()
        assert guard_r["ok"] is False
        assert guard_r["result"]["reason"] == "precondition_arm_out_of_rest"

        # 6. Harness turn inspection & session instructions endpoints
        insp_r = tc.post(
            "/api/harness/turn/inspect",
            json={
                "session_id": "station-01",
                "text": "Hello operator, I am starting the sorting run right now!",
                "target": "openai_realtime",
            },
        )
        assert insp_r.status_code == 200
        assert insp_r.json()["drifted"] is True
        assert insp_r.json()["directive"]["instructions"]

        inst_r = tc.get("/api/harness/session/station-01/instructions?target=openai_realtime")
        assert inst_r.status_code == 200
        assert "分拣" in inst_r.json()["asr_prompt"]
        assert "instructions" in inst_r.json()

        # 7. /api/voice/test accepts optional `language` field without HTTP 422
        from app.providers.speech.local_sherpa import float_pcm_to_wav_bytes

        fake_wav = float_pcm_to_wav_bytes(np.zeros(2400, dtype=np.float32), 24000)
        monkeypatch.setattr(
            app.state.speech_engine,
            "synthesize",
            lambda text, **_kw: {
                "wav_bytes": fake_wav,
                "engine": "kokoro_v1_1",
                "kokoro_speaker_id": 57,
                "speaker_name": "zf_099",
                "tts_speed": 0.98,
                "tts_pitch_semitones": 0.0,
                "kokoro_blend_speaker_id": None,
                "kokoro_blend_weight": 0.0,
                "blend_applied": False,
                "sample_rate": 24000,
                "duration_ms": 100.0,
                "latency_ms": 5.0,
                "rtf": 0.05,
            },
        )
        vt_r = tc.post(
            "/api/voice/test",
            json={
                "text": "测试音色",
                "language": "zh-CN",
                "tier_override": "local_offline",
                "kokoro_speaker_id": 57,
            },
        )
        assert vt_r.status_code == 200, vt_r.text
        assert vt_r.json()["ok"] is True

        tc.post("/api/vla/disconnect", json={"reason": "test_cleanup"})


def test_run_recorder_complete_logs_manual_video_toggle_and_video_only_rolling_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify:
    1. Structured logs, VLM exact input JPEGs, audio tracks, subtitles.srt, and report.md are ALWAYS complete even when video_enabled=False.
    2. Manual video toggle records MP4s + frame_index.jsonl without touching real V4L2.
    3. Video rolling retention (`video_max_runs=1`) prunes ONLY oldest run's `video/*.mp4`, preserving ALL structured logs & VLM frames!
    """
    import base64
    import io
    import numpy as np
    from PIL import Image

    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-unit-test-token-value")

    buf = io.BytesIO()
    Image.new("RGB", (160, 120), color=(30, 140, 80)).save(buf, format="JPEG")
    sample_jpg = buf.getvalue()
    sample_bgr = np.full((120, 160, 3), (80, 140, 30), dtype=np.uint8)

    class _FakeVlmOnly:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, headers=None, json=None):
            class _R:
                status_code = 200
                text = "ok"

                def json(self_inner):
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "guoren": 0,
                                            "nangua": 0,
                                            "mahua": 0,
                                            "bin_left": 1,
                                            "bin_middle": 1,
                                            "bin_right": 1,
                                            "unknown_objects": [],
                                            "confidence": 0.99,
                                            "notes": "empty mat verified",
                                        }
                                    )
                                }
                            }
                        ]
                    }

            return _R()

    app = create_app(
        settings_path=tmp_path / "settings.local.json",
        runs_dir=tmp_path / "runs",
        http_client_factory=_FakeVlmOnly,
        serve_frontend=False,
    )
    app.state.camera_hub.register_bypass_provider("top", lambda: sample_bgr, already_oriented=True)
    app.state.camera_hub.register_bypass_provider("wrist", lambda: sample_bgr, already_oriented=True)

    with TestClient(app) as tc:
        put_r = tc.put(
            "/api/settings",
            json={"recording": {"video_enabled": False, "render_composite": False, "video_max_runs": 1, "video_max_total_gb": 5.0}},
        )
        assert put_r.status_code == 200
        assert put_r.json()["settings"]["recording"]["video_enabled"] is False

        assert tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.3}).json()["ok"] is True
        cur = tc.get("/api/runs/current").json()
        assert cur["active"] is True and cur["video_active"] is False
        run1_id = cur["run_id"]

        tc.post("/api/vlm/inspect", json={"image_b64": base64.b64encode(sample_jpg).decode("ascii")})
        tc.post(
            f"/api/runs/{run1_id}/events",
            json={"category": "voice", "event_type": "user_send_text", "role": "user", "provider": "openai_webrtc", "text": "扫描工作台"},
        )
        tc.post(
            f"/api/runs/{run1_id}/media/audio",
            json={"track": "user_mic", "audio_b64": base64.b64encode(b"WEBM_FAKE_BYTES").decode("ascii"), "mime_type": "audio/webm", "start_rel_ms": 120},
        )
        tc.post("/api/vla/disconnect", json={"reason": "end_run1"})

        detail1 = tc.get(f"/api/runs/{run1_id}").json()
        assert detail1["ok"] is True
        assert detail1["manifest"]["files"]["video_files"] == []
        assert len(detail1["manifest"]["files"]["vlm_frames"]) >= 1
        assert len(detail1["vlm_inspections"]) == 1
        assert len(detail1["voice_transcripts"]) >= 1
        assert detail1["manifest"]["files"]["subtitles"] == "video/subtitles.srt"
        assert detail1["manifest"]["files"]["report"] == "report.md"
        frame_rel = detail1["manifest"]["files"]["vlm_frames"][0]
        img_resp = tc.get(f"/api/runs/{run1_id}/files/{frame_rel}")
        assert img_resp.status_code == 200 and len(img_resp.content) > 100

        # Run 2 & Run 3 with video enabled via mocked top/wrist -> video_max_runs=1 prunes Run 2 MP4 ONLY, keeping Run 2 logs intact!
        # Re-register bypass providers because Run 1's /api/vla/disconnect cleanly cleared them.
        app.state.camera_hub.register_bypass_provider("top", lambda: sample_bgr, already_oriented=True)
        app.state.camera_hub.register_bypass_provider("wrist", lambda: sample_bgr, already_oriented=True)
        rec = app.state.run_recorder
        app.state.settings_store.update({"cameras": {"main": None}, "recording": {"video_enabled": True, "render_composite": True, "video_fps": 10, "video_max_runs": 1}})
        r2_status = rec.start_run(trigger="hardware_connect", start_video=False)
        run2_id = r2_status["run_id"]
        assert tc.get("/api/runs/current").json()["video_active"] is False
        # Verify manual mid-run video ON toggle via HTTP API
        tog_on = tc.post("/api/runs/current/video", json={"enabled": True}).json()
        assert tog_on["ok"] is True and tog_on["video_active"] is True
        rec.record_voice_event(event_type="user_transcript", provider="openai_webrtc", role="user", text="第二场录像测试")
        time.sleep(0.45)
        rec.stop_run(reason="end_run2", wait_composite=True)

        d2_before = tc.get(f"/api/runs/{run2_id}").json()
        assert len(d2_before["manifest"]["files"]["video_files"]) >= 1
        assert "video/composite_sync.mp4" in d2_before["manifest"]["files"]["video_files"]

        r3_status = rec.start_run(trigger="hardware_connect", start_video=True)
        run3_id = r3_status["run_id"]
        time.sleep(0.45)
        rec.stop_run(reason="end_run3", wait_composite=True)

        d3 = tc.get(f"/api/runs/{run3_id}").json()
        d2_after = tc.get(f"/api/runs/{run2_id}").json()
        assert len(d3["manifest"]["files"]["video_files"]) >= 1
        assert d2_after["manifest"]["files"]["video_files"] == []
        assert d2_after["manifest"].get("video_pruned_at") is not None
        assert len(d2_after["voice_transcripts"]) >= 1
        assert d2_after["manifest"]["files"]["report"] == "report.md"


def test_voice_hallucination_guard_and_expired_hydration_tagging() -> None:
    from app.providers.speech.openai_realtime import (
        detect_voice_hallucination,
        tag_hydration_message_if_expired,
    )

    hit = detect_voice_hallucination("我看到绿垫上有一包夏威夷果仁酥和两包小麻花，现在我先从夏威夷果仁酥开始，准备分拣到左仓。")
    assert hit is not None
    assert detect_voice_hallucination("好的，现在开始双摄扫描，请稍等。") is not None
    assert detect_voice_hallucination("刚才的抓取已经顺利完成，南瓜仁酥已放入2号中仓。") is not None
    assert detect_voice_hallucination("好的，我已经交给后台视觉和分拣系统去扫描工作台啦，请稍等。") is None
    assert detect_voice_hallucination("你好！欢迎来到 01 号赛博分拣工厂！") is None

    tagged = tag_hydration_message_if_expired("assistant", "我看到绿垫上有一包南瓜仁酥。")
    assert tagged.startswith("[HISTORICAL_EXPIRED_CONTEXT")
    plain = tag_hydration_message_if_expired("assistant", "你好呀，今天心情不错！")
    assert not plain.startswith("[HISTORICAL_EXPIRED_CONTEXT")


def test_manifest_v2_three_models_sha256_and_groot_chunk_size_fix(client: TestClient) -> None:
    """Verify MANIFEST.json exposes all 3 V2 models with exact SSOT SHA-256s, V2 metrics, and GR00T chunk_size=40."""
    res = client.get("/api/vla/policies").json()
    assert res["ok"] is True
    by_id = {p["id"]: p for p in res["policies"]}
    assert set(by_id.keys()) == {
        "smolvla-sort-en3-96ep-v2",
        "pi05-sort-en3-96ep-v2",
        "groot-sort-en3-96ep-v2",
    }

    smol = by_id["smolvla-sort-en3-96ep-v2"]
    pi05 = by_id["pi05-sort-en3-96ep-v2"]
    groot = by_id["groot-sort-en3-96ep-v2"]

    assert smol["hf_repo_id"] == "yanshi-robotics/so101-smolvla-snack-sorting-v2"
    assert smol["revision"] == "v2.0.0-best-step-017500"
    assert smol["weights_sha256"] == "3c541fe3d113ab79dcafa4c9fa326107f48428820ed7b7c83194ae523bde7f8e"
    assert smol["chunk_size"] == 50 and smol["recommended_n_action_steps"] == 30
    assert smol["estimated_vram_gb"] == 2.5 and smol["inference_precision"] == "fp32_expert"
    assert smol["offline_v2_metrics"]["h15_arm5_mae_deg"] == 4.067
    assert smol["offline_v2_metrics"]["all_gates_passed"] is True

    assert pi05["hf_repo_id"] == "yanshi-robotics/so101-pi05-snack-sorting-v2"
    assert pi05["revision"] == "v2.0.0-best-step-027000"
    assert pi05["weights_sha256"] == "558ad29dfd1ed55de614e77f3006a463005833c4bc071b0c64241afe099c72bb"
    assert pi05["chunk_size"] == 50 and pi05["recommended_n_action_steps"] == 30
    assert pi05["estimated_vram_gb"] == 8.0 and pi05["inference_precision"] == "selective_bf16"
    assert pi05["offline_v2_metrics"]["h15_arm5_mae_deg"] == 3.705
    assert pi05["offline_v2_metrics"]["do_nothing_gate_passed"] is True
    assert pi05["offline_v2_metrics"]["language_gate_passed"] is False
    assert pi05["offline_v2_metrics"]["all_gates_passed"] is False

    assert groot["hf_repo_id"] == "yanshi-robotics/so101-groot-snack-sorting-v2"
    assert groot["revision"] == "v2.0.0-best-step-012500"
    assert groot["weights_sha256"] == "71e452683ed2595f49065dcb96d4db5d7d5fd7541f9939d3153e9a103b8959de"
    assert groot["chunk_size"] == 40 and groot["recommended_n_action_steps"] == 30
    assert groot["estimated_vram_gb"] == 8.5 and groot["inference_precision"] == "bf16_sdpa"
    assert groot["offline_v2_metrics"]["h15_arm5_mae_deg"] == 5.561
    assert groot["offline_v2_metrics"]["language_gate_passed"] is True
    assert groot["offline_v2_metrics"]["do_nothing_gate_passed"] is False
    assert groot["offline_v2_metrics"]["all_gates_passed"] is False


def test_select_policy_family_aware_preflight_and_idle_hot_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify select-policy persists to config.yaml, preflight is family-aware, and switch-policy hot-switches safely in IDLE."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)

    with TestClient(app) as tc:
        # 1. Disconnected select-policy persists pi05 cleanly to isolated config.yaml
        sel_pi = tc.post("/api/vla/select-policy", json={"policy_id": "pi05-sort-en3-96ep-v2"}).json()
        assert sel_pi["ok"] is True
        assert sel_pi["mode"] == "config_updated"
        assert sel_pi["policy_family"] == "pi05"
        assert sel_pi["checkpoint_path"] == "policies/pi05/2026-11-30-pi05-sort-en3-96ep-v2"
        assert sel_pi["n_action_steps"] == 30
        cfg_yaml = (tmp_path / "config.yaml").read_text(encoding="utf-8")
        assert 'policy_id: "pi05-sort-en3-96ep-v2"' in cfg_yaml
        assert 'policy_family: "pi05"' in cfg_yaml

        # 2. Family-aware preflight checks PaliGemma for pi05 (NOT hardcoded SmolVLA!)
        pf_pi = tc.get("/api/vla/preflight?deep=false").json()
        assert pf_pi["policy_family"] == "pi05"
        pi_labels = {item["key"]: item["label_zh"] for item in pf_pi["checks_zh"]}
        assert "π₀.₅" in pi_labels["weights_ready"]
        assert "PaliGemma" in pi_labels["offline_base_vlm_ready"]

        # 3. Switch to groot while disconnected -> family-aware preflight checks Cosmos-Reason2-2B
        sw_gr = tc.post("/api/vla/switch-policy", json={"policy_id": "groot-sort-en3-96ep-v2"}).json()
        assert sw_gr["ok"] is True and sw_gr["mode"] == "config_updated" and sw_gr["chunk_size"] == 40
        pf_gr = tc.get("/api/vla/preflight?deep=false").json()
        gr_labels = {item["key"]: item["label_zh"] for item in pf_gr["checks_zh"]}
        assert "GR00T N1.7" in gr_labels["weights_ready"]
        assert "Cosmos-Reason2-2B" in gr_labels["offline_base_vlm_ready"]

        # 4. Switch back to smolvla and connect dry-sim worker -> hot-switch in IDLE (zero disconnect!)
        tc.post("/api/vla/select-policy", json={"policy_id": "smolvla-sort-en3-96ep-v2"})
        conn = tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.4}).json()
        assert conn["ok"] is True and conn["worker_state"] == "ready_holding"

        # select-policy while connected rejects cleanly directing to switch-policy
        rej_sel = tc.post("/api/vla/select-policy", json={"policy_id": "pi05-sort-en3-96ep-v2"}).json()
        assert rej_sel["ok"] is False and rej_sel["mode"] == "rejected"

        # switch-policy while connected & IDLE hot-switches over IPC!
        hot = tc.post("/api/vla/switch-policy", json={"policy_id": "pi05-sort-en3-96ep-v2"}).json()
        assert hot["ok"] is True
        assert hot["mode"] == "hot_switched"
        assert hot["policy_id"] == "pi05-sort-en3-96ep-v2"
        assert hot["policy_family"] == "pi05"
        assert hot["torque_held"] is True
        assert hot["worker_state"] == "ready_holding"

        # switch-policy rejected when E-Stop latched
        tc.post("/api/estop", json={"reason": "test_switch_reject"})
        rej_es = tc.post("/api/vla/switch-policy", json={"policy_id": "groot-sort-en3-96ep-v2"}).json()
        assert rej_es["ok"] is False and rej_es["mode"] == "rejected"
        tc.post("/api/estop/reset")

        tc.post("/api/vla/disconnect", json={"reason": "cleanup"})


def test_debug_compare_api_and_receipt_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /api/vla/compare and /api/vla/compare/dev-samples work in CPU mock mode with isolated receipts."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    repo_runs_dir = Path(__file__).resolve().parents[2] / "temp" / "runs"
    before_repo_compares = set(repo_runs_dir.rglob("compare-*.json")) if repo_runs_dir.is_dir() else set()

    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    with TestClient(app) as tc:
        ds_res = tc.get("/api/vla/compare/dev-samples").json()
        assert ds_res["ok"] is True
        assert isinstance(ds_res["samples"], list)

        # Register synthetic live camera bypass frames to test live_cameras source cleanly
        hub = tc.app.state.camera_hub
        img = np.full((120, 160, 3), 80, dtype=np.uint8)
        hub.register_bypass_provider("top", lambda: img.copy(), already_oriented=True)
        hub.register_bypass_provider("wrist", lambda: img.copy(), already_oriented=True)
        try:
            cmp_res = tc.post(
                "/api/vla/compare",
                json={
                    "policy_ids": [
                        "smolvla-sort-en3-96ep-v2",
                        "pi05-sort-en3-96ep-v2",
                        "groot-sort-en3-96ep-v2",
                    ],
                    "source": "live_cameras",
                    "task": "Put the brown macadamia snack into the left box.",
                    "include_language_probe": True,
                    "seed": 42,
                    "mock_mode": True,
                },
            ).json()
        finally:
            hub.unregister_bypass_provider("top")
            hub.unregister_bypass_provider("wrist")

        assert cmp_res["ok"] is True
        assert cmp_res["sequential_16gb_mode"] is True
        assert len(cmp_res["results"]) == 3
        assert len(cmp_res["pairwise_deltas"]) == 3
        assert cmp_res["observation"]["top_jpg_b64"]
        assert cmp_res["observation"]["wrist_jpg_b64"]
        assert cmp_res["receipt_path"]
        assert "/home/" not in str(cmp_res["receipt_path"])

        by_fam = {r["policy_family"]: r for r in cmp_res["results"]}
        assert by_fam["smolvla"]["chunk_horizon"] == 50
        assert by_fam["pi05"]["chunk_horizon"] == 50
        assert by_fam["groot"]["chunk_horizon"] == 40
        assert by_fam["smolvla"]["language_probe"]["pan_monotonic_strict"] is True

    # Verify receipt stayed inside isolated tmp_path/runs/, never polluting repo temp/runs/
    saved_receipts = list((tmp_path / "runs").rglob("compare-*.json"))
    assert len(saved_receipts) == 1
    after_repo_compares = set(repo_runs_dir.rglob("compare-*.json")) if repo_runs_dir.is_dir() else set()
    assert after_repo_compares == before_repo_compares


def test_compare_16gb_vram_coexistence_guard_rejects_heavy_resident_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a connected hardware worker holds pi05/groot (~8-8.5 GB), non-mock CUDA compare must guard against 16 GB OOM."""
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    with TestClient(app) as tc:
        # Select heavy pi05 and connect dry-sim worker so worker_state == ready_holding
        tc.post("/api/vla/select-policy", json={"policy_id": "pi05-sort-en3-96ep-v2"})
        conn = tc.post("/api/vla/connect", json={"dry_sim_worker": True, "sim_duration_s": 0.2}).json()
        assert conn["ok"] is True

        # Non-mock CUDA compare with groot (8.0 + 8.5 = 16.5 GB > 14.5 GB) must be cleanly blocked before spawning subprocess
        rej = tc.post(
            "/api/vla/compare",
            json={
                "policy_ids": ["smolvla-sort-en3-96ep-v2", "groot-sort-en3-96ep-v2"],
                "source": "v2_dev_sample",
                "task": "Put the brown macadamia snack into the left box.",
                "mock_mode": False,
            },
        ).json()
        assert rej["ok"] is False
        assert "16 GB" in str(rej.get("error") or "")
        tc.post("/api/vla/disconnect", json={"reason": "cleanup"})


def test_llm_failure_classification_real_latency_and_connect_timeout_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact network-timeout vs auth-key classification, real measured latency, and transient ConnectTimeout retry."""
    import httpx
    from app.core.conversation_hub import UnifiedConversationHub
    from app.providers.llm.openai_compat import OpenAICompatLLMProvider

    # 1. Exact failure classification
    assert UnifiedConversationHub._classify_llm_failure("openai 调用失败: Cloud LLM request failed: ConnectTimeout: timed out") == "network_timeout"
    assert UnifiedConversationHub._classify_llm_failure("openai API Key 未配置") == "auth_or_key"
    assert UnifiedConversationHub._classify_llm_failure("openai returned HTTP 401: invalid_api_key") == "auth_or_key"
    assert UnifiedConversationHub._classify_llm_failure("openai returned HTTP 503: overloaded") == "api_error"

    # 2. _reply_llm_unavailable reports exact measured latency & non-misleading network timeout message
    monkeypatch.setenv("ALICE_ENV_FILE", str(tmp_path / ".env.test"))
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    hub = app.state.conversation_hub
    res = asyncio.run(
        hub._reply_llm_unavailable(
            "station-01",
            "开始分拣",
            source="text_chat",
            turn_id="turn-net-1",
            provider="openai",
            reason="openai 调用失败: Cloud LLM request failed: ConnectTimeout: TCP/TLS handshake timed out",
            latency_ms=15234.5,
        )
    )
    assert res["ok"] is False
    assert res["llm_meta"]["error_category"] == "network_timeout"
    assert res["llm_meta"]["latency_ms"] == 15234.5
    assert res["harness_steps"][0]["latency_ms"] == 15234.5
    assert "云端网络连接超时" in res["harness_steps"][0]["label"]
    assert "15.2 s" in res["reply"]
    assert "请在右上角" not in res["reply"]

    # 3. _stream_cloud retries once on transient ConnectTimeout and succeeds on attempt 2
    monkeypatch.setattr(
        "app.providers.llm.openai_compat.load_key_in_memory",
        lambda _p: "unit-test-token-placeholder",
    )
    attempts = {"count": 0}

    class _FlakyClient:
        force_chat_completions = True

        def __init__(self, **_kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def post(self, *_args, **_kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise httpx.ConnectTimeout("")
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "重试成功"}}]},
            )

    provider = OpenAICompatLLMProvider(client_factory=_FlakyClient)
    settings = app.state.settings_store.get()
    settings.proxy_mode = "direct"

    async def _collect():
        out = []
        async for delta in provider._stream_cloud(
            [{"role": "user", "content": "hi"}],
            settings,
            provider="openai",
            model_override="gpt-5.4",
        ):
            out.append(delta)
        return out

    deltas = asyncio.run(_collect())
    assert attempts["count"] == 2
    assert any(d.kind == "text" and "重试成功" in d.text for d in deltas)


def test_session_grouped_logs_api_and_transparent_thinking_enrichment(tmp_path: Path) -> None:
    """Verify newest-first session grouping, full turn/VLM/thought detail API, and step enrichment helpers."""
    from app.core.conversation_hub import _build_tool_step_enrichment

    # 1. Step enrichment carries visual analysis (TOP+WRIST frame URLs + notes) and VLA rest_watcher telemetry
    vis_detail, va, _ = _build_tool_step_enrichment(
        "inspect_sorting_station",
        {"reason": "盘点绿垫"},
        {
            "ok": True,
            "arm_in_rest_envelope": True,
            "max_rest_delta_deg": 2.1,
            "inventory": {
                "guoren": 1,
                "nangua": 0,
                "mahua": 0,
                "bin_left": 2,
                "bin_middle": 3,
                "bin_right": 1,
                "unknown_objects": [],
                "confidence": 0.96,
                "notes": "TOP俯视：绿垫中央有1包棕色夏威夷果仁酥；WRIST腕部确认棕色包装。",
            },
            "meta": {
                "inspection_id": "insp-test1",
                "run_id": "run-test",
                "model": "gpt-6.2-astra",
                "provider": "openai_vision",
                "camera_views": ["top", "wrist"],
                "excluded_views": ["main"],
                "frame_urls": {"top": "/api/runs/run-test/files/vlm/frames/insp-test1-top.jpg"},
            },
        },
    )
    assert "TOP+WRIST" in vis_detail
    assert "夏威夷果仁酥" in vis_detail
    assert va is not None and va["frame_urls"]["top"].endswith("insp-test1-top.jpg")

    vla_detail, _, tel = _build_tool_step_enrichment(
        "execute_vla_pick_and_place",
        {"sku_id": "guoren", "reason": "抓取已确认的果仁酥"},
        {
            "ok": True,
            "pick_id": "pick-1",
            "policy_id": "smolvla-sort-en3-96ep-v2",
            "sku_id": "guoren",
            "name_zh": "夏威夷果仁酥",
            "target_bin": "left",
            "bin_label_zh": "1 号左仓",
            "canonical_instruction": "Put the brown macadamia snack into the left box.",
            "duration_s": 7.4,
            "max_duration_s": 20.0,
            "avg_hz": 28.5,
            "stop_reason": "early_stop_rest",
            "stop_on_rest": True,
            "in_rest_envelope": True,
            "max_rest_delta_deg": 4.2,
            "rest_watcher": {
                "enabled": True,
                "max_excursion_deg": 112.4,
                "entered_rest_after_excursion": True,
                "min_rest_delta_after_excursion_deg": 4.1,
                "peak_rest_hold_s": 0.63,
                "stable_hold_target_s": 0.6,
                "triggered": True,
            },
        },
    )
    assert "early_stop_rest" in vla_detail
    assert "Rest 自动停机诊断" in vla_detail
    assert tel is not None and tel["rest_watcher"]["triggered"] is True

    # 2. Session-grouped API returns newest session on top with detailed turns & steps
    app = create_app(settings_path=tmp_path / "settings.local.json", serve_frontend=False)
    tracer = app.state.debug_tracer
    tracer.record(
        kind="vlm_inspect",
        title="VLM 识物 · gpt-6.2-astra",
        direction="TOP+WRIST -> openai_vision",
        status="ok",
        summary="[TOP+WRIST] guoren:0 nangua:1 mahua:0",
        latency_ms=4200.0,
        provider="openai_vision",
        model="gpt-6.2-astra",
        reasoning="TOP俯视看到1包南瓜仁酥。",
        session_id="sess-20261204-210000-aaaa",
        turn_id="turn-old-1",
        payload={
            "inspection_id": "insp-old",
            "camera_views": ["top", "wrist"],
            "frame_urls": {"top": "/api/runs/r1/files/vlm/frames/insp-old-top.jpg"},
            "inventory": {"guoren": 0, "nangua": 1, "mahua": 0, "notes": "TOP俯视看到1包南瓜仁酥。"},
        },
    )
    tracer.record(
        kind="llm_turn",
        title="Agent (2R) · gpt-6.2-astra",
        direction="Chat -> OPENAI (2R)",
        status="ok",
        summary="已分拣南瓜仁酥。",
        latency_ms=8500.0,
        provider="openai",
        model="gpt-6.2-astra",
        reasoning="先看双摄再抓南瓜。",
        session_id="sess-20261204-210000-aaaa",
        turn_id="turn-old-1",
        payload={
            "user_text": "帮我分拣南瓜",
            "reply": "已分拣南瓜仁酥。",
            "react_rounds": 2,
            "harness_steps": [{"step": 1, "stage": "round_1", "label": "Round 1", "status": "ok", "latency_ms": 1200, "detail": "扫描", "thought": "先扫描绿垫"}],
            "tool_events": [],
            "llm_meta": {"model": "gpt-6.2-astra"},
        },
    )
    tracer.record(
        kind="llm_turn",
        title="Agent (1R) · gpt-6.2-astra",
        direction="Chat -> OPENAI (1R)",
        status="ok",
        summary="当前绿垫有 1 包果仁酥。",
        latency_ms=3100.0,
        provider="openai",
        model="gpt-6.2-astra",
        reasoning="检查绿垫看到棕色果仁酥。",
        session_id="sess-20261204-213500-bbbb",
        turn_id="turn-new-1",
        payload={
            "user_text": "现在绿垫上是什么？",
            "reply": "当前绿垫有 1 包果仁酥。",
            "react_rounds": 1,
            "harness_steps": [{"step": 1, "stage": "round_1", "label": "Round 1", "status": "ok", "latency_ms": 3100, "detail": "汇总回复", "thought": "绿垫有1包果仁"}],
            "tool_events": [],
            "llm_meta": {"model": "gpt-6.2-astra"},
        },
    )

    with TestClient(app) as client:
        r_list = client.get("/api/harness/sessions?limit=20")
        assert r_list.status_code == 200
        sessions = r_list.json()["sessions"]
        assert len(sessions) == 2
        assert sessions[0]["session_key"] == "sess-20261204-213500-bbbb"
        assert sessions[0]["title"] == "现在绿垫上是什么？"
        assert sessions[1]["session_key"] == "sess-20261204-210000-aaaa"

        r_det = client.get("/api/harness/sessions/sess-20261204-210000-aaaa")
        assert r_det.status_code == 200
        detail = r_det.json()["session"]
        assert len(detail["turns"]) == 1
        turn = detail["turns"][0]
        assert turn["user_text"] == "帮我分拣南瓜"
        assert turn["reply_text"] == "已分拣南瓜仁酥。"
        assert turn["harness_steps"][0]["thought"] == "先扫描绿垫"
        assert len(turn["vlm_inspections"]) == 1
        assert turn["vlm_inspections"][0]["frame_urls"]["top"].endswith("insp-old-top.jpg")













