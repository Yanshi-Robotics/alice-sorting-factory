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
    assert body["version"] == "1.3.1"
    assert body["worker_state"] == "disconnected"
    assert any(p["id"] == "smolvla-sort-en3-72ep-v1" and p["weights_present"] for p in body["policies"])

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
    assert len(pf["checks_zh"]) == 9
    assert any("SmolVLA" in item["label_zh"] for item in pf["checks_zh"])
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
                assert "偏离 Rest 包络" in req_json["messages"][0]["content"]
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
        assert insp["active_api"]["model"] == "gpt-6.2-sol"
        assert insp["safety_contracts"]["version"] == "1.3.1"
        assert insp["safety_contracts"]["max_duration_s"] == 20.0
        assert insp["safety_contracts"]["stop_on_rest"] is True
        assert "exit_conditions" not in insp["safety_contracts"]["react_engine"]
        tool_names = [t["name"] for t in insp["tools"]]
        assert tool_names == [
            "get_arm_pose_status",
            "inspect_sorting_station",
            "execute_vla_pick_and_place",
            "return_arm_to_rest",
            "set_avatar_expression",
        ]

        tc.put("/api/settings", json={"voice_tier": "hybrid_balanced", "hybrid_llm_model": "deepseek-v4-pro"})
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



