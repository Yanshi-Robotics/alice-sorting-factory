"""Phase P3 tests: SkillSupervisor, collision hard-lock, zone-aware safe release, INC-1130 firewall, and multi-VLM session Hz."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from factory_harness import StationInventorySnapshot
from app.core.debug_tracer import DebugTraceLedger
from app.core.event_bus import EventBus
from app.core.skill_supervisor import (
    SkillSupervisor,
    decide_safe_release_mode,
    estimate_gripper_loaded,
)
from app.core.tool_executor import ToolExecutionContext, ToolExecutor
from app.core.world_state import WorldStateEngine
from app.domains.factory.domain import register_factory_tools
from app.infra.settings import SettingsStore
from app.providers.vision.adaptive_supervisor import (
    AdaptiveVisualRateController,
    SupervisionTickResult,
)


class _StubRobotWorker:
    def __init__(self, world_state: WorldStateEngine) -> None:
        self.worker_state = "ready_holding"
        self.estop_latched = False
        self.last_pick_failed_out_of_rest = False
        self.inventory = StationInventorySnapshot(guoren=1, nangua=1, mahua=0, verification_state="verified")
        self._ws = world_state
        self.pause_calls: list[str] = []
        self.retract_calls: list[tuple[str, str]] = []
        self.pick_cancelled = asyncio.Event()
        self.pre_hold_stall = 0.0
        self.hold_loads: dict[str, dict[str, float]] = {}

    def get_arm_pose_status(self) -> dict[str, Any]:
        return {"in_rest_envelope": True, "max_rest_delta_deg": 0.4, "worker_state": self.worker_state}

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

    async def trigger_return_to_rest(self, reason: str = "retract", *, release_mode: str = "auto") -> dict[str, Any]:
        if bool(self._ws.snapshot_dict().get("collision_hard_locked")):
            return {
                "ok": False,
                "collision_hard_locked": True,
                "human_help_required": True,
                "reason": "collision_hard_locked",
            }
        self.retract_calls.append((reason, release_mode))
        return {"ok": True, "reached_rest": True, "release_mode_executed": release_mode, "phases_executed": ["s1_release", "s2_lift", "s3_park_rest"]}

    async def execute_single_vla_pick(
        self,
        sku_id: str,
        *,
        max_duration_s: float | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        try:
            await asyncio.wait_for(self.pick_cancelled.wait(), timeout=0.6)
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


class _StubVlmService:
    async def inspect(self, **_kwargs: Any) -> tuple[StationInventorySnapshot, dict[str, Any]]:
        inv = StationInventorySnapshot(guoren=1, nangua=0, mahua=0, verification_state="verified", notes="clear view")
        return inv, {
            "provider": "ollama",
            "model": "qwen3-vl:4b",
            "latency_ms": 820.0,
            "camera_views": ["top", "wrist"],
            "frame_urls": {"top": "/api/runs/r1/vlm/top.jpg", "wrist": "/api/runs/r1/vlm/wrist.jpg"},
        }


def test_gripper_3signal_fusion_and_zone_aware_release_matrix() -> None:
    est_loaded = estimate_gripper_loaded(
        pre_hold_stall_deg=18.4,
        hold_joint_loads={"gripper.pos": {"load": 320.0, "current": 190.0}},
        vlm_gripper_loaded=True,
    )
    assert est_loaded.loaded is True
    assert est_loaded.confidence >= 0.85

    est_empty = estimate_gripper_loaded(
        pre_hold_stall_deg=0.4,
        hold_joint_loads={"gripper.pos": {"load": 14.0, "current": 9.0}},
        vlm_gripper_loaded=False,
    )
    assert est_empty.loaded is False

    # L1 Collision ALWAYS hard-locks -> NEVER release jaws!
    mode_col, msg_col = decide_safe_release_mode(
        anomaly_class="COLLISION_OR_JAM", gripper_loaded=True, workspace_zone="ZONE_MAT", hand_present=False
    )
    assert mode_col == "collision_hard_lock"
    assert "human help" in msg_col

    # Loaded over ZONE_BIN_2 (12-04 f723) -> carry_to_mat_and_release
    mode_bin, _ = decide_safe_release_mode(
        anomaly_class="WRONG_SKU_GRASPED", gripper_loaded=True, workspace_zone="ZONE_BIN_2", hand_present=False
    )
    assert mode_bin == "carry_to_mat_and_release"

    # Loaded over ZONE_MAT, hand clear -> open_and_lift
    mode_mat, _ = decide_safe_release_mode(
        anomaly_class="WRONG_SKU_GRASPED", gripper_loaded=True, workspace_zone="ZONE_MAT", hand_present=False
    )
    assert mode_mat == "open_and_lift"

    # Loaded over ZONE_MAT, hand present -> wait_hand_then_open_and_lift
    mode_hand, _ = decide_safe_release_mode(
        anomaly_class="HAND_INTRUSION", gripper_loaded=True, workspace_zone="ZONE_MAT", hand_present=True
    )
    assert mode_hand == "wait_hand_then_open_and_lift"

    # Empty jaws -> none
    mode_empty, _ = decide_safe_release_mode(
        anomaly_class="WRONG_BIN_HEADING", gripper_loaded=False, workspace_zone="ZONE_BIN_2", hand_present=False
    )
    assert mode_empty == "none"


@pytest.mark.asyncio
async def test_skill_supervisor_collision_hard_lock_and_wrong_bin_carry_to_mat(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    bus = EventBus()
    ws = WorldStateEngine(event_bus=bus)
    worker = _StubRobotWorker(ws)
    sup = SkillSupervisor(
        robot_worker=worker,
        world_state=ws,
        settings_store=store,
        adaptive_supervisor=AdaptiveVisualRateController(active_hz=10.0),
        event_bus=bus,
        monitor_hz=25.0,
    )

    # Scenario A: VLM visual tick detects WRONG_SKU_GRASPED while arm is over ZONE_BIN_2 (f723) holding pouch!
    ws.update_kinematics(
        {
            "shoulder_pan.pos": -8.31,
            "shoulder_lift.pos": 27.62,
            "elbow_flex.pos": -31.8,
            "wrist_flex.pos": 37.89,
            "wrist_roll.pos": -2.8,
            "gripper.pos": 25.0,
        },
        in_rest=False,
        worker_state="running_sort",
    )
    worker.pre_hold_stall = 17.5
    worker.hold_loads = {"gripper.pos": {"load": 310.0, "current": 185.0}}
    seen_ticks: list[SupervisionTickResult] = []

    async def _wrong_sku_vlm(_ctx: dict[str, Any]) -> SupervisionTickResult:
        return SupervisionTickResult(
            tick_id="tk-1",
            provider="ollama",
            model="qwen3-vl:4b",
            tier="supervise",
            configured_hz=1.0,
            measured_rolling_hz=1.05,
            instant_hz=1.18,
            latency_ms=845.0,
            status="anomaly",
            anomaly_class="WRONG_SKU_GRASPED",
            gripper_loaded=True,
            gripped_sku="guoren",
            recommended_stop="hold_and_carry_to_mat",
            world_version=ws.world_version,
            frame_urls={"top": "/api/runs/r1/vlm/top.jpg", "wrist": "/api/runs/r1/vlm/wrist.jpg"},
            summary="目标为 nangua 但夹爪抓取了棕色 guoren 且正移向 2 号中仓！",
        )

    res_wrong = await sup.execute_supervised_pick(
        sku_id="nangua",
        target_bin="middle",
        visual_supervise_fn=_wrong_sku_vlm,
        on_supervision_tick=lambda t: asyncio.sleep(0, result=seen_ticks.append(t)),
        auto_safe_release_on_anomaly=True,
    )
    assert res_wrong["ok"] is False
    assert res_wrong["anomaly_class"] == "WRONG_SKU_GRASPED"
    assert res_wrong["human_help_required"] is False
    assert res_wrong["gripper_estimate"]["loaded"] is True
    assert res_wrong["recommended_release_mode"] == "carry_to_mat_and_release"
    # v2.0.1 balanced preset requires 2 consecutive WRONG_SKU_GRASPED ticks to prevent single-frame false abort (KI-20261205-03)
    assert len(seen_ticks) == 2
    assert worker.retract_calls == [("supervised_safe_release:WRONG_SKU_GRASPED", "carry_to_mat_and_release")]

    # Scenario B: Collision / Jam hard-lock -> NEVER opens jaws or auto-retracts, sets human_help_required=True!
    worker.pick_cancelled.clear()
    worker.retract_calls.clear()
    ws.trigger_collision_lock("tracking_err_22deg_on_shoulder_lift")
    res_col = await sup.execute_supervised_pick(
        sku_id="guoren",
        target_bin="left",
        auto_safe_release_on_anomaly=True,
    )
    assert res_col["ok"] is False
    assert res_col["anomaly_class"] == "COLLISION_OR_JAM"
    assert res_col["human_help_required"] is True
    assert res_col["recommended_release_mode"] == "collision_hard_lock"
    assert worker.retract_calls == []  # NEVER auto-retract or release jaws on collision!


@pytest.mark.asyncio
async def test_inc1130_firewall_world_version_fence_and_in_motion_inspect(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    ws = WorldStateEngine()
    worker = _StubRobotWorker(ws)
    vlm = _StubVlmService()
    executor = ToolExecutor()
    register_factory_tools(
        executor,
        {
            "robot_worker": worker,
            "vlm_service": vlm,
            "settings_store": store,
            "world_state": ws,
            "adaptive_supervisor": AdaptiveVisualRateController(),
        },
    )

    # 1. INC-1130 Firewall: voice_front MUST NOT see or execute ANY of the 6 physical/vision tools!
    voice_names = {s.name for s in executor.list_specs("voice_front")}
    assert voice_names == {"dispatch_station_task", "cancel_station_task", "get_station_status", "set_avatar_expression"}
    for forbidden in (
        "get_world_state",
        "get_arm_pose_status",
        "inspect_sorting_station",
        "execute_vla_pick_and_place",
        "pause_arm_hold",
        "return_arm_to_rest",
        "wait_for_workspace_event",
    ):
        vf_ctx = ToolExecutionContext(session_id="s1", call_id="c1", source="voice", allowed_scope="voice_front")
        r = await executor.execute(forbidden, "{}", vf_ctx)
        assert r["ok"] is False
        assert r["reason"] == "tool_scope_forbidden"

    # return_arm_to_rest MUST now be mutating=True
    ret_spec = next(s for s in executor.list_specs("react") if s.name == "return_arm_to_rest")
    assert ret_spec.mutating is True

    # 2. In-motion inspect_sorting_station is ALLOWED (blind ban lifted!) with occlusion_warning
    worker.worker_state = "running_sort"
    r_ctx = ToolExecutionContext(session_id="s1", call_id="c2", source="text_chat", allowed_scope="react")
    insp_res = await executor.execute("inspect_sorting_station", '{"reason": "in-motion check"}', r_ctx)
    assert insp_res["ok"] is True
    assert insp_res["arm_moving"] is True
    assert "occlusion_warning" in insp_res

    # 3. Optimistic world_version fence blocks stale pick plan
    worker.worker_state = "ready_holding"
    cur_wv = ws.world_version
    stale_pick = await executor.execute(
        "execute_vla_pick_and_place",
        f'{{"sku_id": "guoren", "expected_world_version": {cur_wv + 99}}}',
        r_ctx,
    )
    assert stale_pick["ok"] is False
    assert stale_pick["reason"] == "precondition_world_version_changed"


def test_session_tracks_distinct_vlm_hz_and_chronological_segments(tmp_path: Path) -> None:
    ledger = DebugTraceLedger(persist_path=tmp_path / "traces.jsonl")
    sid = "sess-multi-vlm-hz"

    # Segment 1: Ollama qwen3-vl:4b (2 fast supervision ticks ~0.9 Hz)
    for idx in range(2):
        ledger.record(
            kind="vlm_supervise",
            title=f"Supervise #{idx+1} · qwen3-vl:4b",
            direction="SkillSupervisor → OLLAMA",
            latency_ms=820.0 + idx * 40.0,
            provider="ollama",
            model="qwen3-vl:4b",
            session_id=sid,
            turn_id="t1",
            payload={"tier": "supervise", "measured_rolling_hz": 0.92, "instant_hz": 1.19},
        )
    # Segment 2: Switched mid-session to OpenAI gpt-5.4-mini (~0.42 Hz)
    ledger.record(
        kind="vlm_inspect",
        title="Inspect · gpt-5.4-mini",
        direction="VLM → OPENAI",
        latency_ms=2380.0,
        provider="openai",
        model="gpt-5.4-mini",
        session_id=sid,
        turn_id="t2",
        payload={"tier": "inspect", "measured_rolling_hz": 0.42, "instant_hz": 0.42},
    )
    # Segment 3: Switched mid-session to DeepSeek deepseek-flash (~0.13 Hz)
    ledger.record(
        kind="vlm_inspect",
        title="Inspect · deepseek-flash",
        direction="VLM → DEEPSEEK",
        latency_ms=7600.0,
        provider="deepseek",
        model="deepseek-flash",
        session_id=sid,
        turn_id="t3",
        payload={"tier": "inspect", "measured_rolling_hz": 0.13, "instant_hz": 0.13},
    )

    detail = ledger.get_session_detail(sid)
    assert detail is not None
    breakdown = detail["vlm_model_breakdown"]
    segments = detail["vlm_rate_segments"]
    assert len(breakdown) == 3
    assert len(segments) == 3
    by_mod = {row["model"]: row for row in breakdown}
    assert by_mod["qwen3-vl:4b"]["count"] == 2
    assert by_mod["qwen3-vl:4b"]["effective_hz"] > by_mod["gpt-5.4-mini"]["effective_hz"] > by_mod["deepseek-flash"]["effective_hz"]
    assert [s["model"] for s in segments] == ["qwen3-vl:4b", "gpt-5.4-mini", "deepseek-flash"]
