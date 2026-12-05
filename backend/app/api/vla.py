"""VLA lifecycle, preflight, direct deterministic robot controls (zero LLM), and E-Stop FastAPI routes."""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from factory_harness import (
    DEFAULT_SKU_REGISTRY,
    PolicyCompareRequest,
    PolicySelectRequest,
    PolicySwitchRequest,
    SkuSlotId,
    parse_sort_requests_from_text,
)
from app.core.conversation_hub import UnifiedConversationHub
from app.core.tool_executor import ToolExecutionContext, ToolExecutor
from app.infra.settings import SettingsStore, list_manifest_policies, select_policy_in_config
from app.robotics.supervisor import VlaSupervisorManager

router = APIRouter(tags=["vla", "sorting"])


class ConnectVlaRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dry_sim_worker: bool = False
    sim_duration_s: float | None = Field(default=None, ge=0.1, le=30.0)


class DisconnectVlaRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = "operator_disconnect"
    safe_park_first: bool = False


class AutoSortRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = "default"


class SpecificSortItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku_id: SkuSlotId
    quantity: int = Field(default=1, ge=1, le=5)


class SpecificSortRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = "default"
    text: str | None = None
    items: list[SpecificSortItem] | None = None
    max_duration_s: float | None = Field(default=None, ge=0.15, le=60.0)


class ReasonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = "operator_action"


@router.get("/api/vla/preflight")
@router.get("/api/robot/vla/preflight")
async def get_vla_preflight(request: Request, deep: bool = True) -> dict[str, Any]:
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    return await asyncio.to_thread(mgr.preflight, deep_probe=deep)


@router.get("/api/vla/policies")
async def get_vla_policies() -> dict[str, Any]:
    return {"ok": True, "policies": list_manifest_policies()}


@router.post("/api/vla/select-policy")
async def post_vla_select_policy(payload: PolicySelectRequest, request: Request) -> dict[str, Any]:
    """Persist selected VLA policy from policies/MANIFEST.json into config/config.yaml (when disconnected)."""
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    store: SettingsStore = request.app.state.settings_store
    if mgr.is_hardware_connected():
        return {
            "ok": False,
            "mode": "rejected",
            "worker_state": mgr.worker_state,
            "error": "真机已连接，请使用 POST /api/vla/switch-policy 在 IDLE 持位状态热切换，或先断开连接后再修改默认策略。",
            "snapshot": mgr.snapshot(),
        }
    try:
        updated, entry = select_policy_in_config(
            payload.policy_id,
            store=store,
            n_action_steps=payload.n_action_steps,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "mode": "config_updated",
        "policy_id": updated.robot.policy_id,
        "policy_family": updated.robot.policy_family,
        "checkpoint_path": updated.robot.checkpoint_path,
        "base_vlm_path": updated.robot.base_vlm_path,
        "n_action_steps": updated.robot.n_action_steps,
        "chunk_size": int(entry.get("chunk_size", 40 if entry["family"] == "groot" else 50)),
        "worker_state": mgr.worker_state,
        "snapshot": mgr.snapshot(),
    }


@router.post("/api/vla/switch-policy")
async def post_vla_switch_policy(payload: PolicySwitchRequest, request: Request) -> dict[str, Any]:
    """Select policy in config (if disconnected) or zero-drop hot-switch in IDLE (if connected)."""
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    return await mgr.switch_active_policy(payload.policy_id, n_action_steps=payload.n_action_steps)


@router.get("/api/vla/compare/dev-samples")
async def get_vla_compare_dev_samples(request: Request) -> dict[str, Any]:
    """List locally cached V2 dev frames for zero-hardware Debug Compare mode."""
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    return await mgr.list_compare_dev_samples()


@router.post("/api/vla/compare")
async def post_vla_compare(payload: PolicyCompareRequest, request: Request) -> dict[str, Any]:
    """Run sequential 16 GB VRAM-safe multi-policy comparison on live cameras or a V2 dev sample."""
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    return await mgr.run_policy_comparison(payload)


@router.get("/api/vla/status")
@router.get("/api/orders")
async def get_vla_status(request: Request) -> dict[str, Any]:
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    return {"ok": True, **mgr.snapshot()}


@router.post("/api/vla/connect")
async def post_vla_connect(
    request: Request, payload: ConnectVlaRequest | None = None
) -> dict[str, Any]:
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    dry = bool(payload.dry_sim_worker) if payload else False
    sim_dur = payload.sim_duration_s if payload else None
    return await mgr.connect_vla_worker(dry_sim_worker=dry, sim_duration_s=sim_dur)


@router.post("/api/vla/disconnect")
async def post_vla_disconnect(request: Request) -> dict[str, Any]:
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    reason = "operator_disconnect"
    safe_park_first = False
    raw_body = await request.body()
    if raw_body and raw_body.strip():
        from fastapi import HTTPException
        from pydantic import ValidationError

        try:
            parsed = DisconnectVlaRequest.model_validate_json(raw_body)
            reason = parsed.reason
            safe_park_first = parsed.safe_park_first
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
    if safe_park_first:
        return await mgr.safe_disconnect_for_page_unload(reason=reason)
    return await mgr.disconnect_vla_worker(reason=reason)


@router.post("/api/vla/auto-sort")
async def post_auto_sort(
    request: Request, payload: AutoSortRequest | None = None
) -> dict[str, Any]:
    """Bridge 3D stage auto-sort button into the unified System-2 VLM ReAct orchestrator."""
    sid = payload.session_id if payload else "default"
    bridge = getattr(request.app.state, "station_bridge", None)
    goal = "请先用双摄扫描工作台绿垫，再把桌上的目标物料逐件分拣归入对应分拣仓。"
    if bridge is not None:
        return await bridge.dispatch_task(session_id=sid, goal=goal, source="ui_auto_sort")
    hub: UnifiedConversationHub = request.app.state.conversation_hub
    return await hub.run_turn(sid, goal, source="ui_auto_sort")


@router.post("/api/vla/sort")
@router.post("/api/orders")
async def post_specific_sort(payload: SpecificSortRequest, request: Request) -> dict[str, Any]:
    """Direct deterministic single-SKU VLA rollout (zero LLM; preempts any active chat/VLA/retract)."""
    executor: ToolExecutor = request.app.state.tool_executor
    hub: UnifiedConversationHub = request.app.state.conversation_hub
    profile = getattr(request.app.state, "station_profile", None)
    if payload.items is not None:
        items = [i.model_dump(mode="json") for i in payload.items]
    else:
        items = parse_sort_requests_from_text(payload.text or "", profile=profile)
    if not items:
        return {"ok": False, "reason": "未能识别需要分拣的目标物料。"}
    hub.cancel_all_turns()
    sku_id = items[0]["sku_id"]
    sku_map = profile.sku_map if profile is not None else DEFAULT_SKU_REGISTRY
    entry = sku_map.get(sku_id) or DEFAULT_SKU_REGISTRY.get(sku_id)
    short_name = entry.short_name_zh if entry is not None else sku_id
    args: dict[str, Any] = {"sku_id": sku_id, "reason": f"ui_direct_sort:{short_name}"}
    if payload.max_duration_s is not None:
        args["max_duration_s"] = payload.max_duration_s
    ctx = ToolExecutionContext(session_id=payload.session_id or "default", source="ui_sort", allowed_scope="react")
    return await executor.execute("execute_vla_pick_and_place", args, ctx)


@router.post("/api/vla/return-to-rest")
@router.post("/api/robot/vla/return-to-rest")
async def post_return_to_rest(request: Request, payload: ReasonRequest | None = None) -> dict[str, Any]:
    """Direct deterministic Return-to-Rest (<35 ms preemption, zero LLM)."""
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    hub: UnifiedConversationHub = request.app.state.conversation_hub
    hub.cancel_all_turns()
    return await mgr.trigger_return_to_rest(reason=payload.reason if payload else "operator_return_to_rest")


@router.post("/api/vla/cancel")
@router.post("/api/orders/cancel")
async def post_cancel_sort(request: Request, payload: ReasonRequest | None = None) -> dict[str, Any]:
    """Direct deterministic stop/hold-position cancel (<35 ms, zero LLM)."""
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    hub: UnifiedConversationHub = request.app.state.conversation_hub
    hub.cancel_all_turns()
    return await mgr.cancel_queue(reason=payload.reason if payload else "operator_cancel")


@router.post("/api/estop")
async def post_estop(request: Request, payload: ReasonRequest | None = None) -> dict[str, Any]:
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    return await mgr.trigger_estop(reason=payload.reason if payload else "operator_estop")


@router.post("/api/estop/reset")
async def post_estop_reset(request: Request) -> dict[str, Any]:
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    return await mgr.reset_estop()


@router.post("/api/vla/collision-lock/clear")
@router.post("/api/collision-lock/clear")
async def post_clear_collision_lock(request: Request, payload: ReasonRequest | None = None) -> dict[str, Any]:
    """Explicit human-operator clearance of L1 COLLISION_HARD_LOCK after inspecting physical jam/obstacle."""
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    reason = (payload.reason if payload and payload.reason else "operator_inspected_and_cleared").strip()
    return await mgr.clear_collision_lock(reason=reason)
