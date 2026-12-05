"""Factory domain models, persona helpers, strictly scoped VLM ReAct tools + thin Voice Front-End bridge tools.

Dragon-Level Architecture Invariant (INC-20261130-ALICE-REALTIME-HIJACK-VLM-REACT):
- `scope="react"` (Unified VLM `UnifiedConversationHub` ONLY): `get_arm_pose_status`, `inspect_sorting_station`,
  `execute_vla_pick_and_place` (with general epistemic/physical preconditions), `return_arm_to_rest`.
- `scope="voice_front"` (OpenAI Realtime / Gemini Live ONLY): `dispatch_station_task`, `cancel_station_task`,
  `get_station_status`.
- `scope=("react", "voice_front")`: silent `set_avatar_expression`.
"""
from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from factory_harness import (
    DEFAULT_SKU_REGISTRY,
    DEFAULT_STATION_PROFILE,
    OPENING_GREETINGS,
    SKU_IDS,
    SUPPORTED_EMOTIONS,
    SUPPORTED_GESTURES,
    SUPPORTED_MOODS,
    LanguagePolicy,
    PromptCompiler,
    SkuSlotId,
    StationInventorySnapshot,
    StationProfileSpec,
    WorldSnapshot,
    build_react_tool_definitions,
    build_voice_frontend_tool_definitions,
    resolve_effective_language,
)
from app.core.expression_tags import (
    VALID_MOODS,
    emotion_to_mood,
    mood_to_expression,
    normalize_emotion,
    normalize_gesture,
)
from app.core.tool_executor import ToolExecutionContext, ToolExecutor, ToolSpec

ALICE_TTS_VOCAL_INSTRUCTIONS = (
    "Speak as Alice, the bright, warm, capable AI Chief Dispatch Officer of a sleek Cyber Sorting Factory. "
    "Crisp, natural conversational Mandarin or English with lively rhythm, friendly warmth, and zero robotic stiffness."
)

ALICE_DIALOGUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reply_zh": {"type": "string"},
        "emotion": {"type": "string", "enum": list(SUPPORTED_EMOTIONS)},
        "gesture": {"type": "string", "enum": list(SUPPORTED_GESTURES)},
        "action": {
            "type": "string",
            "enum": [
                "none",
                "get_arm_pose_status",
                "inspect_sorting_station",
                "execute_vla_pick_and_place",
                "return_arm_to_rest",
            ],
        },
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sku_id": {"type": "string", "enum": list(SKU_IDS)},
                    "quantity": {"type": "integer", "minimum": 1, "maximum": 5},
                },
                "required": ["sku_id", "quantity"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["reply_zh", "emotion", "gesture", "action", "items"],
    "additionalProperties": False,
}

# Dragon-Level Invariant: Realtime tools are ONLY the thin voice-front-end bridge tools (+ silent expression).
REALTIME_TOOLS: list[dict[str, Any]] = build_voice_frontend_tool_definitions("zh-CN")
REACT_TOOLS: list[dict[str, Any]] = build_react_tool_definitions("zh-CN")
SILENT_TOOLS: frozenset[str] = frozenset({"set_avatar_expression"})


def build_alice_realtime_instructions(
    inventory: StationInventorySnapshot | None = None,
    language: str = "zh-CN",
    profile: StationProfileSpec | None = None,
) -> str:
    compiler = PromptCompiler(profile=profile)
    snap = WorldSnapshot(inventory=inventory or StationInventorySnapshot())
    return compiler.compile(
        target="openai_realtime",
        language_policy=LanguagePolicy(mode="en-US" if language == "en-US" else "zh-CN"),
        snapshot=snap,
    ).instructions


ALICE_REALTIME_INSTRUCTIONS: str = build_alice_realtime_instructions()


def format_inventory_context(
    inventory: StationInventorySnapshot | None = None,
    profile: StationProfileSpec | None = None,
) -> str:
    inv = inventory or StationInventorySnapshot()
    active = profile or DEFAULT_STATION_PROFILE
    mat_str = " / ".join(f"{sku.short_name_zh} x{inv.count_on_mat(sku.sku_id)}" for sku in active.skus)
    bin_str = " / ".join(f"{b.short_zh or b.bin_id} {inv.count_in_bin(b.bin_id)}" for b in active.bins)
    return f"绿垫待分拣：{mat_str}；各仓已归位：{bin_str}。"


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReasonOptionalArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str | None = None


class ReturnToRestArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    release_mode: str = Field(default="auto")
    reason: str | None = None


class WaitForWorkspaceEventArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    wait_for: str = Field(default="any")
    timeout_s: float = Field(default=8.0, ge=0.5, le=30.0)
    reason: str | None = None


class QueryRunLogsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope: str = Field(default="recent_turns")
    limit: int = Field(default=5, ge=1, le=10)
    keyword: str | None = Field(default=None, max_length=100)


class ExecuteVlaPickArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku_id: SkuSlotId
    max_duration_s: float | None = Field(default=None, ge=0.15, le=60.0)
    slice_timeout_s: float | None = Field(default=None, ge=0.15, le=60.0)  # legacy alias
    expected_world_version: int | None = Field(default=None, ge=0)
    reason: str | None = None
    force_blind: bool = False


class DispatchStationTaskArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goal: str = Field(min_length=1, max_length=600)


class SetExpressionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    emotion: str | None = None
    gesture: str | None = None
    mood: str | None = None


def register_factory_tools(executor: ToolExecutor, deps: dict[str, Any]) -> None:
    """Register strictly separated VLM ReAct tools (`react`) and Voice Front-End bridge tools (`voice_front`)."""
    supervisor = deps["robot_worker"]
    vlm_service = deps["vlm_service"]
    settings_store = deps.get("settings_store")
    station_bridge = deps.get("station_bridge")
    world_state = deps.get("world_state")
    skill_supervisor = deps.get("skill_supervisor")
    adaptive_supervisor = deps.get("adaptive_supervisor")
    conversation_hub = deps.get("conversation_hub")
    run_recorder = deps.get("run_recorder")
    profile: StationProfileSpec = deps.get("station_profile") or DEFAULT_STATION_PROFILE

    async def handle_get_world_state(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        pose = supervisor.get_arm_pose_status() if hasattr(supervisor, "get_arm_pose_status") else {}
        if world_state is not None:
            ws = world_state.snapshot_dict()
            return {
                "ok": True,
                **ws,
                "worker_state": getattr(supervisor, "worker_state", ws.get("worker_state", "unknown")),
                "estop_latched": bool(getattr(supervisor, "estop_latched", False)),
                "arm_in_rest_envelope": bool(pose.get("in_rest_envelope", ws.get("in_rest_envelope", True))),
                "max_rest_delta_deg": pose.get("max_rest_delta_deg", 0.0),
                "_expression": ("curious", "scan_console"),
            }
        return {
            "ok": True,
            "world_version": 0,
            "worker_state": getattr(supervisor, "worker_state", "unknown"),
            "estop_latched": bool(getattr(supervisor, "estop_latched", False)),
            "arm_in_rest_envelope": bool(pose.get("in_rest_envelope", True)),
            "max_rest_delta_deg": pose.get("max_rest_delta_deg", 0.0),
            "inventory": supervisor.inventory.to_dict() if hasattr(supervisor, "inventory") else {},
            "_expression": ("curious", "scan_console"),
        }

    async def handle_get_arm_pose(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        pose = supervisor.get_arm_pose_status()
        ws = world_state.snapshot_dict() if world_state is not None else {}
        return {
            **pose,
            "world_version": ws.get("world_version", 0),
            "workspace_zone": ws.get("workspace_zone", "ZONE_REST"),
            "collision_hard_locked": bool(ws.get("collision_hard_locked", False)),
            "_expression": ("curious", "scan_console"),
        }

    async def handle_inspect_station(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        # v2.0.0: Lift blind ban during motion — allow in-motion snapshot with explicit occlusion warning
        arm_moving = getattr(supervisor, "worker_state", "") in ("running_sort", "returning_rest")
        pose = supervisor.get_arm_pose_status()
        occlusion_warning = (
            "拍照时机械臂正在运动中（in-motion snapshot），俯视画面可能局部遮挡或运动模糊，仅适合过程监督，精准计数请待机械臂回 Rest 后复检。"
            if arm_moving
            else (
                None
                if pose["in_rest_envelope"]
                else f"拍照时机械臂偏离 Rest 安全包络 ({pose['max_rest_delta_deg']}°)，可能遮挡俯视画面；建议先调用 return_arm_to_rest。"
            )
        )
        try:
            if not arm_moving:
                await supervisor.set_avatar_mood("scanning")
            inv, meta = await vlm_service.inspect(
                mode="inspect",
                session_id=ctx.session_id,
                turn_id=ctx.turn_id,
                task_id=ctx.task_id,
                call_id=ctx.call_id,
            )
            if not arm_moving:
                await supervisor.set_inventory(inv)
                await supervisor.set_avatar_mood("idle")
            if world_state is not None:
                world_state.update_inventory(inv, model_label=str(meta.get("model") or "vlm"))
            rolling_hz = 0.0
            instant_hz = 0.0
            if adaptive_supervisor is not None:
                rolling_hz, instant_hz = adaptive_supervisor.record_tick(
                    provider=str(meta.get("provider") or "vlm"),
                    model=str(meta.get("model") or "unknown"),
                    tier="inspect",
                    latency_ms=float(meta.get("latency_ms") or 0.0),
                )
            ws_ver = int(world_state.world_version) if world_state is not None else 0
            enriched_meta = {
                **meta,
                "measured_rolling_hz": rolling_hz,
                "instant_hz": instant_hz,
                "world_version": ws_ver,
                "arm_moving": arm_moving,
            }
            out: dict[str, Any] = {
                "ok": True,
                "inventory": inv.to_dict(),
                "world_version": ws_ver,
                "arm_moving": arm_moving,
                "arm_in_rest_envelope": pose["in_rest_envelope"],
                "max_rest_delta_deg": pose["max_rest_delta_deg"],
                "meta": enriched_meta,
                "_expression": ("scanning", "scan_console"),
            }
            if occlusion_warning:
                out["occlusion_warning"] = occlusion_warning
            return out
        except Exception as exc:
            if not arm_moving:
                await supervisor.set_avatar_mood("warning")
            return {
                "ok": False,
                "arm_moving": arm_moving,
                "arm_in_rest_envelope": pose["in_rest_envelope"],
                "error": str(exc),
                "_expression": ("apologetic", "bow"),
            }

    async def handle_execute_vla_pick(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        sku_id: SkuSlotId = args["sku_id"]
        max_dur = args.get("max_duration_s")
        if max_dur is None:
            max_dur = args.get("slice_timeout_s")
        reason = str(args.get("reason") or f"{ctx.source}_pick")
        force_blind = bool(args.get("force_blind", False))
        is_direct_human_ui = ctx.source in ("ui_sort", "direct_api")

        # Validate SKU against active StationProfileSpec
        if sku_id not in profile.sku_map:
            return {
                "ok": False,
                "sku_id": sku_id,
                "reason": "unknown_sku",
                "allowed_skus": list(profile.sku_ids),
                "message": f"未知物料 SKU '{sku_id}'，当前工位支持：{', '.join(profile.sku_ids)}。",
                "_expression": ("alert_warning", "scan_console"),
            }

        # General Physical Precondition 0: Collision hard-lock blocks all autonomous actuation
        if world_state is not None and bool(world_state.snapshot_dict().get("collision_hard_locked")):
            return {
                "ok": False,
                "sku_id": sku_id,
                "reason": "precondition_collision_hard_locked",
                "human_help_required": True,
                "message": "当前处于物理碰撞/卡阻原地锁止状态，禁止继续抓取或移动，请立即人工介入排查并复位。",
                "_expression": ("alert_warning", "scan_console"),
            }

        # Optimistic Concurrency Fence: abort if workspace changed since planner observed world_version
        expected_wv = args.get("expected_world_version")
        if not is_direct_human_ui and expected_wv is not None and world_state is not None:
            ok_ver, fence_reason = world_state.check_world_version_fence(int(expected_wv))
            if not ok_ver:
                cur_ver = int(world_state.world_version)
                ws_snap_now = world_state.snapshot_dict()
                if str(fence_reason).startswith("collision_locked"):
                    fence_msg = "当前处于物理碰撞/卡阻原地锁止状态，禁止继续抓取或移动，请立即人工介入排查并复位。"
                    req_act = "human_help_required"
                elif str(fence_reason) == "human_intrusion_active":
                    fence_msg = "检测到人手仍在绿垫工作区内，已拦截抓取，请等待人手离开（wait_for_workspace_event('hand_cleared')）后再执行。"
                    req_act = "wait_for_workspace_event"
                else:
                    fence_msg = (
                        f"工作台世界状态已变更（计划基于 v{expected_wv}，当前已推进至 v{cur_ver}：{fence_reason}），"
                        "已拦截过期规划，请先重新观测确认当前工作台状态再决定下一步。"
                    )
                    req_act = "inspect_sorting_station"
                return {
                    "ok": False,
                    "sku_id": sku_id,
                    "reason": "precondition_world_version_changed",
                    "fence_reason": fence_reason,
                    "required_action": req_act,
                    "expected_world_version": int(expected_wv),
                    "current_world_version": cur_ver,
                    "world_snapshot": ws_snap_now,
                    "message": fence_msg,
                    "_expression": ("curious", "scan_console"),
                }

        pose = supervisor.get_arm_pose_status() if hasattr(supervisor, "get_arm_pose_status") else {}

        # General Physical Precondition 1: Arm out of Rest after non-clean motion
        if not is_direct_human_ui and getattr(supervisor, "last_pick_failed_out_of_rest", False) and not pose.get("in_rest_envelope", True):
            return {
                "ok": False,
                "sku_id": sku_id,
                "reason": "precondition_arm_out_of_rest",
                "legacy_reason": "arm_out_of_rest_after_timeout",
                "required_action": "return_arm_to_rest",
                "in_rest_envelope": False,
                "max_rest_delta_deg": pose.get("max_rest_delta_deg"),
                "message": (
                    "上一次抓取未能顺利完成且机械臂仍偏离 Rest 安全包络，禁止盲目连续重试。"
                    "请先调用 return_arm_to_rest 安全归位，再用 inspect_sorting_station 复检绿垫后再决定是否继续。"
                ),
                "_expression": ("alert_warning", "scan_console"),
            }

        # General Epistemic Precondition 2: Fresh verified VLM inventory required before agent-driven pick
        inv = getattr(supervisor, "inventory", None)
        if not is_direct_human_ui and not force_blind and inv is not None:
            if inv.verification_state != "verified":
                return {
                    "ok": False,
                    "sku_id": sku_id,
                    "reason": "precondition_stale_inventory",
                    "required_action": "inspect_sorting_station",
                    "verification_state": inv.verification_state,
                    "stale_reason": getattr(inv, "stale_reason", ""),
                    "inventory": inv.to_dict(),
                    "message": (
                        "当前工位库存处于待扫描/过期状态（stale），禁止在未看清绿垫时盲抓。"
                        "请先调用 inspect_sorting_station 完成双摄 VLM 实测盘点，确认绿垫存在目标物料后再抓取。"
                    ),
                    "_expression": ("alert_warning", "scan_console"),
                }
            # General Epistemic Precondition 3: Target item must be physically present on the green mat
            on_mat_count = inv.count_on_mat(sku_id)
            if on_mat_count <= 0:
                sku_meta = profile.sku_map[sku_id]
                return {
                    "ok": False,
                    "sku_id": sku_id,
                    "reason": "precondition_target_absent",
                    "required_action": "report_or_rescan",
                    "on_mat_count": on_mat_count,
                    "inventory": inv.to_dict(),
                    "message": (
                        f"最新双摄 VLM 实测确认绿垫上没有「{sku_meta.short_name_zh}（{sku_id}）」（当前绿垫数量为 0），已拒绝空抓。"
                        "请如实向操作员汇报绿垫实态，或等补货后重新调用 inspect_sorting_station。"
                    ),
                    "_expression": ("curious", "scan_console"),
                }

        if skill_supervisor is not None and not is_direct_human_ui:
            sku_meta = profile.sku_map[sku_id]

            async def _visual_supervise_tick(tick_ctx: dict[str, Any]) -> Any:
                if not hasattr(vlm_service, "supervise_in_motion"):
                    return None
                if bool(getattr(supervisor, "is_dry_sim", False)):
                    return None
                if settings_store is None:
                    return None
                settings_now = settings_store.get()
                res_vis = await vlm_service.supervise_in_motion(
                    requested_sku=sku_id,
                    settings=settings_now,
                    max_image_dim=min(512, int(getattr(settings_now.vlm, "max_image_dim", 448))),
                    turn_id=ctx.turn_id,
                    task_id=ctx.task_id,
                    call_id=ctx.call_id,
                )
                if not res_vis.get("ok"):
                    raise RuntimeError(str(res_vis.get("error") or "supervise_in_motion_failed"))
                from app.providers.vision.adaptive_supervisor import SupervisionTickResult

                lat_ms = float(res_vis.get("latency_ms") or 0.0)
                anom = str(res_vis.get("anomaly_class") or "none")
                ws_sub = tick_ctx.get("world_snapshot") if isinstance(tick_ctx.get("world_snapshot"), dict) else {}
                wv_now = int(tick_ctx.get("world_version") or ws_sub.get("world_version") or 0)
                return SupervisionTickResult(
                    tick_id=str(res_vis.get("inspection_id") or f"supv-{int(time.monotonic() * 1000)}"),
                    provider=str(res_vis.get("provider") or "ollama"),
                    model=str(res_vis.get("model") or ""),
                    tier="local_vlm" if str(res_vis.get("provider") or "") == "ollama" else "cloud_fast",
                    configured_hz=float(settings_now.system2.vlm_supervise_active_hz),
                    measured_rolling_hz=round(1000.0 / max(1.0, lat_ms), 2) if lat_ms > 0 else 0.0,
                    instant_hz=round(1000.0 / max(1.0, lat_ms), 2) if lat_ms > 0 else 0.0,
                    latency_ms=lat_ms,
                    status="anomaly" if anom != "none" else "ok",
                    anomaly_class=anom,  # type: ignore[arg-type]
                    gripper_loaded=bool(res_vis.get("gripper_loaded")),
                    gripped_sku=str(res_vis.get("gripped_sku") or "none"),
                    world_version=wv_now,
                    frame_urls=dict(res_vis.get("frame_urls") or {}),
                    summary=str(res_vis.get("notes") or ""),
                )

            live_cb = (
                conversation_hub.get_live_supervision_handler(ctx.session_id)
                if conversation_hub is not None and hasattr(conversation_hub, "get_live_supervision_handler")
                else None
            )
            res = await skill_supervisor.execute_supervised_pick(
                sku_id=sku_id,
                target_bin=sku_meta.target_bin,
                max_duration_s=float(max_dur) if max_dur is not None else None,
                reason=reason,
                visual_supervise_fn=_visual_supervise_tick,
                on_supervision_tick=live_cb,
            )
        else:
            res = await supervisor.execute_single_vla_pick(
                sku_id,
                max_duration_s=float(max_dur) if max_dur is not None else None,
                reason=reason,
            )
        if res.get("ok"):
            return {**res, "_expression": ("focused_dispatch", "dispatch_command")}
        return {**res, "_expression": ("alert_warning", "scan_console")}

    async def handle_pause_arm_hold(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        reason = str(args.get("reason") or f"{ctx.source}_pause_hold")
        if hasattr(supervisor, "pause_arm_hold"):
            res = await supervisor.pause_arm_hold(reason=reason)
        else:
            res = await supervisor.abort_active_vla_task(reason=reason)
        return {**res, "_expression": ("alert_warning", "scan_console")}

    async def handle_return_to_rest(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        reason = str(args.get("reason") or f"{ctx.source}_return_to_rest")
        release_mode = str(args.get("release_mode") or "auto").strip().lower()
        is_direct_human_ui = ctx.source in ("ui_sort", "direct_api")
        if world_state is not None:
            ws_snap = world_state.snapshot_dict()
            if bool(ws_snap.get("collision_hard_locked")):
                return {
                    "ok": False,
                    "collision_hard_locked": True,
                    "human_help_required": True,
                    "reached_rest": False,
                    "reason": "collision_hard_locked",
                    "message": "当前处于物理碰撞/卡阻原地锁止状态，严禁自动松爪或回 Rest！请立即人工检查排除后再解除锁止。",
                    "_expression": ("alert_warning", "scan_console"),
                }
            if (
                not is_direct_human_ui
                and bool(ws_snap.get("hand_present"))
                and release_mode in ("auto", "open_and_lift", "carry_to_mat_and_release")
            ):
                return {
                    "ok": False,
                    "hand_present": True,
                    "reached_rest": False,
                    "reason": "precondition_hand_present_blocks_release",
                    "required_action": "wait_for_workspace_event",
                    "message": "检测到人手仍在绿垫工作区内，严禁向人手松爪或落臂；请先调用 wait_for_workspace_event(wait_for='hand_cleared') 等待手部离开后再回 Rest。",
                    "_expression": ("alert_warning", "scan_console"),
                }
        try:
            res = await supervisor.trigger_return_to_rest(reason=reason, release_mode=release_mode)
        except TypeError:
            res = await supervisor.trigger_return_to_rest(reason=reason)
        if res.get("ok"):
            return {**res, "_expression": ("focused_dispatch", "nod")}
        return {**res, "_expression": ("alert_warning", "scan_console")}

    async def handle_wait_for_workspace_event(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        wait_for = str(args.get("wait_for") or "any").strip().lower()
        timeout_s = float(args.get("timeout_s") or 8.0)
        if world_state is None:
            return {
                "ok": False,
                "reason": "world_state_unavailable",
                "message": "WorldStateEngine 未初始化。",
                "_expression": ("curious", "scan_console"),
            }
        kind_map = {
            "hand_cleared": ("HUMAN_CLEARED", "HAND_CLEARED"),
            "mat_changed_settled": ("MAT_CHANGED_SETTLED",),
            "arm_idle": ("SKILL_FINISHED", "ARM_RETURNED_REST"),
        }
        ev = await world_state.wait_for_event(
            event_types=kind_map.get(wait_for),
            timeout_s=timeout_s,
        )
        ws = world_state.snapshot_dict()
        return {
            "ok": True,
            "timed_out": ev is None,
            "event": ev.to_dict() if ev is not None else None,
            "world_version": ws.get("world_version", 0),
            "hand_present": ws.get("hand_present", False),
            "workspace_zone": ws.get("workspace_zone", "ZONE_REST"),
            "_expression": ("curious", "scan_console"),
        }

    async def handle_dispatch_station_task(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        bridge = station_bridge or deps.get("station_bridge")
        if bridge is None:
            return {
                "ok": False,
                "reason": "station_bridge_unavailable",
                "message": "后端 VLM 编排桥接尚未初始化。",
                "_expression": ("apologetic", "bow"),
            }
        res = await bridge.dispatch_task(
            session_id=ctx.session_id,
            goal=str(args.get("goal") or "").strip(),
            source=ctx.source,
            turn_id=ctx.turn_id,
        )
        if res.get("ok"):
            return {**res, "_expression": ("focused_dispatch", "nod")}
        return {**res, "_expression": ("alert_warning", "scan_console")}

    async def handle_cancel_station_task(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        bridge = station_bridge or deps.get("station_bridge")
        if bridge is None:
            return {"ok": False, "reason": "station_bridge_unavailable"}
        res = await bridge.cancel_task(
            ctx.session_id,
            reason=str(args.get("reason") or f"{ctx.source}_cancel"),
        )
        return {**res, "_expression": ("neutral", "nod")}

    async def handle_get_station_status(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        bridge = station_bridge or deps.get("station_bridge")
        if bridge is not None:
            return {**bridge.get_status(ctx.session_id), "_expression": ("curious", "scan_console")}
        pose = supervisor.get_arm_pose_status() if hasattr(supervisor, "get_arm_pose_status") else {}
        return {
            "ok": True,
            "worker_state": getattr(supervisor, "worker_state", "disconnected"),
            "estop_latched": bool(getattr(supervisor, "estop_latched", False)),
            "arm_in_rest_envelope": bool(pose.get("in_rest_envelope", True)),
            "cached_inventory": supervisor.inventory.to_dict() if hasattr(supervisor, "inventory") else {},
            "_expression": ("curious", "scan_console"),
        }

    async def handle_set_expression(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        raw_mood = args.get("mood")
        raw_e = args.get("emotion")
        raw_g = args.get("gesture")
        if raw_mood is not None and str(raw_mood) not in VALID_MOODS:
            return {"ok": False, "error": f"Unsupported mood: {raw_mood}"}
        if raw_mood is not None:
            fb_e, fb_g = mood_to_expression(str(raw_mood))
            eff_e = normalize_emotion(str(raw_e)) if raw_e else fb_e
            eff_g = normalize_gesture(str(raw_g)) if raw_g else fb_g
            eff_mood = str(raw_mood)
        else:
            eff_e = normalize_emotion(str(raw_e)) or "warm_smile"
            eff_g = normalize_gesture(str(raw_g)) or "none"
            eff_mood = emotion_to_mood(eff_e)
        await supervisor.set_avatar_mood(eff_mood)
        return {
            "ok": True,
            "silent": True,
            "mood": eff_mood,
            "emotion": eff_e,
            "gesture": eff_g,
            "_expression": (eff_e, eff_g),
        }

    react_defs = {t["name"]: t for t in build_react_tool_definitions("zh-CN", profile)}
    voice_defs = {t["name"]: t for t in build_voice_frontend_tool_definitions("zh-CN")}

    # --- Scope 1: System-2 VLM ReAct Brain ONLY ---
    executor.register(
        ToolSpec(
            name="get_world_state",
            description=react_defs["get_world_state"]["description"],
            parameters=react_defs["get_world_state"]["parameters"],
            handler=handle_get_world_state,
            args_model=EmptyArgs,
            scopes=("react",),
            mutating=False,
            requires_estop_clear=False,
        )
    )
    executor.register(
        ToolSpec(
            name="get_arm_pose_status",
            description=react_defs["get_arm_pose_status"]["description"],
            parameters=react_defs["get_arm_pose_status"]["parameters"],
            handler=handle_get_arm_pose,
            args_model=EmptyArgs,
            scopes=("react",),
            mutating=False,
            requires_estop_clear=False,
        )
    )
    executor.register(
        ToolSpec(
            name="inspect_sorting_station",
            description=react_defs["inspect_sorting_station"]["description"],
            parameters=react_defs["inspect_sorting_station"]["parameters"],
            handler=handle_inspect_station,
            args_model=ReasonOptionalArgs,
            scopes=("react",),
            mutating=False,
            requires_estop_clear=False,
        )
    )
    executor.register(
        ToolSpec(
            name="execute_vla_pick_and_place",
            description=react_defs["execute_vla_pick_and_place"]["description"],
            parameters=react_defs["execute_vla_pick_and_place"]["parameters"],
            handler=handle_execute_vla_pick,
            args_model=ExecuteVlaPickArgs,
            scopes=("react",),
            mutating=True,
            requires_estop_clear=True,
        )
    )
    executor.register(
        ToolSpec(
            name="pause_arm_hold",
            description=react_defs["pause_arm_hold"]["description"],
            parameters=react_defs["pause_arm_hold"]["parameters"],
            handler=handle_pause_arm_hold,
            args_model=ReasonOptionalArgs,
            scopes=("react",),
            mutating=True,
            requires_estop_clear=False,
        )
    )
    executor.register(
        ToolSpec(
            name="return_arm_to_rest",
            description=react_defs["return_arm_to_rest"]["description"],
            parameters=react_defs["return_arm_to_rest"]["parameters"],
            handler=handle_return_to_rest,
            args_model=ReturnToRestArgs,
            scopes=("react",),
            mutating=True,
            requires_estop_clear=True,
        )
    )
    async def handle_query_run_logs(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        scope = str(args.get("scope") or "recent_turns").strip()
        limit = max(1, min(10, int(args.get("limit") or 5)))
        keyword = str(args.get("keyword") or "").strip()

        log_res: dict[str, Any] = {"ok": True, "scope": scope, "count": 0, "entries": []}
        if run_recorder is not None and hasattr(run_recorder, "query_recent_logs"):
            log_res = run_recorder.query_recent_logs(scope=scope, limit=limit, keyword=keyword)

        # Fallback to active in-memory session events when no run JSONL entries exist yet
        if int(log_res.get("count") or 0) == 0 and scope == "recent_turns" and conversation_hub is not None:
            summary = conversation_hub.get_session_summary(ctx.session_id)
            kw_low = keyword.lower()
            mem_entries: list[dict[str, Any]] = []
            for ev in summary.get("events") or []:
                if ev.get("role") not in ("user", "assistant") or ev.get("event_type") != "message":
                    continue
                txt = str(ev.get("text") or "").strip()
                if not txt:
                    continue
                if kw_low and kw_low not in txt.lower():
                    continue
                mem_entries.append(
                    {
                        "source": "session_log",
                        "ts": str(ev.get("timestamp_iso") or "")[:19],
                        "role": ev.get("role"),
                        "text": txt[:160],
                        "action": (ev.get("payload") or {}).get("action"),
                    }
                )
            tail = mem_entries[-(limit * 2) :]
            log_res = {
                "ok": True,
                "scope": scope,
                "source": "session_memory_log",
                "count": len(tail),
                "entries": tail,
            }

        log_res["_expression"] = ("curious", "scan_console")
        return log_res

    executor.register(
        ToolSpec(
            name="wait_for_workspace_event",
            description=react_defs["wait_for_workspace_event"]["description"],
            parameters=react_defs["wait_for_workspace_event"]["parameters"],
            handler=handle_wait_for_workspace_event,
            args_model=WaitForWorkspaceEventArgs,
            scopes=("react",),
            mutating=False,
            requires_estop_clear=False,
        )
    )
    executor.register(
        ToolSpec(
            name="query_run_logs",
            description=react_defs["query_run_logs"]["description"],
            parameters=react_defs["query_run_logs"]["parameters"],
            handler=handle_query_run_logs,
            args_model=QueryRunLogsArgs,
            scopes=("react",),
            mutating=False,
            requires_estop_clear=False,
        )
    )

    # --- Scope 2: Thin Voice Front-End Bridge ONLY ---
    executor.register(
        ToolSpec(
            name="dispatch_station_task",
            description=voice_defs["dispatch_station_task"]["description"],
            parameters=voice_defs["dispatch_station_task"]["parameters"],
            handler=handle_dispatch_station_task,
            args_model=DispatchStationTaskArgs,
            scopes=("voice_front",),
            mutating=True,
            requires_estop_clear=True,
        )
    )
    executor.register(
        ToolSpec(
            name="cancel_station_task",
            description=voice_defs["cancel_station_task"]["description"],
            parameters=voice_defs["cancel_station_task"]["parameters"],
            handler=handle_cancel_station_task,
            args_model=ReasonOptionalArgs,
            scopes=("voice_front",),
            mutating=False,
            requires_estop_clear=False,
        )
    )
    executor.register(
        ToolSpec(
            name="get_station_status",
            description=voice_defs["get_station_status"]["description"],
            parameters=voice_defs["get_station_status"]["parameters"],
            handler=handle_get_station_status,
            args_model=EmptyArgs,
            scopes=("voice_front",),
            mutating=False,
            requires_estop_clear=False,
        )
    )

    # --- Shared Silent Stage Expression Tool ---
    executor.register(
        ToolSpec(
            name="set_avatar_expression",
            description=react_defs["set_avatar_expression"]["description"],
            parameters=react_defs["set_avatar_expression"]["parameters"],
            handler=handle_set_expression,
            args_model=SetExpressionArgs,
            scopes=("react", "voice_front"),
            silent=True,
            mutating=False,
            requires_estop_clear=False,
        )
    )


def get_opening_greeting(language: str = "zh-CN") -> str:
    eff = resolve_effective_language(LanguagePolicy(mode="en-US" if language == "en-US" else "zh-CN"))
    return OPENING_GREETINGS[eff]


__all__ = [
    "ALICE_DIALOGUE_SCHEMA",
    "ALICE_TTS_VOCAL_INSTRUCTIONS",
    "DEFAULT_SKU_REGISTRY",
    "REACT_TOOLS",
    "REALTIME_TOOLS",
    "SILENT_TOOLS",
    "build_alice_realtime_instructions",
    "format_inventory_context",
    "get_opening_greeting",
    "register_factory_tools",
]
