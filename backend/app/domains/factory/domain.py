"""Factory domain models, persona helpers, strictly scoped VLM ReAct tools + thin Voice Front-End bridge tools.

Dragon-Level Architecture Invariant (INC-20261130-ALICE-REALTIME-HIJACK-VLM-REACT):
- `scope="react"` (Unified VLM `UnifiedConversationHub` ONLY): `get_arm_pose_status`, `inspect_sorting_station`,
  `execute_vla_pick_and_place` (with general epistemic/physical preconditions), `return_arm_to_rest`.
- `scope="voice_front"` (OpenAI Realtime / Gemini Live ONLY): `dispatch_station_task`, `cancel_station_task`,
  `get_station_status`.
- `scope=("react", "voice_front")`: silent `set_avatar_expression`.
"""
from __future__ import annotations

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


class ExecuteVlaPickArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku_id: SkuSlotId
    max_duration_s: float | None = Field(default=None, ge=0.15, le=60.0)
    slice_timeout_s: float | None = Field(default=None, ge=0.15, le=60.0)  # legacy alias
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
    station_bridge = deps.get("station_bridge")
    profile: StationProfileSpec = deps.get("station_profile") or DEFAULT_STATION_PROFILE

    async def handle_get_arm_pose(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        pose = supervisor.get_arm_pose_status()
        return {**pose, "_expression": ("curious", "scan_console")}

    async def handle_inspect_station(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        if getattr(supervisor, "worker_state", "") in ("running_sort", "returning_rest"):
            return {
                "ok": False,
                "reason": "arm_in_motion",
                "worker_state": supervisor.worker_state,
                "message": "机械臂正在运动中，画面会被机械臂遮挡或模糊；请等待当前动作结束并回 Rest 后再扫描盘点。",
                "_expression": ("alert_warning", "scan_console"),
            }
        pose = supervisor.get_arm_pose_status()
        occlusion_warning = (
            None
            if pose["in_rest_envelope"]
            else f"拍照时机械臂偏离 Rest 安全包络 ({pose['max_rest_delta_deg']}°)，可能遮挡俯视画面；建议先调用 return_arm_to_rest。"
        )
        try:
            await supervisor.set_avatar_mood("scanning")
            inv, meta = await vlm_service.inspect(
                mode="inspect",
                session_id=ctx.session_id,
                turn_id=ctx.turn_id,
                task_id=ctx.task_id,
                call_id=ctx.call_id,
            )
            await supervisor.set_inventory(inv)
            await supervisor.set_avatar_mood("idle")
            out: dict[str, Any] = {
                "ok": True,
                "inventory": inv.to_dict(),
                "arm_in_rest_envelope": pose["in_rest_envelope"],
                "max_rest_delta_deg": pose["max_rest_delta_deg"],
                "meta": meta,
                "_expression": ("scanning", "scan_console"),
            }
            if occlusion_warning:
                out["occlusion_warning"] = occlusion_warning
            return out
        except Exception as exc:
            await supervisor.set_avatar_mood("warning")
            return {
                "ok": False,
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

        res = await supervisor.execute_single_vla_pick(
            sku_id,
            max_duration_s=float(max_dur) if max_dur is not None else None,
            reason=reason,
        )
        if res.get("ok"):
            return {**res, "_expression": ("focused_dispatch", "dispatch_command")}
        return {**res, "_expression": ("alert_warning", "scan_console")}

    async def handle_return_to_rest(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        reason = str(args.get("reason") or f"{ctx.source}_return_to_rest")
        res = await supervisor.trigger_return_to_rest(reason=reason)
        if res.get("ok"):
            return {**res, "_expression": ("focused_dispatch", "nod")}
        return {**res, "_expression": ("alert_warning", "scan_console")}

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
            name="return_arm_to_rest",
            description=react_defs["return_arm_to_rest"]["description"],
            parameters=react_defs["return_arm_to_rest"]["parameters"],
            handler=handle_return_to_rest,
            args_model=ReasonOptionalArgs,
            scopes=("react",),
            mutating=False,
            requires_estop_clear=True,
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
