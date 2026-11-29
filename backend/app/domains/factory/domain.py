"""Factory domain models, persona helpers, and 4 single-purpose tools (+ 1 silent stage expression tool)."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from factory_harness import (
    DEFAULT_SKU_REGISTRY,
    OPENING_GREETINGS,
    SKU_IDS,
    SUPPORTED_EMOTIONS,
    SUPPORTED_GESTURES,
    SUPPORTED_MOODS,
    LanguagePolicy,
    PromptCompiler,
    SkuSlotId,
    StationInventorySnapshot,
    WorldSnapshot,
    build_localized_tool_definitions,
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

REALTIME_TOOLS: list[dict[str, Any]] = build_localized_tool_definitions("zh-CN")
SILENT_TOOLS: frozenset[str] = frozenset({"set_avatar_expression"})


def build_alice_realtime_instructions(
    inventory: StationInventorySnapshot | None = None,
    language: str = "zh-CN",
) -> str:
    compiler = PromptCompiler()
    snap = WorldSnapshot(inventory=inventory or StationInventorySnapshot())
    return compiler.compile(
        target="openai_realtime",
        language_policy=LanguagePolicy(mode="en-US" if language == "en-US" else "zh-CN"),
        snapshot=snap,
    ).instructions


ALICE_REALTIME_INSTRUCTIONS: str = build_alice_realtime_instructions()


def format_inventory_context(inventory: StationInventorySnapshot | None = None) -> str:
    inv = inventory or StationInventorySnapshot()
    return (
        f"绿垫待分拣：夏威夷果仁酥 x{inv.guoren} / 南瓜仁酥 x{inv.nangua} / 小麻花 x{inv.mahua}；"
        f"三格仓已归位：左仓 {inv.bin_left} / 中仓 {inv.bin_middle} / 右仓 {inv.bin_right}。"
    )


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


class SetExpressionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    emotion: str | None = None
    gesture: str | None = None
    mood: str | None = None


def register_factory_tools(executor: ToolExecutor, deps: dict[str, Any]) -> None:
    """Register the 4 single-purpose tools (+ 1 silent expression tool): zero hidden nested callbacks."""
    supervisor = deps["robot_worker"]
    vlm_service = deps["vlm_service"]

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
            inv, meta = await vlm_service.inspect(mode="inspect")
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
        pose = supervisor.get_arm_pose_status() if hasattr(supervisor, "get_arm_pose_status") else {}
        if getattr(supervisor, "last_pick_failed_out_of_rest", False) and not pose.get("in_rest_envelope", True):
            return {
                "ok": False,
                "sku_id": sku_id,
                "reason": "arm_out_of_rest_after_timeout",
                "in_rest_envelope": False,
                "max_rest_delta_deg": pose.get("max_rest_delta_deg"),
                "message": (
                    "上一次抓取未能顺利完成且机械臂仍偏离 Rest 安全包络，禁止盲目连续重试。"
                    "请先调用 return_arm_to_rest 安全归位，再用 inspect_sorting_station 复检绿垫后再决定是否继续。"
                ),
                "_expression": ("alert_warning", "scan_console"),
            }
        if ctx.async_dispatch and hasattr(supervisor, "dispatch_vla_pick_async"):
            res = await supervisor.dispatch_vla_pick_async(
                sku_id,
                max_duration_s=float(max_dur) if max_dur is not None else None,
                reason=reason,
            )
            if res.get("ok"):
                return {**res, "_expression": ("focused_dispatch", "dispatch_command")}
            return {**res, "_expression": ("alert_warning", "scan_console")}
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
        if ctx.async_dispatch and hasattr(supervisor, "dispatch_return_to_rest_async"):
            res = await supervisor.dispatch_return_to_rest_async(reason=reason)
            if res.get("ok"):
                return {**res, "_expression": ("focused_dispatch", "nod")}
            return {**res, "_expression": ("alert_warning", "scan_console")}
        res = await supervisor.trigger_return_to_rest(reason=reason)
        if res.get("ok"):
            return {**res, "_expression": ("focused_dispatch", "nod")}
        return {**res, "_expression": ("alert_warning", "scan_console")}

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

    defs = {t["name"]: t for t in build_localized_tool_definitions("zh-CN")}
    executor.register(
        ToolSpec(
            name="get_arm_pose_status",
            description=defs["get_arm_pose_status"]["description"],
            parameters=defs["get_arm_pose_status"]["parameters"],
            handler=handle_get_arm_pose,
            args_model=EmptyArgs,
            mutating=False,
            requires_estop_clear=False,
        )
    )
    executor.register(
        ToolSpec(
            name="inspect_sorting_station",
            description=defs["inspect_sorting_station"]["description"],
            parameters=defs["inspect_sorting_station"]["parameters"],
            handler=handle_inspect_station,
            args_model=ReasonOptionalArgs,
            mutating=False,
            requires_estop_clear=False,
        )
    )
    executor.register(
        ToolSpec(
            name="execute_vla_pick_and_place",
            description=defs["execute_vla_pick_and_place"]["description"],
            parameters=defs["execute_vla_pick_and_place"]["parameters"],
            handler=handle_execute_vla_pick,
            args_model=ExecuteVlaPickArgs,
            mutating=True,
            requires_estop_clear=True,
        )
    )
    executor.register(
        ToolSpec(
            name="return_arm_to_rest",
            description=defs["return_arm_to_rest"]["description"],
            parameters=defs["return_arm_to_rest"]["parameters"],
            handler=handle_return_to_rest,
            args_model=ReasonOptionalArgs,
            mutating=False,
            requires_estop_clear=True,
        )
    )
    executor.register(
        ToolSpec(
            name="set_avatar_expression",
            description=defs["set_avatar_expression"]["description"],
            parameters=defs["set_avatar_expression"]["parameters"],
            handler=handle_set_expression,
            args_model=SetExpressionArgs,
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
    "REALTIME_TOOLS",
    "SILENT_TOOLS",
    "build_alice_realtime_instructions",
    "format_inventory_context",
    "get_opening_greeting",
    "register_factory_tools",
]
