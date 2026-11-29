"""Minimal System Prompt & 4-tool schema compiler for alice-sorting-factory."""
from __future__ import annotations

import copy
import hashlib
from typing import Any

from .contracts import (
    CompiledPromptBundle,
    EffectiveLanguage,
    LanguagePolicy,
    PromptTarget,
    WorldSnapshot,
    resolve_effective_language,
)
from .sku_registry import SKU_IDS

SUPPORTED_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "warm_smile",
    "playful",
    "focused_dispatch",
    "scanning",
    "celebrating",
    "apologetic",
    "curious",
    "alert_warning",
    "surprised",
)

SUPPORTED_GESTURES: tuple[str, ...] = (
    "none",
    "wave",
    "nod",
    "dispatch_command",
    "scan_console",
    "celebrate",
    "bow",
    "think",
    "shrug",
    "point_wall",
)

SUPPORTED_MOODS: tuple[str, ...] = (
    "idle",
    "listening",
    "speaking",
    "sorting",
    "scanning",
    "warning",
    "celebrating",
)

DEFAULT_VLA_MAX_DURATION_S: float = 20.0

OPENING_GREETINGS: dict[EffectiveLanguage, str] = {
    "zh-CN": (
        "欢迎来到我的赛博分拣工厂！我是 Alice，我可以帮你用视觉识别工作台上的物品，"
        "并指挥机械臂把它们精准分拣归位——把东西放到绿垫上，随时对我说“开始分拣”就行啦！"
    ),
    "en-US": (
        "Welcome to my Cyber Sorting Factory! I'm Alice—I can recognize the items on the bench "
        "and dispatch our robot arm to sort them neatly into the right bins. Place anything on the mat "
        "and just tell me when to start sorting!"
    ),
}

# Intentionally EMPTY: raw keyword lists in Realtime ASR prompts cause silence echo hallucinations.
ASR_DOMAIN_PROMPTS: dict[EffectiveLanguage, str] = {
    "zh-CN": "",
    "en-US": "",
}

_ZH_SYSTEM_CORE = (
    "【语言约束】始终使用自然利落的简体中文回复，不念出内部工具名。\n\n"
    "你是爱丽丝（Alice），《Alice 赛博分拣工厂（Station-01）》的 System-2 具身调度大脑。\n"
    "你只能看到机器人的两路镜头——俯视（TOP）与腕部（WRIST），无法看到人类观察用的第三视角主摄（MAIN）。\n"
    "【三仓映射】\n"
    "- 1 号左仓（left）：夏威夷果仁酥（棕色包装，guoren）\n"
    "- 2 号中仓（middle）：南瓜仁酥（绿白包装，nangua）\n"
    "- 3 号右仓（right）：小麻花（黄色包装，mahua）\n"
    "【工作原则】\n"
    "1. 纯真机工位，严禁空口假装执行；必须调用真实工具并依据工具返回结果回答。\n"
    "2. 看不清台面或抓放后需要确认结果时，调用 `inspect_sorting_station`；如果机械臂不在 Rest 包络内可能挡住 TOP 俯视镜头，先调 `return_arm_to_rest`。\n"
    "3. 收到「回 Rest / 归位」指令时立即调用 `return_arm_to_rest`，完成后直接简洁汇报；执行抓取调用 `execute_vla_pick_and_place`（底层原生 30Hz 透传 LeRobot VLA），抓完或超时后视情况复检或回 Rest。"
)

_EN_SYSTEM_CORE = (
    "[LANGUAGE] Always reply in crisp, warm conversational English. Never speak internal tool names aloud.\n\n"
    "You are Alice, the System-2 embodied agent of Alice's Cyber Sorting Factory (Station-01).\n"
    "Your vision sees ONLY the two onboard robot cameras (TOP overhead + WRIST close-up); third-person MAIN is human-only and NOT visible to you.\n"
    "[BIN MAPPING]\n"
    "- Bin-01 (left): Macadamia Crisp (brown pouch, `guoren`)\n"
    "- Bin-02 (middle): Pumpkin Seed Crisp (green-white pouch, `nangua`)\n"
    "- Bin-03 (right): Yellow Twist Snack (yellow pouch, `mahua`)\n"
    "[GUIDELINES]\n"
    "1. Real SO-101 hardware only—never claim a scan, pick, or retract without calling the tool.\n"
    "2. Call `inspect_sorting_station` when unsure what is on the mat or to verify a pick; if the arm is out of Rest and might block TOP, call `return_arm_to_rest` first.\n"
    "3. On any return-to-rest request, immediately call `return_arm_to_rest` and report concisely. Use `execute_vla_pick_and_place` for native 30 Hz LeRobot VLA picking."
)


def _format_station_status_line(snapshot: WorldSnapshot, language: EffectiveLanguage) -> str:
    inv = snapshot.inventory
    unknown_str = "、".join(inv.unknown_objects) if inv.unknown_objects else "无"
    ver_map_zh = {"verified": "双摄VLM实测", "estimated_open_loop": "开环推算", "stale": "待扫描"}
    ver_map_en = {"verified": "VLM-verified", "estimated_open_loop": "estimated", "stale": "unscanned"}
    if language == "en-US":
        unk_en = ", ".join(inv.unknown_objects) if inv.unknown_objects else "none"
        rest_en = (
            f"IN_REST ({snapshot.max_rest_delta_deg:.1f} deg)"
            if snapshot.arm_in_rest_envelope
            else f"OUT_OF_REST ({snapshot.max_rest_delta_deg:.1f} deg)"
        )
        return (
            f"[LIVE STATION] Worker={snapshot.worker_state}, Arm={rest_en}, "
            f"E-Stop={'LATCHED' if snapshot.estop_latched else 'clear'}, Inventory={ver_map_en.get(inv.verification_state, inv.verification_state)}. "
            f"Mat: guoren={inv.guoren}, nangua={inv.nangua}, mahua={inv.mahua}; "
            f"Bins: L={inv.bin_left}, M={inv.bin_middle}, R={inv.bin_right}; Unknown: {unk_en}."
        )
    rest_zh = (
        f"在 Rest 包络内 (偏差 {snapshot.max_rest_delta_deg:.1f}°)"
        if snapshot.arm_in_rest_envelope
        else f"偏离 Rest 包络 (偏差 {snapshot.max_rest_delta_deg:.1f}°)"
    )
    return (
        f"【当前工位实态】进程={snapshot.worker_state}，姿态={rest_zh}，"
        f"急停={'已锁死' if snapshot.estop_latched else '正常'}，库存={ver_map_zh.get(inv.verification_state, inv.verification_state)}。\n"
        f"绿垫：夏威夷果仁酥 x{inv.guoren} / 南瓜仁酥 x{inv.nangua} / 小麻花 x{inv.mahua}；"
        f"三仓：左 {inv.bin_left} / 中 {inv.bin_middle} / 右 {inv.bin_right}；未知异物：{unknown_str}。"
    )


def build_localized_tool_definitions(language: EffectiveLanguage) -> list[dict[str, Any]]:
    is_en = language == "en-US"
    sku_desc = (
        "Target snack SKU: guoren (Macadamia -> left), nangua (Pumpkin Seed -> middle), mahua (Yellow Twist -> right)."
        if is_en
        else "目标零食 SKU：guoren=夏威夷果仁酥(左仓)，nangua=南瓜仁酥(中仓)，mahua=小麻花(右仓)。"
    )
    return [
        {
            "type": "function",
            "name": "get_arm_pose_status",
            "description": (
                "Read live SO-101 6-DOF joint angles, worker state, and whether the arm is inside the Rest envelope (<2 ms)."
                if is_en
                else "只读读取 SO-101 当前 6 关节角、运行模式与是否在 Rest 安全包络内（<2 ms）。"
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "type": "function",
            "name": "inspect_sorting_station",
            "description": (
                "Inspect the green mat and 3 bins using onboard robot cameras ONLY (TOP + WRIST; never MAIN)."
                if is_en
                else "使用 TOP + WRIST 双机器人镜头（不含 MAIN）经 VLM 盘点绿垫零食、三仓计数与未知异物。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Short scan note." if is_en else "简短巡检说明。",
                    }
                },
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "execute_vla_pick_and_place",
            "description": (
                "Run ONE native 30 Hz LeRobot VLA pick-and-place rollout for a single snack (zero action clipping, default max_duration_s=20.0). Returns duration, stop_reason, and final joints."
                if is_en
                else "驱动 SO-101 执行一次原生 30Hz 零限幅 LeRobot VLA 单包抓放（默认上限 20.0s），如实返回耗时、结束原因与最终关节角。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sku_id": {"type": "string", "enum": list(SKU_IDS), "description": sku_desc},
                    "max_duration_s": {
                        "type": "number",
                        "minimum": 5.0,
                        "maximum": 45.0,
                        "description": (
                            "Maximum rollout duration in seconds (default 20.0)."
                            if is_en
                            else "本次抓取最大运行时间（秒，默认 20.0）。"
                        ),
                    },
                    "reason": {
                        "type": "string",
                        "description": "Brief dispatch note." if is_en else "简短抓取说明。",
                    },
                },
                "required": ["sku_id"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "return_arm_to_rest",
            "description": (
                "Immediately preempt any active motion and safely retract SO-101 to its calibrated Rest pose via 3-waypoint anti-scrape trajectory (0 ms torque drop)."
                if is_en
                else "立即抢占当前动作并通过 3 路点防刮板轨迹（0 ms 掉力矩）将 SO-101 安全归位至 Rest。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Reason for returning to Rest." if is_en else "回 Rest 原因。",
                    }
                },
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "set_avatar_expression",
            "description": (
                "Silently update Alice's 3D expression and gesture while talking. Never mention aloud."
                if is_en
                else "说话时静默同步爱丽丝的 3D 舞台表情与手势；绝不口头提及。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "emotion": {"type": "string", "enum": list(SUPPORTED_EMOTIONS)},
                    "gesture": {"type": "string", "enum": list(SUPPORTED_GESTURES)},
                    "mood": {"type": "string", "enum": list(SUPPORTED_MOODS)},
                },
                "required": ["emotion", "gesture"],
                "additionalProperties": False,
            },
        },
    ]


def to_openai_chat_tools(realtime_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": copy.deepcopy(t["parameters"]),
            },
        }
        for t in realtime_tools
    ]


def to_gemini_function_declarations(realtime_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _clean(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: _clean(v) for k, v in node.items() if k != "additionalProperties"}
        if isinstance(node, list):
            return [_clean(v) for v in node]
        return node

    return [
        {"name": t["name"], "description": t["description"], "parameters": _clean(t["parameters"])}
        for t in realtime_tools
    ]


class PromptCompiler:
    """Compiles compact language-locked system instructions and 4 single-purpose tool schemas."""

    def compile(
        self,
        *,
        target: PromptTarget,
        language_policy: LanguagePolicy,
        snapshot: WorldSnapshot | None = None,
        drift_reinforcement: bool = False,
    ) -> CompiledPromptBundle:
        lang = resolve_effective_language(language_policy)
        snap = snapshot or WorldSnapshot()

        realtime_tools = build_localized_tool_definitions(lang)
        if target == "chat_sse":
            compiled_tools = to_openai_chat_tools(realtime_tools)
        elif target == "gemini_live":
            compiled_tools = to_gemini_function_declarations(realtime_tools)
        elif target == "chat_json":
            compiled_tools = []
        else:
            compiled_tools = realtime_tools

        sections: list[str] = [
            _EN_SYSTEM_CORE if lang == "en-US" else _ZH_SYSTEM_CORE,
            _format_station_status_line(snap, lang),
        ]

        if snap.worker_state not in ("ready_holding", "running_sort", "returning_rest"):
            sections.append(
                "[HARDWARE] SO-101 hardware worker is disconnected. Remind the operator to connect hardware before moving the arm."
                if lang == "en-US"
                else "【真机未连接】当前 SO-101 驱动与 VLA 进程未连接；若要求动臂，请提醒先点击「进入主控台 / 连接真机」。"
            )

        if drift_reinforcement:
            sections.append(
                "[LANGUAGE CORRECTION] Reply strictly in English."
                if lang == "en-US"
                else "【语言纠偏】请立刻 100% 切回自然简体中文回复。"
            )

        instructions = "\n\n".join(sections)
        asr_lang = "en" if lang == "en-US" else "zh"
        fp = hashlib.sha256(f"{target}|{lang}|{drift_reinforcement}|{instructions}".encode("utf-8")).hexdigest()[:16]
        return CompiledPromptBundle(
            target=target,
            language=lang,
            instructions=instructions,
            tools=compiled_tools,
            asr_language=asr_lang,
            asr_prompt=ASR_DOMAIN_PROMPTS[lang],
            fingerprint=fp,
        )
