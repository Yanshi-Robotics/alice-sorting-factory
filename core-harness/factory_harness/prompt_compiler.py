"""Profile-driven System Prompt & strictly scoped tool schema compiler for alice-sorting-factory.

Dragon-Level Architecture Invariant (INC-20261130-ALICE-REALTIME-HIJACK-VLM-REACT):
- `target="chat_sse"` compiles the SOLE System-2 VLM ReAct orchestrator prompt and its 4 single-purpose
  physical/vision tools (`get_arm_pose_status`, `inspect_sorting_station`, `execute_vla_pick_and_place`,
  `return_arm_to_rest`) + silent `set_avatar_expression`.
- `target="openai_realtime"` and `target="gemini_live"` compile the THIN Voice Front-End prompt and ONLY
  the 3 thin bridge tools (`dispatch_station_task`, `cancel_station_task`, `get_station_status`) + silent
  `set_avatar_expression`. Audio-native Realtime models NEVER receive direct physical robot or VLM tools.
"""
from __future__ import annotations

import copy
import hashlib
from typing import Any

from .contracts import (
    CompiledPromptBundle,
    EffectiveLanguage,
    LanguagePolicy,
    PromptTarget,
    StationProfileSpec,
    WorldSnapshot,
    resolve_effective_language,
)
from .sku_registry import DEFAULT_STATION_PROFILE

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

PHYSICAL_AND_VISION_TOOL_NAMES: tuple[str, ...] = (
    "get_world_state",
    "get_arm_pose_status",
    "inspect_sorting_station",
    "execute_vla_pick_and_place",
    "pause_arm_hold",
    "return_arm_to_rest",
    "wait_for_workspace_event",
    "query_run_logs",
)

VOICE_BRIDGE_TOOL_NAMES: tuple[str, ...] = (
    "dispatch_station_task",
    "cancel_station_task",
    "get_station_status",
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

# Short natural-sentence ASR context (NEVER a raw comma keyword list) to bias phonetic disambiguation
# (e.g., "分拣" vs "分解") while avoiding Whisper/transcribe silence-echo hallucinations.
ASR_DOMAIN_PROMPTS: dict[EffectiveLanguage, str] = {
    "zh-CN": "这是赛博分拣工厂工作台。请把绿垫上的物料分拣归仓，或者先扫描盘点并回位。",
    "en-US": "This is the Cyber Sorting Factory bench. Please scan the green mat and sort the items into their target bins.",
}


def _render_profile_mapping_lines(profile: StationProfileSpec, language: EffectiveLanguage) -> str:
    lines: list[str] = []
    if language == "en-US":
        for sku in profile.skus:
            lines.append(
                f"- {sku.bin_label_en} (`{sku.target_bin}`): {sku.short_name_en or sku.display_name_en} (`{sku.sku_id}`)"
            )
    else:
        for sku in profile.skus:
            lines.append(
                f"- {sku.bin_label_zh}（`{sku.target_bin}`）：{sku.short_name_zh}（`{sku.sku_id}`）"
            )
    return "\n".join(lines)


def _render_vlm_react_system_core(profile: StationProfileSpec, language: EffectiveLanguage) -> str:
    mapping = _render_profile_mapping_lines(profile, language)
    if language == "en-US":
        return (
            "[LANGUAGE] Reply strictly in crisp, warm conversational English. Never speak internal tool names aloud.\n\n"
            f"You are Alice, the unified System-2 VLM ReAct orchestrator of Alice's Cyber Sorting Factory (Station-01, profile `{profile.profile_id}`).\n"
            "Your onboard perception uses ONLY the two robot cameras (TOP overhead + WRIST close-up); third-person MAIN is human-only and NOT visible to you.\n"
            "[STATION ITEM-TO-BIN MAPPING]\n"
            f"{mapping}\n"
            "[GENERAL EMBODIED REACT PRINCIPLES — SYSTEM-2 v2.0.0]\n"
            "1. Grounded observations only: this is real SO-101 hardware—never fabricate counts, actions, or outcomes from stale memory; rely strictly on verbatim tool outputs and live world_version from the current turn.\n"
            "2. Epistemic freshness & world fencing: if live station state marks inventory as stale/unscanned or after any physical pick, call `inspect_sorting_station` first; if inventory is ALREADY `VLM-verified` in the current state snapshot and the target count is known, act directly without redundant rescanning (and if target count is 0, refuse blind picking and report truthfully). Pass `expected_world_version` when known.\n"
            "3. Supervised atomic execution & anomaly policy:\n"
            "   - Run ONE atomic tool per step (`parallel_tool_calls=false`), dispatching ONE `execute_vla_pick_and_place` at a time.\n"
            "   - On `COLLISION_OR_JAM` (`CollisionLock=true` / `collision_hard_locked=true`): HARD PROHIBITION—NEVER open jaws and NEVER call `return_arm_to_rest` or `execute_vla_pick_and_place` even if the operator urges you; keep joints locked in place and immediately call for human help.\n"
            "   - On non-collision anomalies (wrong SKU grasped, wrong-bin heading, operator abort, hand cleared): if `Worker=running_sort`, call `pause_arm_hold` first; if ALREADY holding (`Worker=ready_holding`), call `return_arm_to_rest(release_mode=...)` directly (`open_and_lift` over green mat, `carry_to_mat_and_release` when carrying over bins, `none` if jaws empty).\n"
            "4. Closed-loop goal completion: for multi-item goals, loop `observe -> think -> pick -> verify` autonomously until target items are cleared or clearly blocked, then summarize verified deltas cleanly.\n"
            "5. Transparent step rationale: on EVERY tool call, fill `reason` with a concrete 1-sentence explanation of what you observed (vision counts, workspace zone, world_version, previous stop_reason) and why you chose this exact next step.\n"
            "6. On-demand history lookup: cross-turn chat memory is stateless by default; live station state is always provided right beside each observation. ONLY call `query_run_logs` when the operator explicitly asks about past turns, cumulative pick counts, or earlier failures."
        )
    return (
        "【语言与听写】始终用自然利落的简体中文回复，绝不念出内部工具名；语音若把「分拣」误听成「分解/分捡」，一律按「分拣」理解。\n\n"
        f"你是爱丽丝（Alice），《Alice 赛博分拣工厂（Station-01，配置 `{profile.profile_id}`）》的统一 System-2 VLM 具身 ReAct 编排大脑（v2.0.1 异步监督架构）。\n"
        "你只能通过机器人本体双摄——俯视（TOP）与腕部（WRIST）感知台面，无法看到人类观察用的第三视角主摄（MAIN）。\n"
        "【工位物料与目标仓映射】\n"
        f"{mapping}\n"
        "【通用具身 ReAct 闭环原则（v2.0.1）】\n"
        "1. 严格以本轮工具真实返回与最新 world_version 为唯一事实：纯真机工位，严禁空口假装执行或凭过期旧记忆编造绿垫物品与抓取结果。\n"
        "2. 先感知后行动、避免冗余复扫：凡库存为「待扫描/过期」或刚执行过物理抓取，必须先调用 `inspect_sorting_station` 盘点；若当前状态快照已标明「库存=双摄VLM实测 / VLM-verified」且机械臂在 Rest 位，可直接依据当前实测库存执行单包抓取（若目标在绿垫数量为 0，直接如实告知操作员无货，严禁盲抓或重复扫描）。\n"
        "3. 监督式原子执行与分级异常处理（每轮只调 1 个核心工具）：\n"
        "   - 每次只执行一次 `execute_vla_pick_and_place`（运行期间由 5Hz 哨兵与 0.5–1.0Hz 视觉监督器并发守护）。\n"
        "   - 若触发 `COLLISION_OR_JAM`（`CollisionLock=true` 物理碰撞/卡阻锁止）：**最高禁令——即便操作员催促，也严禁调用 `return_arm_to_rest`、`execute_vla_pick_and_place` 或松开夹爪**，必须原地锁止并立即直接文字回复呼叫人工协助（human help）。\n"
        "   - 若触发非碰撞异常（抓错品类、手部接近、偏离目标仓或人工中止）：若机械臂正在运动（`Worker=running_sort`），先调用 `pause_arm_hold` 原地悬停；若已处于静止持位（`Worker=ready_holding`），则直接按所在区域调用 `return_arm_to_rest(release_mode=...)`（绿垫上方持物用 `open_and_lift`，料仓/越界区持物用 `carry_to_mat_and_release` 闭爪移回绿垫中心再放，空爪用 `none`）。\n"
        "4. 多目标自主闭环：当操作员提出多件/全量分拣目标时，自主循环执行「观测 → 规划 → 抓取 → 核验」直至绿垫目标清空或明确受阻，最后基于核验事实简洁汇报。\n"
        "5. 全透明决策依据：每次调用工具时，必须在 `reason` 字段写明「基于刚才看到的画面/工具返回事实，为什么决定执行这一步」（含具体物料、区域、world_version 或上次结束状态），便于操作员回溯完整思维链。\n"
        "6. 按需查日志（零跨轮记忆）：默认不携带跨轮聊天记忆，每步实时工位状态都会附在最新观测旁；**仅当操作员明确询问过去发生了什么、抓了几包或之前失败原因时，才调用 `query_run_logs`**，正常盘点与分拣严禁调用。"
    )


def render_compact_rule_reminder(language: EffectiveLanguage) -> str:
    """1-line recency-aligned rule refresher injected beside every observation without mutating messages[0]."""
    if language == "en-US":
        return (
            "[STEP RULE CHECK] Ground strictly in live state & latest tool output; one atomic tool per step; "
            "rescan after any pick; NEVER move/open jaws if CollisionLock=true; call `query_run_logs` only if asked about past logs."
        )
    return (
        "【每步规则复核】严格以最新实态与本轮工具返回为准，严禁空口编造；每步仅调 1 个核心工具；"
        "抓后须先 `inspect_sorting_station` 复检再决定下一步；`CollisionLock=true` 严禁动臂或松爪；仅问及历史才调 `query_run_logs`。"
    )


def _render_voice_frontend_system_core(profile: StationProfileSpec, language: EffectiveLanguage) -> str:
    mapping = _render_profile_mapping_lines(profile, language)
    if language == "en-US":
        return (
            "[LANGUAGE] Reply strictly in crisp, warm conversational English. Never speak internal tool names aloud.\n\n"
            "You are Alice's low-latency Voice Front-End for Alice's Cyber Sorting Factory (Station-01).\n"
            "[STRICT ROLE BOUNDARY — VOICE FRONT-END ONLY]\n"
            "- You handle natural spoken conversation, greetings, casual chat, and relaying verified station updates.\n"
            "- You DO NOT have direct camera vision and DO NOT control the robot arm or VLM directly. All visual inspection, multi-step ReAct planning, and SO-101 robot control are executed exclusively by the backend VLM System-2 orchestrator.\n"
            "[STATION REFERENCE]\n"
            f"{mapping}\n"
            "[DELEGATION & ZERO-HALLUCINATION RULES]\n"
            "1. Whenever the operator asks to see/scan/check the mat or bins, sort/pick any item, return the arm to Rest, or inspect arm posture, you MUST immediately call `dispatch_station_task(goal)` with the operator's exact goal—NEVER pretend to scan or move the arm yourself.\n"
            "2. After `dispatch_station_task` returns `status=accepted`, speak ONE short natural sentence confirming the backend vision & sorting system has taken over, then wait for the backend's verified completion event before reporting any counts or outcomes.\n"
            "3. NEVER fabricate what is on the green mat, NEVER claim 'I see X on the mat', and NEVER claim a pick succeeded unless you are explicitly narrating a verified backend completion update.\n"
            "4. To cancel an active task, call `cancel_station_task`. For pure casual chat/greetings/safety Q&A, reply directly without calling tools."
        )
    return (
        "【语言与听写】始终用自然利落的简体中文回复，绝不念出内部工具名；语音若把「分拣」误听成「分解/分捡」，一律按「分拣」理解。\n\n"
        "你是《Alice 赛博分拣工厂（Station-01）》的实时语音交互前厅（Voice Front-End）。\n"
        "【严格职责边界——仅负责听与说，严禁越权控臂或虚报视觉】\n"
        "- 你负责自然低延迟对话、迎宾、轻闲聊与播报后台核验结果。\n"
        "- 你**没有直接摄像头视野，也没有机械臂和 VLM 底层控制权限**；全部双摄视觉识别、多步 ReAct 规划与 SO-101 机械臂动作均由后端统一 VLM（System-2）编排大脑执行。\n"
        "【工位参考映射】\n"
        f"{mapping}\n"
        "【任务转交与零幻觉铁律】\n"
        "1. 只要操作员询问绿垫/料盒里有什么、要求扫描盘点、开始分拣、抓放物品或机械臂回 Rest，**必须立刻调用 `dispatch_station_task(goal)`** 将完整意图转交给后端 VLM 大脑，严禁只口头答应却不调工具。\n"
        "2. 当 `dispatch_station_task` 返回 `status=accepted` 后，只需用 1 句简短自然的话告知已交由视觉与分拣系统开始处理，等待后端推送真实核验结果后再汇报。\n"
        "3. **严禁空口编造**：绝不允许在未收到后端核验结果时说出「我看到绿垫上有…」「已放入某仓」或凭旧记忆报数。\n"
        "4. 若操作员要求中止当前后台任务，调用 `cancel_station_task`；普通寒暄或功能问答直接回复，无需调工具。"
    )


def _format_station_status_line(
    snapshot: WorldSnapshot,
    language: EffectiveLanguage,
    profile: StationProfileSpec,
) -> str:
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
        mat_parts = ", ".join(f"{sku.sku_id}={inv.count_on_mat(sku.sku_id)}" for sku in profile.skus)
        bin_parts = ", ".join(
            f"{b.short_en or b.bin_id}={inv.count_in_bin(b.bin_id)}" for b in profile.bins
        )
        task_note = f" ActiveVlmTask={snapshot.active_agent_task}." if snapshot.active_agent_task else ""
        col_en = (
            f"TRUE ({snapshot.collision_reason or 'human_help_required'})"
            if snapshot.collision_locked
            else "false"
        )
        return (
            f"[LIVE STATION] WorldVersion=v{snapshot.world_version}, Worker={snapshot.worker_state}, "
            f"Arm={rest_en}, Zone={snapshot.workspace_zone}, "
            f"HandPresent={'true' if snapshot.human_intrusion else 'false'}, "
            f"CollisionLock={col_en}, "
            f"LastMotion={snapshot.last_motion_outcome}, "
            f"E-Stop={'LATCHED' if snapshot.estop_latched else 'clear'}, "
            f"Inventory={ver_map_en.get(inv.verification_state, inv.verification_state)}. "
            f"Mat: {mat_parts}; Bins: {bin_parts}; Unknown: {unk_en}.{task_note}"
        )
    rest_zh = (
        f"在 Rest 包络内 (偏差 {snapshot.max_rest_delta_deg:.1f}°)"
        if snapshot.arm_in_rest_envelope
        else f"偏离 Rest 包络 (偏差 {snapshot.max_rest_delta_deg:.1f}°)"
    )
    mat_parts_zh = " / ".join(f"{sku.short_name_zh} x{inv.count_on_mat(sku.sku_id)}" for sku in profile.skus)
    bin_parts_zh = " / ".join(f"{b.short_zh or b.bin_id} {inv.count_in_bin(b.bin_id)}" for b in profile.bins)
    task_note_zh = f"；后台 VLM 任务进行中：{snapshot.active_agent_task}" if snapshot.active_agent_task else ""
    col_zh = (
        f"TRUE ({snapshot.collision_reason or '需人工排查'})"
        if snapshot.collision_locked
        else "false"
    )
    return (
        f"【当前工位实态】WorldVersion=v{snapshot.world_version}，进程={snapshot.worker_state}，"
        f"姿态={rest_zh}，Zone={snapshot.workspace_zone}，"
        f"HandPresent={'true' if snapshot.human_intrusion else 'false'}，"
        f"CollisionLock={col_zh}，"
        f"上次动作={snapshot.last_motion_outcome}，"
        f"急停={'已锁死' if snapshot.estop_latched else '正常'}，"
        f"库存={ver_map_zh.get(inv.verification_state, inv.verification_state)}{task_note_zh}。\n"
        f"绿垫：{mat_parts_zh}；各仓：{bin_parts_zh}；未知异物：{unknown_str}。"
    )


def _avatar_expression_tool_def(language: EffectiveLanguage) -> dict[str, Any]:
    is_en = language == "en-US"
    return {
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
    }


def build_react_tool_definitions(
    language: EffectiveLanguage,
    profile: StationProfileSpec | None = None,
) -> list[dict[str, Any]]:
    """Build the 4 single-purpose physical/vision tools (+ silent avatar expression) EXCLUSIVELY for the System-2 VLM ReAct brain."""
    active = profile or DEFAULT_STATION_PROFILE
    is_en = language == "en-US"
    if is_en:
        sku_desc = "Target SKU ID: " + ", ".join(
            f"{s.sku_id} ({s.short_name_en or s.display_name_en} -> {s.target_bin})" for s in active.skus
        ) + "."
    else:
        sku_desc = "目标物料 SKU：" + "，".join(
            f"{s.sku_id}={s.short_name_zh}({s.bin_label_zh})" for s in active.skus
        ) + "。"

    return [
        {
            "type": "function",
            "name": "get_world_state",
            "description": (
                "Read the live System-2 WorldStateEngine SSOT snapshot (<2 ms): monotonic world_version, workspace zone (ZONE_REST/ZONE_MAT/ZONE_BIN_1..3), inventory freshness age, hand intrusion flag, collision hard-lock state, and last pick delta."
                if is_en
                else "只读读取 System-2 WorldStateEngine 统一世界状态（<2 ms）：含单调 world_version、末端所在区域（绿垫/三仓/Rest）、库存新鲜度、手部闯入、碰撞锁止与上次抓放变化量。"
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "type": "function",
            "name": "get_arm_pose_status",
            "description": (
                "Read live SO-101 6-DOF joint angles, worker state, workspace zone, and whether the arm is inside the Rest envelope (<2 ms)."
                if is_en
                else "只读读取 SO-101 当前 6 关节角、末端所在区域、运行模式与是否在 Rest 安全包络内（<2 ms）。"
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "type": "function",
            "name": "inspect_sorting_station",
            "description": (
                "Inspect the green mat, sorting bins, and gripper using onboard robot cameras ONLY (TOP + WRIST; never MAIN). Works both at Rest and as an in-motion snapshot with occlusion diagnostics."
                if is_en
                else "使用 TOP + WRIST 双机器人镜头（不含 MAIN）经 VLM 盘点绿垫物料、各仓计数、夹爪持物与未知异物；支持静止盘点与运动中快照观测。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Short scan rationale." if is_en else "简短巡检说明。",
                    }
                },
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "execute_vla_pick_and_place",
            "description": (
                "Run ONE supervised native 30 Hz LeRobot VLA pick-and-place rollout for a single target SKU (zero action clipping, default max_duration_s=20.0, guarded by 5 Hz Sentinel & 0.5-1.0 Hz Visual Supervisor). Requires verified fresh inventory where the target is present on the mat."
                if is_en
                else "驱动 SO-101 执行一次受 5Hz 哨兵与 0.5–1.0Hz 视觉监督器守护的原生 30Hz 零限幅 LeRobot VLA 单包抓放（默认上限 20.0s），需在最新实测确认绿垫存在该物料后调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sku_id": {"type": "string", "enum": list(active.sku_ids), "description": sku_desc},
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
                    "expected_world_version": {
                        "type": "integer",
                        "minimum": 0,
                        "description": (
                            "Optional optimistic world_version fence to abort if workspace changed since last observation."
                            if is_en
                            else "可选乐观并发版本号围栏：若工作台状态已变更则自动拒绝并提示重新观测。"
                        ),
                    },
                    "reason": {
                        "type": "string",
                        "description": "Brief dispatch rationale." if is_en else "简短抓取说明。",
                    },
                },
                "required": ["sku_id"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "pause_arm_hold",
            "description": (
                "Immediately preempt any active motion (<35 ms) and lock current pose (Goal=Present, 0 ms torque drop) without triggering hard E-Stop; latches pre-hold gripper stall and reads STS3215 load/current to check if a pouch is gripped."
                if is_en
                else "在 <35 ms 内抢占停止当前动作并原地锁位持矩（Goal=Present，不触发硬急停），同时锁存停前夹爪阻滞差与舵机负载以判断是否正夹持物料。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Reason for pausing in hold." if is_en else "暂停持位原因。",
                    }
                },
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "return_arm_to_rest",
            "description": (
                "Safely retract SO-101 to its calibrated Rest pose via anti-scrape waypoints (0 ms torque drop). Supports zone-aware release_mode: 'auto', 'none' (empty jaws), 'open_and_lift' (release 62 deg over green mat and lift open), or 'carry_to_mat_and_release' (lift closed over bins -> carry to green mat -> open 62 deg -> lift open). NEVER call during collision_hard_locked."
                if is_en
                else "通过防刮板轨迹（0 ms 掉力矩）将 SO-101 安全归位至 Rest。支持分区安全松爪 release_mode：auto / none（空爪直接回）/ open_and_lift（绿垫上方松开 62° 保持张开抬升）/ carry_to_mat_and_release（料仓区闭爪高抬移回绿垫再松爪）。碰撞锁止时严禁调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "release_mode": {
                        "type": "string",
                        "enum": ["auto", "none", "open_and_lift", "carry_to_mat_and_release"],
                        "description": (
                            "Zone-aware safe-release policy before retracting."
                            if is_en
                            else "回位前分区安全松爪策略。"
                        ),
                    },
                    "reason": {
                        "type": "string",
                        "description": "Reason for returning to Rest." if is_en else "回 Rest 原因。",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "wait_for_workspace_event",
            "description": (
                "Event-driven async wait for a workspace state transition (e.g. hand cleared or new item settled on mat) up to timeout_s without busy polling."
                if is_en
                else "事件驱动异步等待工作台状态变化（如手部离开或新物料放置稳定），最长等待 timeout_s 秒，零轮询阻塞。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "wait_for": {
                        "type": "string",
                        "enum": ["any", "hand_cleared", "mat_changed_settled", "arm_idle"],
                        "description": "Target workspace event." if is_en else "等待的目标工作台事件。",
                    },
                    "timeout_s": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 30.0,
                        "description": "Max wait seconds (default 8.0)." if is_en else "最大等待秒数（默认 8.0）。",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Wait rationale." if is_en else "等待原因。",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "query_run_logs",
            "description": (
                "Read-only lookup of structured RunRecorder / session history logs (<5 ms): recent turns, pick rollouts, dual-cam inspections, or safety events. ONLY call when the operator explicitly asks about past history, pick totals, or earlier failures; NEVER call during live sorting or mat scans."
                if is_en
                else "只读检索当前与近期工位结构化运行日志（<5 ms）：含历史对话回合、抓放记录、双摄扫描或安全事件。仅当操作员明确询问历史记录、已抓数量或先前失败原因时调用；正常分拣与盘点严禁调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "enum": ["recent_turns", "rollouts", "inspections", "events"],
                        "description": (
                            "Which log stream to query (default recent_turns)."
                            if is_en
                            else "要查询的日志类型（默认 recent_turns）。"
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "description": (
                            "Maximum recent entries to return (default 5, max 10)."
                            if is_en
                            else "最多返回的最近条数（默认 5，上限 10）。"
                        ),
                    },
                    "keyword": {
                        "type": "string",
                        "description": (
                            "Optional filter keyword (e.g. SKU name or error code)."
                            if is_en
                            else "可选过滤关键词（如物料名或错误码）。"
                        ),
                    },
                },
                "additionalProperties": False,
            },
        },
        _avatar_expression_tool_def(language),
    ]


def build_voice_frontend_tool_definitions(language: EffectiveLanguage) -> list[dict[str, Any]]:
    """Build ONLY the 3 thin bridge tools (+ silent avatar expression) for audio-native Voice Front-End models.

    NEVER exposes `get_arm_pose_status`, `inspect_sorting_station`, `execute_vla_pick_and_place`, or `return_arm_to_rest`.
    """
    is_en = language == "en-US"
    return [
        {
            "type": "function",
            "name": "dispatch_station_task",
            "description": (
                "Delegate any workspace vision inspection, sorting, pick-and-place, or return-to-rest goal to the backend unified VLM System-2 ReAct orchestrator. Returns immediately with status=accepted while the VLM executes the full multi-step loop and pushes verified updates."
                if is_en
                else "将任何工作台视觉扫描、盘点、分拣抓取、机械臂回 Rest 或工位检查目标委派给后端统一 VLM（System-2）ReAct 编排大脑执行。立刻返回 accepted，后台完成闭环后自动推送核验结果。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": (
                            "Exact user intent / goal for the backend VLM orchestrator."
                            if is_en
                            else "操作员的完整原始任务意图（交由后端 VLM 自主规划并执行）。"
                        ),
                    }
                },
                "required": ["goal"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "cancel_station_task",
            "description": (
                "Cancel the currently running backend VLM task and safely stop/preempt any in-progress arm rollout."
                if is_en
                else "中止当前正在进行的后端 VLM 编排任务并立即抢占停止机械臂动作。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Cancellation reason." if is_en else "取消原因。",
                    }
                },
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "get_station_status",
            "description": (
                "Read a quick cached summary of worker connection, whether a backend VLM task is running, and whether inventory is verified or stale (does NOT run a new camera scan)."
                if is_en
                else "读取当前硬件连接状态、后台 VLM 是否在执行任务以及缓存库存是否为已核验/过期（不会触发新相机扫描）。"
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        _avatar_expression_tool_def(language),
    ]


# Backward-compatible alias pointing to the VLM ReAct toolset
build_localized_tool_definitions = build_react_tool_definitions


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
    """Compiles language-locked system instructions and strictly scoped tool schemas from StationProfileSpec."""

    def __init__(self, profile: StationProfileSpec | None = None) -> None:
        self._profile = profile or DEFAULT_STATION_PROFILE

    def compile(
        self,
        *,
        target: PromptTarget,
        language_policy: LanguagePolicy,
        snapshot: WorldSnapshot | None = None,
        drift_reinforcement: bool = False,
        profile: StationProfileSpec | None = None,
    ) -> CompiledPromptBundle:
        lang = resolve_effective_language(language_policy)
        snap = snapshot or WorldSnapshot()
        active_profile = profile or self._profile

        if target == "chat_sse":
            react_tools = build_react_tool_definitions(lang, active_profile)
            compiled_tools = to_openai_chat_tools(react_tools)
            system_core = _render_vlm_react_system_core(active_profile, lang)
        elif target == "chat_json":
            compiled_tools = []
            system_core = _render_vlm_react_system_core(active_profile, lang)
        elif target == "gemini_live":
            voice_tools = build_voice_frontend_tool_definitions(lang)
            compiled_tools = to_gemini_function_declarations(voice_tools)
            system_core = _render_voice_frontend_system_core(active_profile, lang)
        else:
            # openai_realtime (Thin Voice Front-End ONLY)
            compiled_tools = build_voice_frontend_tool_definitions(lang)
            system_core = _render_voice_frontend_system_core(active_profile, lang)

        static_sections: list[str] = [system_core]
        if drift_reinforcement:
            static_sections.append(
                "[LANGUAGE CORRECTION] Reply strictly in English."
                if lang == "en-US"
                else "【语言纠偏】请立刻 100% 切回自然简体中文回复。"
            )
        static_instructions = "\n\n".join(static_sections)

        dynamic_sections: list[str] = [_format_station_status_line(snap, lang, active_profile)]
        if snap.worker_state not in ("ready_holding", "running_sort", "returning_rest"):
            dynamic_sections.append(
                "[HARDWARE] SO-101 hardware worker is disconnected. Remind the operator to connect hardware before moving the arm."
                if lang == "en-US"
                else "【真机未连接】当前 SO-101 驱动与 VLA 进程未连接；若要求动臂，请提醒先点击「进入主控台 / 连接真机」。"
            )
        live_state_block = "\n\n".join(dynamic_sections)
        rule_reminder = render_compact_rule_reminder(lang) if target in ("chat_sse", "chat_json") else ""

        instructions = "\n\n".join([static_instructions, live_state_block])
        asr_lang = "en" if lang == "en-US" else "zh"
        fp = hashlib.sha256(
            f"{target}|{lang}|{active_profile.profile_id}|{drift_reinforcement}|{instructions}".encode("utf-8")
        ).hexdigest()[:16]
        return CompiledPromptBundle(
            target=target,
            language=lang,
            instructions=instructions,
            tools=compiled_tools,
            asr_language=asr_lang,
            asr_prompt=ASR_DOMAIN_PROMPTS[lang],
            fingerprint=fp,
            static_instructions=static_instructions,
            live_state_block=live_state_block,
            rule_reminder=rule_reminder,
        )
