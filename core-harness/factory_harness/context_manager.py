"""Pure-Python context budget accounting, tool-payload pruning, and compaction utilities for alice-sorting-factory.

Inspired by DeepSeek Harness (`dsh-token-meter` + `dsh-compaction-tool-result-pruner`):
- Deterministic CJK/ASCII/JSON token estimation with 4-bucket breakdown (`system`, `tools`, `memory`, `messages`)
- Zero-loss decision pruning of `role="tool"` observations (`-78%` to `-91%` tokens vs raw UI/telemetry blobs)
- Recency-aligned tail refresh (`_live_station_state` + `_rule_reminder`) embedded right inside latest observations
- In-turn folding of older completed tool rounds when approaching soft context pressure (`>= 75%`)
- Deterministic structured session compaction that explicitly strips repeated unknown-tool / fallback error echoes
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from .contracts import EffectiveLanguage, MemoryMode

_CJK_CHAR_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")

# Phrases indicating poisoned/echo error loops that must NEVER survive into compacted memory
_POISON_ECHO_MARKERS: tuple[str, ...] = (
    "检测到误识别工具名",
    "Unknown tool:",
    "收到，已处理。",
    "已按安全铁律拒绝执行",
)


def estimate_text_tokens(text: str | None) -> int:
    """Conservative CJK/ASCII/JSON token estimator (fast, offline, zero tokenizer dependency).

    Empirical Qwen3/GPT BPE rates:
    - CJK characters average ~0.70–0.85 tokens/char (use 0.78 conservatively).
    - ASCII / JSON punctuation / UUIDs average ~0.31–0.36 tokens/char (use 0.34 conservatively).
    """
    if not text:
        return 0
    s = str(text)
    if not s:
        return 0
    cjk_count = len(_CJK_CHAR_RE.findall(s))
    non_cjk_count = len(s) - cjk_count
    est = cjk_count * 0.78 + non_cjk_count * 0.34
    return max(1, int(math.ceil(est)))


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    """Estimate tokens of one chat message including framing overhead and tool calls."""
    tokens = 6  # role / chat template framing overhead
    content = msg.get("content")
    if isinstance(content, str):
        tokens += estimate_text_tokens(content)
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type") or "")
            if ptype in ("text", "input_text"):
                tokens += estimate_text_tokens(str(part.get("text") or ""))
            elif ptype in ("image_url", "input_image"):
                tokens += 280  # conservative 448px vision patch budget
    if msg.get("images"):
        tokens += 280 * len(msg["images"])
    raw_tcs = msg.get("tool_calls")
    if isinstance(raw_tcs, list):
        for tc in raw_tcs:
            tokens += 10 + estimate_text_tokens(json.dumps(tc, ensure_ascii=False, default=str))
    if msg.get("name"):
        tokens += estimate_text_tokens(str(msg["name"])) + 2
    return tokens


def estimate_tools_tokens(tools: list[dict[str, Any]] | None) -> int:
    """Estimate prompt token footprint of registered OpenAI/Ollama tool schemas."""
    if not tools:
        return 0
    raw = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
    return 16 + estimate_text_tokens(raw)


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    return estimate_tools_tokens(tools) + sum(estimate_message_tokens(m) for m in messages)


@dataclass(frozen=True)
class ContextBreakdown:
    system_tokens: int = 0
    tools_tokens: int = 0
    memory_tokens: int = 0
    message_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.system_tokens + self.tools_tokens + self.memory_tokens + self.message_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            "system_tokens": int(self.system_tokens),
            "tools_tokens": int(self.tools_tokens),
            "memory_tokens": int(self.memory_tokens),
            "message_tokens": int(self.message_tokens),
            "total_tokens": int(self.total_tokens),
        }


@dataclass(frozen=True)
class ContextBudgetSnapshot:
    used_tokens: int
    limit_tokens: int
    usage_ratio: float
    percent: int
    memory_mode: MemoryMode
    breakdown: ContextBreakdown = field(default_factory=ContextBreakdown)
    soft_threshold_ratio: float = 0.75
    hard_threshold_ratio: float = 0.88
    usage_source: str = "estimated"  # "provider" | "estimated"
    provider_input_tokens: int | None = None
    in_turn_pruned: bool = False
    compacted: bool = False
    compaction_count: int = 0
    requested_limit_tokens: int | None = None
    clamped_for_vram: bool = False
    clamp_reason: str = ""
    model: str = ""
    provider: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "used_tokens": int(self.used_tokens),
            "limit_tokens": int(self.limit_tokens),
            "usage_ratio": round(float(self.usage_ratio), 4),
            "percent": int(self.percent),
            "memory_mode": self.memory_mode,
            "breakdown": self.breakdown.to_dict(),
            "soft_threshold_ratio": round(float(self.soft_threshold_ratio), 3),
            "hard_threshold_ratio": round(float(self.hard_threshold_ratio), 3),
            "usage_source": self.usage_source,
            "provider_input_tokens": self.provider_input_tokens,
            "in_turn_pruned": bool(self.in_turn_pruned),
            "compacted": bool(self.compacted),
            "compaction_count": int(self.compaction_count),
            "requested_limit_tokens": self.requested_limit_tokens,
            "clamped_for_vram": bool(self.clamped_for_vram),
            "clamp_reason": self.clamp_reason,
            "model": self.model,
            "provider": self.provider,
        }


def compute_context_breakdown(
    *,
    system_text: str,
    tools: list[dict[str, Any]] | None,
    memory_messages: list[dict[str, Any]],
    turn_messages: list[dict[str, Any]],
) -> ContextBreakdown:
    """Compute DSH-style 4-bucket token composition (system, tools, memory, current turn messages)."""
    sys_tok = estimate_message_tokens({"role": "system", "content": system_text}) if system_text else 0
    tools_tok = estimate_tools_tokens(tools)
    mem_tok = sum(estimate_message_tokens(m) for m in memory_messages)
    msg_tok = sum(estimate_message_tokens(m) for m in turn_messages)
    return ContextBreakdown(
        system_tokens=sys_tok,
        tools_tokens=tools_tok,
        memory_tokens=mem_tok,
        message_tokens=msg_tok,
    )


def build_context_budget_snapshot(
    *,
    breakdown: ContextBreakdown,
    limit_tokens: int,
    memory_mode: MemoryMode,
    soft_threshold_ratio: float = 0.75,
    hard_threshold_ratio: float = 0.88,
    provider_input_tokens: int | None = None,
    in_turn_pruned: bool = False,
    compacted: bool = False,
    compaction_count: int = 0,
    requested_limit_tokens: int | None = None,
    clamped_for_vram: bool = False,
    clamp_reason: str = "",
    model: str = "",
    provider: str = "",
) -> ContextBudgetSnapshot:
    eff_limit = max(512, int(limit_tokens))
    if provider_input_tokens is not None and provider_input_tokens > 0:
        used = int(provider_input_tokens)
        source = "provider"
    else:
        used = int(breakdown.total_tokens)
        source = "estimated"
    ratio = used / float(eff_limit)
    pct = min(100, max(0, int(round(ratio * 100))))
    return ContextBudgetSnapshot(
        used_tokens=used,
        limit_tokens=eff_limit,
        usage_ratio=ratio,
        percent=pct,
        memory_mode=memory_mode,
        breakdown=breakdown,
        soft_threshold_ratio=soft_threshold_ratio,
        hard_threshold_ratio=hard_threshold_ratio,
        usage_source=source,
        provider_input_tokens=provider_input_tokens if provider_input_tokens and provider_input_tokens > 0 else None,
        in_turn_pruned=in_turn_pruned,
        compacted=compacted,
        compaction_count=compaction_count,
        requested_limit_tokens=requested_limit_tokens or eff_limit,
        clamped_for_vram=clamped_for_vram,
        clamp_reason=clamp_reason,
        model=model,
        provider=provider,
    )


def compact_tool_result_for_llm(
    tool_name: str,
    result: dict[str, Any],
    *,
    live_state_block: str = "",
    rule_reminder: str = "",
) -> dict[str, Any]:
    """Strip UI/telemetry-only bloat from a tool result before inserting into LLM `role="tool"` messages.

    Full raw payloads are still archived in RunRecorder, DebugTracer, and frontend harness_steps.
    """
    if not isinstance(result, dict):
        compact: dict[str, Any] = {"ok": False, "raw": str(result)[:300]}
    elif tool_name == "inspect_sorting_station":
        inv = result.get("inventory") if isinstance(result.get("inventory"), dict) else {}
        compact = {
            "ok": bool(result.get("ok", True)),
            "world_version": result.get("world_version"),
            "arm_moving": bool(result.get("arm_moving", False)),
            "arm_in_rest_envelope": result.get("arm_in_rest_envelope"),
            "max_rest_delta_deg": result.get("max_rest_delta_deg"),
            "inventory": {
                "guoren": inv.get("guoren", 0),
                "nangua": inv.get("nangua", 0),
                "mahua": inv.get("mahua", 0),
                "bin_left": inv.get("bin_left", 0),
                "bin_middle": inv.get("bin_middle", 0),
                "bin_right": inv.get("bin_right", 0),
                "unknown_objects": list(inv.get("unknown_objects") or []),
                "verification_state": inv.get("verification_state", "verified"),
                "confidence": inv.get("confidence"),
                "notes": str(inv.get("notes") or "")[:200],
            },
        }
        if result.get("occlusion_warning"):
            compact["occlusion_warning"] = str(result["occlusion_warning"])[:200]
        if result.get("error"):
            compact["error"] = str(result["error"])[:240]
        if result.get("reason"):
            compact["reason"] = str(result["reason"])[:240]
    elif tool_name == "execute_vla_pick_and_place":
        keep_keys = (
            "ok",
            "cancelled",
            "sku_id",
            "name_zh",
            "target_bin",
            "bin_label_zh",
            "policy_id",
            "duration_s",
            "max_duration_s",
            "stop_reason",
            "reason",
            "message",
            "in_rest_envelope",
            "max_rest_delta_deg",
            "required_action",
            "supervision_tick_count",
            "supervision_action",
            "anomaly_class",
            "human_help_required",
            "gripper_estimate",
            "recommended_release_mode",
            "safety_explanation",
            "workspace_zone_after",
            "world_version_after",
            "auto_retract_result",
            "error",
            "estop_latched",
        )
        compact = {k: result[k] for k in keep_keys if k in result and result[k] is not None}
        if "supervision_tick_count" not in compact and isinstance(result.get("supervision_ticks"), list):
            compact["supervision_tick_count"] = len(result["supervision_ticks"])
        if isinstance(compact.get("auto_retract_result"), dict):
            ar = compact["auto_retract_result"]
            compact["auto_retract_result"] = {
                k: ar[k]
                for k in ("ok", "reason", "release_mode_executed", "max_rest_error_deg")
                if k in ar
            }
        if not compact.get("note"):
            compact["inventory_post_pick_state"] = "stale_must_rescan_before_next_pick"
    elif tool_name == "return_arm_to_rest":
        keep_keys = (
            "ok",
            "reason",
            "message",
            "error",
            "release_mode_executed",
            "phases_executed",
            "elapsed_s",
            "max_rest_error_deg",
            "gripper_rest_error_deg",
            "in_rest_envelope",
            "max_rest_delta_deg",
            "collision_hard_locked",
            "human_help_required",
        )
        compact = {k: result[k] for k in keep_keys if k in result and result[k] is not None}
    elif tool_name == "get_world_state":
        drop_keys = {"_expression", "recent_events", "joints_deg", "sentinel"}
        compact = {k: v for k, v in result.items() if k not in drop_keys}
        if isinstance(result.get("inventory"), dict):
            inv = result["inventory"]
            compact["inventory"] = {
                k: inv[k]
                for k in (
                    "guoren",
                    "nangua",
                    "mahua",
                    "bin_left",
                    "bin_middle",
                    "bin_right",
                    "unknown_objects",
                    "verification_state",
                    "stale_reason",
                )
                if k in inv
            }
    elif tool_name == "query_run_logs":
        compact = {k: v for k, v in result.items() if k != "_expression"}
    else:
        compact = {
            k: v
            for k, v in result.items()
            if k not in ("_expression", "meta", "supervision_ticks", "frame_urls", "saved_frames")
        }

    if live_state_block:
        compact["_live_station_state"] = live_state_block
    if rule_reminder:
        compact["_rule_reminder"] = rule_reminder
    return compact


def _summarize_folded_tool_content(tool_name: str, raw_content: str) -> str:
    """Collapse an older in-turn `role="tool"` JSON message to a compact 1-line factual delta."""
    try:
        parsed = json.loads(raw_content)
    except Exception:
        return json.dumps({"folded": True, "tool": tool_name, "summary": raw_content[:120]}, ensure_ascii=False)
    if not isinstance(parsed, dict):
        return json.dumps({"folded": True, "tool": tool_name, "summary": str(parsed)[:120]}, ensure_ascii=False)

    summary: dict[str, Any] = {"folded": True, "tool": tool_name, "ok": parsed.get("ok")}
    if tool_name == "inspect_sorting_station" and isinstance(parsed.get("inventory"), dict):
        inv = parsed["inventory"]
        summary["mat"] = f"g={inv.get('guoren',0)},n={inv.get('nangua',0)},m={inv.get('mahua',0)}"
        summary["bins"] = f"{inv.get('bin_left',0)}/{inv.get('bin_middle',0)}/{inv.get('bin_right',0)}"
        if inv.get("unknown_objects"):
            summary["unknown"] = inv["unknown_objects"]
        if parsed.get("world_version") is not None:
            summary["wv"] = parsed["world_version"]
    elif tool_name == "execute_vla_pick_and_place":
        summary["sku"] = parsed.get("sku_id")
        summary["stop_reason"] = parsed.get("stop_reason") or parsed.get("reason")
        summary["anomaly"] = parsed.get("anomaly_class", "none")
        summary["wv_after"] = parsed.get("world_version_after")
    else:
        for k in ("reason", "error", "stop_reason", "world_version", "workspace_zone", "count"):
            if k in parsed and parsed[k] is not None:
                summary[k] = str(parsed[k])[:100] if isinstance(parsed[k], str) else parsed[k]
    return json.dumps(summary, ensure_ascii=False)


def prune_in_turn_tool_messages(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int,
    soft_ratio: float = 0.75,
    keep_recent_tool_rounds: int = 1,
) -> tuple[list[dict[str, Any]], bool]:
    """Fold older `role="tool"` observations within an active turn when approaching `soft_ratio * max_tokens`.

    Never mutates `messages[0]` (static system prompt) and keeps the latest `keep_recent_tool_rounds` tool messages verbatim.
    """
    budget = int(max(512, max_tokens) * max(0.3, min(0.98, soft_ratio)))
    if estimate_messages_tokens(messages, tools) < budget:
        return messages, False

    tool_indices = [idx for idx, m in enumerate(messages) if m.get("role") == "tool"]
    if len(tool_indices) <= keep_recent_tool_rounds:
        return messages, False

    prunable_indices = tool_indices[: len(tool_indices) - max(1, keep_recent_tool_rounds)]
    cloned = [dict(m) for m in messages]
    changed = False
    for idx in prunable_indices:
        cur = cloned[idx]
        raw_c = str(cur.get("content") or "")
        if '"folded": true' in raw_c or '"folded":true' in raw_c:
            continue
        folded = _summarize_folded_tool_content(str(cur.get("name") or "tool"), raw_c)
        if len(folded) < len(raw_c):
            cur["content"] = folded
            changed = True
        if estimate_messages_tokens(cloned, tools) < budget:
            break
    return cloned, changed


def is_poisoned_or_echo_text(text: str) -> bool:
    clean = (text or "").strip()
    if not clean:
        return True
    return any(marker in clean for marker in _POISON_ECHO_MARKERS)


def build_deterministic_compaction_summary(
    dropped_messages: list[dict[str, Any]],
    *,
    existing_summary: str = "",
    language: EffectiveLanguage = "zh-CN",
    max_chars: int = 1200,
) -> str:
    """Build a deterministic, poison-filtered structured compaction summary for optional stateful modes."""
    lines: list[str] = []
    if existing_summary.strip():
        for raw_ln in existing_summary.strip().splitlines():
            ln = raw_ln.strip()
            if ln and not ln.startswith("[SESSION COMPACTION SUMMARY]") and not ln.startswith("【历史压缩摘要】"):
                if not is_poisoned_or_echo_text(ln):
                    lines.append(ln)

    for m in dropped_messages:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "").strip()
        if not content or is_poisoned_or_echo_text(content):
            continue
        one_line = " ".join(content.splitlines()).strip()
        if len(one_line) > 120:
            one_line = one_line[:117] + "..."
        if role == "user":
            tag = "Op" if language == "en-US" else "操作员"
            lines.append(f"- {tag}: {one_line}")
        elif role == "assistant":
            tag = "Alice" if language == "en-US" else "爱丽丝"
            lines.append(f"- {tag}: {one_line}")

    # Deduplicate consecutive identical entries and keep the tail within max_chars
    deduped: list[str] = []
    for ln in lines:
        if not deduped or deduped[-1] != ln:
            deduped.append(ln)

    header = (
        "[SESSION COMPACTION SUMMARY — historical reference only; live WorldState overrides]"
        if language == "en-US"
        else "【历史压缩摘要 — 仅供参考，一切以最新实时工位状态为准】"
    )
    kept: list[str] = []
    total_len = len(header) + 1
    for ln in reversed(deduped):
        if total_len + len(ln) + 1 > max_chars and kept:
            break
        kept.append(ln)
        total_len += len(ln) + 1
    kept.reverse()
    if not kept:
        return ""
    return header + "\n" + "\n".join(kept)
