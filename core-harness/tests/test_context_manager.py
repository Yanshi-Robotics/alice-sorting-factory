"""Unit & regression tests for Alice Sorting Factory v2.0.1 context_manager & prompt split."""
from __future__ import annotations

import json

from factory_harness import (
    DEFAULT_STATION_PROFILE,
    PHYSICAL_AND_VISION_TOOL_NAMES,
    VOICE_BRIDGE_TOOL_NAMES,
    LanguagePolicy,
    PromptCompiler,
    StationInventorySnapshot,
    WorldSnapshot,
    build_context_budget_snapshot,
    build_deterministic_compaction_summary,
    build_react_tool_definitions,
    compact_tool_result_for_llm,
    compute_context_breakdown,
    estimate_messages_tokens,
    estimate_text_tokens,
    estimate_tools_tokens,
    is_poisoned_or_echo_text,
    prune_in_turn_tool_messages,
    render_compact_rule_reminder,
)


def test_prompt_compiler_splits_static_prefix_from_dynamic_tail_state() -> None:
    compiler = PromptCompiler(DEFAULT_STATION_PROFILE)
    policy = LanguagePolicy(mode="zh-CN")

    world_v1 = WorldSnapshot(
        inventory=StationInventorySnapshot(guoren=1, nangua=0, mahua=1, verification_state="verified"),
        arm_in_rest_envelope=True,
        max_rest_delta_deg=0.9,
        world_version=1,
    )
    world_v2 = WorldSnapshot(
        inventory=StationInventorySnapshot(guoren=0, nangua=2, mahua=0, bin_left=1, verification_state="stale"),
        arm_in_rest_envelope=False,
        max_rest_delta_deg=18.4,
        world_version=9,
        collision_locked=True,
    )

    b1 = compiler.compile(target="chat_sse", snapshot=world_v1, language_policy=policy)
    b2 = compiler.compile(target="chat_sse", snapshot=world_v2, language_policy=policy)

    # Static prefix MUST be byte-identical across world changes so Ollama/OpenAI KV cache hits 100%.
    assert b1.static_instructions
    assert b1.static_instructions == b2.static_instructions
    assert "WorldVersion" not in b1.static_instructions

    # Dynamic tail block reflects live state and changes cleanly across world snapshots.
    assert b1.live_state_block != b2.live_state_block
    assert "v1" in b1.live_state_block
    assert "v9" in b2.live_state_block
    assert "CollisionLock=TRUE" in b2.live_state_block

    # Compact 1-line rule reminder is short and actionable.
    assert b1.rule_reminder == render_compact_rule_reminder("zh-CN")
    assert len(b1.rule_reminder) <= 220
    assert "inspect_sorting_station" in b1.rule_reminder
    assert "query_run_logs" in b1.rule_reminder

    # Backward-compatible combined instructions still embeds both static & live state.
    assert b1.static_instructions in b1.instructions
    assert b1.live_state_block in b1.instructions


def test_query_run_logs_isolated_to_react_never_voice_front_inc1130() -> None:
    assert "query_run_logs" in PHYSICAL_AND_VISION_TOOL_NAMES
    assert "query_run_logs" not in VOICE_BRIDGE_TOOL_NAMES

    react_tools = build_react_tool_definitions(DEFAULT_STATION_PROFILE)
    react_names = [t.get("name") or t.get("function", {}).get("name") for t in react_tools]
    assert "query_run_logs" in react_names

    compiler = PromptCompiler(DEFAULT_STATION_PROFILE)
    world = WorldSnapshot()
    for target in ("openai_realtime", "gemini_live"):
        bundle = compiler.compile(target=target, snapshot=world, language_policy=LanguagePolicy(mode="zh-CN"))
        voice_names = {t.get("name") or t.get("function", {}).get("name") for t in bundle.tools}
        assert "query_run_logs" not in voice_names
        assert "inspect_sorting_station" not in voice_names
        assert "execute_vla_pick_and_place" not in voice_names


def test_compact_tool_result_prunes_pick_and_inspect_bloat_over_75_percent() -> None:
    # Realistic 11-tick execute_vla_pick_and_place payload matching 2026-12-05 incident (~6KB).
    raw_pick = {
        "ok": True,
        "sku_id": "nangua",
        "name_zh": "南瓜仁酥",
        "target_bin": "middle",
        "bin_label_zh": "2 号中仓",
        "stop_reason": "early_stop_rest",
        "duration_s": 12.6,
        "in_rest_envelope": True,
        "max_rest_delta_deg": 1.35,
        "anomaly_class": "NONE",
        "human_help_required": False,
        "recommended_release_mode": "none",
        "supervision_ticks": [
            {
                "tick_id": f"tk-{i}",
                "provider": "ollama",
                "model": "alice-sys2-qwen3vl-4b-instruct:v1",
                "status": "ok",
                "anomaly_class": "NONE",
                "gripper_loaded": True,
                "measured_rolling_hz": 1.04,
                "latency_ms": 845.2,
                "frame_urls": {
                    "top": f"/api/runs/run-20261205/vlm/tick-{i}-top.jpg",
                    "wrist": f"/api/runs/run-20261205/vlm/tick-{i}-wrist.jpg",
                },
                "saved_frames": {
                    "top": f"vlm/tick-{i}-top.jpg",
                    "wrist": f"vlm/tick-{i}-wrist.jpg",
                },
                "summary": "夹爪正平稳抓取南瓜仁酥向 2 号中仓移动，工作台无手部闯入，轨迹正常。",
            }
            for i in range(11)
        ],
        "meta": {"raw_response_text": "x" * 1200, "extra_debug": {"foo": "bar"}},
    }
    raw_pick_str = json.dumps(raw_pick, ensure_ascii=False)
    compacted_pick = compact_tool_result_for_llm(
        "execute_vla_pick_and_place",
        raw_pick,
        live_state_block="v5 · Rest=在位 · 绿垫 果1/南0/麻0",
        rule_reminder=render_compact_rule_reminder("zh-CN"),
    )
    compacted_pick_str = json.dumps(compacted_pick, ensure_ascii=False)

    assert len(compacted_pick_str) < len(raw_pick_str) * 0.25
    assert "supervision_ticks" not in compacted_pick
    assert compacted_pick["supervision_tick_count"] == 11
    assert compacted_pick["sku_id"] == "nangua"
    assert compacted_pick["stop_reason"] == "early_stop_rest"
    assert compacted_pick["_live_station_state"] == "v5 · Rest=在位 · 绿垫 果1/南0/麻0"
    assert "_rule_reminder" in compacted_pick

    # Realistic inspect_sorting_station payload with heavy meta & frame paths.
    raw_inspect = {
        "ok": True,
        "inventory": {
            "guoren": 1,
            "nangua": 0,
            "mahua": 1,
            "bin_left": 1,
            "bin_middle": 1,
            "bin_right": 0,
            "unknown_objects": [],
            "verification_state": "verified",
            "confidence": 0.96,
            "notes": "绿垫上清晰可见 1 包棕色夏威夷果仁酥与 1 包黄色小麻花",
        },
        "meta": {
            "provider": "ollama",
            "model": "alice-sys2-qwen3vl-4b-instruct:v1",
            "latency_ms": 812.0,
            "camera_views": ["top", "wrist"],
            "frame_urls": {"top": "/api/runs/r1/vlm/top.jpg", "wrist": "/api/runs/r1/vlm/wrist.jpg"},
            "saved_frames": {"top": "vlm/top.jpg", "wrist": "vlm/wrist.jpg"},
            "raw_response_text": json.dumps({"guoren": 1, "notes": "verbose " * 120}),
        },
    }
    raw_inspect_str = json.dumps(raw_inspect, ensure_ascii=False)
    compacted_inspect = compact_tool_result_for_llm(
        "inspect_sorting_station",
        raw_inspect,
        live_state_block="v6 · Rest=在位 · 绿垫 果1/南0/麻1",
        rule_reminder=render_compact_rule_reminder("zh-CN"),
    )
    compacted_inspect_str = json.dumps(compacted_inspect, ensure_ascii=False)

    assert len(compacted_inspect_str) < len(raw_inspect_str) * 0.45
    assert "meta" not in compacted_inspect
    assert compacted_inspect["inventory"]["guoren"] == 1
    assert compacted_inspect["inventory"]["mahua"] == 1
    assert compacted_inspect["inventory"]["verification_state"] == "verified"


def test_prune_in_turn_tool_messages_folds_older_tool_rounds_only() -> None:
    msgs = [
        {"role": "system", "content": "Static system prompt " * 20},
        {"role": "user", "content": "请把绿垫上所有零食归仓"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "inspect_sorting_station", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "inspect_sorting_station", "content": json.dumps({"ok": True, "inventory": {"guoren": 2, "nangua": 1, "mahua": 0}, "pad": "x" * 1600})},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "function": {"name": "execute_vla_pick_and_place", "arguments": '{"sku_id":"guoren"}'}}]},
        {"role": "tool", "tool_call_id": "c2", "name": "execute_vla_pick_and_place", "content": json.dumps({"ok": True, "sku_id": "guoren", "stop_reason": "early_stop_rest", "pad": "y" * 1600})},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c3", "function": {"name": "inspect_sorting_station", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c3", "name": "inspect_sorting_station", "content": json.dumps({"ok": True, "inventory": {"guoren": 1, "nangua": 1, "mahua": 0}, "latest": True})},
    ]

    # Generous budget: no pruning.
    out_noop, pruned_noop = prune_in_turn_tool_messages(msgs, tools=[], max_tokens=32768, soft_ratio=0.75)
    assert pruned_noop is False
    assert out_noop == msgs

    # Tight budget: triggers in-turn folding while keeping latest tool observation verbatim.
    tok_before = estimate_messages_tokens(msgs, [])
    out_folded, pruned = prune_in_turn_tool_messages(msgs, tools=[], max_tokens=1200, soft_ratio=0.75)
    tok_after = estimate_messages_tokens(out_folded, [])
    assert pruned is True
    assert tok_after < tok_before
    assert out_folded[0] == msgs[0]
    assert out_folded[1] == msgs[1]
    assert out_folded[-1] == msgs[-1]  # Latest observation untouched!
    assert '"folded": true' in out_folded[3]["content"]


def test_poisoned_echo_detection_and_deterministic_compaction_summary() -> None:
    poisoned = '检测到误识别工具名“scanning”，已按安全铁律拒绝执行。实测库存处于待扫描/过期状态，立即调用双摄 VLM 盘点确认。'
    assert is_poisoned_or_echo_text(poisoned) is True
    assert is_poisoned_or_echo_text("Unknown tool: scanning") is True
    assert is_poisoned_or_echo_text("绿垫已清空，3 包零食全部归仓。") is False

    dropped = [
        {"role": "user", "content": "帮我扫描绿垫"},
        {"role": "assistant", "content": poisoned},
        {"role": "assistant", "content": "[tools: inspect_sorting_station(ok)] 绿垫上有 1 包南瓜仁酥。"},
        {"role": "user", "content": "抓南瓜仁酥放中盒"},
        {"role": "assistant", "content": "[tools: execute_vla_pick_and_place(nangua,ok)] 已完成南瓜仁酥归仓。"},
    ]
    summary = build_deterministic_compaction_summary(dropped, max_chars=900)
    assert "scanning" not in summary
    assert "误识别工具名" not in summary
    assert "inspect_sorting_station" in summary
    assert "execute_vla_pick_and_place" in summary


def test_context_breakdown_and_budget_snapshot() -> None:
    tools = build_react_tool_definitions(DEFAULT_STATION_PROFILE)
    sys_text = "System prompt content"
    mem_msgs = [{"role": "user", "content": "历史会话摘要：\n- 之前抓了 1 包果仁酥"}]
    turn_msgs = [{"role": "user", "content": "扫描绿垫"}]
    all_msgs = [{"role": "system", "content": sys_text}, *mem_msgs, *turn_msgs]

    bd = compute_context_breakdown(
        system_text=sys_text,
        tools=tools,
        memory_messages=mem_msgs,
        turn_messages=turn_msgs,
    )
    assert bd.system_tokens > 0
    assert bd.tools_tokens == estimate_tools_tokens(tools)
    assert bd.memory_tokens > 0
    assert bd.message_tokens > 0
    assert bd.total_tokens == estimate_messages_tokens(all_msgs, tools)

    snap_est = build_context_budget_snapshot(
        breakdown=bd,
        limit_tokens=8192,
        provider="ollama",
        model="alice-sys2-qwen3vl-4b-instruct:v1",
        memory_mode="stateless_logs",
        clamped_for_vram=True,
        clamp_reason="16GB GPU + pi05",
    )
    assert snap_est.usage_source == "estimated"
    assert snap_est.used_tokens == bd.total_tokens
    assert snap_est.clamped_for_vram is True

    snap_exact = build_context_budget_snapshot(
        breakdown=bd,
        limit_tokens=8192,
        provider="ollama",
        model="alice-sys2-qwen3vl-4b-instruct:v1",
        memory_mode="stateless_logs",
        provider_input_tokens=3072,
    )
    assert snap_exact.usage_source == "provider"
    assert snap_exact.used_tokens == 3072
    assert snap_exact.percent == int(round((3072 / 8192) * 100))
    assert estimate_text_tokens("你好世界 hello") > 0
