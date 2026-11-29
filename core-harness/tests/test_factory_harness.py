"""Unit tests for alice-sorting-factory System-2 core-harness (v1.3.0 minimalist 3-primitive edition)."""
from __future__ import annotations

import pytest

from factory_harness import (
    ASR_DOMAIN_PROMPTS,
    CANONICAL_SORT_INSTRUCTIONS,
    DEFAULT_VLA_MAX_DURATION_S,
    OPENING_GREETINGS,
    LanguagePolicy,
    PromptCompiler,
    SessionCostGuard,
    StationInventorySnapshot,
    WorldSnapshot,
    assert_canonical_sort_instruction,
    compile_vlm_station_prompt,
    detect_language_drift,
    is_asr_hallucination,
    is_estop_intent,
    is_reset_estop_intent,
    load_profile_canonical_tasks,
    parse_sort_requests_from_text,
    __version__,
)


def test_version_and_canonical_english_instructions_locked() -> None:
    assert __version__ == "1.4.0"
    assert DEFAULT_VLA_MAX_DURATION_S == 20.0
    assert CANONICAL_SORT_INSTRUCTIONS == {
        "guoren": "Put the brown macadamia snack into the left box.",
        "nangua": "Put the pumpkin seed crisp into the middle box.",
        "mahua": "Put the yellow twist snack into the right box.",
    }
    assert load_profile_canonical_tasks() == CANONICAL_SORT_INSTRUCTIONS
    assert assert_canonical_sort_instruction("Put the yellow twist snack into the right box.") == "mahua"
    with pytest.raises(ValueError):
        assert_canonical_sort_instruction("把小麻花放进盒子里。")


def test_parse_sort_requests_and_estop_intents() -> None:
    parsed = parse_sort_requests_from_text("先把两包小麻花和一包夏威夷果仁酥归位")
    assert parsed == [{"sku_id": "mahua", "quantity": 2}, {"sku_id": "guoren", "quantity": 1}]
    assert parse_sort_requests_from_text("把南瓜仁酥放中盒") == [{"sku_id": "nangua", "quantity": 1}]

    assert is_estop_intent("急停") is True
    assert is_estop_intent("e-stop") is True
    assert is_estop_intent("解除急停") is False
    assert is_reset_estop_intent("解除急停") is True
    assert is_reset_estop_intent("reset estop") is True


def test_compact_prompt_compiler_and_single_purpose_tools() -> None:
    assert "赛博分拣工厂" in OPENING_GREETINGS["zh-CN"]
    assert "识别" in OPENING_GREETINGS["zh-CN"] and "分拣" in OPENING_GREETINGS["zh-CN"]
    # Natural-sentence ASR prompt (contains "分拣", never a 4+-comma keyword list)
    assert "分拣" in ASR_DOMAIN_PROMPTS["zh-CN"] and ASR_DOMAIN_PROMPTS["zh-CN"].count("、") < 4
    assert "sort" in ASR_DOMAIN_PROMPTS["en-US"].lower()
    assert is_asr_hallucination(ASR_DOMAIN_PROMPTS["zh-CN"]) is True
    assert is_asr_hallucination("帮我分拣一下") is False

    compiler = PromptCompiler()
    bundle = compiler.compile(
        target="openai_realtime",
        language_policy=LanguagePolicy(mode="zh-CN"),
        snapshot=WorldSnapshot(arm_in_rest_envelope=False, max_rest_delta_deg=34.2),
    )
    tool_names = [t["name"] for t in bundle.tools]
    assert tool_names == [
        "get_arm_pose_status",
        "inspect_sorting_station",
        "execute_vla_pick_and_place",
        "return_arm_to_rest",
        "set_avatar_expression",
    ]
    assert "赛博分拣工厂" in bundle.instructions
    assert "偏离 Rest 包络" in bundle.instructions
    assert "MAIN" in bundle.instructions and "无法看到" in bundle.instructions
    # Zero legacy 10s-slice / checkpoint_vlm / X1-X7 bureaucracy
    assert "checkpoint_vlm" not in bundle.instructions
    assert "X1_GOAL_DONE" not in bundle.instructions
    assert "slice_timeout" not in bundle.instructions
    assert len(bundle.instructions) < 1200

    vla_tool = next(t for t in bundle.tools if t["name"] == "execute_vla_pick_and_place")
    assert "max_duration_s" in vla_tool["parameters"]["properties"]
    assert "slice_timeout_s" not in vla_tool["parameters"]["properties"]

    gem_bundle = compiler.compile(
        target="gemini_live",
        language_policy=LanguagePolicy(mode="en-US"),
        snapshot=WorldSnapshot(),
    )
    assert all("additionalProperties" not in str(t) for t in gem_bundle.tools)

    vlm_prompt = compile_vlm_station_prompt(mode="verify", expected_sku="mahua", has_wrist_view=True)
    assert "YELLOW" in vlm_prompt and "RIGHT" in vlm_prompt
    assert "TOP" in vlm_prompt and "WRIST" in vlm_prompt
    assert "smartwatch" in vlm_prompt and "SO-101" in vlm_prompt

    est_snap = WorldSnapshot(
        inventory=StationInventorySnapshot(verification_state="estimated_open_loop", source="vlm")
    )
    b_zh = compiler.compile(target="chat_sse", language_policy=LanguagePolicy(mode="zh-CN"), snapshot=est_snap)
    assert "开环推算" in b_zh.instructions
    inspect_tool = next(t for t in b_zh.tools if t["function"]["name"] == "inspect_sorting_station")
    assert "TOP + WRIST" in inspect_tool["function"]["description"]
    assert "不含 MAIN" in inspect_tool["function"]["description"]


def test_hallucination_drift_and_cost_guard() -> None:
    assert is_asr_hallucination("小麻花、南瓜仁酥、夏威夷果仁酥、爱丽丝、机械臂") is True
    assert is_asr_hallucination("开始分拣") is False
    assert detect_language_drift("Hello there, I am sorting the snacks right now.", "zh-CN") is True
    assert detect_language_drift("好嘞，我马上让 SmolVLA 机械臂开工！", "zh-CN") is False

    guard = SessionCostGuard(warn_usd=1.0, max_usd=2.5)
    assert guard.add_cost(1.2)["warned"] is True
    assert guard.tripped is False
    assert guard.add_cost(1.4)["tripped"] is True
