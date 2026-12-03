"""Unit tests for alice-sorting-factory System-2 core-harness (profile-driven VLM ReAct + thin voice front-end)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory_harness import (
    ASR_DOMAIN_PROMPTS,
    CANONICAL_SORT_INSTRUCTIONS,
    DEFAULT_VLA_MAX_DURATION_S,
    OPENING_GREETINGS,
    PHYSICAL_AND_VISION_TOOL_NAMES,
    VOICE_BRIDGE_TOOL_NAMES,
    LanguagePolicy,
    PolicyCompareModelResult,
    PolicyCompareObservation,
    PolicyCompareRequest,
    PolicyCompareResponse,
    PolicySelectRequest,
    PolicySwitchRequest,
    PolicySwitchResponse,
    PromptCompiler,
    SessionCostGuard,
    StationInventorySnapshot,
    WorldSnapshot,
    __version__,
    assert_canonical_sort_instruction,
    build_vlm_station_json_schema,
    compile_vlm_station_prompt,
    detect_language_drift,
    is_asr_hallucination,
    is_estop_intent,
    is_reset_estop_intent,
    load_profile_canonical_tasks,
    load_station_profile,
    parse_sort_requests_from_text,
)


def test_version_and_canonical_english_instructions_locked() -> None:
    assert __version__ == "1.4.1"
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


def test_dragon_redline_realtime_never_gets_physical_or_vlm_tools() -> None:
    """Dragon-level regression guard (INC-20261130-ALICE-REALTIME-HIJACK-VLM-REACT)."""
    compiler = PromptCompiler()
    for target in ("openai_realtime", "gemini_live"):
        for lang in ("zh-CN", "en-US"):
            bundle = compiler.compile(
                target=target,  # type: ignore[arg-type]
                language_policy=LanguagePolicy(mode=lang),  # type: ignore[arg-type]
                snapshot=WorldSnapshot(arm_in_rest_envelope=False, max_rest_delta_deg=34.2),
            )
            names = [t["name"] for t in bundle.tools]
            assert names == [*VOICE_BRIDGE_TOOL_NAMES, "set_avatar_expression"]
            for forbidden in PHYSICAL_AND_VISION_TOOL_NAMES:
                assert forbidden not in names, f"DRAGON VIOLATION: {target} exposed {forbidden}"
            assert "dispatch_station_task" in bundle.instructions
            if target == "gemini_live":
                assert all("additionalProperties" not in str(t) for t in bundle.tools)


def test_vlm_react_prompt_compiler_and_single_purpose_tools() -> None:
    assert "赛博分拣工厂" in OPENING_GREETINGS["zh-CN"]
    assert "识别" in OPENING_GREETINGS["zh-CN"] and "分拣" in OPENING_GREETINGS["zh-CN"]
    assert "分拣" in ASR_DOMAIN_PROMPTS["zh-CN"] and ASR_DOMAIN_PROMPTS["zh-CN"].count("、") < 4
    assert "sort" in ASR_DOMAIN_PROMPTS["en-US"].lower()
    assert is_asr_hallucination(ASR_DOMAIN_PROMPTS["zh-CN"]) is True
    assert is_asr_hallucination("帮我分拣一下") is False

    compiler = PromptCompiler()
    est_snap = WorldSnapshot(
        inventory=StationInventorySnapshot(verification_state="estimated_open_loop", source="vlm"),
        arm_in_rest_envelope=False,
        max_rest_delta_deg=34.2,
    )
    b_zh = compiler.compile(target="chat_sse", language_policy=LanguagePolicy(mode="zh-CN"), snapshot=est_snap)
    tool_names = [t["function"]["name"] for t in b_zh.tools]
    assert tool_names == [*PHYSICAL_AND_VISION_TOOL_NAMES, "set_avatar_expression"]
    assert "赛博分拣工厂" in b_zh.instructions
    assert "偏离 Rest 包络" in b_zh.instructions
    assert "MAIN" in b_zh.instructions and "无法看到" in b_zh.instructions
    assert "开环推算" in b_zh.instructions
    assert "checkpoint_vlm" not in b_zh.instructions
    assert "X1_GOAL_DONE" not in b_zh.instructions
    assert "slice_timeout" not in b_zh.instructions

    vla_tool = next(t for t in b_zh.tools if t["function"]["name"] == "execute_vla_pick_and_place")
    assert "max_duration_s" in vla_tool["function"]["parameters"]["properties"]
    assert "slice_timeout_s" not in vla_tool["function"]["parameters"]["properties"]
    inspect_tool = next(t for t in b_zh.tools if t["function"]["name"] == "inspect_sorting_station")
    assert "TOP + WRIST" in inspect_tool["function"]["description"]
    assert "不含 MAIN" in inspect_tool["function"]["description"]

    vlm_prompt = compile_vlm_station_prompt(mode="verify", expected_sku="mahua", has_wrist_view=True)
    assert "YELLOW" in vlm_prompt and "RIGHT" in vlm_prompt
    assert "TOP" in vlm_prompt and "WRIST" in vlm_prompt
    assert "smartwatch" in vlm_prompt and "SO-101" in vlm_prompt


def test_dynamic_custom_station_profile_eliminates_hardcoding(tmp_path: Path) -> None:
    custom = {
        "schema_version": "2.0.0",
        "profile_id": "lab-parts-en2",
        "protocol_id": "parts-sort-v1",
        "bins": {
            "alpha": {"slot_code": "SLOT-A", "label_zh": "A 料槽", "label_en": "Slot A", "short_zh": "A槽", "short_en": "ALPHA"},
            "beta": {"slot_code": "SLOT-B", "label_zh": "B 料槽", "label_en": "Slot B", "short_zh": "B槽", "short_en": "BETA"},
        },
        "canonical_tasks": {
            "bolt_m4": {
                "bin": "alpha",
                "short_name_zh": "M4 螺栓",
                "short_name_en": "M4 Bolt",
                "vlm_visual_cue": "bolt_m4: silver M4 hex bolt on the green mat",
                "instruction": "Put the silver M4 bolt into slot A.",
            },
            "nut_m4": {
                "bin": "beta",
                "short_name_zh": "M4 螺母",
                "short_name_en": "M4 Nut",
                "vlm_visual_cue": "nut_m4: brass M4 hex nut on the green mat",
                "instruction": "Put the brass M4 nut into slot B.",
            },
        },
    }
    p = tmp_path / "lab-parts-en2.json"
    p.write_text(json.dumps(custom, ensure_ascii=False), encoding="utf-8")

    profile = load_station_profile(p)
    assert profile.sku_ids == ("bolt_m4", "nut_m4")
    assert profile.bin_ids == ("alpha", "beta")
    schema = build_vlm_station_json_schema(profile)
    assert set(schema["required"]) == {"bolt_m4", "nut_m4", "bin_alpha", "bin_beta", "unknown_objects", "confidence", "notes"}
    prompt = compile_vlm_station_prompt(profile=profile)
    assert "bolt_m4" in prompt and "bin_alpha" in prompt and "guoren" not in prompt

    bundle = PromptCompiler(profile=profile).compile(
        target="chat_sse",
        language_policy=LanguagePolicy(mode="en-US"),
    )
    pick_tool = next(t for t in bundle.tools if t["function"]["name"] == "execute_vla_pick_and_place")
    assert pick_tool["function"]["parameters"]["properties"]["sku_id"]["enum"] == ["bolt_m4", "nut_m4"]
    assert "M4 Bolt" in bundle.instructions and "Macadamia" not in bundle.instructions


def test_hallucination_drift_and_cost_guard() -> None:
    assert is_asr_hallucination("小麻花、南瓜仁酥、夏威夷果仁酥、爱丽丝、机械臂") is True
    assert is_asr_hallucination("开始分拣") is False
    assert detect_language_drift("Hello there, I am sorting the snacks right now.", "zh-CN") is True
    assert detect_language_drift("好嘞，我马上让 SmolVLA 机械臂开工！", "zh-CN") is False

    guard = SessionCostGuard(warn_usd=1.0, max_usd=2.5)
    assert guard.add_cost(1.2)["warned"] is True
    assert guard.tripped is False
    assert guard.add_cost(1.4)["tripped"] is True


def test_v2_multi_policy_and_compare_pydantic_contracts() -> None:
    sel = PolicySelectRequest(policy_id="pi05-sort-en3-96ep-v2", n_action_steps=30)
    assert sel.policy_id == "pi05-sort-en3-96ep-v2"

    sw = PolicySwitchRequest(policy_id="groot-sort-en3-96ep-v2")
    assert sw.n_action_steps is None

    sw_resp = PolicySwitchResponse(
        ok=True,
        mode="hot_switched",
        policy_id="groot-sort-en3-96ep-v2",
        policy_family="groot",
        chunk_size=40,
        n_action_steps=30,
        torque_held=True,
        worker_state="ready_holding",
    )
    assert sw_resp.chunk_size == 40 and sw_resp.torque_held is True

    req = PolicyCompareRequest()
    assert req.policy_ids == [
        "smolvla-sort-en3-96ep-v2",
        "pi05-sort-en3-96ep-v2",
        "groot-sort-en3-96ep-v2",
    ]
    assert req.include_language_probe is True

    resp = PolicyCompareResponse(
        ok=True,
        compare_id="cmp-unit-01",
        created_at_iso="2026-12-03T13:00:00+00:00",
        source="inline",
        task="Put the brown macadamia snack into the left box.",
        observation=PolicyCompareObservation(
            source="inline",
            task="Put the brown macadamia snack into the left box.",
            state_deg=[0.9, -103.5, 93.9, 74.1, 14.3, 1.0],
        ),
        results=[
            PolicyCompareModelResult(
                policy_id="groot-sort-en3-96ep-v2",
                policy_family="groot",
                ok=True,
                chunk_horizon=40,
                t0=[1.0, -90.0, 80.0, 60.0, 12.0, 2.0],
            )
        ],
    )
    assert resp.results[0].chunk_horizon == 40
    assert resp.sequential_16gb_mode is True
