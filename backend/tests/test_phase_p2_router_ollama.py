"""Phase P2 Exit Gate tests: System2ProviderRouter, VramGovernor, Ollama native multimodal, and 0.5-1.0 Hz rate gate."""
from __future__ import annotations

from app.infra.settings import (
    AppRuntimeSettings,
    apply_config_yaml_to_settings,
    effective_ollama_num_gpu,
)
from app.providers.llm.openai_compat import _messages_to_ollama_native, _messages_to_responses_input
from app.providers.system2_router import System2ProviderRouter, VramGovernor
from app.providers.vision.adaptive_supervisor import AdaptiveVisualRateController


def test_p2_settings_unlocks_system2_ollama_and_stays_v141_compatible() -> None:
    base = AppRuntimeSettings()
    assert base.ollama.vlm_model == "qwen3-vl:4b-instruct"
    assert base.ollama.num_gpu == "auto"
    assert base.system2.profile == "local_first_hybrid"
    assert base.system2.cloud_fast_model == "gpt-5.4-mini"

    # Legacy v1.4.1 config.yaml without system2/ollama sections loads cleanly
    legacy_yaml = """
startup:
  auto_enter_on_pass: false
ai:
  provider: "openai"
  model: "gpt-6.2-astra"
  reasoning_effort: "low"
vlm:
  provider: "openai"
  model: "gpt-6.2-astra"
"""
    s_legacy = apply_config_yaml_to_settings(legacy_yaml, base)
    assert s_legacy.vlm.openai_model == "gpt-6.2-astra"
    assert s_legacy.system2.profile == "local_first_hybrid"

    # New v2.0.0 config.yaml with ollama & system2 sections
    v2_yaml = """
ollama:
  base_url: "http://127.0.0.1:11434"
  vlm_model: "qwen3-vl:4b"
  num_gpu: "auto"
  keep_alive: "30m"
system2:
  profile: "cloud_api_edge"
  cloud_fast_provider: "openai"
  cloud_fast_model: "gpt-5.4-mini"
  vlm_supervise_active_hz: 1.0
  vlm_supervise_watch_hz: 0.5
"""
    s_v2 = apply_config_yaml_to_settings(v2_yaml, base)
    assert s_v2.ollama.num_gpu == "auto"
    assert s_v2.system2.profile == "cloud_api_edge"
    assert s_v2.system2.vlm_supervise_active_hz == 1.0

    # effective_ollama_num_gpu auto-clamps to CPU when pi05/groot guardrail active, allows -1 on smolvla
    s_v2.robot.policy_family = "smolvla"
    assert effective_ollama_num_gpu(s_v2) == (-1, False)
    s_v2.robot.policy_family = "pi05"
    assert effective_ollama_num_gpu(s_v2) == (0, True)


def test_p2_ollama_and_responses_multimodal_conversion() -> None:
    msgs = [
        {"role": "system", "content": "You are Alice."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Sort the snack"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD", "detail": "high"}},
            ],
        },
    ]
    ol = _messages_to_ollama_native(msgs)
    assert ol[1]["content"] == "Sort the snack"
    assert ol[1]["images"] == ["QUJD"]

    inst, items = _messages_to_responses_input(msgs)
    assert inst == "You are Alice."
    assert items[0]["role"] == "user"
    assert items[0]["content"][0] == {"type": "input_text", "text": "Sort the snack"}
    assert items[0]["content"][1]["type"] == "input_image"
    assert items[0]["content"][1]["image_url"] == "data:image/jpeg;base64,QUJD"


def test_p2_router_profiles_vram_governor_circuit_breaker_and_blind_model_guard() -> None:
    # 1. Local fits cleanly with SmolVLA V2 when 10.2 GB free
    gov_ok = VramGovernor(vram_probe=lambda: (10.2, 16.0))
    router = System2ProviderRouter(vram_governor=gov_ok, key_ready_checker=lambda p: True)
    s = AppRuntimeSettings()
    s.robot.policy_family = "smolvla"
    r1 = router.resolve_route("fast_react", s)
    assert r1.provider == "ollama" and r1.model == "qwen3-vl:4b-instruct" and r1.degraded is False

    # 2. Switch to Pi0.5 (8.0 GB) -> insufficient VRAM -> auto-failover to Cloud Fast API (gpt-5.4-mini)!
    s.robot.policy_family = "pi05"
    r2 = router.resolve_route("fast_react", s)
    assert r2.provider == "openai" and r2.model == "gpt-5.4-mini" and r2.degraded is True
    assert "insufficient_vram" in r2.degradation_reason

    # 3. Cloud API Edge profile (0 VRAM) + blind model guard (deepseek-v4-pro auto-replaced with deepseek-flash!)
    s.system2.profile = "cloud_api_edge"
    s.system2.cloud_fast_provider = "deepseek"
    s.system2.cloud_fast_model = "deepseek-v4-pro"
    r3 = router.resolve_route("fast_react", s, require_vision=True)
    assert r3.provider == "deepseek" and r3.model == "deepseek-flash"
    assert "replaced_blind_model" in r3.degradation_reason

    # 4. Circuit breaker opens after 3 failures and fails over cleanly, then recovers after cooldown
    s.system2.cloud_fast_provider = "openai"
    s.system2.cloud_fast_model = "gpt-5.4-mini"
    for _ in range(3):
        router.record_failure("openai", "gpt-5.4-mini", "timeout", now_mono=100.0)
    r4 = router.resolve_route("fast_react", s, now_mono=105.0)
    assert r4.provider == "deepseek" and r4.model == "deepseek-flash" and r4.degraded is True
    # After 35s cooldown, half_open allows openai again
    r5 = router.resolve_route("fast_react", s, now_mono=140.0)
    assert r5.provider == "openai" and r5.model == "gpt-5.4-mini"

    # 5. Remote LAN VLM profile
    s.system2.profile = "remote_lan_vlm"
    s.system2.lan_vlm_base_url = "http://192.168.1.50:11434"
    r6 = router.resolve_route("fast_supervisor", s)
    assert r6.tier == "remote_lan_vlm" and r6.base_url == "http://192.168.1.50:11434"


def test_p2_adaptive_0_5_to_1_hz_rate_controller() -> None:
    gate = AdaptiveVisualRateController(active_hz=1.0, watch_hz=0.5)
    # Quiet mode -> strictly 0 Hz (zero GPU / API waste)
    ok_q, hz_q = gate.should_sample("quiet", now_mono=10.0)
    assert ok_q is False and hz_q == 0.0

    # Active motion -> 1.0 Hz (1.0s spacing)
    ok1, hz1 = gate.should_sample("active_motion", now_mono=10.0)
    assert ok1 is True and hz1 == 1.0
    gate.record_tick(provider="ollama", model="qwen3-vl:4b", tier="local_vlm", latency_ms=340.0, now_mono=10.0)
    assert gate.should_sample("active_motion", now_mono=10.5)[0] is False
    assert gate.should_sample("active_motion", now_mono=11.05)[0] is True
    gate.record_tick(provider="ollama", model="qwen3-vl:4b", tier="local_vlm", latency_ms=360.0, now_mono=11.05)

    # Watching mode -> 0.5 Hz (2.0s spacing)
    assert gate.should_sample("watching", now_mono=12.5)[0] is False
    assert gate.should_sample("watching", now_mono=13.1)[0] is True

    stats = gate.per_model_stats()
    assert "ollama:qwen3-vl:4b:local_vlm" in stats
    assert 0.8 <= stats["ollama:qwen3-vl:4b:local_vlm"]["effective_hz"] <= 1.1
