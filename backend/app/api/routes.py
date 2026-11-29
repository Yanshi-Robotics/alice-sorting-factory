"""Runtime settings, API key management, health, and voice/chat/proactive/WS routes for alice-sorting-factory."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import time
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from factory_harness import DEFAULT_SKU_REGISTRY, OPENING_GREETINGS, is_asr_hallucination
from app.core.conversation_hub import (
    MAX_REACT_ROUNDS,
    UnifiedConversationHub,
    split_sentences_for_tts,
)
from app.core.debug_tracer import DebugTraceLedger, sanitize_for_debug_trace
from app.core.harness_runtime import FactoryHarnessRuntime, ProactiveHostEngine
from app.core.tool_executor import ToolExecutionContext, ToolExecutor
from app.infra.health import collect_health_status
from app.infra.secrets import (
    DOT_KEY_PRIMARY_FILES,
    check_all_keys_readiness,
    check_key_readiness,
    delete_local_api_key,
    load_key_in_memory,
    record_working_proxy,
    resolve_proxy_candidates,
    save_local_api_keys,
)
from app.providers.llm.openai_compat import normalize_openai_reasoning_effort
from app.infra.settings import (
    GEMINI_LIVE_MODEL_CATALOG,
    GEMINI_VOICE_CATALOG,
    KOKORO_ID_TO_NAME,
    KOKORO_MANDARIN_FEMALE_RANGE,
    KOKORO_V1_1_CURATED_VOICES,
    LOCAL_TTS_ENGINE_CATALOG,
    OPENAI_TTS_VOICE_CATALOG,
    REALTIME_MODEL_CATALOG,
    REALTIME_VOICE_CATALOG,
    SettingsStore,
    active_ai_provider_and_model,
    list_manifest_policies,
)
from app.providers.speech.gemini_live import run_gemini_live_relay_websocket
from app.providers.speech.local_sherpa import LocalSpeechEngine, synthesize_active_voice_wav
from app.providers.speech.openai_realtime import (
    ClientSecretRequest,
    mint_realtime_client_secret,
    run_realtime_relay_websocket,
)
from app.robotics.supervisor import VlaSupervisorManager

router = APIRouter(tags=["settings", "voice", "chat", "ws"])


class SaveApiKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: str = Field(pattern="^(openai|gemini|deepseek)$")
    api_key: str = Field(min_length=4, max_length=512)


class LlmProbeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: str | None = Field(default=None, pattern="^(openai|deepseek|gemini|ollama)$")
    model: str | None = Field(default=None, max_length=120)
    reasoning_effort: str | None = Field(default=None, pattern="^(none|low|medium|high|xhigh)$")


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    speak: bool | None = None


class ToolExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = "default"
    call_id: str | None = None
    name: str
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class ChatCancelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = "default"
    reason: str = "operator_stop"


class ProactiveTriggerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = "default"
    trigger: str = "greeting"
    idle_count: int = 0
    speak: bool = True
    context: dict[str, Any] | None = None


class MirrorEventRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str = Field(pattern="^(user|assistant)$")
    text: str = Field(min_length=1, max_length=4000)
    source: str = "realtime"


@router.get("/api/health")
async def get_health(request: Request) -> dict[str, Any]:
    store: SettingsStore = request.app.state.settings_store
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    settings = store.get()
    base = await collect_health_status(
        settings,
        models_dir=request.app.state.models_dir,
        client_factory=getattr(request.app.state, "http_client_factory", httpx.AsyncClient),
    )
    return {
        **base,
        "app": "alice-sorting-factory",
        "version": "1.3.0",
        "worker_state": mgr.worker_state,
        "config_status": store.get_config_status(),
        "policies": list_manifest_policies(),
        "opening_greetings": OPENING_GREETINGS,
    }


@router.get("/api/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    store: SettingsStore = request.app.state.settings_store
    return {"ok": True, "settings": store.get().model_dump(mode="json")}


@router.put("/api/settings")
@router.patch("/api/settings")
async def put_settings(patch: dict[str, Any], request: Request) -> dict[str, Any]:
    store: SettingsStore = request.app.state.settings_store
    prev_settings = store.get()
    prev_source = prev_settings.cameras.tabletop_source
    try:
        updated = store.update(patch)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if prev_source == "camera" and updated.cameras.tabletop_source == "simulation":
        hub = getattr(request.app.state, "camera_hub", None)
        if hub is not None:
            await asyncio.to_thread(hub.close_all_channels, "switched_to_simulation")
    return {"ok": True, "settings": updated.model_dump(mode="json")}


@router.post("/api/keys")
async def post_save_key(payload: SaveApiKeyRequest) -> dict[str, Any]:
    try:
        keys = save_local_api_keys({payload.provider: payload.api_key})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "keys": keys}


@router.delete("/api/keys/{provider}")
async def delete_key(provider: str) -> dict[str, Any]:
    try:
        keys = delete_local_api_key(provider)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "keys": keys}


@router.get("/api/keys")
async def get_keys_status() -> dict[str, Any]:
    return {"ok": True, "keys": check_all_keys_readiness()}


@router.post("/api/llm/probe")
async def post_llm_probe(request: Request, payload: LlmProbeRequest | None = None) -> dict[str, Any]:
    """Run a live minimal 1-token connectivity & parameter probe against the selected AI model.

    Used by the Debug Dashboard startup connectivity gate to guarantee a working AI is
    reachable (and warm the per-provider proxy cache) before entering the console.
    """
    settings = request.app.state.settings_store.get()
    client_factory = getattr(request.app.state, "http_client_factory", httpx.AsyncClient)

    if payload and payload.provider:
        provider = payload.provider
    elif settings.voice_tier == "cloud_realtime":
        provider = "openai"
    elif settings.voice_tier == "hybrid_balanced":
        provider = "deepseek"
    elif settings.voice_tier == "gemini_live":
        provider = "gemini"
    else:
        provider = "ollama"

    if payload and payload.model:
        model = payload.model.strip()
    elif provider == "openai":
        model = settings.openai_chat_model
    elif provider == "deepseek":
        model = settings.hybrid_llm_model
    elif provider == "gemini":
        model = settings.gemini_chat_model
    else:
        model = settings.ollama.chat_model

    t0 = time.monotonic()

    if provider == "ollama":
        url = f"{settings.ollama.base_url.rstrip('/')}/api/chat"
        try:
            async with client_factory(timeout=httpx.Timeout(connect=3.0, read=12.0, write=5.0, pool=5.0)) as client:
                resp = await client.post(
                    url,
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": "Reply with OK."}],
                        "stream": False,
                        "think": False,
                        "options": {"num_predict": 8},
                    },
                )
            ms = round((time.monotonic() - t0) * 1000.0, 1)
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "provider": "ollama",
                    "model": model,
                    "api_mode": "ollama_native",
                    "latency_ms": ms,
                    "error": sanitize_for_debug_trace(f"Ollama HTTP {resp.status_code}: {resp.text[:220]}"),
                }
            body = resp.json()
            reply = str((body.get("message") or {}).get("content") or "").strip()[:60]
            return {
                "ok": True,
                "provider": "ollama",
                "model": model,
                "api_mode": "ollama_native",
                "reasoning_effort": "off",
                "proxy_used": "local",
                "latency_ms": ms,
                "reply_preview": reply or "OK",
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": "ollama",
                "model": model,
                "api_mode": "ollama_native",
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "error": sanitize_for_debug_trace(f"本机 Ollama 未启动或不可达：{exc}"),
            }

    try:
        api_key = load_key_in_memory(provider)
    except Exception as exc:
        return {
            "ok": False,
            "provider": provider,
            "model": model,
            "api_mode": "cloud",
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "error": sanitize_for_debug_trace(str(exc)),
        }

    headers = {"Authorization": f"Bearer {api_key}"}
    is_oai_reasoning = provider == "openai" and model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
    raw_effort = (payload.reasoning_effort if payload and payload.reasoning_effort else settings.openai_reasoning_effort) or "low"
    eff = normalize_openai_reasoning_effort(model, raw_effort) if is_oai_reasoning else "default"

    if is_oai_reasoning:
        url = "https://api.openai.com/v1/responses"
        api_mode = "responses"
        req_body: dict[str, Any] = {
            "model": model,
            "input": [{"role": "user", "content": "Reply with OK."}],
            "reasoning": {"effort": eff},
            "max_output_tokens": 16,
        }
    elif provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        api_mode = "chat_completions"
        req_body = {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 16,
        }
    elif provider == "deepseek":
        url = "https://api.deepseek.com/chat/completions"
        api_mode = "chat_completions"
        req_body = {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 16,
        }
    else:
        url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        api_mode = "chat_completions"
        req_body = {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 16,
        }

    last_err = "未知连接错误"
    for proxy in resolve_proxy_candidates(settings.proxy_mode, settings.socks5_proxy_url, provider=provider):
        try:
            async with client_factory(
                proxy=proxy, timeout=httpx.Timeout(connect=5.0, read=18.0, write=8.0, pool=5.0)
            ) as client:
                resp = await client.post(url, headers=headers, json=req_body)
            ms = round((time.monotonic() - t0) * 1000.0, 1)
            record_working_proxy(provider, proxy)
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "provider": provider,
                    "model": model,
                    "api_mode": api_mode,
                    "reasoning_effort": eff,
                    "proxy_used": proxy or "direct",
                    "latency_ms": ms,
                    "error": sanitize_for_debug_trace(f"{provider} HTTP {resp.status_code}: {resp.text[:260]}"),
                }
            body = resp.json()
            reply = ""
            if api_mode == "responses":
                for item in body.get("output") or []:
                    for part in (item.get("content") or []) if isinstance(item.get("content"), list) else []:
                        if isinstance(part, dict) and part.get("text"):
                            reply += str(part["text"])
            else:
                choices = body.get("choices") or []
                if choices:
                    reply = str(((choices[0] or {}).get("message") or {}).get("content") or "")
            return {
                "ok": True,
                "provider": provider,
                "model": model,
                "api_mode": api_mode,
                "reasoning_effort": eff,
                "proxy_used": proxy or "direct",
                "latency_ms": ms,
                "reply_preview": reply.strip()[:60] or "OK",
                "error": None,
            }
        except Exception as exc:
            last_err = str(exc)

    return {
        "ok": False,
        "provider": provider,
        "model": model,
        "api_mode": api_mode,
        "reasoning_effort": eff,
        "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
        "error": sanitize_for_debug_trace(f"{provider} 无法连通（请检查网络/代理或修改 config/config.yaml 中的 ai 配置）：{last_err}"),
    }


@router.post("/api/config/reload")
async def post_config_reload(request: Request) -> dict[str, Any]:
    """Reload `config/config.yaml` from disk without restarting the server."""
    store: SettingsStore = request.app.state.settings_store
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    settings, cfg_status = store.reload_from_config()
    pf = mgr.preflight()
    return {
        "ok": bool(cfg_status["valid"]),
        "config_status": cfg_status,
        "settings": settings.model_dump(mode="json"),
        "preflight": pf,
    }


@router.post("/api/config/check")
async def post_config_check(request: Request) -> dict[str, Any]:
    """Unified `PASS` / `SHALL_NOT_PASS` Startup Gate check driven solely by `config/config.yaml` & `.api.key/`."""
    store: SettingsStore = request.app.state.settings_store
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    settings, cfg_status = store.reload_from_config()
    cfg_file = cfg_status["config_file"]
    provider, model = active_ai_provider_and_model(settings)

    all_items: list[dict[str, Any]] = [
        {
            "key": "config_yaml_valid",
            "label_zh": f"参数配置文件语法校验 ({cfg_file})",
            "config_field": cfg_file,
            "current_value": "合法" if cfg_status["valid"] else (cfg_status["error"] or "文件异常"),
            "fix_hint_zh": cfg_status["error"] or f"请对照 config/config.example.yaml 检查 {cfg_file} 语法与字段名。",
            "ok": bool(cfg_status["valid"]),
            "required": True,
        }
    ]

    if provider == "ollama":
        key_ok = True
        key_src = "ollama_local_no_key"
        key_file_hint = "ai.ollama_base_url"
    else:
        k_info = check_key_readiness(provider)
        key_ok = bool(k_info.get("ready"))
        key_src = str(k_info.get("source") or "missing")
        key_file_hint = f".api.key/{DOT_KEY_PRIMARY_FILES.get(provider, provider + '.key')}"

    all_items.append(
        {
            "key": "ai_api_key_ready",
            "label_zh": f"AI 密钥就绪 ({provider})",
            "config_field": key_file_hint,
            "current_value": f"已加载 ({key_src})" if key_ok else "未配置",
            "fix_hint_zh": (
                f"请在项目根 {key_file_hint} 中填入密钥，或点击下方「录入 API Key」直接写入系统环境。"
            ),
            "ok": key_ok,
            "required": True,
        }
    )

    if cfg_status["valid"] and key_ok:
        probe_res = await post_llm_probe(request, LlmProbeRequest(provider=provider, model=model))
    else:
        probe_res = {
            "ok": False,
            "provider": provider,
            "model": model,
            "reasoning_effort": settings.openai_reasoning_effort,
            "latency_ms": 0.0,
            "error": "前置配置文件或 API Key 未通过，已跳过联网探活。",
        }

    all_items.append(
        {
            "key": "ai_model_reachable",
            "label_zh": f"System 2 大脑连通性 ({provider} · {model})",
            "config_field": "ai.provider / ai.model",
            "current_value": (
                f"连通 ({probe_res.get('latency_ms', 0)} ms)"
                if probe_res.get("ok")
                else str(probe_res.get("error") or "连接失败")
            ),
            "fix_hint_zh": (
                f"{probe_res.get('error') or '模型不可达'} —— 请检查网络代理或在 {cfg_file} 中修改 ai.provider / ai.model。"
            ),
            "ok": bool(probe_res.get("ok")),
            "required": True,
        }
    )

    pf = mgr.preflight()
    for hw_item in pf.get("checks_zh", []):
        all_items.append(dict(hw_item))

    required_items = [it for it in all_items if it.get("required", True)]
    failed_items = [it for it in required_items if not it.get("ok")]
    passed_count = sum(1 for it in required_items if it.get("ok"))
    total_required = len(required_items)
    verdict = "PASS" if len(failed_items) == 0 else "SHALL_NOT_PASS"

    hw_by_key = {it["key"]: it for it in pf.get("checks_zh", [])}
    return {
        "ok": verdict == "PASS",
        "verdict": verdict,
        "passed_count": passed_count,
        "total_count": total_required,
        "failed_items": failed_items,
        "all_items": all_items,
        "config_status": cfg_status,
        "ai_probe": probe_res,
        "preflight": pf,
        "worker_state": mgr.worker_state,
        "active_summary": {
            "config_file": cfg_file,
            "auto_enter_on_pass": bool(settings.startup.auto_enter_on_pass),
            "ai_provider": provider,
            "ai_model": model,
            "reasoning_effort": str(probe_res.get("reasoning_effort") or settings.openai_reasoning_effort),
            "ai_latency_ms": probe_res.get("latency_ms"),
            "policy_id": settings.robot.policy_id,
            "max_duration_s": float(settings.robot.rollout_duration_s),
            "stop_on_rest": bool(settings.robot.stop_on_rest),
            "slice_timeout_s": float(settings.robot.rollout_duration_s),
            "follower_port": hw_by_key.get("serial_port_ready", {}).get("current_value", ""),
            "top_camera": hw_by_key.get("top_camera_ready", {}).get("current_value", ""),
            "wrist_camera": hw_by_key.get("wrist_camera_ready", {}).get("current_value", ""),
            "main_camera": hw_by_key.get("main_camera_ready", {}).get("current_value", ""),
        },
    }


@router.get("/api/voices")
async def get_voices(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings_store.get()
    return {
        "ok": True,
        "active": {
            "interaction_mode": settings.interaction_mode,
            "voice_tier": settings.voice_tier,
            "realtime_model": settings.realtime_model,
            "realtime_voice": settings.realtime_voice,
            "gemini_live_model": settings.gemini_live_model,
            "gemini_voice": settings.gemini_voice,
            "local_tts_engine": settings.local_tts_engine,
            "kokoro_speaker_id": settings.kokoro_speaker_id,
            "kokoro_speaker_name": KOKORO_ID_TO_NAME.get(settings.kokoro_speaker_id, f"sid_{settings.kokoro_speaker_id}"),
        },
        "realtime_models": [dict(m) for m in REALTIME_MODEL_CATALOG],
        "realtime_voices": [dict(v) for v in REALTIME_VOICE_CATALOG],
        "gemini_models": [dict(m) for m in GEMINI_LIVE_MODEL_CATALOG],
        "gemini_voices": [dict(v) for v in GEMINI_VOICE_CATALOG],
        "openai_tts_voices": [dict(v) for v in OPENAI_TTS_VOICE_CATALOG],
        "kokoro_voices": [dict(v) for v in KOKORO_V1_1_CURATED_VOICES],
        "kokoro_range": dict(KOKORO_MANDARIN_FEMALE_RANGE),
        "local_engines": [dict(e) for e in LOCAL_TTS_ENGINE_CATALOG],
    }


@router.post("/api/realtime/client-secret")
async def post_realtime_client_secret(
    request: Request, payload: ClientSecretRequest | None = None
) -> dict[str, Any]:
    store: SettingsStore = request.app.state.settings_store
    settings = store.get()
    harness: FactoryHarnessRuntime = request.app.state.harness
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    bundle = harness.compile_prompt(store, mgr, target="openai_realtime")
    return await mint_realtime_client_secret(
        settings,
        model_override=payload.model_override if payload else None,
        voice_override=payload.voice_override if payload else None,
        expires_after_s=payload.expires_after_s if payload else 600,
        inventory=mgr.inventory,
        instructions_override=bundle.instructions,
        tools=bundle.tools,
        asr_prompt_override=bundle.asr_prompt,
        client_factory=getattr(request.app.state, "http_client_factory", httpx.AsyncClient),
    )


@router.post("/api/chat")
async def post_chat(request: Request, payload: ChatRequest) -> dict[str, Any]:
    hub: UnifiedConversationHub = request.app.state.conversation_hub
    settings = request.app.state.settings_store.get()
    speech_engine: LocalSpeechEngine = request.app.state.speech_engine
    eff_speak = False if settings.interaction_mode == "text" else (settings.speak_on_text if payload.speak is None else bool(payload.speak))

    async def _synth(reply: str, cfg: Any):
        if cfg.interaction_mode == "text" or not split_sentences_for_tts(reply):
            return None, None, None, None
        try:
            tts_res, _, _ = await synthesize_active_voice_wav(reply, cfg, speech_engine)
            return base64.b64encode(tts_res["wav_bytes"]).decode("ascii"), str(tts_res["engine"]), int(tts_res["sample_rate"]), None
        except Exception as exc:
            return None, None, None, str(exc)

    return await hub.run_turn(payload.session_id or "default", payload.text, speak=eff_speak, speech_synthesizer=_synth)


@router.post("/api/chat/stream")
async def post_chat_stream(request: Request, payload: ChatRequest) -> StreamingResponse:
    hub: UnifiedConversationHub = request.app.state.conversation_hub
    sid = payload.session_id or "default"

    async def _gen():
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        cancel_ev = asyncio.Event()

        async def _worker():
            try:
                res = await hub.stream_turn(
                    sid,
                    payload.text,
                    cancel_event=cancel_ev,
                    on_meta=lambda m: q.put({"type": "meta", **m}),
                    on_reasoning_delta=lambda d: q.put({"type": "reasoning_delta", "delta": d}),
                    on_harness_step=lambda s: q.put({"type": "harness_step", "step_data": s}),
                    on_text_delta=lambda d: q.put({"type": "text_delta", "delta": d}),
                    on_expression=lambda e: q.put({"type": "expression", **e}),
                    on_tool_call=lambda tc: q.put({"type": "tool_call", **tc}),
                    on_tool_event=lambda t: q.put({"type": "tool_result", **t}),
                    allow_offline_fallback=True,
                )
                await q.put({"type": "done", **res})
            except Exception as exc:
                await q.put({"type": "error", "error": sanitize_for_debug_trace(str(exc))})
            finally:
                await q.put(None)

        task = asyncio.create_task(_worker())
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        finally:
            cancel_ev.set()
            if not task.done():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/api/conversation/{session_id}")
async def get_conversation(session_id: str, request: Request) -> dict[str, Any]:
    return request.app.state.conversation_hub.get_session_summary(session_id)


@router.get("/api/harness/inspect")
async def get_harness_inspect(request: Request) -> dict[str, Any]:
    """Return live compiled System Prompt, Tool Schemas, WorldSnapshot, VLA contracts, and API pipeline."""
    store: SettingsStore = request.app.state.settings_store
    harness: FactoryHarnessRuntime = request.app.state.harness
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    executor: ToolExecutor = request.app.state.tool_executor
    settings = store.get()
    snap = harness.build_snapshot(store, mgr)
    bundle = harness.compile_prompt(store, mgr, target="chat_sse")
    keys = check_all_keys_readiness()

    tools_detail: list[dict[str, Any]] = []
    for spec in executor.list_specs():
        tools_detail.append(
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
                "mutating": spec.mutating,
                "requires_estop_clear": spec.requires_estop_clear,
                "silent": spec.silent,
            }
        )

    canonical_tasks = [
        {
            "sku_id": sku_id,
            "name_zh": entry.short_name_zh,
            "bin": entry.target_bin,
            "bin_label_zh": entry.bin_label_zh,
            "canonical_instruction": entry.vla_canonical_instruction,
        }
        for sku_id, entry in DEFAULT_SKU_REGISTRY.items()
    ]

    active_api = (
        {
            "provider": "openai",
            "model": settings.openai_chat_model,
            "api_mode": "responses" if settings.openai_chat_model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")) else "chat_completions",
            "endpoint": "https://api.openai.com/v1/responses" if settings.openai_chat_model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")) else "https://api.openai.com/v1/chat/completions",
            "reasoning_effort": settings.openai_reasoning_effort,
            "cot_source": "OpenAI Responses reasoning.summary=detailed",
        }
        if settings.voice_tier == "cloud_realtime"
        else {
            "provider": "deepseek",
            "model": settings.hybrid_llm_model,
            "api_mode": "chat_completions",
            "endpoint": "https://api.deepseek.com/chat/completions",
            "reasoning_effort": "native",
            "cot_source": "DeepSeek delta.reasoning_content (full verbatim CoT)",
        }
        if settings.voice_tier == "hybrid_balanced"
        else {
            "provider": "gemini",
            "model": settings.gemini_chat_model,
            "api_mode": "chat_completions",
            "endpoint": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "reasoning_effort": "default",
            "cot_source": "Gemini OpenAI-compatible stream",
        }
        if settings.voice_tier == "gemini_live"
        else {
            "provider": "ollama",
            "model": settings.ollama.chat_model,
            "api_mode": "ollama_native",
            "endpoint": f"{settings.ollama.base_url.rstrip('/')}/api/chat",
            "reasoning_effort": "disabled" if settings.ollama.disable_thinking else "thinking",
            "cot_source": "Ollama message.thinking",
        }
    )

    return {
        "ok": True,
        "fingerprint": bundle.fingerprint,
        "target": bundle.target,
        "language": bundle.language,
        "system_prompt": bundle.instructions,
        "system_prompt_chars": len(bundle.instructions),
        "tools": tools_detail,
        "world_snapshot": {
            "robot_backend": snap.robot_backend,
            "worker_state": snap.worker_state,
            "task_protocol": snap.task_protocol,
            "estop_latched": snap.estop_latched,
            "arm_in_rest_envelope": snap.arm_in_rest_envelope,
            "max_rest_delta_deg": snap.max_rest_delta_deg,
            "arm_layer": snap.arm_layer,
            "active_queue_count": snap.active_queue_count,
            "inventory": snap.inventory.to_dict(),
        },
        "canonical_tasks": canonical_tasks,
        "safety_contracts": {
            "version": "1.3.0",
            "architecture": "Minimalist 3-Primitive Harness + Native LeRobot 0.6.1 Passthrough",
            "actor_model": "single_owner_thread (so101-control-actor · 4 states: IDLE / VLA_RUN / GO_REST / ESTOP_HOLD)",
            "vla_passthrough": "Native SOFollower.send_action (zero software slew clipping; hardware gripper torque protection via SOFollower.configure)",
            "react_engine": {
                "max_rounds": MAX_REACT_ROUNDS,
                "single_purpose_tools": 4,
            },
            "rest_pose_deg": [0.9, -103.5, 93.9, 74.1, 14.3, 1.0],
            "retract_waypoints": ["s1_release (optional)", "s2_lift (pan frozen, z>=98mm)", "s3_hover_rest (shoulder settle barrier)", "s3_park_rest"],
            "max_step_deg_per_tick": 1.2,
            "control_hz": settings.robot.fps,
            "max_duration_s": float(settings.robot.rollout_duration_s),
            "stop_on_rest": bool(settings.robot.stop_on_rest),
            "estop_mode": "Async-signal-safe SIGUSR1 self-pipe + Goal_Position=Present_Position (<35 ms)",
            "hot_switch": "Bidirectional <35 ms preemption across VLA_RUN / GO_REST / IDLE / ESTOP_HOLD (0 ms torque drop)",
        },
        "active_api": active_api,
        "vlm_api": {
            "backend": settings.vlm.backend,
            "model": (
                settings.vlm.openai_model
                if settings.vlm.backend == "openai"
                else settings.vlm.deepseek_model
                if settings.vlm.backend == "deepseek"
                else settings.vlm.gemini_model
                if settings.vlm.backend == "gemini"
                else settings.ollama.vlm_model
            ),
            "camera_views": ["top", "wrist"],
            "excluded_views": ["main"],
        },
        "camera_visibility": {
            "ai_visible": ["top", "wrist"],
            "human_only": ["main"],
            "note": "AI (VLM + VLA) 仅可看到 TOP 俯视与 WRIST 腕部两路机器人视角；MAIN 第三视角仅用于人类观察，代码层严禁传入 AI。",
        },
        "key_security_policy": {
            "shared_with_phase2": True,
            "storage": "Memory-only load via process os.environ / gitignored .api.key/*.key (0600) / read-only ALICE_KEY_DIR",
            "plaintext_never_returned": True,
            "trace_auto_redaction": True,
            "keys": sanitize_for_debug_trace(keys),
        },
    }


@router.get("/api/harness/traces")
async def get_harness_traces(request: Request, limit: int = 100, kind: str = "all") -> dict[str, Any]:
    tracer: DebugTraceLedger = request.app.state.debug_tracer
    entries = tracer.list_entries(limit=limit, kind=kind)
    return {"ok": True, "count": len(entries), "entries": entries}


@router.delete("/api/harness/traces")
async def clear_harness_traces(request: Request) -> dict[str, Any]:
    tracer: DebugTraceLedger = request.app.state.debug_tracer
    cleared = tracer.clear()
    return {"ok": True, "cleared": cleared}


@router.post("/api/conversation/{session_id}/events")
async def post_mirror_event(session_id: str, payload: MirrorEventRequest, request: Request) -> dict[str, Any]:
    if payload.role == "user" and is_asr_hallucination(payload.text):
        return {"ok": True, "ignored": True, "reason": "asr_silence_hallucination"}
    hub: UnifiedConversationHub = request.app.state.conversation_hub
    ev = hub.record_event(session_id, source=payload.source, role=payload.role, event_type="message", text=payload.text)
    return {"ok": True, "seq": ev.seq, "text": ev.text}


@router.delete("/api/conversation/{session_id}")
async def delete_conversation(session_id: str, request: Request) -> dict[str, Any]:
    request.app.state.conversation_hub.reset_session(session_id)
    request.app.state.proactive_host.reset_session(session_id)
    return {"ok": True, "cleared": True}


@router.post("/api/tools/execute")
async def post_tools_execute(payload: ToolExecuteRequest, request: Request) -> dict[str, Any]:
    executor: ToolExecutor = request.app.state.tool_executor
    ctx = ToolExecutionContext(session_id=payload.session_id or "default", call_id=payload.call_id, source="api")
    result = await executor.execute(payload.name, payload.arguments, ctx)
    return {"ok": bool(result.get("ok")), "name": payload.name, "result": result}


@router.post("/api/chat/cancel")
async def post_chat_cancel(request: Request, payload: ChatCancelRequest | None = None) -> dict[str, Any]:
    hub: UnifiedConversationHub = request.app.state.conversation_hub
    sid = payload.session_id if payload else "default"
    reason = payload.reason if payload else "operator_stop"
    return await hub.preempt_session(sid, reason=reason)


@router.post("/api/proactive/trigger")
async def post_proactive(payload: ProactiveTriggerRequest, request: Request) -> dict[str, Any]:
    proactive: ProactiveHostEngine = request.app.state.proactive_host
    return await proactive.trigger(
        session_id=payload.session_id,
        trigger=payload.trigger,
        idle_count=payload.idle_count,
        speak=payload.speak,
        context=payload.context,
    )


@router.websocket("/ws/state")
async def ws_state(websocket: WebSocket) -> None:
    await websocket.accept()
    mgr: VlaSupervisorManager = websocket.app.state.robot_worker
    shutdown_event: asyncio.Event | None = getattr(websocket.app.state, "shutdown_event", None)
    mgr.on_ui_client_connected()
    q = mgr.subscribe()
    client_disconnected = asyncio.Event()

    async def _watch_client() -> None:
        try:
            while not client_disconnected.is_set():
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            client_disconnected.set()

    watcher = asyncio.create_task(_watch_client())
    try:
        await websocket.send_json({"type": "snapshot", **mgr.snapshot()})
        while not client_disconnected.is_set():
            if shutdown_event is not None and shutdown_event.is_set():
                with contextlib.suppress(Exception):
                    await websocket.close(code=1001)
                break
            get_task = asyncio.create_task(q.get())
            disc_task = asyncio.create_task(client_disconnected.wait())
            wait_set: set[asyncio.Task[Any]] = {get_task, disc_task}
            stop_task: asyncio.Task[Any] | None = None
            if shutdown_event is not None:
                stop_task = asyncio.create_task(shutdown_event.wait())
                wait_set.add(stop_task)
            done, pending = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await p
            if stop_task is not None and stop_task in done:
                with contextlib.suppress(Exception):
                    await websocket.close(code=1001)
                break
            if disc_task in done:
                break
            ev = get_task.result()
            await websocket.send_json(ev)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        client_disconnected.set()
        watcher.cancel()
        with contextlib.suppress(BaseException):
            await watcher
        mgr.unsubscribe(q)
        mgr.on_ui_client_disconnected()


@router.websocket("/ws/realtime-relay")
async def ws_realtime_relay(websocket: WebSocket) -> None:
    await run_realtime_relay_websocket(websocket)


@router.websocket("/ws/gemini-live-relay")
async def ws_gemini_live_relay(websocket: WebSocket) -> None:
    await run_gemini_live_relay_websocket(websocket)
