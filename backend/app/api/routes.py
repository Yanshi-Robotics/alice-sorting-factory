"""Runtime settings, API key management, health, and voice/chat/proactive/WS routes for alice-sorting-factory."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import mimetypes
import time
from typing import Any, Literal

import httpx
import numpy as np
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from factory_harness import (
    DEFAULT_SKU_REGISTRY,
    OPENING_GREETINGS,
    __version__ as HARNESS_VERSION,
    is_asr_hallucination,
)
from app.core.conversation_hub import (
    MAX_REACT_ROUNDS,
    TurnCancelledError,
    UnifiedConversationHub,
    split_sentences_for_tts,
)
from app.core.debug_tracer import DebugTraceLedger, sanitize_for_debug_trace
from app.core.expression_tags import build_expression_event
from app.core.harness_runtime import (
    FactoryHarnessRuntime,
    ProactiveHostEngine,
    broadcast_harness_session_update,
)
from app.core.station_agent_bridge import resolve_vlm_orchestrator_for_settings
from app.core.tool_executor import ToolExecutionContext, ToolExecutor
from app.infra.health import collect_health_status, detect_sherpa_models, query_ollama_status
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
    LocalTtsEngine,
    OPENAI_TTS_VOICE_CATALOG,
    REALTIME_MODEL_CATALOG,
    REALTIME_VOICE_CATALOG,
    SUPPORTED_GEMINI_VOICES,
    SUPPORTED_OPENAI_TTS_VOICES,
    SettingsStore,
    VoiceTier,
    active_ai_provider_and_model,
    active_vlm_provider_and_model,
    active_voice_provider_and_model,
    effective_ollama_num_ctx,
    effective_ollama_num_gpu,
    list_manifest_policies,
)
from app.providers.speech.gemini_live import run_gemini_live_relay_websocket
from app.providers.speech.local_sherpa import (
    LocalSpeechEngine,
    MAX_NO_VAD_SAMPLES,
    NORMAL_VAD_THRESHOLD,
    PLAYBACK_VAD_THRESHOLD,
    synthesize_active_voice_wav,
)
from app.providers.speech.openai_realtime import (
    ClientSecretRequest,
    mint_realtime_client_secret,
    run_realtime_relay_websocket,
)
from app.robotics.supervisor import VlaSupervisorManager

router = APIRouter(tags=["settings", "voice", "chat", "ws"])

VoiceTestEngine = Literal["openai", "realtime", "gemini", "kokoro_v1_1", "kokoro", "matcha"]
_GEMINI_VOICE_LOOKUP = {v.lower(): v for v in SUPPORTED_GEMINI_VOICES}


class VoiceTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        default="嗨，欢迎来到爱丽丝分拣车间！今天的麻花、南瓜仁酥和夏威夷果我都帮你盯紧啦。",
        min_length=1,
        max_length=300,
    )
    voice: str | None = None
    engine: VoiceTestEngine | None = None
    kokoro_speaker_id: int | None = Field(default=None, ge=0, le=102)
    tts_speed: float | None = Field(default=None, ge=0.80, le=1.20)
    tts_pitch_semitones: float | None = Field(default=None, ge=-3.0, le=3.0)
    kokoro_blend_speaker_id: int | None = Field(default=None, ge=3, le=57)
    kokoro_blend_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    tier_override: VoiceTier | None = None
    local_engine_override: LocalTtsEngine | None = None
    language: str | None = Field(default=None, max_length=16)

    @field_validator("text")
    @classmethod
    def _validate_non_empty_text(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("Voice test text must not be empty or whitespace-only")
        return clean

    @field_validator("voice")
    @classmethod
    def _validate_voice(cls, value: str | None) -> str | None:
        if value is None:
            return None
        clean = value.strip()
        lower = clean.lower()
        if lower in SUPPORTED_OPENAI_TTS_VOICES:
            return lower
        if lower in _GEMINI_VOICE_LOOKUP:
            return _GEMINI_VOICE_LOOKUP[lower]
        raise ValueError(
            f"Unsupported voice '{value}'; supported OpenAI: {', '.join(SUPPORTED_OPENAI_TTS_VOICES)}; "
            f"Gemini: {', '.join(SUPPORTED_GEMINI_VOICES)}"
        )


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
    stateless_history: bool = False


class CompactSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    force: bool = True
    keep_recent_messages: int | None = Field(default=None, ge=0, le=20)
    reason: str = Field(default="manual_ui", max_length=64)


class ToolExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = "default"
    call_id: str | None = None
    name: str
    arguments: dict[str, Any] | str = Field(default_factory=dict)
    source: str | None = None
    allowed_scope: Literal["react", "voice_front"] | None = None
    async_dispatch: bool = False


class RunEventIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: str = Field(default="voice", max_length=64)
    event_type: str = Field(min_length=1, max_length=128)
    role: str = Field(default="system", max_length=32)
    provider: str = Field(default="openai_webrtc", max_length=64)
    text: str = Field(default="", max_length=8000)
    summary: str = Field(default="", max_length=400)
    turn_id: str | None = None
    task_id: str | None = None
    call_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class RunVideoToggleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool


class RunAudioUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    track: Literal["user_mic", "alice_out"] = "user_mic"
    audio_b64: str = Field(min_length=4)
    mime_type: str = Field(default="audio/webm", max_length=64)
    start_rel_ms: int | None = None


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


class HarnessTurnInspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(default="default", max_length=128)
    text: str = Field(default="", max_length=8000)
    target: Literal["openai_realtime", "gemini_live", "chat_sse", "chat_json"] = "openai_realtime"
    count_as_turn: bool = True
    user_text: str | None = Field(default=None, max_length=4000)


_TIER_REQUIRED_KEY: dict[str, str | None] = {
    "cloud_realtime": "openai",
    "gemini_live": "gemini",
    "hybrid_balanced": "deepseek",
    "local_offline": None,
}

_VLM_REQUIRED_KEY: dict[str, str | None] = {
    "openai": "openai",
    "gemini": "gemini",
    "deepseek": "deepseek",
    "ollama": None,
}


async def _validate_settings_readiness(
    settings: Any,
    *,
    models_dir: Any,
    client_factory: Any,
) -> str | None:
    keys = check_all_keys_readiness()
    is_text = settings.interaction_mode == "text"
    tier = settings.voice_tier
    vlm_backend = settings.vlm.backend
    ollama_info: dict[str, Any] | None = None

    async def _ensure_ollama() -> dict[str, Any]:
        nonlocal ollama_info
        if ollama_info is None:
            ollama_info = await query_ollama_status(settings.ollama.base_url, client_factory=client_factory)
        return ollama_info

    # 1. Validate Voice / Dialogue lane
    req_voice_key = _TIER_REQUIRED_KEY.get(tier)
    if req_voice_key and not bool((keys.get(req_voice_key) or {}).get("ready")):
        return f"缺少 {req_voice_key.upper()}_API_KEY，无法启用所选语音/对话系列；请先录入并保存该密钥。"
    if tier in ("hybrid_balanced", "local_offline") and not is_text:
        sherpa = detect_sherpa_models(models_dir)
        if not bool(sherpa.get("all_local_speech_ready")):
            return "当前实时语音档位缺少本机 CPU 语音模型（Silero VAD / SenseVoice / Kokoro），请先下载模型或切换为「纯文字模式」。"
    if tier == "local_offline":
        ol = await _ensure_ollama()
        if not bool(ol.get("online")):
            return f"本机 Ollama 未启动或不可达 ({settings.ollama.base_url})，请先运行 ollama serve。"

    # 2. Validate independent VLM Vision lane
    req_vlm_key = _VLM_REQUIRED_KEY.get(vlm_backend)
    if req_vlm_key and not bool((keys.get(req_vlm_key) or {}).get("ready")):
        return f"双摄 VLM 视觉模型选择了 {vlm_backend}，但缺少 {req_vlm_key.upper()}_API_KEY；请先录入密钥或切换 VLM 厂商。"
    if vlm_backend == "ollama":
        ol = await _ensure_ollama()
        if not bool(ol.get("online")):
            return f"双摄 VLM 选择了本机 Ollama，但 Ollama 未启动或不可达 ({settings.ollama.base_url})。"
    return None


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
        "version": HARNESS_VERSION,
        "default_ui_mode": getattr(request.app.state, "default_ui_mode", "3d-factory"),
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
async def put_settings(
    patch: dict[str, Any],
    request: Request,
    validate_readiness: bool = False,
) -> dict[str, Any]:
    store: SettingsStore = request.app.state.settings_store
    prev_settings = store.get()
    prev_source = prev_settings.cameras.tabletop_source
    if validate_readiness:
        # Validate candidate merged settings BEFORE committing to disk
        merged = prev_settings.model_dump(mode="json")
        for k, v in patch.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v
        try:
            from app.infra.settings import AppRuntimeSettings

            candidate = AppRuntimeSettings.model_validate(merged)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        err_msg = await _validate_settings_readiness(
            candidate,
            models_dir=request.app.state.models_dir,
            client_factory=getattr(request.app.state, "http_client_factory", httpx.AsyncClient),
        )
        if err_msg is not None:
            raise HTTPException(status_code=409, detail=err_msg)
    try:
        updated = store.update(patch)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if prev_source == "camera" and updated.cameras.tabletop_source == "simulation":
        hub = getattr(request.app.state, "camera_hub", None)
        if hub is not None:
            await asyncio.to_thread(hub.close_all_channels, "switched_to_simulation")
    rec = getattr(request.app.state, "run_recorder", None)
    if rec is not None and updated.recording != prev_settings.recording:
        if updated.recording.video_enabled != prev_settings.recording.video_enabled and rec.current_run_id is not None:
            await asyncio.to_thread(rec.set_video_recording, updated.recording.video_enabled)
        await asyncio.to_thread(rec.enforce_video_retention)
    if (
        updated.language != prev_settings.language
        or updated.language_drift_policy != prev_settings.language_drift_policy
        or updated.proactive_mode != prev_settings.proactive_mode
        or updated.voice_tier != prev_settings.voice_tier
        or updated.realtime_transcribe_model != prev_settings.realtime_transcribe_model
        or updated.robot.task_protocol != prev_settings.robot.task_protocol
    ):
        reason = "language_switched" if updated.language != prev_settings.language else "settings_updated"
        await broadcast_harness_session_update(request.app.state, reason=reason)
    return {"ok": True, "settings": updated.model_dump(mode="json")}


@router.post("/api/keys")
@router.put("/api/keys")
async def post_save_key(payload: SaveApiKeyRequest) -> dict[str, Any]:
    try:
        keys = save_local_api_keys({payload.provider: payload.api_key})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "keys": keys}


@router.delete("/api/keys/{provider}")
async def delete_key(provider: str, request: Request, protect_active: bool = False) -> dict[str, Any]:
    clean_provider = provider.strip().lower()
    if protect_active:
        store: SettingsStore = request.app.state.settings_store
        active = store.get()
        used_by: list[str] = []
        if _TIER_REQUIRED_KEY.get(active.voice_tier) == clean_provider:
            used_by.append("语音/对话系列")
        if _VLM_REQUIRED_KEY.get(active.vlm.backend) == clean_provider:
            used_by.append("VLM 视觉理解模型")
        cur_status = check_key_readiness(clean_provider)
        if used_by and cur_status.get("source") in ("env_local", "dot_api_key", "env_and_dot_key", "process_env", "env"):
            raise HTTPException(
                status_code=409,
                detail=f"当前「{' + '.join(used_by)}」正在使用 {clean_provider.upper()} API Key，请先切换为其他模型并保存后再清除。",
            )
    try:
        keys = delete_local_api_key(clean_provider)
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

    default_provider, default_model = active_ai_provider_and_model(settings)
    if payload and payload.provider:
        provider = payload.provider
    else:
        provider = default_provider

    if payload and payload.model:
        model = payload.model.strip()
    elif provider == default_provider:
        model = default_model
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
            eff_num_gpu, _ = effective_ollama_num_gpu(settings)
            ol_opts: dict[str, Any] = {"num_predict": 8, "temperature": 0.0}
            if eff_num_gpu >= 0:
                ol_opts["num_gpu"] = eff_num_gpu
            probe_payload: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "stream": False,
                "keep_alive": settings.ollama.keep_alive,
                "options": ol_opts,
            }
            if "instruct" not in model.lower():
                probe_payload["think"] = False
            ol_timeout = httpx.Timeout(connect=3.0, read=max(45.0, float(settings.vlm.timeout_s)), write=5.0, pool=5.0)
            try:
                cm = client_factory(timeout=ol_timeout, trust_env=False)
            except TypeError:
                cm = client_factory(timeout=ol_timeout)
            async with cm as client:
                resp = await client.post(url, json=probe_payload)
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
            err_detail = str(exc).strip() or "请求超时，模型可能正在首次冷加载进显存，请稍候重试"
            return {
                "ok": False,
                "provider": "ollama",
                "model": model,
                "api_mode": "ollama_native",
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "error": sanitize_for_debug_trace(
                    f"本机 Ollama 探活失败（{type(exc).__name__}：{err_detail}）"
                ),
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
    vlm_provider, vlm_model = active_vlm_provider_and_model(settings)
    voice_provider, voice_model = active_voice_provider_and_model(settings)

    all_items: list[dict[str, Any]] = [
        {
            "key": "config_yaml_valid",
            "group": "config",
            "label_zh": f"参数配置文件语法校验 ({cfg_file})",
            "config_field": cfg_file,
            "current_value": "合法" if cfg_status["valid"] else (cfg_status["error"] or "文件异常"),
            "fix_hint_zh": cfg_status["error"] or f"请对照 config/config.example.yaml 检查 {cfg_file} 语法与字段名。",
            "ok": bool(cfg_status["valid"]),
            "required": True,
        }
    ]

    # --- Lane 1: Dialogue / Planning LLM ---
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
            "group": "voice",
            "provider": provider,
            "label_zh": f"对话/语音 API 密钥 ({provider})",
            "config_field": key_file_hint,
            "current_value": f"已加载 ({key_src})" if key_ok else "未配置",
            "fix_hint_zh": (
                f"请在项目根 {key_file_hint} 中填入密钥，或直接在此录入 {provider.upper()} API Key。"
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
            "group": "voice",
            "provider": provider,
            "label_zh": f"对话大脑连通性 ({provider} · {model})",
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

    # --- Lane 2: Independent VLM Vision Understanding Model (TOP + WRIST) ---
    if vlm_provider == "ollama":
        vlm_key_ok = True
        vlm_key_src = "ollama_local_no_key"
        vlm_key_hint = "ai.ollama_base_url"
    else:
        vk_info = check_key_readiness(vlm_provider)
        vlm_key_ok = bool(vk_info.get("ready"))
        vlm_key_src = str(vk_info.get("source") or "missing")
        vlm_key_hint = f".api.key/{DOT_KEY_PRIMARY_FILES.get(vlm_provider, vlm_provider + '.key')}"

    all_items.append(
        {
            "key": "vlm_api_key_ready",
            "group": "vlm",
            "provider": vlm_provider,
            "label_zh": f"VLM 视觉理解 API 密钥 ({vlm_provider})",
            "config_field": vlm_key_hint,
            "current_value": f"已加载 ({vlm_key_src})" if vlm_key_ok else "未配置",
            "fix_hint_zh": (
                f"双摄识物 VLM ({vlm_provider}) 需要有效 API Key：请在 {vlm_key_hint} 填入密钥或切换 VLM 厂商。"
            ),
            "ok": vlm_key_ok,
            "required": True,
        }
    )

    same_as_chat = vlm_provider == provider and vlm_model == model
    if same_as_chat:
        vlm_probe_res = dict(probe_res)
    elif cfg_status["valid"] and vlm_key_ok:
        vlm_probe_res = await post_llm_probe(
            request,
            LlmProbeRequest(
                provider=vlm_provider,
                model=vlm_model,
                reasoning_effort=settings.vlm.reasoning_effort if vlm_provider == "openai" else None,
            ),
        )
    else:
        vlm_probe_res = {
            "ok": False,
            "provider": vlm_provider,
            "model": vlm_model,
            "reasoning_effort": settings.vlm.reasoning_effort,
            "latency_ms": 0.0,
            "error": "前置配置文件或 VLM API Key 未通过，已跳过 VLM 联网探活。",
        }

    all_items.append(
        {
            "key": "vlm_model_reachable",
            "group": "vlm",
            "provider": vlm_provider,
            "label_zh": f"VLM 视觉理解连通性 ({vlm_provider} · {vlm_model})",
            "config_field": "vlm.provider / vlm.model",
            "current_value": (
                f"连通 ({vlm_probe_res.get('latency_ms', 0)} ms · TOP:{settings.vlm.detail}/{settings.vlm.max_image_dim}px)"
                if vlm_probe_res.get("ok")
                else str(vlm_probe_res.get("error") or "连接失败")
            ),
            "fix_hint_zh": (
                f"{vlm_probe_res.get('error') or 'VLM 模型不可达'} —— 请检查网络代理或在 {cfg_file} 中修改 vlm.provider / vlm.model。"
            ),
            "ok": bool(vlm_probe_res.get("ok")),
            "required": True,
        }
    )

    pf = await asyncio.to_thread(mgr.preflight, deep_probe=True)
    for hw_item in pf.get("checks_zh", []):
        all_items.append({**dict(hw_item), "group": "hardware"})

    sherpa_info = detect_sherpa_models(request.app.state.models_dir)

    voice_ok = True
    voice_required = False
    voice_val = "纯文字模式（无需实时语音通道）"
    voice_hint = ""
    if settings.interaction_mode == "voice":
        if settings.voice_tier == "cloud_realtime":
            voice_required = True
            oai_ready = bool(check_key_readiness("openai").get("ready"))
            if not oai_ready:
                voice_ok = False
                voice_val = "缺少 OpenAI API Key"
                voice_hint = "OpenAI Realtime 语音需要有效 OPENAI_API_KEY（请录入 API Key 或切换其他档位）。"
            else:
                try:
                    from app.providers.speech.openai_realtime import build_realtime_ga_session_config

                    rt_cfg = build_realtime_ga_session_config(
                        settings, include_model=True, inventory=mgr.inventory
                    )
                    voice_ok = bool(rt_cfg.get("type") == "realtime" and rt_cfg.get("audio"))
                    voice_val = f"就绪 (OpenAI Realtime · {settings.realtime_model} / {settings.realtime_voice})"
                except Exception as exc:
                    voice_ok = False
                    voice_val = f"Realtime 会话配置异常 ({type(exc).__name__})"
                    voice_hint = f"OpenAI Realtime 语音配置构建失败：{exc}"
        elif settings.voice_tier == "gemini_live":
            voice_required = True
            gem_ready = bool(check_key_readiness("gemini").get("ready"))
            if not gem_ready:
                voice_ok = False
                voice_val = "缺少 Gemini API Key"
                voice_hint = "Gemini 3.8 Live 语音需要有效 GEMINI_API_KEY（请录入 API Key 或切换其他档位）。"
            else:
                try:
                    from app.providers.speech.gemini_live import build_gemini_live_setup_message

                    gem_cfg = build_gemini_live_setup_message(settings, instructions="preflight")
                    voice_ok = bool(isinstance(gem_cfg.get("setup"), dict))
                    voice_val = f"就绪 (Gemini Live · {settings.gemini_live_model} / {settings.gemini_voice})"
                except Exception as exc:
                    voice_ok = False
                    voice_val = f"Gemini Live 会话配置异常 ({type(exc).__name__})"
                    voice_hint = f"Gemini Live 语音配置构建失败：{exc}"
        else:
            voice_required = True
            voice_ok = bool(sherpa_info["all_local_speech_ready"])
            voice_val = (
                f"就绪 ({settings.voice_tier} · SenseVoice + Kokoro CPU)"
                if voice_ok
                else "缺少本地 sherpa-onnx 语音模型（请下载至 backend/models/）"
            )
            voice_hint = (
                ""
                if voice_ok
                else "混合/离线实时语音需要 backend/models/ 下的 Silero VAD + SenseVoice + Kokoro v1.1 模型（或切换为纯文字模式）。"
            )

    all_items.append(
        {
            "key": "voice_channel_ready",
            "group": "voice",
            "provider": voice_provider,
            "label_zh": f"实时语音模型通道 ({settings.voice_tier})",
            "config_field": "voice.voice_tier",
            "current_value": voice_val,
            "fix_hint_zh": voice_hint,
            "ok": voice_ok,
            "required": voice_required,
        }
    )

    all_items.append(
        {
            "key": "local_speech_ready",
            "group": "voice",
            "label_zh": "本地离线语音引擎 (Silero VAD + SenseVoice + Kokoro v1.1)",
            "config_field": "voice.local_tts_engine",
            "current_value": "已就绪 (CPU 0 GB VRAM)" if sherpa_info["all_local_speech_ready"] else "未完整下载（仅 DeepSeek/Ollama 语音模式需要）",
            "fix_hint_zh": "如需使用 DeepSeek 混合或 Ollama 离线实时语音，请下载 sherpa-onnx 模型至 backend/models/；OpenAI / Gemini 实时语音或纯文字模式不受影响。",
            "ok": bool(sherpa_info["all_local_speech_ready"]),
            "required": False,
        }
    )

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
        "vlm_probe": vlm_probe_res,
        "preflight": pf,
        "worker_state": mgr.worker_state,
        "active_summary": {
            "config_file": cfg_file,
            "auto_enter_on_pass": bool(settings.startup.auto_enter_on_pass),
            "ai_provider": provider,
            "ai_model": model,
            "reasoning_effort": str(probe_res.get("reasoning_effort") or settings.openai_reasoning_effort),
            "ai_latency_ms": probe_res.get("latency_ms"),
            "vlm_provider": vlm_provider,
            "vlm_model": vlm_model,
            "vlm_reasoning_effort": str(vlm_probe_res.get("reasoning_effort") or settings.vlm.reasoning_effort),
            "vlm_detail": settings.vlm.detail,
            "vlm_max_image_dim": int(settings.vlm.max_image_dim),
            "vlm_latency_ms": vlm_probe_res.get("latency_ms"),
            "voice_provider": voice_provider,
            "voice_model": voice_model,
            "interaction_mode": settings.interaction_mode,
            "voice_tier": settings.voice_tier,
            "realtime_model": settings.realtime_model,
            "realtime_voice": settings.realtime_voice,
            "gemini_live_model": settings.gemini_live_model,
            "gemini_voice": settings.gemini_voice,
            "local_tts_engine": settings.local_tts_engine,
            "kokoro_speaker_id": settings.kokoro_speaker_id,
            "full_duplex": bool(settings.full_duplex),
            "speak_on_text": bool(settings.speak_on_text),
            "language": settings.language,
            "local_speech_ready": bool(sherpa_info["all_local_speech_ready"]),
            "policy_id": settings.robot.policy_id,
            "safety_level": settings.system2.safety_level,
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
            "openai_tts_model": settings.openai_tts_model,
            "openai_tts_voice": settings.openai_tts_voice,
            "local_tts_engine": settings.local_tts_engine,
            "kokoro_speaker_id": settings.kokoro_speaker_id,
            "kokoro_speaker_name": KOKORO_ID_TO_NAME.get(settings.kokoro_speaker_id, f"sid_{settings.kokoro_speaker_id}"),
            "tts_speed": settings.tts_speed,
            "tts_pitch_semitones": settings.tts_pitch_semitones,
            "kokoro_blend_speaker_id": settings.kokoro_blend_speaker_id,
            "kokoro_blend_weight": settings.kokoro_blend_weight,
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


@router.post("/api/voice/test")
async def post_voice_test(
    request: Request, payload: VoiceTestRequest | None = None
) -> dict[str, Any]:
    req = payload or VoiceTestRequest()
    store: SettingsStore = request.app.state.settings_store
    settings = store.get()
    speech_engine: LocalSpeechEngine = request.app.state.speech_engine
    client_factory = getattr(request.app.state, "http_client_factory", httpx.AsyncClient)

    res, tier, mode_label = await synthesize_active_voice_wav(
        req.text,
        settings,
        speech_engine,
        client_factory=client_factory,
        tier_override=req.tier_override,
        engine_override=req.engine,
        local_engine_override=req.local_engine_override,
        voice_override=req.voice,
        kokoro_speaker_id=req.kokoro_speaker_id,
        tts_speed=req.tts_speed,
        tts_pitch_semitones=req.tts_pitch_semitones,
        kokoro_blend_speaker_id=req.kokoro_blend_speaker_id,
        kokoro_blend_weight=req.kokoro_blend_weight,
    )

    return {
        "ok": True,
        "tier": tier,
        "mode_label": mode_label,
        "engine": res["engine"],
        "voice": res.get("voice"),
        "kokoro_speaker_id": res.get("kokoro_speaker_id"),
        "speaker_name": res.get("speaker_name"),
        "tts_speed": res.get("tts_speed"),
        "tts_pitch_semitones": res.get("tts_pitch_semitones"),
        "kokoro_blend_speaker_id": res.get("kokoro_blend_speaker_id"),
        "kokoro_blend_weight": res.get("kokoro_blend_weight"),
        "blend_applied": res.get("blend_applied"),
        "text": req.text,
        "sample_rate": res["sample_rate"],
        "duration_ms": res["duration_ms"],
        "latency_ms": res["latency_ms"],
        "rtf": res["rtf"],
        "audio_wav_b64": base64.b64encode(res["wav_bytes"]).decode("ascii"),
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

    return await hub.run_turn(
        payload.session_id or "default",
        payload.text,
        speak=eff_speak,
        stateless_history=bool(payload.stateless_history),
        speech_synthesizer=_synth,
    )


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
                    stateless_history=bool(payload.stateless_history),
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


@router.get("/api/conversation/{session_id}/context")
async def get_conversation_context(session_id: str, request: Request) -> dict[str, Any]:
    return request.app.state.conversation_hub.get_context_state(session_id)


@router.post("/api/conversation/{session_id}/compact")
async def post_conversation_compact(
    session_id: str,
    request: Request,
    payload: CompactSessionRequest | None = None,
) -> dict[str, Any]:
    body = payload or CompactSessionRequest()
    return request.app.state.conversation_hub.compact_session(
        session_id,
        force=bool(body.force),
        reason=body.reason,
        keep_recent=body.keep_recent_messages,
    )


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
    for spec in executor.list_specs("react"):
        tools_detail.append(
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
                "scopes": list(spec.scopes),
                "mutating": spec.mutating,
                "requires_estop_clear": spec.requires_estop_clear,
                "silent": spec.silent,
            }
        )
    voice_tools_detail: list[dict[str, Any]] = [
        {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
            "scopes": list(spec.scopes),
            "mutating": spec.mutating,
            "requires_estop_clear": spec.requires_estop_clear,
            "silent": spec.silent,
        }
        for spec in executor.list_specs("voice_front")
    ]

    station_profile = getattr(request.app.state, "station_profile", None)
    sku_entries = station_profile.skus if station_profile is not None else tuple(DEFAULT_SKU_REGISTRY.values())
    canonical_tasks = [
        {
            "sku_id": entry.sku_id,
            "name_zh": entry.short_name_zh,
            "bin": entry.target_bin,
            "bin_label_zh": entry.bin_label_zh,
            "canonical_instruction": entry.vla_canonical_instruction,
        }
        for entry in sku_entries
    ]

    orch_provider, orch_model, orch_effort = resolve_vlm_orchestrator_for_settings(settings)
    is_oa_responses = orch_provider == "openai" and orch_model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
    active_api = (
        {
            "role": "system2_vlm_react_orchestrator",
            "provider": "openai",
            "model": orch_model,
            "api_mode": "responses" if is_oa_responses else "chat_completions",
            "endpoint": "https://api.openai.com/v1/responses" if is_oa_responses else "https://api.openai.com/v1/chat/completions",
            "reasoning_effort": orch_effort,
            "cot_source": "OpenAI Responses VLM ReAct Brain",
        }
        if orch_provider == "openai"
        else {
            "role": "system2_vlm_react_orchestrator",
            "provider": "deepseek",
            "model": orch_model,
            "api_mode": "chat_completions",
            "endpoint": "https://api.deepseek.com/chat/completions",
            "reasoning_effort": "native",
            "cot_source": "DeepSeek delta.reasoning_content (full verbatim CoT)",
        }
        if orch_provider == "deepseek"
        else {
            "role": "system2_vlm_react_orchestrator",
            "provider": "gemini",
            "model": orch_model,
            "api_mode": "chat_completions",
            "endpoint": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "reasoning_effort": "default",
            "cot_source": "Gemini Vision OpenAI-compatible stream",
        }
        if orch_provider == "gemini"
        else {
            "role": "system2_vlm_react_orchestrator",
            "provider": "ollama",
            "model": orch_model,
            "api_mode": "ollama_native",
            "endpoint": f"{settings.ollama.base_url.rstrip('/')}/api/chat",
            "reasoning_effort": "disabled" if settings.ollama.disable_thinking else "thinking",
            "cot_source": "Ollama VLM message.thinking",
        }
    )

    rec = getattr(request.app.state, "run_recorder", None)
    vlm_svc = getattr(request.app.state, "vlm_service", None)
    conv_hub = getattr(request.app.state, "conversation_hub", None)
    ws_engine = getattr(request.app.state, "world_state", None)
    s2_router = getattr(request.app.state, "system2_router", None)
    adaptive_sup = getattr(request.app.state, "adaptive_supervisor", None)
    ws_snap = ws_engine.snapshot_dict() if ws_engine is not None else {}
    sup_rates = mgr.get_runtime_rates() if hasattr(mgr, "get_runtime_rates") else {}
    vlm_stats = vlm_svc.get_runtime_stats() if vlm_svc is not None and hasattr(vlm_svc, "get_runtime_stats") else {}
    hub_stats = conv_hub.get_runtime_stats() if conv_hub is not None and hasattr(conv_hub, "get_runtime_stats") else {}
    s2_router_info: dict[str, Any] = {}
    if s2_router is not None:
        vla_loaded = bool(mgr.is_hardware_connected())
        s2_router_info = {
            "profile": settings.system2.profile,
            "fast_supervisor": s2_router.resolve_route("fast_supervisor", settings, vla_already_loaded=vla_loaded).to_dict(),
            "fast_react": s2_router.resolve_route("fast_react", settings, vla_already_loaded=vla_loaded).to_dict(),
            "slow_escalation": s2_router.resolve_route("slow_escalation", settings, vla_already_loaded=vla_loaded).to_dict(),
            "breakers": s2_router.telemetry_summary(),
        }
    adaptive_per_model = adaptive_sup.per_model_stats() if adaptive_sup is not None else {}
    runtime_rates = {
        "voice_frontend": {
            "audio_sample_rate_hz": 24000,
            "vision_hz": 0.0,
            "mode": "async_bridge_inc1130",
        },
        "system2_sentinel": {
            "configured_hz": 5.0,
            "measured_hz": float((ws_snap.get("sentinel") or {}).get("sentinel_hz") or 0.0),
            "joint_telemetry_hz": sup_rates.get("telemetry_hz", 0.0),
            "mode": "async_cpu_0vram",
        },
        "system2_vlm": {
            "configured_hz_range": [
                settings.system2.vlm_supervise_watch_hz,
                settings.system2.vlm_supervise_active_hz,
            ],
            "measured_instant_hz": vlm_stats.get("instant_hz", 0.0),
            "last_latency_ms": vlm_stats.get("last_latency_ms"),
            "inspection_count": vlm_stats.get("inspection_count", 0),
            "per_model_rates": adaptive_per_model,
            "mode": "adaptive_event_async",
        },
        "system2_react": {
            "max_rounds": MAX_REACT_ROUNDS,
            "parallel_tool_calls": False,
            "active_sessions": hub_stats.get("active_sessions", 0),
            "last_round_latency_ms": hub_stats.get("last_round_latency_ms"),
            "mode": "event_driven_multimodal_react",
        },
        "system1_vla": {
            "configured_hz": sup_rates.get("vla_configured_hz", float(settings.robot.fps)),
            "chunk_replan_hz": sup_rates.get("vla_chunk_replan_hz", 1.0),
            "last_avg_hz": sup_rates.get("vla_last_avg_hz", 0.0),
            "mode": "sync_30hz_zero_clip",
        },
        "system0_safety": {
            "estop_signal_ms": sup_rates.get("estop_signal_ms", 1.0),
            "preempt_budget_ms": sup_rates.get("preempt_budget_ms", 35.0),
            "retract_hz": sup_rates.get("retract_hz", float(settings.robot.fps)),
            "mode": "hard_rt_lockfree_signal",
        },
        "observability": {
            "camera_shm_hz": sup_rates.get("camera_shm_hz", 15.0),
            "camera_ws_hz": sup_rates.get("camera_ws_hz", float(settings.cameras.mjpeg_fps or 12)),
            "recorder_video_hz": sup_rates.get("recorder_video_hz", float(settings.recording.video_fps or 10)),
        },
    }
    eff_ol_ctx, eff_ol_ctx_clamped, eff_ol_ctx_reason = effective_ollama_num_ctx(
        settings, model=settings.ollama.chat_model
    )
    return {
        "ok": True,
        "fingerprint": bundle.fingerprint,
        "target": bundle.target,
        "language": bundle.language,
        "memory_mode": settings.system2.memory_mode,
        "effective_ollama_num_ctx": eff_ol_ctx,
        "ollama_num_ctx_clamped": eff_ol_ctx_clamped,
        "ollama_num_ctx_clamp_reason": eff_ol_ctx_reason,
        "system_prompt": bundle.instructions,
        "static_system_prompt": bundle.static_instructions,
        "live_state_block": bundle.live_state_block,
        "rule_reminder": bundle.rule_reminder,
        "system_prompt_chars": len(bundle.instructions),
        "tools": tools_detail,
        "voice_frontend_tools": voice_tools_detail,
        "active_run_id": rec.current_run_id if rec is not None else None,
        "runtime_rates": runtime_rates,
        "system2_router": s2_router_info,
        "world_snapshot": {
            "robot_backend": snap.robot_backend,
            "worker_state": snap.worker_state,
            "task_protocol": snap.task_protocol,
            "estop_latched": snap.estop_latched,
            "arm_in_rest_envelope": snap.arm_in_rest_envelope,
            "max_rest_delta_deg": snap.max_rest_delta_deg,
            "arm_layer": snap.arm_layer,
            "active_queue_count": snap.active_queue_count,
            "last_motion_outcome": snap.last_motion_outcome,
            "active_agent_task": snap.active_agent_task,
            "inventory": snap.inventory.to_dict(),
        },
        "canonical_tasks": canonical_tasks,
        "safety_contracts": {
            "version": HARNESS_VERSION,
            "architecture": "Unified VLM System-2 ReAct Brain + Thin Voice Front-End + Native LeRobot 0.6.1 Passthrough",
            "actor_model": "single_owner_thread (so101-control-actor · 4 states: IDLE / VLA_RUN / GO_REST / ESTOP_HOLD)",
            "vla_passthrough": "Native SOFollower.send_action (zero software slew clipping; hardware gripper torque protection via SOFollower.configure)",
            "react_engine": {
                "orchestrator": f"{orch_provider}:{orch_model}",
                "max_rounds": MAX_REACT_ROUNDS,
                "single_purpose_tools": 4,
                "voice_frontend_bridge_tools": 3,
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
        "context_memory": {
            "memory_mode": settings.system2.memory_mode,
            "ollama_num_ctx": settings.ollama.num_ctx,
            "auto_clamp_num_ctx": settings.ollama.auto_clamp_num_ctx,
            "max_ollama_num_ctx": 262144,
            "context_compact_soft_ratio": settings.system2.context_compact_soft_ratio,
            "context_compact_hard_ratio": settings.system2.context_compact_hard_ratio,
            "context_keep_recent_messages": settings.system2.context_keep_recent_messages,
        },
    }


@router.get("/api/harness/traces")
async def get_harness_traces(request: Request, limit: int = 100, kind: str = "all") -> dict[str, Any]:
    tracer: DebugTraceLedger = request.app.state.debug_tracer
    entries = tracer.list_entries(limit=limit, kind=kind)
    return {"ok": True, "count": len(entries), "entries": entries}


@router.get("/api/harness/sessions")
async def get_harness_sessions(
    request: Request, limit: int = 50, include_system: bool = False
) -> dict[str, Any]:
    tracer: DebugTraceLedger = request.app.state.debug_tracer
    sessions = tracer.list_sessions(limit=limit, include_system=include_system)
    return {"ok": True, "count": len(sessions), "sessions": sessions}


@router.get("/api/harness/sessions/{session_key:path}")
async def get_harness_session_detail(session_key: str, request: Request) -> dict[str, Any]:
    tracer: DebugTraceLedger = request.app.state.debug_tracer
    detail = tracer.get_session_detail(session_key)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_key}' not found")
    return {"ok": True, "session": detail}


@router.delete("/api/harness/traces")
async def clear_harness_traces(request: Request) -> dict[str, Any]:
    tracer: DebugTraceLedger = request.app.state.debug_tracer
    cleared = tracer.clear()
    return {"ok": True, "cleared": cleared}


@router.post("/api/harness/turn/inspect")
async def post_harness_turn_inspect(payload: HarnessTurnInspectRequest, request: Request) -> dict[str, Any]:
    """Inspect a realtime/voice assistant turn for language drift and return soft/hard recovery directives."""
    harness: FactoryHarnessRuntime = request.app.state.harness
    store: SettingsStore = request.app.state.settings_store
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    insp = harness.inspect_assistant_turn(
        store,
        mgr,
        text=payload.text,
        target=payload.target,
    )
    return {
        "ok": True,
        "session_id": payload.session_id,
        "drifted": insp.drifted,
        "target_language": insp.target_language,
        "directive": {
            "kind": insp.directive.kind,
            "instructions": insp.directive.instructions,
            "tools": insp.directive.tools,
            "retry_cue": insp.directive.retry_cue,
        },
    }


@router.get("/api/harness/session/{session_id}/instructions")
async def get_harness_session_instructions(
    session_id: str,
    request: Request,
    target: Literal["openai_realtime", "gemini_live", "chat_sse", "chat_json"] = "openai_realtime",
) -> dict[str, Any]:
    """Return freshly compiled instructions, tools, and ASR hints for live WebRTC session.update syncing."""
    harness: FactoryHarnessRuntime = request.app.state.harness
    store: SettingsStore = request.app.state.settings_store
    mgr: VlaSupervisorManager = request.app.state.robot_worker
    settings = store.get()
    bundle = harness.compile_prompt(store, mgr, target=target)
    return {
        "ok": True,
        "session_id": session_id,
        "language_policy": settings.language,
        "drift_policy": settings.language_drift_policy,
        "transcribe_model": settings.realtime_transcribe_model,
        "target": bundle.target,
        "language": bundle.language,
        "instructions": bundle.instructions,
        "tools": bundle.tools,
        "asr_language": bundle.asr_language,
        "asr_prompt": bundle.asr_prompt,
        "fingerprint": bundle.fingerprint,
    }


@router.post("/api/harness/session/{session_id}/reset")
async def post_harness_session_reset(session_id: str, request: Request) -> dict[str, Any]:
    request.app.state.conversation_hub.reset_session(session_id)
    request.app.state.proactive_host.reset_session(session_id)
    await broadcast_harness_session_update(request.app.state, reason="session_reset", session_id=session_id)
    return {"ok": True, "session_id": session_id}


@router.get("/api/conversation/{session_id}/history")
async def get_conversation_history(session_id: str, request: Request, max_turns: int = 8) -> dict[str, Any]:
    """Return recent user/assistant turns for WebRTC session rotation/reconnect context hydration."""
    hub: UnifiedConversationHub = request.app.state.conversation_hub
    msgs = hub.get_hydration_messages(session_id, max_turns=max(1, min(20, int(max_turns))))
    return {"ok": True, "session_id": session_id, "messages": msgs}


@router.post("/api/conversation/{session_id}/events")
async def post_mirror_event(session_id: str, payload: MirrorEventRequest, request: Request) -> dict[str, Any]:
    rec = getattr(request.app.state, "run_recorder", None)
    if payload.role == "user" and is_asr_hallucination(payload.text):
        if rec is not None:
            rec.record_voice_event(
                event_type="asr_filtered_hallucination",
                provider=payload.source,
                role="user",
                text=payload.text,
                payload={"session_id": session_id},
            )
        return {"ok": True, "ignored": True, "reason": "asr_silence_hallucination"}
    hub: UnifiedConversationHub = request.app.state.conversation_hub
    ev = hub.record_event(session_id, source=payload.source, role=payload.role, event_type="message", text=payload.text)
    if rec is not None:
        rec.record_voice_event(
            event_type="user_transcript" if payload.role == "user" else "assistant_transcript",
            provider=payload.source,
            role=payload.role,
            text=ev.text,
            payload={"session_id": session_id, "seq": ev.seq},
        )
    tracer: DebugTraceLedger | None = getattr(request.app.state, "debug_tracer", None)
    if tracer is not None:
        tracer.record(
            kind="llm_turn",
            title=f"3D 实时语音 ({payload.source}) · {'用户' if payload.role == 'user' else 'Alice'}",
            direction="browser->gateway" if payload.role == "user" else "realtime->browser",
            summary=ev.text[:220],
            provider=payload.source,
            session_id=session_id,
            payload={"role": payload.role, "source": payload.source, "text": ev.text},
        )
    return {"ok": True, "seq": ev.seq, "text": ev.text}


@router.delete("/api/conversation/{session_id}")
async def delete_conversation(session_id: str, request: Request) -> dict[str, Any]:
    request.app.state.conversation_hub.reset_session(session_id)
    request.app.state.proactive_host.reset_session(session_id)
    return {"ok": True, "cleared": True}


@router.post("/api/tools/execute")
async def post_tools_execute(payload: ToolExecuteRequest, request: Request) -> dict[str, Any]:
    executor: ToolExecutor = request.app.state.tool_executor
    raw_source = (payload.source or ("realtime" if payload.async_dispatch else "api")).strip()
    is_voice_front_caller = (
        payload.allowed_scope == "voice_front"
        or payload.async_dispatch
        or raw_source in ("realtime", "openai_webrtc", "gemini_live", "voice_front")
    )
    eff_scope = "voice_front" if is_voice_front_caller else payload.allowed_scope
    ctx = ToolExecutionContext(
        session_id=payload.session_id or "default",
        call_id=payload.call_id,
        source=raw_source,
        allowed_scope=eff_scope,
    )
    result = await executor.execute(payload.name, payload.arguments, ctx)
    return {"ok": bool(result.get("ok")), "name": payload.name, "result": result}


@router.get("/api/runs")
async def get_runs_list(request: Request, limit: int = 50) -> dict[str, Any]:
    rec = request.app.state.run_recorder
    return await asyncio.to_thread(rec.list_runs, limit)


@router.get("/api/runs/current")
async def get_current_run(request: Request) -> dict[str, Any]:
    rec = request.app.state.run_recorder
    return await asyncio.to_thread(rec.get_current_status)


@router.post("/api/runs/current/video")
async def post_current_run_video_toggle(payload: RunVideoToggleRequest, request: Request) -> dict[str, Any]:
    """Manually enable or disable camera video recording (structured logs remain ON unconditionally)."""
    store: SettingsStore = request.app.state.settings_store
    rec = request.app.state.run_recorder
    store.update({"recording": {"video_enabled": bool(payload.enabled)}})
    status = await asyncio.to_thread(rec.set_video_recording, bool(payload.enabled))
    return {"ok": True, "video_enabled": bool(payload.enabled), **status}


@router.post("/api/runs/current/stop")
async def post_current_run_stop(request: Request) -> dict[str, Any]:
    rec = request.app.state.run_recorder
    manifest = await asyncio.to_thread(rec.stop_run, reason="manual_stop", wait_composite=False)
    return {"ok": True, "stopped": manifest is not None, "manifest": manifest}


@router.get("/api/runs/{run_id}")
async def get_run_detail(run_id: str, request: Request) -> dict[str, Any]:
    rec = request.app.state.run_recorder
    detail = await asyncio.to_thread(rec.get_run_detail, run_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return detail


@router.post("/api/runs/{run_id}/events")
async def post_run_event(run_id: str, payload: RunEventIngestRequest, request: Request) -> dict[str, Any]:
    rec = request.app.state.run_recorder
    if payload.category == "voice":
        entry = await asyncio.to_thread(
            rec.record_voice_event,
            event_type=payload.event_type,
            provider=payload.provider,
            role=payload.role,
            text=payload.text,
            turn_id=payload.turn_id,
            task_id=payload.task_id,
            call_id=payload.call_id,
            payload={**payload.payload, "client_run_id": run_id},
        )
        return {"ok": True, "run_id": rec.current_run_id, "event": entry}
    entry = await asyncio.to_thread(
        rec.record_event,
        category=payload.category,
        event_type=payload.event_type,
        turn_id=payload.turn_id,
        task_id=payload.task_id,
        call_id=payload.call_id,
        summary=payload.summary or payload.text[:200] or payload.event_type,
        payload={**payload.payload, "provider": payload.provider, "role": payload.role, "text": payload.text, "client_run_id": run_id},
    )
    return {"ok": True, "run_id": rec.current_run_id, "event": entry}


@router.post("/api/runs/{run_id}/media/audio")
async def post_run_audio(run_id: str, payload: RunAudioUploadRequest, request: Request) -> dict[str, Any]:
    rec = request.app.state.run_recorder
    raw_b64 = payload.audio_b64.split(",", 1)[1] if payload.audio_b64.startswith("data:") else payload.audio_b64
    try:
        audio_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 audio payload: {exc}") from exc
    eff_run_id = None if run_id in ("current", "active") else run_id
    return await asyncio.to_thread(
        rec.save_audio_track,
        run_id=eff_run_id,
        track=payload.track,
        audio_bytes=audio_bytes,
        mime_type=payload.mime_type,
        start_rel_ms=payload.start_rel_ms,
    )


@router.get("/api/runs/{run_id}/files/{rel_path:path}")
async def get_run_file(run_id: str, rel_path: str, request: Request) -> FileResponse:
    rec = request.app.state.run_recorder
    fpath = await asyncio.to_thread(rec.resolve_run_file, run_id, rel_path)
    if fpath is None:
        raise HTTPException(status_code=404, detail="Run artifact not found")
    media_type, _ = mimetypes.guess_type(str(fpath))
    return FileResponse(fpath, media_type=media_type or "application/octet-stream")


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
    client_role = (websocket.query_params.get("role") or "active").strip().lower()
    counts_as_active = client_role != "gate"
    mgr.on_ui_client_connected(counts_as_active=counts_as_active)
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
        mgr.on_ui_client_disconnected(counts_as_active=counts_as_active)


@router.websocket("/ws/voice")
async def ws_voice_local(websocket: WebSocket) -> None:
    """Local sherpa-onnx VAD + SenseVoice ASR + UnifiedConversationHub + Kokoro/Matcha TTS voice WebSocket."""
    await websocket.accept()
    store: SettingsStore = websocket.app.state.settings_store
    robot_worker: VlaSupervisorManager = websocket.app.state.robot_worker
    speech_engine: LocalSpeechEngine = websocket.app.state.speech_engine
    hub: UnifiedConversationHub = websocket.app.state.conversation_hub
    debug_tracer: DebugTraceLedger | None = getattr(websocket.app.state, "debug_tracer", None)
    client_factory = getattr(websocket.app.state, "http_client_factory", httpx.AsyncClient)

    session_id = (websocket.query_params.get("session_id") or "default").strip() or "default"
    send_lock = asyncio.Lock()

    async def send_json(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_json(payload)

    initial_settings = store.get()
    if initial_settings.voice_tier == "local_offline":
        ollama_status = await query_ollama_status(
            initial_settings.ollama.base_url, client_factory=client_factory
        )
        if not ollama_status.get("online"):
            await send_json(
                {
                    "type": "voice.error",
                    "stage": "preflight",
                    "code": "ollama_offline",
                    "base_url": initial_settings.ollama.base_url,
                    "error": (
                        f"本地 Ollama 服务未启动或不可达（{initial_settings.ollama.base_url}），"
                        "请先启动 Ollama 或切换至 OpenAI / Gemini / DeepSeek 系列。"
                    ),
                }
            )
            await websocket.close(code=1011)
            return

    vad_normal = None
    vad_playback = None
    with contextlib.suppress(Exception):
        vad_normal = speech_engine.create_vad(
            threshold=NORMAL_VAD_THRESHOLD,
            min_speech_duration=0.20,
            min_silence_duration=0.40,
        )
        vad_playback = speech_engine.create_vad(
            threshold=PLAYBACK_VAD_THRESHOLD,
            min_speech_duration=0.35,
            min_silence_duration=0.40,
        )

    active_turn: asyncio.Task[None] | None = None
    active_turn_id: str | None = None
    active_cancel_event: asyncio.Event | None = None
    pcm_buffer = np.zeros(0, dtype=np.float32)
    pcm_remainder = b""
    playback_active: bool = False
    interrupted_for_playback: bool = False
    drain_playback_vad: bool = False

    def _current_vad() -> Any | None:
        if (playback_active or drain_playback_vad) and vad_playback is not None:
            return vad_playback
        return vad_normal

    async def _synthesize_sentence_dynamic(sentence: str) -> dict[str, Any]:
        live = store.get()
        return await asyncio.to_thread(
            speech_engine.synthesize,
            sentence,
            engine=live.local_tts_engine,
            kokoro_sid=live.kokoro_speaker_id,
            speed=live.tts_speed,
            pitch_semitones=live.tts_pitch_semitones,
            blend_speaker_id=live.kokoro_blend_speaker_id,
            blend_weight=live.kokoro_blend_weight,
        )

    async def cancel_active_turn(
        reason: str = "barge_in",
        *,
        emit_if_idle: bool = False,
        turn_id: str | None = None,
    ) -> bool:
        nonlocal active_turn, active_turn_id, active_cancel_event
        was_running = bool(active_turn and not active_turn.done())
        if (
            turn_id is not None
            and was_running
            and active_turn_id is not None
            and turn_id != active_turn_id
        ):
            return False
        cancelled_tid = active_turn_id
        hub.cancel_turn(session_id, turn_id=turn_id)
        if active_cancel_event is not None:
            active_cancel_event.set()
        if was_running and active_turn is not None:
            active_turn.cancel()
            with contextlib.suppress(asyncio.CancelledError, TurnCancelledError):
                await active_turn
        active_turn = None
        active_turn_id = None
        active_cancel_event = None
        if was_running or emit_if_idle:
            payload: dict[str, Any] = {
                "type": "voice.interrupted",
                "reason": reason,
                "session_id": session_id,
            }
            if cancelled_tid:
                payload["turn_id"] = cancelled_tid
            await send_json(payload)
        return True

    def _start_turn(user_text: str, asr_ms: float = 0.0) -> asyncio.Task[None]:
        nonlocal active_turn, active_turn_id, active_cancel_event
        tid = hub.allocate_turn_id()
        cancel_ev = asyncio.Event()
        active_turn_id = tid
        active_cancel_event = cancel_ev
        task = asyncio.create_task(run_turn(user_text, asr_ms=asr_ms, turn_id=tid, cancel_ev=cancel_ev))
        active_turn = task
        return task

    async def run_turn(
        user_text: str,
        *,
        asr_ms: float = 0.0,
        turn_id: str,
        cancel_ev: asyncio.Event,
    ) -> None:
        nonlocal interrupted_for_playback, active_turn_id, active_cancel_event
        interrupted_for_playback = False
        settings_at_start = store.get()
        turn_start_t = time.monotonic()
        first_audio_sent_ms: float | None = None
        first_tts_ms: float | None = None

        async def send_turn_json(payload: dict[str, Any]) -> None:
            if not cancel_ev.is_set():
                await send_json(payload)

        try:
            await send_turn_json(
                {
                    "type": "voice.transcript",
                    "turn_id": turn_id,
                    "role": "customer",
                    "session_id": session_id,
                    "text": user_text,
                    "asr_ms": asr_ms,
                }
            )

            streamed_chunks_sent = 0
            deferred_final_sentence: str | None = None
            emitted_exprs: list[dict[str, str]] = []
            tts_queue: asyncio.Queue[str | None] = asyncio.Queue()

            async def _emit_audio_sentence(
                sentence: str,
                *,
                is_final: bool,
                total_chunks: int | None = None,
            ) -> None:
                nonlocal streamed_chunks_sent, first_audio_sent_ms, first_tts_ms
                if cancel_ev.is_set():
                    raise TurnCancelledError("Cancelled before TTS chunk")
                try:
                    tts_res = await _synthesize_sentence_dynamic(sentence)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await send_turn_json(
                        {"type": "voice.error", "turn_id": turn_id, "stage": "tts", "error": str(exc)}
                    )
                    return
                if cancel_ev.is_set():
                    raise TurnCancelledError("Cancelled after TTS chunk")
                if first_audio_sent_ms is None:
                    first_audio_sent_ms = round((time.monotonic() - turn_start_t) * 1000.0, 1)
                    first_tts_ms = float(tts_res["latency_ms"])
                audio_payload: dict[str, Any] = {
                    "type": "voice.audio",
                    "turn_id": turn_id,
                    "chunk_index": streamed_chunks_sent,
                    "is_final": is_final,
                    "text": sentence,
                    "engine": tts_res["engine"],
                    "kokoro_speaker_id": tts_res.get("kokoro_speaker_id"),
                    "sample_rate": tts_res["sample_rate"],
                    "duration_ms": tts_res["duration_ms"],
                    "tts_ms": tts_res["latency_ms"],
                    "rtf": tts_res["rtf"],
                    "audio_wav_b64": base64.b64encode(tts_res["wav_bytes"]).decode("ascii"),
                }
                if total_chunks is not None:
                    audio_payload["total_chunks"] = total_chunks
                await send_turn_json(audio_payload)
                streamed_chunks_sent += 1

            async def _tts_consumer() -> None:
                while True:
                    sent = await tts_queue.get()
                    if sent is None:
                        return
                    if cancel_ev.is_set():
                        return
                    await _emit_audio_sentence(sent, is_final=False)

            tts_consumer_task = asyncio.create_task(_tts_consumer())

            async def _on_text_delta(chunk: str) -> None:
                await send_turn_json({"type": "voice.text_delta", "turn_id": turn_id, "delta": chunk})

            async def _on_expression(expr_ev: dict[str, str]) -> None:
                emitted_exprs.append(expr_ev)
                await send_turn_json(expr_ev)

            async def _on_tool_event(tool_ev: dict[str, Any]) -> None:
                await send_turn_json({"type": "voice.tool_result", "turn_id": turn_id, **tool_ev})

            async def _on_stream_sentence(sentence: str, idx: int, is_last: bool) -> None:
                nonlocal deferred_final_sentence
                if cancel_ev.is_set():
                    raise TurnCancelledError("Cancelled before TTS chunk")
                if deferred_final_sentence is not None:
                    prev_deferred = deferred_final_sentence
                    deferred_final_sentence = None
                    await tts_queue.put(prev_deferred)
                if is_last:
                    deferred_final_sentence = sentence
                    return
                await tts_queue.put(sentence)

            async def _on_local_harness_step(step_obj: dict[str, Any]) -> None:
                await send_turn_json({"type": "voice.harness_step", "turn_id": turn_id, "step_data": step_obj})
                eb = getattr(websocket.app.state, "event_bus", None)
                if eb is not None:
                    await eb.publish(
                        {
                            "type": "station_agent_step",
                            "session_id": session_id,
                            "turn_id": turn_id,
                            "source": "voice_local",
                            "step": step_obj,
                            "step_data": step_obj,
                        }
                    )

            try:
                turn_res = await hub.stream_turn(
                    session_id,
                    user_text,
                    source="voice_local",
                    turn_id=turn_id,
                    cancel_event=cancel_ev,
                    on_sentence=_on_stream_sentence,
                    on_tool_event=_on_tool_event,
                    on_harness_step=_on_local_harness_step,
                    on_text_delta=_on_text_delta,
                    on_expression=_on_expression,
                    allow_offline_fallback=False,
                    send_client=send_turn_json,
                )
            except (asyncio.CancelledError, TurnCancelledError):
                tts_consumer_task.cancel()
                with contextlib.suppress(BaseException):
                    await tts_consumer_task
                raise
            except Exception as exc:
                tts_consumer_task.cancel()
                with contextlib.suppress(BaseException):
                    await tts_consumer_task
                err_payload: dict[str, Any] = {
                    "type": "voice.error",
                    "turn_id": turn_id,
                    "stage": "llm",
                    "error": sanitize_for_debug_trace(str(exc)),
                }
                if settings_at_start.voice_tier == "local_offline" and isinstance(
                    exc, (httpx.ConnectError, httpx.TimeoutException, OSError)
                ):
                    err_payload["code"] = "ollama_offline"
                await send_turn_json(err_payload)
                return

            await tts_queue.put(None)
            await tts_consumer_task

            if cancel_ev.is_set():
                return

            reply_zh = str(turn_res["reply"])
            emotion = turn_res["emotion"]
            gesture = turn_res["gesture"]
            mood = turn_res["mood"]

            if not emitted_exprs:
                await send_turn_json(build_expression_event(emotion, gesture))

            await send_turn_json(
                {
                    "type": "voice.reply",
                    "turn_id": turn_id,
                    "session_id": session_id,
                    "text": reply_zh,
                    "mood": mood,
                    "emotion": emotion,
                    "gesture": gesture,
                    "action": turn_res["action"],
                    "order_result": turn_res["order_result"],
                    "tool_result": turn_res["tool_result"],
                    "llm_meta": turn_res["llm_meta"],
                }
            )

            try:
                emitted_turn_done = False
                if streamed_chunks_sent > 0 or deferred_final_sentence is not None:
                    if deferred_final_sentence is not None:
                        total = streamed_chunks_sent + 1
                        await _emit_audio_sentence(
                            deferred_final_sentence, is_final=True, total_chunks=total
                        )
                    else:
                        emitted_turn_done = True
                else:
                    sentences = split_sentences_for_tts(reply_zh)
                    total_chunks = len(sentences)
                    for idx, sentence in enumerate(sentences):
                        if cancel_ev.is_set():
                            return
                        tts_res = await _synthesize_sentence_dynamic(sentence)
                        if cancel_ev.is_set():
                            return
                        if first_audio_sent_ms is None:
                            first_audio_sent_ms = round((time.monotonic() - turn_start_t) * 1000.0, 1)
                            first_tts_ms = float(tts_res["latency_ms"])
                        await send_turn_json(
                            {
                                "type": "voice.audio",
                                "turn_id": turn_id,
                                "chunk_index": idx,
                                "total_chunks": total_chunks,
                                "is_final": idx == total_chunks - 1,
                                "text": sentence,
                                "engine": tts_res["engine"],
                                "kokoro_speaker_id": tts_res.get("kokoro_speaker_id"),
                                "sample_rate": tts_res["sample_rate"],
                                "duration_ms": tts_res["duration_ms"],
                                "tts_ms": tts_res["latency_ms"],
                                "rtf": tts_res["rtf"],
                                "audio_wav_b64": base64.b64encode(tts_res["wav_bytes"]).decode("ascii"),
                            }
                        )
                llm_meta = turn_res.get("llm_meta") or {}
                await send_turn_json(
                    {
                        "type": "voice.telemetry",
                        "turn_id": turn_id,
                        "asr_ms": round(float(asr_ms), 1),
                        "llm_ttft_ms": llm_meta.get("ttft_ms"),
                        "llm_total_ms": llm_meta.get("latency_ms"),
                        "tts_ms": first_tts_ms,
                        "e2e_ttfa_ms": round(float(asr_ms) + float(first_audio_sent_ms or 0.0), 1),
                        "provider": llm_meta.get("provider"),
                        "model": llm_meta.get("model"),
                    }
                )
                if debug_tracer is not None:
                    debug_tracer.record(
                        kind="llm_turn",
                        title=f"Local Voice Turn · {llm_meta.get('provider') or settings_at_start.voice_tier}",
                        direction="Voice WS → Local TTS",
                        status="ok",
                        summary=reply_zh[:120],
                        latency_ms=round((time.monotonic() - turn_start_t) * 1000.0, 1),
                        provider=str(llm_meta.get("provider") or settings_at_start.voice_tier),
                        model=str(llm_meta.get("model") or ""),
                        session_id=session_id,
                        turn_id=turn_id,
                        payload={"user_text": user_text, "asr_ms": round(float(asr_ms), 1), "tts_ms": first_tts_ms},
                    )
                if emitted_turn_done:
                    await send_turn_json(
                        {
                            "type": "voice.turn_done",
                            "turn_id": turn_id,
                            "total_chunks": streamed_chunks_sent,
                            "is_final": True,
                        }
                    )
            except (asyncio.CancelledError, TurnCancelledError):
                raise
            except Exception as exc:
                await send_turn_json(
                    {"type": "voice.error", "turn_id": turn_id, "stage": "tts", "error": str(exc)}
                )
        finally:
            if active_turn_id == turn_id:
                active_turn_id = None
            if active_cancel_event is cancel_ev:
                active_cancel_event = None

    state_queue = robot_worker.subscribe()

    async def _robot_completion_watcher() -> None:
        while True:
            ev = await state_queue.get()
            ev_type = ev.get("type")
            order_done = ev_type == "rollout_completed" or (
                ev_type == "item_completed" and bool(ev.get("order_complete", True))
            )
            if order_done:
                with contextlib.suppress(Exception):
                    await send_json(build_expression_event("celebrating", "celebrate"))

    watcher_task = asyncio.create_task(_robot_completion_watcher())
    shutdown_event: asyncio.Event | None = getattr(websocket.app.state, "shutdown_event", None)

    try:
        await send_json(
            {
                "type": "voice.ready",
                "session_id": session_id,
                "vad_enabled": vad_normal is not None,
                "tier": initial_settings.voice_tier,
                "local_tts_engine": initial_settings.local_tts_engine,
                "kokoro_speaker_id": initial_settings.kokoro_speaker_id,
                "vad_threshold_normal": NORMAL_VAD_THRESHOLD,
                "vad_threshold_playback": PLAYBACK_VAD_THRESHOLD,
            }
        )
        while True:
            if shutdown_event is not None and shutdown_event.is_set():
                with contextlib.suppress(Exception):
                    await websocket.close(code=1001)
                break
            recv_task = asyncio.create_task(websocket.receive())
            if shutdown_event is None:
                msg = await recv_task
            else:
                stop_task = asyncio.create_task(shutdown_event.wait())
                done, pending = await asyncio.wait(
                    {recv_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
                )
                for p in pending:
                    p.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await p
                if stop_task in done:
                    with contextlib.suppress(Exception):
                        await websocket.close(code=1001)
                    break
                msg = recv_task.result()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                raw_pcm = pcm_remainder + msg["bytes"]
                usable_len = len(raw_pcm) - (len(raw_pcm) % 2)
                pcm_remainder = raw_pcm[usable_len:]
                if usable_len == 0:
                    continue
                samples = np.frombuffer(raw_pcm[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
                if _current_vad() is None:
                    pcm_buffer = np.concatenate([pcm_buffer, samples])
                    if len(pcm_buffer) > MAX_NO_VAD_SAMPLES:
                        pcm_buffer = pcm_buffer[-MAX_NO_VAD_SAMPLES:]
                    continue
                pcm_buffer = np.concatenate([pcm_buffer, samples])
                while len(pcm_buffer) >= 512:
                    active_vad = _current_vad()
                    if active_vad is None:
                        break
                    chunk = pcm_buffer[:512]
                    pcm_buffer = pcm_buffer[512:]
                    active_vad.accept_waveform(chunk)
                    if active_vad.is_speech_detected():
                        turn_running = bool(active_turn and not active_turn.done())
                        if turn_running or (playback_active and not interrupted_for_playback):
                            if playback_active:
                                interrupted_for_playback = True
                            await cancel_active_turn("vad_speech_started", emit_if_idle=True)
                    while not active_vad.empty():
                        seg = np.asarray(active_vad.front.samples, dtype=np.float32)
                        active_vad.pop()
                        if drain_playback_vad and active_vad is vad_playback and vad_playback.empty():
                            drain_playback_vad = False
                            if vad_normal is not None:
                                vad_normal.reset()
                        asr_res = await asyncio.to_thread(
                            speech_engine.transcribe_16k, seg, language=store.get().language
                        )
                        asr_text = str(asr_res.get("text") or "").strip()
                        if asr_text and not is_asr_hallucination(asr_text):
                            need_interrupt_evt = playback_active and not interrupted_for_playback
                            playback_active = False
                            interrupted_for_playback = False
                            drain_playback_vad = False
                            if vad_normal is not None and active_vad is vad_playback:
                                vad_normal.reset()
                            await cancel_active_turn("new_utterance", emit_if_idle=need_interrupt_evt)
                            _start_turn(asr_text, asr_ms=asr_res["latency_ms"])
                    if (
                        drain_playback_vad
                        and vad_playback is not None
                        and not vad_playback.is_speech_detected()
                        and vad_playback.empty()
                    ):
                        drain_playback_vad = False
                        if vad_normal is not None:
                            vad_normal.reset()
            elif msg.get("text") is not None:
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError as exc:
                    await send_json(
                        {"type": "voice.error", "stage": "protocol", "error": f"Invalid JSON: {exc}"}
                    )
                    continue
                if not isinstance(data, dict):
                    await send_json(
                        {"type": "voice.error", "stage": "protocol", "error": "Expected JSON object"}
                    )
                    continue
                ev_type = data.get("type", "")
                if ev_type == "playback_state":
                    next_active = bool(data.get("active", False))
                    if next_active != playback_active:
                        playback_active = next_active
                        interrupted_for_playback = False
                        if next_active:
                            drain_playback_vad = False
                            if vad_playback is not None:
                                vad_playback.reset()
                        else:
                            if vad_playback is not None and (
                                vad_playback.is_speech_detected() or not vad_playback.empty()
                            ):
                                drain_playback_vad = True
                            else:
                                drain_playback_vad = False
                                if vad_normal is not None:
                                    vad_normal.reset()
                elif ev_type in ("turn.cancel", "barge_in", "interrupt"):
                    reason = "turn_cancel" if ev_type == "turn.cancel" else "client_barge_in"
                    accepted = await cancel_active_turn(
                        reason,
                        emit_if_idle=True,
                        turn_id=data.get("turn_id"),
                    )
                    if accepted:
                        playback_active = False
                        interrupted_for_playback = False
                        drain_playback_vad = False
                elif ev_type == "text":
                    txt = str(data.get("text") or "").strip()
                    if txt:
                        need_interrupt_evt = playback_active and not interrupted_for_playback
                        playback_active = False
                        interrupted_for_playback = False
                        drain_playback_vad = False
                        await cancel_active_turn("new_text_turn", emit_if_idle=need_interrupt_evt)
                        _start_turn(txt)
                elif ev_type == "audio_commit":
                    active_vad = _current_vad()
                    if active_vad is not None:
                        was_playback_vad = active_vad is vad_playback
                        active_vad.flush()
                        while not active_vad.empty():
                            seg = np.asarray(active_vad.front.samples, dtype=np.float32)
                            active_vad.pop()
                            asr_res = await asyncio.to_thread(
                                speech_engine.transcribe_16k, seg, language=store.get().language
                            )
                            asr_text = str(asr_res.get("text") or "").strip()
                            if asr_text and not is_asr_hallucination(asr_text):
                                need_interrupt_evt = playback_active and not interrupted_for_playback
                                playback_active = False
                                interrupted_for_playback = False
                                drain_playback_vad = False
                                await cancel_active_turn("audio_commit", emit_if_idle=need_interrupt_evt)
                                _start_turn(asr_text, asr_ms=asr_res["latency_ms"])
                        drain_playback_vad = False
                        if was_playback_vad and not playback_active and vad_normal is not None:
                            vad_normal.reset()
                    elif len(pcm_buffer) > 0:
                        seg = pcm_buffer
                        pcm_buffer = np.zeros(0, dtype=np.float32)
                        asr_res = await asyncio.to_thread(
                            speech_engine.transcribe_16k, seg, language=store.get().language
                        )
                        asr_text = str(asr_res.get("text") or "").strip()
                        if asr_text and not is_asr_hallucination(asr_text):
                            need_interrupt_evt = playback_active and not interrupted_for_playback
                            playback_active = False
                            interrupted_for_playback = False
                            await cancel_active_turn("audio_commit", emit_if_idle=need_interrupt_evt)
                            _start_turn(asr_text, asr_ms=asr_res["latency_ms"])
    except WebSocketDisconnect:
        pass
    finally:
        watcher_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher_task
        robot_worker.unsubscribe(state_queue)
        hub.cancel_turn(session_id)
        if active_turn and not active_turn.done():
            active_turn.cancel()
            with contextlib.suppress(asyncio.CancelledError, TurnCancelledError):
                await active_turn


@router.websocket("/ws/realtime-relay")
async def ws_realtime_relay(websocket: WebSocket) -> None:
    await run_realtime_relay_websocket(websocket)


@router.websocket("/ws/gemini-live-relay")
async def ws_gemini_live_relay(websocket: WebSocket) -> None:
    await run_gemini_live_relay_websocket(websocket)
