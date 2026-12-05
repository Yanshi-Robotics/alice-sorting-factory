"""OpenAI Realtime GA ephemeral client-secret minting and full-duplex WebSocket relay (v0.3).

v0.3 capabilities:
- Bi-directional mirror with `UnifiedConversationHub` (`session_id` query param)
- Safe text-only hydration on connect/reconnect when `hub.turn_count(session_id) > 0`
  (strips tool calls cleanly) + auto-skip duplicate `relay.greet` (`skipped: True, reason: "session_has_history"`)
- Automatic silent upstream rotation at 55 minutes (`3300 s`, configurable for unit tests)
- Configurable USD soft budget warning (`realtime_session_warn_usd` -> `relay.budget_warning`)
  and hard circuit breaker (`realtime_session_max_usd` -> `relay.budget_exceeded` + pause)
- ALL tool calls routed through the single shared `ToolExecutor`!
- Preserves V5 handshake, fast route failover/caching, V4 barge-in integrity, stale image pruning,
  live inventory session.update, and streaming `[emotion=...][gesture=...]` tag stripping.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx
import websockets
from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, field_validator

from app.core.conversation_hub import DEFAULT_HYDRATION_MAX_TURNS, UnifiedConversationHub
from app.core.expression_tags import (
    StreamingExpressionTagParser,
    build_expression_event,
    extract_expression_tags,
    infer_expression_from_text,
)
from app.core.tool_executor import ToolExecutionContext, ToolExecutor
from factory_harness import StationInventorySnapshot as TableInventory
from app.domains.factory.domain import format_inventory_context
from app.domains.factory.domain import (
    ALICE_REALTIME_INSTRUCTIONS,
    build_alice_realtime_instructions,
)
from app.domains.factory.domain import REALTIME_TOOLS, SILENT_TOOLS
from app.infra.secrets import load_key_in_memory, resolve_proxy_candidates
from app.infra.settings import (
    AppRuntimeSettings,
    RealtimeModel,
    RealtimeVoice,
    SUPPORTED_REALTIME_VOICES,
    SettingsStore,
)

SUPPORTED_REALTIME_MODELS: tuple[RealtimeModel, ...] = (
    "gpt-realtime",
    "gpt-realtime-mini",
)

DEFAULT_REALTIME_MAX_SESSION_S = 3300.0  # 55 minutes (5 min margin before OpenAI 60-min hard cap)
REALTIME_WS_PING_INTERVAL_S = 30.0
REALTIME_WS_PING_TIMEOUT_S = 45.0
REALTIME_WS_CLOSE_TIMEOUT_S = 5.0
REALTIME_MAX_AUTO_RECONNECTS = 2
REALTIME_RECONNECT_BACKOFF_S: tuple[float, ...] = (0.35, 1.0)

REALTIME_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-realtime-mini": {
        "text_input": 0.60,
        "text_cached": 0.06,
        "text_output": 2.40,
        "audio_input": 10.00,
        "audio_cached": 0.30,
        "audio_output": 20.00,
    },
    "gpt-realtime": {
        "text_input": 4.00,
        "text_cached": 0.40,
        "text_output": 16.00,
        "audio_input": 32.00,
        "audio_cached": 0.40,
        "audio_output": 64.00,
    },
}

_LAST_GOOD_REALTIME_ROUTE: str | None = None


def get_cached_realtime_route() -> str | None:
    return _LAST_GOOD_REALTIME_ROUTE


def set_cached_realtime_route(route: str | None) -> None:
    global _LAST_GOOD_REALTIME_ROUTE
    if route in ("direct", "socks5", None):
        _LAST_GOOD_REALTIME_ROUTE = route


def reset_realtime_route_cache() -> None:
    set_cached_realtime_route(None)


def flip_cached_realtime_route() -> str | None:
    """Flip cached `auto` route (`direct` <-> `socks5`) after a transient upstream drop like 1011."""
    cur = get_cached_realtime_route()
    if cur == "direct":
        set_cached_realtime_route("socks5")
    elif cur == "socks5":
        set_cached_realtime_route("direct")
    return get_cached_realtime_route()


def resolve_ordered_proxy_candidates(
    proxy_mode: str, socks5_proxy_url: str
) -> list[str | None]:
    candidates = resolve_proxy_candidates(proxy_mode, socks5_proxy_url)  # type: ignore[arg-type]
    if proxy_mode == "auto" and len(candidates) > 1:
        cached = get_cached_realtime_route()
        if cached == "socks5" and socks5_proxy_url in candidates:
            return [socks5_proxy_url, None]
        if cached == "direct" and None in candidates:
            return [None, socks5_proxy_url]
    return candidates


def resolve_pricing_rates(model: str) -> dict[str, float]:
    if "mini" in model.lower():
        return REALTIME_PRICING_PER_1M["gpt-realtime-mini"]
    return REALTIME_PRICING_PER_1M["gpt-realtime"]


@dataclass
class RealtimeBillingTracker:
    model: str = "gpt-realtime"
    turns: int = 0
    input_text_tokens: int = 0
    input_audio_tokens: int = 0
    input_cached_text_tokens: int = 0
    input_cached_audio_tokens: int = 0
    output_text_tokens: int = 0
    output_audio_tokens: int = 0
    total_usd: float = 0.0

    def record_usage(self, usage: dict[str, Any] | None) -> dict[str, Any]:
        if not usage:
            return self.summary()
        in_det = usage.get("input_token_details") or {}
        out_det = usage.get("output_token_details") or {}
        cached_det = in_det.get("cached_tokens_details") or {}

        in_text_total = int(in_det.get("text_tokens", 0))
        in_audio_total = int(in_det.get("audio_tokens", 0))
        cached_text = int(cached_det.get("text_tokens", 0))
        cached_audio = int(cached_det.get("audio_tokens", 0))
        if cached_text == 0 and cached_audio == 0 and int(in_det.get("cached_tokens", 0)) > 0:
            flat_cached = int(in_det["cached_tokens"])
            cached_text = min(in_text_total, flat_cached)
            cached_audio = min(in_audio_total, max(0, flat_cached - cached_text))

        billable_in_text = max(0, in_text_total - cached_text)
        billable_in_audio = max(0, in_audio_total - cached_audio)
        out_text = int(out_det.get("text_tokens", 0))
        out_audio = int(out_det.get("audio_tokens", 0))

        if (
            in_text_total == 0
            and in_audio_total == 0
            and int(usage.get("input_tokens", 0)) > 0
        ):
            billable_in_text = int(usage["input_tokens"])
        if out_text == 0 and out_audio == 0 and int(usage.get("output_tokens", 0)) > 0:
            out_text = int(usage["output_tokens"])

        rates = resolve_pricing_rates(self.model)
        turn_usd = (
            billable_in_text * rates["text_input"]
            + cached_text * rates["text_cached"]
            + billable_in_audio * rates["audio_input"]
            + cached_audio * rates["audio_cached"]
            + out_text * rates["text_output"]
            + out_audio * rates["audio_output"]
        ) / 1_000_000.0

        self.turns += 1
        self.input_text_tokens += billable_in_text
        self.input_audio_tokens += billable_in_audio
        self.input_cached_text_tokens += cached_text
        self.input_cached_audio_tokens += cached_audio
        self.output_text_tokens += out_text
        self.output_audio_tokens += out_audio
        self.total_usd += turn_usd
        return {**self.summary(), "last_turn_usd": round(turn_usd, 6)}

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "turns": self.turns,
            "input_text_tokens": self.input_text_tokens,
            "input_audio_tokens": self.input_audio_tokens,
            "input_cached_text_tokens": self.input_cached_text_tokens,
            "input_cached_audio_tokens": self.input_cached_audio_tokens,
            "output_text_tokens": self.output_text_tokens,
            "output_audio_tokens": self.output_audio_tokens,
            "total_usd": round(self.total_usd, 6),
        }


def build_realtime_ga_session_config(
    settings: AppRuntimeSettings,
    *,
    include_model: bool = True,
    inventory: TableInventory | None = None,
    tools: list[dict[str, Any]] | None = None,
    instructions_override: str | None = None,
    asr_prompt: str | None = None,
) -> dict[str, Any]:
    """Build exact OpenAI Realtime GA nested session payload (no flat beta keys)."""
    from factory_harness import (
        ASR_DOMAIN_PROMPTS,
        LanguagePolicy,
        PromptCompiler,
        WorldSnapshot,
        resolve_effective_language,
    )

    turn_detection: dict[str, Any] | None
    if settings.full_duplex:
        turn_detection = {
            "type": "semantic_vad",
            "eagerness": "auto",
            "create_response": True,
            "interrupt_response": True,
        }
    else:
        turn_detection = None

    lang_policy = LanguagePolicy(
        mode=settings.language,
        drift_policy=settings.language_drift_policy,
    )
    eff_lang = resolve_effective_language(lang_policy)
    resolved_asr_prompt = (asr_prompt if asr_prompt is not None else ASR_DOMAIN_PROMPTS[eff_lang]).strip()
    transcription: dict[str, Any] = {
        "model": settings.realtime_transcribe_model,
    }
    if resolved_asr_prompt:
        transcription["prompt"] = resolved_asr_prompt
    raw_lang = (settings.language or "").strip().lower()
    if raw_lang.startswith("zh"):
        transcription["language"] = "zh"
    elif raw_lang.startswith("en"):
        transcription["language"] = "en"

    resolved_instructions = (
        instructions_override
        if instructions_override is not None
        else build_alice_realtime_instructions(inventory, language=settings.language)
    )
    resolved_tools = tools
    if resolved_tools is None:
        snap = WorldSnapshot(inventory=inventory) if inventory is not None else WorldSnapshot()
        resolved_tools = PromptCompiler().compile(
            target="openai_realtime",
            language_policy=lang_policy,
            snapshot=snap,
        ).tools

    session: dict[str, Any] = {
        "type": "realtime",
        "instructions": resolved_instructions,
        "output_modalities": ["audio"],
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "noise_reduction": {"type": "near_field"},
                "transcription": transcription,
                "turn_detection": turn_detection,
            },
            "output": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "voice": settings.realtime_voice,
            },
        },
        "tools": resolved_tools,
        "tool_choice": "auto",
    }
    if include_model:
        session["model"] = settings.realtime_model
    return session


class ClientSecretRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_override: RealtimeModel | None = None
    voice_override: RealtimeVoice | None = None
    expires_after_s: int = 600

    @field_validator("voice_override", mode="before")
    @classmethod
    def _normalize_voice_override(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value


async def mint_realtime_client_secret(
    settings: AppRuntimeSettings,
    *,
    model_override: str | None = None,
    voice_override: str | None = None,
    expires_after_s: int = 600,
    inventory: TableInventory | None = None,
    instructions_override: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    asr_prompt_override: str | None = None,
    client_factory: Any = httpx.AsyncClient,
) -> dict[str, Any]:
    """Mint an OpenAI Realtime GA ephemeral `ek_...` key strictly in memory (8s fast timeout)."""
    try:
        api_key = load_key_in_memory("openai")
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    eff = settings.model_copy(deep=True)
    if model_override:
        eff.realtime_model = model_override  # type: ignore[assignment]
    if voice_override:
        eff.realtime_voice = voice_override  # type: ignore[assignment]

    session_cfg = build_realtime_ga_session_config(
        eff,
        include_model=True,
        inventory=inventory,
        tools=tools,
        instructions_override=instructions_override,
        asr_prompt=asr_prompt_override,
    )
    payload = {
        "expires_after": {
            "anchor": "created_at",
            "seconds": max(10, min(7200, int(expires_after_s))),
        },
        "session": session_cfg,
    }

    last_err: Exception | None = None
    for proxy in resolve_ordered_proxy_candidates(eff.proxy_mode, eff.socks5_proxy_url):
        try:
            async with client_factory(proxy=proxy, timeout=8.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/realtime/client_secrets",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            if resp.status_code != 200:
                raise HTTPException(
                    status_code=502,
                    detail=f"OpenAI client_secrets returned HTTP {resp.status_code}: {resp.text[:300]}",
                )
            set_cached_realtime_route("socks5" if proxy else "direct")
            data = resp.json()
            trans_cfg = session_cfg["audio"]["input"]["transcription"]
            return {
                "ok": True,
                "value": data.get("value"),
                "expires_at": data.get("expires_at"),
                "model": eff.realtime_model,
                "voice": eff.realtime_voice,
                "language": eff.language,
                "proxy_used": proxy or "direct",
                "transport": eff.realtime_transport,
                "instructions": session_cfg["instructions"],
                "tools": session_cfg["tools"],
                "asr_language": trans_cfg.get("language"),
                "asr_prompt": trans_cfg.get("prompt"),
            }
        except HTTPException:
            raise
        except Exception as exc:
            last_err = exc
            continue

    raise HTTPException(
        status_code=503,
        detail=f"Failed to contact OpenAI client_secrets: {type(last_err).__name__}: {last_err}",
    )


async def default_upstream_connector(
    url: str, headers: dict[str, str], settings: AppRuntimeSettings
):
    """Connect to OpenAI Realtime GA WSS with 5s fast `auto` failover and route caching."""
    candidates = resolve_ordered_proxy_candidates(
        settings.proxy_mode, settings.socks5_proxy_url
    )
    last_err: Exception | None = None
    for idx, proxy in enumerate(candidates):
        timeout_s = 5 if (settings.proxy_mode == "auto" and idx == 0) else 8
        connect_kwargs: dict[str, Any] = {
            "additional_headers": headers,
            "max_size": 16 * 1024 * 1024,
            "open_timeout": timeout_s,
            "ping_interval": REALTIME_WS_PING_INTERVAL_S,
            "ping_timeout": REALTIME_WS_PING_TIMEOUT_S,
            "close_timeout": REALTIME_WS_CLOSE_TIMEOUT_S,
            "proxy": proxy,
        }
        try:
            ws = await websockets.connect(url, **connect_kwargs)
            set_cached_realtime_route("socks5" if proxy else "direct")
            return ws
        except Exception as exc:
            last_err = exc
            continue
    if last_err is not None:
        raise last_err
    raise RuntimeError("No Realtime upstream route candidates available")


def _format_friendly_relay_error(exc: BaseException) -> str:
    raw = str(exc) or type(exc).__name__
    lower = raw.lower()
    if "keepalive ping timeout" in lower or "1011" in lower:
        return (
            "云端 OpenAI Realtime 网络心跳超时断连（已尝试自动重连仍失败；建议在「设置」切至 WebRTC 优先或混合中文流式语音）"
        )
    if "1006" in lower or "no close frame" in lower or isinstance(exc, (OSError, TimeoutError)):
        return "云端 OpenAI Realtime 网络链路波动中断（自动重连失败，请点击「语音」重连或在「设置」切换档位）"
    return raw


def _is_recoverable_upstream_error(exc: BaseException) -> bool:
    if isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
        return False
    if isinstance(exc, (websockets.exceptions.ConnectionClosed, OSError, TimeoutError)):
        return True
    lower = str(exc).lower()
    return any(
        tok in lower
        for tok in ("1011", "1006", "keepalive", "ping timeout", "no close frame", "connection reset")
    )


def _extract_upstream_error_message(event: dict[str, Any]) -> str:
    err = event.get("error")
    if isinstance(err, dict):
        msg = err.get("message") or err.get("code") or json.dumps(err, ensure_ascii=False)
        code = err.get("code")
        if code and str(code) not in str(msg):
            return f"{code}: {msg}"
        return str(msg)
    if isinstance(err, str) and err.strip():
        return err.strip()
    return "OpenAI Realtime upstream error"


def _extract_text_from_item(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for p in item.get("content") or []:
        if not isinstance(p, dict):
            continue
        if p.get("type") in ("input_text", "text", "output_text"):
            t = str(p.get("text") or "").strip()
            if t:
                parts.append(t)
    return " ".join(parts).strip()


_VOICE_HALLUCINATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"我看到.{0,12}(绿垫|工作台|台面).{0,12}(有|放着|摆着|剩)"),
    re.compile(r"(绿垫上|工作台上).{0,8}有.{0,12}(一包|两包|三包|\d+\s*[包件个]|果仁|南瓜|麻花)"),
    re.compile(r"(正在|现在)开始双摄扫描"),
    re.compile(r"刚才的抓取(已经)?顺利完成"),
    re.compile(r"已(经)?(顺利)?(放入|放进|归位到|分拣到).{0,10}(左仓|中仓|右仓|[123]号仓|仓)"),
    re.compile(r"\bI see\b.{0,40}\b(on the (green )?mat|in the (left|middle|right) bin)\b", re.IGNORECASE),
    re.compile(r"\b(starting|running) (a )?(dual[- ]camera )?scan now\b", re.IGNORECASE),
)

_EXPIRED_VISION_HYDRATION_PATTERN = re.compile(
    r"(绿垫|左仓|中仓|右仓|双摄扫描|盘点|果仁酥|南瓜仁酥|小麻花|green mat|bin[- ]?0?[123]|left box|middle box|right box)",
    re.IGNORECASE,
)


def detect_voice_hallucination(text: str) -> str | None:
    """Detect when a Voice Front-End fabricates vision/scan/pick claims without a verified backend VLM event."""
    clean = (text or "").strip()
    if not clean:
        return None
    for pat in _VOICE_HALLUCINATION_PATTERNS:
        m = pat.search(clean)
        if m:
            return m.group(0)
    return None


def tag_hydration_message_if_expired(role: str, text: str) -> str:
    clean = (text or "").strip()
    if not clean:
        return ""
    if role == "assistant" and _EXPIRED_VISION_HYDRATION_PATTERN.search(clean):
        if not clean.startswith("[HISTORICAL_EXPIRED_CONTEXT]"):
            return f"[HISTORICAL_EXPIRED_CONTEXT — DO NOT TREAT AS CURRENT BENCH STATE] {clean}"
    return clean


@dataclass
class RealtimeRelaySession:
    """Stateful bidirectional OpenAI Realtime GA thin Voice Front-End relay (ZERO direct physical/VLM tools)."""

    settings: AppRuntimeSettings
    robot_worker: Any
    tool_executor: ToolExecutor
    conversation_hub: UnifiedConversationHub | None = None
    settings_store: SettingsStore | None = None
    harness: Any | None = None
    debug_tracer: Any | None = None
    run_recorder: Any | None = None
    session_id: str = "default"
    billing: RealtimeBillingTracker = field(init=False)
    active_assistant_item_id: str | None = None
    active_assistant_has_audio: bool = False
    active_assistant_audio_bytes: int = 0
    active_assistant_audio_ms: int = 0
    active_assistant_audio_done: bool = False
    playback_in_progress: bool = False
    active_response_id: str | None = None
    last_audio_end_ms: int = 0
    image_item_ids: list[str] = field(default_factory=list)
    budget_warned: bool = False
    budget_exceeded: bool = False
    rotation_count: int = 0
    _pending_tool_calls: set[str] = field(default_factory=set)
    _needs_followup_response: bool = False
    _response_had_non_silent_tool: bool = False
    _response_had_silent_tool: bool = False
    _response_produced_audio: bool = False
    _response_emitted_expression: bool = False
    _response_create_in_flight: bool = False
    _consecutive_silent_only_followups: int = 0
    _narrating_verified_completion: bool = False
    _last_verified_completion_monotonic: float = 0.0
    _tool_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    _recorded_assistant_items: set[str] = field(default_factory=set)
    _tag_parser: StreamingExpressionTagParser = field(
        default_factory=StreamingExpressionTagParser
    )

    def __post_init__(self) -> None:
        self.billing = RealtimeBillingTracker(model=self.settings.realtime_model)

    def _live_settings(self) -> AppRuntimeSettings:
        return self.settings_store.get() if self.settings_store is not None else self.settings

    def _compile_harness_bundle(self, *, drift_reinforcement: bool = False) -> Any | None:
        if self.harness is None or self.settings_store is None:
            return None
        return self.harness.compile_prompt(
            self.settings_store,
            self.robot_worker,
            target="openai_realtime",
            drift_reinforcement=drift_reinforcement,
        )

    def _build_instructions(self) -> str:
        bundle = self._compile_harness_bundle()
        if bundle is not None:
            return str(bundle.instructions)
        live = self._live_settings()
        return build_alice_realtime_instructions(
            self.robot_worker.inventory,
            language=live.language,
        )

    def _build_tools(self) -> list[dict[str, Any]]:
        bundle = self._compile_harness_bundle()
        if bundle is not None:
            return list(bundle.tools)
        return self.tool_executor.realtime_tools()

    def _clamp_audio_end_ms(self, requested_ms: int) -> int:
        ms = max(0, int(requested_ms))
        if self.active_assistant_audio_ms > 0:
            return min(ms, self.active_assistant_audio_ms)
        return ms

    def _reset_playback_state(self) -> None:
        self.active_assistant_item_id = None
        self.active_assistant_has_audio = False
        self.active_assistant_audio_bytes = 0
        self.active_assistant_audio_ms = 0
        self.active_assistant_audio_done = False
        self.playback_in_progress = False
        self.last_audio_end_ms = 0

    def _reset_response_tool_state(self) -> None:
        self._needs_followup_response = False
        self._response_had_non_silent_tool = False
        self._response_had_silent_tool = False
        self._response_produced_audio = False
        self._response_emitted_expression = False

    def reset_for_rotation(self) -> None:
        self.active_response_id = None
        self._response_create_in_flight = False
        self._consecutive_silent_only_followups = 0
        self.image_item_ids.clear()
        self._reset_playback_state()
        self._reset_response_tool_state()
        self._tag_parser.reset()

    async def hydrate_upstream(
        self,
        send_upstream: Callable[[dict[str, Any]], Awaitable[None]],
        send_client: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        *,
        max_turns: int = DEFAULT_HYDRATION_MAX_TURNS,
    ) -> int:
        """Inject clean text-only prior turns from UnifiedConversationHub (zero tool_calls)."""
        if self.conversation_hub is None:
            return 0
        msgs = self.conversation_hub.get_hydration_messages(
            self.session_id, max_turns=max_turns
        )
        if not msgs:
            return 0
        for m in msgs:
            role = m["role"]
            content_type = "input_text" if role == "user" else "output_text"
            safe_text = tag_hydration_message_if_expired(role, m["content"])
            await send_upstream(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": role,
                        "content": [{"type": content_type, "text": safe_text}],
                    },
                }
            )
        if send_client is not None:
            await send_client(
                {
                    "type": "relay.hydrated",
                    "session_id": self.session_id,
                    "message_count": len(msgs),
                }
            )
        return len(msgs)

    async def _maybe_trigger_followup(
        self, send_upstream: Callable[[dict[str, Any]], Awaitable[None]]
    ) -> None:
        if (
            self.budget_exceeded
            or self._pending_tool_calls
            or self.active_response_id is not None
            or self._response_create_in_flight
        ):
            return
        non_silent = self._response_had_non_silent_tool
        silent_only = (
            not non_silent
            and self._response_had_silent_tool
            and not self._response_produced_audio
        )
        self._needs_followup_response = False
        self._response_had_non_silent_tool = False
        self._response_had_silent_tool = False
        if non_silent:
            self._consecutive_silent_only_followups = 0
            self._response_create_in_flight = True
            await send_upstream({"type": "response.create"})
        elif silent_only:
            if self._consecutive_silent_only_followups >= 2:
                return
            self._consecutive_silent_only_followups += 1
            self._response_create_in_flight = True
            await send_upstream({"type": "response.create"})

    async def trigger_greeting(
        self,
        send_upstream: Callable[[dict[str, Any]], Awaitable[None]],
        send_client: Callable[[dict[str, Any]], Awaitable[None]],
        *,
        guest_name: str | None = None,
        custom_prompt: str | None = None,
    ) -> None:
        if self.budget_exceeded:
            await send_client(
                {
                    "type": "relay.greeted",
                    "skipped": True,
                    "reason": "budget_exceeded",
                }
            )
            return

        # Skip duplicate greeting if this session already has conversation history in the unified hub
        if (
            self.conversation_hub is not None
            and self.conversation_hub.turn_count(self.session_id) > 0
        ):
            await send_client(
                {
                    "type": "relay.greeted",
                    "skipped": True,
                    "reason": "session_has_history",
                }
            )
            return

        if self.active_response_id is not None or self._response_create_in_flight:
            await send_client(
                {
                    "type": "relay.greeted",
                    "skipped": True,
                    "reason": "response_active",
                }
            )
            return

        self._response_create_in_flight = True
        self._consecutive_silent_only_followups = 0
        await self.robot_worker.set_avatar_mood("speaking")
        await send_client(build_expression_event("warm_smile", "wave"))
        self._response_emitted_expression = True

        live = self._live_settings()
        who = f"操作员「{guest_name.strip()}」" if guest_name and guest_name.strip() else "操作员"
        default_cue = (
            "The operator just entered the Cyber Sorting Factory Bay and opened voice dispatch. "
            "Greet them warmly in 1–2 concise natural English sentences as Alice, the Chief Dispatch Officer, "
            "noting Station-01 and the 3-screen monitor bay are online and ready to sort items on the green mat."
            if live.language == "en-US"
            else (
                f"现在{who}刚刚通过赛博工厂安检闸门进入分拣总控车间并接通了实时语音。"
                "请用 1–2 句干脆温暖、带一点灵动感的自然中文主动打招呼欢迎："
                "欢迎来到我的赛博分拣工厂！我是 Alice，左侧三联监控画面与 SO-101 机械臂已经就位，随时可以把绿垫上的物品精准分拣归位。"
                "严禁使用僵硬客服腔和“您”。"
            )
        )
        greet_cue = custom_prompt.strip() if custom_prompt and custom_prompt.strip() else default_cue
        base_instr = self._build_instructions()
        try:
            await send_upstream(
                {
                    "type": "response.create",
                    "response": {
                        "output_modalities": ["audio"],
                        "tool_choice": "none",
                        "instructions": f"{base_instr}\n\n【本轮开场任务】{greet_cue}",
                    },
                }
            )
        except Exception:
            self._response_create_in_flight = False
            raise
        await send_client({"type": "relay.greeted", "skipped": False})

    async def trigger_proactive_cue(
        self,
        send_upstream: Callable[[dict[str, Any]], Awaitable[None]],
        send_client: Callable[[dict[str, Any]], Awaitable[None]],
        *,
        trigger: str = "idle_banter",
        prompt: str = "",
        emotion: str | None = None,
        gesture: str | None = None,
    ) -> None:
        """Emit a non-repetitive proactive bartender remark over the live Realtime session (zero fake user bubble)."""
        if self.budget_exceeded or self.active_response_id is not None or self._response_create_in_flight:
            await send_client(
                {
                    "type": "relay.proactive_skipped",
                    "trigger": trigger,
                    "reason": "budget_exceeded" if self.budget_exceeded else "response_in_flight",
                }
            )
            return

        cue = (prompt or "").strip()
        if not cue:
            cue = (
                "操作员暂时没有发出指令，请用 1–2 句自然、温暖、有活力的口语中文做一次工位简短值守播报，"
                "提醒绿垫与三联监控状态，或邀请对方把零食放上绿垫开始分拣。严禁复读刚才说过的话。"
            )

        self._response_create_in_flight = True
        self._consecutive_silent_only_followups = 0
        await self.robot_worker.set_avatar_mood("speaking")
        await send_client(
            build_expression_event(
                emotion or "warm_smile",
                gesture or "wave",
            )
        )
        self._response_emitted_expression = True

        base_instr = self._build_instructions()
        safe_banter_guard = (
            "【严格闲聊边界】当前仅为完全静默后的轻松闲聊，绝对禁止编造或声称你看到了绿垫上的任何物品、"
            "绝对禁止声称正在扫描或完成了分拣，严禁延续任何未完成的扫描话术。"
        )
        if self.run_recorder is not None:
            self.run_recorder.record_voice_event(
                event_type="proactive_cue",
                provider="openai_realtime",
                role="system",
                text=cue,
                payload={"trigger": trigger, "session_id": self.session_id},
            )
        try:
            await send_upstream(
                {
                    "type": "response.create",
                    "response": {
                        "output_modalities": ["audio"],
                        "tool_choice": "none",
                        "instructions": f"{base_instr}\n\n{safe_banter_guard}\n【主动闲聊指令】{cue}",
                    },
                }
            )
        except Exception:
            self._response_create_in_flight = False
            raise
        await send_client({"type": "relay.proactive_sent", "trigger": trigger})

    async def narrate_verified_completion(
        self,
        send_upstream: Callable[[dict[str, Any]], Awaitable[None]],
        send_client: Callable[[dict[str, Any]], Awaitable[None]],
        event: dict[str, Any],
    ) -> None:
        """Speak ONLY the backend VLM-verified completion outcome (`station_agent_completed`)."""
        reply = str(event.get("reply") or "").strip()
        if not reply or self.budget_exceeded:
            return
        if self.active_response_id is not None or self._response_create_in_flight:
            with contextlib.suppress(Exception):
                await send_upstream({"type": "response.cancel"})
        self._response_create_in_flight = True
        self._narrating_verified_completion = True
        self._last_verified_completion_monotonic = time.monotonic()
        ok = bool(event.get("ok", True))
        await self.robot_worker.set_avatar_mood("celebrating" if ok else "warning")
        await send_client(
            build_expression_event("celebrating" if ok else "apologetic", "celebrate" if ok else "bow")
        )
        self._response_emitted_expression = True
        base_instr = self._build_instructions()
        narrate_instr = (
            f"{base_instr}\n\n【后端 VLM 核验结果播报（绝对事实）】\n"
            f"后端统一 VLM 编排大脑刚刚完成了任务（ok={ok}, rounds={event.get('react_rounds', 0)}）。\n"
            f"请严格基于以下已核验结果，用自然简洁的口语向操作员汇报（不要增删未验证的物品或动作）：\n{reply}"
        )
        try:
            await send_upstream(
                {
                    "type": "response.create",
                    "response": {
                        "output_modalities": ["audio"],
                        "tool_choice": "none",
                        "instructions": narrate_instr,
                    },
                }
            )
        except Exception:
            self._response_create_in_flight = False
            self._narrating_verified_completion = False
            raise

    async def execute_tool_call(
        self,
        name: str,
        raw_args: str,
        *,
        call_id: str | None = None,
        send_client: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Route Voice Front-End tool calls through ToolExecutor under strict `allowed_scope='voice_front'`."""
        async def _tracking_send_client(ev: dict[str, Any]) -> None:
            if ev.get("type") == "alice.expression":
                self._response_emitted_expression = True
            if send_client is not None:
                await send_client(ev)

        ctx = ToolExecutionContext(
            session_id=self.session_id,
            call_id=call_id,
            source="realtime",
            allowed_scope="voice_front",
            send_client=_tracking_send_client,
        )
        return await self.tool_executor.execute(name, raw_args, ctx)

    async def _check_budget_limits(
        self,
        send_upstream: Callable[[dict[str, Any]], Awaitable[None]],
        send_client: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        live = self._live_settings()
        warn_usd = float(live.realtime_session_warn_usd)
        max_usd = float(live.realtime_session_max_usd)
        total = round(self.billing.total_usd, 6)

        if max_usd > 0.0 and total >= max_usd and not self.budget_exceeded:
            self.budget_exceeded = True
            self.budget_warned = True
            if self.active_response_id is not None:
                with contextlib.suppress(Exception):
                    await send_upstream({"type": "response.cancel"})
                self.active_response_id = None
            # Pause upstream server VAD so OpenAI stops auto-creating paid turns
            with contextlib.suppress(Exception):
                await send_upstream(
                    {
                        "type": "session.update",
                        "session": {
                            "type": "realtime",
                            "audio": {"input": {"turn_detection": None}},
                        },
                    }
                )
            await send_client(
                {
                    "type": "relay.budget_exceeded",
                    "session_id": self.session_id,
                    "total_usd": total,
                    "max_usd": max_usd,
                    "paused": True,
                    "billing": self.billing.summary(),
                    "message": (
                        f"Realtime 语音会话已达预算上限 (${total:.4f} / ${max_usd:.2f})，"
                        "已自动暂停计费；可切换至免费本地 Kokoro 语音。"
                    ),
                }
            )
            return

        if warn_usd > 0.0 and total >= warn_usd and not self.budget_warned:
            self.budget_warned = True
            await send_client(
                {
                    "type": "relay.budget_warning",
                    "session_id": self.session_id,
                    "total_usd": total,
                    "warn_usd": warn_usd,
                    "max_usd": max_usd,
                }
            )

    async def handle_client_event(
        self,
        event: dict[str, Any],
        send_upstream: Callable[[dict[str, Any]], Awaitable[None]],
        send_client: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        ev_type = event.get("type", "")

        if ev_type == "relay.greet":
            await self.trigger_greeting(
                send_upstream,
                send_client,
                guest_name=event.get("guest_name"),
                custom_prompt=event.get("prompt"),
            )
            return

        if ev_type == "relay.proactive_cue":
            await self.trigger_proactive_cue(
                send_upstream,
                send_client,
                trigger=str(event.get("trigger") or "idle_banter"),
                prompt=str(event.get("prompt") or ""),
                emotion=event.get("emotion"),
                gesture=event.get("gesture"),
            )
            return

        # Hard budget circuit breaker pauses outbound paid audio/image/response triggers
        if self.budget_exceeded and ev_type in (
            "input_audio_buffer.append",
            "input_audio_buffer.commit",
            "image_frame",
            "response.create",
        ):
            if ev_type == "response.create":
                live_max = float(self._live_settings().realtime_session_max_usd)
                total = round(self.billing.total_usd, 6)
                await send_client(
                    {
                        "type": "relay.budget_exceeded",
                        "session_id": self.session_id,
                        "total_usd": total,
                        "max_usd": live_max,
                        "paused": True,
                        "billing": self.billing.summary(),
                        "message": (
                            f"Realtime 语音会话已达预算上限 (${total:.4f} / ${live_max:.2f})，"
                            "已自动暂停计费；可切换至免费本地 Kokoro 语音。"
                        ),
                    }
                )
            return

        if ev_type in ("barge_in", "interrupt"):
            raw_end_ms = int(event.get("audio_end_ms", self.last_audio_end_ms))
            audio_end_ms = self._clamp_audio_end_ms(raw_end_ms)
            item_id = event.get("item_id") or self.active_assistant_item_id
            if self.active_response_id is not None or event.get("force_cancel", True):
                await send_upstream({"type": "response.cancel"})
            if item_id:
                await send_upstream(
                    {
                        "type": "conversation.item.truncate",
                        "item_id": item_id,
                        "content_index": int(event.get("content_index", 0)),
                        "audio_end_ms": audio_end_ms,
                    }
                )
            self.active_response_id = None
            self._response_create_in_flight = False
            self._consecutive_silent_only_followups = 0
            self._reset_playback_state()
            self._tag_parser.reset()
            self._reset_response_tool_state()
            await self.robot_worker.set_avatar_mood("listening")
            await send_client(
                {
                    "type": "relay.interrupted",
                    "item_id": item_id,
                    "audio_end_ms": audio_end_ms,
                }
            )
            return

        if ev_type == "image_frame":
            for old_id in list(self.image_item_ids):
                await send_upstream(
                    {"type": "conversation.item.delete", "item_id": old_id}
                )
            self.image_item_ids.clear()
            image_b64 = str(event.get("image_b64") or "")
            if image_b64:
                data_url = (
                    image_b64
                    if image_b64.startswith("data:")
                    else f"data:image/jpeg;base64,{image_b64}"
                )
                await send_upstream(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_image", "image_url": data_url}
                            ],
                        },
                    }
                )
            return

        if ev_type == "playback_progress":
            self.last_audio_end_ms = max(0, int(event.get("audio_end_ms", 0)))
            if self.last_audio_end_ms > 0:
                self.playback_in_progress = True
            return

        if ev_type == "playback_done":
            if self.active_response_id is not None and not self.active_assistant_audio_done:
                return
            reported_item_id = event.get("item_id")
            if (
                reported_item_id
                and self.active_assistant_item_id
                and reported_item_id != self.active_assistant_item_id
            ):
                return
            self._reset_playback_state()
            return

        if ev_type == "conversation.item.create":
            item = event.get("item") or {}
            content = item.get("content") or []
            has_image = any(
                isinstance(part, dict) and part.get("type") == "input_image"
                for part in content
            )
            if has_image and self.image_item_ids:
                for old_id in list(self.image_item_ids):
                    await send_upstream(
                        {"type": "conversation.item.delete", "item_id": old_id}
                    )
                self.image_item_ids.clear()
            # Mirror client-injected user text into UnifiedConversationHub
            if (
                self.conversation_hub is not None
                and item.get("role") == "user"
                and item.get("type") == "message"
            ):
                user_txt = _extract_text_from_item(item)
                if user_txt:
                    self.conversation_hub.record_event(
                        self.session_id,
                        source="realtime",
                        role="user",
                        event_type="message",
                        text=user_txt,
                    )

        if ev_type == "response.create":
            self._response_create_in_flight = True
            self._consecutive_silent_only_followups = 0

        await send_upstream(event)

    async def handle_upstream_event(
        self,
        event: dict[str, Any],
        send_upstream: Callable[[dict[str, Any]], Awaitable[None]],
        send_client: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        ev_type = event.get("type", "")

        if ev_type == "response.created":
            self.active_response_id = (event.get("response") or {}).get("id")
            self._response_create_in_flight = False
            self.active_assistant_audio_done = False
            self._tag_parser.reset()
            self._reset_response_tool_state()

        elif ev_type == "error":
            self._response_create_in_flight = False

        elif ev_type == "conversation.item.input_audio_transcription.failed":
            err_obj = event.get("error") or {}
            if self.run_recorder is not None:
                self.run_recorder.record_voice_event(
                    event_type="asr_transcription_failed",
                    provider="openai_realtime",
                    role="user",
                    text="",
                    payload={"error": err_obj, "item_id": event.get("item_id")},
                )

        elif ev_type == "conversation.item.input_audio_transcription.completed":
            from factory_harness import is_asr_hallucination, is_estop_intent

            transcript = str(event.get("transcript") or "").strip()
            if is_asr_hallucination(transcript):
                if self.run_recorder is not None:
                    self.run_recorder.record_voice_event(
                        event_type="asr_filtered_hallucination",
                        provider="openai_realtime",
                        role="user",
                        text=transcript,
                        payload={"item_id": event.get("item_id")},
                    )
                with contextlib.suppress(Exception):
                    if self.active_response_id is not None:
                        await send_upstream({"type": "response.cancel"})
                return
            if transcript and self.run_recorder is not None:
                self.run_recorder.record_voice_event(
                    event_type="user_transcript",
                    provider="openai_realtime",
                    role="user",
                    text=transcript,
                    payload={"item_id": event.get("item_id")},
                )
            if transcript and is_estop_intent(transcript):
                # <1 ms privileged voice E-Stop fast-path bypassing LLM response loop
                await self.robot_worker.trigger_estop(reason="voice_estop_fastpath")
                with contextlib.suppress(Exception):
                    await send_upstream({"type": "response.cancel"})
                    await send_upstream({"type": "output_audio_buffer.clear"})
                if self.debug_tracer is not None:
                    self.debug_tracer.record(
                        kind="ws_event",
                        title="Voice E-Stop Fast-Path (OpenAI Realtime)",
                        direction="voice -> system0",
                        status="warning",
                        summary=f"语音触发紧急持位急停：{transcript}",
                        provider="openai_realtime",
                        model=self.settings.realtime_model,
                        session_id=self.session_id,
                        payload={"transcript": transcript},
                    )
                await send_client({"type": "relay.estop_fastpath", "transcript": transcript})
            if transcript and self.conversation_hub is not None:
                self.conversation_hub.record_event(
                    self.session_id,
                    source="realtime",
                    role="user",
                    event_type="message",
                    text=transcript,
                )
            if transcript and self.debug_tracer is not None:
                self.debug_tracer.record(
                    kind="ws_event",
                    title="Voice User Transcript (OpenAI Realtime)",
                    direction="user -> system2",
                    status="ok",
                    summary=transcript[:120],
                    provider="openai_realtime",
                    model=self.settings.realtime_model,
                    session_id=self.session_id,
                    payload={"role": "user", "transcript": transcript},
                )

        elif ev_type in ("conversation.item.created", "conversation.item.added"):
            item = event.get("item") or {}
            item_id = item.get("id")
            if item.get("role") == "user":
                self._consecutive_silent_only_followups = 0
            if item_id:
                if item.get("role") == "assistant" and item.get("type") == "message":
                    if self.active_assistant_item_id != item_id:
                        self.active_assistant_item_id = item_id
                        self.active_assistant_has_audio = False
                        self.active_assistant_audio_bytes = 0
                        self.active_assistant_audio_ms = 0
                        self.active_assistant_audio_done = False
                        self.last_audio_end_ms = 0
                        self.playback_in_progress = False
                content = item.get("content") or []
                if any(
                    isinstance(p, dict) and p.get("type") == "input_image"
                    for p in content
                ) and item_id not in self.image_item_ids:
                    self.image_item_ids.append(item_id)

        elif ev_type == "conversation.item.deleted":
            del_id = event.get("item_id")
            if del_id in self.image_item_ids:
                self.image_item_ids.remove(del_id)

        elif ev_type in ("response.output_audio.delta", "response.audio.delta"):
            item_id = event.get("item_id")
            if item_id and self.active_assistant_item_id != item_id:
                self.active_assistant_item_id = item_id
                self.active_assistant_audio_bytes = 0
                self.active_assistant_audio_ms = 0
                self.last_audio_end_ms = 0
            self.active_assistant_has_audio = True
            self._response_produced_audio = True
            self._consecutive_silent_only_followups = 0
            self.active_assistant_audio_done = False
            self.playback_in_progress = True
            delta_b64 = event.get("delta") or ""
            if delta_b64:
                with contextlib.suppress(Exception):
                    pcm_bytes = len(base64.b64decode(delta_b64))
                    self.active_assistant_audio_bytes += pcm_bytes
                    self.active_assistant_audio_ms = self.active_assistant_audio_bytes // 48

        elif ev_type in ("response.output_audio.done", "response.audio.done"):
            self.active_assistant_audio_done = True

        elif ev_type in (
            "response.output_audio_transcript.delta",
            "response.audio_transcript.delta",
            "response.output_text.delta",
            "response.text.delta",
        ):
            raw_delta = str(event.get("delta") or "")
            clean_delta, expr_events = self._tag_parser.feed(raw_delta)
            for expr_ev in expr_events:
                self._response_emitted_expression = True
                await send_client(expr_ev)
            if not clean_delta:
                return
            event = {**event, "delta": clean_delta}

        elif ev_type in (
            "response.output_audio_transcript.done",
            "response.audio_transcript.done",
            "response.output_text.done",
            "response.text.done",
        ):
            already_emitted = (
                self._tag_parser.emitted_any_event or self._response_emitted_expression
            )
            _, flush_events = self._tag_parser.flush()
            for expr_ev in flush_events:
                await send_client(expr_ev)
                already_emitted = True
                self._response_emitted_expression = True
            field_key = (
                "transcript"
                if "transcript" in event
                else ("text" if "text" in event else None)
            )
            if field_key is not None:
                parsed = extract_expression_tags(str(event.get(field_key) or ""))
                if not already_emitted:
                    if parsed.emotion is not None or parsed.gesture is not None:
                        self._response_emitted_expression = True
                        await send_client(
                            build_expression_event(
                                emotion=parsed.emotion or "warm_smile",
                                gesture=parsed.gesture or "none",
                            )
                        )
                    elif parsed.clean_text.strip():
                        inf_e, inf_g = infer_expression_from_text(parsed.clean_text)
                        self._response_emitted_expression = True
                        await send_client(build_expression_event(inf_e, inf_g))
                event = {**event, field_key: parsed.clean_text}
                # Mirror clean assistant reply into UnifiedConversationHub (dedup per item_id)
                if self.conversation_hub is not None and parsed.clean_text.strip():
                    item_key = str(
                        event.get("item_id")
                        or self.active_assistant_item_id
                        or f"resp:{self.active_response_id}:{parsed.clean_text[:24]}"
                    )
                    if item_key not in self._recorded_assistant_items:
                        self._recorded_assistant_items.add(item_key)
                        self.conversation_hub.record_event(
                            self.session_id,
                            source="realtime",
                            role="assistant",
                            event_type="message",
                            text=parsed.clean_text.strip(),
                        )
                        if self.run_recorder is not None:
                            self.run_recorder.record_voice_event(
                                event_type="assistant_transcript",
                                provider="openai_realtime",
                                role="assistant",
                                text=parsed.clean_text.strip(),
                                payload={
                                    "item_id": item_key,
                                    "had_bridge_tool": self._response_had_non_silent_tool,
                                    "verified_completion_narration": self._narrating_verified_completion,
                                },
                            )
                        # Hallucination Guard: flag any ungrounded vision/sort claim without a verified VLM event
                        within_verified_window = (
                            self._narrating_verified_completion
                            or (time.monotonic() - self._last_verified_completion_monotonic) < 12.0
                        )
                        if not within_verified_window and not self._response_had_non_silent_tool:
                            matched_claim = detect_voice_hallucination(parsed.clean_text.strip())
                            if matched_claim is not None:
                                guard_payload = {
                                    "provider": "openai_realtime",
                                    "matched_phrase": matched_claim,
                                    "text": parsed.clean_text.strip(),
                                    "session_id": self.session_id,
                                }
                                if self.run_recorder is not None:
                                    self.run_recorder.record_event(
                                        category="guard",
                                        event_type="hallucination_guard",
                                        summary=f"Ungrounded voice claim blocked/flagged: {matched_claim}",
                                        payload=guard_payload,
                                    )
                                if self.debug_tracer is not None:
                                    self.debug_tracer.record(
                                        kind="ws_event",
                                        title="Hallucination Guard Alert (OpenAI Realtime)",
                                        direction="voice_front -> guard",
                                        status="warning",
                                        summary=f"语音层未调用 VLM 却宣称：{matched_claim}",
                                        provider="openai_realtime",
                                        model=self.settings.realtime_model,
                                        session_id=self.session_id,
                                        payload=guard_payload,
                                    )
                                await send_client({"type": "relay.hallucination_guard", **guard_payload})
                        self._narrating_verified_completion = False
                        if self.debug_tracer is not None:
                            self.debug_tracer.record(
                                kind="ws_event",
                                title="Voice Assistant Reply (OpenAI Realtime)",
                                direction="system2 -> user",
                                status="ok",
                                summary=parsed.clean_text.strip()[:120],
                                provider="openai_realtime",
                                model=self.settings.realtime_model,
                                session_id=self.session_id,
                                payload={"role": "assistant", "text": parsed.clean_text.strip()},
                            )
                        # Inspect for language drift via core-harness and push recovery directive immediately
                        if self.harness is not None and self.settings_store is not None:
                            insp = self.harness.inspect_assistant_turn(
                                self.settings_store,
                                self.robot_worker,
                                text=parsed.clean_text.strip(),
                                target="openai_realtime",
                            )
                            if insp.drifted and insp.directive.instructions:
                                await send_upstream(
                                    {
                                        "type": "session.update",
                                        "session": {
                                            "type": "realtime",
                                            "instructions": insp.directive.instructions,
                                            "tools": insp.directive.tools or self._build_tools(),
                                        },
                                    }
                                )
                                if insp.directive.kind == "cancel_and_retry":
                                    await send_upstream({"type": "response.cancel"})
                                    await send_upstream({"type": "output_audio_buffer.clear"})
                                    if insp.directive.retry_cue:
                                        await send_upstream(
                                            {
                                                "type": "response.create",
                                                "response": {"instructions": insp.directive.retry_cue},
                                            }
                                        )

        elif ev_type == "input_audio_buffer.speech_started":
            if self.active_assistant_item_id and (
                self.active_assistant_has_audio or self.playback_in_progress
            ):
                trunc_ms = self._clamp_audio_end_ms(self.last_audio_end_ms)
                await send_upstream(
                    {
                        "type": "conversation.item.truncate",
                        "item_id": self.active_assistant_item_id,
                        "content_index": 0,
                        "audio_end_ms": trunc_ms,
                    }
                )
                self._reset_playback_state()
            self._tag_parser.reset()
            self._response_create_in_flight = False
            self._consecutive_silent_only_followups = 0
            await self.robot_worker.set_avatar_mood("listening")

        elif ev_type == "response.function_call_arguments.done":
            call_id = str(event.get("call_id") or "")
            name = str(event.get("name") or "")
            arguments = str(event.get("arguments") or "{}")
            self._pending_tool_calls.add(call_id)
            self._needs_followup_response = True
            if self.tool_executor.is_silent(name) or name in SILENT_TOOLS:
                self._response_had_silent_tool = True
            else:
                self._response_had_non_silent_tool = True

            async def _run_tool() -> None:
                try:
                    result = await self.execute_tool_call(
                        name, arguments, call_id=call_id, send_client=send_client
                    )
                    await send_client(
                        {
                            "type": "relay.tool_result",
                            "call_id": call_id,
                            "name": name,
                            "result": result,
                        }
                    )
                    await send_upstream(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "type": "function_call_output",
                                "call_id": call_id,
                                "output": json.dumps(result, ensure_ascii=False),
                            },
                        }
                    )
                finally:
                    self._pending_tool_calls.discard(call_id)
                    await self._maybe_trigger_followup(send_upstream)

            task = asyncio.create_task(_run_tool())
            self._tool_tasks.add(task)
            task.add_done_callback(self._tool_tasks.discard)

        elif ev_type == "response.done":
            self.active_response_id = None
            self._response_create_in_flight = False
            self.active_assistant_audio_done = True
            self._tag_parser.reset()
            if not self.active_assistant_has_audio:
                self._reset_playback_state()
            resp_obj = event.get("response") or {}
            resp_status = str(resp_obj.get("status") or "")
            usage = resp_obj.get("usage")
            billing_summary = self.billing.record_usage(usage)
            await send_client({"type": "relay.billing", "billing": billing_summary})
            await self._check_budget_limits(send_upstream, send_client)
            if resp_status in ("cancelled", "failed"):
                self._consecutive_silent_only_followups = 0
                self._reset_response_tool_state()
            else:
                await self._maybe_trigger_followup(send_upstream)

        await send_client(event)

    async def aclose(self) -> None:
        for t in list(self._tool_tasks):
            t.cancel()
        if self._tool_tasks:
            await asyncio.gather(*self._tool_tasks, return_exceptions=True)
        self._tool_tasks.clear()


async def _wait_for_session_updated(
    upstream_iter: Any,
    timeout_s: float,
) -> tuple[bool, list[dict[str, Any]], str | None]:
    buffered_events: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.05, float(timeout_s))

    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            return (
                False,
                buffered_events,
                f"Timed out after {timeout_s:.1f}s waiting for OpenAI Realtime session.updated acknowledgement.",
            )
        try:
            raw = await asyncio.wait_for(anext(upstream_iter), timeout=remaining)
        except asyncio.TimeoutError:
            return (
                False,
                buffered_events,
                f"Timed out after {timeout_s:.1f}s waiting for OpenAI Realtime session.updated acknowledgement.",
            )
        except StopAsyncIteration:
            return (
                False,
                buffered_events,
                "OpenAI Realtime upstream closed before acknowledging session.update.",
            )
        except Exception as exc:
            return (
                False,
                buffered_events,
                f"OpenAI Realtime upstream disconnected during handshake: {type(exc).__name__}: {exc}",
            )

        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        ev_type = ev.get("type", "")
        if ev_type == "error":
            return False, buffered_events, _extract_upstream_error_message(ev)
        if ev_type == "session.updated":
            return True, buffered_events, None
        if ev_type == "session.created":
            continue
        buffered_events.append(ev)


async def run_realtime_relay_websocket(websocket: WebSocket) -> None:
    """Full WS /ws/realtime-relay handler with hydration, 55-min silent rotation, and budget breaker."""
    await websocket.accept()
    store: SettingsStore = websocket.app.state.settings_store
    settings = store.get()
    robot_worker = websocket.app.state.robot_worker
    tool_executor: ToolExecutor = websocket.app.state.tool_executor
    conversation_hub: UnifiedConversationHub = websocket.app.state.conversation_hub

    session_id = (websocket.query_params.get("session_id") or "default").strip() or "default"
    model = websocket.query_params.get("model") or settings.realtime_model
    if model not in SUPPORTED_REALTIME_MODELS:
        await websocket.send_json(
            {
                "type": "relay.error",
                "code": "invalid_model",
                "error": f"Unsupported Realtime model '{model}'; supported: {', '.join(SUPPORTED_REALTIME_MODELS)}",
            }
        )
        await websocket.close(code=1008)
        return

    raw_voice = websocket.query_params.get("voice")
    voice = raw_voice.strip().lower() if raw_voice else settings.realtime_voice
    if voice not in SUPPORTED_REALTIME_VOICES:
        await websocket.send_json(
            {
                "type": "relay.error",
                "code": "invalid_voice",
                "error": f"Unsupported Realtime voice '{voice}'; supported: {', '.join(SUPPORTED_REALTIME_VOICES)}",
            }
        )
        await websocket.close(code=1008)
        return

    auto_greet = (websocket.query_params.get("auto_greet") or "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    eff_settings = settings.model_copy(deep=True)
    eff_settings.realtime_model = model  # type: ignore[assignment]
    eff_settings.realtime_voice = voice  # type: ignore[assignment]

    connector = getattr(
        websocket.app.state, "realtime_upstream_connector", default_upstream_connector
    )
    handshake_timeout_s = float(
        getattr(websocket.app.state, "realtime_session_update_timeout_s", 6.0)
    )
    max_session_s = float(
        getattr(websocket.app.state, "realtime_max_session_s", DEFAULT_REALTIME_MAX_SESSION_S)
    )

    try:
        api_key = (
            "test-mock-key"
            if connector is not default_upstream_connector
            else load_key_in_memory("openai")
        )
    except Exception as exc:
        await websocket.send_json({"type": "relay.error", "error": str(exc)})
        await websocket.close(code=1011)
        return

    url = f"wss://api.openai.com/v1/realtime?model={model}"
    headers = {"Authorization": f"Bearer {api_key}"}

    harness = getattr(websocket.app.state, "harness", None)
    debug_tracer = getattr(websocket.app.state, "debug_tracer", None)
    run_recorder = getattr(websocket.app.state, "run_recorder", None)
    session = RealtimeRelaySession(
        settings=eff_settings,
        robot_worker=robot_worker,
        tool_executor=tool_executor,
        conversation_hub=conversation_hub,
        settings_store=store,
        harness=harness,
        debug_tracer=debug_tracer,
        run_recorder=run_recorder,
        session_id=session_id,
    )

    upstream_ref: dict[str, Any] = {"ws": None, "iter": None}
    upstream_send_lock = asyncio.Lock()
    client_send_lock = asyncio.Lock()
    rotation_in_progress = asyncio.Event()
    old_iter_paused = asyncio.Event()
    rotation_swapped = asyncio.Event()
    reconnecting = asyncio.Event()
    max_auto_reconnects = int(
        getattr(
            websocket.app.state,
            "realtime_max_auto_reconnects",
            REALTIME_MAX_AUTO_RECONNECTS,
        )
    )
    reconnect_backoff_s = tuple(
        getattr(
            websocket.app.state,
            "realtime_reconnect_backoff_s",
            REALTIME_RECONNECT_BACKOFF_S,
        )
    )

    async def send_upstream(msg: dict[str, Any]) -> None:
        if reconnecting.is_set() and msg.get("type") == "input_audio_buffer.append":
            return
        async with upstream_send_lock:
            ws_up = upstream_ref["ws"]
            if ws_up is not None:
                try:
                    await ws_up.send(json.dumps(msg, ensure_ascii=False))
                except Exception:
                    # During transient upstream drops, swallow audio-append write errors so
                    # `_upstream_to_client` can cleanly run auto-reconnect instead of aborting t1.
                    if msg.get("type") == "input_audio_buffer.append" or reconnecting.is_set():
                        return
                    raise

    async def send_client(msg: dict[str, Any]) -> None:
        async with client_send_lock:
            await websocket.send_json(msg)

    async def _connect_and_handshake() -> tuple[Any, Any, list[dict[str, Any]], str | None]:
        ws_up = await connector(url, headers, eff_settings)
        try:
            await ws_up.send(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": build_realtime_ga_session_config(
                            eff_settings,
                            include_model=False,
                            inventory=robot_worker.inventory,
                            instructions_override=session._build_instructions(),
                            tools=session._build_tools(),
                        ),
                    },
                    ensure_ascii=False,
                )
            )
        except Exception as exc:
            with contextlib.suppress(Exception):
                await ws_up.close()
            return None, None, [], f"Failed to send Realtime session.update: {type(exc).__name__}: {exc}"

        up_iter = ws_up.__aiter__()
        acked, pre_events, err_msg = await _wait_for_session_updated(
            up_iter, handshake_timeout_s
        )
        if not acked:
            with contextlib.suppress(Exception):
                await ws_up.close()
            return None, None, pre_events, err_msg or "OpenAI Realtime session.update rejected"
        return ws_up, up_iter, pre_events, None

    try:
        ws_up, up_iter, buffered_pre_events, err_msg = await _connect_and_handshake()
    except Exception as exc:
        await send_client(
            {
                "type": "relay.error",
                "error": f"Upstream Realtime connect failed: {type(exc).__name__}: {exc}",
            }
        )
        await websocket.close(code=1011)
        return

    if ws_up is None or up_iter is None:
        await send_client(
            {
                "type": "relay.error",
                "code": "session_update_failed",
                "error": err_msg or "OpenAI Realtime session.update rejected",
            }
        )
        await websocket.close(code=1011)
        return

    upstream_ref["ws"] = ws_up
    upstream_ref["iter"] = up_iter
    state_queue: asyncio.Queue[dict[str, Any]] | None = None

    try:
        # Hydrate clean text-only prior turns when session already has history
        hydrated_count = await session.hydrate_upstream(send_upstream)

        await send_client(
            {
                "type": "relay.connected",
                "session_id": session_id,
                "model": model,
                "voice": eff_settings.realtime_voice,
                "session_updated": True,
                "hydrated_messages": hydrated_count,
            }
        )
        if hydrated_count > 0:
            await send_client(
                {
                    "type": "relay.hydrated",
                    "session_id": session_id,
                    "message_count": hydrated_count,
                }
            )

        for pre_ev in buffered_pre_events:
            await session.handle_upstream_event(pre_ev, send_upstream, send_client)

        if auto_greet:
            await session.trigger_greeting(send_upstream, send_client)

        state_queue = robot_worker.subscribe()

        async def _robot_state_watcher() -> None:
            assert state_queue is not None
            while True:
                ev = await state_queue.get()
                ev_type = ev.get("type")
                if ev_type == "harness.session_update":
                    with contextlib.suppress(Exception):
                        live_cfg = store.get()
                        bundle = session._compile_harness_bundle()
                        trans_patch: dict[str, Any] = {
                            "model": live_cfg.realtime_transcribe_model,
                            "language": (
                                ev.get("asr_language")
                                or (bundle.asr_language if bundle else "zh")
                            ),
                        }
                        patch_prompt = str(
                            ev.get("asr_prompt")
                            or (bundle.asr_prompt if bundle else "")
                            or ""
                        ).strip()
                        if patch_prompt:
                            trans_patch["prompt"] = patch_prompt
                        update_session: dict[str, Any] = {
                            "type": "realtime",
                            "instructions": ev.get("instructions") or session._build_instructions(),
                            "tools": ev.get("tools") or session._build_tools(),
                            "audio": {
                                "input": {
                                    "transcription": trans_patch,
                                }
                            },
                        }
                        await send_upstream({"type": "session.update", "session": update_session})
                    continue
                if ev_type == "station_agent_completed" and (
                    not ev.get("session_id") or ev.get("session_id") == session_id
                ):
                    with contextlib.suppress(Exception):
                        await session.narrate_verified_completion(send_upstream, send_client, ev)
                    continue
                if ev_type == "human_help_required":
                    alert_msg = str(
                        ev.get("message")
                        or "检测到机械碰撞或卡阻，已原地锁死且未松爪，请人工检查排除后再解除锁止。"
                    )
                    with contextlib.suppress(Exception):
                        await send_client(build_expression_event("alert_warning", "scan_console"))
                        await session.narrate_verified_completion(
                            send_upstream,
                            send_client,
                            {"ok": False, "reply": f"紧急提醒：{alert_msg}"},
                        )
                    continue
                if ev_type in (
                    "inventory_updated",
                    "item_completed",
                    "item_updated",
                    "rollout_completed",
                    "vla_worker_state",
                    "retract_completed",
                ):
                    with contextlib.suppress(Exception):
                        await send_upstream(
                            {
                                "type": "session.update",
                                "session": {
                                    "type": "realtime",
                                    "instructions": session._build_instructions(),
                                },
                            }
                        )
                    order_done = ev_type == "rollout_completed" or (
                        ev_type == "item_completed"
                        and bool(
                            ev.get(
                                "order_complete",
                                not any(
                                    i.status in ("queued", "observing", "dispatching", "returning_rest")
                                    for i in robot_worker.queue
                                ),
                            )
                        )
                    )
                    if order_done:
                        with contextlib.suppress(Exception):
                            await send_client(
                                build_expression_event("celebrating", "celebrate")
                            )

        async def _rotation_timer() -> None:
            if max_session_s <= 0:
                return
            connected_at = time.monotonic()
            while True:
                await asyncio.sleep(max_session_s)
                if session.budget_exceeded:
                    continue
                # Wait briefly for an active response to finish before rotating silently
                wait_deadline = time.monotonic() + min(5.0, max_session_s)
                while session.active_response_id is not None and time.monotonic() < wait_deadline:
                    await asyncio.sleep(0.05)

                elapsed = round(time.monotonic() - connected_at, 2)
                await send_client(
                    {
                        "type": "relay.rotating",
                        "session_id": session_id,
                        "reason": "max_session_duration",
                        "elapsed_s": elapsed,
                    }
                )
                try:
                    new_ws, new_iter, new_pre, rot_err = await _connect_and_handshake()
                    if new_ws is None or new_iter is None:
                        await send_client(
                            {
                                "type": "relay.error",
                                "code": "rotation_failed",
                                "error": rot_err or "Realtime rotation handshake failed",
                            }
                        )
                        return

                    # Hydrate clean history into fresh upstream connection BEFORE swap
                    async def _send_new(m: dict[str, Any]) -> None:
                        await new_ws.send(json.dumps(m, ensure_ascii=False))

                    rot_hydrated = await session.hydrate_upstream(_send_new)

                    # Pause old upstream reader cleanly BEFORE swapping to new_ws so ZERO late
                    # old_ws events can cross-talk onto new_ws and new_pre preserves strict order.
                    old_iter_paused.clear()
                    rotation_swapped.clear()
                    rotation_in_progress.set()
                    async with upstream_send_lock:
                        old_ws = upstream_ref["ws"]
                        upstream_ref["ws"] = None
                    if old_ws is not None:
                        with contextlib.suppress(Exception):
                            await old_ws.close()
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(old_iter_paused.wait(), timeout=2.0)

                    async with upstream_send_lock:
                        upstream_ref["ws"] = new_ws
                        upstream_ref["iter"] = new_iter
                        session.reset_for_rotation()
                        session.rotation_count += 1

                    connected_at = time.monotonic()
                    await send_client(
                        {
                            "type": "relay.rotated",
                            "session_id": session_id,
                            "hydrated_messages": rot_hydrated,
                            "rotation_count": session.rotation_count,
                        }
                    )
                    for pev in new_pre:
                        await session.handle_upstream_event(pev, send_upstream, send_client)
                    rotation_in_progress.clear()
                    rotation_swapped.set()
                except asyncio.CancelledError:
                    rotation_in_progress.clear()
                    rotation_swapped.set()
                    raise
                except Exception as exc:
                    rotation_in_progress.clear()
                    rotation_swapped.set()
                    await send_client(
                        {
                            "type": "relay.error",
                            "code": "rotation_failed",
                            "error": f"Realtime silent rotation failed: {type(exc).__name__}: {exc}",
                        }
                    )
                    return

        async def _client_to_upstream() -> None:
            try:
                while True:
                    raw = await websocket.receive_text()
                    try:
                        event = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        await send_client(
                            {"type": "relay.error", "error": f"Invalid client JSON: {exc}"}
                        )
                        continue
                    if not isinstance(event, dict):
                        await send_client(
                            {"type": "relay.error", "error": "Client event must be a JSON object"}
                        )
                        continue
                    await session.handle_client_event(event, send_upstream, send_client)
            except WebSocketDisconnect:
                return

        async def _recover_upstream_after_drop(drop_exc: Exception) -> bool:
            if max_auto_reconnects <= 0 or session.budget_exceeded:
                return False
            reconnecting.set()
            try:
                async with upstream_send_lock:
                    dead_ws = upstream_ref["ws"]
                    upstream_ref["ws"] = None
                    upstream_ref["iter"] = None
                if dead_ws is not None:
                    with contextlib.suppress(Exception):
                        await dead_ws.close()

                for attempt in range(1, max_auto_reconnects + 1):
                    if eff_settings.proxy_mode == "auto":
                        flip_cached_realtime_route()
                    await send_client(
                        {
                            "type": "relay.reconnecting",
                            "session_id": session_id,
                            "attempt": attempt,
                            "max_attempts": max_auto_reconnects,
                            "reason": str(drop_exc),
                        }
                    )
                    delay = (
                        reconnect_backoff_s[min(attempt - 1, len(reconnect_backoff_s) - 1)]
                        if reconnect_backoff_s
                        else 0.35
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)

                    try:
                        new_ws, new_iter, new_pre, rec_err = await _connect_and_handshake()
                    except Exception:
                        new_ws, new_iter, new_pre, rec_err = None, None, [], "connect_failed"

                    if new_ws is None or new_iter is None:
                        continue

                    async def _send_recovered(m: dict[str, Any]) -> None:
                        await new_ws.send(json.dumps(m, ensure_ascii=False))

                    rec_hydrated = await session.hydrate_upstream(_send_recovered)
                    async with upstream_send_lock:
                        upstream_ref["ws"] = new_ws
                        upstream_ref["iter"] = new_iter
                        session.reset_for_rotation()

                    await send_client(
                        {
                            "type": "relay.reconnected",
                            "session_id": session_id,
                            "attempt": attempt,
                            "hydrated_messages": rec_hydrated,
                            "route": get_cached_realtime_route() or eff_settings.proxy_mode,
                        }
                    )
                    for pev in new_pre:
                        await session.handle_upstream_event(pev, send_upstream, send_client)
                    return True
                return False
            finally:
                reconnecting.clear()

        async def _upstream_to_client() -> None:
            while True:
                cur_iter = upstream_ref["iter"]
                if cur_iter is None:
                    return
                try:
                    async for raw in cur_iter:
                        if rotation_in_progress.is_set():
                            break
                        if isinstance(raw, bytes):
                            raw = raw.decode("utf-8", errors="replace")
                        try:
                            event = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(event, dict):
                            continue
                        await session.handle_upstream_event(event, send_upstream, send_client)
                except Exception as exc:
                    if rotation_in_progress.is_set():
                        pass
                    elif _is_recoverable_upstream_error(exc):
                        recovered = await _recover_upstream_after_drop(exc)
                        if recovered:
                            continue
                        raise
                    else:
                        raise
                if rotation_in_progress.is_set():
                    old_iter_paused.set()
                    await rotation_swapped.wait()
                    continue
                return

        shutdown_event: asyncio.Event | None = getattr(
            websocket.app.state, "shutdown_event", None
        )
        t1 = asyncio.create_task(_client_to_upstream())
        t2 = asyncio.create_task(_upstream_to_client())
        t3 = asyncio.create_task(_robot_state_watcher())
        t4 = asyncio.create_task(_rotation_timer())
        wait_set: set[asyncio.Task[Any]] = {t1, t2}
        t_stop: asyncio.Task[Any] | None = None
        if shutdown_event is not None:
            t_stop = asyncio.create_task(shutdown_event.wait())
            wait_set.add(t_stop)
        done: set[asyncio.Task[Any]] = set()
        pending: set[asyncio.Task[Any]] = set(wait_set)
        try:
            done, pending = await asyncio.wait(
                wait_set, return_when=asyncio.FIRST_COMPLETED
            )
            if t_stop is not None and t_stop in done:
                with contextlib.suppress(Exception):
                    await websocket.close(code=1001)
        finally:
            t3.cancel()
            t4.cancel()
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, t3, t4, return_exceptions=True)
        for d in done:
            if d.cancelled():
                continue
            exc = d.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                with contextlib.suppress(Exception):
                    await send_client(
                        {
                            "type": "relay.error",
                            "code": "upstream_keepalive_timeout"
                            if "1011" in str(exc) or "keepalive" in str(exc).lower()
                            else "upstream_disconnected",
                            "error": _format_friendly_relay_error(exc),
                        }
                    )
    except WebSocketDisconnect:
        pass
    finally:
        if state_queue is not None:
            robot_worker.unsubscribe(state_queue)
        await session.aclose()
        with contextlib.suppress(Exception):
            if upstream_ref["ws"] is not None:
                await upstream_ref["ws"].close()
