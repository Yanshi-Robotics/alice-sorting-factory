"""Gemini 3.8 Live bidirectional WebSocket relay (BidiGenerateContent).

Capabilities:
- Connects securely from the backend using `GEMINI_API_KEY` (`x-goog-api-key` header; never
  exposed to browsers) with direct -> SOCKS5 auto-proxy failover.
- Native 16 kHz PCM16 audio input -> 24 kHz PCM16 audio output, server VAD, natural barge-in,
  live input/output transcription, and unified `ToolExecutor` function calling.
- Context window compression (`slidingWindow`) + `sessionResumption` handle tracking +
  automatic transparent reconnect on `goAway` or transient upstream drops.
- Bi-directional mirroring with `UnifiedConversationHub` (`?session_id=`), streaming
  `[emotion=...][gesture=...]` expression extraction, official-rate USD telemetry & budget
  guardrails, and graceful `shutdown_event` close (`code=1001`).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import websockets
from fastapi import WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosed

from app.core.conversation_hub import DEFAULT_HYDRATION_MAX_TURNS, UnifiedConversationHub
from app.core.expression_tags import (
    StreamingExpressionTagParser,
    build_expression_event,
    infer_expression_from_text,
)
from app.core.tool_executor import ToolExecutionContext, ToolExecutor
from app.domains.factory.domain import build_alice_realtime_instructions
from app.infra.secrets import load_key_in_memory
from app.infra.settings import (
    AppRuntimeSettings,
    GeminiLiveModel,
    SUPPORTED_GEMINI_VOICES,
    SettingsStore,
)
from app.providers.speech.openai_realtime import (
    REALTIME_RECONNECT_BACKOFF_S,
    REALTIME_WS_CLOSE_TIMEOUT_S,
    REALTIME_WS_PING_INTERVAL_S,
    REALTIME_WS_PING_TIMEOUT_S,
    detect_voice_hallucination,
    flip_cached_realtime_route,
    resolve_ordered_proxy_candidates,
    set_cached_realtime_route,
    tag_hydration_message_if_expired,
)

GEMINI_LIVE_WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)

SUPPORTED_GEMINI_LIVE_MODELS: tuple[GeminiLiveModel, ...] = (
    "gemini-3.8-live",
    "gemini-3.8-live-extended-thinking",
)

# Official Gemini Developer API Paid Tier pricing per 1M tokens (Free Tier is $0)
GEMINI_LIVE_PRICING_PER_1M: dict[str, float] = {
    "text_input": 0.75,
    "audio_input": 3.00,
    "image_input": 1.00,
    "text_output": 4.50,
    "audio_output": 12.00,
}

GEMINI_MAX_AUTO_RECONNECTS = 3


def _strip_unsupported_schema_keys(node: Any) -> Any:
    """Sanitize OpenAI JSON Schema dicts into Gemini FunctionDeclaration schema format."""
    if isinstance(node, list):
        return [_strip_unsupported_schema_keys(item) for item in node]
    if isinstance(node, dict):
        cleaned: dict[str, Any] = {}
        for k, v in node.items():
            if k in ("additionalProperties", "$schema"):
                continue
            cleaned[k] = _strip_unsupported_schema_keys(v)
        return cleaned
    return node


def convert_tools_to_gemini_declarations(
    tools: list[dict[str, Any]] | None,
    *,
    non_blocking: bool = False,
) -> list[dict[str, Any]]:
    """Convert unified ToolExecutor realtime tool schemas to Gemini `functionDeclarations`."""
    decls: list[dict[str, Any]] = []
    for tool in tools or []:
        name = str(tool.get("name") or "").strip()
        if not name:
            continue
        decl: dict[str, Any] = {
            "name": name,
            "description": str(tool.get("description") or ""),
        }
        params = tool.get("parameters")
        if isinstance(params, dict) and params:
            decl["parameters"] = _strip_unsupported_schema_keys(params)
        if non_blocking:
            decl["behavior"] = "NON_BLOCKING"
        decls.append(decl)
    return decls


def build_gemini_live_setup_message(
    settings: AppRuntimeSettings,
    *,
    instructions: str,
    tools: list[dict[str, Any]] | None = None,
    resumption_handle: str | None = None,
) -> dict[str, Any]:
    """Construct the first BidiGenerateContentSetup client message for Gemini 3.8 Live."""
    model = (
        settings.gemini_live_model
        if settings.gemini_live_model in SUPPORTED_GEMINI_LIVE_MODELS
        else "gemini-3.8-live"
    )
    voice = (
        settings.gemini_voice
        if settings.gemini_voice in SUPPORTED_GEMINI_VOICES
        else "Kore"
    )
    is_extended = model == "gemini-3.8-live-extended-thinking"

    generation_config: dict[str, Any] = {
        "responseModalities": ["AUDIO"],
        "speechConfig": {
            "voiceConfig": {
                "prebuiltVoiceConfig": {
                    "voiceName": voice,
                }
            }
        },
    }
    if is_extended:
        generation_config["thinkingConfig"] = {"thinkingLevel": "low"}

    setup: dict[str, Any] = {
        "model": f"models/{model}",
        "generationConfig": generation_config,
        "systemInstruction": {
            "parts": [{"text": instructions}],
        },
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        "contextWindowCompression": {"slidingWindow": {}},
        "sessionResumption": (
            {"handle": resumption_handle} if resumption_handle else {}
        ),
    }
    decls = convert_tools_to_gemini_declarations(tools, non_blocking=is_extended)
    if decls:
        setup["tools"] = [{"functionDeclarations": decls}]

    return {"setup": setup}


@dataclass
class GeminiLiveBillingTracker:
    """Estimated Paid-Tier USD tracker for Gemini 3.8 Live sessions (Free Tier incurs $0)."""

    model: str = "gemini-3.8-live"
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
        in_text = 0
        in_audio = 0
        in_image = 0
        for det in usage.get("promptTokensDetails") or []:
            mod = str(det.get("modality") or "").upper()
            cnt = int(det.get("tokenCount") or 0)
            if mod == "AUDIO":
                in_audio += cnt
            elif mod in ("IMAGE", "VIDEO"):
                in_image += cnt
            else:
                in_text += cnt

        out_text = 0
        out_audio = 0
        for det in usage.get("responseTokensDetails") or []:
            mod = str(det.get("modality") or "").upper()
            cnt = int(det.get("tokenCount") or 0)
            if mod == "AUDIO":
                out_audio += cnt
            else:
                out_text += cnt

        if in_text == 0 and in_audio == 0 and in_image == 0:
            in_text = int(usage.get("promptTokenCount") or 0)
        if out_text == 0 and out_audio == 0:
            out_audio = int(usage.get("responseTokenCount") or 0)

        rates = GEMINI_LIVE_PRICING_PER_1M
        turn_usd = (
            in_text * rates["text_input"]
            + in_audio * rates["audio_input"]
            + in_image * rates["image_input"]
            + out_text * rates["text_output"]
            + out_audio * rates["audio_output"]
        ) / 1_000_000.0

        self.turns += 1
        self.input_text_tokens += in_text
        self.input_audio_tokens += in_audio
        self.output_text_tokens += out_text
        self.output_audio_tokens += out_audio
        self.total_usd = round(self.total_usd + turn_usd, 6)
        return self.summary()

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
            "total_usd": round(self.total_usd, 4),
            "pricing_tier": "paid_estimate_free_tier_available",
        }


async def default_gemini_live_connector(
    url: str, headers: dict[str, str], settings: AppRuntimeSettings
):
    """Connect to Gemini Live BidiGenerateContent WSS with fast `auto` direct/SOCKS5 failover."""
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
    raise RuntimeError("No Gemini Live upstream route candidates available")


def _format_friendly_gemini_error(exc: BaseException) -> str:
    raw = str(exc) or type(exc).__name__
    lower = raw.lower()
    if "401" in lower or "403" in lower or "api key" in lower or "permission" in lower:
        return "Gemini API Key 无效或未开通 Gemini Live 权限，请检查 GEMINI_API_KEY。"
    if "429" in lower or "quota" in lower or "resource_exhausted" in lower:
        return "Gemini API 配额已达上限（429），请稍后重试或切换其他线路。"
    if "keepalive" in lower or "1011" in lower or "1006" in lower or isinstance(exc, (OSError, TimeoutError)):
        return "Gemini Live 网络连接中断（已尝试自动续连；中国大陆环境请确认代理设置正常）。"
    return raw


def _is_recoverable_gemini_error(exc: BaseException) -> bool:
    if isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
        return False
    if isinstance(exc, (ConnectionClosed, OSError, TimeoutError)):
        return True
    lower = str(exc).lower()
    return any(
        tok in lower
        for tok in ("1011", "1006", "keepalive", "ping timeout", "no close frame", "connection reset", "goaway")
    )


@dataclass
class GeminiLiveRelaySession:
    """Stateful bidirectional Gemini 3.8 Live relay with Hub mirroring, ToolExecutor, and session resumption."""

    settings: AppRuntimeSettings
    robot_worker: Any
    tool_executor: ToolExecutor
    conversation_hub: UnifiedConversationHub | None = None
    settings_store: SettingsStore | None = None
    harness: Any | None = None
    debug_tracer: Any | None = None
    run_recorder: Any | None = None
    session_id: str = "default"
    billing: GeminiLiveBillingTracker = field(init=False)
    resumption_handle: str | None = None
    reconnect_requested_reason: str | None = None
    budget_warned: bool = False
    budget_exceeded: bool = False
    _input_transcript_parts: list[str] = field(default_factory=list)
    _output_transcript_parts: list[str] = field(default_factory=list)
    _output_tag_parser: StreamingExpressionTagParser = field(
        default_factory=StreamingExpressionTagParser
    )
    _emitted_expression_this_turn: bool = False
    _hydrated_once: bool = False
    _turn_had_bridge_tool: bool = False
    _last_verified_completion_monotonic: float = 0.0

    def __post_init__(self) -> None:
        self.billing = GeminiLiveBillingTracker(model=self.settings.gemini_live_model)

    def _refresh_settings(self) -> AppRuntimeSettings:
        if self.settings_store is not None:
            self.settings = self.settings_store.get()
        return self.settings

    def _compile_harness_bundle(self, *, drift_reinforcement: bool = False) -> Any | None:
        if self.harness is None or self.settings_store is None:
            return None
        return self.harness.compile_prompt(
            self.settings_store,
            self.robot_worker,
            target="gemini_live",
            drift_reinforcement=drift_reinforcement,
        )

    def build_instructions(self) -> str:
        bundle = self._compile_harness_bundle()
        if bundle is not None:
            return str(bundle.instructions)
        live = self._refresh_settings()
        return build_alice_realtime_instructions(
            self.robot_worker.inventory if self.robot_worker is not None else None,
            language=live.language,
        )

    def build_setup_payload(self) -> dict[str, Any]:
        settings = self._refresh_settings()
        bundle = self._compile_harness_bundle()
        return build_gemini_live_setup_message(
            settings,
            instructions=str(bundle.instructions) if bundle is not None else self.build_instructions(),
            tools=list(bundle.tools) if bundle is not None else self.tool_executor.realtime_tools(),
            resumption_handle=self.resumption_handle,
        )

    async def hydrate_history_if_needed(
        self, send_upstream: Callable[[dict[str, Any]], Awaitable[None]]
    ) -> int:
        if self._hydrated_once or self.resumption_handle or self.conversation_hub is None:
            return 0
        history = self.conversation_hub.get_hydration_messages(
            self.session_id, max_turns=DEFAULT_HYDRATION_MAX_TURNS
        )
        if not history:
            self._hydrated_once = True
            return 0
        turns: list[dict[str, Any]] = []
        for msg in history:
            role = "model" if msg.get("role") == "assistant" else "user"
            text = tag_hydration_message_if_expired(str(msg.get("role") or ""), str(msg.get("content") or ""))
            if text:
                turns.append({"role": role, "parts": [{"text": text}]})
        self._hydrated_once = True
        if not turns:
            return 0
        await send_upstream({"clientContent": {"turns": turns, "turnComplete": False}})
        return len(turns)

    async def handle_client_event(
        self,
        event: dict[str, Any],
        send_upstream: Callable[[dict[str, Any]], Awaitable[None]],
        send_client: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        ev_type = str(event.get("type") or "")

        if ev_type == "gemini.audio":
            if self.budget_exceeded:
                return
            audio_b64 = str(event.get("audio") or "")
            if not audio_b64:
                return
            mime = str(event.get("mime_type") or "audio/pcm;rate=16000")
            await send_upstream(
                {"realtimeInput": {"audio": {"data": audio_b64, "mimeType": mime}}}
            )
            return

        if ev_type == "gemini.audio_end":
            await send_upstream({"realtimeInput": {"audioStreamEnd": True}})
            return

        if ev_type == "gemini.image":
            if self.budget_exceeded:
                return
            img_b64 = str(event.get("image_b64") or "")
            if not img_b64:
                return
            await send_upstream(
                {"realtimeInput": {"video": {"data": img_b64, "mimeType": "image/jpeg"}}}
            )
            return

        if ev_type == "gemini.text":
            if self.budget_exceeded:
                await send_client(
                    {
                        "type": "relay.budget_exceeded",
                        "billing": self.billing.summary(),
                        "max_usd": self.settings.realtime_session_max_usd,
                    }
                )
                return
            text = str(event.get("text") or "").strip()
            if not text:
                return
            if self.conversation_hub is not None:
                self.conversation_hub.record_event(
                    self.session_id,
                    role="user",
                    source="realtime",
                    event_type="message",
                    text=text,
                )
            await send_upstream({"realtimeInput": {"text": text}})
            return

        if ev_type in ("gemini.greet", "gemini.proactive"):
            if self.budget_exceeded:
                return
            if (
                ev_type == "gemini.greet"
                and self.conversation_hub is not None
                and self.conversation_hub.turn_count(self.session_id) > 0
            ):
                await send_client(
                    {
                        "type": "gemini.greet.skipped",
                        "reason": "session_has_history",
                    }
                )
                return
            prompt = str(event.get("prompt") or "").strip()
            if not prompt:
                return
            await send_upstream(
                {
                    "clientContent": {
                        "turns": [{"role": "user", "parts": [{"text": prompt}]}],
                        "turnComplete": True,
                    }
                }
            )
            return

    async def handle_upstream_event(
        self,
        event: dict[str, Any],
        send_upstream: Callable[[dict[str, Any]], Awaitable[None]],
        send_client: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        # 1. Setup acknowledgement
        if "setupComplete" in event:
            hydrated = await self.hydrate_history_if_needed(send_upstream)
            await send_client(
                {
                    "type": "gemini.ready",
                    "session_id": self.session_id,
                    "model": self.settings.gemini_live_model,
                    "voice": self.settings.gemini_voice,
                    "hydrated_turns": hydrated,
                    "resumed": bool(self.resumption_handle),
                }
            )
            return

        # 2. Session resumption handle updates
        resumption = event.get("sessionResumptionUpdate")
        if isinstance(resumption, dict):
            new_handle = str(resumption.get("newHandle") or "").strip()
            if new_handle and resumption.get("resumable", True):
                self.resumption_handle = new_handle

        # 3. Graceful GoAway signal (connection approaching 10-min limit -> seamless reconnect)
        go_away = event.get("goAway")
        if isinstance(go_away, dict):
            self.reconnect_requested_reason = "go_away"
            await send_client(
                {
                    "type": "gemini.reconnecting",
                    "reason": "go_away",
                    "time_left": go_away.get("timeLeft"),
                }
            )
            return

        # 4. Usage / estimated billing telemetry
        usage = event.get("usageMetadata")
        if isinstance(usage, dict):
            summary = self.billing.record_usage(usage)
            await send_client({"type": "relay.billing", "billing": summary})
            settings = self._refresh_settings()
            if (
                not self.budget_warned
                and settings.realtime_session_warn_usd > 0
                and summary["total_usd"] >= settings.realtime_session_warn_usd
            ):
                self.budget_warned = True
                await send_client(
                    {
                        "type": "relay.budget_warning",
                        "billing": summary,
                        "warn_usd": settings.realtime_session_warn_usd,
                    }
                )
            if (
                not self.budget_exceeded
                and settings.realtime_session_max_usd > 0
                and summary["total_usd"] >= settings.realtime_session_max_usd
            ):
                self.budget_exceeded = True
                await send_client(
                    {
                        "type": "relay.budget_exceeded",
                        "billing": summary,
                        "max_usd": settings.realtime_session_max_usd,
                    }
                )

        # 5. Tool / function calls -> unified ToolExecutor -> toolResponse
        tool_call = event.get("toolCall")
        if isinstance(tool_call, dict):
            fn_calls = tool_call.get("functionCalls") or []
            responses: list[dict[str, Any]] = []
            for fc in fn_calls:
                if not isinstance(fc, dict):
                    continue
                call_id = str(fc.get("id") or f"gemini_call_{int(time.time() * 1000)}")
                name = str(fc.get("name") or "").strip()
                args = fc.get("args") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                exec_res = await self.tool_executor.execute(
                    name,
                    args if isinstance(args, dict) else {},
                    ToolExecutionContext(
                        session_id=self.session_id,
                        call_id=call_id,
                        source="realtime",
                        allowed_scope="voice_front",
                        send_client=send_client,
                    ),
                )
                if name == "set_avatar_expression" and exec_res.get("ok"):
                    self._emitted_expression_this_turn = True
                elif name != "set_avatar_expression":
                    self._turn_had_bridge_tool = True
                await send_client(
                    {
                        "type": "relay.tool_result",
                        "call_id": call_id,
                        "name": name,
                        "result": exec_res,
                    }
                )
                responses.append(
                    {
                        "id": call_id,
                        "name": name,
                        "response": {"output": exec_res},
                    }
                )
            if responses:
                await send_upstream({"toolResponse": {"functionResponses": responses}})

        # 6. Server content (audio, transcriptions, interruption, turn completion)
        content = event.get("serverContent")
        if isinstance(content, dict):
            if content.get("interrupted") is True:
                self._output_transcript_parts.clear()
                self._output_tag_parser = StreamingExpressionTagParser()
                self._emitted_expression_this_turn = False
                self._turn_had_bridge_tool = False
                await send_client({"type": "gemini.interrupted"})

            in_tr = content.get("inputTranscription")
            if isinstance(in_tr, dict):
                piece = str(in_tr.get("text") or "")
                if piece:
                    self._input_transcript_parts.append(piece)
                    acc_text = "".join(self._input_transcript_parts).strip()
                    from factory_harness import is_estop_intent

                    if acc_text and is_estop_intent(acc_text) and self.robot_worker is not None:
                        await self.robot_worker.trigger_estop(reason="voice_estop_fastpath")
                        if self.debug_tracer is not None:
                            self.debug_tracer.record(
                                kind="ws_event",
                                title="Voice E-Stop Fast-Path (Gemini Live)",
                                direction="voice -> system0",
                                status="warning",
                                summary=f"语音触发紧急持位急停：{acc_text}",
                                provider="gemini_live",
                                model=self.settings.gemini_live_model,
                                session_id=self.session_id,
                                payload={"transcript": acc_text},
                            )
                        await send_client({"type": "relay.estop_fastpath", "transcript": acc_text})
                    await send_client(
                        {
                            "type": "gemini.input_transcript",
                            "delta": piece,
                            "text": acc_text,
                        }
                    )

            model_turn = content.get("modelTurn")
            if isinstance(model_turn, dict):
                for part in model_turn.get("parts") or []:
                    if not isinstance(part, dict):
                        continue
                    inline = part.get("inlineData")
                    if isinstance(inline, dict) and inline.get("data"):
                        await send_client(
                            {
                                "type": "gemini.audio",
                                "delta": str(inline["data"]),
                                "mime_type": str(
                                    inline.get("mimeType") or "audio/pcm;rate=24000"
                                ),
                            }
                        )

            out_tr = content.get("outputTranscription")
            if isinstance(out_tr, dict):
                piece = str(out_tr.get("text") or "")
                if piece:
                    clean_delta, expr_events = self._output_tag_parser.feed(piece)
                    for expr in expr_events:
                        self._emitted_expression_this_turn = True
                        await send_client(expr)
                    if clean_delta:
                        self._output_transcript_parts.append(clean_delta)
                        await send_client(
                            {
                                "type": "gemini.output_transcript",
                                "delta": clean_delta,
                                "text": "".join(self._output_transcript_parts).strip(),
                            }
                        )

            turn_done = bool(content.get("turnComplete")) or (
                str(event.get("interactionStatus") or "").upper() == "IDLE"
            )
            if turn_done:
                tail, tail_exprs = self._output_tag_parser.flush()
                for expr in tail_exprs:
                    self._emitted_expression_this_turn = True
                    await send_client(expr)
                if tail:
                    self._output_transcript_parts.append(tail)
                user_text = "".join(self._input_transcript_parts).strip()
                alice_text = "".join(self._output_transcript_parts).strip()
                self._input_transcript_parts.clear()
                self._output_transcript_parts.clear()
                self._output_tag_parser = StreamingExpressionTagParser()

                if user_text and self.conversation_hub is not None:
                    self.conversation_hub.record_event(
                        self.session_id,
                        role="user",
                        source="realtime",
                        event_type="message",
                        text=user_text,
                    )
                if user_text and self.debug_tracer is not None:
                    self.debug_tracer.record(
                        kind="ws_event",
                        title="Voice User Transcript (Gemini Live)",
                        direction="user -> system2",
                        status="ok",
                        summary=user_text[:120],
                        provider="gemini_live",
                        model=self.settings.gemini_live_model,
                        session_id=self.session_id,
                        payload={"role": "user", "transcript": user_text},
                    )
                if alice_text:
                    if not self._emitted_expression_this_turn:
                        inferred_emo, inferred_gest = infer_expression_from_text(alice_text)
                        await send_client(
                            build_expression_event(inferred_emo, inferred_gest)
                        )
                    if self.conversation_hub is not None:
                        self.conversation_hub.record_event(
                            self.session_id,
                            role="assistant",
                            source="realtime",
                            event_type="message",
                            text=alice_text,
                        )
                    if self.run_recorder is not None:
                        self.run_recorder.record_voice_event(
                            event_type="assistant_transcript",
                            provider="gemini_live",
                            role="assistant",
                            text=alice_text,
                            payload={"had_bridge_tool": self._turn_had_bridge_tool},
                        )
                    within_verified = (time.monotonic() - self._last_verified_completion_monotonic) < 12.0
                    if not within_verified and not self._turn_had_bridge_tool:
                        matched = detect_voice_hallucination(alice_text)
                        if matched is not None:
                            guard_payload = {
                                "provider": "gemini_live",
                                "matched_phrase": matched,
                                "text": alice_text,
                                "session_id": self.session_id,
                            }
                            if self.run_recorder is not None:
                                self.run_recorder.record_event(
                                    category="guard",
                                    event_type="hallucination_guard",
                                    summary=f"Ungrounded Gemini Live claim flagged: {matched}",
                                    payload=guard_payload,
                                )
                            await send_client({"type": "relay.hallucination_guard", **guard_payload})
                    if self.debug_tracer is not None:
                        self.debug_tracer.record(
                            kind="ws_event",
                            title="Voice Assistant Reply (Gemini Live)",
                            direction="system2 -> user",
                            status="ok",
                            summary=alice_text[:120],
                            provider="gemini_live",
                            model=self.settings.gemini_live_model,
                            session_id=self.session_id,
                            payload={"role": "assistant", "text": alice_text},
                        )
                    if self.harness is not None and self.settings_store is not None:
                        insp = self.harness.inspect_assistant_turn(
                            self.settings_store,
                            self.robot_worker,
                            text=alice_text,
                            target="gemini_live",
                        )
                        if insp.drifted:
                            self.reconnect_requested_reason = "language_drift"
                self._emitted_expression_this_turn = False
                self._turn_had_bridge_tool = False
                await send_client(
                    {
                        "type": "gemini.turn_complete",
                        "user_text": user_text,
                        "alice_text": alice_text,
                    }
                )


async def run_gemini_live_relay_websocket(websocket: WebSocket) -> None:
    """FastAPI WebSocket endpoint `/ws/gemini-live-relay` bridging browser <-> Gemini 3.8 Live."""
    await websocket.accept()
    store: SettingsStore = websocket.app.state.settings_store
    robot_worker = websocket.app.state.robot_worker
    tool_executor: ToolExecutor = websocket.app.state.tool_executor
    conversation_hub: UnifiedConversationHub | None = getattr(
        websocket.app.state, "conversation_hub", None
    )
    shutdown_event: asyncio.Event | None = getattr(
        websocket.app.state, "shutdown_event", None
    )
    connector = getattr(
        websocket.app.state, "gemini_live_connector", default_gemini_live_connector
    )

    session_id = (websocket.query_params.get("session_id") or "default").strip() or "default"
    settings = store.get()

    try:
        api_key = load_key_in_memory("gemini")
    except (FileNotFoundError, ValueError) as exc:
        await websocket.send_json(
            {
                "type": "gemini.error",
                "code": "missing_api_key",
                "error": str(exc),
            }
        )
        await websocket.close(code=1011)
        return

    harness = getattr(websocket.app.state, "harness", None)
    debug_tracer = getattr(websocket.app.state, "debug_tracer", None)
    run_recorder = getattr(websocket.app.state, "run_recorder", None)
    session = GeminiLiveRelaySession(
        settings=settings,
        robot_worker=robot_worker,
        tool_executor=tool_executor,
        conversation_hub=conversation_hub,
        settings_store=store,
        harness=harness,
        debug_tracer=debug_tracer,
        run_recorder=run_recorder,
        session_id=session_id,
    )

    client_send_lock = asyncio.Lock()

    async def send_client(payload: dict[str, Any]) -> None:
        async with client_send_lock:
            await websocket.send_json(payload)

    headers = {"x-goog-api-key": api_key}
    reconnect_attempts = 0

    while True:
        if shutdown_event is not None and shutdown_event.is_set():
            with contextlib.suppress(Exception):
                await websocket.close(code=1001)
            return

        session.reconnect_requested_reason = None
        try:
            upstream = await connector(GEMINI_LIVE_WS_URL, headers, store.get())
        except Exception as exc:
            if reconnect_attempts < GEMINI_MAX_AUTO_RECONNECTS and _is_recoverable_gemini_error(exc):
                reconnect_attempts += 1
                flip_cached_realtime_route()
                backoff = REALTIME_RECONNECT_BACKOFF_S[
                    min(reconnect_attempts - 1, len(REALTIME_RECONNECT_BACKOFF_S) - 1)
                ]
                await asyncio.sleep(backoff)
                continue
            await send_client(
                {
                    "type": "gemini.error",
                    "code": "upstream_connect_failed",
                    "error": _format_friendly_gemini_error(exc),
                }
            )
            with contextlib.suppress(Exception):
                await websocket.close(code=1011)
            return

        upstream_send_lock = asyncio.Lock()

        async def send_upstream(payload: dict[str, Any]) -> None:
            async with upstream_send_lock:
                await upstream.send(json.dumps(payload, ensure_ascii=False))

        client_disconnected = False
        try:
            await send_upstream(session.build_setup_payload())

            async def _pump_client() -> None:
                nonlocal client_disconnected
                while True:
                    raw = await websocket.receive_text()
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(msg, dict):
                        await session.handle_client_event(
                            msg, send_upstream, send_client
                        )

            async def _pump_upstream() -> None:
                async for raw in upstream:
                    if isinstance(raw, (bytes, bytearray)):
                        raw_txt = raw.decode("utf-8", errors="ignore")
                    else:
                        raw_txt = str(raw)
                    try:
                        msg = json.loads(raw_txt)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(msg, dict):
                        await session.handle_upstream_event(
                            msg, send_upstream, send_client
                        )
                        if session.reconnect_requested_reason is not None:
                            return

            state_queue = robot_worker.subscribe() if robot_worker is not None else None

            async def _watch_state_updates() -> None:
                if state_queue is None:
                    await asyncio.Future()
                while True:
                    ev = await state_queue.get()
                    if ev.get("type") == "station_agent_completed" and (
                        not ev.get("session_id") or ev.get("session_id") == session_id
                    ):
                        reply_txt = str(ev.get("reply") or "").strip()
                        if reply_txt and not session.budget_exceeded:
                            session._last_verified_completion_monotonic = time.monotonic()
                            with contextlib.suppress(Exception):
                                await send_upstream(
                                    {
                                        "clientContent": {
                                            "turns": [
                                                {
                                                    "role": "user",
                                                    "parts": [
                                                        {
                                                            "text": (
                                                                f"【后端 VLM 核验结果，请严格据此口头向操作员简洁汇报，不要增删内容】{reply_txt}"
                                                            )
                                                        }
                                                    ],
                                                }
                                            ],
                                            "turnComplete": True,
                                        }
                                    }
                                )
                        continue
                    if ev.get("type") == "human_help_required":
                        alert_msg = str(
                            ev.get("message")
                            or "检测到机械碰撞或卡阻，已原地锁死且未松爪，请人工检查排除后再解除锁止。"
                        )
                        if not session.budget_exceeded:
                            with contextlib.suppress(Exception):
                                await send_upstream(
                                    {
                                        "clientContent": {
                                            "turns": [
                                                {
                                                    "role": "user",
                                                    "parts": [
                                                        {
                                                            "text": (
                                                                f"【紧急安全告警，请立即用简短自然的语气提醒操作员人工介入】{alert_msg}"
                                                            )
                                                        }
                                                    ],
                                                }
                                            ],
                                            "turnComplete": True,
                                        }
                                    }
                                )
                        continue
                    if ev.get("type") == "harness.session_update":
                        session.reconnect_requested_reason = "harness_update"
                        await send_client(
                            {
                                "type": "gemini.reconnecting",
                                "reason": "harness_update",
                            }
                        )
                        return

            tasks: set[asyncio.Task[Any]] = {
                asyncio.create_task(_pump_client()),
                asyncio.create_task(_pump_upstream()),
                asyncio.create_task(_watch_state_updates()),
            }
            stop_task: asyncio.Task[Any] | None = None
            if shutdown_event is not None:
                stop_task = asyncio.create_task(shutdown_event.wait())
                tasks.add(stop_task)

            try:
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                if state_queue is not None and robot_worker is not None:
                    robot_worker.unsubscribe(state_queue)
            for p in pending:
                p.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await p

            if stop_task is not None and stop_task in done:
                with contextlib.suppress(Exception):
                    await websocket.close(code=1001)
                return

            exc_raised: BaseException | None = None
            for d in done:
                err = d.exception()
                if err is not None:
                    exc_raised = err
                    break

            if isinstance(exc_raised, WebSocketDisconnect):
                client_disconnected = True
                return

            if session.reconnect_requested_reason in ("go_away", "harness_update", "language_drift"):
                reconnect_attempts = 0
                if session.reconnect_requested_reason in ("harness_update", "language_drift"):
                    # Drop old resumption handle so Gemini applies the fresh systemInstruction language lock cleanly
                    session.resumption_handle = None
                    session._hydrated_once = False
                continue

            if exc_raised is not None:
                if (
                    reconnect_attempts < GEMINI_MAX_AUTO_RECONNECTS
                    and _is_recoverable_gemini_error(exc_raised)
                ):
                    reconnect_attempts += 1
                    flip_cached_realtime_route()
                    with contextlib.suppress(Exception):
                        await send_client(
                            {
                                "type": "gemini.reconnecting",
                                "reason": "upstream_drop",
                                "attempt": reconnect_attempts,
                            }
                        )
                    backoff = REALTIME_RECONNECT_BACKOFF_S[
                        min(reconnect_attempts - 1, len(REALTIME_RECONNECT_BACKOFF_S) - 1)
                    ]
                    await asyncio.sleep(backoff)
                    continue
                with contextlib.suppress(Exception):
                    await send_client(
                        {
                            "type": "gemini.error",
                            "code": "upstream_error",
                            "error": _format_friendly_gemini_error(exc_raised),
                        }
                    )
                with contextlib.suppress(Exception):
                    await websocket.close(code=1011)
                return
            return
        except WebSocketDisconnect:
            client_disconnected = True
            return
        finally:
            with contextlib.suppress(Exception):
                await upstream.close()
        if client_disconnected:
            return
