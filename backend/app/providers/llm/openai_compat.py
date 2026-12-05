"""Unified streaming SSE + native Tool Calling LLM provider (DeepSeek, OpenAI, Ollama native /api/chat).

Key guarantees:
- True SSE (`stream=True`) + native Function Calling for DeepSeek & OpenAI, and NDJSON streaming
  for Ollama native `POST /api/chat` (NEVER `/v1/chat/completions`, honoring `think: false`,
  `keep_alive`, and VRAM-clamped `options.num_gpu`).
- Direct -> SOCKS5 transport-only failover: NEVER retries HTTP 200 parse errors or mid-stream faults
  over a second paid request.
- Clean compatibility facades (`OllamaNativeLLMPlugin`, `CloudLLMPlugin`) for direct callers & unit tests.
"""
from __future__ import annotations

import asyncio
import functools
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.core.conversation_hub import MAX_HISTORY_MESSAGES, TurnCancelledError
from app.domains.factory.domain import ALICE_DIALOGUE_SCHEMA
from app.domains.factory.domain import build_alice_realtime_instructions
ALICE_LOCAL_SYSTEM_PROMPT = build_alice_realtime_instructions()
from app.infra.secrets import load_key_in_memory, record_working_proxy, resolve_proxy_candidates
from app.infra.settings import AppRuntimeSettings, effective_ollama_num_ctx, effective_ollama_num_gpu
from .base import StreamDelta


def parse_llm_json(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON object from LLM text, recovering cleanly from markdown fences or preambles."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            cleaned = "\n".join(
                lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
            ).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        brace_idx = cleaned.find("{")
        if brace_idx == -1:
            raise
        decoder = json.JSONDecoder()
        parsed, _ = decoder.raw_decode(cleaned[brace_idx:])
    if not isinstance(parsed, dict):
        raise ValueError("LLM output must be a JSON object")
    return parsed


def _is_openai_reasoning_model(model: str) -> bool:
    low = (model or "").strip().lower()
    return low.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def normalize_openai_reasoning_effort(model: str, requested: str | None) -> str:
    """Clamp requested reasoning effort to values supported by the target OpenAI model.

    Empirical OpenAI API constraint:
    - `gpt-6*` (gpt-6.2-sol / gpt-6.2-astra) and `o1`/`o3`/`o4` reject `none`; minimum is `low`.
    - `gpt-5.4` supports `none`, `low`, `medium`, `high`.
    """
    eff = (requested or "low").strip().lower()
    if eff not in ("none", "low", "medium", "high", "xhigh"):
        eff = "low"
    low_model = (model or "").strip().lower()
    if low_model.startswith(("gpt-6", "o1", "o3", "o4")) and eff == "none":
        return "low"
    return eff


def _resolve_cloud_model(
    provider: str,
    configured_model: str,
    model_override: str | None,
    *,
    settings: AppRuntimeSettings | None = None,
) -> str:
    if model_override and model_override.strip():
        return model_override.strip()
    if provider == "openai":
        preferred = (settings.openai_chat_model if settings is not None else "").strip()
        if preferred:
            return preferred
        clean = (configured_model or "").strip()
        if not clean or clean.lower().startswith(("deepseek", "gemini")):
            return "gpt-6.2-sol"
        return clean
    if provider == "gemini":
        preferred = (settings.gemini_chat_model if settings is not None else "").strip()
        if preferred:
            return preferred
        clean = (configured_model or "").strip()
        if clean.lower().startswith("gemini"):
            return clean
        return "gemini-3.8-flash"
    if provider == "deepseek":
        clean = (configured_model or "").strip()
        if not clean or not clean.lower().startswith("deepseek"):
            return "deepseek-flash"
        return clean
    return (configured_model or "").strip() or "deepseek-flash"


def _to_responses_tools(chat_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in chat_tools:
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = t["function"]
            out.append(
                {
                    "type": "function",
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        else:
            out.append(t)
    return out


def _messages_to_ollama_native(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI chat messages (multimodal `image_url`, string `tool_calls.arguments`, `None` content) to Ollama `/api/chat`."""
    out: list[dict[str, Any]] = []
    for m in messages:
        cloned = dict(m)
        content = cloned.get("content")
        if isinstance(content, list):
            text_parts: list[str] = []
            images: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = str(part.get("type") or "")
                if ptype in ("text", "input_text"):
                    t = str(part.get("text") or "").strip()
                    if t:
                        text_parts.append(t)
                elif ptype in ("image_url", "input_image"):
                    raw_url = part.get("image_url")
                    url_str = str(raw_url.get("url") if isinstance(raw_url, dict) else (raw_url or ""))
                    if url_str.startswith("data:") and ";base64," in url_str:
                        images.append(url_str.split(";base64,", 1)[1])
                    elif url_str:
                        images.append(url_str)
            cloned["content"] = "\n".join(text_parts)
            if images:
                cloned["images"] = images
        elif content is None:
            cloned["content"] = ""
        else:
            cloned["content"] = str(content)

        # Ollama Go API requires assistant.tool_calls[].function.arguments to be a JSON object (dict), NEVER a JSON string!
        raw_tcs = cloned.get("tool_calls")
        if isinstance(raw_tcs, list):
            norm_tcs: list[dict[str, Any]] = []
            for tc in raw_tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    args_dict = dict(raw_args)
                elif isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                        args_dict = parsed if isinstance(parsed, dict) else {}
                    except Exception:
                        args_dict = {}
                else:
                    args_dict = {}
                norm_tcs.append(
                    {
                        "type": "function",
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": args_dict,
                        },
                    }
                )
            cloned["tool_calls"] = norm_tcs

        # Ollama role="tool" expects string content and optional tool_name (drop OpenAI-only tool_call_id if empty)
        if cloned.get("role") == "tool" and cloned.get("name") and "tool_name" not in cloned:
            cloned["tool_name"] = str(cloned["name"])
        out.append(cloned)
    return out


def _messages_to_responses_input(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert OpenAI Chat messages (including multimodal `image_url`, `tool_calls`, `role='tool'`) to Responses API input."""
    instructions_parts: list[str] = []
    items: list[dict[str, Any]] = []
    for m in messages:
        role = str(m.get("role") or "")
        if role == "system":
            txt = str(m.get("content") or "").strip()
            if txt:
                instructions_parts.append(txt)
        elif role == "user":
            raw_c = m.get("content")
            if isinstance(raw_c, list):
                converted_parts: list[dict[str, Any]] = []
                for part in raw_c:
                    if not isinstance(part, dict):
                        continue
                    ptype = str(part.get("type") or "")
                    if ptype in ("text", "input_text"):
                        converted_parts.append({"type": "input_text", "text": str(part.get("text") or "")})
                    elif ptype in ("image_url", "input_image"):
                        img_obj = part.get("image_url")
                        if isinstance(img_obj, dict):
                            img_item: dict[str, Any] = {"type": "input_image", "image_url": str(img_obj.get("url") or "")}
                            if img_obj.get("detail"):
                                img_item["detail"] = str(img_obj["detail"])
                            converted_parts.append(img_item)
                        elif isinstance(img_obj, str) and img_obj:
                            converted_parts.append({"type": "input_image", "image_url": img_obj})
                items.append({"role": "user", "content": converted_parts})
            else:
                items.append({"role": "user", "content": str(raw_c or "")})
        elif role == "assistant":
            txt = str(m.get("content") or "").strip()
            if txt:
                items.append({"role": "assistant", "content": txt})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": str(tc.get("id") or ""),
                        "name": str(fn.get("name") or ""),
                        "arguments": str(fn.get("arguments") or "{}"),
                    }
                )
        elif role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": str(m.get("tool_call_id") or ""),
                    "output": str(m.get("content") or "{}"),
                }
            )
    instructions = "\n\n".join(instructions_parts) if instructions_parts else None
    return instructions, items


def _cloud_chat_endpoint(provider: str) -> str:
    if provider == "deepseek":
        return "https://api.deepseek.com/chat/completions"
    if provider == "gemini":
        return "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    return "https://api.openai.com/v1/chat/completions"


def _default_provider_for_tier(settings: AppRuntimeSettings) -> str:
    if settings.voice_tier == "cloud_realtime":
        return "openai"
    if settings.voice_tier == "gemini_live":
        return "gemini"
    if settings.voice_tier == "hybrid_balanced":
        return "deepseek"
    return "ollama"


def _with_system_prompt(
    messages: list[dict[str, Any]], system_prompt: str | None
) -> list[dict[str, Any]]:
    if not system_prompt or not messages:
        return messages
    if messages[0].get("role") == "system":
        return [{"role": "system", "content": system_prompt}, *messages[1:]]
    return [{"role": "system", "content": system_prompt}, *messages]


class OpenAICompatLLMProvider:
    """Unified streaming + structured LLM client covering DeepSeek, OpenAI, and Ollama native."""

    def __init__(self, client_factory: Any = httpx.AsyncClient) -> None:
        self._client_factory = client_factory

    def supports_streaming(self) -> bool:
        target = self._client_factory
        while isinstance(target, functools.partial):
            target = target.func
        if getattr(target, "supports_streaming", False):
            return True
        return callable(getattr(target, "stream", None))

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        settings: AppRuntimeSettings,
        *,
        provider: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        parallel_tool_calls: bool | None = None,
        json_schema: dict[str, Any] | None = None,
        json_system_prompt: str | None = None,
        temperature: float = 0.75,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamDelta]:
        eff_provider = provider or _default_provider_for_tier(settings)
        if eff_provider == "ollama":
            async for delta in self._stream_ollama(
                messages,
                settings,
                model_override=model,
                tools=tools,
                json_schema=json_schema,
                json_system_prompt=json_system_prompt,
                cancel_event=cancel_event,
            ):
                yield delta
            return

        async for delta in self._stream_cloud(
            messages,
            settings,
            provider=eff_provider,
            model_override=model,
            reasoning_effort=reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            json_schema=json_schema,
            json_system_prompt=json_system_prompt,
            temperature=temperature,
            cancel_event=cancel_event,
        ):
            yield delta

    async def _stream_ollama(
        self,
        messages: list[dict[str, Any]],
        settings: AppRuntimeSettings,
        *,
        model_override: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        json_system_prompt: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamDelta]:
        url = f"{settings.ollama.base_url.rstrip('/')}/api/chat"
        eff_model = (model_override or "").strip() or settings.ollama.chat_model
        eff_num_gpu, num_gpu_clamped = effective_ollama_num_gpu(settings)
        eff_num_ctx, num_ctx_clamped, num_ctx_clamp_reason = effective_ollama_num_ctx(
            settings, model=eff_model
        )
        t0 = time.monotonic()

        try:
            cm = self._client_factory(timeout=60.0, trust_env=False)
        except TypeError:
            cm = self._client_factory(timeout=60.0)
        async with cm as client:
            can_stream = callable(getattr(client, "stream", None))
            eff_messages = _messages_to_ollama_native(
                messages
                if can_stream
                else _with_system_prompt(messages, json_system_prompt)
            )
            ol_options: dict[str, Any] = {
                "num_ctx": eff_num_ctx,
                "temperature": settings.ollama.temperature,
            }
            if eff_num_gpu >= 0:
                ol_options["num_gpu"] = eff_num_gpu
            payload: dict[str, Any] = {
                "model": eff_model,
                "messages": eff_messages,
                "stream": bool(can_stream),
                "keep_alive": settings.ollama.keep_alive,
                "options": ol_options,
            }
            if "instruct" not in eff_model.lower():
                payload["think"] = not settings.ollama.disable_thinking
            if can_stream and tools:
                payload["tools"] = tools
            elif not can_stream and json_schema is not None:
                payload["format"] = json_schema

            if can_stream:
                ollama_usage: dict[str, int] = {}

                async def _run_ollama_stream(req_payload: dict[str, Any]):
                    async with client.stream("POST", url, json=req_payload) as resp:
                        if resp.status_code != 200:
                            body_txt = (await resp.aread()).decode("utf-8", errors="replace")[:240]
                            yield ("error", resp.status_code, body_txt)
                            return
                        tc_idx = 0
                        async for raw_line in resp.aiter_lines():
                            if cancel_event is not None and cancel_event.is_set():
                                raise TurnCancelledError("Ollama stream cancelled")
                            line = raw_line.strip()
                            if not line:
                                continue
                            try:
                                chunk = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            msg = chunk.get("message") or {}
                            thinking = msg.get("thinking") or ""
                            if thinking:
                                yield ("delta", StreamDelta(kind="reasoning", text=str(thinking)), None)
                            content = msg.get("content") or ""
                            if content:
                                yield ("delta", StreamDelta(kind="text", text=str(content)), None)
                            for tc in msg.get("tool_calls") or []:
                                fn = tc.get("function") or {}
                                raw_args = fn.get("arguments")
                                args_str = (
                                    raw_args
                                    if isinstance(raw_args, str)
                                    else json.dumps(raw_args or {}, ensure_ascii=False)
                                )
                                tc_idx += 1
                                yield (
                                    "delta",
                                    StreamDelta(
                                        kind="tool_call",
                                        tool_call={
                                            "id": str(tc.get("id") or f"ollama_call_{tc_idx}"),
                                            "name": str(fn.get("name") or ""),
                                            "arguments": args_str,
                                        },
                                    ),
                                    None,
                                )
                            if chunk.get("done"):
                                p_cnt = chunk.get("prompt_eval_count")
                                e_cnt = chunk.get("eval_count")
                                if isinstance(p_cnt, (int, float)) or isinstance(e_cnt, (int, float)):
                                    ollama_usage["input_tokens"] = int(p_cnt or 0)
                                    ollama_usage["output_tokens"] = int(e_cnt or 0)
                                    ollama_usage["reasoning_tokens"] = 0
                                break

                retry_without_tools = False
                async for kind, a, b in _run_ollama_stream(payload):
                    if kind == "error":
                        status_code, body_txt = a, b
                        if (
                            status_code == 400
                            and "tools" in payload
                            and "does not support tools" in str(body_txt).lower()
                        ):
                            retry_without_tools = True
                            break
                        raise RuntimeError(
                            f"Ollama native /api/chat failed (HTTP {status_code}): {body_txt}"
                        )
                    yield a

                if retry_without_tools:
                    no_tools_payload = {k: v for k, v in payload.items() if k != "tools"}
                    async for kind, a, b in _run_ollama_stream(no_tools_payload):
                        if kind == "error":
                            raise RuntimeError(
                                f"Ollama native /api/chat failed (HTTP {a}): {b}"
                            )
                        yield a

                done_meta: dict[str, Any] = {
                    "provider": "ollama_native",
                    "model": eff_model,
                    "streamed": True,
                    "tools_supported": not retry_without_tools,
                    "num_gpu": eff_num_gpu,
                    "num_gpu_clamped_for_vram": num_gpu_clamped,
                    "effective_num_ctx": eff_num_ctx,
                    "num_ctx_clamped_for_vram": num_ctx_clamped,
                    "num_ctx_clamp_reason": num_ctx_clamp_reason,
                    "keep_alive": settings.ollama.keep_alive,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }
                if ollama_usage:
                    done_meta["usage"] = ollama_usage
                yield StreamDelta(kind="done", meta=done_meta)
                return

            # Non-streaming path (e.g., structured JSON mock tests)
            resp = await client.post(url, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Ollama native /api/chat failed (HTTP {resp.status_code}): {resp.text[:240]}"
                )
            body = resp.json()
            msg = body.get("message") or {}
            raw_content = str(msg.get("content") or "")
            meta: dict[str, Any] = {
                "provider": "ollama_native",
                "model": eff_model,
                "streamed": False,
                "num_gpu": eff_num_gpu,
                "num_gpu_clamped_for_vram": num_gpu_clamped,
                "effective_num_ctx": eff_num_ctx,
                "num_ctx_clamped_for_vram": num_ctx_clamped,
                "num_ctx_clamp_reason": num_ctx_clamp_reason,
                "keep_alive": settings.ollama.keep_alive,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
            if isinstance(body.get("prompt_eval_count"), (int, float)) or isinstance(
                body.get("eval_count"), (int, float)
            ):
                meta["usage"] = {
                    "input_tokens": int(body.get("prompt_eval_count") or 0),
                    "output_tokens": int(body.get("eval_count") or 0),
                    "reasoning_tokens": 0,
                }
            if msg.get("tool_calls"):
                if raw_content:
                    yield StreamDelta(kind="text", text=raw_content)
                for idx, tc in enumerate(msg["tool_calls"], start=1):
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments")
                    args_str = (
                        raw_args
                        if isinstance(raw_args, str)
                        else json.dumps(raw_args or {}, ensure_ascii=False)
                    )
                    yield StreamDelta(
                        kind="tool_call",
                        tool_call={
                            "id": str(tc.get("id") or f"ollama_call_{idx}"),
                            "name": str(fn.get("name") or ""),
                            "arguments": args_str,
                        },
                    )
                yield StreamDelta(kind="done", meta=meta)
                return

            if json_schema is not None:
                parsed = parse_llm_json(raw_content)
                yield StreamDelta(kind="structured_json", parsed_json=parsed, meta=meta)
            else:
                if raw_content:
                    yield StreamDelta(kind="text", text=raw_content)
                yield StreamDelta(kind="done", meta=meta)

    async def _stream_cloud(
        self,
        messages: list[dict[str, Any]],
        settings: AppRuntimeSettings,
        *,
        provider: str,
        model_override: str | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        parallel_tool_calls: bool | None = None,
        json_schema: dict[str, Any] | None = None,
        json_system_prompt: str | None = None,
        temperature: float = 0.75,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamDelta]:
        model = _resolve_cloud_model(
            provider, settings.hybrid_llm_model, model_override, settings=settings
        )
        try:
            api_key = load_key_in_memory(provider)
        except (FileNotFoundError, ValueError) as exc:
            raise RuntimeError(str(exc)) from exc

        endpoint = _cloud_chat_endpoint(provider)
        headers = {"Authorization": f"Bearer {api_key}"}
        t0 = time.monotonic()

        candidates = resolve_proxy_candidates(
            settings.proxy_mode, settings.socks5_proxy_url, provider=provider
        )

        last_err: Exception | None = None
        skipped_proxies: set[str | None] = set()
        attempt_plan = [(proxy, attempt) for proxy in candidates for attempt in (0, 1)]
        for proxy, attempt in attempt_plan:
            if proxy in skipped_proxies:
                continue
            if cancel_event is not None and cancel_event.is_set():
                raise TurnCancelledError("Cloud LLM request cancelled before connect")
            connected = False
            try:
                stream_timeout = httpx.Timeout(connect=15.0, read=120.0, write=20.0, pool=10.0)
                async with self._client_factory(proxy=proxy, timeout=stream_timeout) as client:
                    can_stream = callable(getattr(client, "stream", None))
                    if can_stream:
                        # OpenAI GPT-5/GPT-6 flagship models use /v1/responses to stream replies + tool calls.
                        force_chat = bool(getattr(self._client_factory, "force_chat_completions", False))
                        if provider == "openai" and _is_openai_reasoning_model(model) and not force_chat:
                            instructions, resp_input = _messages_to_responses_input(messages)
                            raw_effort = (
                                reasoning_effort
                                or getattr(settings.vlm, "reasoning_effort", "")
                                or getattr(settings, "openai_reasoning_effort", "low")
                                or "low"
                            )
                            effort = normalize_openai_reasoning_effort(model, raw_effort)
                            resp_payload: dict[str, Any] = {
                                "model": model,
                                "input": resp_input,
                                "stream": True,
                            }
                            if instructions:
                                resp_payload["instructions"] = instructions
                            if effort == "none":
                                resp_payload["reasoning"] = {"effort": "none"}
                            else:
                                # Always request detailed reasoning summary whenever thinking is enabled
                                # (including effort="low") so operators see transparent ReAct decision rationale.
                                resp_payload["reasoning"] = {"effort": effort, "summary": "detailed"}
                            if tools:
                                resp_payload["tools"] = _to_responses_tools(tools)
                                resp_payload["tool_choice"] = tool_choice
                                if parallel_tool_calls is not None:
                                    resp_payload["parallel_tool_calls"] = bool(parallel_tool_calls)

                            async with client.stream(
                                "POST", "https://api.openai.com/v1/responses", headers=headers, json=resp_payload
                            ) as resp:
                                connected = True
                                record_working_proxy(provider, proxy)
                                if resp.status_code != 200:
                                    body_txt = (await resp.aread()).decode("utf-8", errors="replace")[:280]
                                    raise RuntimeError(
                                        f"openai responses returned HTTP {resp.status_code}: {body_txt}"
                                    )
                                fc_acc: dict[str, dict[str, str]] = {}
                                fc_order: list[str] = []
                                usage_meta: dict[str, int] = {}
                                emitted_reasoning = False
                                emitted_text = False
                                async for raw_line in resp.aiter_lines():
                                    if cancel_event is not None and cancel_event.is_set():
                                        raise TurnCancelledError("OpenAI Responses stream cancelled")
                                    line = raw_line.strip()
                                    if not line or not line.startswith("data:"):
                                        continue
                                    data_str = line[5:].strip()
                                    if data_str == "[DONE]":
                                        break
                                    try:
                                        ev = json.loads(data_str)
                                    except json.JSONDecodeError:
                                        continue
                                    etype = str(ev.get("type") or "")
                                    if etype in ("error", "response.failed", "response.incomplete"):
                                        err_obj = ev.get("error") or (ev.get("response") or {}).get("error") or ev
                                        raise RuntimeError(f"openai responses stream failed ({etype}): {str(err_obj)[:240]}")
                                    if etype in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                                        r_delta = ev.get("delta")
                                        if r_delta:
                                            emitted_reasoning = True
                                            yield StreamDelta(kind="reasoning", text=str(r_delta))
                                    elif etype == "response.reasoning_summary_part.done":
                                        if emitted_reasoning:
                                            yield StreamDelta(kind="reasoning", text="\n")
                                    elif etype == "response.output_text.delta":
                                        t_delta = ev.get("delta")
                                        if t_delta:
                                            emitted_text = True
                                            yield StreamDelta(kind="text", text=str(t_delta))
                                    elif etype == "response.output_text.done":
                                        t_done = ev.get("text")
                                        if t_done and not emitted_text:
                                            emitted_text = True
                                            yield StreamDelta(kind="text", text=str(t_done))
                                    elif etype == "response.output_item.added":
                                        item = ev.get("item") or {}
                                        if item.get("type") == "function_call":
                                            iid = str(item.get("id") or item.get("call_id") or f"fc_{len(fc_order)}")
                                            fc_acc[iid] = {
                                                "id": str(item.get("call_id") or iid),
                                                "name": str(item.get("name") or ""),
                                                "arguments": str(item.get("arguments") or ""),
                                            }
                                            if iid not in fc_order:
                                                fc_order.append(iid)
                                    elif etype == "response.function_call_arguments.delta":
                                        iid = str(ev.get("item_id") or "")
                                        if iid in fc_acc and ev.get("delta"):
                                            fc_acc[iid]["arguments"] += str(ev["delta"])
                                    elif etype == "response.function_call_arguments.done":
                                        iid = str(ev.get("item_id") or ev.get("call_id") or "")
                                        if iid and ev.get("arguments") is not None:
                                            slot = fc_acc.setdefault(iid, {"id": iid, "name": "", "arguments": ""})
                                            if iid not in fc_order:
                                                fc_order.append(iid)
                                            slot["arguments"] = str(ev.get("arguments") or "{}")
                                            if ev.get("name"):
                                                slot["name"] = str(ev["name"])
                                    elif etype == "response.output_item.done":
                                        item = ev.get("item") or {}
                                        if item.get("type") == "reasoning" and not emitted_reasoning:
                                            summary_parts = [
                                                str(s.get("text") or "")
                                                for s in (item.get("summary") or [])
                                                if isinstance(s, dict) and s.get("text")
                                            ]
                                            if summary_parts:
                                                emitted_reasoning = True
                                                yield StreamDelta(kind="reasoning", text="\n".join(summary_parts))
                                        elif item.get("type") == "function_call":
                                            iid = str(item.get("id") or item.get("call_id") or "")
                                            slot = fc_acc.setdefault(iid, {"id": "", "name": "", "arguments": ""})
                                            if iid not in fc_order:
                                                fc_order.append(iid)
                                            slot["id"] = str(item.get("call_id") or slot["id"] or iid)
                                            slot["name"] = str(item.get("name") or slot["name"])
                                            if item.get("arguments"):
                                                slot["arguments"] = str(item["arguments"])
                                    elif etype == "response.completed":
                                        r_obj = ev.get("response") or {}
                                        u = r_obj.get("usage") or {}
                                        usage_meta = {
                                            "input_tokens": int(u.get("input_tokens") or 0),
                                            "output_tokens": int(u.get("output_tokens") or 0),
                                            "reasoning_tokens": int(
                                                (u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
                                            ),
                                        }
                                        for out_item in r_obj.get("output") or []:
                                            if not isinstance(out_item, dict):
                                                continue
                                            otype = out_item.get("type")
                                            if otype == "function_call":
                                                iid = str(out_item.get("id") or out_item.get("call_id") or f"fc_{len(fc_order)}")
                                                if iid not in fc_acc:
                                                    fc_acc[iid] = {
                                                        "id": str(out_item.get("call_id") or iid),
                                                        "name": str(out_item.get("name") or ""),
                                                        "arguments": str(out_item.get("arguments") or "{}"),
                                                    }
                                                    fc_order.append(iid)
                                                else:
                                                    if not fc_acc[iid].get("arguments") and out_item.get("arguments"):
                                                        fc_acc[iid]["arguments"] = str(out_item["arguments"])
                                                    if not fc_acc[iid].get("name") and out_item.get("name"):
                                                        fc_acc[iid]["name"] = str(out_item["name"])
                                            elif otype == "message" and not emitted_text:
                                                for part in out_item.get("content") or []:
                                                    if isinstance(part, dict) and part.get("type") == "output_text" and part.get("text"):
                                                        emitted_text = True
                                                        yield StreamDelta(kind="text", text=str(part["text"]))

                                for iid in fc_order:
                                    slot = fc_acc[iid]
                                    if slot["name"]:
                                        yield StreamDelta(
                                            kind="tool_call",
                                            tool_call={
                                                "id": slot["id"] or f"openai_call_{iid}",
                                                "name": slot["name"],
                                                "arguments": slot["arguments"] or "{}",
                                            },
                                        )

                                yield StreamDelta(
                                    kind="done",
                                    meta={
                                        "provider": "openai",
                                        "api": "responses",
                                        "model": model,
                                        "reasoning_effort": effort,
                                        "streamed": True,
                                        "usage": usage_meta,
                                        "proxy": proxy or "direct",
                                        "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                                    },
                                )
                                return

                        payload: dict[str, Any] = {
                            "model": model,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                            "messages": messages,
                        }
                        if provider == "openai" and _is_openai_reasoning_model(model):
                            effort = normalize_openai_reasoning_effort(
                                model,
                                reasoning_effort or getattr(settings, "openai_reasoning_effort", "low") or "low",
                            )
                            if effort:
                                payload["reasoning_effort"] = effort
                        else:
                            payload["temperature"] = float(temperature)
                        if provider == "deepseek" and "flash" in model.lower() and (reasoning_effort or "").lower() == "none":
                            payload["thinking"] = {"type": "disabled"}
                        if tools:
                            payload["tools"] = tools
                            payload["tool_choice"] = tool_choice
                            if parallel_tool_calls is not None and provider in ("openai", "deepseek"):
                                payload["parallel_tool_calls"] = bool(parallel_tool_calls)
                        async with client.stream(
                            "POST", endpoint, headers=headers, json=payload
                        ) as resp:
                            connected = True
                            record_working_proxy(provider, proxy)
                            if resp.status_code != 200:
                                body_txt = (await resp.aread()).decode("utf-8", errors="replace")[:240]
                                raise RuntimeError(
                                    f"{provider} chat/completions returned HTTP {resp.status_code}: {body_txt}"
                                )
                            tool_acc: dict[int, dict[str, str]] = {}
                            usage_meta: dict[str, int] = {}
                            async for raw_line in resp.aiter_lines():
                                if cancel_event is not None and cancel_event.is_set():
                                    raise TurnCancelledError("Cloud SSE stream cancelled mid-stream")
                                line = raw_line.strip()
                                if not line or line.startswith(":"):
                                    continue
                                if not line.startswith("data:"):
                                    continue
                                data_str = line[5:].strip()
                                if data_str == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(data_str)
                                except json.JSONDecodeError:
                                    continue
                                if isinstance(chunk.get("usage"), dict):
                                    u = chunk["usage"]
                                    usage_meta = {
                                        "input_tokens": int(u.get("prompt_tokens") or 0),
                                        "output_tokens": int(u.get("completion_tokens") or 0),
                                        "reasoning_tokens": int(
                                            (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                                        ),
                                    }
                                choices = chunk.get("choices") or []
                                if not choices:
                                    continue
                                delta = choices[0].get("delta") or {}
                                reasoning_piece = delta.get("reasoning_content") or delta.get("reasoning")
                                if reasoning_piece:
                                    yield StreamDelta(kind="reasoning", text=str(reasoning_piece))
                                text_piece = delta.get("content")
                                if text_piece:
                                    yield StreamDelta(kind="text", text=str(text_piece))
                                for tc_delta in delta.get("tool_calls") or []:
                                    idx = int(tc_delta.get("index", 0))
                                    slot = tool_acc.setdefault(
                                        idx, {"id": "", "name": "", "arguments": ""}
                                    )
                                    if tc_delta.get("id"):
                                        slot["id"] = str(tc_delta["id"])
                                    fn = tc_delta.get("function") or {}
                                    if fn.get("name"):
                                        slot["name"] += str(fn["name"])
                                    if fn.get("arguments"):
                                        slot["arguments"] += str(fn["arguments"])

                            for idx in sorted(tool_acc.keys()):
                                slot = tool_acc[idx]
                                if slot["name"]:
                                    yield StreamDelta(
                                        kind="tool_call",
                                        tool_call={
                                            "id": slot["id"] or f"{provider}_call_{idx + 1}",
                                            "name": slot["name"],
                                            "arguments": slot["arguments"] or "{}",
                                        },
                                    )

                            yield StreamDelta(
                                kind="done",
                                meta={
                                    "provider": provider,
                                    "api": "chat_completions",
                                    "model": model,
                                    "streamed": True,
                                    "usage": usage_meta,
                                    "temperature": float(temperature),
                                    "proxy": proxy or "direct",
                                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                                },
                            )
                            return

                    # Non-streaming POST path (used by non-streaming mock clients)
                    post_messages = _with_system_prompt(messages, json_system_prompt)
                    post_payload: dict[str, Any] = {
                        "model": model,
                        "messages": post_messages,
                    }
                    if provider == "openai" and _is_openai_reasoning_model(model):
                        effort = getattr(settings, "openai_reasoning_effort", "low")
                        if effort:
                            post_payload["reasoning_effort"] = effort
                    else:
                        post_payload["temperature"] = float(temperature)
                    if json_schema is not None:
                        post_payload["response_format"] = {"type": "json_object"}
                    elif tools:
                        post_payload["tools"] = tools
                        if parallel_tool_calls is not None and provider in ("openai", "deepseek"):
                            post_payload["parallel_tool_calls"] = bool(parallel_tool_calls)

                    resp = await client.post(endpoint, headers=headers, json=post_payload)
                    connected = True
                    record_working_proxy(provider, proxy)
                    if resp.status_code != 200:
                        raise RuntimeError(
                            f"{provider} chat/completions returned HTTP {resp.status_code}: {resp.text[:240]}"
                        )
                    meta = {
                        "provider": provider,
                        "model": model,
                        "streamed": False,
                        "temperature": float(temperature),
                        "proxy": proxy or "direct",
                        "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    }
                    try:
                        msg_obj = resp.json()["choices"][0]["message"]
                    except Exception as exc:
                        raise RuntimeError(
                            f"{provider} returned invalid JSON payload: {type(exc).__name__}: {exc}"
                        ) from exc

                    if msg_obj.get("tool_calls"):
                        if msg_obj.get("content"):
                            yield StreamDelta(kind="text", text=str(msg_obj["content"]))
                        for idx, tc in enumerate(msg_obj["tool_calls"], start=1):
                            fn = tc.get("function") or {}
                            yield StreamDelta(
                                kind="tool_call",
                                tool_call={
                                    "id": str(tc.get("id") or f"{provider}_call_{idx}"),
                                    "name": str(fn.get("name") or ""),
                                    "arguments": str(fn.get("arguments") or "{}"),
                                },
                            )
                        yield StreamDelta(kind="done", meta=meta)
                        return

                    raw_content = str(msg_obj.get("content") or "")
                    if json_schema is not None:
                        try:
                            parsed = parse_llm_json(raw_content)
                        except Exception as exc:
                            raise RuntimeError(
                                f"{provider} returned invalid JSON payload: {type(exc).__name__}: {exc}"
                            ) from exc
                        yield StreamDelta(kind="structured_json", parsed_json=parsed, meta=meta)
                    else:
                        if raw_content:
                            yield StreamDelta(kind="text", text=raw_content)
                        yield StreamDelta(kind="done", meta=meta)
                    return
            except (TurnCancelledError, RuntimeError):
                raise
            except Exception as exc:
                if connected:
                    err_msg = str(exc).strip() or "stream closed unexpectedly"
                    raise RuntimeError(
                        f"{provider} SSE stream interrupted: {type(exc).__name__}: {err_msg}"
                    ) from exc
                last_err = exc
                is_transient_connect = isinstance(
                    exc, (httpx.ConnectTimeout, httpx.ConnectError, httpx.ProxyError)
                )
                if is_transient_connect and attempt == 0:
                    if cancel_event is not None and cancel_event.is_set():
                        raise TurnCancelledError("Cloud LLM retry cancelled")
                    await asyncio.sleep(0.5)
                    continue
                skipped_proxies.add(proxy)
                continue

        err_detail = str(last_err).strip() if last_err is not None else ""
        if not err_detail:
            err_detail = "TCP/TLS handshake timed out before receiving response headers"
        raise RuntimeError(
            f"Cloud LLM request failed: {type(last_err).__name__}: {err_detail}"
        )


class OllamaNativeLLMPlugin:
    """Backward-compatible Ollama native `/api/chat` structured JSON completion facade."""

    def __init__(self, client_factory: Any = httpx.AsyncClient) -> None:
        self._client_factory = client_factory

    def build_payload(
        self,
        user_text: str,
        settings: AppRuntimeSettings,
        inventory_summary: str,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        eff_num_gpu, _ = effective_ollama_num_gpu(settings)
        eff_num_ctx, _, _ = effective_ollama_num_ctx(settings, model=settings.ollama.chat_model)
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": f"{ALICE_LOCAL_SYSTEM_PROMPT}\n当前吧台库存：{inventory_summary}",
            }
        ]
        if history:
            messages.extend(history[-MAX_HISTORY_MESSAGES:])
        messages.append({"role": "user", "content": user_text})
        ol_options: dict[str, Any] = {
            "num_ctx": eff_num_ctx,
            "temperature": settings.ollama.temperature,
        }
        if eff_num_gpu >= 0:
            ol_options["num_gpu"] = eff_num_gpu
        payload: dict[str, Any] = {
            "model": settings.ollama.chat_model,
            "messages": messages,
            "stream": False,
            "format": ALICE_DIALOGUE_SCHEMA,
            "keep_alive": settings.ollama.keep_alive,
            "options": ol_options,
        }
        if "instruct" not in settings.ollama.chat_model.lower():
            payload["think"] = not settings.ollama.disable_thinking
        return payload

    async def complete(
        self,
        user_text: str,
        settings: AppRuntimeSettings,
        inventory_summary: str,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        url = f"{settings.ollama.base_url.rstrip('/')}/api/chat"
        eff_num_gpu, num_gpu_clamped = effective_ollama_num_gpu(settings)
        payload = self.build_payload(
            user_text, settings, inventory_summary, history=history
        )
        t0 = time.monotonic()
        try:
            cm = self._client_factory(timeout=60.0, trust_env=False)
        except TypeError:
            cm = self._client_factory(timeout=60.0)
        async with cm as client:
            resp = await client.post(url, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Ollama native /api/chat failed (HTTP {resp.status_code}): {resp.text[:240]}"
            )
        body = resp.json()
        raw_content = (body.get("message") or {}).get("content", "")
        parsed = parse_llm_json(raw_content)
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return parsed, {
            "provider": "ollama_native",
            "model": settings.ollama.chat_model,
            "num_gpu": eff_num_gpu,
            "num_gpu_clamped_for_vram": num_gpu_clamped,
            "keep_alive": settings.ollama.keep_alive,
            "history_messages": len(history[-MAX_HISTORY_MESSAGES:]) if history else 0,
            "latency_ms": latency_ms,
        }


class CloudLLMPlugin:
    """Backward-compatible cloud LLM structured JSON completion facade (DeepSeek / OpenAI)."""

    def __init__(self, client_factory: Any = httpx.AsyncClient) -> None:
        self._client_factory = client_factory

    @staticmethod
    def _resolve_model(
        provider: str, configured_model: str, model_override: str | None
    ) -> str:
        return _resolve_cloud_model(provider, configured_model, model_override)

    async def complete(
        self,
        user_text: str,
        settings: AppRuntimeSettings,
        inventory_summary: str,
        history: list[dict[str, str]] | None = None,
        *,
        provider_override: str | None = None,
        model_override: str | None = None,
        temperature: float = 0.75,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        provider = provider_override or _default_provider_for_tier(settings)
        model = _resolve_cloud_model(
            provider, settings.hybrid_llm_model, model_override, settings=settings
        )
        try:
            api_key = load_key_in_memory(provider)
        except (FileNotFoundError, ValueError) as exc:
            raise RuntimeError(str(exc)) from exc
        endpoint = _cloud_chat_endpoint(provider)
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    f"{ALICE_LOCAL_SYSTEM_PROMPT}\n当前吧台库存：{inventory_summary}\n"
                    '必须返回严格 JSON：{"reply_zh": "...", "mood": "idle|listening|speaking|serving|warning|celebrating", '
                    '"emotion": "neutral|warm_smile|playful|focused_serving|celebrating|apologetic", '
                    '"gesture": "none|wave|nod|serve|celebrate|bow", '
                    '"action": "none|dispatch_order|cancel_order|inspect_inventory", '
                    '"items": [{"snack_id": "mahua|nangua|guoren", "quantity": 1}]}'
                ),
            }
        ]
        if history:
            messages.extend(history[-MAX_HISTORY_MESSAGES:])
        messages.append({"role": "user", "content": user_text})

        payload: dict[str, Any] = {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        if provider == "openai" and _is_openai_reasoning_model(model):
            payload["reasoning_effort"] = getattr(settings, "openai_reasoning_effort", "low") or "low"
        else:
            payload["temperature"] = float(temperature)

        t0 = time.monotonic()
        last_err: Exception | None = None
        resp = None
        used_proxy: str | None = None
        for proxy in resolve_proxy_candidates(
            settings.proxy_mode, settings.socks5_proxy_url
        ):
            try:
                async with self._client_factory(proxy=proxy, timeout=30.0) as client:
                    resp = await client.post(
                        endpoint,
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=payload,
                    )
                used_proxy = proxy
                break
            except Exception as exc:
                last_err = exc
                continue
        if resp is None:
            raise RuntimeError(
                f"Cloud LLM request failed: {type(last_err).__name__}: {last_err}"
            )
        if resp.status_code != 200:
            raise RuntimeError(
                f"{provider} chat/completions returned HTTP {resp.status_code}: {resp.text[:240]}"
            )
        try:
            raw = resp.json()["choices"][0]["message"]["content"]
            parsed = parse_llm_json(raw)
        except Exception as exc:
            raise RuntimeError(
                f"{provider} returned invalid JSON payload: {type(exc).__name__}: {exc}"
            ) from exc
        return parsed, {
            "provider": provider,
            "model": model,
            "temperature": float(temperature),
            "proxy": used_proxy or "direct",
            "history_messages": len(history[-MAX_HISTORY_MESSAGES:]) if history else 0,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }
