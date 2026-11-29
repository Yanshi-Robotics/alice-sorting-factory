"""LLMProvider protocol and streaming delta models."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from app.infra.settings import AppRuntimeSettings


@dataclass
class StreamDelta:
    kind: Literal["text", "reasoning", "tool_call", "structured_json", "done"]
    text: str = ""
    tool_call: dict[str, Any] | None = None
    parsed_json: dict[str, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMProvider(Protocol):
    def supports_streaming(self) -> bool: ...

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        settings: AppRuntimeSettings,
        *,
        provider: str | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        json_schema: dict[str, Any] | None = None,
        json_system_prompt: str | None = None,
        temperature: float = 0.75,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamDelta]: ...
