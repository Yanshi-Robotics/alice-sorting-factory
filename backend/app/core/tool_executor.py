"""Minimal ToolSpec registry and ToolExecutor: Schema validation, E-Stop gate, exact call_id dedup, and event recording.

Note: No 3-second semantic deduplication window — operators and agents can freely re-trigger or hot-switch
the same SKU back-to-back without calls being silently swallowed.
"""
from __future__ import annotations

import asyncio
import copy
import json
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from .event_bus import EventBus
from .expression_tags import build_expression_event


@dataclass
class ToolExecutionContext:
    session_id: str = "default"
    call_id: str | None = None
    source: str = "api"
    turn_id: str | None = None
    async_dispatch: bool = False
    send_client: Callable[[dict[str, Any]], Awaitable[None]] | None = None


ToolHandler = Callable[[dict[str, Any], ToolExecutionContext], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    args_model: type[BaseModel] | None = None
    silent: bool = False
    mutating: bool = False
    requires_estop_clear: bool = False

    def to_realtime_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": copy.deepcopy(self.parameters),
        }

    def to_openai_chat_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(self.parameters),
            },
        }


def _validate_against_json_schema(args: dict[str, Any], schema: dict[str, Any]) -> str | None:
    if not isinstance(args, dict):
        return "Tool arguments must be a JSON object"
    props = schema.get("properties") or {}
    for key in schema.get("required") or []:
        if key not in args:
            return f"Missing required tool argument: '{key}'"
    if schema.get("additionalProperties") is False:
        extra = [k for k in args if k not in props]
        if extra:
            return f"Unexpected tool arguments: {', '.join(extra)}"
    for key, val in args.items():
        pspec = props.get(key)
        if not isinstance(pspec, dict):
            continue
        ptype = pspec.get("type")
        if ptype == "string" and not isinstance(val, str):
            return f"Argument '{key}' must be a string"
        if ptype == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            return f"Argument '{key}' must be an integer"
        if ptype == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            return f"Argument '{key}' must be a number"
        if ptype == "boolean" and not isinstance(val, bool):
            return f"Argument '{key}' must be a boolean"
        if ptype == "array" and not isinstance(val, list):
            return f"Argument '{key}' must be an array"
        if ptype == "object" and not isinstance(val, dict):
            return f"Argument '{key}' must be an object"
        enum_vals = pspec.get("enum")
        if enum_vals is not None and val not in enum_vals:
            return f"Argument '{key}' must be one of {enum_vals}, got {val!r}"
    return None


@dataclass
class _DedupEntry:
    timestamp: float
    result: dict[str, Any]
    expression: tuple[str, str] | None = None


class ToolExecutor:
    """Centralized tool registry and guarded executor shared by every modality."""

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        estop_checker: Callable[[], bool] | None = None,
        debug_tracer: Any | None = None,
        max_call_id_cache: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._specs: OrderedDict[str, ToolSpec] = OrderedDict()
        self._event_bus = event_bus
        self._estop_checker = estop_checker
        self._debug_tracer = debug_tracer
        self._max_call_id_cache = max(16, int(max_call_id_cache))
        self._clock = clock
        # Leaf lock: ONLY held across nanosecond dict ops, NEVER across `await handler`
        self._lock = asyncio.Lock()
        self._call_id_cache: OrderedDict[tuple[str, str, str], _DedupEntry] = OrderedDict()
        self._in_flight_calls: dict[tuple[str, str, str], asyncio.Future[dict[str, Any]]] = {}
        self._event_recorder: Callable[..., Any] | None = None

    def set_debug_tracer(self, tracer: Any | None) -> None:
        self._debug_tracer = tracer

    def set_event_recorder(self, recorder: Callable[..., Any] | None) -> None:
        self._event_recorder = recorder

    def set_estop_checker(self, checker: Callable[[], bool] | None) -> None:
        self._estop_checker = checker

    def register(self, spec: ToolSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def list_specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def is_silent(self, name: str) -> bool:
        spec = self._specs.get(name)
        return bool(spec and spec.silent)

    def realtime_tools(self) -> list[dict[str, Any]]:
        return [spec.to_realtime_tool() for spec in self._specs.values()]

    def openai_chat_tools(self) -> list[dict[str, Any]]:
        return [spec.to_openai_chat_tool() for spec in self._specs.values()]

    def clear_session(self, session_id: str) -> None:
        for key in [k for k in self._call_id_cache if k[0] == session_id]:
            self._call_id_cache.pop(key, None)

    def get_cached_expression(
        self, session_id: str, name: str, call_id: str | None = None
    ) -> dict[str, str] | None:
        if call_id:
            entry = self._call_id_cache.get((session_id, name, call_id))
            if entry is not None and entry.expression is not None:
                return {"emotion": entry.expression[0], "gesture": entry.expression[1]}
        return None

    def _record_hub_event(
        self,
        ctx: ToolExecutionContext,
        *,
        event_type: str,
        tool_name: str,
        payload: dict[str, Any],
    ) -> None:
        if self._event_recorder is None:
            return
        try:
            self._event_recorder(
                ctx.session_id,
                source=ctx.source,
                role="tool",
                event_type=event_type,
                turn_id=ctx.turn_id,
                tool_name=tool_name,
                call_id=ctx.call_id,
                payload=payload,
            )
        except Exception:
            pass

    async def _emit_expression(self, ctx: ToolExecutionContext, emotion: str, gesture: str) -> None:
        ev = build_expression_event(emotion, gesture)
        if ctx.send_client is not None:
            await ctx.send_client(ev)
        if self._event_bus is not None:
            await self._event_bus.publish(ev)

    async def execute(
        self,
        name: str,
        raw_args: str | dict[str, Any] | None = None,
        ctx: ToolExecutionContext | None = None,
    ) -> dict[str, Any]:
        eff_ctx = ctx or ToolExecutionContext()
        spec = self._specs.get(name)
        if spec is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}

        if raw_args is None:
            args_dict: dict[str, Any] = {}
        elif isinstance(raw_args, str):
            raw_clean = raw_args.strip()
            if not raw_clean:
                args_dict = {}
            else:
                try:
                    loaded = json.loads(raw_clean)
                except json.JSONDecodeError as exc:
                    return {"ok": False, "error": f"Invalid tool JSON arguments: {exc}"}
                if not isinstance(loaded, dict):
                    return {"ok": False, "error": "Tool arguments must decode to a JSON object"}
                args_dict = loaded
        elif isinstance(raw_args, dict):
            args_dict = dict(raw_args)
        else:
            return {"ok": False, "error": "Unsupported tool argument type"}

        if spec.args_model is not None:
            try:
                validated = spec.args_model.model_validate(args_dict)
                norm_args = validated.model_dump(mode="json")
            except ValidationError as exc:
                await self._emit_expression(eff_ctx, "apologetic", "bow")
                return {"ok": False, "error": f"Invalid tool arguments for '{name}': {exc}"}
        else:
            schema_err = _validate_against_json_schema(args_dict, spec.parameters)
            if schema_err is not None:
                await self._emit_expression(eff_ctx, "apologetic", "bow")
                return {"ok": False, "error": schema_err}
            norm_args = args_dict

        if spec.requires_estop_clear and self._estop_checker is not None and self._estop_checker():
            blocked_res: dict[str, Any] = {
                "ok": False,
                "estop_latched": True,
                "reason": "急停已触发（持位锁死），请先解除急停再派发新动作。",
            }
            self._record_hub_event(eff_ctx, event_type="tool_call", tool_name=name, payload={"arguments": norm_args, "blocked_by_estop": True})
            self._record_hub_event(eff_ctx, event_type="tool_result", tool_name=name, payload=blocked_res)
            await self._emit_expression(eff_ctx, "apologetic", "bow")
            return blocked_res

        call_key = (eff_ctx.session_id, name, eff_ctx.call_id) if eff_ctx.call_id else None
        wait_fut: asyncio.Future[dict[str, Any]] | None = None
        own_fut: asyncio.Future[dict[str, Any]] | None = None

        if call_key is not None:
            async with self._lock:
                if call_key in self._call_id_cache:
                    cached = self._call_id_cache[call_key]
                    self._call_id_cache.move_to_end(call_key)
                    dup = copy.deepcopy(cached.result)
                    dup["deduplicated"] = True
                    dup["dedup_reason"] = "call_id"
                    return dup
                if call_key in self._in_flight_calls:
                    wait_fut = self._in_flight_calls[call_key]
                else:
                    own_fut = asyncio.get_running_loop().create_future()
                    self._in_flight_calls[call_key] = own_fut

        if wait_fut is not None:
            settled = copy.deepcopy(await asyncio.shield(wait_fut))
            settled["deduplicated"] = True
            settled["dedup_reason"] = "call_id"
            return settled

        self._record_hub_event(eff_ctx, event_type="tool_call", tool_name=name, payload={"arguments": norm_args})

        t0 = self._clock()
        expr_hint: Any = None
        try:
            raw_result = await spec.handler(norm_args, eff_ctx)
            result = dict(raw_result) if isinstance(raw_result, dict) else {"ok": True, "result": raw_result}
            expr_hint = result.pop("_expression", None)
        except BaseException as exc:
            if call_key is not None and own_fut is not None:
                async with self._lock:
                    if self._in_flight_calls.get(call_key) is own_fut:
                        self._in_flight_calls.pop(call_key, None)
                    if not own_fut.done():
                        own_fut.set_result({"ok": False, "error": str(exc)})
            raise

        tool_ms = round((self._clock() - t0) * 1000.0, 1)
        if call_key is not None and own_fut is not None:
            async with self._lock:
                if self._in_flight_calls.get(call_key) is own_fut:
                    self._in_flight_calls.pop(call_key, None)
                self._call_id_cache[call_key] = _DedupEntry(
                    timestamp=self._clock(),
                    result=copy.deepcopy(result),
                    expression=expr_hint if isinstance(expr_hint, tuple) else None,
                )
                self._call_id_cache.move_to_end(call_key)
                while len(self._call_id_cache) > self._max_call_id_cache:
                    self._call_id_cache.popitem(last=False)
                if not own_fut.done():
                    own_fut.set_result(copy.deepcopy(result))

        if isinstance(expr_hint, tuple) and len(expr_hint) == 2:
            await self._emit_expression(eff_ctx, str(expr_hint[0]), str(expr_hint[1]))

        self._record_hub_event(eff_ctx, event_type="tool_result", tool_name=name, payload=result)
        # Record non-chat_sse tool executions (WebRTC /api/tools/execute, WS Relay, Gemini Live) in debug_tracer
        # (`chat_sse` already records enriched round-indexed tool_exec entries inside conversation_hub).
        if (
            self._debug_tracer is not None
            and not spec.silent
            and eff_ctx.source != "chat_sse"
        ):
            summary_txt = str(
                result.get("message")
                or result.get("reason")
                or result.get("error")
                or result.get("status")
                or ("ok" if result.get("ok") is not False else "failed")
            )[:140]
            self._debug_tracer.record(
                kind="tool_exec",
                title=f"Voice/API Tool · {name} ({eff_ctx.source})",
                direction=f"{eff_ctx.source} → ToolExecutor → {name}",
                status="ok" if result.get("ok") is not False else "warning",
                summary=summary_txt,
                latency_ms=tool_ms,
                provider=eff_ctx.source,
                session_id=eff_ctx.session_id,
                payload={
                    "tool": name,
                    "call_id": eff_ctx.call_id,
                    "async_dispatch": eff_ctx.async_dispatch,
                    "arguments": norm_args,
                    "result": result,
                },
            )
        return result
