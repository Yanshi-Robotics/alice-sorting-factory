"""Structured exchange & CoT debug trace ledger with secret/path redaction and bounded JSONL persistence."""
from __future__ import annotations

import contextlib
import json
import re
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

TraceKind = Literal["llm_turn", "tool_exec", "vlm_inspect", "vla_ipc", "ws_event"]

_MAX_PERSIST_BYTES = 2 * 1024 * 1024  # 2 MiB bounded rolling cap

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Bearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{16,}"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"/home/[A-Za-z0-9._\-]+"), "/home/<user>"),
    (re.compile(r"/Users/[A-Za-z0-9._\-]+"), "/Users/<user>"),
)

_SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "api-key",
    "authorization",
    "secret",
    "password",
    "private_key",
)


def _is_sensitive_key(key_name: str) -> bool:
    low = key_name.strip().lower()
    if any(sub in low for sub in _SENSITIVE_KEY_SUBSTRINGS):
        return True
    # Redact token / access_token / auth_token, while explicitly preserving *_tokens counters!
    if low == "token" or low.endswith("_token") or low.endswith("-token"):
        return True
    return False


def sanitize_for_debug_trace(value: Any) -> Any:
    """Recursively redact API keys, bearer tokens, and host home paths before trace storage/export."""
    if isinstance(value, str):
        out = value
        for pat, repl in _SECRET_PATTERNS:
            out = pat.sub(repl, out)
        return out
    if isinstance(value, dict):
        clean: dict[str, Any] = {}
        for k, v in value.items():
            ks = str(k)
            if _is_sensitive_key(ks):
                clean[ks] = "[REDACTED]"
            else:
                clean[ks] = sanitize_for_debug_trace(v)
        return clean
    if isinstance(value, list):
        return [sanitize_for_debug_trace(x) for x in value]
    if isinstance(value, tuple):
        return [sanitize_for_debug_trace(x) for x in value]
    return value


class DebugTraceLedger:
    """Thread-safe ring buffer capturing full Harness exchanges, CoT reasoning, tool I/O, and VLA IPC."""

    def __init__(
        self,
        *,
        max_entries: int = 200,
        event_bus: Any | None = None,
        persist_path: Path | None = None,
        reload_limit: int = 50,
    ) -> None:
        self._max_entries = max(20, int(max_entries))
        self._entries: deque[dict[str, Any]] = deque(maxlen=self._max_entries)
        self._lock = threading.Lock()
        self._seq = 0
        self._event_bus = event_bus
        self._persist_path = persist_path
        if self._persist_path is not None:
            self._reload_recent(max(1, min(int(reload_limit), self._max_entries)))

    def _reload_recent(self, limit: int) -> None:
        if self._persist_path is None or not self._persist_path.is_file():
            return
        try:
            lines = self._persist_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return
        tail = lines[-limit:]
        for raw in tail:
            clean = raw.strip()
            if not clean:
                continue
            try:
                item = json.loads(clean)
            except json.JSONDecodeError:
                continue
            if not isinstance(item, dict) or not item.get("id"):
                continue
            safe_item = sanitize_for_debug_trace(item)
            seq_val = int(safe_item.get("seq") or 0)
            if seq_val > self._seq:
                self._seq = seq_val
            self._entries.append(safe_item)

    def _append_persisted_unlocked(self, entry: dict[str, Any]) -> None:
        if self._persist_path is None:
            return
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            if self._persist_path.is_file() and self._persist_path.stat().st_size > _MAX_PERSIST_BYTES:
                # Compact file to current in-memory ring buffer so disk never grows unbounded
                snapshot_lines = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self._entries)
                self._persist_path.write_text(snapshot_lines, encoding="utf-8")
                return
            with self._persist_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def record(
        self,
        *,
        kind: TraceKind,
        title: str,
        direction: str,
        status: Literal["ok", "error", "warning", "running"] = "ok",
        summary: str = "",
        latency_ms: float | None = None,
        provider: str | None = None,
        model: str | None = None,
        reasoning: str = "",
        payload: dict[str, Any] | None = None,
        session_id: str | None = None,
        turn_id: str | None = None,
    ) -> dict[str, Any]:
        safe_reasoning = sanitize_for_debug_trace(reasoning or "")
        safe_payload = sanitize_for_debug_trace(dict(payload or {}))
        with self._lock:
            self._seq += 1
            entry: dict[str, Any] = {
                "id": f"tr-{self._seq:04d}-{uuid.uuid4().hex[:6]}",
                "seq": self._seq,
                "timestamp_iso": datetime.now(timezone.utc).isoformat(),
                "kind": kind,
                "title": sanitize_for_debug_trace(title),
                "direction": direction,
                "status": status,
                "summary": sanitize_for_debug_trace(summary),
                "latency_ms": round(float(latency_ms), 1) if latency_ms is not None else None,
                "provider": provider,
                "model": model,
                "reasoning": safe_reasoning,
                "has_reasoning": bool(str(safe_reasoning).strip()),
                "session_id": session_id,
                "turn_id": turn_id,
                "payload": safe_payload,
            }
            self._entries.append(entry)
            self._append_persisted_unlocked(entry)

        if self._event_bus is not None:
            pub_nowait = getattr(self._event_bus, "publish_nowait", None)
            if callable(pub_nowait):
                pub_nowait({"type": "trace_recorded", "entry": entry})
        return entry

    def list_entries(self, *, limit: int = 100, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._entries)
        if kind and kind != "all":
            items = [e for e in items if e.get("kind") == kind]
        items.reverse()
        return items[: max(1, min(int(limit), self._max_entries))]

    def clear(self) -> int:
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
            if self._persist_path is not None and self._persist_path.is_file():
                with contextlib.suppress(OSError):
                    self._persist_path.unlink()
            return n
