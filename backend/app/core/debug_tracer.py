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

    @staticmethod
    def _parse_ts_epoch(iso_str: str) -> float:
        try:
            return datetime.fromisoformat(iso_str.replace("Z", "+00:00")).timestamp()
        except Exception:
            return 0.0

    @staticmethod
    def _format_bucket_stamp(iso_str: str) -> str:
        try:
            dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone()
            return dt.strftime("%Y%m%d-%H%M%S")
        except Exception:
            return "unknown"

    def _build_session_buckets(self) -> list[dict[str, Any]]:
        """Group traces into chronological per-session buckets (splitting legacy static IDs across >15m gaps)."""
        with self._lock:
            entries = list(self._entries)
        entries.sort(key=lambda e: int(e.get("seq") or 0))

        # Backfill session_id for entries that share a turn_id (e.g. legacy vlm_inspect traces)
        turn_to_sid: dict[str, str] = {}
        for e in entries:
            tid = e.get("turn_id")
            sid = e.get("session_id")
            if tid and sid:
                turn_to_sid[str(tid)] = str(sid)

        legacy_static_sids = {"station-01", "default"}
        gap_split_s = 15 * 60.0  # 15 minutes splits legacy reused static session IDs
        hw_pre_s = 90.0  # attach hardware connect/warmup up to 90s before first chat turn
        hw_post_s = 180.0  # attach hardware disconnect/estop up to 180s after last chat turn

        buckets_by_key: dict[str, dict[str, Any]] = {}
        active_legacy_key: dict[str, tuple[str, float]] = {}
        untagged_hw: list[tuple[float, str, dict[str, Any]]] = []

        def _ensure_bucket(key: str, raw_sid: str, first_iso: str, first_ts: float, *, is_system: bool = False) -> dict[str, Any]:
            if key not in buckets_by_key:
                buckets_by_key[key] = {
                    "session_key": key,
                    "session_id": raw_sid,
                    "is_system_only": is_system,
                    "started_at_iso": first_iso,
                    "last_timestamp_iso": first_iso,
                    "first_ts": first_ts,
                    "last_ts": first_ts,
                    "max_seq": 0,
                    "entries": [],
                }
            return buckets_by_key[key]

        def _push_entry(bucket: dict[str, Any], e: dict[str, Any], iso: str, ts: float) -> None:
            bucket["entries"].append(e)
            if iso and (not bucket["started_at_iso"] or iso < bucket["started_at_iso"]):
                bucket["started_at_iso"] = iso
            if iso and iso > bucket["last_timestamp_iso"]:
                bucket["last_timestamp_iso"] = iso
            if ts > 0 and (bucket["first_ts"] <= 0 or ts < bucket["first_ts"]):
                bucket["first_ts"] = ts
            if ts > bucket["last_ts"]:
                bucket["last_ts"] = ts
            seq_v = int(e.get("seq") or 0)
            if seq_v > bucket["max_seq"]:
                bucket["max_seq"] = seq_v

        # Pass 1: Build all real chat/agent session buckets first
        for e in entries:
            iso = str(e.get("timestamp_iso") or "")
            ts = self._parse_ts_epoch(iso)
            tid = str(e.get("turn_id") or "").strip() or None
            raw_sid = str(e.get("session_id") or "").strip() or (turn_to_sid.get(tid) if tid else None)
            if raw_sid:
                if raw_sid in legacy_static_sids:
                    prev = active_legacy_key.get(raw_sid)
                    if prev is None or (ts > 0 and prev[1] > 0 and (ts - prev[1]) > gap_split_s):
                        bkey = f"{raw_sid}@{self._format_bucket_stamp(iso)}"
                    else:
                        bkey = prev[0]
                    active_legacy_key[raw_sid] = (bkey, ts)
                else:
                    bkey = raw_sid
                bucket = _ensure_bucket(bkey, raw_sid, iso, ts, is_system=False)
                _push_entry(bucket, e, iso, ts)
            else:
                untagged_hw.append((ts, iso, e))

        # Pass 2: Attach untagged hardware IPC/WS events to their enclosing/adjacent chat session
        chat_buckets = list(buckets_by_key.values())
        for ts, iso, e in untagged_hw:
            matched_bucket: dict[str, Any] | None = None
            best_dist = float("inf")
            if ts > 0:
                for cb in chat_buckets:
                    lo = cb["first_ts"] - hw_pre_s
                    hi = cb["last_ts"] + hw_post_s
                    if lo <= ts <= hi:
                        if cb["first_ts"] <= ts <= cb["last_ts"]:
                            dist = 0.0
                        else:
                            dist = min(abs(ts - cb["first_ts"]), abs(ts - cb["last_ts"]))
                        if dist < best_dist:
                            best_dist = dist
                            matched_bucket = cb
            if matched_bucket is not None:
                _push_entry(matched_bucket, e, iso, ts)
            else:
                prev_sys = active_legacy_key.get("__system__")
                if prev_sys is None or (ts > 0 and prev_sys[1] > 0 and (ts - prev_sys[1]) > gap_split_s):
                    bkey = f"system@{self._format_bucket_stamp(iso)}"
                else:
                    bkey = prev_sys[0]
                active_legacy_key["__system__"] = (bkey, ts)
                sys_bucket = _ensure_bucket(bkey, "system", iso, ts, is_system=True)
                _push_entry(sys_bucket, e, iso, ts)

        # Re-sort entries chronologically inside each bucket after Pass 2
        for b in buckets_by_key.values():
            b["entries"].sort(key=lambda item: int(item.get("seq") or 0))

        results: list[dict[str, Any]] = []
        for b in buckets_by_key.values():
            b_entries: list[dict[str, Any]] = b["entries"]
            turns_map: dict[str, dict[str, Any]] = {}
            turns_order: list[str] = []
            hardware_events: list[dict[str, Any]] = []

            def _ensure_turn(tkey: str, entry_ref: dict[str, Any]) -> dict[str, Any]:
                if tkey not in turns_map:
                    turns_order.append(tkey)
                    turns_map[tkey] = {
                        "turn_id": tkey,
                        "started_at_iso": entry_ref.get("timestamp_iso"),
                        "ended_at_iso": entry_ref.get("timestamp_iso"),
                        "status": "ok",
                        "title": "",
                        "provider": entry_ref.get("provider"),
                        "model": entry_ref.get("model"),
                        "latency_ms": None,
                        "user_text": "",
                        "reply_text": "",
                        "reasoning": "",
                        "action": "none",
                        "react_rounds": 0,
                        "harness_steps": [],
                        "tool_calls": [],
                        "vlm_inspections": [],
                        "llm_meta": {},
                        "trace_ids": [],
                    }
                return turns_map[tkey]

            for e in b_entries:
                kind = str(e.get("kind") or "")
                tid = str(e.get("turn_id") or "").strip()
                payload = e.get("payload") if isinstance(e.get("payload"), dict) else {}

                if kind in ("vla_ipc", "ws_event") and not tid:
                    hardware_events.append(e)
                    continue

                tkey = tid or f"ev-{e.get('id')}"
                turn = _ensure_turn(tkey, e)
                turn["trace_ids"].append(e.get("id"))
                ts_iso = str(e.get("timestamp_iso") or "")
                if ts_iso and (not turn["ended_at_iso"] or ts_iso > str(turn["ended_at_iso"])):
                    turn["ended_at_iso"] = ts_iso
                if e.get("status") == "error":
                    turn["status"] = "error"
                elif e.get("status") == "warning" and turn["status"] != "error":
                    turn["status"] = "warning"

                if kind == "llm_turn":
                    turn["title"] = str(e.get("title") or turn["title"])
                    turn["provider"] = e.get("provider") or turn["provider"]
                    turn["model"] = e.get("model") or turn["model"]
                    if e.get("latency_ms") is not None:
                        turn["latency_ms"] = e.get("latency_ms")
                    if payload.get("user_text"):
                        turn["user_text"] = str(payload["user_text"])
                    elif payload.get("role") == "user" and payload.get("text"):
                        turn["user_text"] = str(payload["text"])
                    if payload.get("reply"):
                        turn["reply_text"] = str(payload["reply"])
                    elif payload.get("role") == "assistant" and payload.get("text"):
                        turn["reply_text"] = str(payload["text"])
                    elif not turn["reply_text"] and e.get("summary"):
                        turn["reply_text"] = str(e.get("summary"))
                    if e.get("reasoning"):
                        turn["reasoning"] = str(e["reasoning"])
                    if payload.get("action"):
                        turn["action"] = str(payload["action"])
                    if isinstance(payload.get("react_rounds"), int):
                        turn["react_rounds"] = payload["react_rounds"]
                    if isinstance(payload.get("harness_steps"), list) and payload["harness_steps"]:
                        turn["harness_steps"] = payload["harness_steps"]
                    if isinstance(payload.get("llm_meta"), dict):
                        turn["llm_meta"] = payload["llm_meta"]
                    if isinstance(payload.get("tool_events"), list) and payload["tool_events"]:
                        turn["tool_calls"] = payload["tool_events"]
                elif kind == "vlm_inspect":
                    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
                    inv = payload.get("inventory") if isinstance(payload.get("inventory"), dict) else {}
                    turn["vlm_inspections"].append(
                        {
                            "id": e.get("id"),
                            "timestamp_iso": ts_iso,
                            "inspection_id": payload.get("inspection_id") or meta.get("inspection_id"),
                            "provider": e.get("provider") or meta.get("provider"),
                            "model": e.get("model") or meta.get("model"),
                            "latency_ms": e.get("latency_ms"),
                            "camera_views": payload.get("camera_views") or meta.get("camera_views") or [],
                            "frame_urls": payload.get("frame_urls") or meta.get("frame_urls") or {},
                            "inventory": inv,
                            "notes": str(e.get("reasoning") or inv.get("notes") or ""),
                            "summary": str(e.get("summary") or ""),
                            "status": e.get("status"),
                        }
                    )
                elif kind == "tool_exec":
                    # Avoid double-counting ToolExecutor wrapper ("Voice/API Tool · ...") when ReAct "R1 · ..." also exists
                    title_s = str(e.get("title") or "")
                    if title_s.startswith("Voice/API Tool"):
                        continue
                    call_id = str(payload.get("call_id") or e.get("id"))
                    existing_ids = {str(tc.get("call_id") or "") for tc in turn["tool_calls"]}
                    if call_id not in existing_ids:
                        tname = title_s.split("·", 1)[-1].strip() if "·" in title_s else str(payload.get("tool") or title_s)
                        turn["tool_calls"].append(
                            {
                                "call_id": call_id,
                                "name": tname,
                                "round": payload.get("round"),
                                "arguments": payload.get("arguments") or {},
                                "result": payload.get("result") or {},
                                "duration_ms": e.get("latency_ms"),
                                "summary": str(e.get("summary") or ""),
                                "reasoning": str(e.get("reasoning") or ""),
                                "status": e.get("status"),
                                "visual_analysis": payload.get("visual_analysis"),
                                "telemetry": payload.get("telemetry"),
                            }
                        )

            # Synthesize steps for historical/interrupted turns that have tool/VLM events but no final llm_turn record
            turns_list: list[dict[str, Any]] = []
            for tk in turns_order:
                t = turns_map[tk]
                if not t["harness_steps"] and (t["vlm_inspections"] or t["tool_calls"]):
                    synth_steps: list[dict[str, Any]] = []
                    for vi in t["vlm_inspections"]:
                        synth_steps.append(
                            {
                                "step": len(synth_steps) + 1,
                                "stage": "vlm_inspect",
                                "label": f"VLM 双摄识物 · {vi.get('model') or 'vlm'}",
                                "status": vi.get("status") or "ok",
                                "latency_ms": vi.get("latency_ms") or 0.0,
                                "detail": (vi.get("summary") or "") + (f"\n画面分析：{vi['notes']}" if vi.get("notes") else ""),
                                "visual_analysis": {
                                    "camera_views": vi.get("camera_views") or [],
                                    "frame_urls": vi.get("frame_urls") or {},
                                    "notes": vi.get("notes") or "",
                                    "on_mat": (vi.get("inventory") or {}).get("on_mat_counts") or {},
                                    "bins": (vi.get("inventory") or {}).get("bin_counts") or {},
                                    "confidence": (vi.get("inventory") or {}).get("confidence"),
                                },
                            }
                        )
                    for tc in t["tool_calls"]:
                        synth_steps.append(
                            {
                                "step": len(synth_steps) + 1,
                                "stage": "tool_exec",
                                "label": f"Tool · {tc.get('name')} (R{tc.get('round') or '?'})",
                                "status": tc.get("status") or "ok",
                                "latency_ms": tc.get("duration_ms") or 0.0,
                                "detail": tc.get("summary") or str((tc.get("arguments") or {}).get("reason") or ""),
                                "tool_name": tc.get("name"),
                                "tool_args": tc.get("arguments") or {},
                                "telemetry": tc.get("telemetry"),
                            }
                        )
                    t["harness_steps"] = synth_steps
                    if not t["title"]:
                        t["title"] = f"中断/未闭合轮次 · {tk}"
                        t["status"] = "warning"
                turns_list.append(t)

            # Derive human-readable session title & aggregate stats
            first_user = next((t["user_text"] for t in turns_list if t.get("user_text")), "")
            first_reply = next((t["reply_text"] for t in turns_list if t.get("reply_text")), "")
            models_seen = []
            for t in turns_list:
                m = str(t.get("model") or "").strip()
                if m and m not in models_seen:
                    models_seen.append(m)
            total_tools = sum(len(t["tool_calls"]) for t in turns_list)
            total_vlm = sum(len(t["vlm_inspections"]) for t in turns_list)
            has_cot = any(bool(t.get("reasoning")) for t in turns_list) or any(
                bool(st.get("thought")) for t in turns_list for st in (t.get("harness_steps") or [])
            )
            sess_status = "ok"
            if any(t["status"] == "error" for t in turns_list) or any(e.get("status") == "error" for e in hardware_events):
                sess_status = "error"
            elif any(t["status"] == "warning" for t in turns_list) or any(e.get("status") == "warning" for e in hardware_events):
                sess_status = "warning"

            if b["is_system_only"]:
                display_title = str(b_entries[-1].get("title") or "系统与硬件事件")
            else:
                fallback_tools = " → ".join(
                    str(tc.get("name") or "")
                    for t in turns_list
                    for tc in (t.get("tool_calls") or [])
                    if tc.get("name")
                )
                display_title = (
                    first_user
                    or first_reply
                    or (f"工具执行：{fallback_tools}" if fallback_tools else f"会话 {b['session_id']}")
                )[:80]

            results.append(
                {
                    "session_key": b["session_key"],
                    "session_id": b["session_id"],
                    "is_system_only": b["is_system_only"],
                    "title": display_title,
                    "started_at_iso": b["started_at_iso"],
                    "last_timestamp_iso": b["last_timestamp_iso"],
                    "max_seq": b["max_seq"],
                    "status": sess_status,
                    "models": models_seen,
                    "turn_count": len(turns_list),
                    "tool_call_count": total_tools,
                    "vlm_count": total_vlm,
                    "hardware_event_count": len(hardware_events),
                    "total_events": len(b_entries),
                    "has_reasoning": has_cot,
                    "turns": turns_list,
                    "hardware_events": hardware_events,
                    "raw_events": b_entries,
                }
            )

        # Newest session on top!
        results.sort(key=lambda s: (str(s.get("last_timestamp_iso") or ""), int(s.get("max_seq") or 0)), reverse=True)
        return results

    def list_sessions(self, *, limit: int = 50, include_system: bool = False) -> list[dict[str, Any]]:
        buckets = self._build_session_buckets()
        if not include_system:
            buckets = [b for b in buckets if not b.get("is_system_only")]
        out: list[dict[str, Any]] = []
        for b in buckets[: max(1, min(int(limit), 200))]:
            out.append(
                {
                    k: v
                    for k, v in b.items()
                    if k not in ("turns", "hardware_events", "raw_events")
                }
            )
        return out

    def get_session_detail(self, session_key: str) -> dict[str, Any] | None:
        target = session_key.strip()
        if not target:
            return None
        for b in self._build_session_buckets():
            if b["session_key"] == target or b["session_id"] == target:
                return b
        return None

    def clear(self) -> int:
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
            if self._persist_path is not None and self._persist_path.is_file():
                with contextlib.suppress(OSError):
                    self._persist_path.unlink()
            return n
