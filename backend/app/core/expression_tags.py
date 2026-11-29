"""Structured emotion & gesture tags for Alice Cyber Sorting Factory."""
from __future__ import annotations

from factory_harness import SUPPORTED_EMOTIONS, SUPPORTED_GESTURES, SUPPORTED_MOODS

VALID_MOODS = SUPPORTED_MOODS

_EMOTION_TO_MOOD: dict[str, str] = {
    "neutral": "idle",
    "warm_smile": "speaking",
    "playful": "speaking",
    "focused_dispatch": "sorting",
    "scanning": "scanning",
    "celebrating": "celebrating",
    "apologetic": "warning",
    "alert_warning": "warning",
    "curious": "listening",
    "surprised": "speaking",
}

_MOOD_TO_EXPRESSION: dict[str, tuple[str, str]] = {
    "idle": ("warm_smile", "none"),
    "listening": ("curious", "nod"),
    "speaking": ("warm_smile", "none"),
    "sorting": ("focused_dispatch", "dispatch_command"),
    "scanning": ("scanning", "scan_console"),
    "warning": ("alert_warning", "bow"),
    "celebrating": ("celebrating", "celebrate"),
}


def normalize_emotion(raw: str | None) -> str | None:
    if not raw:
        return None
    clean = raw.strip().lower()
    if clean == "focused_serving":
        return "focused_dispatch"
    return clean if clean in SUPPORTED_EMOTIONS else None


def normalize_gesture(raw: str | None) -> str | None:
    if not raw:
        return None
    clean = raw.strip().lower()
    if clean == "serve":
        return "dispatch_command"
    if clean == "point_tv":
        return "point_wall"
    return clean if clean in SUPPORTED_GESTURES else None


def emotion_to_mood(emotion: str) -> str:
    return _EMOTION_TO_MOOD.get(emotion, "speaking")


def mood_to_expression(mood: str) -> tuple[str, str]:
    return _MOOD_TO_EXPRESSION.get(mood, ("warm_smile", "none"))


def build_expression_event(emotion: str, gesture: str) -> dict[str, str]:
    e = normalize_emotion(emotion) or "warm_smile"
    g = normalize_gesture(gesture) or "none"
    return {
        "type": "alice.expression",
        "emotion": e,
        "gesture": g,
        "mood": emotion_to_mood(e),
    }


import re
from typing import Any


_TAG_REGEX = re.compile(r"\[(emotion|gesture|mood)\s*[:=]\s*([a-zA-Z0-9_\-]+)\]", re.IGNORECASE)


class ExpressionParseResult(tuple):
    """Tuple-compatible `(clean_text, events)` result that also exposes `.clean_text`, `.emotion`, `.gesture`, `.events`."""

    clean_text: str
    events: list[dict[str, str]]
    emotion: str | None
    gesture: str | None

    def __new__(
        cls,
        clean_text: str,
        events: list[dict[str, str]],
        emotion: str | None = None,
        gesture: str | None = None,
    ) -> "ExpressionParseResult":
        obj = super().__new__(cls, (clean_text, events))
        obj.clean_text = clean_text
        obj.events = events
        obj.emotion = emotion
        obj.gesture = gesture
        return obj


def extract_expression_tags(text: str) -> ExpressionParseResult:
    raw = text or ""
    emotion: str | None = None
    gesture: str | None = None
    events: list[dict[str, str]] = []

    def _collect(match: re.Match[str]) -> str:
        nonlocal emotion, gesture
        kind = match.group(1).lower()
        val = match.group(2).lower()
        if kind == "emotion":
            norm = normalize_emotion(val)
            if norm:
                emotion = norm
        elif kind == "gesture":
            norm = normalize_gesture(val)
            if norm:
                gesture = norm
        elif kind == "mood" and val in VALID_MOODS:
            m_emo, m_gest = mood_to_expression(val)
            if emotion is None:
                emotion = m_emo
            if gesture is None and m_gest != "none":
                gesture = m_gest
        return ""

    cleaned = _TAG_REGEX.sub(_collect, raw)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if emotion is not None or gesture is not None:
        events.append(build_expression_event(emotion or "warm_smile", gesture or "none"))
    return ExpressionParseResult(cleaned, events, emotion=emotion, gesture=gesture)


def infer_expression_from_text(text: str) -> tuple[str, str]:
    clean = text.strip()
    if any(k in clean for k in ("欢迎", "赛博分拣工厂", "你好", "嗨")):
        return "warm_smile", "wave"
    if any(k in clean for k in ("异物", "急停", "警告", "失败", "无法")):
        return "alert_warning", "bow"
    if any(k in clean for k in ("扫描", "盘点", "识别", "看看")):
        return "scanning", "scan_console"
    if any(k in clean for k in ("完成", "归位", "太棒", "搞定")):
        return "celebrating", "celebrate"
    if any(k in clean for k in ("分拣", "开工", "机械臂", "监控")):
        return "focused_dispatch", "point_wall"
    return "warm_smile", "nod"


class StreamingExpressionTagParser:
    """Streaming parser that strips inline `[emotion=...][gesture=...]` tags and tracks emitted events."""

    def __init__(self) -> None:
        self._buf: str = ""
        self.emitted_any_event: bool = False

    def reset(self) -> None:
        self._buf = ""
        self.emitted_any_event = False

    def feed(self, delta: str) -> tuple[str, list[dict[str, str]]]:
        if not delta:
            return "", []
        text = self._buf + delta
        self._buf = ""
        events: list[dict[str, str]] = []

        # Hold back a trailing partial bracket tag if it could still complete
        last_open = text.rfind("[")
        last_close = text.rfind("]")
        emit_part = text
        if last_open > last_close and len(text) - last_open <= 48:
            emit_part = text[:last_open]
            self._buf = text[last_open:]

        if not emit_part:
            return "", events

        if "[" in emit_part:
            parsed = extract_expression_tags(emit_part)
            if parsed.events:
                self.emitted_any_event = True
                events.extend(parsed.events)
            # Preserve surrounding spaces for streaming deltas when only tags were removed
            cleaned = _TAG_REGEX.sub("", emit_part)
            return cleaned, events
        return emit_part, events

    def flush(self) -> tuple[str, list[dict[str, str]]]:
        if not self._buf:
            return "", []
        rem = self._buf
        self._buf = ""
        parsed = extract_expression_tags(rem)
        if parsed.events:
            self.emitted_any_event = True
        return _TAG_REGEX.sub("", rem), list(parsed.events)
