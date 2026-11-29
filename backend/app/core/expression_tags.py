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


def extract_expression_tags(text: str) -> tuple[str, list[dict[str, str]]]:
    import re

    events: list[dict[str, str]] = []
    cleaned = re.sub(r"\[(?:emotion|gesture|mood)\s*:[^\]]+\]", "", text, flags=re.IGNORECASE).strip()
    return cleaned, events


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
    def feed(self, delta: str) -> tuple[str, list[dict[str, str]]]:
        return delta, []

    def flush(self) -> tuple[str, list[dict[str, str]]]:
        return "", []
