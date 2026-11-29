"""ASR hallucination filter, language drift monitor, session cost guard, and vla-ipc-v2 message builders."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .contracts import EffectiveLanguage

# Silence / prompt-echo hallucination filter (protects gpt-4o-transcribe & Whisper).
_SILENCE_HALLUCINATIONS: frozenset[str] = frozenset(
    {
        "字幕由",
        "谢谢观看",
        "感谢观看",
        "请订阅",
        "amara.org",
        "thanks for watching",
        "subscribe",
        "这是赛博分拣工厂工作台",
        "请把绿垫上的夏威夷果仁酥",
        "this is the cyber sorting factory bench",
    }
)


def is_asr_hallucination(text: str) -> bool:
    clean = text.strip()
    if not clean:
        return True
    low = clean.lower()
    if any(tok in low for tok in _SILENCE_HALLUCINATIONS):
        return True
    # Catch keyword-list echo (e.g. 4+ enumeration commas '、' in a short phrase)
    if clean.count("、") >= 4 and len(clean) < 120:
        return True
    return False


def detect_language_drift(text: str, target_lang: EffectiveLanguage) -> bool:
    clean = text.strip()
    if len(clean) < 8:
        return False
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", clean))
    latin_words = re.findall(r"\b[A-Za-z]{2,}\b", clean)
    # Ignore normal domain nouns like Alice, SO-101, VLA, SmolVLA, VLM, OK
    allowed = {"alice", "vla", "vlm", "smolvla", "groot", "ok", "top", "wrist", "main", "bin", "station"}
    non_domain_latin = [w for w in latin_words if w.lower() not in allowed]
    if target_lang == "zh-CN":
        return cjk_count == 0 and len(non_domain_latin) >= 4
    return cjk_count >= 4 and len(non_domain_latin) < 3


@dataclass
class SessionCostGuard:
    warn_usd: float = 1.00
    max_usd: float = 2.50
    total_usd: float = 0.0
    warned: bool = False
    tripped: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)

    def add_cost(self, delta_usd: float, *, source: str = "realtime") -> dict[str, Any]:
        delta = max(0.0, float(delta_usd))
        self.total_usd = round(self.total_usd + delta, 6)
        self.events.append({"source": source, "delta_usd": delta, "total_usd": self.total_usd})
        if self.warn_usd > 0 and self.total_usd >= self.warn_usd:
            self.warned = True
        if self.max_usd > 0 and self.total_usd >= self.max_usd:
            self.tripped = True
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_usd": round(self.total_usd, 4),
            "warn_usd": self.warn_usd,
            "max_usd": self.max_usd,
            "warned": self.warned,
            "tripped": self.tripped,
        }


# vla-ipc-v2 NDJSON protocol helpers
VLA_IPC_VERSION = "vla-ipc-v2"


def encode_ipc_message(msg_type: str, **payload: Any) -> str:
    return json.dumps({"ipc": VLA_IPC_VERSION, "type": msg_type, **payload}, ensure_ascii=False) + "\n"


def decode_ipc_line(line: str) -> dict[str, Any] | None:
    clean = line.strip()
    if not clean or not clean.startswith("{"):
        return None
    try:
        obj = json.loads(clean)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None
