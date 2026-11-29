"""Pluggable streaming TTS provider interface (v0.4).

Decouples conversation & WebSocket layers from specific TTS engines so local CPU
(`sherpa-onnx` Kokoro v1.1 / Matcha), optional local GPU streaming (`Qwen3-TTS-12Hz-0.6B`),
and cloud TTS (`OpenAI gpt-4o-mini-tts`) all share one clean async chunk protocol.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from app.infra.settings import AppRuntimeSettings


@dataclass(frozen=True)
class PcmAudioChunk:
    """Single streamed or complete synthesized audio frame."""

    pcm_bytes: bytes
    sample_rate: int
    chunk_index: int
    is_final: bool
    engine: str
    latency_ms: float = 0.0
    duration_ms: float = 0.0
    wav_bytes: bytes | None = None
    meta: dict[str, Any] | None = None


@runtime_checkable
class StreamingTtsProvider(Protocol):
    """Unified async streaming TTS provider contract."""

    @property
    def provider_id(self) -> str: ...

    def is_available(self) -> bool: ...

    def synthesize_stream(
        self,
        text: str,
        settings: AppRuntimeSettings,
    ) -> AsyncIterator[PcmAudioChunk]: ...


class LocalSherpaTtsProvider:
    """Adapter wrapping CPU `LocalSpeechEngine` (Kokoro v1.1 / Matcha) into `StreamingTtsProvider`."""

    def __init__(self, speech_engine: Any) -> None:
        self._engine = speech_engine

    @property
    def provider_id(self) -> str:
        return "local_sherpa"

    def is_available(self) -> bool:
        return bool(
            self._engine.is_kokoro_available() or self._engine.is_matcha_available()
        )

    async def synthesize_stream(
        self,
        text: str,
        settings: AppRuntimeSettings,
    ) -> AsyncIterator[PcmAudioChunk]:
        res = await asyncio.to_thread(
            self._engine.synthesize,
            text,
            engine=settings.local_tts_engine,
            kokoro_sid=settings.kokoro_speaker_id,
            speed=settings.tts_speed,
            pitch_semitones=settings.tts_pitch_semitones,
            blend_speaker_id=settings.kokoro_blend_speaker_id,
            blend_weight=settings.kokoro_blend_weight,
        )
        wav_bytes: bytes = res["wav_bytes"]
        # Strip standard 44-byte RIFF/WAVE header if present for raw PCM16 preview
        pcm_bytes = wav_bytes[44:] if len(wav_bytes) > 44 and wav_bytes[:4] == b"RIFF" else wav_bytes
        yield PcmAudioChunk(
            pcm_bytes=pcm_bytes,
            sample_rate=int(res["sample_rate"]),
            chunk_index=0,
            is_final=True,
            engine=str(res["engine"]),
            latency_ms=float(res["latency_ms"]),
            duration_ms=float(res["duration_ms"]),
            wav_bytes=wav_bytes,
            meta={
                "kokoro_speaker_id": res.get("kokoro_speaker_id"),
                "speaker_name": res.get("speaker_name"),
                "rtf": res.get("rtf"),
            },
        )
