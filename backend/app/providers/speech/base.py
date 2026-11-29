"""Speech provider protocols: ASRProvider, TTSProvider, RealtimeProvider."""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ASRProvider(Protocol):
    def transcribe_16k(self, samples_16k: np.ndarray) -> dict[str, Any]: ...


@runtime_checkable
class TTSProvider(Protocol):
    def synthesize(
        self,
        text: str,
        *,
        engine: str = "kokoro_v1_1",
        kokoro_sid: int = 57,
        speed: float = 0.96,
        pitch_semitones: float = 0.0,
        blend_speaker_id: int | None = None,
        blend_weight: float = 0.0,
    ) -> dict[str, Any]: ...


@runtime_checkable
class RealtimeProvider(Protocol):
    async def mint_client_secret(self, **kwargs: Any) -> dict[str, Any]: ...
