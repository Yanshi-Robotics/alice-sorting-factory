"""CPU sherpa-onnx speech engine (Silero VAD v5, SenseVoice INT8, Kokoro v1.1 / Matcha) & OpenAI TTS helper.

Custom local Kokoro v1.1 voice controls (0 GB GPU VRAM, $0 API cost):
- All 55 native Mandarin female voices (`sid 3..57`, default `sid=57 zf_099` cyber factory chief dispatcher)
- Native speed modulation (`tts_speed`: 0.80..1.20)
- Duration-preserving CPU phase-vocoder pitch shift (`tts_pitch_semitones`: -3.0..+3.0,
  zero-overhead pass-through when 0.0)
- Real latent-space speaker-embedding blending in `kokoro-multi-lang-v1_1/voices.bin`
  (`kokoro_blend_speaker_id`, `kokoro_blend_weight`) with bounded LRU caching and zero temp-file leaks.
"""
from __future__ import annotations

import asyncio
import base64
import io
import struct
import tempfile
import threading
import time
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import sherpa_onnx
from fastapi import HTTPException

from app.domains.factory.domain import ALICE_TTS_VOCAL_INSTRUCTIONS
from app.infra.health import DEFAULT_MODELS_DIR
from app.infra.secrets import load_key_in_memory, resolve_proxy_candidates
from app.infra.settings import (
    AppRuntimeSettings,
    KOKORO_ID_TO_NAME,
    LocalTtsEngine,
    SUPPORTED_GEMINI_VOICES,
    SUPPORTED_OPENAI_TTS_VOICES,
    VoiceTier,
)

_GEMINI_VOICE_MAP = {v.lower(): v for v in SUPPORTED_GEMINI_VOICES}

NORMAL_VAD_THRESHOLD = 0.50
PLAYBACK_VAD_THRESHOLD = 0.85
MAX_NO_VAD_SAMPLES = 16000 * 30  # 30 seconds cap when VAD is unavailable

_KOKORO_NUM_SPEAKERS = 103
_KOKORO_VOICE_STEPS = 510
_KOKORO_VOICE_DIM = 256
_KOKORO_EXPECTED_FLOATS = _KOKORO_NUM_SPEAKERS * _KOKORO_VOICE_STEPS * _KOKORO_VOICE_DIM
_KOKORO_BLEND_SLOT_SID = 0
_MAX_BLENDED_TTS_CACHE = 2


def float_pcm_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def pitch_shift_pcm_float(
    samples: np.ndarray,
    sample_rate: int,
    semitones: float,
) -> np.ndarray:
    """Duration-preserving CPU STFT phase-vocoder pitch shifter in pure NumPy.

    - Zero-overhead pass-through when `abs(semitones) < 1e-4`.
    - Clamps `semitones` safely to `[-3.0, +3.0]`.
    - Preserves exact sample length (duration) and peak headroom with zero edge spikes.
    """
    if abs(float(semitones)) < 1e-4 or len(samples) == 0:
        return np.asarray(samples, dtype=np.float32)

    x = np.asarray(samples, dtype=np.float32)
    orig_len = len(x)
    clamped_st = max(-3.0, min(3.0, float(semitones)))
    factor = 2.0 ** (clamped_st / 12.0)

    n_fft = 1024 if sample_rate >= 20000 else 512
    ha = n_fft // 4
    if orig_len < n_fft:
        # Very short fragment: edge-safe resampling fallback
        stretched_len = max(2, int(round(orig_len * factor)))
        xp_s = np.linspace(0.0, orig_len - 1, stretched_len, dtype=np.float64)
        tmp = np.interp(xp_s, np.arange(orig_len, dtype=np.float64), x)
        xp_o = np.linspace(0.0, len(tmp) - 1, orig_len, dtype=np.float64)
        return np.clip(
            np.interp(xp_o, np.arange(len(tmp), dtype=np.float64), tmp), -0.99, 0.99
        ).astype(np.float32)

    in_peak = float(np.max(np.abs(x)))
    pad = n_fft // 2
    x_pad = np.pad(x, (pad, pad + ha), mode="constant")
    hs = max(32, int(round(ha * factor)))

    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(x_pad) - n_fft) // ha
    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * ha
    frames = x_pad[idx] * win[None, :]

    spec = np.fft.rfft(frames, axis=1)
    mag = np.abs(spec)
    ph = np.angle(spec)

    omega = (2.0 * np.pi * np.arange(spec.shape[1], dtype=np.float64)) / float(n_fft)
    dphi = np.zeros_like(ph, dtype=np.float64)
    if n_frames > 1:
        diff = ph[1:] - ph[:-1] - omega[None, :] * ha
        dphi[1:] = (diff + np.pi) % (2.0 * np.pi) - np.pi
    inst_freq = omega[None, :] + dphi / float(ha)
    syn_ph = np.empty_like(ph, dtype=np.float64)
    syn_ph[0] = ph[0]
    if n_frames > 1:
        syn_ph[1:] = ph[0] + np.cumsum(inst_freq[1:] * float(hs), axis=0)

    syn_frames = (
        np.fft.irfft(mag * np.exp(1j * syn_ph), n=n_fft, axis=1).real.astype(np.float32)
        * win[None, :]
    )

    out_len = (n_frames - 1) * hs + n_fft
    y = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)
    w2 = win * win
    for i in range(n_frames):
        s = i * hs
        y[s : s + n_fft] += syn_frames[i]
        norm[s : s + n_fft] += w2

    max_norm = float(norm.max())
    thresh = max(1e-3, max_norm * 0.10)
    y = np.where(norm > thresh, y / np.maximum(norm, thresh), 0.0)

    ratio = float(hs) / float(ha)
    start = int(round(pad * ratio))
    span = max(2, int(round(orig_len * ratio)))
    end = min(len(y), start + span)
    y_interior = y[start:end] if end > start + 1 else y

    xp = np.linspace(0.0, max(0, len(y_interior) - 1), orig_len, dtype=np.float64)
    shifted = np.interp(xp, np.arange(len(y_interior), dtype=np.float64), y_interior).astype(
        np.float32
    )

    # Preserve input loudness envelope cleanly without clipping
    out_peak = float(np.max(np.abs(shifted)))
    if out_peak > 1e-6 and in_peak > 1e-6:
        if out_peak > max(0.98, in_peak * 1.15):
            shifted = shifted * (min(0.98, in_peak * 1.05) / out_peak)
    return np.clip(shifted, -0.99, 0.99).astype(np.float32)


_WAV_UNKNOWN_CHUNK_SIZE = 0xFFFFFFFF
_WAV_UNCOMPRESSED_FORMAT_TAGS = frozenset({1, 3, 6, 7})
_WAV_FORMAT_EXTENSIBLE = 0xFFFE
_WAV_SUBFORMAT_BASE_GUID_TAIL = b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"


def _is_valid_riff_chunk_chain(buf: bytes | bytearray, start: int, end: int) -> bool:
    if start >= end:
        return False
    pos = start
    count = 0
    while pos < end:
        if pos + 8 > end:
            return False
        cid = buf[pos : pos + 4]
        first = cid[0]
        if not (65 <= first <= 90 or 97 <= first <= 122):
            return False
        if not all(
            b == 0x20 or 48 <= b <= 57 or 65 <= b <= 90 or 97 <= b <= 122
            for b in cid
        ):
            return False
        csize = struct.unpack_from("<I", buf, pos + 4)[0]
        if csize == _WAV_UNKNOWN_CHUNK_SIZE:
            return False
        next_pos = pos + 8 + csize
        if next_pos > end:
            return False
        if (csize & 1) and next_pos < end:
            next_pos += 1
        pos = next_pos
        count += 1
    return count > 0 and pos == end


def _wav_uncompressed_frame_size(
    fmt_tag: int,
    channels: int,
    block_align: int,
    bits_per_sample: int,
) -> int:
    if fmt_tag not in _WAV_UNCOMPRESSED_FORMAT_TAGS:
        return 0
    if channels <= 0 or bits_per_sample < 8:
        return 0
    min_bytes_per_ch = (bits_per_sample + 7) // 8
    if (
        block_align > 0
        and block_align % channels == 0
        and min_bytes_per_ch <= (block_align // channels) <= 8
    ):
        return block_align
    return channels * min_bytes_per_ch


def _normalize_wav_bytes(wav_bytes: bytes) -> tuple[bytes, int, float]:
    """Normalize streaming WAV headers (e.g., 0xFFFFFFFF RIFF/data sizes) and compute exact duration."""
    default_sr = 24000
    if isinstance(wav_bytes, memoryview):
        wav_bytes = wav_bytes.tobytes()
    if not isinstance(wav_bytes, (bytes, bytearray)):
        return b"", default_sr, 0.0
    if len(wav_bytes) < 12:
        return bytes(wav_bytes), default_sr, 0.0
    if wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return bytes(wav_bytes), default_sr, 0.0

    total_len = len(wav_bytes)
    actual_riff_size = total_len - 8
    if actual_riff_size > _WAV_UNKNOWN_CHUNK_SIZE:
        return bytes(wav_bytes), default_sr, 0.0

    buf = bytearray(wav_bytes)
    orig_riff_size = struct.unpack_from("<I", buf, 4)[0]
    riff_invalid = (
        orig_riff_size == _WAV_UNKNOWN_CHUNK_SIZE
        or orig_riff_size > actual_riff_size
        or orig_riff_size < 4
    )
    patched = False

    fmt_seen = False
    effective_fmt_tag = 0
    sample_rate = 0
    channels = 0
    byte_rate = 0
    block_align = 0
    bits_per_sample = 0
    uncompressed_frame_size = 0
    data_payload_offset: int | None = None
    effective_data_size: int | None = None
    max_chunk_end = 12

    offset = 12
    while offset + 8 <= total_len:
        chunk_id = bytes(buf[offset : offset + 4])
        chunk_size = struct.unpack_from("<I", buf, offset + 4)[0]
        payload_offset = offset + 8
        remaining = total_len - payload_offset

        if chunk_id == b"fmt ":
            if 16 <= chunk_size <= remaining:
                (
                    fmt_tag,
                    channels,
                    sample_rate,
                    byte_rate,
                    block_align,
                    bits_per_sample,
                ) = struct.unpack_from("<HHIIHH", buf, payload_offset)
                effective_fmt_tag = fmt_tag
                if (
                    fmt_tag == _WAV_FORMAT_EXTENSIBLE
                    and chunk_size >= 40
                    and bytes(buf[payload_offset + 26 : payload_offset + 40])
                    == _WAV_SUBFORMAT_BASE_GUID_TAIL
                ):
                    effective_fmt_tag = struct.unpack_from("<H", buf, payload_offset + 24)[0]
                uncompressed_frame_size = _wav_uncompressed_frame_size(
                    effective_fmt_tag, channels, block_align, bits_per_sample
                )
                fmt_seen = True
                max_chunk_end = max(max_chunk_end, payload_offset + chunk_size)
            if chunk_size > remaining:
                break
            if fmt_seen and data_payload_offset is not None:
                break
            offset = payload_offset + chunk_size + (chunk_size & 1)
            continue

        if chunk_id == b"data" and data_payload_offset is None:
            data_payload_offset = payload_offset
            has_valid_trailing_chunks = False
            if chunk_size == 0 and remaining > 0:
                riff_declared_end = 8 + orig_riff_size
                if not riff_invalid and riff_declared_end > payload_offset:
                    has_valid_trailing_chunks = _is_valid_riff_chunk_chain(
                        buf, payload_offset, riff_declared_end
                    )
                if not has_valid_trailing_chunks:
                    has_valid_trailing_chunks = _is_valid_riff_chunk_chain(
                        buf, payload_offset, total_len
                    )
            data_needs_patch = (
                chunk_size == _WAV_UNKNOWN_CHUNK_SIZE
                or chunk_size > remaining
                or (chunk_size == 0 and remaining > 0 and not has_valid_trailing_chunks)
            )
            if data_needs_patch:
                effective_data_size = remaining
                if (
                    uncompressed_frame_size > 1
                    and (effective_data_size % uncompressed_frame_size) != 0
                ):
                    effective_data_size -= effective_data_size % uncompressed_frame_size
                    del buf[payload_offset + effective_data_size :]
                struct.pack_into("<I", buf, offset + 4, effective_data_size)
                patched = True
                max_chunk_end = max(max_chunk_end, payload_offset + effective_data_size)
                break
            effective_data_size = chunk_size
            max_chunk_end = max(max_chunk_end, payload_offset + effective_data_size)
            if fmt_seen:
                break
            offset = payload_offset + chunk_size + (chunk_size & 1)
            continue

        if chunk_size > remaining:
            break
        offset = payload_offset + chunk_size + (chunk_size & 1)

    final_riff_size = len(buf) - 8
    required_riff_size = max(4, max_chunk_end - 8)
    if (
        riff_invalid
        or orig_riff_size > final_riff_size
        or orig_riff_size < required_riff_size
    ):
        struct.pack_into("<I", buf, 4, final_riff_size)
        patched = True

    eff_sr = sample_rate if sample_rate > 0 else default_sr
    duration_ms = 0.0
    if effective_data_size is not None and effective_data_size > 0 and sample_rate > 0:
        if uncompressed_frame_size > 0:
            nframes = effective_data_size // uncompressed_frame_size
            duration_ms = round((nframes / sample_rate) * 1000.0, 1)
        elif byte_rate > 0:
            duration_ms = round((effective_data_size / byte_rate) * 1000.0, 1)

    out_bytes = (
        bytes(buf)
        if patched
        else (bytes(wav_bytes) if isinstance(wav_bytes, bytearray) else wav_bytes)
    )
    return out_bytes, eff_sr, duration_ms


class LocalSpeechEngine:
    """Lazy-initialized pure-CPU sherpa-onnx engine (0 GB GPU VRAM, thread-safe)."""

    def __init__(self, models_dir: Path | None = None, num_threads: int = 4) -> None:
        self.models_dir = models_dir or DEFAULT_MODELS_DIR
        self.num_threads = num_threads
        self._asr_by_lang: dict[str, Any] = {}
        self._asr: Any | None = None
        self._tts_cache: dict[str, Any] = {}
        self._blended_tts_cache: OrderedDict[tuple[int, int, float], Any] = OrderedDict()
        self._kokoro_voices_matrix: np.ndarray | None = None
        self._asr_lock = threading.Lock()
        self._tts_lock = threading.Lock()

    def _find_vad_path(self) -> Path:
        for name in ("silero_vad_v5.onnx", "silero_vad.onnx"):
            p = self.models_dir / name
            if p.is_file():
                return p
        raise FileNotFoundError(f"Silero VAD model missing in {self.models_dir}")

    def _find_sense_voice_dir(self) -> Path:
        dirs = sorted(
            d for d in self.models_dir.glob("sherpa-onnx-sense-voice-*") if d.is_dir()
        )
        if not dirs:
            raise FileNotFoundError(
                f"SenseVoice INT8 directory missing in {self.models_dir}"
            )
        return dirs[-1]

    def is_kokoro_available(self) -> bool:
        kdir = self.models_dir / "kokoro-multi-lang-v1_1"
        return all((kdir / name).is_file() for name in ("model.onnx", "voices.bin", "tokens.txt"))

    def is_matcha_available(self) -> bool:
        mdir = self.models_dir / "matcha-icefall-zh-en"
        return all(
            (mdir / name).is_file()
            for name in ("model-steps-3.onnx", "vocos-16khz-univ.onnx", "tokens.txt", "lexicon.txt")
        )

    def create_vad(
        self,
        *,
        threshold: float = NORMAL_VAD_THRESHOLD,
        min_speech_duration: float = 0.2,
        min_silence_duration: float = 0.4,
    ) -> Any:
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(self._find_vad_path())
        cfg.silero_vad.threshold = float(threshold)
        cfg.silero_vad.min_silence_duration = float(min_silence_duration)
        cfg.silero_vad.min_speech_duration = float(min_speech_duration)
        cfg.silero_vad.window_size = 512
        cfg.sample_rate = 16000
        cfg.num_threads = 2
        cfg.provider = "cpu"
        return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)

    @staticmethod
    def _normalize_sense_voice_lang(language: str | None) -> str:
        raw = (language or "").strip().lower()
        if raw.startswith("en"):
            return "en"
        if raw.startswith("zh"):
            return "zh"
        return "auto"

    def _get_asr(self, language: str | None = None) -> Any:
        sense_lang = self._normalize_sense_voice_lang(language)
        cached = self._asr_by_lang.get(sense_lang)
        if cached is not None:
            return cached
        sv_dir = self._find_sense_voice_dir()
        try:
            rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(sv_dir / "model.int8.onnx"),
                tokens=str(sv_dir / "tokens.txt"),
                num_threads=self.num_threads,
                language=sense_lang,
                use_itn=True,
                provider="cpu",
                debug=False,
            )
        except TypeError:
            rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(sv_dir / "model.int8.onnx"),
                tokens=str(sv_dir / "tokens.txt"),
                num_threads=self.num_threads,
                use_itn=True,
                provider="cpu",
                debug=False,
            )
        self._asr_by_lang[sense_lang] = rec
        if sense_lang == "auto" or self._asr is None:
            self._asr = rec
        return rec

    def _build_kokoro_tts(self, kdir: Path, voices_path: Path) -> Any:
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=str(kdir / "model.onnx"),
                    voices=str(voices_path),
                    tokens=str(kdir / "tokens.txt"),
                    data_dir=str(kdir / "espeak-ng-data"),
                    dict_dir=str(kdir / "dict"),
                    lexicon=f"{kdir / 'lexicon-us-en.txt'},{kdir / 'lexicon-zh.txt'}",
                ),
                provider="cpu",
                num_threads=self.num_threads,
                debug=False,
            ),
            rule_fsts=f"{kdir / 'phone-zh.fst'},{kdir / 'date-zh.fst'},{kdir / 'number-zh.fst'}",
            max_num_sentences=1,
        )
        return sherpa_onnx.OfflineTts(cfg)

    def _get_tts(self, canonical_engine: str) -> Any:
        if canonical_engine in self._tts_cache:
            return self._tts_cache[canonical_engine]
        if canonical_engine == "kokoro_v1_1":
            kdir = self.models_dir / "kokoro-multi-lang-v1_1"
            if not self.is_kokoro_available():
                raise FileNotFoundError(f"Kokoro v1.1 weights missing in {kdir}")
            tts = self._build_kokoro_tts(kdir, kdir / "voices.bin")
        elif canonical_engine == "matcha":
            mdir = self.models_dir / "matcha-icefall-zh-en"
            if not self.is_matcha_available():
                raise FileNotFoundError(f"Matcha zh-en weights missing in {mdir}")
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                        acoustic_model=str(mdir / "model-steps-3.onnx"),
                        vocoder=str(mdir / "vocos-16khz-univ.onnx"),
                        lexicon=str(mdir / "lexicon.txt"),
                        tokens=str(mdir / "tokens.txt"),
                        data_dir=str(mdir / "espeak-ng-data"),
                    ),
                    provider="cpu",
                    num_threads=self.num_threads,
                    debug=False,
                ),
                rule_fsts=f"{mdir / 'phone-zh.fst'},{mdir / 'date-zh.fst'},{mdir / 'number-zh.fst'}",
                max_num_sentences=1,
            )
            tts = sherpa_onnx.OfflineTts(cfg)
        else:
            raise ValueError(f"Unsupported local TTS engine: {canonical_engine}")
        self._tts_cache[canonical_engine] = tts
        return tts

    def _get_kokoro_voices_matrix(self) -> np.ndarray | None:
        if self._kokoro_voices_matrix is not None:
            return self._kokoro_voices_matrix
        kdir = self.models_dir / "kokoro-multi-lang-v1_1"
        vpath = kdir / "voices.bin"
        if not vpath.is_file():
            return None
        raw = np.fromfile(vpath, dtype=np.float32)
        if raw.size != _KOKORO_EXPECTED_FLOATS:
            return None
        self._kokoro_voices_matrix = raw.reshape(
            _KOKORO_NUM_SPEAKERS, _KOKORO_VOICE_STEPS, _KOKORO_VOICE_DIM
        )
        return self._kokoro_voices_matrix

    def _get_blended_kokoro_tts(
        self, sid_a: int, sid_b: int, weight: float
    ) -> Any | None:
        """Create or fetch LRU-cached Kokoro OfflineTts with real interpolated `voices.bin` slot 0."""
        w = round(max(0.0, min(1.0, float(weight))), 2)
        key = (int(sid_a), int(sid_b), w)
        cached = self._blended_tts_cache.get(key)
        if cached is not None:
            self._blended_tts_cache.move_to_end(key)
            return cached

        voices = self._get_kokoro_voices_matrix()
        if voices is None:
            return None
        if not (0 <= sid_a < _KOKORO_NUM_SPEAKERS and 0 <= sid_b < _KOKORO_NUM_SPEAKERS):
            return None

        kdir = self.models_dir / "kokoro-multi-lang-v1_1"
        blended_matrix = voices.copy()
        blended_matrix[_KOKORO_BLEND_SLOT_SID] = (
            (1.0 - w) * voices[sid_a] + w * voices[sid_b]
        ).astype(np.float32)

        with tempfile.TemporaryDirectory(prefix="alice-kokoro-blend-") as td:
            tmp_voices = Path(td) / "voices_blended.bin"
            blended_matrix.tofile(tmp_voices)
            tts = self._build_kokoro_tts(kdir, tmp_voices)

        self._blended_tts_cache[key] = tts
        while len(self._blended_tts_cache) > _MAX_BLENDED_TTS_CACHE:
            self._blended_tts_cache.popitem(last=False)
        return tts

    def transcribe_16k(
        self, samples_16k: np.ndarray, *, language: str | None = None
    ) -> dict[str, Any]:
        with self._asr_lock:
            asr = self._get_asr(language=language)
            t0 = time.monotonic()
            stream = asr.create_stream()
            stream.accept_waveform(16000, samples_16k.astype(np.float32, copy=False))
            asr.decode_stream(stream)
            dt = time.monotonic() - t0
            text = stream.result.text.strip()
        dur = len(samples_16k) / 16000.0 if len(samples_16k) else 0.0
        return {
            "text": text,
            "latency_ms": round(dt * 1000.0, 1),
            "audio_seconds": round(dur, 3),
            "rtf": round(dt / dur, 4) if dur > 0 else 0.0,
            "language": self._normalize_sense_voice_lang(language),
        }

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
    ) -> dict[str, Any]:
        if engine not in ("kokoro_v1_1", "kokoro", "matcha"):
            raise ValueError(f"Unsupported local TTS engine: {engine}")

        eff_speed = max(0.80, min(1.20, float(speed)))
        eff_pitch = max(-3.0, min(3.0, float(pitch_semitones)))
        eff_blend_w = round(max(0.0, min(1.0, float(blend_weight))), 2)

        fallback_from: str | None = None
        if engine in ("kokoro_v1_1", "kokoro"):
            if self.is_kokoro_available():
                canonical = "kokoro_v1_1"
                reported = engine
            elif self.is_matcha_available():
                canonical = "matcha"
                reported = "matcha"
                fallback_from = engine
            else:
                raise FileNotFoundError(
                    f"Neither Kokoro v1.1 nor Matcha TTS weights found in {self.models_dir}"
                )
        else:
            canonical = "matcha"
            reported = "matcha"

        blend_applied = False
        effective_sid = int(kokoro_sid) if canonical == "kokoro_v1_1" else 0
        with self._tts_lock:
            tts: Any
            gen_sid = effective_sid
            if (
                canonical == "kokoro_v1_1"
                and blend_speaker_id is not None
                and eff_blend_w >= 0.01
                and int(blend_speaker_id) != effective_sid
            ):
                if eff_blend_w >= 1.0:
                    tts = self._get_tts(canonical)
                    gen_sid = int(blend_speaker_id)
                    blend_applied = True
                else:
                    blended_tts = self._get_blended_kokoro_tts(
                        effective_sid, int(blend_speaker_id), eff_blend_w
                    )
                    if blended_tts is not None:
                        tts = blended_tts
                        gen_sid = _KOKORO_BLEND_SLOT_SID
                        blend_applied = True
                    else:
                        tts = self._get_tts(canonical)
            else:
                tts = self._get_tts(canonical)

            t0 = time.monotonic()
            audio = tts.generate(text, sid=gen_sid, speed=eff_speed)
            samples = np.asarray(audio.samples, dtype=np.float32)
            sr = int(audio.sample_rate)

            if sr > 0 and len(samples) > 0 and abs(eff_pitch) >= 1e-4:
                samples = pitch_shift_pcm_float(samples, sr, eff_pitch)
            dt = time.monotonic() - t0

        if sr <= 0 or len(samples) == 0:
            raise ValueError(
                f"TTS engine '{canonical}' produced empty audio for non-speakable text: {text!r}"
            )
        dur = len(samples) / sr
        wav_bytes = float_pcm_to_wav_bytes(samples, sr)
        res: dict[str, Any] = {
            "wav_bytes": wav_bytes,
            "sample_rate": sr,
            "duration_ms": round(dur * 1000.0, 1),
            "latency_ms": round(dt * 1000.0, 1),
            "rtf": round(dt / dur, 4) if dur > 0 else 0.0,
            "engine": f"sherpa-onnx:{reported}",
            "tts_speed": eff_speed,
            "tts_pitch_semitones": eff_pitch,
        }
        if canonical == "kokoro_v1_1":
            res["kokoro_speaker_id"] = effective_sid
            res["speaker_name"] = KOKORO_ID_TO_NAME.get(effective_sid, f"sid_{effective_sid}")
            res["kokoro_blend_speaker_id"] = blend_speaker_id if blend_applied else None
            res["kokoro_blend_weight"] = round(eff_blend_w, 2) if blend_applied else 0.0
            res["blend_applied"] = blend_applied
        if fallback_from is not None:
            res["fallback_from"] = fallback_from
        return res


async def synthesize_openai_tts_wav(
    text: str,
    settings: AppRuntimeSettings,
    client_factory: Any = httpx.AsyncClient,
    *,
    voice_override: str | None = None,
    instructions: str | None = None,
    speed_override: float | None = None,
) -> dict[str, Any]:
    try:
        api_key = load_key_in_memory("openai")
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    eff_voice = (voice_override or settings.openai_tts_voice).strip().lower()
    if eff_voice not in SUPPORTED_OPENAI_TTS_VOICES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported OpenAI TTS voice '{eff_voice}'; "
                f"supported: {', '.join(SUPPORTED_OPENAI_TTS_VOICES)}"
            ),
        )
    eff_instructions = ALICE_TTS_VOCAL_INSTRUCTIONS if instructions is None else instructions
    req_body: dict[str, Any] = {
        "model": settings.openai_tts_model,
        "voice": eff_voice,
        "input": text,
        "response_format": "wav",
    }
    if speed_override is not None:
        req_body["speed"] = max(0.25, min(4.0, float(speed_override)))
    if eff_instructions and not settings.openai_tts_model.startswith("tts-1"):
        req_body["instructions"] = eff_instructions

    t0 = time.monotonic()
    last_err: Exception | None = None
    resp: Any | None = None
    for proxy in resolve_proxy_candidates(
        settings.proxy_mode, settings.socks5_proxy_url
    ):
        try:
            async with client_factory(proxy=proxy, timeout=30.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/audio/speech",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=req_body,
                )
            break
        except Exception as exc:
            last_err = exc
            continue
    if resp is None:
        raise HTTPException(
            status_code=503,
            detail=f"OpenAI TTS unreachable: {type(last_err).__name__}: {last_err}",
        )
    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI TTS returned HTTP {resp.status_code}: {resp.text[:240]}",
        )
    wav_bytes, sr, dur_ms = _normalize_wav_bytes(resp.content)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return {
        "wav_bytes": wav_bytes,
        "sample_rate": sr,
        "duration_ms": dur_ms,
        "latency_ms": round(elapsed_ms, 1),
        "rtf": round(elapsed_ms / dur_ms, 4) if dur_ms > 0 else 0.0,
        "engine": f"openai:{settings.openai_tts_model}/{eff_voice}",
        "voice": eff_voice,
    }


def _extract_gemini_audio_b64(body: Any) -> str | None:
    """Extract base64 audio bytes from Gemini Interactions API TTS response."""
    if not isinstance(body, dict):
        return None
    out_audio = body.get("output_audio") or body.get("outputAudio")
    if isinstance(out_audio, dict) and out_audio.get("data"):
        return str(out_audio["data"])
    for key in ("outputs", "steps", "content"):
        items = body.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "audio" and item.get("data"):
                return str(item["data"])
            nested = _extract_gemini_audio_b64(item)
            if nested:
                return nested
    return None


async def synthesize_gemini_tts_wav(
    text: str,
    settings: AppRuntimeSettings,
    client_factory: Any = httpx.AsyncClient,
    *,
    voice_override: str | None = None,
) -> dict[str, Any]:
    """Synthesize audition WAV via Gemini 3.8 Flash TTS Interactions REST endpoint."""
    try:
        api_key = load_key_in_memory("gemini")
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raw_voice = (voice_override or settings.gemini_voice).strip()
    eff_voice = _GEMINI_VOICE_MAP.get(raw_voice.lower())
    if eff_voice is None:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported Gemini TTS voice '{raw_voice}'; "
                f"supported: {', '.join(SUPPORTED_GEMINI_VOICES)}"
            ),
        )

    req_body: dict[str, Any] = {
        "model": settings.gemini_tts_model,
        "input": text,
        "response_format": {
            "type": "audio",
            "mime_type": "audio/wav",
            "sample_rate": 24000,
        },
        "generation_config": {
            "speech_config": [{"voice": eff_voice}],
        },
    }

    t0 = time.monotonic()
    last_err: Exception | None = None
    resp: Any | None = None
    for proxy in resolve_proxy_candidates(
        settings.proxy_mode, settings.socks5_proxy_url
    ):
        try:
            async with client_factory(proxy=proxy, timeout=30.0) as client:
                resp = await client.post(
                    "https://generativelanguage.googleapis.com/v1beta/interactions",
                    headers={
                        "x-goog-api-key": api_key,
                        "Content-Type": "application/json",
                    },
                    json=req_body,
                )
            break
        except Exception as exc:
            last_err = exc
            continue
    if resp is None:
        raise HTTPException(
            status_code=503,
            detail=f"Gemini TTS unreachable: {type(last_err).__name__}: {last_err}",
        )
    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini TTS returned HTTP {resp.status_code}: {resp.text[:240]}",
        )
    try:
        audio_b64 = _extract_gemini_audio_b64(resp.json())
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Gemini TTS returned invalid JSON: {exc}"
        ) from exc
    if not audio_b64:
        raise HTTPException(
            status_code=502, detail="Gemini TTS response did not include audio payload"
        )

    raw_bytes = base64.b64decode(audio_b64)
    if raw_bytes[:4] == b"RIFF":
        wav_bytes, sr, dur_ms = _normalize_wav_bytes(raw_bytes)
    else:
        pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32767.0
        sr = 24000
        dur_ms = round((len(pcm) / sr) * 1000.0, 1) if len(pcm) else 0.0
        wav_bytes = float_pcm_to_wav_bytes(pcm, sr)

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return {
        "wav_bytes": wav_bytes,
        "sample_rate": sr,
        "duration_ms": dur_ms,
        "latency_ms": round(elapsed_ms, 1),
        "rtf": round(elapsed_ms / dur_ms, 4) if dur_ms > 0 else 0.0,
        "engine": f"gemini:{settings.gemini_tts_model}/{eff_voice}",
        "voice": eff_voice,
    }


async def synthesize_active_voice_wav(
    text: str,
    settings: AppRuntimeSettings,
    speech_engine: LocalSpeechEngine,
    *,
    client_factory: Any = httpx.AsyncClient,
    tier_override: VoiceTier | None = None,
    engine_override: str | None = None,
    local_engine_override: LocalTtsEngine | None = None,
    voice_override: str | None = None,
    kokoro_speaker_id: int | None = None,
    tts_speed: float | None = None,
    tts_pitch_semitones: float | None = None,
    kokoro_blend_speaker_id: int | None = None,
    kokoro_blend_weight: float | None = None,
) -> tuple[dict[str, Any], VoiceTier, str]:
    """Synthesize WAV strictly matching the requested or active tier/voice/speaker without mutating settings."""
    tier: VoiceTier = tier_override or settings.voice_tier

    has_kokoro_override = (
        kokoro_speaker_id is not None or kokoro_blend_speaker_id is not None
    )

    is_gemini_voice_override = (
        voice_override is not None and voice_override.strip().lower() in _GEMINI_VOICE_MAP
    )

    target_backend: str
    local_eng: LocalTtsEngine = settings.local_tts_engine
    if local_engine_override is not None:
        target_backend = "local"
        local_eng = local_engine_override
    elif engine_override in ("kokoro_v1_1", "kokoro", "matcha"):
        target_backend = "local"
        local_eng = engine_override  # type: ignore[assignment]
    elif engine_override == "gemini" or (
        is_gemini_voice_override and engine_override not in ("openai", "realtime")
    ):
        target_backend = "gemini"
    elif engine_override in ("openai", "realtime"):
        target_backend = "openai"
    elif voice_override is not None and not has_kokoro_override:
        target_backend = "gemini" if tier == "gemini_live" else "openai"
    elif has_kokoro_override and voice_override is None:
        target_backend = "local"
        local_eng = (
            "kokoro_v1_1"
            if settings.local_tts_engine == "matcha"
            else settings.local_tts_engine
        )
    elif tier == "cloud_realtime":
        target_backend = "openai"
    elif tier == "gemini_live":
        target_backend = "gemini"
    else:
        # Strict isolation: DeepSeek & Ollama series ALWAYS use local CPU TTS
        target_backend = "local"

    if target_backend == "gemini":
        eff_voice = (
            _GEMINI_VOICE_MAP.get(voice_override.strip().lower(), settings.gemini_voice)
            if voice_override is not None
            else settings.gemini_voice
        )
        mode_label = f"Gemini 系列 · {eff_voice}"
        res = await synthesize_gemini_tts_wav(
            text,
            settings,
            client_factory=client_factory,
            voice_override=eff_voice,
        )
        return res, tier, mode_label

    if target_backend == "openai":
        if voice_override is not None:
            eff_voice = voice_override.strip().lower()
        elif engine_override == "realtime" or tier == "cloud_realtime":
            eff_voice = settings.realtime_voice
        else:
            eff_voice = settings.openai_tts_voice

        if engine_override == "realtime" or tier == "cloud_realtime":
            mode_label = f"OpenAI 系列 · {eff_voice}"
        else:
            mode_label = f"OpenAI TTS 试听 ({eff_voice})"
        res = await synthesize_openai_tts_wav(
            text,
            settings,
            client_factory=client_factory,
            voice_override=eff_voice,
            instructions=ALICE_TTS_VOCAL_INSTRUCTIONS,
            speed_override=tts_speed,
        )
        return res, tier, mode_label

    eff_sid = (
        int(kokoro_speaker_id)
        if kokoro_speaker_id is not None
        else int(settings.kokoro_speaker_id)
    )
    eff_speed = (
        float(tts_speed) if tts_speed is not None else float(settings.tts_speed)
    )
    eff_pitch = (
        float(tts_pitch_semitones)
        if tts_pitch_semitones is not None
        else float(settings.tts_pitch_semitones)
    )
    eff_blend_sid = (
        kokoro_blend_speaker_id
        if kokoro_blend_speaker_id is not None
        else settings.kokoro_blend_speaker_id
    )
    eff_blend_w = (
        float(kokoro_blend_weight)
        if kokoro_blend_weight is not None
        else float(settings.kokoro_blend_weight)
    )

    if tier == "local_offline":
        mode_label = f"Ollama 本地系列 · CPU {local_eng}"
    elif tier == "hybrid_balanced":
        mode_label = f"DeepSeek 系列 · 本机 CPU {local_eng}"
    else:
        mode_label = f"本地 CPU 音色试听 · {local_eng}"
    try:
        res = await asyncio.to_thread(
            speech_engine.synthesize,
            text,
            engine=local_eng,
            kokoro_sid=eff_sid,
            speed=eff_speed,
            pitch_semitones=eff_pitch,
            blend_speaker_id=eff_blend_sid,
            blend_weight=eff_blend_w,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"Local CPU TTS synthesis failed: {exc}"
        ) from exc
    return res, tier, mode_label
