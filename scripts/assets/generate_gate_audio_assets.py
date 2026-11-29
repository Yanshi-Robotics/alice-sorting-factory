#!/usr/bin/env python3
"""Generate static Cyber Gate audio cues (Apache-2.0 / procedural + Kokoro v1.1 Apache-2.0):

1. `frontend/public/audio/gate_welcome_pa.wav`
   Fixed electronic female facility PA announcement:
   "Access granted. Welcome to Alice Sorting Factory."
   Synthesized offline via local Kokoro v1.1 English female speaker (`sid=1`, `af_sol`)
   and processed through crisp cyberpunk PA intercom EQ, subtle harmonic doubling,
   and industrial airlock slapback ambience.

2. `frontend/public/audio/gate_blast_door_open.wav`
   Layered cinema-grade armored blast-door opening SFX (~2.15 s):
   clearance chime -> pneumatic seal depressurization -> steel deadbolt clunk ->
   heavy hydraulic sliding door rumble -> damped end-stop lock thud.
"""
from __future__ import annotations

import math
import sys
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

OUT_DIR = REPO_ROOT / "frontend" / "public" / "audio"
MODELS_DIR = REPO_ROOT / "backend" / "models"


def write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(samples))) if len(samples) else 1.0
    if peak > 0.94:
        samples = samples * (0.94 / peak)
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def one_pole_highpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = rc / (rc + dt)
    y = np.zeros_like(x, dtype=np.float32)
    prev_y = 0.0
    prev_x = 0.0
    for i in range(len(x)):
        xi = float(x[i])
        yi = alpha * (prev_y + xi - prev_x)
        y[i] = yi
        prev_y = yi
        prev_x = xi
    return y


def one_pole_lowpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = dt / (rc + dt)
    y = np.zeros_like(x, dtype=np.float32)
    prev = 0.0
    for i in range(len(x)):
        prev = prev + alpha * (float(x[i]) - prev)
        y[i] = prev
    return y


def apply_cyber_pa_fx(raw: np.ndarray, sr: int) -> np.ndarray:
    """Transform clean female speech into a crisp, futuristic electronic PA announcer voice."""
    x = np.asarray(raw, dtype=np.float32)
    # Trim leading/trailing dead silence
    nz = np.where(np.abs(x) > 0.008)[0]
    if len(nz) > 0:
        x = x[max(0, nz[0] - int(sr * 0.04)) : min(len(x), nz[-1] + int(sr * 0.14))]

    # 1. Clean PA intercom bandpass (260 Hz - 5400 Hz) + bright presence lift
    bp = one_pole_lowpass(one_pole_highpass(x, sr, 260.0), sr, 5400.0)
    hi = one_pole_highpass(bp, sr, 1800.0)
    voice = bp * 0.86 + hi * 0.28

    # 2. Subtle electronic chorus / micro-doubling (gives cool AI PA sheen without hurting intelligibility)
    t = np.arange(len(voice), dtype=np.float32) / sr
    delay_ms = 6.5 + 1.8 * np.sin(2.0 * np.pi * 2.4 * t)
    idx_f = np.clip(np.arange(len(voice), dtype=np.float32) - delay_ms * sr / 1000.0, 0, len(voice) - 2)
    idx0 = idx_f.astype(np.int32)
    frac = idx_f - idx0
    chorus = voice[idx0] * (1.0 - frac) + voice[idx0 + 1] * frac

    # Subtle metallic ring-mod sheen (very light 1.8% high-frequency electronic sparkle)
    shimmer = hi * np.sin(2.0 * np.pi * 92.0 * t) * 0.06
    core = voice * 0.78 + chorus * 0.24 + shimmer

    # 3. Soft broadcast limiter/compression for even PA loudness
    core = np.tanh(core * 1.45) * 0.80

    # 4. Industrial bay slapback reverb tail (85ms + 175ms + 290ms taps)
    tail = int(sr * 0.45)
    out = np.zeros(len(core) + tail, dtype=np.float32)
    out[: len(core)] += core
    for delay_s, gain, lp_hz in ((0.082, 0.22, 3400.0), (0.168, 0.12, 2400.0), (0.285, 0.06, 1700.0)):
        d = int(sr * delay_s)
        wet = one_pole_lowpass(core, sr, lp_hz) * gain
        out[d : d + len(wet)] += wet

    # Soft fade-in / fade-out
    fade_in = min(int(sr * 0.015), len(out))
    fade_out = min(int(sr * 0.06), len(out))
    out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    peak = float(np.max(np.abs(out))) or 1.0
    return (out / peak * 0.88).astype(np.float32)


def generate_welcome_pa_wav() -> Path:
    from app.providers.speech.local_sherpa import LocalSpeechEngine

    engine = LocalSpeechEngine(models_dir=MODELS_DIR)
    # Use Kokoro v1.1 English female speaker sid=1 (af_sol) at composed PA cadence (0.97x)
    text = "Access granted. Welcome to Alice Sorting Factory."
    kdir = MODELS_DIR / "kokoro-multi-lang-v1_1"
    tts = engine._build_kokoro_tts(kdir, kdir / "voices.bin")
    if tts is None:
        raise RuntimeError("Local Kokoro v1.1 model not available in backend/models/")
    audio = tts.generate(text, sid=1, speed=0.97)
    sr = int(audio.sample_rate)
    samples = np.asarray(audio.samples, dtype=np.float32)
    fx = apply_cyber_pa_fx(samples, sr)
    out_path = OUT_DIR / "gate_welcome_pa.wav"
    write_wav_pcm16(out_path, fx, sr)
    print(f"[gate-audio] Generated {out_path.name}: {len(fx)/sr:.2f}s @ {sr}Hz ({out_path.stat().st_size} bytes)")
    return out_path


def generate_blast_door_sfx_wav() -> Path:
    """Synthesize a crisp, weighty armored cyber blast-door opening SFX (~2.15 s, 24 kHz)."""
    sr = 24000
    dur = 2.15
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(20261129)
    out = np.zeros(n, dtype=np.float32)

    def add_tone(start_s: float, length_s: float, f0: float, f1: float, amp: float, decay: float = 8.0):
        i0 = int(start_s * sr)
        ln = min(int(length_s * sr), n - i0)
        if ln <= 0:
            return
        lt = np.arange(ln, dtype=np.float32) / sr
        phase = 2.0 * np.pi * (f0 * lt + 0.5 * (f1 - f0) / max(length_s, 1e-4) * lt * lt)
        env = np.minimum(lt / 0.008, 1.0) * np.exp(-decay * lt)
        out[i0 : i0 + ln] += (np.sin(phase) + 0.25 * np.sin(2.0 * phase)) * env * amp

    # 1. Electronic clearance double-chime (0.00s - 0.34s: crisp cyberpunk access granted bell)
    add_tone(0.01, 0.22, 880.0, 880.0, 0.22, decay=11.0)
    add_tone(0.11, 0.30, 1318.5, 1318.5, 0.26, decay=8.5)
    add_tone(0.11, 0.28, 1975.5, 1975.5, 0.09, decay=10.0)

    # 2. Airlock pneumatic pressure seal release hiss (0.18s - 0.62s)
    i0, ln = int(0.18 * sr), int(0.46 * sr)
    noise = rng.standard_normal(ln).astype(np.float32)
    hiss = one_pole_highpass(one_pole_lowpass(noise, sr, 4400.0), sr, 1100.0)
    lt = np.arange(ln, dtype=np.float32) / sr
    hiss_env = np.minimum(lt / 0.035, 1.0) * np.exp(-5.2 * lt)
    out[i0 : i0 + ln] += hiss * hiss_env * 0.42

    # 3. Heavy steel deadbolt unlock clunk (0.30s)
    add_tone(0.30, 0.22, 118.0, 44.0, 0.52, decay=18.0)
    add_tone(0.30, 0.18, 325.0, 290.0, 0.18, decay=24.0)
    add_tone(0.305, 0.12, 680.0, 610.0, 0.10, decay=30.0)

    # 4. Armored hydraulic blast-door sliding rumble + rail friction (0.40s - 1.88s)
    i0, ln = int(0.40 * sr), int(1.50 * sr)
    lt = np.arange(ln, dtype=np.float32) / sr
    door_env = np.minimum(lt / 0.16, 1.0) * np.minimum((1.50 - lt) / 0.24, 1.0)
    # Hydraulic servo motor harmonic drone with slight ramp-up & deceleration
    speed_curve = 0.72 + 0.28 * np.sin(np.pi * lt / 1.50)
    motor_phase = np.cumsum(2.0 * np.pi * (56.0 * speed_curve) / sr)
    motor = (
        0.55 * np.sin(motor_phase)
        + 0.30 * np.sin(2.0 * motor_phase)
        + 0.15 * np.sin(3.0 * motor_phase)
    )
    # Heavy steel rail low-mid grind
    raw_grind = rng.standard_normal(ln).astype(np.float32)
    grind_low = one_pole_lowpass(one_pole_highpass(raw_grind, sr, 42.0), sr, 240.0)
    grind_mid = one_pole_lowpass(one_pole_highpass(raw_grind, sr, 280.0), sr, 1150.0)
    out[i0 : i0 + ln] += (motor * 0.24 + grind_low * 0.52 + grind_mid * 0.14) * door_env

    # 5. Soft damped end-of-travel mechanical stop thud + settle hiss (1.84s - 2.12s)
    add_tone(1.84, 0.24, 86.0, 38.0, 0.44, decay=16.0)
    add_tone(1.84, 0.15, 240.0, 215.0, 0.13, decay=24.0)
    i0, ln = int(1.85 * sr), int(0.24 * sr)
    end_hiss = one_pole_highpass(one_pole_lowpass(rng.standard_normal(ln).astype(np.float32), sr, 2800.0), sr, 900.0)
    lt = np.arange(ln, dtype=np.float32) / sr
    out[i0 : i0 + ln] += end_hiss * np.minimum(lt / 0.02, 1.0) * np.exp(-9.0 * lt) * 0.16

    # Gentle master warmth & fade
    out = np.tanh(out * 1.15) * 0.86
    fade_out = int(sr * 0.05)
    out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    out_path = OUT_DIR / "gate_blast_door_open.wav"
    write_wav_pcm16(out_path, out, sr)
    print(f"[gate-audio] Generated {out_path.name}: {len(out)/sr:.2f}s @ {sr}Hz ({out_path.stat().st_size} bytes)")
    return out_path


def _prepend_checkpoint_chime(speech: np.ndarray, sr: int, *, alert: bool = False) -> np.ndarray:
    """Prepend a crisp cyber-checkpoint scan chime (or amber caution double-beep) before Alice's spoken line."""
    x = np.asarray(speech, dtype=np.float32)
    nz = np.where(np.abs(x) > 0.008)[0]
    if len(nz) > 0:
        x = x[max(0, nz[0] - int(sr * 0.03)) : min(len(x), nz[-1] + int(sr * 0.12))]

    lead_s = 0.34 if not alert else 0.38
    lead = np.zeros(int(sr * lead_s), dtype=np.float32)

    def add_chime(buf: np.ndarray, start_s: float, length_s: float, freq: float, amp: float, decay: float) -> None:
        i0 = int(start_s * sr)
        ln = min(int(length_s * sr), len(buf) - i0)
        if ln <= 0:
            return
        lt = np.arange(ln, dtype=np.float32) / sr
        env = np.minimum(lt / 0.006, 1.0) * np.exp(-decay * lt)
        buf[i0 : i0 + ln] += (np.sin(2.0 * np.pi * freq * lt) + 0.18 * np.sin(4.0 * np.pi * freq * lt)) * env * amp

    if alert:
        add_chime(lead, 0.01, 0.16, 520.0, 0.22, 14.0)
        add_chime(lead, 0.16, 0.20, 415.0, 0.24, 11.0)
    else:
        add_chime(lead, 0.01, 0.18, 784.0, 0.16, 12.0)
        add_chime(lead, 0.11, 0.22, 1174.7, 0.18, 10.0)

    # Gentle warm broadcast normalization on Alice's clear spoken voice (no heavy distortion so lipsync stays sharp)
    peak_v = float(np.max(np.abs(x))) or 1.0
    voice = np.tanh((x / peak_v) * 1.15) * 0.84
    out = np.concatenate([lead, voice])
    fade_out = min(int(sr * 0.04), len(out))
    out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return out.astype(np.float32)


def generate_checkpoint_voice_wavs() -> list[Path]:
    """Generate fixed electronic female facility PA cues (exact same PA voice as gate_welcome_pa.wav)."""
    from app.providers.speech.local_sherpa import LocalSpeechEngine

    engine = LocalSpeechEngine(models_dir=MODELS_DIR)
    kdir = MODELS_DIR / "kokoro-multi-lang-v1_1"
    tts = engine._build_kokoro_tts(kdir, kdir / "voices.bin")
    if tts is None:
        raise RuntimeError("Local Kokoro v1.1 model not available in backend/models/")

    # Fixed facility PA electronic female voice (`sid=1` af_sol + cyber PA intercom FX) — independent of Alice
    specs: list[tuple[str, str, bool]] = [
        (
            "gate_checkpoint_pa_intro.wav",
            "Security checkpoint active. Please complete system and device verification before entering Alice Sorting Factory.",
            False,
        ),
        (
            "gate_checkpoint_pa_fail.wav",
            "Security check failed. Blast doors remain locked.",
            True,
        ),
    ]

    generated: list[Path] = []
    for fname, text, is_alert in specs:
        audio = tts.generate(text, sid=1, speed=0.98)
        sr = int(audio.sample_rate)
        pa_voice = apply_cyber_pa_fx(np.asarray(audio.samples, dtype=np.float32), sr)
        samples = _prepend_checkpoint_chime(pa_voice, sr, alert=is_alert)
        out_path = OUT_DIR / fname
        write_wav_pcm16(out_path, samples, sr)
        print(f"[gate-audio] Generated {out_path.name}: {len(samples)/sr:.2f}s @ {sr}Hz ({out_path.stat().st_size} bytes)")
        generated.append(out_path)
    return generated


if __name__ == "__main__":
    generate_welcome_pa_wav()
    generate_blast_door_sfx_wav()
    generate_checkpoint_voice_wavs()
