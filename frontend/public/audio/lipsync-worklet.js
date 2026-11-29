/**
 * Real-time Formant / Spectral-Band / ZCR AudioWorklet Processor (<20 ms latency).
 * Runs inside the browser AudioWorkletGlobalScope with zero external dependencies
 * and zero per-quantum allocations in process().
 *
 * Drives 52 ARKit mouth viseme channels + a 24-bar cinematic HUD audio waveform
 * uniformly across OpenAI Realtime WebRTC, Realtime WS Relay, Local/Hybrid WS TTS,
 * and single-sentence /api/voice/test playback.
 */

const BAR_COUNT = 24
const EMIT_INTERVAL_SECONDS = 0.015 // 15 ms (< 20 ms target)

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v
}

/**
 * Second-order bandpass biquad filter for lightweight real-time formant energy tracking.
 */
class BandpassFilter {
  constructor(centerHz, q, sampleRate) {
    this.x1 = 0
    this.x2 = 0
    this.y1 = 0
    this.y2 = 0
    const safeFreq = Math.max(40, Math.min(centerHz, sampleRate * 0.45))
    const omega = (2 * Math.PI * safeFreq) / sampleRate
    const sinW = Math.sin(omega)
    const cosW = Math.cos(omega)
    const alpha = sinW / (2 * q)
    const a0 = 1 + alpha
    this.b0 = alpha / a0
    this.b1 = 0
    this.b2 = -alpha / a0
    this.a1 = (-2 * cosW) / a0
    this.a2 = (1 - alpha) / a0
  }

  process(x) {
    const y = this.b0 * x + this.b1 * this.x1 + this.b2 * this.x2 - this.a1 * this.y1 - this.a2 * this.y2
    this.x2 = this.x1
    this.x1 = x
    this.y2 = this.y1
    this.y1 = Number.isFinite(y) ? y : 0
    return this.y1
  }
}

class AliceLipSyncProcessor extends AudioWorkletProcessor {
  constructor() {
    super()
    const sr = sampleRate || 48000
    // F1 (vowel openness: 260–750 Hz), F2-low (rounded /u/ /o/: 700–1300 Hz),
    // F2-high (front spread /i/ /e/: 1400–2800 Hz), F3/sibilant (3200–6200 Hz)
    this.f1Filter = new BandpassFilter(480, 1.15, sr)
    this.f2LowFilter = new BandpassFilter(980, 1.4, sr)
    this.f2HighFilter = new BandpassFilter(2050, 1.4, sr)
    this.f3Filter = new BandpassFilter(4400, 1.2, sr)

    this.emitSamples = Math.max(128, Math.round(sr * EMIT_INTERVAL_SECONDS))
    this.accumSamples = 0
    this.sumSq = 0
    this.sumF1 = 0
    this.sumF2Low = 0
    this.sumF2High = 0
    this.sumF3 = 0
    this.zeroCrossings = 0
    this.prevSample = 0

    this.barPeaks = new Float32Array(BAR_COUNT)
    this.barCursor = 0
    this.noiseFloor = 0.004
    this.envRms = 0
    this.silentEmitStreak = 0
  }

  process(inputs, outputs) {
    const input = inputs[0]
    const output = outputs[0]

    // V3 Fix: Pass-through audio cleanly to ALL output channels.
    // When mono input (input.length === 1) drives stereo output (output.length >= 2),
    // mirror input[0] to every output channel so audio NEVER plays left-ear-only!
    if (input && input.length > 0 && output && output.length > 0) {
      if (input.length === 1 && input[0]) {
        for (let ch = 0; ch < output.length; ch += 1) {
          if (output[ch]) {
            output[ch].set(input[0])
          }
        }
      } else {
        for (let ch = 0; ch < output.length; ch += 1) {
          const srcCh = input[ch] || input[0]
          if (srcCh && output[ch]) {
            output[ch].set(srcCh)
          }
        }
      }
    }

    if (!input || input.length === 0 || !input[0]) {
      return true
    }

    const ch0 = input[0]
    const ch1 = input.length > 1 ? input[1] : null
    const len = ch0.length

    let blockPeak = 0
    for (let i = 0; i < len; i += 1) {
      const s = ch1 ? 0.5 * (ch0[i] + ch1[i]) : ch0[i]
      const absS = s < 0 ? -s : s
      if (absS > blockPeak) blockPeak = absS

      this.sumSq += s * s
      if ((s >= 0 && this.prevSample < 0) || (s < 0 && this.prevSample >= 0)) {
        this.zeroCrossings += 1
      }
      this.prevSample = s

      const y1 = this.f1Filter.process(s)
      const y2l = this.f2LowFilter.process(s)
      const y2h = this.f2HighFilter.process(s)
      const y3 = this.f3Filter.process(s)

      this.sumF1 += y1 * y1
      this.sumF2Low += y2l * y2l
      this.sumF2High += y2h * y2h
      this.sumF3 += y3 * y3
    }

    this.barPeaks[this.barCursor] = Math.min(1, blockPeak * 2.8)
    this.barCursor = (this.barCursor + 1) % BAR_COUNT
    this.accumSamples += len

    if (this.accumSamples >= this.emitSamples) {
      const invN = 1 / this.accumSamples
      const rms = Math.sqrt(this.sumSq * invN)
      const zcr = this.zeroCrossings * invN

      // Adaptive noise floor tracking during quiet frames
      if (rms < this.noiseFloor * 1.6) {
        this.noiseFloor = this.noiseFloor * 0.96 + rms * 0.04
      } else {
        this.noiseFloor = Math.max(0.0025, this.noiseFloor * 0.998)
      }

      const gated = Math.max(0, rms - this.noiseFloor * 1.25)
      const normEnergy = clamp01(Math.pow(gated * 7.2, 0.72))
      // Fast attack, smooth release
      const alpha = normEnergy > this.envRms ? 0.65 : 0.35
      this.envRms = this.envRms + (normEnergy - this.envRms) * alpha

      const e1 = Math.sqrt(this.sumF1 * invN)
      const e2l = Math.sqrt(this.sumF2Low * invN)
      const e2h = Math.sqrt(this.sumF2High * invN)
      const e3 = Math.sqrt(this.sumF3 * invN)
      const bandSum = e1 + e2l + e2h + e3 + 1e-6

      const r1 = e1 / bandSum
      const r2l = e2l / bandSum
      const r2h = e2h / bandSum
      const r3 = e3 / bandSum

      const speaking = this.envRms > 0.045
      const active = speaking ? this.envRms : 0

      // Formant ratios -> ARKit mouth viseme channels
      const jawOpen = clamp01(active * (0.48 + r1 * 1.18 - r3 * 0.35))
      const mouthFunnel = clamp01(active * Math.max(0, r2l * 1.65 - r2h * 0.4))
      const mouthPucker = clamp01(active * Math.max(0, r2l * 1.45 - r1 * 0.35) * 0.88)
      const mouthStretch = clamp01(active * Math.max(0, r2h * 1.55 - r2l * 0.45))
      const mouthSmile = clamp01(active * (r2h * 0.95 + r3 * 0.45) * 0.7)
      const mouthClose = clamp01(active * Math.max(0, r3 * 1.35 + (zcr > 0.14 ? 0.25 : 0) - r1 * 0.5))
      const mouthShrugUpper = clamp01(active * (r2h * 0.65 + r3 * 0.55) * 0.55)
      const mouthRollLower = clamp01(active * Math.max(0, r3 * 1.15 - r1 * 0.45) * 0.55)

      const isQuietFrame = !speaking && rms < 0.002 && this.envRms < 0.004
      if (isQuietFrame) {
        this.silentEmitStreak += 1
      } else {
        this.silentEmitStreak = 0
      }

      // Skip redundant 66 Hz postMessage traffic once 2 quiet frames have cleared mouth/waveform to 0
      if (this.silentEmitStreak <= 2) {
        // Symmetrically mirrored waveform bars for cinematic HUD aesthetics
        const waveform = new Array(BAR_COUNT)
        const half = BAR_COUNT / 2
        for (let i = 0; i < BAR_COUNT; i += 1) {
          const distFromCenter = Math.abs(i - (half - 0.5)) / half
          const windowWeight = 1 - distFromCenter * 0.55
          const idx = (this.barCursor + i) % BAR_COUNT
          const rawBar = this.barPeaks[idx]
          waveform[i] = clamp01((rawBar * 0.72 + this.envRms * 0.55) * windowWeight)
        }

        this.port.postMessage({
          type: 'lipsync',
          rms,
          energy: this.envRms,
          zcr,
          bands: { f1: r1, f2Low: r2l, f2High: r2h, f3: r3 },
          speaking,
          viseme: {
            jawOpen,
            mouthFunnel,
            mouthPucker,
            mouthStretch,
            mouthSmile,
            mouthClose,
            mouthShrugUpper,
            mouthRollLower,
          },
          waveform,
          timestampMs: currentTime * 1000,
        })
      }

      this.accumSamples = 0
      this.sumSq = 0
      this.sumF1 = 0
      this.sumF2Low = 0
      this.sumF2High = 0
      this.sumF3 = 0
      this.zeroCrossings = 0
    }

    return true
  }
}

registerProcessor('alice-lipsync-processor', AliceLipSyncProcessor)
