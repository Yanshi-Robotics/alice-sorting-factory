import type { LipSyncFrame, LipSyncVisemeWeights } from '../../types/factory'

export const LIPSYNC_BAR_COUNT = 24

function clamp01(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 0
  if (value >= 1) return 1
  return value
}

/**
 * Lightweight 2nd-order biquad bandpass filter for real-time vocal formant band energy estimation.
 */
export class FormantBandpassFilter {
  private x1 = 0
  private x2 = 0
  private y1 = 0
  private y2 = 0
  private readonly b0: number
  private readonly b1: number
  private readonly b2: number
  private readonly a1: number
  private readonly a2: number

  constructor(centerHz: number, q: number, sampleRate: number) {
    const safeSr = Math.max(8000, sampleRate)
    const safeFreq = Math.max(40, Math.min(centerHz, safeSr * 0.45))
    const omega = (2 * Math.PI * safeFreq) / safeSr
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

  reset(): void {
    this.x1 = 0
    this.x2 = 0
    this.y1 = 0
    this.y2 = 0
  }

  processSample(x: number): number {
    const y = this.b0 * x + this.b1 * this.x1 + this.b2 * this.x2 - this.a1 * this.y1 - this.a2 * this.y2
    this.x2 = this.x1
    this.x1 = x
    this.y2 = this.y1
    this.y1 = Number.isFinite(y) ? y : 0
    return this.y1
  }
}

export interface FormantAnalysisInput {
  rms: number
  zcr: number
  f1Energy: number
  f2LowEnergy: number
  f2HighEnergy: number
  f3Energy: number
  noiseFloor?: number
}

export function mapFormantsToVisemes(input: FormantAnalysisInput): {
  energy: number
  speaking: boolean
  viseme: LipSyncVisemeWeights
} {
  const floor = input.noiseFloor ?? 0.004
  const gated = Math.max(0, input.rms - floor * 1.25)
  const energy = clamp01(Math.pow(gated * 7.2, 0.72))
  const speaking = energy > 0.045
  const active = speaking ? energy : 0

  const sum = input.f1Energy + input.f2LowEnergy + input.f2HighEnergy + input.f3Energy + 1e-6
  const r1 = input.f1Energy / sum
  const r2l = input.f2LowEnergy / sum
  const r2h = input.f2HighEnergy / sum
  const r3 = input.f3Energy / sum

  return {
    energy,
    speaking,
    viseme: {
      jawOpen: clamp01(active * (0.48 + r1 * 1.18 - r3 * 0.35)),
      mouthFunnel: clamp01(active * Math.max(0, r2l * 1.65 - r2h * 0.4)),
      mouthPucker: clamp01(active * Math.max(0, r2l * 1.45 - r1 * 0.35) * 0.88),
      mouthStretch: clamp01(active * Math.max(0, r2h * 1.55 - r2l * 0.45)),
      mouthSmile: clamp01(active * (r2h * 0.95 + r3 * 0.45) * 0.7),
      mouthClose: clamp01(active * Math.max(0, r3 * 1.35 + (input.zcr > 0.14 ? 0.25 : 0) - r1 * 0.5)),
      mouthShrugUpper: clamp01(active * (r2h * 0.65 + r3 * 0.55) * 0.55),
      mouthRollLower: clamp01(active * Math.max(0, r3 * 1.15 - r1 * 0.45) * 0.55),
    },
  }
}

export class FormantVisemeAnalyzer {
  private readonly f1: FormantBandpassFilter
  private readonly f2Low: FormantBandpassFilter
  private readonly f2High: FormantBandpassFilter
  private readonly f3: FormantBandpassFilter
  private noiseFloor = 0.004
  private envEnergy = 0

  constructor(sampleRate = 48000) {
    this.f1 = new FormantBandpassFilter(480, 1.15, sampleRate)
    this.f2Low = new FormantBandpassFilter(980, 1.4, sampleRate)
    this.f2High = new FormantBandpassFilter(2050, 1.4, sampleRate)
    this.f3 = new FormantBandpassFilter(4400, 1.2, sampleRate)
  }

  reset(): void {
    this.f1.reset()
    this.f2Low.reset()
    this.f2High.reset()
    this.f3.reset()
    this.noiseFloor = 0.004
    this.envEnergy = 0
  }

  analyzeBuffer(samples: Float32Array, timestampMs = 0): LipSyncFrame {
    const n = samples.length
    if (n === 0) {
      return {
        rms: 0,
        energy: 0,
        zcr: 0,
        speaking: false,
        viseme: {
          jawOpen: 0,
          mouthFunnel: 0,
          mouthPucker: 0,
          mouthStretch: 0,
          mouthSmile: 0,
          mouthClose: 0,
          mouthShrugUpper: 0,
          mouthRollLower: 0,
        },
        waveform: Array.from({ length: LIPSYNC_BAR_COUNT }, () => 0),
        timestampMs,
      }
    }

    let sumSq = 0
    let sumF1 = 0
    let sumF2Low = 0
    let sumF2High = 0
    let sumF3 = 0
    let zeroCrossings = 0
    let prev = 0

    const stride = Math.max(1, Math.floor(n / LIPSYNC_BAR_COUNT))
    const rawBars = new Float32Array(LIPSYNC_BAR_COUNT)

    for (let i = 0; i < n; i += 1) {
      const s = samples[i]
      sumSq += s * s
      if (i > 0 && ((s >= 0 && prev < 0) || (s < 0 && prev >= 0))) {
        zeroCrossings += 1
      }
      prev = s

      const y1 = this.f1.processSample(s)
      const y2l = this.f2Low.processSample(s)
      const y2h = this.f2High.processSample(s)
      const y3 = this.f3.processSample(s)

      sumF1 += y1 * y1
      sumF2Low += y2l * y2l
      sumF2High += y2h * y2h
      sumF3 += y3 * y3

      const barIdx = Math.min(LIPSYNC_BAR_COUNT - 1, Math.floor(i / stride))
      const absS = Math.abs(s)
      if (absS > rawBars[barIdx]) rawBars[barIdx] = absS
    }

    const invN = 1 / n
    const rms = Math.sqrt(sumSq * invN)
    const zcr = zeroCrossings * invN

    if (rms < this.noiseFloor * 1.6) {
      this.noiseFloor = this.noiseFloor * 0.96 + rms * 0.04
    } else {
      this.noiseFloor = Math.max(0.0025, this.noiseFloor * 0.998)
    }

    const mapped = mapFormantsToVisemes({
      rms,
      zcr,
      f1Energy: Math.sqrt(sumF1 * invN),
      f2LowEnergy: Math.sqrt(sumF2Low * invN),
      f2HighEnergy: Math.sqrt(sumF2High * invN),
      f3Energy: Math.sqrt(sumF3 * invN),
      noiseFloor: this.noiseFloor,
    })

    const alpha = mapped.energy > this.envEnergy ? 0.65 : 0.35
    this.envEnergy = this.envEnergy + (mapped.energy - this.envEnergy) * alpha

    const half = LIPSYNC_BAR_COUNT / 2
    const waveform = Array.from({ length: LIPSYNC_BAR_COUNT }, (_, idx) => {
      const dist = Math.abs(idx - (half - 0.5)) / half
      const windowWeight = 1 - dist * 0.55
      return clamp01((rawBars[idx] * 2.4 * 0.72 + this.envEnergy * 0.55) * windowWeight)
    })

    return {
      rms,
      energy: this.envEnergy,
      zcr,
      speaking: mapped.speaking,
      viseme: mapped.viseme,
      waveform,
      timestampMs,
    }
  }
}

export function decodeBase64ToBytes(b64: string): Uint8Array {
  const clean = b64.includes(',') ? b64.slice(b64.indexOf(',') + 1) : b64
  if (typeof atob === 'function') {
    const bin = atob(clean)
    const bytes = new Uint8Array(bin.length)
    for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i)
    return bytes
  }
  return Uint8Array.from(Buffer.from(clean, 'base64'))
}

export function encodeBytesToBase64(bytes: Uint8Array): string {
  if (typeof btoa === 'function') {
    let bin = ''
    const chunk = 0x8000
    for (let i = 0; i < bytes.length; i += chunk) {
      bin += String.fromCharCode(...bytes.subarray(i, i + chunk))
    }
    return btoa(bin)
  }
  return Buffer.from(bytes).toString('base64')
}

export function pcm16BytesToFloat32(bytes: Uint8Array): Float32Array {
  const count = Math.floor(bytes.byteLength / 2)
  const out = new Float32Array(count)
  const view = new DataView(bytes.buffer, bytes.byteOffset, count * 2)
  for (let i = 0; i < count; i += 1) out[i] = view.getInt16(i * 2, true) / 32768
  return out
}
