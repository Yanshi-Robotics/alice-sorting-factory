/**
 * Microphone PCM16 downsampling AudioWorklet processor.
 * Downsamples native browser AudioContext sampleRate (e.g. 48 kHz) to targetRate
 * (16000 Hz for /ws/voice local/hybrid mode, or 24000 Hz for /ws/realtime-relay)
 * and emits compact Int16Array buffers (~20-32 ms) plus mic RMS for HUD feedback.
 * When muted, clears pending buffers and emits `{ type: 'rms', rms: 0 }` so the
 * HUD mic meter immediately drops to zero instead of freezing on the last value.
 */

class AlicePcmCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super()
    const opts = (options && options.processorOptions) || {}
    this.targetSampleRate = Number(opts.targetSampleRate) || 16000
    this.chunkSamples = Math.max(160, Number(opts.chunkSamples) || Math.round(this.targetSampleRate * 0.02))
    this.ratio = (sampleRate || 48000) / this.targetSampleRate
    this.phase = 0
    this.outBuf = new Int16Array(this.chunkSamples)
    this.outIdx = 0
    this.sumSq = 0
    this.muted = false
    this.mutedZeroCounter = 0

    this.port.onmessage = (event) => {
      const msg = event.data
      if (msg && msg.type === 'mute') {
        const nextMuted = Boolean(msg.muted)
        this.muted = nextMuted
        if (nextMuted) {
          this.outIdx = 0
          this.sumSq = 0
          this.phase = 0
          this.mutedZeroCounter = 0
          this.port.postMessage({ type: 'rms', rms: 0 })
        }
      }
    }
  }

  process(inputs) {
    if (this.muted) {
      if (this.mutedZeroCounter === 0) {
        this.mutedZeroCounter = 1
        this.port.postMessage({ type: 'rms', rms: 0 })
      }
      return true
    }

    const input = inputs[0]
    if (!input || input.length === 0 || !input[0]) {
      return true
    }

    const ch0 = input[0]
    const len = ch0.length

    while (this.phase < len) {
      const idx0 = Math.floor(this.phase)
      const idx1 = Math.min(len - 1, idx0 + 1)
      const frac = this.phase - idx0
      const sample = ch0[idx0] + (ch0[idx1] - ch0[idx0]) * frac
      const clamped = sample < -1 ? -1 : sample > 1 ? 1 : sample
      this.sumSq += clamped * clamped
      this.outBuf[this.outIdx] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767)
      this.outIdx += 1
      this.phase += this.ratio

      if (this.outIdx >= this.chunkSamples) {
        const rms = Math.sqrt(this.sumSq / this.chunkSamples)
        const copy = this.outBuf.slice(0)
        this.port.postMessage(
          { type: 'pcm16', buffer: copy.buffer, sampleRate: this.targetSampleRate, rms },
          [copy.buffer],
        )
        this.outIdx = 0
        this.sumSq = 0
      }
    }

    this.phase -= len
    return true
  }
}

registerProcessor('alice-pcm-capture-processor', AlicePcmCaptureProcessor)
