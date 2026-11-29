import type { Profile, WLipSyncAudioNode } from 'wlipsync'
import {
  EMPTY_LIPSYNC_FRAME,
  EMPTY_VRM_VISEMES,
  type LipSyncFrame,
  type LipSyncVisemeWeights,
  type VrmVisemeWeights,
} from '../../types/factory'
import { decodeBase64ToBytes, FormantVisemeAnalyzer, pcm16BytesToFloat32 } from './formantDsp'

export type LipSyncListener = (frame: LipSyncFrame) => void
export type PlaybackStateListener = (active: boolean) => void

export const WLIPSYNC_PROFILE_URL = '/audio/wlipsync-profile.json'
export const INITIAL_PCM_PREBUFFER_S = 0.12
export const MAX_PCM_PREBUFFER_S = 0.24
export const PCM_UNDERRUN_FADE_S = 0.004

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0
  return v < 0 ? 0 : v > 1 ? 1 : v
}

export function formantVisemeToVrmVisemes(viseme: LipSyncVisemeWeights, energy = 1): VrmVisemeWeights {
  const scale = clamp01(energy)
  if (scale <= 0.01) return { ...EMPTY_VRM_VISEMES }
  return {
    aa: clamp01(viseme.jawOpen * 0.92 - viseme.mouthClose * 0.35),
    ih: clamp01(viseme.mouthStretch * 0.78 + viseme.mouthSmile * 0.35),
    ou: clamp01(viseme.mouthPucker * 0.9 + viseme.mouthFunnel * 0.25),
    ee: clamp01(viseme.mouthStretch * 0.55 + viseme.jawOpen * 0.28),
    oh: clamp01(viseme.mouthFunnel * 0.8 + viseme.jawOpen * 0.35),
  }
}

export function mapWLipSyncToVrmVisemes(
  weights: Readonly<Record<string, number>>,
  volume: number,
): VrmVisemeWeights {
  const vol = clamp01(volume)
  if (vol < 0.025) return { ...EMPTY_VRM_VISEMES }
  const envelope = clamp01(Math.pow(vol, 0.72) * 1.15)
  const a = clamp01(weights.A ?? weights.a ?? 0)
  const i = clamp01(weights.I ?? weights.i ?? 0)
  const u = clamp01(weights.U ?? weights.u ?? 0)
  const e = clamp01(weights.E ?? weights.e ?? 0)
  const o = clamp01(weights.O ?? weights.o ?? 0)
  const sum = a + i + u + e + o
  if (sum <= 1e-4) {
    return {
      aa: clamp01(envelope * 0.32),
      ih: 0,
      ou: 0,
      ee: clamp01(envelope * 0.14),
      oh: clamp01(envelope * 0.18),
    }
  }
  const norm = Math.max(1, sum)
  return {
    aa: clamp01((a / norm) * envelope * 1.12),
    ih: clamp01((i / norm) * envelope * 1.0),
    ou: clamp01((u / norm) * envelope * 1.04),
    ee: clamp01((e / norm) * envelope * 1.0),
    oh: clamp01((o / norm) * envelope * 1.05),
  }
}

/**
 * Unified real-time Web Audio playback & <20 ms WASM MFCC (`wlipsync@1.3.1`) Lip-Sync engine.
 * Preserves Chromium Hardware AEC on WebRTC streams (`<audio muted=false>` + non-destination analysis tap).
 */
export class LipSyncEngine {
  private ctx: AudioContext | null = null
  private workletNode: AudioWorkletNode | null = null
  private wlipsyncNode: WLipSyncAudioNode | null = null
  private analyserNode: AnalyserNode | null = null
  private analyserBuf: Float32Array<ArrayBuffer> | null = null
  private fallbackAnalyzer: FormantVisemeAnalyzer | null = null
  private fallbackRafId: number | null = null
  private inputBus: GainNode | null = null
  private outputGain: GainNode | null = null

  private workletReady = false
  private wlipsyncReady = false
  private initEpoch = 0
  private initPromise: Promise<void> | null = null
  private pcmInitChain: Promise<number> = Promise.resolve(0)

  private remoteAudioEl: HTMLAudioElement | null = null
  private remoteStreamSource: MediaStreamAudioSourceNode | null = null
  private remoteAnalyserNode: AnalyserNode | null = null
  private remoteAnalyserBuf: Float32Array<ArrayBuffer> | null = null
  private remoteAnalyzer: FormantVisemeAnalyzer | null = null
  private remoteRafId: number | null = null

  private micAnalyserSource: MediaStreamAudioSourceNode | null = null
  private micAnalyserNode: AnalyserNode | null = null
  private micAnalyserBuf: Float32Array<ArrayBuffer> | null = null
  private micAnalyserRafId: number | null = null

  private activeSources = new Set<AudioBufferSourceNode>()
  private pendingWavResolvers = new Set<() => void>()
  private pendingPcmCount = 0
  private pcmEpoch = 0
  private nextPcmStartTime = 0
  private currentTurnStartTime: number | null = null
  private currentTurnQueuedEndTime = 0
  private adaptivePrebufferS = INITIAL_PCM_PREBUFFER_S
  private underrunCount = 0
  private lastChunkArrivalMs = 0
  private playbackActive = false

  private latestFrame: LipSyncFrame = EMPTY_LIPSYNC_FRAME
  private readonly cachedFrame: LipSyncFrame = {
    ...EMPTY_LIPSYNC_FRAME,
    viseme: { ...EMPTY_LIPSYNC_FRAME.viseme },
    vrmVisemes: { ...EMPTY_VRM_VISEMES },
    waveform: [...EMPTY_LIPSYNC_FRAME.waveform],
  }
  private micLevel = 0
  private listeners = new Set<LipSyncListener>()
  private playbackIdleListeners = new Set<() => void>()
  private playbackStateListeners = new Set<PlaybackStateListener>()

  onPlaybackIdle(listener: () => void): () => void {
    this.playbackIdleListeners.add(listener)
    return () => {
      this.playbackIdleListeners.delete(listener)
    }
  }

  onPlaybackStateChange(listener: PlaybackStateListener): () => void {
    this.playbackStateListeners.add(listener)
    return () => {
      this.playbackStateListeners.delete(listener)
    }
  }

  private setPlaybackActive(active: boolean): void {
    if (this.playbackActive === active) return
    this.playbackActive = active
    for (const cb of this.playbackStateListeners) cb(active)
  }

  private notifyPlaybackIdle(): void {
    this.setPlaybackActive(false)
    for (const cb of this.playbackIdleListeners) cb()
  }

  getAudioContext(): AudioContext | null {
    return this.ctx
  }

  unlockAudioContextSync(): AudioContext | null {
    if (typeof window === 'undefined') return null
    const AudioCtx =
      window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
    if (!AudioCtx) return null
    if (!this.ctx || this.ctx.state === 'closed') {
      this.ctx = new AudioCtx()
    }
    const state = this.ctx.state as string
    if (state === 'suspended' || state === 'interrupted') {
      try {
        void Promise.resolve(this.ctx.resume()).catch(() => {})
      } catch {
        /* ignore */
      }
    }
    return this.ctx
  }

  private isEpochContextAlive(expectedEpoch: number, targetCtx?: AudioContext): boolean {
    const cur = this.ctx
    if (expectedEpoch !== this.initEpoch || !cur) return false
    if (targetCtx && cur !== targetCtx) return false
    return cur.state !== 'closed'
  }

  async ensureInitialized(): Promise<AudioContext> {
    const myEpoch = this.initEpoch
    if (this.ctx && this.ctx.state !== 'closed' && this.inputBus && this.outputGain) {
      await this.assertContextRunning(this.ctx)
      if (!this.isEpochContextAlive(myEpoch)) throw new Error('LipSyncEngine disposed during init')
      return this.ctx!
    }
    if (this.initPromise) {
      await this.initPromise
      if (!this.isEpochContextAlive(myEpoch)) throw new Error('LipSyncEngine disposed during init')
      await this.assertContextRunning(this.ctx!)
      return this.ctx!
    }
    const currentInit = this.initAudioGraph(myEpoch)
    this.initPromise = currentInit
    try {
      await currentInit
    } finally {
      if (this.initPromise === currentInit) this.initPromise = null
    }
    if (!this.isEpochContextAlive(myEpoch)) throw new Error('LipSyncEngine disposed during init')
    await this.assertContextRunning(this.ctx!)
    return this.ctx!
  }

  private async assertContextRunning(ctx: AudioContext): Promise<void> {
    if (ctx.state === 'suspended') await ctx.resume()
    if (ctx.state && ctx.state !== 'running') {
      throw new Error(`浏览器音频上下文未激活 (state=${ctx.state})，请点击页面或语音按钮解锁音频输出。`)
    }
  }

  private async initAudioGraph(expectedEpoch: number): Promise<void> {
    const AudioCtx =
      window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
    const ctx = this.ctx && this.ctx.state !== 'closed' ? this.ctx : new AudioCtx()
    this.ctx = ctx
    const isStale = () => expectedEpoch !== this.initEpoch || this.ctx !== ctx || ctx.state === 'closed'

    const inputBus = ctx.createGain()
    inputBus.gain.value = 1.0
    const outputGain = ctx.createGain()
    outputGain.gain.value = 1.0
    this.inputBus = inputBus
    this.outputGain = outputGain

    let loadedWorklet = false
    if (ctx.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
      try {
        await ctx.audioWorklet.addModule('/audio/lipsync-worklet.js')
        if (isStale()) return
        const node = new AudioWorkletNode(ctx, 'alice-lipsync-processor', {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          outputChannelCount: [2],
        })
        if (isStale()) {
          try {
            node.disconnect()
          } catch {
            /* ignore */
          }
          return
        }
        node.port.onmessage = (event: MessageEvent) => {
          const data = event.data as LipSyncFrame & { type?: string }
          if (data && data.type === 'lipsync') {
            if (this.remoteStreamSource && !this.hasActiveScheduledPlayback() && !data.speaking) return
            this.publishFrame(this.enrichFrameWithVrmVisemes(data, 'worklet'))
          }
        }
        inputBus.connect(node)
        node.connect(outputGain)
        outputGain.connect(ctx.destination)
        this.workletNode = node
        this.workletReady = true
        loadedWorklet = true
      } catch {
        if (isStale()) return
        loadedWorklet = false
      }
    }
    if (isStale()) return

    if (!loadedWorklet) {
      const analyser = ctx.createAnalyser()
      analyser.fftSize = 1024
      analyser.smoothingTimeConstant = 0.25
      inputBus.connect(analyser)
      analyser.connect(outputGain)
      outputGain.connect(ctx.destination)
      this.analyserNode = analyser
      this.analyserBuf = new Float32Array(new ArrayBuffer(analyser.fftSize * 4))
      this.fallbackAnalyzer = new FormantVisemeAnalyzer(ctx.sampleRate)
      this.startFallbackLoop()
    }

    if (ctx.audioWorklet && typeof AudioWorkletNode !== 'undefined' && typeof fetch === 'function') {
      try {
        const resp = await fetch(WLIPSYNC_PROFILE_URL, { cache: 'force-cache' })
        if (isStale() || !resp.ok) return
        const profile = (await resp.json()) as Profile
        if (isStale() || !profile || !Array.isArray(profile.mfccs)) return
        const { createWLipSyncNode } = await import('wlipsync')
        if (isStale()) return
        const wNode = await createWLipSyncNode(ctx, profile)
        if (isStale()) {
          try {
            wNode.disconnect()
          } catch {
            /* ignore */
          }
          return
        }
        wNode.minVolume = -2.6
        wNode.maxVolume = -1.35
        wNode.smoothness = 0.045
        inputBus.connect(wNode)
        this.wlipsyncNode = wNode
        this.wlipsyncReady = true
      } catch {
        if (!isStale()) {
          this.wlipsyncNode = null
          this.wlipsyncReady = false
        }
      }
    }
  }

  private enrichFrameWithVrmVisemes(frame: LipSyncFrame, baseSource: 'worklet' | 'analyser'): LipSyncFrame {
    if (this.wlipsyncReady && this.wlipsyncNode) {
      const wVol = clamp01(this.wlipsyncNode.volume)
      return {
        ...frame,
        speaking: wVol > 0.035 || frame.speaking,
        energy: Math.max(frame.energy, wVol),
        vrmVisemes: mapWLipSyncToVrmVisemes(this.wlipsyncNode.weights, wVol),
        source: 'wlipsync',
      }
    }
    return {
      ...frame,
      vrmVisemes: formantVisemeToVrmVisemes(frame.viseme, frame.speaking ? Math.max(0.35, frame.energy) : 0),
      source: baseSource,
    }
  }

  private startFallbackLoop(): void {
    if (this.fallbackRafId !== null) return
    const tick = (now: number) => {
      if (!this.analyserNode || !this.analyserBuf || !this.fallbackAnalyzer) {
        this.fallbackRafId = null
        return
      }
      if (!this.remoteStreamSource || this.hasActiveScheduledPlayback()) {
        this.analyserNode.getFloatTimeDomainData(this.analyserBuf)
        const frame = this.fallbackAnalyzer.analyzeBuffer(this.analyserBuf, now)
        this.publishFrame(this.enrichFrameWithVrmVisemes(frame, 'analyser'))
      }
      this.fallbackRafId = requestAnimationFrame(tick)
    }
    this.fallbackRafId = requestAnimationFrame(tick)
  }

  private startRemoteTapLoop(): void {
    if (this.remoteRafId !== null) return
    const tick = (now: number) => {
      if (!this.remoteAnalyserNode || !this.remoteAnalyserBuf || !this.remoteAnalyzer) {
        this.remoteRafId = null
        return
      }
      this.remoteAnalyserNode.getFloatTimeDomainData(this.remoteAnalyserBuf)
      const frame = this.remoteAnalyzer.analyzeBuffer(this.remoteAnalyserBuf, now)
      this.publishFrame(this.enrichFrameWithVrmVisemes(frame, 'analyser'))
      this.remoteRafId = requestAnimationFrame(tick)
    }
    this.remoteRafId = requestAnimationFrame(tick)
  }

  private publishFrame(frame: LipSyncFrame): void {
    this.latestFrame = frame
    for (const listener of this.listeners) listener(frame)
  }

  subscribe(listener: LipSyncListener): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  getLatestFrame(): LipSyncFrame {
    const base = this.latestFrame
    if (this.wlipsyncReady && this.wlipsyncNode) {
      const wVol = clamp01(this.wlipsyncNode.volume)
      const vrm = mapWLipSyncToVrmVisemes(this.wlipsyncNode.weights, wVol)
      const out = this.cachedFrame
      out.rms = base.rms
      out.energy = Math.max(base.energy, wVol)
      out.zcr = base.zcr
      out.speaking = wVol > 0.035 || base.speaking
      out.viseme = base.viseme
      out.waveform = base.waveform
      out.timestampMs = base.timestampMs
      out.source = 'wlipsync'
      out.vrmVisemes = vrm
      return out
    }
    if (!base.vrmVisemes) {
      return {
        ...base,
        vrmVisemes: formantVisemeToVrmVisemes(base.viseme, base.speaking ? Math.max(0.35, base.energy) : 0),
      }
    }
    return base
  }

  setMicLevel(rms: number): void {
    this.micLevel = Number.isFinite(rms) ? Math.max(0, Math.min(1, rms)) : 0
  }

  getMicLevel(): number {
    return this.micLevel
  }

  isUsingWLipSync(): boolean {
    return this.wlipsyncReady
  }

  hasActiveScheduledPlayback(): boolean {
    return this.activeSources.size > 0 || this.pendingPcmCount > 0
  }

  async attachMicLevelAnalyser(stream: MediaStream, onLevel?: (rms: number) => void): Promise<() => void> {
    this.detachMicLevelAnalyser()
    const myEpoch = this.initEpoch
    try {
      const ctx = await this.ensureInitialized()
      if (myEpoch !== this.initEpoch || this.ctx !== ctx || ctx.state === 'closed') {
        return () => this.detachMicLevelAnalyser()
      }
      const src = ctx.createMediaStreamSource(stream)
      const analyser = ctx.createAnalyser()
      analyser.fftSize = 512
      analyser.smoothingTimeConstant = 0.35
      src.connect(analyser)
      this.micAnalyserSource = src
      this.micAnalyserNode = analyser
      this.micAnalyserBuf = new Float32Array(new ArrayBuffer(analyser.fftSize * 4))

      const poll = () => {
        if (!this.micAnalyserNode || !this.micAnalyserBuf) {
          this.micAnalyserRafId = null
          return
        }
        this.micAnalyserNode.getFloatTimeDomainData(this.micAnalyserBuf)
        let sumSq = 0
        for (let i = 0; i < this.micAnalyserBuf.length; i += 1) {
          const s = this.micAnalyserBuf[i]
          sumSq += s * s
        }
        const rms = Math.sqrt(sumSq / this.micAnalyserBuf.length)
        this.setMicLevel(rms)
        onLevel?.(rms)
        this.micAnalyserRafId = requestAnimationFrame(poll)
      }
      this.micAnalyserRafId = requestAnimationFrame(poll)
    } catch {
      /* ignore */
    }
    return () => this.detachMicLevelAnalyser()
  }

  detachMicLevelAnalyser(): void {
    if (this.micAnalyserRafId !== null) {
      cancelAnimationFrame(this.micAnalyserRafId)
      this.micAnalyserRafId = null
    }
    try {
      this.micAnalyserSource?.disconnect()
      this.micAnalyserNode?.disconnect()
    } catch {
      /* ignore */
    }
    this.micAnalyserSource = null
    this.micAnalyserNode = null
    this.micAnalyserBuf = null
    this.setMicLevel(0)
  }

  async attachRemoteMediaStream(stream: MediaStream): Promise<void> {
    const myEpoch = this.initEpoch
    const ctx = await this.ensureInitialized()
    if (myEpoch !== this.initEpoch || this.ctx !== ctx || ctx.state === 'closed') return
    this.detachRemoteMediaStream()

    const audioEl = document.createElement('audio')
    audioEl.autoplay = true
    audioEl.muted = false
    audioEl.setAttribute('playsinline', 'true')
    audioEl.setAttribute('data-alice-webrtc-aec-sink', 'true')
    audioEl.style.display = 'none'
    audioEl.srcObject = stream
    document.body?.appendChild(audioEl)
    void audioEl.play().catch(() => {})
    this.remoteAudioEl = audioEl

    const source = ctx.createMediaStreamSource(stream)
    if (this.wlipsyncReady && this.wlipsyncNode) source.connect(this.wlipsyncNode)
    const remoteAnalyser = ctx.createAnalyser()
    remoteAnalyser.fftSize = 1024
    remoteAnalyser.smoothingTimeConstant = 0.25
    source.connect(remoteAnalyser)

    this.remoteStreamSource = source
    this.remoteAnalyserNode = remoteAnalyser
    this.remoteAnalyserBuf = new Float32Array(new ArrayBuffer(remoteAnalyser.fftSize * 4))
    this.remoteAnalyzer = new FormantVisemeAnalyzer(ctx.sampleRate)
    this.startRemoteTapLoop()
  }

  detachRemoteMediaStream(): void {
    if (this.remoteRafId !== null) {
      cancelAnimationFrame(this.remoteRafId)
      this.remoteRafId = null
    }
    try {
      this.remoteStreamSource?.disconnect()
      this.remoteAnalyserNode?.disconnect()
    } catch {
      /* ignore */
    }
    this.remoteStreamSource = null
    this.remoteAnalyserNode = null
    this.remoteAnalyserBuf = null
    this.remoteAnalyzer = null
    if (this.remoteAudioEl) {
      this.remoteAudioEl.pause()
      this.remoteAudioEl.srcObject = null
      this.remoteAudioEl.remove()
      this.remoteAudioEl = null
    }
  }

  async playWavArrayBuffer(
    rawArrayBuf: ArrayBuffer,
    options: { stopExisting?: boolean } = {},
  ): Promise<{ durationMs: number; cancelled?: boolean }> {
    const ctx = await this.ensureInitialized()
    if (options.stopExisting !== false) this.stopPlayback()
    const startEpoch = this.pcmEpoch

    const audioBuffer = await ctx.decodeAudioData(rawArrayBuf.slice(0))
    const durationMs = Math.round(audioBuffer.duration * 1000)

    if (startEpoch !== this.pcmEpoch) return { durationMs, cancelled: true }

    return new Promise((resolve) => {
      const source = ctx.createBufferSource()
      source.buffer = audioBuffer
      source.connect(this.inputBus!)
      this.activeSources.add(source)
      this.setPlaybackActive(true)

      let settled = false
      const settleCancelled = () => {
        if (settled) return
        settled = true
        this.pendingWavResolvers.delete(settleCancelled)
        resolve({ durationMs, cancelled: true })
      }
      this.pendingWavResolvers.add(settleCancelled)

      const startAt = ctx.currentTime + 0.012
      this.currentTurnStartTime = startAt
      this.currentTurnQueuedEndTime = startAt + audioBuffer.duration

      source.onended = () => {
        this.activeSources.delete(source)
        this.pendingWavResolvers.delete(settleCancelled)
        if (this.activeSources.size === 0 && this.pendingPcmCount === 0) {
          this.currentTurnStartTime = null
          this.currentTurnQueuedEndTime = 0
          this.notifyPlaybackIdle()
        }
        if (!settled) {
          settled = true
          resolve({ durationMs })
        }
      }
      source.start(startAt)
    })
  }

  async playWavBase64(
    wavBase64: string,
    options: { stopExisting?: boolean } = {},
  ): Promise<{ durationMs: number; cancelled?: boolean }> {
    const bytes = decodeBase64ToBytes(wavBase64)
    const arrayBuf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer
    return this.playWavArrayBuffer(arrayBuf, options)
  }

  private schedulePcm16Sync(ctx: AudioContext, pcmBase64: string, sampleRate: number): number {
    const bytes = decodeBase64ToBytes(pcmBase64)
    const floats = pcm16BytesToFloat32(bytes)
    if (floats.length === 0) return this.getPlayedAudioMs()

    const buffer = ctx.createBuffer(1, floats.length, sampleRate)
    buffer.getChannelData(0).set(floats)

    const source = ctx.createBufferSource()
    source.buffer = buffer
    source.connect(this.inputBus!)
    this.activeSources.add(source)
    this.setPlaybackActive(true)

    const now = ctx.currentTime
    const nowPerf = typeof performance !== 'undefined' ? performance.now() : Date.now()
    const isFreshTurn = this.currentTurnStartTime === null
    const wasUnderrun = !isFreshTurn && this.nextPcmStartTime < now + 0.015

    if (wasUnderrun) {
      this.underrunCount += 1
      this.adaptivePrebufferS = Math.min(MAX_PCM_PREBUFFER_S, this.adaptivePrebufferS + 0.04)
      const fadeSamples = Math.min(floats.length, Math.max(16, Math.round(sampleRate * PCM_UNDERRUN_FADE_S)))
      const ch = buffer.getChannelData(0)
      for (let i = 0; i < fadeSamples; i += 1) ch[i] *= i / fadeSamples
    } else if (!isFreshTurn && this.lastChunkArrivalMs > 0) {
      const gapMs = nowPerf - this.lastChunkArrivalMs
      if (gapMs > 260) {
        this.adaptivePrebufferS = Math.min(MAX_PCM_PREBUFFER_S, this.adaptivePrebufferS + 0.02)
      } else if (gapMs < 140 && this.adaptivePrebufferS > INITIAL_PCM_PREBUFFER_S) {
        this.adaptivePrebufferS = Math.max(INITIAL_PCM_PREBUFFER_S, this.adaptivePrebufferS - 0.004)
      }
    }
    this.lastChunkArrivalMs = nowPerf

    if (this.nextPcmStartTime < now + 0.015) {
      this.nextPcmStartTime = now + this.adaptivePrebufferS
      if (this.currentTurnStartTime === null) this.currentTurnStartTime = this.nextPcmStartTime
    }

    const startAt = this.nextPcmStartTime
    this.nextPcmStartTime += buffer.duration
    this.currentTurnQueuedEndTime = this.nextPcmStartTime

    source.onended = () => {
      this.activeSources.delete(source)
      if (this.activeSources.size === 0 && this.pendingPcmCount === 0) {
        this.currentTurnStartTime = null
        this.currentTurnQueuedEndTime = 0
        this.notifyPlaybackIdle()
      }
    }
    source.start(startAt)
    return this.getPlayedAudioMs()
  }

  enqueuePcm16Base64(pcmBase64: string, sampleRate = 24000): Promise<number> {
    if (this.ctx && this.ctx.state === 'running' && this.inputBus && this.pendingPcmCount === 0) {
      return Promise.resolve(this.schedulePcm16Sync(this.ctx, pcmBase64, sampleRate))
    }
    const myEpoch = this.pcmEpoch
    this.pendingPcmCount += 1
    this.pcmInitChain = this.pcmInitChain
      .then(async () => {
        if (myEpoch !== this.pcmEpoch) return 0
        const ctx = await this.ensureInitialized()
        if (myEpoch !== this.pcmEpoch) return 0
        return this.schedulePcm16Sync(ctx, pcmBase64, sampleRate)
      })
      .finally(() => {
        this.pendingPcmCount = Math.max(0, this.pendingPcmCount - 1)
        if (this.activeSources.size === 0 && this.pendingPcmCount === 0 && this.playbackActive) {
          this.currentTurnStartTime = null
          this.currentTurnQueuedEndTime = 0
          this.notifyPlaybackIdle()
        }
      })
    return this.pcmInitChain
  }

  getPlayedAudioMs(): number {
    if (!this.ctx || this.currentTurnStartTime === null) return 0
    const elapsed = Math.max(0, this.ctx.currentTime - this.currentTurnStartTime)
    const maxQueued = Math.max(0, this.currentTurnQueuedEndTime - this.currentTurnStartTime)
    return Math.round(Math.min(elapsed, maxQueued) * 1000)
  }

  stopPlayback(): void {
    this.pcmEpoch += 1
    for (const src of this.activeSources) {
      try {
        src.onended = null
        src.stop()
        src.disconnect()
      } catch {
        /* ignore */
      }
    }
    this.activeSources.clear()
    for (const cancelResolver of Array.from(this.pendingWavResolvers)) cancelResolver()
    this.pendingWavResolvers.clear()
    this.nextPcmStartTime = 0
    this.currentTurnStartTime = null
    this.currentTurnQueuedEndTime = 0
    this.setPlaybackActive(false)
    this.publishFrame(EMPTY_LIPSYNC_FRAME)
  }

  stopAllPlayback(): void {
    this.stopPlayback()
    this.detachRemoteMediaStream()
    this.detachMicLevelAnalyser()
  }

  dispose(): void {
    this.initEpoch += 1
    this.initPromise = null
    this.stopAllPlayback()
    if (this.fallbackRafId !== null) {
      cancelAnimationFrame(this.fallbackRafId)
      this.fallbackRafId = null
    }
    try {
      this.wlipsyncNode?.disconnect()
      if (this.workletNode) {
        this.workletNode.port.onmessage = null
        this.workletNode.disconnect()
      }
      this.analyserNode?.disconnect()
      this.inputBus?.disconnect()
      this.outputGain?.disconnect()
    } catch {
      /* ignore */
    }
    this.wlipsyncNode = null
    this.wlipsyncReady = false
    this.workletNode = null
    this.workletReady = false
    this.analyserNode = null
    this.inputBus = null
    this.outputGain = null
    if (this.ctx) {
      void this.ctx.close().catch(() => {})
      this.ctx = null
    }
    this.listeners.clear()
    this.playbackIdleListeners.clear()
    this.playbackStateListeners.clear()
  }
}
