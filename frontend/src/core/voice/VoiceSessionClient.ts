import {
  type ActiveVoiceTransport,
  type AppRuntimeSettings,
  type CompanionEmotion,
  type CompanionGesture,
  type CompanionSpeechState,
  type RealtimeBillingSummary,
  type VoiceConnectionState,
  type VoiceLatencyTelemetry,
} from '../../types/factory'
import type { LipSyncEngine } from '../audio/LipSyncEngine'

export const ESTOP_VOICE_REGEX =
  /(?:急停|紧急停止|立刻停下|马上停下|马上停止|停下|别动|紧急暂停|\bemergency\s*stop\b|\be-?stop\b|\bhalt\s*now\b)/i

const WHISPER_HALLUCINATION_REGEX =
  /^(?:thank\s*you(?:\s+for\s+watching)?\.?|thanks\s+for\s+watching\.?|subtitles?\s+by.*|请不吝点赞.*|感谢收看.*|谢谢观看.*|字幕由.*|MBC.*|ご視聴ありがとう.*|这是赛博分拣工厂工作台.*|this\s+is\s+the\s+cyber\s+sorting\s+factory\s+bench.*|[\s.,!?。，！？…·~～\-_]+)$/i

const SILENT_TOOLS = new Set<string>(['set_avatar_expression'])
const WEBRTC_MAX_SESSION_MS = 55 * 60 * 1000 // 55-min silent rotation before OpenAI's 60-min hard limit

const REALTIME_PRICING_PER_1M: Record<
  string,
  { textIn: number; textCached: number; textOut: number; audioIn: number; audioCached: number; audioOut: number }
> = {
  'gpt-realtime-mini': {
    textIn: 0.6,
    textCached: 0.06,
    textOut: 2.4,
    audioIn: 10.0,
    audioCached: 0.3,
    audioOut: 20.0,
  },
  'gpt-realtime': {
    textIn: 4.0,
    textCached: 0.4,
    textOut: 16.0,
    audioIn: 32.0,
    audioCached: 0.4,
    audioOut: 64.0,
  },
}

class ClientRealtimeBillingTracker {
  private readonly model: string
  private totalUsd = 0
  private inputAudioTokens = 0
  private outputAudioTokens = 0

  constructor(model: string) {
    this.model = model || 'gpt-realtime'
  }

  recordUsage(usage: Record<string, unknown> | null | undefined, warnUsd: number, maxUsd: number): RealtimeBillingSummary {
    if (!usage || typeof usage !== 'object') {
      return this.summary(warnUsd, maxUsd)
    }
    const rates = this.model.includes('mini')
      ? REALTIME_PRICING_PER_1M['gpt-realtime-mini']
      : REALTIME_PRICING_PER_1M['gpt-realtime']

    const inDet = (usage.input_token_details as Record<string, unknown> | undefined) ?? {}
    const outDet = (usage.output_token_details as Record<string, unknown> | undefined) ?? {}
    const cachedDet = (inDet.cached_tokens_details as Record<string, unknown> | undefined) ?? {}

    const inTextTotal = Number(inDet.text_tokens ?? 0) || 0
    const inAudioTotal = Number(inDet.audio_tokens ?? 0) || 0
    const inCachedText = Number(cachedDet.text_tokens ?? 0) || 0
    const inCachedAudio = Number(cachedDet.audio_tokens ?? 0) || 0
    const inTextUncached = Math.max(0, inTextTotal - inCachedText)
    const inAudioUncached = Math.max(0, inAudioTotal - inCachedAudio)

    const outText = Number(outDet.text_tokens ?? 0) || 0
    const outAudio = Number(outDet.audio_tokens ?? 0) || 0

    const deltaUsd =
      (inTextUncached * rates.textIn +
        inCachedText * rates.textCached +
        inAudioUncached * rates.audioIn +
        inCachedAudio * rates.audioCached +
        outText * rates.textOut +
        outAudio * rates.audioOut) /
      1_000_000

    this.inputAudioTokens += inAudioTotal
    this.outputAudioTokens += outAudio
    this.totalUsd = Math.round((this.totalUsd + deltaUsd) * 1_000_000) / 1_000_000
    return this.summary(warnUsd, maxUsd)
  }

  summary(warnUsd: number, maxUsd: number): RealtimeBillingSummary {
    return {
      total_usd: Math.round(this.totalUsd * 10_000) / 10_000,
      input_audio_tokens: this.inputAudioTokens,
      output_audio_tokens: this.outputAudioTokens,
      warn_usd: warnUsd,
      max_usd: maxUsd,
    }
  }
}

export function isAsrSilenceHallucination(text: string): boolean {
  const clean = text.trim()
  if (!clean) return true
  if (clean.length <= 1 && !/[停好嗯行哦喂]/.test(clean)) return true
  if ((clean.match(/、/g) ?? []).length >= 4 && clean.length < 120) return true
  return WHISPER_HALLUCINATION_REGEX.test(clean)
}

export function isVoiceEstopIntent(text: string): boolean {
  return ESTOP_VOICE_REGEX.test(text.trim())
}

const VOICE_HALLUCINATION_CLAIM_PATTERNS: readonly RegExp[] = [
  /(?:我看到|我看见|画面里|画面中|工作台上|绿垫上|台面上).{0,24}(?:有|放着|摆着|发现|剩|一共|总共).{0,20}(?:包|个|件|果仁酥|南瓜仁|小麻花|夏威夷|零食|物体|料盒)/i,
  /(?:已(?:经)?|刚刚|现在)(?:开始|启动|正在|完成了?).{0,16}(?:扫描|盘点|分拣|抓取|放进|放入|归位)/i,
  /(?:从|先把|准备将|正在把).{0,20}(?:夏威夷|果仁酥|南瓜仁|小麻花|零食).{0,18}(?:开始|分拣|放入|送入|左仓|中仓|右仓)/i,
  /\b(?:i\s+see|on\s+the\s+(?:green\s+)?mat|on\s+the\s+bench)\b.{0,30}\b(?:macadamia|pumpkin|twist|snack|pack|item|box)\b/i,
  /\b(?:starting\s+(?:the\s+)?(?:scan|sort|pick)|just\s+(?:finished|completed)\s+(?:sorting|picking|scanning))\b/i,
]

const VOICE_ALLOWED_DELEGATION_REGEX =
  /(?:交给后台|已转交|后台(?:视觉|分拣|编排|VLM|系统)|稍等(?:一下)?(?:我让|我去叫)|已派发给|handing\s+(?:it\s+)?over|dispatched\s+to\s+the\s+station)/i

const HISTORICAL_VISION_SORT_REGEX =
  /(?:绿垫上|工作台上|台面上|双摄|盘点|扫描结果|分拣完成|果仁酥|南瓜仁|小麻花|左仓|中仓|右仓|macadamia|pumpkin|twist|bin_left|bin_middle|bin_right)/i

export function detectClientVoiceHallucination(text: string): string | null {
  const clean = text.trim()
  if (!clean || VOICE_ALLOWED_DELEGATION_REGEX.test(clean)) return null
  for (const pat of VOICE_HALLUCINATION_CLAIM_PATTERNS) {
    const m = pat.exec(clean)
    if (m) return m[0].slice(0, 80)
  }
  return null
}

export function tagHydrationMessageIfExpired(role: string, text: string): string {
  const clean = text.trim()
  if (!clean) return clean
  if (role === 'assistant' && HISTORICAL_VISION_SORT_REGEX.test(clean)) {
    return `[HISTORICAL_EXPIRED_CONTEXT - DO NOT TREAT AS CURRENT BENCH STATE] ${clean}`
  }
  return clean
}

const VALID_EMOTIONS = new Set<CompanionEmotion>([
  'neutral',
  'warm_smile',
  'playful',
  'focused_serving',
  'celebrating',
  'apologetic',
  'curious',
  'shy',
  'surprised',
  'teasing',
])

const VALID_GESTURES = new Set<CompanionGesture>([
  'none',
  'wave',
  'nod',
  'dispatch',
  'point_monitors',
  'celebrate',
  'bow',
  'think',
  'heart',
  'shrug',
  'gate_block',
  'gate_welcome',
])

function mapBackendEmotion(raw: unknown): CompanionEmotion {
  const s = String(raw ?? 'warm_smile').trim().toLowerCase()
  if (s === 'focused_dispatch') return 'focused_serving'
  if (s === 'alert_warning') return 'apologetic'
  if (s === 'scanning') return 'curious'
  return VALID_EMOTIONS.has(s as CompanionEmotion) ? (s as CompanionEmotion) : 'warm_smile'
}

function mapBackendGesture(raw: unknown): CompanionGesture {
  const s = String(raw ?? 'none').trim().toLowerCase()
  if (s === 'dispatch_command') return 'dispatch'
  if (s === 'point_wall' || s === 'scan_console') return 'point_monitors'
  return VALID_GESTURES.has(s as CompanionGesture) ? (s as CompanionGesture) : 'none'
}

const TAG_PATTERN = /\[(emotion|gesture)\s*=\s*([a-z_]+)\]/gi

export function extractInlineExpressionTags(rawText: string): {
  cleanText: string
  emotion: CompanionEmotion | null
  gesture: CompanionGesture | null
} {
  let emotion: CompanionEmotion | null = null
  let gesture: CompanionGesture | null = null
  const cleanText = rawText
    .replace(TAG_PATTERN, (_m, kind: string, val: string) => {
      const k = kind.toLowerCase()
      const v = val.toLowerCase()
      if (k === 'emotion' && VALID_EMOTIONS.has(v as CompanionEmotion)) {
        emotion = v as CompanionEmotion
      } else if (k === 'gesture' && VALID_GESTURES.has(v as CompanionGesture)) {
        gesture = v as CompanionGesture
      }
      return ''
    })
    .replace(/\s{2,}/g, ' ')
    .trim()
  return { cleanText, emotion, gesture }
}

export function inferFactoryExpressionFromText(text: string): {
  emotion: CompanionEmotion
  gesture: CompanionGesture
} {
  const s = text.trim()
  if (!s) return { emotion: 'warm_smile', gesture: 'none' }
  if (/(急停|停机|锁死|安全暂停|异物|告警|故障|抱歉|失败|超时|未能|e-?stop|warning|sorry|fault|timeout)/i.test(s)) {
    return { emotion: 'apologetic', gesture: 'shrug' }
  }
  if (/(完成|搞定|入盒|归位啦|太棒|顺利|done|finished|sorted|great job|success)/i.test(s)) {
    return { emotion: 'celebrating', gesture: 'celebrate' }
  }
  if (/(三屏|监控|俯视|腕部|摄像头|画面|左侧|屏幕|camera|monitor|screen|top|wrist|main)/i.test(s)) {
    return { emotion: 'curious', gesture: 'point_monitors' }
  }
  if (/(分拣|抓取|夏威夷果|南瓜仁|小麻花|左仓|中仓|右仓|开始执行|派发|扫描|盘点|dispatch|sort|pick|scan)/i.test(s)) {
    return { emotion: 'focused_serving', gesture: 'dispatch' }
  }
  if (/(欢迎|你好|嗨|回来|推门|进车间|hello|welcome|hi there)/i.test(s)) {
    return { emotion: 'warm_smile', gesture: 'wave' }
  }
  if (/(想想|稍等|分析|查看|判断|think|let me check|hmm)/i.test(s)) {
    return { emotion: 'curious', gesture: 'think' }
  }
  if (/(嘿嘿|嘻嘻|哈哈|别急|占着|晚风|好玩|hehe|haha|playful)/i.test(s)) {
    return { emotion: 'playful', gesture: 'nod' }
  }
  return { emotion: 'warm_smile', gesture: 'none' }
}

function arrayBufferToBase64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf)
  let binary = ''
  const chunk = 0x8000
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk))
  }
  return btoa(binary)
}

export interface HarnessSessionUpdatePayload {
  instructions?: string
  tools?: unknown[]
  asr_language?: string
  asr_prompt?: string
  transcribe_model?: string
}

export interface VoiceProactiveCueInput {
  trigger: string
  prompt: string
  factualEventText?: string
  emotion?: CompanionEmotion
  gesture?: CompanionGesture
}

export interface VoiceSessionCallbacks {
  onConnectionState?: (state: VoiceConnectionState, transport: ActiveVoiceTransport, detail?: string) => void
  onSpeechState?: (state: CompanionSpeechState) => void
  onUserSpeechActive?: (active: boolean) => void
  onUserTranscript?: (text: string, isFinal: boolean) => void
  onAssistantTextDelta?: (delta: string, fullText: string) => void
  onAssistantTextDone?: (text: string) => void
  onExpression?: (emotion: CompanionEmotion, gesture: CompanionGesture) => void
  onToolActivity?: (toolName: string, status: 'running' | 'done' | 'error', detail?: string) => void
  onHallucinationGuard?: (matched: string, text: string) => void
  onTelemetry?: (telemetry: VoiceLatencyTelemetry) => void
  onBilling?: (billing: RealtimeBillingSummary, warning?: string) => void
  onBudgetExceeded?: (message: string) => void
  onEstopTriggered?: (reason: string) => void
  onError?: (message: string) => void
  onMicLevel?: (rms: number) => void
}

export interface VoiceSessionStartOptions {
  sessionId: string
  settings: AppRuntimeSettings
  micStream?: MediaStream | null
  micDeviceId?: string
  initialMuted?: boolean
}

/**
 * Unified 4-Tier Real-Time Voice Session Client for Alice Sorting Factory:
 * - Tier 1 (`cloud_realtime`): OpenAI Realtime WebRTC direct audio (with Hardware AEC, strict ReAct tool state machine,
 *   client-side budget guard, 55-min session rotation, language-drift recovery) + runtime auto-failover to `/ws/realtime-relay`
 * - Tier 2 (`gemini_live`): Gemini 3.8 Live bidirectional WS relay (`/ws/gemini-live-relay`)
 * - Tier 3 (`hybrid_balanced`) & Tier 4 (`local_offline`): `/ws/voice` (Silero VAD v5 + SenseVoice INT8 + Kokoro v1.1 / Matcha)
 */
export class VoiceSessionClient {
  private readonly lipSync: LipSyncEngine
  private readonly cb: VoiceSessionCallbacks

  private state: VoiceConnectionState = 'disconnected'
  private transport: ActiveVoiceTransport = 'idle'
  private sessionId = 'station-01'
  private settings: AppRuntimeSettings | null = null
  private muted = false
  private fullDuplex = true
  private pttActive = false
  private sessionEpoch = 0

  // WebRTC state
  private pc: RTCPeerConnection | null = null
  private dc: RTCDataChannel | null = null
  private webrtcRotationTimer: number | null = null
  private webrtcBilling: ClientRealtimeBillingTracker | null = null
  private budgetWarned = false
  private budgetExceeded = false

  // WebRTC ReAct & Turn State Machine (prevents overlapping responses, duplicate tool fires, and ghost picks)
  private activeResponseId: string | null = null
  private responseCreateInFlight = false
  private pendingToolCalls = new Set<string>()
  private pendingNonSilentOutputs = 0
  private pendingProactiveCue: VoiceProactiveCueInput | null = null
  private sessionInstructions = ''
  private sessionTools: unknown[] = []
  private sessionAsrLanguage = 'zh'
  private sessionAsrPrompt = ''
  private lastUserTranscript = ''
  private instructionSyncTimer: number | null = null

  // WebSocket state (OpenAI relay, Gemini relay, or local /ws/voice)
  private ws: WebSocket | null = null

  // Mic capture AudioWorklet graph
  private micStream: MediaStream | null = null
  private ownsMicStream = false
  private micCtx: AudioContext | null = null
  private micSource: MediaStreamAudioSourceNode | null = null
  private micWorklet: AudioWorkletNode | null = null
  private micMuteGain: GainNode | null = null
  private unsubPlaybackState: (() => void) | null = null

  // Assistant text accumulator & audio flight-recorder state
  private currentAssistantText = ''
  private wavQueue: Promise<void> = Promise.resolve()
  private turnHadBridgeToolCall = false
  private narratingVerifiedCompletion = false
  private micRecorder: MediaRecorder | null = null
  private micChunks: Blob[] = []
  private micRecordStartedAtMs = 0
  private remoteRecorder: MediaRecorder | null = null
  private remoteChunks: Blob[] = []
  private remoteRecordStartedAtMs = 0

  constructor(lipSync: LipSyncEngine, callbacks: VoiceSessionCallbacks = {}) {
    this.lipSync = lipSync
    this.cb = callbacks
  }

  private reportRunEvent(body: Record<string, unknown>): void {
    try {
      void fetch('/api/runs/current/events', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }).catch(() => {})
    } catch {
      /* non-fatal */
    }
  }

  private startMediaTrackRecorder(stream: MediaStream, track: 'user_mic' | 'alice_out'): void {
    if (this.settings?.recording?.record_audio === false) return
    if (typeof MediaRecorder === 'undefined') return
    try {
      const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : MediaRecorder.isTypeSupported('audio/webm')
          ? 'audio/webm'
          : ''
      const rec = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream)
      const startedAt = Date.now()
      if (track === 'user_mic') {
        this.micChunks = []
        this.micRecorder = rec
        this.micRecordStartedAtMs = startedAt
        rec.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) this.micChunks.push(ev.data)
        }
      } else {
        this.remoteChunks = []
        this.remoteRecorder = rec
        this.remoteRecordStartedAtMs = startedAt
        rec.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) this.remoteChunks.push(ev.data)
        }
      }
      rec.start(2000)
    } catch {
      /* browser audio recorder optional */
    }
  }

  private flushMediaTrackRecorders(): void {
    const flushOne = (rec: MediaRecorder | null, chunks: Blob[], track: 'user_mic' | 'alice_out', startedAt: number) => {
      if (!rec) return
      const mime = rec.mimeType || 'audio/webm'
      const uploadChunks = async (collected: Blob[]) => {
        if (!collected.length) return
        try {
          const blob = new Blob(collected, { type: mime })
          if (blob.size < 64) return
          const buf = await blob.arrayBuffer()
          const b64 = arrayBufferToBase64(buf)
          await fetch('/api/runs/current/media/audio', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              track,
              audio_b64: b64,
              mime_type: mime,
              start_rel_ms: Math.max(0, startedAt > 0 ? 0 : 0),
            }),
          })
        } catch {
          /* ignore */
        }
      }
      if (rec.state !== 'inactive') {
        rec.onstop = () => {
          void uploadChunks([...chunks])
        }
        try {
          rec.stop()
        } catch {
          void uploadChunks([...chunks])
        }
      } else {
        void uploadChunks([...chunks])
      }
    }

    flushOne(this.micRecorder, this.micChunks, 'user_mic', this.micRecordStartedAtMs)
    flushOne(this.remoteRecorder, this.remoteChunks, 'alice_out', this.remoteRecordStartedAtMs)
    this.micRecorder = null
    this.remoteRecorder = null
    this.micChunks = []
    this.remoteChunks = []
  }

  getState(): VoiceConnectionState {
    return this.state
  }

  getTransport(): ActiveVoiceTransport {
    return this.transport
  }

  isMuted(): boolean {
    return this.muted
  }

  isConnected(): boolean {
    return this.state === 'connected'
  }

  private setStatus(state: VoiceConnectionState, transport: ActiveVoiceTransport, detail?: string): void {
    this.state = state
    this.transport = transport
    this.cb.onConnectionState?.(state, transport, detail)
  }

  private emitTextExpression(text: string): void {
    const { emotion, gesture } = inferFactoryExpressionFromText(text)
    this.cb.onExpression?.(emotion, gesture)
  }

  private resetWebRtcTurnState(): void {
    this.activeResponseId = null
    this.responseCreateInFlight = false
    this.pendingToolCalls.clear()
    this.pendingNonSilentOutputs = 0
    this.pendingProactiveCue = null
  }

  private async acquireMicStream(provided?: MediaStream | null, deviceId?: string): Promise<MediaStream> {
    if (provided && provided.getAudioTracks().some((t) => t.readyState === 'live')) {
      this.micStream = provided
      this.ownsMicStream = false
      return provided
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('当前浏览器不支持麦克风采集（mediaDevices.getUserMedia 不可用）')
    }
    const audioConstraint: MediaTrackConstraints = {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: 1,
      ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: audioConstraint,
      video: false,
    })
    this.micStream = stream
    this.ownsMicStream = true
    return stream
  }

  private async setupPcmCaptureWorklet(
    stream: MediaStream,
    targetSampleRate: 16000 | 24000,
    onChunk: (pcm16Buf: ArrayBuffer, rms: number) => void,
  ): Promise<void> {
    this.teardownPcmCaptureWorklet()
    const AudioCtx =
      window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
    const ctx = new AudioCtx()
    if (ctx.state === 'suspended') {
      await ctx.resume()
    }
    await ctx.audioWorklet.addModule('/audio/pcm-capture-worklet.js')
    const source = ctx.createMediaStreamSource(stream)
    const worklet = new AudioWorkletNode(ctx, 'alice-pcm-capture-processor', {
      processorOptions: {
        targetSampleRate,
        chunkSamples: Math.round(targetSampleRate * 0.025),
      },
    })
    const effectivelyMuted = this.muted || (!this.fullDuplex && !this.pttActive)
    worklet.port.postMessage({ type: 'mute', muted: effectivelyMuted })
    worklet.port.onmessage = (ev: MessageEvent) => {
      const msg = ev.data as { type?: string; buffer?: ArrayBuffer; rms?: number } | null
      if (!msg) return
      if (typeof msg.rms === 'number') {
        this.lipSync.setMicLevel(msg.rms)
        this.cb.onMicLevel?.(msg.rms)
      }
      const gateClosed = this.muted || (!this.fullDuplex && !this.pttActive)
      if (msg.type === 'pcm16' && msg.buffer && !gateClosed) {
        onChunk(msg.buffer, msg.rms ?? 0)
      }
    }
    const muteGain = ctx.createGain()
    muteGain.gain.value = 0
    source.connect(worklet)
    worklet.connect(muteGain)
    muteGain.connect(ctx.destination)

    this.micCtx = ctx
    this.micSource = source
    this.micWorklet = worklet
    this.micMuteGain = muteGain
  }

  private teardownPcmCaptureWorklet(): void {
    try {
      if (this.micWorklet) {
        this.micWorklet.port.onmessage = null
        this.micWorklet.disconnect()
      }
      this.micSource?.disconnect()
      this.micMuteGain?.disconnect()
    } catch {
      /* ignore */
    }
    this.micWorklet = null
    this.micSource = null
    this.micMuteGain = null
    if (this.micCtx) {
      void this.micCtx.close().catch(() => {})
      this.micCtx = null
    }
  }

  private triggerEstopFastPath(reason: string): void {
    this.lipSync.stopPlayback()
    this.cb.onEstopTriggered?.(reason)
    void fetch('/api/estop', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reason: `voice_fastpath:${reason}` }),
    }).catch(() => {})
  }

  private syncMicTrackGate(): void {
    const enabled = !this.muted && (this.fullDuplex || this.pttActive)
    if (this.micStream) {
      for (const track of this.micStream.getAudioTracks()) {
        track.enabled = enabled
      }
    }
    this.micWorklet?.port.postMessage({ type: 'mute', muted: !enabled })
    if (!enabled) {
      this.lipSync.setMicLevel(0)
      this.cb.onMicLevel?.(0)
    }
  }

  async start(opts: VoiceSessionStartOptions): Promise<void> {
    this.stop()
    const epoch = ++this.sessionEpoch
    this.sessionId = opts.sessionId
    this.settings = opts.settings
    this.muted = Boolean(opts.initialMuted)
    this.fullDuplex = opts.settings.full_duplex !== false
    this.pttActive = false
    this.currentAssistantText = ''
    this.budgetWarned = false
    this.budgetExceeded = false
    this.resetWebRtcTurnState()

    const tier = opts.settings.voice_tier
    this.setStatus('connecting', 'idle', `正在连接 ${tier}…`)

    try {
      await this.lipSync.ensureInitialized()
      const stream = await this.acquireMicStream(opts.micStream, opts.micDeviceId)
      if (epoch !== this.sessionEpoch) return

      this.syncMicTrackGate()

      if (tier === 'cloud_realtime') {
        const mode = opts.settings.realtime_transport
        if (mode === 'ws_relay') {
          await this.startOpenAiWsRelay(stream, epoch)
        } else {
          try {
            await this.startOpenAiWebRtc(stream, epoch)
          } catch (webrtcErr) {
            if (epoch !== this.sessionEpoch) return
            if (mode === 'webrtc') {
              throw webrtcErr
            }
            this.cleanupTransportOnly()
            await this.startOpenAiWsRelay(stream, epoch)
          }
        }
      } else if (tier === 'gemini_live') {
        await this.startGeminiLiveWs(stream, epoch)
      } else {
        await this.startLocalVoiceWs(stream, epoch)
      }
    } catch (err) {
      if (epoch !== this.sessionEpoch) return
      const msg = err instanceof Error ? err.message : String(err)
      this.setStatus('error', 'idle', msg)
      this.cb.onError?.(msg)
      throw err
    }
  }

  private async fetchAndSyncHarnessInstructions(epoch: number, pushUpdate = true): Promise<void> {
    try {
      const r = await fetch(
        `/api/harness/session/${encodeURIComponent(this.sessionId)}/instructions?target=openai_realtime`,
      )
      if (!r.ok || epoch !== this.sessionEpoch) return
      const data = (await r.json()) as {
        instructions?: string
        tools?: unknown[]
        asr_language?: string
        asr_prompt?: string
        transcribe_model?: string
      }
      if (data.instructions) this.sessionInstructions = data.instructions
      if (Array.isArray(data.tools)) this.sessionTools = data.tools
      if (data.asr_language) this.sessionAsrLanguage = data.asr_language
      if (typeof data.asr_prompt === 'string') this.sessionAsrPrompt = data.asr_prompt
      if (pushUpdate && this.transport === 'openai_webrtc') {
        this.applyHarnessSessionUpdate({
          instructions: this.sessionInstructions,
          tools: this.sessionTools,
          asr_language: this.sessionAsrLanguage,
          asr_prompt: this.sessionAsrPrompt,
          transcribe_model: data.transcribe_model ?? this.settings?.realtime_transcribe_model,
        })
      }
    } catch {
      /* ignore non-fatal sync error */
    }
  }

  private async hydratePriorConversation(epoch: number): Promise<void> {
    if (this.transport !== 'openai_webrtc' || !this.dc || this.dc.readyState !== 'open') return
    try {
      const r = await fetch(`/api/conversation/${encodeURIComponent(this.sessionId)}/history?max_turns=6`)
      if (!r.ok || epoch !== this.sessionEpoch) return
      const data = (await r.json()) as { messages?: Array<{ role?: string; content?: string }> }
      const msgs = data.messages ?? []
      if (!msgs.length || !this.dc || this.dc.readyState !== 'open') return
      for (const m of msgs) {
        const rawText = String(m.content ?? '').trim()
        if (!rawText) continue
        const role = m.role === 'assistant' ? 'assistant' : 'user'
        const safeText = tagHydrationMessageIfExpired(role, rawText)
        this.dc.send(
          JSON.stringify({
            type: 'conversation.item.create',
            item: {
              type: 'message',
              role,
              content: [{ type: role === 'assistant' ? 'text' : 'input_text', text: safeText.slice(0, 600) }],
            },
          }),
        )
      }
    } catch {
      /* optional hydration */
    }
  }

  /** Push live compiled instructions / tools / ASR hints onto an active WebRTC DataChannel. */
  applyHarnessSessionUpdate(update: HarnessSessionUpdatePayload): boolean {
    if (update.instructions) this.sessionInstructions = update.instructions
    if (Array.isArray(update.tools)) this.sessionTools = update.tools
    if (update.asr_language) this.sessionAsrLanguage = update.asr_language
    if (typeof update.asr_prompt === 'string') this.sessionAsrPrompt = update.asr_prompt

    if (this.transport !== 'openai_webrtc' || !this.dc || this.dc.readyState !== 'open') {
      return false
    }
    const transPatch: Record<string, unknown> = {
      model: update.transcribe_model || this.settings?.realtime_transcribe_model || 'gpt-4o-transcribe',
    }
    if (this.sessionAsrLanguage) transPatch.language = this.sessionAsrLanguage
    if (this.sessionAsrPrompt) transPatch.prompt = this.sessionAsrPrompt

    const sessionPatch: Record<string, unknown> = {
      type: 'realtime',
      audio: {
        input: {
          transcription: transPatch,
        },
      },
    }
    if (this.sessionInstructions) sessionPatch.instructions = this.sessionInstructions
    if (this.sessionTools.length > 0) {
      sessionPatch.tools = this.sessionTools
      sessionPatch.tool_choice = 'auto'
    }

    this.dc.send(JSON.stringify({ type: 'session.update', session: sessionPatch }))
    return true
  }

  /** Debounced instruction refresh (called when /ws/state reports inventory/worker/language changes). */
  refreshWebRtcInstructions(): void {
    if (this.transport !== 'openai_webrtc' || this.state !== 'connected') return
    if (this.instructionSyncTimer !== null) {
      window.clearTimeout(this.instructionSyncTimer)
    }
    const epoch = this.sessionEpoch
    this.instructionSyncTimer = window.setTimeout(() => {
      this.instructionSyncTimer = null
      void this.fetchAndSyncHarnessInstructions(epoch, true)
    }, 180)
  }

  setFullDuplex(enabled: boolean): void {
    this.fullDuplex = enabled
    if (enabled) this.pttActive = false
    this.syncMicTrackGate()
    const vadConfig = enabled
      ? { type: 'semantic_vad', eagerness: 'medium', create_response: true, interrupt_response: true }
      : null
    if (this.transport === 'openai_webrtc' && this.dc?.readyState === 'open' && !this.budgetExceeded) {
      this.dc.send(
        JSON.stringify({
          type: 'session.update',
          session: {
            type: 'realtime',
            audio: {
              input: {
                turn_detection: vadConfig,
              },
            },
          },
        }),
      )
    } else if (this.transport === 'openai_ws_relay' && this.ws?.readyState === WebSocket.OPEN && !this.budgetExceeded) {
      this.ws.send(
        JSON.stringify({
          type: 'session.update',
          session: {
            type: 'realtime',
            audio: {
              input: {
                turn_detection: vadConfig,
              },
            },
          },
        }),
      )
    }
  }

  pushToTalkStart(): void {
    if (this.fullDuplex || !this.isConnected() || this.budgetExceeded) return
    this.pttActive = true
    this.syncMicTrackGate()
    this.cb.onSpeechState?.('listening')
    if (this.transport === 'openai_webrtc' && this.dc?.readyState === 'open') {
      this.dc.send(JSON.stringify({ type: 'input_audio_buffer.clear' }))
    } else if (this.transport === 'openai_ws_relay' && this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'input_audio_buffer.clear' }))
    }
  }

  pushToTalkEnd(): void {
    if (this.fullDuplex || !this.pttActive) return
    this.pttActive = false
    this.syncMicTrackGate()
    this.cb.onSpeechState?.('thinking')
    if (this.transport === 'openai_webrtc' && this.dc?.readyState === 'open') {
      this.dc.send(JSON.stringify({ type: 'input_audio_buffer.commit' }))
      this.sendWebRtcResponseCreate({ allowTools: true })
    } else if (this.transport === 'openai_ws_relay' && this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'input_audio_buffer.commit' }))
      this.ws.send(JSON.stringify({ type: 'response.create' }))
    } else if (this.transport === 'gemini_live_ws' && this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'gemini.audio_end' }))
    }
  }

  private async startOpenAiWebRtc(stream: MediaStream, epoch: number): Promise<void> {
    const reqBody: Record<string, unknown> = {}
    if (this.settings?.realtime_model) reqBody.model_override = this.settings.realtime_model
    if (this.settings?.realtime_voice) reqBody.voice_override = this.settings.realtime_voice

    const tokenResp = await fetch('/api/realtime/client-secret', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(reqBody),
    })
    if (!tokenResp.ok) {
      const errText = await tokenResp.text()
      throw new Error(`无法签发 OpenAI Realtime 临时票据 (${tokenResp.status}): ${errText.slice(0, 140)}`)
    }
    const tokenData = (await tokenResp.json()) as {
      client_secret?: { value?: string }
      value?: string
      model?: string
    }
    const secret = tokenData.client_secret?.value ?? tokenData.value
    if (!secret) {
      throw new Error('OpenAI Realtime 票据响应缺少 client_secret')
    }
    if (epoch !== this.sessionEpoch) return

    this.webrtcBilling = new ClientRealtimeBillingTracker(tokenData.model ?? this.settings?.realtime_model ?? 'gpt-realtime')
    this.resetWebRtcTurnState()

    const pc = new RTCPeerConnection()
    this.pc = pc

    pc.ontrack = (ev) => {
      if (epoch !== this.sessionEpoch) return
      const remoteStream = ev.streams?.[0] ?? new MediaStream([ev.track])
      void this.lipSync.attachRemoteMediaStream(remoteStream)
      this.startMediaTrackRecorder(remoteStream, 'alice_out')
    }

    for (const track of stream.getAudioTracks()) {
      pc.addTrack(track, stream)
    }
    this.startMediaTrackRecorder(stream, 'user_mic')
    void this.lipSync.attachMicLevelAnalyser(stream, (rms) => this.cb.onMicLevel?.(rms))

    const dc = pc.createDataChannel('oai-events')
    this.dc = dc

    const dcOpenPromise = new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(() => reject(new Error('OpenAI WebRTC DataChannel 握手超时')), 8_000)
      dc.onopen = () => {
        window.clearTimeout(timer)
        if (epoch !== this.sessionEpoch) return
        this.setStatus('connected', 'openai_webrtc', 'OpenAI Realtime WebRTC 直连已就绪')
        this.cb.onSpeechState?.('idle')
        void this.fetchAndSyncHarnessInstructions(epoch, false).then(() => {
          if (epoch === this.sessionEpoch && !this.fullDuplex) {
            this.setFullDuplex(false)
          }
          void this.hydratePriorConversation(epoch)
        })
        // Schedule seamless 55-min session rotation before OpenAI's 60-min hard limit
        if (this.webrtcRotationTimer !== null) window.clearTimeout(this.webrtcRotationTimer)
        this.webrtcRotationTimer = window.setTimeout(() => {
          if (epoch !== this.sessionEpoch || this.budgetExceeded || !this.settings) return
          this.setStatus('reconnecting', 'openai_webrtc', '正在无感轮换 WebRTC 会话…')
          void this.start({
            sessionId: this.sessionId,
            settings: this.settings,
            micStream: this.micStream,
            initialMuted: this.muted,
          }).catch(() => {})
        }, WEBRTC_MAX_SESSION_MS)
        resolve()
      }
      dc.onerror = () => {
        window.clearTimeout(timer)
        reject(new Error('OpenAI WebRTC DataChannel 错误'))
      }
    })

    dc.onmessage = (ev) => {
      if (epoch !== this.sessionEpoch) return
      try {
        const msg = JSON.parse(String(ev.data)) as Record<string, unknown>
        void this.handleOpenAiEvent(msg, 'webrtc')
      } catch {
        /* ignore malformed event */
      }
    }

    pc.onconnectionstatechange = () => {
      if (epoch !== this.sessionEpoch) return
      if (pc.connectionState === 'failed' || pc.connectionState === 'disconnected') {
        // Runtime ICE failover to WS relay if configured as 'auto'
        if (this.settings?.realtime_transport === 'auto' && this.micStream && !this.budgetExceeded) {
          this.setStatus('reconnecting', 'openai_ws_relay', 'WebRTC 中断，正在自动切换至 WS 中继…')
          const liveStream = this.micStream
          this.cleanupTransportOnly()
          void this.startOpenAiWsRelay(liveStream, epoch).catch((err) => {
            if (epoch !== this.sessionEpoch) return
            const errMsg = err instanceof Error ? err.message : String(err)
            this.setStatus('error', 'idle', `WebRTC 降级中继失败：${errMsg}`)
            this.cb.onError?.(errMsg)
          })
          return
        }
        this.setStatus('error', 'openai_webrtc', 'WebRTC 连接中断')
        this.cb.onSpeechState?.('idle')
      }
    }

    const offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    const model = encodeURIComponent(tokenData.model ?? this.settings?.realtime_model ?? 'gpt-realtime')
    const sdpAbort = new AbortController()
    const sdpTimer = window.setTimeout(() => sdpAbort.abort(), 6_000)
    let sdpResp: Response
    try {
      sdpResp = await fetch(`https://api.openai.com/v1/realtime/calls?model=${model}`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${secret}`,
          'Content-Type': 'application/sdp',
        },
        body: offer.sdp,
        signal: sdpAbort.signal,
      })
    } catch (sdpErr) {
      window.clearTimeout(sdpTimer)
      throw new Error(`OpenAI WebRTC 直连超时或不可达，正在切换中继: ${String(sdpErr)}`)
    }
    window.clearTimeout(sdpTimer)
    if (!sdpResp.ok) {
      throw new Error(`OpenAI WebRTC SDP 握手失败 (${sdpResp.status})`)
    }
    const answerSdp = await sdpResp.text()
    if (epoch !== this.sessionEpoch) return
    await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp })
    await dcOpenPromise
  }

  private async startOpenAiWsRelay(stream: MediaStream, epoch: number): Promise<void> {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const url = `${proto}//${window.location.host}/ws/realtime-relay?session_id=${encodeURIComponent(this.sessionId)}`

    await new Promise<void>((resolve, reject) => {
      const ws = new WebSocket(url)
      this.ws = ws
      let settled = false
      let upstreamReady = false

      const finishOk = () => {
        window.clearTimeout(timeout)
        if (!settled) {
          settled = true
          this.setStatus('connected', 'openai_ws_relay', 'OpenAI Realtime WS 中继已就绪')
          this.cb.onSpeechState?.('idle')
          if (!this.fullDuplex) this.setFullDuplex(false)
          resolve()
        }
      }
      const finishErr = (msg: string) => {
        window.clearTimeout(timeout)
        if (!settled) {
          settled = true
          reject(new Error(msg))
        }
      }

      const timeout = window.setTimeout(() => finishErr('OpenAI WS Relay 上游握手超时'), 18_000)

      ws.onopen = async () => {
        if (epoch !== this.sessionEpoch) {
          ws.close()
          return
        }
        try {
          await this.setupPcmCaptureWorklet(stream, 24000, (pcmBuf) => {
            if (ws.readyState === WebSocket.OPEN && upstreamReady) {
              ws.send(
                JSON.stringify({
                  type: 'input_audio_buffer.append',
                  audio: arrayBufferToBase64(pcmBuf),
                }),
              )
            }
          })
        } catch (err) {
          finishErr(err instanceof Error ? err.message : String(err))
        }
      }

      ws.onmessage = (ev) => {
        if (epoch !== this.sessionEpoch) return
        try {
          const msg = JSON.parse(String(ev.data)) as Record<string, unknown>
          const evType = String(msg.type ?? '')
          if (evType === 'relay.connected') {
            upstreamReady = true
            finishOk()
            return
          }
          if (evType === 'relay.error' && !settled) {
            finishErr(String(msg.message ?? msg.error ?? 'OpenAI Realtime WS 中继连接失败'))
            return
          }
          void this.handleOpenAiEvent(msg, 'ws_relay')
        } catch {
          /* ignore */
        }
      }

      ws.onerror = () => finishErr('OpenAI WS Relay 连接失败')

      ws.onclose = () => {
        if (!settled) {
          finishErr('OpenAI WS Relay 连接在握手前断开')
          return
        }
        if (epoch === this.sessionEpoch && this.state === 'connected') {
          this.setStatus('disconnected', 'idle', 'OpenAI WS 中继已关闭')
          this.cb.onSpeechState?.('idle')
        }
      }
    })
  }

  private sendWebRtcResponseCreate(opts: {
    allowTools: boolean
    extraCue?: string
  }): boolean {
    if (!this.dc || this.dc.readyState !== 'open' || this.budgetExceeded) return false
    if (this.activeResponseId !== null || this.responseCreateInFlight) return false
    this.responseCreateInFlight = true
    const responseObj: Record<string, unknown> = {
      output_modalities: ['audio'],
    }
    if (!opts.allowTools) {
      responseObj.tool_choice = 'none'
    }
    if (opts.extraCue) {
      responseObj.instructions = this.sessionInstructions
        ? `${this.sessionInstructions}\n\n【工位实时播报指令】${opts.extraCue}`
        : opts.extraCue
    }
    this.dc.send(JSON.stringify({ type: 'response.create', response: responseObj }))
    return true
  }

  private maybeFlushWebRtcPostToolResponse(): void {
    if (this.transport !== 'openai_webrtc') return
    if (this.pendingToolCalls.size > 0) return
    if (this.activeResponseId !== null || this.responseCreateInFlight) return
    if (this.pendingNonSilentOutputs > 0) {
      this.pendingNonSilentOutputs = 0
      this.sendWebRtcResponseCreate({ allowTools: true })
      return
    }
    if (this.pendingProactiveCue) {
      const queued = this.pendingProactiveCue
      this.pendingProactiveCue = null
      this.triggerProactiveCue(queued)
    }
  }

  private checkWebRtcBudget(usage: Record<string, unknown> | undefined): void {
    if (!this.webrtcBilling || !this.settings) return
    const warnUsd = Number(this.settings.realtime_session_warn_usd ?? 1.0)
    const maxUsd = Number(this.settings.realtime_session_max_usd ?? 2.5)
    const summary = this.webrtcBilling.recordUsage(usage, warnUsd, maxUsd)

    if (maxUsd > 0 && summary.total_usd >= maxUsd && !this.budgetExceeded) {
      this.budgetExceeded = true
      this.budgetWarned = true
      if (this.dc?.readyState === 'open') {
        if (this.activeResponseId) {
          this.dc.send(JSON.stringify({ type: 'response.cancel' }))
        }
        this.dc.send(
          JSON.stringify({
            type: 'session.update',
            session: { type: 'realtime', audio: { input: { turn_detection: null } } },
          }),
        )
      }
      this.cb.onBilling?.(summary)
      this.cb.onBudgetExceeded?.(
        `Realtime 语音会话已达预算上限 ($${summary.total_usd.toFixed(4)} / $${maxUsd.toFixed(2)})，已自动暂停云端计费；可在设置中调高预算或切至本地语音。`,
      )
      return
    }
    if (warnUsd > 0 && summary.total_usd >= warnUsd && !this.budgetWarned) {
      this.budgetWarned = true
      this.cb.onBilling?.(summary, `Realtime 语音已消费 $${summary.total_usd.toFixed(3)}，接近预警线 $${warnUsd.toFixed(2)}`)
      return
    }
    this.cb.onBilling?.(summary)
  }

  private async inspectWebRtcLanguageDrift(assistantText: string): Promise<void> {
    if (!assistantText.trim() || this.settings?.language === 'auto') return
    try {
      const r = await fetch('/api/harness/turn/inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: this.sessionId,
          text: assistantText,
          target: 'openai_realtime',
          user_text: this.lastUserTranscript || undefined,
        }),
      })
      if (!r.ok) return
      const res = (await r.json()) as {
        drifted?: boolean
        directive?: { kind?: string; instructions?: string; tools?: unknown[]; retry_cue?: string }
      }
      if (res.drifted && res.directive?.instructions) {
        this.applyHarnessSessionUpdate({
          instructions: res.directive.instructions,
          tools: res.directive.tools,
        })
      }
    } catch {
      /* non-fatal */
    }
  }

  private async handleOpenAiEvent(msg: Record<string, unknown>, via: 'webrtc' | 'ws_relay'): Promise<void> {
    const type = String(msg.type ?? '')

    if (type === 'relay.connected') {
      this.setStatus('connected', 'openai_ws_relay', 'OpenAI Realtime WS 中继在线')
      return
    }
    if (type === 'relay.error') {
      this.cb.onError?.(String(msg.message ?? msg.error ?? 'Realtime 中继错误'))
      return
    }
    if (type === 'relay.estop_fastpath') {
      this.lipSync.stopPlayback()
      this.cb.onEstopTriggered?.(String(msg.transcript ?? 'voice_estop'))
      return
    }
    if (type === 'relay.billing' && msg.billing && typeof msg.billing === 'object') {
      this.cb.onBilling?.(msg.billing as RealtimeBillingSummary)
      return
    }
    if (type === 'relay.budget_warning') {
      if (msg.billing && typeof msg.billing === 'object') {
        this.cb.onBilling?.(msg.billing as RealtimeBillingSummary, String(msg.message ?? 'Realtime 预算预警'))
      }
      return
    }
    if (type === 'relay.budget_exceeded') {
      this.budgetExceeded = true
      this.cb.onBudgetExceeded?.(String(msg.message ?? 'Realtime 会话已达预算上限'))
      return
    }
    if (type === 'expression' || type === 'avatar.expression' || type === 'alice.expression') {
      this.cb.onExpression?.(mapBackendEmotion(msg.emotion), mapBackendGesture(msg.gesture))
      return
    }
    if (type === 'error' && via === 'webrtc') {
      const errObj = msg.error as { message?: string; code?: string } | undefined
      const errMsg = String(errObj?.message ?? 'OpenAI Realtime 错误')
      this.responseCreateInFlight = false
      this.reportRunEvent({
        category: 'voice',
        event_type: 'realtime_error',
        provider: 'openai_webrtc',
        summary: errMsg.slice(0, 200),
        payload: { code: errObj?.code ?? null, message: errMsg },
      })
      if (!/already has an active response/i.test(errMsg)) {
        this.cb.onError?.(errMsg)
      }
      return
    }

    if (type === 'session.updated' && via === 'webrtc') {
      this.reportRunEvent({
        category: 'voice',
        event_type: 'session_updated',
        provider: 'openai_webrtc',
        summary: 'WebRTC session.updated confirmed',
        payload: { tool_count: this.sessionTools.length, asr_language: this.sessionAsrLanguage },
      })
      return
    }

    if (type === 'response.created' && via === 'webrtc') {
      const resp = msg.response as { id?: string } | undefined
      this.activeResponseId = resp?.id ?? `resp_${Date.now()}`
      this.responseCreateInFlight = false
      this.turnHadBridgeToolCall = false
      this.reportRunEvent({
        category: 'voice',
        event_type: 'response_created',
        provider: 'openai_webrtc',
        summary: `WebRTC response.created (${this.activeResponseId})`,
        payload: { response_id: this.activeResponseId },
      })
      return
    }

    if (type === 'response.output_item.added' && via === 'webrtc') {
      const item = msg.item as { type?: string; call_id?: string; name?: string } | undefined
      if (item?.type === 'function_call' && item.call_id) {
        this.pendingToolCalls.add(item.call_id)
        if (item.name && !SILENT_TOOLS.has(item.name)) {
          this.turnHadBridgeToolCall = true
          this.cb.onToolActivity?.(item.name, 'running')
          this.cb.onSpeechState?.('thinking')
        }
      }
      return
    }

    if (type === 'input_audio_buffer.speech_started' || type === 'relay.interrupted') {
      this.lipSync.stopPlayback()
      this.currentAssistantText = ''
      this.cb.onUserSpeechActive?.(true)
      this.cb.onSpeechState?.('listening')
      if (via === 'webrtc') {
        this.reportRunEvent({
          category: 'voice',
          event_type: 'speech_started',
          provider: 'openai_webrtc',
          summary: 'VAD speech_started',
        })
      }
      return
    }

    if (type === 'input_audio_buffer.speech_stopped') {
      this.cb.onUserSpeechActive?.(false)
      if (via === 'webrtc') {
        this.reportRunEvent({
          category: 'voice',
          event_type: 'speech_stopped',
          provider: 'openai_webrtc',
          summary: 'VAD speech_stopped',
        })
      }
      return
    }

    if (type === 'conversation.item.input_audio_transcription.failed') {
      this.cb.onUserSpeechActive?.(false)
      if (via === 'webrtc') {
        this.reportRunEvent({
          category: 'voice',
          event_type: 'asr_transcription_failed',
          provider: 'openai_webrtc',
          summary: 'WebRTC input audio transcription failed (cancelling phantom reply if active)',
          payload: { error: msg.error ?? null, item_id: msg.item_id ?? null },
        })
        if (this.activeResponseId && this.dc?.readyState === 'open') {
          this.dc.send(JSON.stringify({ type: 'response.cancel' }))
        }
      }
      return
    }

    if (type === 'conversation.item.input_audio_transcription.completed') {
      this.cb.onUserSpeechActive?.(false)
      const text = String(msg.transcript ?? '').trim()
      if (!text || isAsrSilenceHallucination(text)) {
        if (via === 'webrtc') {
          this.reportRunEvent({
            category: 'voice',
            event_type: 'asr_filtered_hallucination',
            provider: 'openai_webrtc',
            role: 'user',
            text,
            summary: `Filtered ASR phantom transcript: ${text.slice(0, 80)}`,
          })
          // Prevent dropped phantom noise from causing an ungrounded assistant response
          if (this.activeResponseId && this.dc?.readyState === 'open') {
            this.dc.send(JSON.stringify({ type: 'response.cancel' }))
          }
        }
        return
      }
      this.lastUserTranscript = text
      this.cb.onUserTranscript?.(text, true)
      if (via === 'webrtc') {
        void fetch(`/api/conversation/${encodeURIComponent(this.sessionId)}/events`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ role: 'user', source: 'openai_webrtc', text }),
        }).catch(() => {})
        this.reportRunEvent({
          category: 'voice',
          event_type: 'user_transcript',
          provider: 'openai_webrtc',
          role: 'user',
          text,
        })
      }
      if (isVoiceEstopIntent(text)) {
        this.triggerEstopFastPath(text)
      }
      return
    }

    if (type === 'response.audio.delta' || type === 'response.output_audio.delta') {
      const delta = String(msg.delta ?? '')
      if (delta && via === 'ws_relay') {
        this.cb.onSpeechState?.('speaking')
        void this.lipSync.enqueuePcm16Base64(delta, 24000)
      }
      return
    }

    if (
      type === 'response.audio_transcript.delta' ||
      type === 'response.output_audio_transcript.delta' ||
      type === 'response.text.delta' ||
      type === 'response.output_text.delta'
    ) {
      const delta = String(msg.delta ?? '')
      if (delta) {
        this.cb.onSpeechState?.('speaking')
        this.currentAssistantText += delta
        const parsed = extractInlineExpressionTags(this.currentAssistantText)
        if (parsed.emotion || parsed.gesture) {
          this.cb.onExpression?.(parsed.emotion ?? 'warm_smile', parsed.gesture ?? 'none')
        }
        this.cb.onAssistantTextDelta?.(delta, parsed.cleanText)
      }
      return
    }

    if (
      type === 'response.audio_transcript.done' ||
      type === 'response.output_audio_transcript.done' ||
      type === 'response.text.done' ||
      type === 'response.output_text.done'
    ) {
      const raw = String(msg.transcript ?? msg.text ?? this.currentAssistantText)
      const parsed = extractInlineExpressionTags(raw)
      if (parsed.cleanText) {
        if (parsed.emotion || parsed.gesture) {
          this.cb.onExpression?.(parsed.emotion ?? 'warm_smile', parsed.gesture ?? 'none')
        } else {
          this.emitTextExpression(parsed.cleanText)
        }
        if (via === 'webrtc') {
          void fetch(`/api/conversation/${encodeURIComponent(this.sessionId)}/events`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ role: 'assistant', source: 'openai_webrtc', text: parsed.cleanText }),
          }).catch(() => {})
          this.reportRunEvent({
            category: 'voice',
            event_type: 'assistant_transcript',
            provider: 'openai_webrtc',
            role: 'assistant',
            text: parsed.cleanText,
          })
          // Client-side anti-hallucination guard when WebRTC voice front-end makes ungrounded vision/sort claims
          if (!this.turnHadBridgeToolCall && !this.narratingVerifiedCompletion) {
            const matched = detectClientVoiceHallucination(parsed.cleanText)
            if (matched) {
              this.reportRunEvent({
                category: 'guard',
                event_type: 'hallucination_guard',
                provider: 'openai_webrtc',
                summary: `Voice front-end hallucination detected (${matched})`,
                payload: { matched, text: parsed.cleanText },
              })
              this.cb.onHallucinationGuard?.(matched, parsed.cleanText)
            }
          }
          void this.inspectWebRtcLanguageDrift(parsed.cleanText)
        }
        this.cb.onAssistantTextDone?.(parsed.cleanText)
      }
      this.currentAssistantText = ''
      return
    }

    if (type === 'response.done') {
      if (via === 'webrtc') {
        const resp = msg.response as { usage?: Record<string, unknown>; status?: string; id?: string } | undefined
        if (resp?.usage) {
          this.checkWebRtcBudget(resp.usage)
        }
        this.reportRunEvent({
          category: 'voice',
          event_type: 'response_done',
          provider: 'openai_webrtc',
          summary: `WebRTC response.done (${resp?.status ?? 'ok'})`,
          payload: { response_id: resp?.id ?? this.activeResponseId, status: resp?.status ?? null },
        })
        this.activeResponseId = null
        this.responseCreateInFlight = false
        this.turnHadBridgeToolCall = false
        this.narratingVerifiedCompletion = false
        this.maybeFlushWebRtcPostToolResponse()
      }
      if (!this.lipSync.hasActiveScheduledPlayback() && this.pendingToolCalls.size === 0) {
        this.cb.onSpeechState?.('idle')
      }
      return
    }

    // WebRTC direct tool-call execution via unified backend ToolExecutor
    if (via === 'webrtc' && type === 'response.function_call_arguments.done') {
      const callId = String(msg.call_id ?? '')
      const name = String(msg.name ?? '')
      const rawArgs = String(msg.arguments ?? '{}')
      let args: Record<string, unknown> = {}
      try {
        args = JSON.parse(rawArgs) as Record<string, unknown>
      } catch {
        args = {}
      }

      if (callId) this.pendingToolCalls.add(callId)

      // 0 ms silent stage expression tool: never triggers a redundant follow-up response.create!
      if (SILENT_TOOLS.has(name)) {
        this.cb.onExpression?.(mapBackendEmotion(args.emotion), mapBackendGesture(args.gesture))
        if (this.dc && this.dc.readyState === 'open' && callId) {
          this.dc.send(
            JSON.stringify({
              type: 'conversation.item.create',
              item: {
                type: 'function_call_output',
                call_id: callId,
                output: JSON.stringify({ ok: true, silent: true }),
              },
            }),
          )
        }
        if (callId) this.pendingToolCalls.delete(callId)
        this.maybeFlushWebRtcPostToolResponse()
        return
      }

      if (name === 'trigger_estop') {
        this.triggerEstopFastPath('webrtc_tool_estop')
      }
      this.cb.onToolActivity?.(name, 'running')

      try {
        const res = await fetch('/api/tools/execute', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            session_id: this.sessionId,
            call_id: callId,
            name,
            arguments: args,
            source: 'openai_webrtc',
            allowed_scope: 'voice_front',
          }),
        })
        const wrapper = (await res.json()) as { ok?: boolean; name?: string; result?: Record<string, unknown> }
        const toolResult: Record<string, unknown> =
          wrapper && typeof wrapper === 'object' && wrapper.result && typeof wrapper.result === 'object'
            ? wrapper.result
            : (wrapper as Record<string, unknown>)

        const toolOk = toolResult.ok !== false
        this.cb.onToolActivity?.(
          name,
          toolOk ? 'done' : 'error',
          String(toolResult.message ?? toolResult.reason ?? toolResult.error ?? ''),
        )
        if (name === 'dispatch_station_task' && toolOk) {
          this.cb.onExpression?.('focused_serving', 'dispatch')
        } else if (name === 'get_station_status' && toolOk) {
          this.cb.onExpression?.('curious', 'point_monitors')
        } else if (!toolOk) {
          this.cb.onExpression?.('apologetic', 'shrug')
        }

        if (this.dc && this.dc.readyState === 'open' && callId) {
          this.dc.send(
            JSON.stringify({
              type: 'conversation.item.create',
              item: {
                type: 'function_call_output',
                call_id: callId,
                output: JSON.stringify(toolResult),
              },
            }),
          )
          this.pendingNonSilentOutputs += 1
        }
      } catch (err) {
        this.cb.onToolActivity?.(name, 'error', String(err))
        this.cb.onError?.(`工具执行失败 (${name}): ${String(err)}`)
        if (this.dc && this.dc.readyState === 'open' && callId) {
          this.dc.send(
            JSON.stringify({
              type: 'conversation.item.create',
              item: {
                type: 'function_call_output',
                call_id: callId,
                output: JSON.stringify({ ok: false, error: String(err) }),
              },
            }),
          )
          this.pendingNonSilentOutputs += 1
        }
      } finally {
        if (callId) this.pendingToolCalls.delete(callId)
        this.maybeFlushWebRtcPostToolResponse()
      }
    }
  }

  private async startGeminiLiveWs(stream: MediaStream, epoch: number): Promise<void> {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const url = `${proto}//${window.location.host}/ws/gemini-live-relay?session_id=${encodeURIComponent(this.sessionId)}`

    await new Promise<void>((resolve, reject) => {
      const ws = new WebSocket(url)
      this.ws = ws
      let settled = false
      let geminiReady = false

      const finishOk = () => {
        window.clearTimeout(timeout)
        if (!settled) {
          settled = true
          this.setStatus('connected', 'gemini_live_ws', 'Gemini 3.8 Live 双工语音已就绪')
          this.cb.onSpeechState?.('idle')
          resolve()
        }
      }
      const finishErr = (msg: string) => {
        window.clearTimeout(timeout)
        if (!settled) {
          settled = true
          reject(new Error(msg))
        }
      }

      const timeout = window.setTimeout(() => finishErr('Gemini 3.8 Live 握手超时'), 18_000)

      ws.onopen = async () => {
        if (epoch !== this.sessionEpoch) {
          ws.close()
          return
        }
        try {
          await this.setupPcmCaptureWorklet(stream, 16000, (pcmBuf) => {
            if (ws.readyState === WebSocket.OPEN && geminiReady) {
              ws.send(
                JSON.stringify({
                  type: 'gemini.audio',
                  audio: arrayBufferToBase64(pcmBuf),
                  mime_type: 'audio/pcm;rate=16000',
                }),
              )
            }
          })
        } catch (err) {
          finishErr(err instanceof Error ? err.message : String(err))
        }
      }

      ws.onmessage = (ev) => {
        if (epoch !== this.sessionEpoch) return
        try {
          const msg = JSON.parse(String(ev.data)) as Record<string, unknown>
          const type = String(msg.type ?? '')
          if (type === 'gemini.ready') {
            geminiReady = true
            finishOk()
          } else if (type === 'gemini.audio') {
            const delta = String(msg.delta ?? '')
            if (delta) {
              this.cb.onSpeechState?.('speaking')
              void this.lipSync.enqueuePcm16Base64(delta, 24000)
            }
          } else if (type === 'gemini.input_transcript') {
            const text = String(msg.text ?? '').trim()
            if (text && !isAsrSilenceHallucination(text)) {
              this.cb.onUserTranscript?.(text, Boolean(msg.final ?? true))
              if (isVoiceEstopIntent(text)) this.triggerEstopFastPath(text)
            }
          } else if (type === 'gemini.output_transcript') {
            const delta = String(msg.delta ?? '')
            const full = String(msg.text ?? '')
            this.cb.onSpeechState?.('speaking')
            this.currentAssistantText = full || this.currentAssistantText + delta
            this.cb.onAssistantTextDelta?.(delta, this.currentAssistantText)
          } else if (type === 'gemini.turn_complete') {
            const finalText = this.currentAssistantText.trim()
            if (finalText) {
              this.emitTextExpression(finalText)
              this.cb.onAssistantTextDone?.(finalText)
            }
            this.currentAssistantText = ''
            if (!this.lipSync.hasActiveScheduledPlayback()) {
              this.cb.onSpeechState?.('idle')
            }
          } else if (type === 'gemini.interrupted') {
            this.lipSync.stopPlayback()
            this.currentAssistantText = ''
            this.cb.onSpeechState?.('listening')
          } else if (type === 'relay.tool_result') {
            const tname = String(msg.name ?? '')
            const tres = (msg.result as Record<string, unknown> | undefined) ?? {}
            if (tname && !SILENT_TOOLS.has(tname)) {
              this.cb.onToolActivity?.(tname, tres.ok !== false ? 'done' : 'error', String(tres.message ?? tres.reason ?? ''))
            }
          } else if (type === 'relay.estop_fastpath') {
            this.lipSync.stopPlayback()
            this.cb.onEstopTriggered?.(String(msg.transcript ?? 'gemini_estop'))
          } else if (type === 'expression' || type === 'avatar.expression' || type === 'alice.expression') {
            this.cb.onExpression?.(mapBackendEmotion(msg.emotion), mapBackendGesture(msg.gesture))
          } else if (type === 'relay.billing' && msg.billing) {
            this.cb.onBilling?.(msg.billing as RealtimeBillingSummary)
          } else if (type === 'relay.budget_exceeded') {
            this.budgetExceeded = true
            this.cb.onBudgetExceeded?.(String(msg.message ?? 'Gemini Live 已达预算上限'))
          } else if (type === 'gemini.error') {
            const errMsg = String(msg.message ?? msg.error ?? 'Gemini Live 错误')
            if (!settled) finishErr(errMsg)
            else this.cb.onError?.(errMsg)
          }
        } catch {
          /* ignore */
        }
      }

      ws.onerror = () => finishErr('Gemini 3.8 Live WS 连接失败')

      ws.onclose = () => {
        if (!settled) {
          finishErr('Gemini 3.8 Live WS 在握手前关闭')
          return
        }
        if (epoch === this.sessionEpoch && this.state === 'connected') {
          this.setStatus('disconnected', 'idle', 'Gemini 3.8 Live 连接已关闭')
          this.cb.onSpeechState?.('idle')
        }
      }
    })
  }

  private async startLocalVoiceWs(stream: MediaStream, epoch: number): Promise<void> {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const url = `${proto}//${window.location.host}/ws/voice?session_id=${encodeURIComponent(this.sessionId)}`

    await new Promise<void>((resolve, reject) => {
      const ws = new WebSocket(url)
      this.ws = ws
      let settled = false

      const timeout = window.setTimeout(() => {
        if (!settled) {
          settled = true
          reject(new Error('本地语音 /ws/voice 连接超时'))
        }
      }, 12_000)

      ws.onopen = async () => {
        if (epoch !== this.sessionEpoch) {
          ws.close()
          return
        }
        try {
          this.unsubPlaybackState = this.lipSync.onPlaybackStateChange((active) => {
            if (ws.readyState === WebSocket.OPEN) {
              ws.send(JSON.stringify({ type: 'playback_state', active }))
            }
            if (!active) {
              this.cb.onSpeechState?.('idle')
            }
          })
          await this.setupPcmCaptureWorklet(stream, 16000, (pcmBuf) => {
            if (ws.readyState === WebSocket.OPEN) {
              ws.send(pcmBuf)
            }
          })
          window.clearTimeout(timeout)
          if (!settled) {
            settled = true
            this.setStatus('connected', 'local_ws', '本地 CPU 语音（SenseVoice + Kokoro）已就绪')
            this.cb.onSpeechState?.('idle')
            resolve()
          }
        } catch (err) {
          window.clearTimeout(timeout)
          if (!settled) {
            settled = true
            reject(err)
          }
        }
      }

      ws.onmessage = (ev) => {
        if (epoch !== this.sessionEpoch) return
        try {
          const msg = JSON.parse(String(ev.data)) as Record<string, unknown>
          const type = String(msg.type ?? '')
          if (type === 'voice.transcript') {
            const text = String(msg.text ?? '').trim()
            if (text && !isAsrSilenceHallucination(text)) {
              this.cb.onUserTranscript?.(text, true)
              this.cb.onSpeechState?.('thinking')
            }
          } else if (type === 'voice.interrupted') {
            this.lipSync.stopPlayback()
            this.currentAssistantText = ''
            this.cb.onSpeechState?.('listening')
          } else if (type === 'voice.text_delta') {
            const delta = String(msg.delta ?? '')
            if (delta) {
              this.currentAssistantText += delta
              const parsed = extractInlineExpressionTags(this.currentAssistantText)
              this.cb.onAssistantTextDelta?.(delta, parsed.cleanText)
            }
          } else if (type === 'voice.audio') {
            const wavB64 = String(msg.audio_wav_b64 ?? msg.audio_wav_base64 ?? msg.wav_base64 ?? '')
            if (wavB64) {
              this.cb.onSpeechState?.('speaking')
              this.wavQueue = this.wavQueue.then(async () => {
                if (epoch !== this.sessionEpoch) return
                await this.lipSync.playWavBase64(wavB64, { stopExisting: false })
              })
            }
          } else if (type === 'voice.reply') {
            const raw = String(msg.text ?? this.currentAssistantText)
            const parsed = extractInlineExpressionTags(raw)
            if (parsed.cleanText) {
              if (parsed.emotion || parsed.gesture) {
                this.cb.onExpression?.(parsed.emotion ?? 'warm_smile', parsed.gesture ?? 'none')
              } else {
                this.emitTextExpression(parsed.cleanText)
              }
              this.cb.onAssistantTextDone?.(parsed.cleanText)
            }
            this.currentAssistantText = ''
          } else if (type === 'voice.telemetry') {
            this.cb.onTelemetry?.(msg as unknown as VoiceLatencyTelemetry)
          } else if (type === 'voice.turn_done') {
            if (!this.lipSync.hasActiveScheduledPlayback()) {
              this.cb.onSpeechState?.('idle')
            }
          } else if (type === 'voice.error') {
            this.cb.onError?.(String(msg.error ?? msg.message ?? '本地语音服务错误'))
          } else if (type === 'alice.expression' || type === 'expression' || type === 'avatar.expression') {
            this.cb.onExpression?.(mapBackendEmotion(msg.emotion), mapBackendGesture(msg.gesture))
          }
        } catch {
          /* ignore */
        }
      }

      ws.onerror = () => {
        window.clearTimeout(timeout)
        if (!settled) {
          settled = true
          reject(new Error('本地语音 /ws/voice 连接失败'))
        }
      }

      ws.onclose = () => {
        window.clearTimeout(timeout)
        if (epoch === this.sessionEpoch && this.state === 'connected') {
          this.setStatus('disconnected', 'idle', '本地语音连接已关闭')
          this.cb.onSpeechState?.('idle')
        }
      }
    })
  }

  setMicMuted(muted: boolean): void {
    this.muted = muted
    this.syncMicTrackGate()
  }

  interrupt(): void {
    this.lipSync.stopPlayback()
    this.currentAssistantText = ''
    this.pendingProactiveCue = null
    if (this.transport === 'openai_webrtc' && this.dc?.readyState === 'open') {
      if (this.activeResponseId) {
        this.dc.send(JSON.stringify({ type: 'response.cancel' }))
      }
      this.activeResponseId = null
      this.responseCreateInFlight = false
    } else if (this.transport === 'openai_ws_relay' && this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'response.cancel' }))
    } else if (this.transport === 'local_ws' && this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'barge_in' }))
    }
    this.cb.onSpeechState?.('idle')
  }

  sendText(text: string): boolean {
    const clean = text.trim()
    if (!clean || !this.isConnected() || this.budgetExceeded) return false
    if (isVoiceEstopIntent(clean)) {
      this.triggerEstopFastPath(clean)
      return true
    }
    if (this.transport === 'openai_webrtc' && this.dc?.readyState === 'open') {
      this.lastUserTranscript = clean
      void fetch(`/api/conversation/${encodeURIComponent(this.sessionId)}/events`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ role: 'user', source: 'openai_webrtc_text', text: clean }),
      }).catch(() => {})
      this.reportRunEvent({
        category: 'voice',
        event_type: 'user_send_text',
        provider: 'openai_webrtc',
        role: 'user',
        text: clean,
      })
      this.dc.send(
        JSON.stringify({
          type: 'conversation.item.create',
          item: {
            type: 'message',
            role: 'user',
            content: [{ type: 'input_text', text: clean }],
          },
        }),
      )
      this.sendWebRtcResponseCreate({ allowTools: true })
      this.cb.onSpeechState?.('thinking')
      return true
    }
    if (this.transport === 'openai_ws_relay' && this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(
        JSON.stringify({
          type: 'conversation.item.create',
          item: {
            type: 'message',
            role: 'user',
            content: [{ type: 'input_text', text: clean }],
          },
        }),
      )
      this.ws.send(JSON.stringify({ type: 'response.create' }))
      this.cb.onSpeechState?.('thinking')
      return true
    }
    if (this.transport === 'gemini_live_ws' && this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'gemini.text', text: clean }))
      this.cb.onSpeechState?.('thinking')
      return true
    }
    if (this.transport === 'local_ws' && this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'text', text: clean }))
      this.cb.onSpeechState?.('thinking')
      return true
    }
    return false
  }

  /**
   * Narrate a backend-verified VLM ReAct completion reply strictly verbatim-grounded (`tool_choice: 'none'`).
   * Marks `narratingVerifiedCompletion` so the hallucination guard distinguishes legitimate VLM facts from voice fabrication.
   */
  narrateVerifiedCompletion(reply: string, ok: boolean, isEn: boolean): boolean {
    const cleanReply = reply.trim()
    if (!cleanReply || !this.isConnected() || this.budgetExceeded) return false
    this.narratingVerifiedCompletion = true
    const factualEventText = `[VERIFIED_VLM_AGENT_RESULT status=${ok ? 'ok' : 'error'}] ${cleanReply}`
    const prompt = isEn
      ? `The backend VLM station agent just completed its real tool run with the verified result above. Speak this exact factual conclusion warmly and concisely in 1-2 English sentences. Do NOT add unverified claims and do NOT call tools.`
      : `后台 VLM 编排大脑刚完成了真实的视觉/机械臂任务，上方是经工具核验的唯一真实结论。请仅基于该结论用 1-2 句自然口语中文向操作员汇报（严禁自行添油加醋或调用工具）。`
    return this.triggerProactiveCue({
      trigger: 'robot_milestone',
      factualEventText,
      prompt,
      emotion: ok ? 'celebrating' : 'apologetic',
      gesture: ok ? 'celebrate' : 'shrug',
    })
  }

  /**
   * Trigger a proactive spoken announcement or backend-verified VLM completion readout.
   * CRITICAL SAFETY INVARIANT: ALWAYS enforces `tool_choice: 'none'` and logs every cue to RunRecorder.
   */
  triggerProactiveCue(cue: VoiceProactiveCueInput): boolean {
    if (!this.isConnected() || this.budgetExceeded) return false
    const isVerifiedResult = cue.trigger === 'robot_milestone' && Boolean(cue.factualEventText?.startsWith('[VERIFIED_VLM_AGENT_RESULT'))
    if (isVerifiedResult) {
      this.narratingVerifiedCompletion = true
    }
    this.reportRunEvent({
      category: 'voice',
      event_type: 'proactive_cue',
      provider: this.transport,
      role: 'system',
      text: cue.prompt.slice(0, 240),
      summary: `Proactive cue (${cue.trigger})`,
      payload: { trigger: cue.trigger, has_factual_event: Boolean(cue.factualEventText) },
    })
    if (this.transport === 'openai_webrtc' && this.dc?.readyState === 'open') {
      if (this.activeResponseId !== null || this.responseCreateInFlight || this.pendingToolCalls.size > 0) {
        if (cue.trigger === 'robot_milestone') {
          this.pendingProactiveCue = cue
          return true
        }
        return false
      }
      if (cue.factualEventText) {
        this.dc.send(
          JSON.stringify({
            type: 'conversation.item.create',
            item: {
              type: 'message',
              role: 'user',
              content: [{ type: 'input_text', text: cue.factualEventText }],
            },
          }),
        )
      }
      return this.sendWebRtcResponseCreate({
        allowTools: false,
        extraCue: cue.prompt,
      })
    }
    if (this.transport === 'openai_ws_relay' && this.ws?.readyState === WebSocket.OPEN) {
      if (cue.factualEventText) {
        this.ws.send(
          JSON.stringify({
            type: 'conversation.item.create',
            item: {
              type: 'message',
              role: 'user',
              content: [{ type: 'input_text', text: cue.factualEventText }],
            },
          }),
        )
      }
      this.ws.send(
        JSON.stringify({
          type: cue.trigger === 'greeting' ? 'relay.greet' : 'relay.proactive_cue',
          trigger: cue.trigger,
          prompt: cue.prompt,
          emotion: cue.emotion,
          gesture: cue.gesture,
        }),
      )
      return true
    }
    if (this.transport === 'gemini_live_ws' && this.ws?.readyState === WebSocket.OPEN) {
      const combined = cue.factualEventText ? `${cue.factualEventText}\n${cue.prompt}` : cue.prompt
      this.ws.send(
        JSON.stringify({
          type: cue.trigger === 'greeting' ? 'gemini.greet' : 'gemini.proactive',
          prompt: combined,
        }),
      )
      return true
    }
    return false
  }

  private cleanupTransportOnly(): void {
    this.flushMediaTrackRecorders()
    if (this.webrtcRotationTimer !== null) {
      window.clearTimeout(this.webrtcRotationTimer)
      this.webrtcRotationTimer = null
    }
    if (this.instructionSyncTimer !== null) {
      window.clearTimeout(this.instructionSyncTimer)
      this.instructionSyncTimer = null
    }
    this.resetWebRtcTurnState()
    this.unsubPlaybackState?.()
    this.unsubPlaybackState = null
    this.teardownPcmCaptureWorklet()
    if (this.dc) {
      this.dc.onopen = null
      this.dc.onmessage = null
      try {
        this.dc.close()
      } catch {
        /* ignore */
      }
      this.dc = null
    }
    if (this.pc) {
      this.pc.ontrack = null
      this.pc.onconnectionstatechange = null
      try {
        this.pc.close()
      } catch {
        /* ignore */
      }
      this.pc = null
    }
    if (this.ws) {
      this.ws.onopen = null
      this.ws.onmessage = null
      this.ws.onerror = null
      this.ws.onclose = null
      try {
        this.ws.close()
      } catch {
        /* ignore */
      }
      this.ws = null
    }
    this.lipSync.stopAllPlayback()
  }

  stop(): void {
    this.sessionEpoch += 1
    this.cleanupTransportOnly()
    if (this.ownsMicStream && this.micStream) {
      for (const t of this.micStream.getTracks()) {
        try {
          t.stop()
        } catch {
          /* ignore */
        }
      }
    }
    this.micStream = null
    this.ownsMicStream = false
    this.currentAssistantText = ''
    this.pttActive = false
    this.setStatus('disconnected', 'idle')
    this.cb.onSpeechState?.('idle')
  }
}
