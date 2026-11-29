export const GATE_DOOR_OPEN_SFX_URL = '/audio/gate_blast_door_open.wav'
export const GATE_WELCOME_PA_URL = '/audio/gate_welcome_pa.wav'
export const GATE_CHECKPOINT_PA_INTRO_URL = '/audio/gate_checkpoint_pa_intro.wav'
export const GATE_CHECKPOINT_PA_FAIL_URL = '/audio/gate_checkpoint_pa_fail.wav'

const bufferCache = new Map<string, AudioBuffer>()
const rawCache = new Map<string, ArrayBuffer>()
let activeCheckpointSrc: AudioBufferSourceNode | null = null
let activeCheckpointHtmlAudio: HTMLAudioElement | null = null

export function getGateCheckpointPaUrl(kind: 'intro' | 'fail'): string {
  return kind === 'fail' ? GATE_CHECKPOINT_PA_FAIL_URL : GATE_CHECKPOINT_PA_INTRO_URL
}

export function stopGateCheckpointPa(): void {
  if (activeCheckpointSrc) {
    try {
      activeCheckpointSrc.stop()
      activeCheckpointSrc.disconnect()
    } catch {
      /* ignore */
    }
    activeCheckpointSrc = null
  }
  if (activeCheckpointHtmlAudio) {
    try {
      activeCheckpointHtmlAudio.pause()
      activeCheckpointHtmlAudio.currentTime = 0
    } catch {
      /* ignore */
    }
    activeCheckpointHtmlAudio = null
  }
}

export async function fetchGateAudioArrayBuffer(url: string): Promise<ArrayBuffer | null> {
  const cached = rawCache.get(url)
  if (cached) return cached.slice(0)
  try {
    const resp = await fetch(url, { cache: 'force-cache' })
    if (!resp.ok) return null
    const raw = await resp.arrayBuffer()
    rawCache.set(url, raw)
    return raw.slice(0)
  } catch {
    return null
  }
}

/**
 * Play the fixed electronic female facility PA announcement at the exterior Cyber Gate
 * (independent of Alice's voice tier / user interaction_mode, never drives Alice's mouth).
 * Returns `true` if playback started immediately, or `false` if browser autoplay policy blocked it.
 */
export async function playGateCheckpointPa(
  ctx: AudioContext | null,
  kind: 'intro' | 'fail',
  gainValue = 0.88,
): Promise<boolean> {
  stopGateCheckpointPa()
  const url = getGateCheckpointPaUrl(kind)

  if (ctx && ctx.state !== 'closed') {
    try {
      if (ctx.state === 'suspended') {
        await ctx.resume()
      }
      if (ctx.state === 'running') {
        const buf = await loadAudioBuffer(ctx, url)
        if (buf) {
          const src = ctx.createBufferSource()
          src.buffer = buf
          const gain = ctx.createGain()
          gain.gain.value = gainValue
          src.connect(gain)
          gain.connect(ctx.destination)
          activeCheckpointSrc = src
          src.onended = () => {
            if (activeCheckpointSrc === src) activeCheckpointSrc = null
          }
          src.start(ctx.currentTime + 0.015)
          return true
        }
      }
    } catch {
      /* try HTMLAudio fallback */
    }
  }

  if (typeof Audio !== 'undefined') {
    try {
      const el = new Audio(url)
      el.volume = Math.min(1, gainValue)
      activeCheckpointHtmlAudio = el
      el.onended = () => {
        if (activeCheckpointHtmlAudio === el) activeCheckpointHtmlAudio = null
      }
      await el.play()
      return true
    } catch {
      activeCheckpointHtmlAudio = null
      return false
    }
  }
  return false
}

export function playGateDeniedTone(ctx: AudioContext | null): void {
  if (!ctx || ctx.state === 'closed') return
  try {
    if (ctx.state === 'suspended') void ctx.resume().catch(() => {})
    const now = ctx.currentTime + 0.015
    for (const [offset, freq, dur] of [
      [0.0, 440, 0.14],
      [0.15, 311, 0.24],
    ] as const) {
      const osc = ctx.createOscillator()
      const g = ctx.createGain()
      osc.type = 'triangle'
      osc.frequency.setValueAtTime(freq, now + offset)
      g.gain.setValueAtTime(0.001, now + offset)
      g.gain.linearRampToValueAtTime(0.2, now + offset + 0.01)
      g.gain.exponentialRampToValueAtTime(0.001, now + offset + dur)
      osc.connect(g)
      g.connect(ctx.destination)
      osc.start(now + offset)
      osc.stop(now + offset + dur + 0.02)
    }
  } catch {
    /* ignore */
  }
}

async function loadAudioBuffer(ctx: AudioContext, url: string): Promise<AudioBuffer | null> {
  const cached = bufferCache.get(url)
  if (cached) return cached
  try {
    const raw = await fetchGateAudioArrayBuffer(url)
    if (!raw) return null
    const decoded = await ctx.decodeAudioData(raw)
    bufferCache.set(url, decoded)
    return decoded
  } catch {
    return null
  }
}

function playBufferAt(
  ctx: AudioContext,
  buf: AudioBuffer,
  delaySec: number,
  gainValue: number,
): void {
  const src = ctx.createBufferSource()
  src.buffer = buf
  const gain = ctx.createGain()
  gain.gain.value = gainValue
  src.connect(gain)
  gain.connect(ctx.destination)
  src.start(ctx.currentTime + Math.max(0.01, delaySec))
}

/**
 * Fallback procedural armored blast-door chime + hydraulic whoosh used ONLY if WAV fetch fails.
 */
function playFallbackDoorSynth(ctx: AudioContext): void {
  const now = ctx.currentTime + 0.02
  const tones: Array<[number, number, number]> = [
    [0.0, 880, 0.16],
    [0.1, 1318.5, 0.24],
  ]
  for (const [offset, freq, dur] of tones) {
    const osc = ctx.createOscillator()
    const g = ctx.createGain()
    osc.type = 'sine'
    osc.frequency.setValueAtTime(freq, now + offset)
    g.gain.setValueAtTime(0.001, now + offset)
    g.gain.linearRampToValueAtTime(0.18, now + offset + 0.015)
    g.gain.exponentialRampToValueAtTime(0.001, now + offset + dur)
    osc.connect(g)
    g.connect(ctx.destination)
    osc.start(now + offset)
    osc.stop(now + offset + dur + 0.02)
  }
}

/**
 * Preload both Cyber Gate WAV cues in the background so playback starts with 0 ms fetch latency.
 */
export async function preloadGateAudioCues(ctx: AudioContext | null): Promise<void> {
  if (!ctx || ctx.state === 'closed') return
  await Promise.all([
    loadAudioBuffer(ctx, GATE_DOOR_OPEN_SFX_URL),
    loadAudioBuffer(ctx, GATE_WELCOME_PA_URL),
  ])
}

/**
 * Play the armored Cyber Gate opening sequence when verification passes and the blast doors slide open:
 * - t = 0.00 s: Heavy industrial blast-door SFX (clearance chime -> pneumatic seal -> deadbolt -> hydraulic slide)
 * - t = 0.42 s: Fixed electronic female Cyber PA announcement ("Access granted. Welcome to Alice Sorting Factory.")
 */
export async function playGateOpenSequence(
  ctx: AudioContext | null,
  options: { paDelaySec?: number; doorGain?: number; paGain?: number } = {},
): Promise<{ playedDoorSfx: boolean; playedWelcomePa: boolean }> {
  const { paDelaySec = 0.42, doorGain = 0.82, paGain = 0.92 } = options
  let playedDoorSfx = false
  let playedWelcomePa = false

  if (ctx && ctx.state !== 'closed') {
    try {
      if (ctx.state === 'suspended') {
        await ctx.resume()
      }
      const [doorBuf, paBuf] = await Promise.all([
        loadAudioBuffer(ctx, GATE_DOOR_OPEN_SFX_URL),
        loadAudioBuffer(ctx, GATE_WELCOME_PA_URL),
      ])
      if (doorBuf) {
        playBufferAt(ctx, doorBuf, 0.01, doorGain)
        playedDoorSfx = true
      } else {
        playFallbackDoorSynth(ctx)
        playedDoorSfx = true
      }
      if (paBuf) {
        playBufferAt(ctx, paBuf, paDelaySec, paGain)
        playedWelcomePa = true
      }
      return { playedDoorSfx, playedWelcomePa }
    } catch {
      /* fall through to HTMLAudio fallback */
    }
  }

  // HTMLAudio fallback if AudioContext is unavailable
  if (typeof Audio !== 'undefined') {
    try {
      const doorEl = new Audio(GATE_DOOR_OPEN_SFX_URL)
      doorEl.volume = Math.min(1, doorGain)
      void doorEl.play().catch(() => {})
      playedDoorSfx = true
      window.setTimeout(() => {
        const paEl = new Audio(GATE_WELCOME_PA_URL)
        paEl.volume = Math.min(1, paGain)
        void paEl.play().catch(() => {})
      }, Math.round(paDelaySec * 1000))
      playedWelcomePa = true
    } catch {
      /* ignore */
    }
  }
  return { playedDoorSfx, playedWelcomePa }
}
