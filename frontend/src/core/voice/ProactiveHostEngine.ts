import { useEffect, useRef } from 'react'
import type {
  CompanionEmotion,
  CompanionGesture,
  FactorySeatState,
  LanguageMode,
  MicroLifeCue,
  ProactiveMode,
  ProactiveTriggerKind,
} from '../../types/factory'

export const PROACTIVE_SILENCE_GATE_MS = 5_000
export const PROACTIVE_IDLE_BACKOFF_MS = [25_000, 40_000, 60_000, 80_000] as const
export const PROACTIVE_LIVELY_SCALE = 0.6
export const PROACTIVE_AFK_KICKOUT_MS = 60_000
export const PROACTIVE_MICRO_LIFE_MIN_MS = 8_000
export const PROACTIVE_MICRO_LIFE_MAX_MS = 14_000

const BANTER_SAFETY_GUARD_ZH =
  '【仅限闲聊 · 严禁编造视觉或机械臂状态】绝不能声称看到工作台上有任何物体、绝不能虚报扫描或分拣进度、绝不能调用任务工具。'
const BANTER_SAFETY_GUARD_EN =
  '[IDLE BANTER ONLY — DO NOT FABRICATE VISION OR ROBOT STATE] Never claim to see items on the bench, never invent scan/sort results, and never call station task tools.'

export interface IdleBanterGateState {
  active: boolean
  mode: ProactiveMode
  seatState: FactorySeatState
  busy: boolean
  estopLatched: boolean
  conversationActive: boolean
  stationAgentBusy: boolean
  robotMoving: boolean
  nowMs: number
  lastActivityEndMs: number
}

/**
 * Strict D2 silence gate:
 * Idle banter may fire ONLY when there is NO active conversation, NO running VLM ReAct/robot task,
 * NO modal/E-Stop busy state, AND at least `PROACTIVE_SILENCE_GATE_MS` (5 000 ms) of complete silence.
 */
export function canTriggerIdleBanter(state: IdleBanterGateState): boolean {
  if (!state.active) return false
  if (state.mode === 'off') return false
  if (state.seatState !== 'workshop') return false
  if (state.busy || state.estopLatched) return false
  if (state.conversationActive || state.stationAgentBusy || state.robotMoving) return false
  const silentElapsed = state.nowMs - state.lastActivityEndMs
  return silentElapsed >= PROACTIVE_SILENCE_GATE_MS
}

const MICRO_LIFE_CUES: readonly Exclude<MicroLifeCue, 'none'>[] = [
  'glance_monitors',
  'gentle_smile',
  'subtle_nod',
  'curious_tilt',
  'playful_wink',
  'think_chin',
  'warm_heart',
]

export const FACTORY_GREETING_ZH =
  '欢迎来到 01 号赛博分拣工位！我是 Alice，左手边三块监控屏实时同步着俯视、腕部和主视角画面，随时可以让我帮你扫描工作台或开始分拣。'

export const FACTORY_GREETING_EN =
  "Welcome to Cyber Sorting Bay 01! I'm Alice—the three security monitors on my left stream live overhead, wrist, and main views. Ask me to scan the bench or start sorting anytime!"

export const FACTORY_AFK_LINE_ZH =
  '喂喂，一分钟没动静啦——工位先切到安全节能待命，我去闸门外头透透气，你随时点“推门回到车间”叫我就好！'

export const FACTORY_AFK_LINE_EN =
  "Hey operator, quiet for a whole minute! I'll switch the station to standby outside the blast gate—click Return to Workshop whenever you're ready!"

export const IDLE_BANTER_ZH: ReadonlyArray<{
  text: string
  prompt: string
  emotion: CompanionEmotion
  gesture: CompanionGesture
}> = [
  {
    text: '左侧三块监控屏点一下就能切到高清特写，俯视、腕部和主视角一眼全看清哦。',
    prompt: `【严格中文】用一句自然俏皮的话提醒操作员点左侧三屏监控台可以放大看俯视、腕部和主视角。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'playful',
    gesture: 'point_monitors',
  },
  {
    text: '机械臂已经持位热备好了，放好待分拣物品后随时喊我「扫描工作台」或「开始分拣」吧。',
    prompt: `【严格中文】用轻松友好的 1 句话邀请操作员摆放好物品后随时下达扫描或分拣指令（不提及具体某样物品已经在垫子上）。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'warm_smile',
    gesture: 'dispatch',
  },
  {
    text: '需要确认工作台现状时直接说“扫描工作台”，后台 VLM 会同时查看俯视和腕部双摄给你报数。',
    prompt: `【严格中文】用 1 句俏皮话说明随时说“扫描工作台”就会由后台 VLM 双摄盘点。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'curious',
    gesture: 'think',
  },
  {
    text: '我身上这套废土工装服还挺扛造的吧？随时待命帮你守着 01 号分拣工位呢。',
    prompt: `【严格中文】用 1 句轻松俏皮的话聊聊自己身上这套废土工装服和 01 号分拣工位值守状态。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'playful',
    gesture: 'heart',
  },
  {
    text: '工位各个分拣料盒都排好队待命啦，准备好了随时让我开工！',
    prompt: `【严格中文】用 1 句轻快的话表示工位各料盒已经就绪，欢迎随时投料测试。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'warm_smile',
    gesture: 'point_monitors',
  },
  {
    text: '放心大胆做测试，真遇到意外按一下键盘 Esc，35 毫秒内原地持位急停锁死。',
    prompt: `【严格中文】用 1 句安心自然的口语提醒按 Esc 可以 35 毫秒原地持位急停。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'warm_smile',
    gesture: 'nod',
  },
  {
    text: '我负责陪你顺畅聊天，后台独立的 VLM 视觉与 ReAct 编排大脑负责看图与调度机械臂，分工清清爽爽。',
    prompt: `【严格中文】用 1 句俏皮话说明语音前端与后台 VLM 编排大脑分工协作、随时待命。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'playful',
    gesture: 'nod',
  },
  {
    text: '机械臂现在乖乖待命，俯视视野清清楚楚，需要我帮你盘点台面时喊一声就行。',
    prompt: `【严格中文】用 1 句自然口语邀请操作员有需要时随时喊盘点工作台。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'curious',
    gesture: 'point_monitors',
  },
  {
    text: '底层 30Hz 策略正在显卡里热身待机，想测试哪种物料都可以随时上台。',
    prompt: `【严格中文】用 1 句活泼的话说底层 30Hz 策略已热身待命，欢迎随时测试。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'playful',
    gesture: 'wave',
  },
  {
    text: '如果你正在整理工作台或补货，不着急，摆好了直接喊我「帮我分拣一下」就行。',
    prompt: `【严格中文】用 1 句温暖体贴的话说整理补货不着急，摆好后随时喊开始分拣即可。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'warm_smile',
    gesture: 'wave',
  },
  {
    text: '想看更细的 ReAct 推理链路、VLM 原图或运行录像回放，左下角「维修」按钮就能切去工程台。',
    prompt: `【严格中文】用 1 句简洁的话顺带提醒左下角维修按钮可以切去工程台看链路追踪与录档复盘。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'curious',
    gesture: 'nod',
  },
  {
    text: '按快捷键 H 还能一键切到纯净展示画面，拍实机演示视频特别清爽～',
    prompt: `【严格中文】用 1 句轻松的话提醒按 H 键可以切纯净展示模式方便录屏。严禁切英文。${BANTER_SAFETY_GUARD_ZH}`,
    emotion: 'playful',
    gesture: 'heart',
  },
]

export const IDLE_BANTER_EN: ReadonlyArray<{
  text: string
  prompt: string
  emotion: CompanionEmotion
  gesture: CompanionGesture
}> = [
  {
    text: 'Click the three security monitors on my left anytime for a close-up of Top, Wrist, and Main camera feeds.',
    prompt: `[STRICT ENGLISH] In one lively sentence, remind the operator they can click the 3-screen bay for a close-up of Top, Wrist, and Main feeds. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'playful',
    gesture: 'point_monitors',
  },
  {
    text: 'The robot arm is warmed up and holding steady—place items on the mat and say scan or start sorting anytime!',
    prompt: `[STRICT ENGLISH] In one friendly sentence, invite the operator to place items on the bench whenever ready. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'warm_smile',
    gesture: 'dispatch',
  },
  {
    text: 'Say scan the bench whenever you want the VLM orchestrator to inspect both Top and Wrist cameras for a fresh count.',
    prompt: `[STRICT ENGLISH] In one brief sentence, mention saying scan the bench triggers a dual-camera VLM inventory check. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'curious',
    gesture: 'think',
  },
  {
    text: 'All sorting bins are standing by—just let me know whenever you want to run the next batch!',
    prompt: `[STRICT ENGLISH] In one upbeat sentence, note all sorting bins are ready whenever the operator wants to begin. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'warm_smile',
    gesture: 'point_monitors',
  },
  {
    text: 'Hit Esc anytime for a sub-35 ms hold-position emergency stop—safety is always wired in.',
    prompt: `[STRICT ENGLISH] In one reassuring sentence, mention Esc triggers an instant hold-position E-Stop. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'warm_smile',
    gesture: 'nod',
  },
  {
    text: 'Voice chat stays nimble up front while our unified VLM ReAct brain handles dual-cam inspection and arm control behind the scenes.',
    prompt: `[STRICT ENGLISH] In one crisp sentence, mention voice chat and the backend VLM ReAct brain are both standing by cleanly. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'playful',
    gesture: 'nod',
  },
  {
    text: 'The station is calm and ready—want me to inspect the bench whenever you finish setting up?',
    prompt: `[STRICT ENGLISH] In one friendly sentence, offer a bench scan once the operator is ready. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'curious',
    gesture: 'point_monitors',
  },
  {
    text: 'The 30 Hz policy is warmed up and standing by whenever you want to test a sorting run.',
    prompt: `[STRICT ENGLISH] In one playful sentence, invite a live sorting run once items are placed. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'playful',
    gesture: 'wave',
  },
  {
    text: 'Take your time replenishing the bench—just tell me to start sorting once everything is set.',
    prompt: `[STRICT ENGLISH] In one warm sentence, tell the operator there is no rush while arranging items. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'warm_smile',
    gesture: 'wave',
  },
  {
    text: 'Press H anytime for Pure Showcase Mode when filming a clean demo of the sorting station.',
    prompt: `[STRICT ENGLISH] In one casual sentence, mention pressing H toggles Pure Showcase Mode for clean filming. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'playful',
    gesture: 'heart',
  },
  {
    text: 'Need full ReAct traces, exact VLM input frames, or run video replay? The maintenance button in the bottom-left opens it.',
    prompt: `[STRICT ENGLISH] In one concise sentence, note the maintenance button opens traces and run replay. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'curious',
    gesture: 'nod',
  },
  {
    text: 'Station 01 is all set and holding steady—call out anytime you want to start a run!',
    prompt: `[STRICT ENGLISH] In one cheerful sentence, invite the operator to call out anytime to start. ${BANTER_SAFETY_GUARD_EN}`,
    emotion: 'warm_smile',
    gesture: 'dispatch',
  },
]

export interface ProactiveCuePayload {
  trigger: ProactiveTriggerKind
  text: string
  prompt: string
  emotion: CompanionEmotion
  gesture: CompanionGesture
}

function shuffledIndices(len: number, avoidFirst?: number): number[] {
  const arr = Array.from({ length: len }, (_, i) => i)
  for (let i = arr.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[arr[i], arr[j]] = [arr[j], arr[i]]
  }
  if (avoidFirst !== undefined && arr.length > 1 && arr[0] === avoidFirst) {
    ;[arr[0], arr[1]] = [arr[1], arr[0]]
  }
  return arr
}

export function buildFactoryProactiveCue(
  trigger: ProactiveTriggerKind,
  idleIndex: number,
  language: LanguageMode,
): ProactiveCuePayload {
  const isEn = language === 'en-US'
  if (trigger === 'greeting') {
    return {
      trigger,
      text: isEn ? FACTORY_GREETING_EN : FACTORY_GREETING_ZH,
      prompt: isEn
        ? '[STRICT ENGLISH GREETING] Welcome the operator to Cyber Sorting Bay 01 in 1–2 upbeat sentences and mention the 3 live monitors on your left.'
        : '【严格中文迎宾】热情自然地欢迎操作员进入 01 号赛博分拣车间（1–2 句），顺带提一句左手边三块实时监控屏和待命中的 SO-101 机械臂。严禁切英文。',
      emotion: 'warm_smile',
      gesture: 'wave',
    }
  }
  if (trigger === 'welcome_back') {
    return {
      trigger,
      text: isEn
        ? 'Welcome back to Station 01! All three feeds and SO-101 telemetry are locked in—what are we sorting next?'
        : '欢迎回到 01 号车间！三路监控和机械臂状态都已经就位，接下来要分拣哪一包？',
      prompt: isEn
        ? '[STRICT ENGLISH WELCOME BACK] Welcome the returning operator warmly in 1 upbeat sentence.'
        : '【严格中文回座欢迎】操作员从闸门外回到车间，用开心熟络的 1 句简体中文欢迎回来。严禁切英文。',
      emotion: 'warm_smile',
      gesture: 'wave',
    }
  }
  if (trigger === 'robot_milestone') {
    return {
      trigger,
      text: isEn
        ? 'Clean drop! The SO-101 arm just placed that snack neatly into its target bin.'
        : '漂亮！SO-101 机械臂刚把这包零食稳稳归位进料盒啦！',
      prompt: isEn
        ? '[STRICT ENGLISH MILESTONE] Celebrate the SO-101 arm finishing a sort step in 1 lively sentence.'
        : '【严格中文播报】SO-101 机械臂刚完成一次分拣归位，用开心干练的 1 句简体中文报喜。严禁切英文。',
      emotion: 'celebrating',
      gesture: 'celebrate',
    }
  }
  if (trigger === 'afk_kickout') {
    return {
      trigger,
      text: isEn ? FACTORY_AFK_LINE_EN : FACTORY_AFK_LINE_ZH,
      prompt: isEn
        ? '[STRICT ENGLISH AFK] Playfully tell the quiet operator you are stepping outside the blast gate to save power until they return.'
        : '【严格中文离席节能】操作员超过一分钟未互动，俏皮提醒工位切回闸门外节能待命，欢迎随时回来。严禁切英文。',
      emotion: 'teasing',
      gesture: 'wave',
    }
  }
  const list = isEn ? IDLE_BANTER_EN : IDLE_BANTER_ZH
  const item = list[Math.abs(idleIndex) % list.length]
  return {
    trigger: 'idle_banter',
    text: item.text,
    prompt: item.prompt,
    emotion: item.emotion,
    gesture: item.gesture,
  }
}

export interface UseProactiveFactoryHostOptions {
  active: boolean
  mode: ProactiveMode
  seatState: FactorySeatState
  language: LanguageMode
  busy: boolean
  estopLatched: boolean
  conversationActive?: boolean
  stationAgentBusy?: boolean
  robotMoving?: boolean
  hasInteractedOnce: boolean
  lastInteractionMs: number
  lastActivityEndMs?: number
  onIdleCue: (cue: ProactiveCuePayload) => void
  onMicroLifeCue: (cue: Exclude<MicroLifeCue, 'none'>) => void
  onAfkKickout: (cue: ProactiveCuePayload) => void
}

export function useProactiveFactoryHost(opts: UseProactiveFactoryHostOptions): void {
  const optsRef = useRef(opts)
  optsRef.current = opts
  const idleCountRef = useRef(0)
  const lastBanterAtRef = useRef(Date.now())
  const lastActiveSeenMsRef = useRef(Date.now())
  const afkFiredRef = useRef(false)
  const deckRef = useRef<number[]>([])
  const lastDrawnIdxRef = useRef<number | undefined>(undefined)

  // Track exact end of any conversation / VLM ReAct / robot motion / UI busy activity
  useEffect(() => {
    if (opts.busy || opts.conversationActive || opts.stationAgentBusy || opts.robotMoving) {
      lastActiveSeenMsRef.current = Date.now()
    }
  }, [opts.busy, opts.conversationActive, opts.stationAgentBusy, opts.robotMoving])

  // Reset backoff when operator interacts or re-enters workshop
  useEffect(() => {
    const now = Date.now()
    idleCountRef.current = 0
    lastBanterAtRef.current = now
    lastActiveSeenMsRef.current = Math.max(now, opts.lastActivityEndMs ?? 0)
    afkFiredRef.current = false
  }, [opts.lastInteractionMs, opts.lastActivityEndMs, opts.seatState])

  // Subtle silent 8-14s visual micro-life cues (even when proactive banter is 'off')
  useEffect(() => {
    if (!opts.active || opts.seatState !== 'workshop') return
    let timer = 0
    let disposed = false
    const schedule = () => {
      if (disposed) return
      const delay =
        PROACTIVE_MICRO_LIFE_MIN_MS +
        Math.random() * (PROACTIVE_MICRO_LIFE_MAX_MS - PROACTIVE_MICRO_LIFE_MIN_MS)
      timer = window.setTimeout(() => {
        if (disposed) return
        const cur = optsRef.current
        if (!cur.busy && !cur.estopLatched && !cur.conversationActive && cur.seatState === 'workshop') {
          const cue = MICRO_LIFE_CUES[Math.floor(Math.random() * MICRO_LIFE_CUES.length)]
          cur.onMicroLifeCue(cue)
        }
        schedule()
      }, delay)
    }
    schedule()
    return () => {
      disposed = true
      window.clearTimeout(timer)
    }
  }, [opts.active, opts.seatState])

  // Progressive idle banter (strict >= 5s complete-silence gate + shuffled non-repeating 12-item deck)
  // + 60s mid-session AFK waiting-outside guard
  useEffect(() => {
    if (!opts.active || opts.seatState !== 'workshop') return
    const tick = window.setInterval(() => {
      const cur = optsRef.current
      const now = Date.now()
      const anyBusy = Boolean(
        cur.busy || cur.conversationActive || cur.stationAgentBusy || cur.robotMoving || cur.estopLatched,
      )
      if (anyBusy) {
        lastActiveSeenMsRef.current = now
        return
      }
      if (cur.seatState !== 'workshop') return

      const effectiveActivityEndMs = Math.max(
        lastActiveSeenMsRef.current,
        cur.lastActivityEndMs ?? 0,
        cur.lastInteractionMs,
      )

      // 60s AFK guard ONLY after operator has interacted at least once in this session
      if (
        cur.hasInteractedOnce &&
        !afkFiredRef.current &&
        now - effectiveActivityEndMs >= PROACTIVE_AFK_KICKOUT_MS
      ) {
        afkFiredRef.current = true
        cur.onAfkKickout(buildFactoryProactiveCue('afk_kickout', idleCountRef.current, cur.language))
        return
      }

      if (
        !canTriggerIdleBanter({
          active: cur.active,
          mode: cur.mode,
          seatState: cur.seatState,
          busy: cur.busy,
          estopLatched: cur.estopLatched,
          conversationActive: Boolean(cur.conversationActive),
          stationAgentBusy: Boolean(cur.stationAgentBusy),
          robotMoving: Boolean(cur.robotMoving),
          nowMs: now,
          lastActivityEndMs: effectiveActivityEndMs,
        })
      ) {
        return
      }

      const idx = Math.min(idleCountRef.current, PROACTIVE_IDLE_BACKOFF_MS.length - 1)
      const baseMs = PROACTIVE_IDLE_BACKOFF_MS[idx]
      const intervalMs = Math.max(
        PROACTIVE_SILENCE_GATE_MS,
        cur.mode === 'lively' ? Math.round(baseMs * PROACTIVE_LIVELY_SCALE) : baseMs,
      )
      if (now - Math.max(lastBanterAtRef.current, effectiveActivityEndMs) >= intervalMs) {
        lastBanterAtRef.current = now
        const listLen = cur.language === 'en-US' ? IDLE_BANTER_EN.length : IDLE_BANTER_ZH.length
        if (deckRef.current.length === 0) {
          deckRef.current = shuffledIndices(listLen, lastDrawnIdxRef.current)
        }
        const drawnIdx = deckRef.current.shift() ?? 0
        lastDrawnIdxRef.current = drawnIdx
        const cue = buildFactoryProactiveCue('idle_banter', drawnIdx, cur.language)
        idleCountRef.current += 1
        cur.onIdleCue(cue)
      }
    }, 1000)

    return () => window.clearInterval(tick)
  }, [opts.active, opts.seatState])
}
