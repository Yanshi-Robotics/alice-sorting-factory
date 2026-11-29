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

export const PROACTIVE_IDLE_BACKOFF_MS = [25_000, 40_000, 60_000, 80_000] as const
export const PROACTIVE_LIVELY_SCALE = 0.6
export const PROACTIVE_AFK_KICKOUT_MS = 60_000
export const PROACTIVE_MICRO_LIFE_MIN_MS = 8_000
export const PROACTIVE_MICRO_LIFE_MAX_MS = 14_000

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
  '欢迎来到 01 号赛博分拣工位！我是 Alice，左手边三块监控屏实时同步着俯视、腕部和第三视角画面，把零食放到绿垫上，随时对我说“开始分拣”就行啦！'

export const FACTORY_GREETING_EN =
  "Welcome to Cyber Sorting Bay 01! I'm Alice—the three security monitors on my left stream live overhead, wrist, and main views. Drop snacks on the green mat and say start sorting anytime!"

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
    prompt: '【严格中文】用一句自然俏皮的话提醒操作员点左侧三屏监控台可以放大看俯视、腕部和主视角。严禁切英文。',
    emotion: 'playful',
    gesture: 'point_monitors',
  },
  {
    text: 'SO-101 机械臂已经持位热备好了，放包夏威夷果仁酥、南瓜仁酥或小麻花试试它的手速吧？',
    prompt: '【严格中文】用轻松友好的 1 句话邀请操作员在绿垫上放夏威夷果仁酥、南瓜仁酥或小麻花测试 SO-101 分拣。严禁切英文。',
    emotion: 'warm_smile',
    gesture: 'dispatch',
  },
  {
    text: '需要盘点绿垫库存时直接说“扫描工作台”，我会同时看俯视和腕部双摄给你报数。',
    prompt: '【严格中文】用 1 句俏皮话说明随时说“扫描工作台”就能双摄盘点绿垫与三格料盒。严禁切英文。',
    emotion: 'curious',
    gesture: 'think',
  },
  {
    text: '我身上这套废土工装服还挺扛造的吧？随时待命帮你守着 01 号分拣工位呢。',
    prompt: '【严格中文】用 1 句轻松俏皮的话聊聊自己身上这套废土工装服和 01 号分拣工位值守状态。严禁切英文。',
    emotion: 'playful',
    gesture: 'heart',
  },
  {
    text: '左仓果仁酥、中仓南瓜仁酥、右仓小麻花——这三个分拣位都排好队等着投料啦！',
    prompt: '【严格中文】用 1 句轻快的话提一下左中右三个分拣仓的零食对应关系，邀请操作员投料。严禁切英文。',
    emotion: 'warm_smile',
    gesture: 'point_monitors',
  },
  {
    text: '放心大胆做测试，真遇到意外按一下键盘 Esc，35 毫秒内原地持位急停锁死。',
    prompt: '【严格中文】用 1 句安心自然的口语提醒按 Esc 可以 35 毫秒原地持位急停。严禁切英文。',
    emotion: 'warm_smile',
    gesture: 'nod',
  },
  {
    text: '我现在双摄 VLM 视觉和语音大脑各自独立在线，哪怕切了不同模型也不会互相打架哦。',
    prompt: '【严格中文】用 1 句俏皮话夸一下双摄视觉理解与语音大脑已经解耦在线，随时待命。严禁切英文。',
    emotion: 'playful',
    gesture: 'nod',
  },
  {
    text: '机械臂现在乖乖停在 Rest 安全包络里，完全不挡顶视镜头，随时可以来一次盘点。',
    prompt: '【严格中文】用 1 句自然口语说机械臂稳稳停在 Rest 位不挡俯视镜头，欢迎随时扫描盘点。严禁切英文。',
    emotion: 'curious',
    gesture: 'point_monitors',
  },
  {
    text: 'SmolVLA 30Hz 策略正在显卡里热身待机，你要不要摆两包不同口味考考我？',
    prompt: '【严格中文】用 1 句活泼的话说 SmolVLA 30Hz 策略随时待命，邀请放不同零食考考它。严禁切英文。',
    emotion: 'playful',
    gesture: 'wave',
  },
  {
    text: '如果你正在整理绿垫或补货，不着急，摆好了直接喊我「帮我分拣一下」就行。',
    prompt: '【严格中文】用 1 句温暖体贴的话说整理补货不着急，摆好后随时喊开始分拣即可。严禁切英文。',
    emotion: 'warm_smile',
    gesture: 'wave',
  },
  {
    text: '想看更细的 ReAct 推理链路或关节遥测，左下角那个小小的「维修」按钮就能切去工程台。',
    prompt: '【严格中文】用 1 句简洁的话顺带提醒左下角维修按钮可以切去工程台看链路追踪。严禁切英文。',
    emotion: 'curious',
    gesture: 'nod',
  },
  {
    text: '按快捷键 H 还能一键切到纯净展示画面，拍实机演示视频特别清爽～',
    prompt: '【严格中文】用 1 句轻松的话提醒按 H 键可以切纯净展示模式方便录屏。严禁切英文。',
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
    prompt: '[STRICT ENGLISH] In one lively sentence, remind the operator they can click the 3-screen bay for a close-up of Top, Wrist, and Main feeds.',
    emotion: 'playful',
    gesture: 'point_monitors',
  },
  {
    text: 'The SO-101 arm is warmed up and holding steady—drop a macadamia, pumpkin crisp, or twist pack on the green mat anytime!',
    prompt: '[STRICT ENGLISH] In one friendly sentence, invite the operator to place snacks on the green mat to test the SO-101 arm.',
    emotion: 'warm_smile',
    gesture: 'dispatch',
  },
  {
    text: 'Say scan the bench whenever you want me to check both Top and Wrist cameras for a fresh count.',
    prompt: '[STRICT ENGLISH] In one brief sentence, mention saying scan the bench triggers a dual-camera inventory check.',
    emotion: 'curious',
    gesture: 'think',
  },
  {
    text: 'Left bin for macadamia, middle for pumpkin seed crisp, right for yellow twist—all three slots are ready!',
    prompt: '[STRICT ENGLISH] In one upbeat sentence, recap the left, middle, and right snack bins and invite a drop.',
    emotion: 'warm_smile',
    gesture: 'point_monitors',
  },
  {
    text: 'Hit Esc anytime for a sub-35 ms hold-position emergency stop—safety is always wired in.',
    prompt: '[STRICT ENGLISH] In one reassuring sentence, mention Esc triggers an instant hold-position E-Stop.',
    emotion: 'warm_smile',
    gesture: 'nod',
  },
  {
    text: 'My decoupled VLM vision inspector and voice brain are both standing by—ready to scan whenever you are.',
    prompt: '[STRICT ENGLISH] In one crisp sentence, mention both vision VLM and voice models are standing by.',
    emotion: 'playful',
    gesture: 'nod',
  },
  {
    text: 'SO-101 is parked cleanly inside its Rest envelope with a clear overhead view—want me to inspect the mat?',
    prompt: '[STRICT ENGLISH] In one friendly sentence, note the arm is parked clear of the TOP camera and offer a scan.',
    emotion: 'curious',
    gesture: 'point_monitors',
  },
  {
    text: 'SmolVLA 30 Hz policy is hot and ready—care to challenge me with a mixed snack lineup on the mat?',
    prompt: '[STRICT ENGLISH] In one playful sentence, invite a mixed snack test for the 30 Hz SmolVLA policy.',
    emotion: 'playful',
    gesture: 'wave',
  },
  {
    text: 'Take your time replenishing the green mat—just tell me to start sorting once everything is set.',
    prompt: '[STRICT ENGLISH] In one warm sentence, tell the operator there is no rush while arranging snacks.',
    emotion: 'warm_smile',
    gesture: 'wave',
  },
  {
    text: 'Press H anytime for Pure Showcase Mode when filming a clean demo of the sorting station.',
    prompt: '[STRICT ENGLISH] In one casual sentence, mention pressing H toggles Pure Showcase Mode for clean filming.',
    emotion: 'playful',
    gesture: 'heart',
  },
  {
    text: 'Need full ReAct traces or servo telemetry? The small maintenance button in the bottom-left switches right over.',
    prompt: '[STRICT ENGLISH] In one concise sentence, note the maintenance button opens the engineering trace console.',
    emotion: 'curious',
    gesture: 'nod',
  },
  {
    text: 'All three bins look tidy—drop another pouch on the green mat if you want another live pick run!',
    prompt: '[STRICT ENGLISH] In one cheerful sentence, invite another pick run on the green mat.',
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
  hasInteractedOnce: boolean
  lastInteractionMs: number
  onIdleCue: (cue: ProactiveCuePayload) => void
  onMicroLifeCue: (cue: Exclude<MicroLifeCue, 'none'>) => void
  onAfkKickout: (cue: ProactiveCuePayload) => void
}

export function useProactiveFactoryHost(opts: UseProactiveFactoryHostOptions): void {
  const optsRef = useRef(opts)
  optsRef.current = opts
  const idleCountRef = useRef(0)
  const lastBanterAtRef = useRef(Date.now())
  const afkFiredRef = useRef(false)
  const deckRef = useRef<number[]>([])
  const lastDrawnIdxRef = useRef<number | undefined>(undefined)

  // Reset backoff when operator interacts or re-enters workshop
  useEffect(() => {
    idleCountRef.current = 0
    lastBanterAtRef.current = Date.now()
    afkFiredRef.current = false
  }, [opts.lastInteractionMs, opts.seatState])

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
        if (!cur.busy && !cur.estopLatched && cur.seatState === 'workshop') {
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

  // Progressive idle banter (shuffled non-repeating 12-item deck) + 60s mid-session AFK waiting-outside guard
  useEffect(() => {
    if (!opts.active || opts.seatState !== 'workshop') return
    const tick = window.setInterval(() => {
      const cur = optsRef.current
      if (cur.seatState !== 'workshop' || cur.busy || cur.estopLatched) return
      const now = Date.now()

      // 60s AFK guard ONLY after operator has interacted at least once in this session
      if (
        cur.hasInteractedOnce &&
        !afkFiredRef.current &&
        now - cur.lastInteractionMs >= PROACTIVE_AFK_KICKOUT_MS
      ) {
        afkFiredRef.current = true
        cur.onAfkKickout(buildFactoryProactiveCue('afk_kickout', idleCountRef.current, cur.language))
        return
      }

      if (cur.mode === 'off') return
      const idx = Math.min(idleCountRef.current, PROACTIVE_IDLE_BACKOFF_MS.length - 1)
      const baseMs = PROACTIVE_IDLE_BACKOFF_MS[idx]
      const intervalMs = cur.mode === 'lively' ? Math.round(baseMs * PROACTIVE_LIVELY_SCALE) : baseMs
      if (now - lastBanterAtRef.current >= intervalMs) {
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
