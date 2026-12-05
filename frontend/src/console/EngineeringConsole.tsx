import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiKeyManagerModal } from '../components/ApiKeyManagerModal'
import { ContextMemoryPanel } from '../components/ContextMemoryPanel'
import {
  SystemLoopMiniHud,
  type ReactLoopHudState,
  type ReactLoopStage,
} from '../components/SystemLoopMiniHud'
import {
  SKU_META,
  type ArmPoseState,
  type CamerasListResponse,
  type ConfigCheckResponse,
  type ContextBudgetSnapshot,
  type ConversationContextState,
  type ManifestPolicyInfo,
  type MemoryMode,
  type PolicySwitchResponse,
  type SafetySupervisionLevel,
  type StationInventory,
  type StationSnapshot,
  type VlaPreflightCheckItem,
  type VlaPreflightResponse,
  type WarmupStageInfo,
} from '../types/factory'
import {
  INITIAL_PASSIVE_DISCONNECT,
  applyDisconnectToGateSnapshot,
  applyEstopLatchSnapshot,
  applyEstopResumeSnapshot,
  computeConnectionGuardState,
  isChatPanelFrozen,
  isRealWorkerConnected,
  shouldAutoEnterOnGatePass,
  shouldReconnectCameraWs,
  shouldShowStartupGate,
  shouldTriggerEscEstop,
  type DashboardTab,
  type GateVerdictState,
  type PassiveDisconnectState,
} from './estopGateState'
import { HarnessFlowView } from './HarnessFlowView'
import {
  InteractionTraceView,
  StepThoughtDetails,
  type DebugTraceEntry,
  type HarnessStepRecord,
} from './InteractionTraceView'
import { createNewActiveSessionId, getOrCreateActiveSessionId } from './sessionStore'
import {
  PolicyCompareView,
  getPolicyColor,
  getPolicyGateBadge,
  getPolicyShortName,
} from './PolicyCompareView'
import '../styles/console.css'

const REST_POSE_DEG: Record<string, number> = {
  'shoulder_pan.pos': 0.9,
  'shoulder_lift.pos': -103.5,
  'elbow_flex.pos': 93.9,
  'wrist_flex.pos': 74.1,
  'wrist_roll.pos': 14.3,
  'gripper.pos': 1.0,
}

const JOINT_ORDER: Array<{ key: string; label: string }> = [
  { key: 'shoulder_pan.pos', label: 'PAN' },
  { key: 'shoulder_lift.pos', label: 'LIFT' },
  { key: 'elbow_flex.pos', label: 'ELBOW' },
  { key: 'wrist_flex.pos', label: 'W_FLEX' },
  { key: 'wrist_roll.pos', label: 'W_ROLL' },
  { key: 'gripper.pos', label: 'GRIP' },
]

const FALLBACK_PREFLIGHT_LABELS_ZH: Record<string, string> = {
  vla_venv_ready: 'VLA 独立环境 (torch + lerobot)',
  weights_ready: 'VLA 策略权重',
  offline_base_vlm_ready: 'SmolVLM2-500M 离线底座',
  calibration_ready: 'SO-101 从臂关节标定档',
  profile_ready: '工位配置与 Rest 安全包络',
  serial_port_ready: 'SO-101 串口总线',
  top_camera_ready: '俯视相机 TOP',
  wrist_camera_ready: '腕部相机 WRIST',
  main_camera_ready: '第三视角主摄 MAIN',
}

const DEFAULT_INVENTORY: StationInventory = {
  guoren: 0,
  nangua: 0,
  mahua: 0,
  bin_left: 0,
  bin_middle: 0,
  bin_right: 0,
  unknown_objects: [],
  source: 'unscanned',
  verification_state: 'stale',
  confidence: 0,
  notes: '',
  observed_at_iso: '',
}

const DEFAULT_ARM_POSE: ArmPoseState = {
  mode: 'idle',
  layer: 'idle',
  phase: 'rest',
  retract_phase: null,
  sim_phase: 'idle',
  target_sku: null,
  target_bin: null,
  grasped_sku: null,
  gripper_open: 0.02,
  progress: 0,
  elapsed_s: 0,
  max_duration_s: 20,
  stop_on_rest: true,
  estop_held: false,
  in_rest_envelope: true,
  max_rest_delta_deg: 0,
  joints_deg: { ...REST_POSE_DEG },
  control_hz: 0,
}

const DEFAULT_GREETING_ZH =
  '欢迎来到我的赛博分拣工厂！我是 Alice，我可以帮你用视觉识别工作台上的物品，并指挥机械臂把它们精准分拣归位——把东西放到绿垫上，随时对我说“开始分拣”就行啦！'

const DEFAULT_GREETING_EN =
  "Welcome to my Cyber Sorting Factory! I'm Alice—I can recognize the items on the bench and dispatch our robot arm to sort them neatly into the right bins. Place anything on the mat and just tell me when to start sorting!"

const GHOST_PROMPT_HINTS_ZH: string[] = [
  '桌面上现在有什么？',
  '帮我把绿垫上的零食全部分拣归仓',
  '抓取绿垫上的夏威夷果仁酥放到 1 号左仓',
  '机械臂现在在 Rest 安全位置吗？',
  '先用双摄盘点一下绿垫和三个分拣盒',
]

const GHOST_PROMPT_HINTS_EN: string[] = [
  "What's on the green mat right now?",
  'Sort all snacks on the green mat into their bins',
  'Pick the macadamia crisp into the left bin',
  'Is the robot arm currently at its Rest pose?',
  'Scan the green mat and all 3 bins with TOP and WRIST',
]

const AUTO_SORT_CYCLE_PROMPT_ZH =
  '自动分拣巡检：请先用双摄（TOP+WRIST）盘点绿垫上的可分拣零食；如果绿垫上有零食，请逐包抓取归仓并复检直到清空；如果绿垫已经没有可分拣零食，请简洁告知“绿垫已空，继续值守”。'

const AUTO_SORT_CYCLE_PROMPT_EN =
  'Auto-sorting cycle: scan the green mat using TOP+WRIST first; if any sortable snacks are present, pick and place each item into its matching bin and verify until clear; if the mat is already empty, concisely report that the mat is clear and standing by.'

const SAFETY_LEVEL_OPTIONS: Array<{
  id: SafetySupervisionLevel
  shortZh: string
  shortEn: string
  labelZh: string
  labelEn: string
  descZh: string
  descEn: string
}> = [
  {
    id: 'relaxed',
    shortZh: '宽松',
    shortEn: 'Relaxed',
    labelZh: '宽松（仅告警）',
    labelEn: 'Relaxed (Warn Only)',
    descZh: '强暖光/演示调试适用：不因单次视觉波动中断动作，仅严重冲突告警',
    descEn: 'Best for warm studio lighting & demos: warn-only on minor visual flickers',
  },
  {
    id: 'balanced',
    shortZh: '平衡',
    shortEn: 'Balanced',
    labelZh: '平衡（推荐）',
    labelEn: 'Balanced (Recommended)',
    descZh: '过滤暖光臂身与包装反光误检，确认人手伸入后自动回垫松爪归位',
    descEn: 'Filters warm arm/pouch reflections; smoothly retracts & releases on real hand intrusion',
  },
  {
    id: 'strict',
    shortZh: '严格',
    shortEn: 'Strict',
    labelZh: '严格（高灵敏）',
    labelEn: 'Strict (Sensitive)',
    descZh: '较高灵敏度监测人手与碰撞负载，检测到异常即刻触发安全回撤',
    descEn: 'Higher sensitivity for hand intrusion & load anomalies with rapid safe retract',
  },
  {
    id: 'paranoid',
    shortZh: '急停级',
    shortEn: 'Paranoid',
    labelZh: '急停级（最高）',
    labelEn: 'Paranoid (Max E-Stop)',
    descZh: '最高防护等级：监测到人手或异常立即原地持位急停（E-Stop）',
    descEn: 'Maximum protection: latches hold-position E-Stop immediately on detection',
  },
]

function normalizeSafetyLevel(val: unknown): SafetySupervisionLevel | null {
  if (val === 'relaxed' || val === 'balanced' || val === 'strict' || val === 'paranoid') {
    return val
  }
  return null
}

type ReasoningEffort = 'none' | 'low' | 'medium' | 'high'

interface AiVlmModelPreset {
  id: string
  label: string
  provider: 'openai' | 'deepseek' | 'gemini' | 'ollama'
  model: string
  defaultEffort?: ReasoningEffort
  patch: Record<string, unknown>
}

export const AI_VLM_MODEL_PRESETS: AiVlmModelPreset[] = [
  {
    id: 'openai:gpt-6.2-sol',
    label: 'OpenAI · gpt-6.2-sol',
    provider: 'openai',
    model: 'gpt-6.2-sol',
    defaultEffort: 'low',
    patch: {
      ai_provider: 'openai',
      openai_chat_model: 'gpt-6.2-sol',
      openai_reasoning_effort: 'low',
      vlm: { backend: 'openai', openai_model: 'gpt-6.2-sol' },
      system2: {
        cloud_fast_provider: 'openai',
        cloud_fast_model: 'gpt-6.2-sol',
        slow_provider: 'openai',
        slow_model: 'gpt-6.2-sol',
      },
    },
  },
  {
    id: 'openai:gpt-6.2-astra',
    label: 'OpenAI · gpt-6.2-astra',
    provider: 'openai',
    model: 'gpt-6.2-astra',
    defaultEffort: 'low',
    patch: {
      ai_provider: 'openai',
      openai_chat_model: 'gpt-6.2-astra',
      openai_reasoning_effort: 'low',
      vlm: { backend: 'openai', openai_model: 'gpt-6.2-astra' },
      system2: {
        cloud_fast_provider: 'openai',
        cloud_fast_model: 'gpt-6.2-astra',
        slow_provider: 'openai',
        slow_model: 'gpt-6.2-astra',
      },
    },
  },
  {
    id: 'openai:gpt-5.4-mini',
    label: 'OpenAI · gpt-5.4-mini (快思考推荐)',
    provider: 'openai',
    model: 'gpt-5.4-mini',
    defaultEffort: 'none',
    patch: {
      ai_provider: 'openai',
      openai_chat_model: 'gpt-5.4-mini',
      openai_reasoning_effort: 'none',
      vlm: { backend: 'openai', openai_model: 'gpt-5.4-mini' },
      system2: {
        cloud_fast_provider: 'openai',
        cloud_fast_model: 'gpt-5.4-mini',
      },
    },
  },
  {
    id: 'openai:gpt-5.4',
    label: 'OpenAI · gpt-5.4 (高精度)',
    provider: 'openai',
    model: 'gpt-5.4',
    defaultEffort: 'none',
    patch: {
      ai_provider: 'openai',
      openai_chat_model: 'gpt-5.4',
      openai_reasoning_effort: 'none',
      vlm: { backend: 'openai', openai_model: 'gpt-5.4' },
      system2: {
        cloud_fast_provider: 'openai',
        cloud_fast_model: 'gpt-5.4',
        slow_provider: 'openai',
        slow_model: 'gpt-5.4',
      },
    },
  },
  {
    id: 'deepseek:deepseek-flash',
    label: 'DeepSeek · deepseek-flash (国内多模态)',
    provider: 'deepseek',
    model: 'deepseek-flash',
    patch: {
      ai_provider: 'deepseek',
      hybrid_llm_provider: 'deepseek',
      hybrid_llm_model: 'deepseek-flash',
      vlm: { backend: 'deepseek', deepseek_model: 'deepseek-flash' },
      system2: {
        cloud_fast_provider: 'deepseek',
        cloud_fast_model: 'deepseek-flash',
      },
    },
  },
  {
    id: 'gemini:gemini-3.8-flash',
    label: 'Gemini · gemini-3.8-flash',
    provider: 'gemini',
    model: 'gemini-3.8-flash',
    patch: {
      ai_provider: 'gemini',
      gemini_chat_model: 'gemini-3.8-flash',
      vlm: { backend: 'gemini', gemini_model: 'gemini-3.8-flash' },
      system2: {
        cloud_fast_provider: 'gemini',
        cloud_fast_model: 'gemini-3.8-flash',
      },
    },
  },
  {
    id: 'ollama:alice-sys2-qwen3vl-4b-instruct:v1',
    label: 'Ollama · alice-sys2-qwen3vl-4b-instruct:v1 (微调专用推荐)',
    provider: 'ollama',
    model: 'alice-sys2-qwen3vl-4b-instruct:v1',
    patch: {
      ai_provider: 'ollama',
      ollama: {
        chat_model: 'alice-sys2-qwen3vl-4b-instruct:v1',
        vlm_model: 'alice-sys2-qwen3vl-4b-instruct:v1',
        num_gpu: 'auto',
        keep_alive: '30m',
        temperature: 0.0,
      },
      vlm: { backend: 'ollama', max_image_dim: 448, detail: 'low' },
      system2: {
        profile: 'local_first_hybrid',
        fast_provider: 'ollama',
        fast_model: 'alice-sys2-qwen3vl-4b-instruct:v1',
      },
    },
  },
  {
    id: 'ollama:qwen3-vl:4b-instruct',
    label: 'Ollama · qwen3-vl:4b-instruct (本机原版基座)',
    provider: 'ollama',
    model: 'qwen3-vl:4b-instruct',
    patch: {
      ai_provider: 'ollama',
      ollama: {
        chat_model: 'qwen3-vl:4b-instruct',
        vlm_model: 'qwen3-vl:4b-instruct',
        num_gpu: 'auto',
        keep_alive: '30m',
        temperature: 0.0,
      },
      vlm: { backend: 'ollama', max_image_dim: 448, detail: 'low' },
      system2: {
        profile: 'local_first_hybrid',
        fast_provider: 'ollama',
        fast_model: 'qwen3-vl:4b-instruct',
      },
    },
  },
  {
    id: 'ollama:qwen3-vl:2b-instruct',
    label: 'Ollama · qwen3-vl:2b-instruct (本机轻量)',
    provider: 'ollama',
    model: 'qwen3-vl:2b-instruct',
    patch: {
      ai_provider: 'ollama',
      ollama: {
        chat_model: 'qwen3-vl:2b-instruct',
        vlm_model: 'qwen3-vl:2b-instruct',
        num_gpu: 'auto',
        keep_alive: '30m',
        temperature: 0.0,
      },
      vlm: { backend: 'ollama', max_image_dim: 448, detail: 'low' },
      system2: {
        profile: 'local_first_hybrid',
        fast_provider: 'ollama',
        fast_model: 'qwen3-vl:2b-instruct',
      },
    },
  },
  {
    id: 'ollama:qwen3-vl:8b-instruct',
    label: 'Ollama · qwen3-vl:8b-instruct (本机大参数)',
    provider: 'ollama',
    model: 'qwen3-vl:8b-instruct',
    patch: {
      ai_provider: 'ollama',
      ollama: {
        chat_model: 'qwen3-vl:8b-instruct',
        vlm_model: 'qwen3-vl:8b-instruct',
        num_gpu: 'auto',
        keep_alive: '30m',
        temperature: 0.0,
      },
      vlm: { backend: 'ollama', max_image_dim: 448, detail: 'low' },
      system2: {
        profile: 'local_first_hybrid',
        fast_provider: 'ollama',
        fast_model: 'qwen3-vl:8b-instruct',
      },
    },
  },
]

const SKU_SHORT_2: Record<'guoren' | 'nangua' | 'mahua', string> = {
  guoren: '果仁',
  nangua: '南瓜',
  mahua: '麻花',
}

const SKU_SHORT_EN: Record<'guoren' | 'nangua' | 'mahua', string> = {
  guoren: 'Macad.',
  nangua: 'Pumpk.',
  mahua: 'Twist',
}

type ThemeMode = 'light' | 'dark'
type UiLang = 'zh' | 'en'

interface EventLogEntry {
  id: string
  ts: string
  sev: 'info' | 's0' | 'ok' | 'err'
  text: string
}

interface ToolTraceCard {
  callId: string
  name: string
  status: 'running' | 'ok' | 'error'
  summary: string
  args?: unknown
  result?: Record<string, unknown>
}

interface ChatTurnMeta {
  provider?: string
  model?: string
  api?: string
  latencyMs?: number
  ttftMs?: number
  reactRounds?: number
  exitCondition?: string
  usage?: { input_tokens?: number; output_tokens?: number; reasoning_tokens?: number }
  fallbackUsed?: boolean
  fallbackReason?: string
  routeDegraded?: boolean
  routeDegradationReason?: string
}

interface WatchLoopLogEntry {
  ts: string
  icon: string
  text: string
  tone?: 'info' | 'hand' | 'ok'
}

interface ChatMessageItem {
  id: string
  role: 'user' | 'assistant' | 'event' | 'watch_loop'
  text: string
  reasoning?: string
  harnessSteps?: HarnessStepRecord[]
  ts: string
  streaming?: boolean
  tools?: ToolTraceCard[]
  meta?: ChatTurnMeta
  sev?: 'info' | 's0' | 'ok' | 'err'
  watchEntries?: WatchLoopLogEntry[]
  watchStatus?: 'watching' | 'woken' | 'stopped'
  watchTicks?: number
}

interface HealthSummary {
  keys?: Record<string, { ready?: boolean; source?: string }>
  ollama?: { online?: boolean; models?: string[] }
  config_status?: { config_file?: string; exists?: boolean; valid?: boolean; error?: string | null }
  active_pipeline?: {
    mode_id?: string
    mode_label?: string
    text_chat_llm?: { provider?: string; model?: string; location_label?: string }
    vision_vlm?: { provider?: string; model?: string }
  }
  opening_greetings?: Record<string, string>
}

function nowTimeStr(): string {
  return new Date().toTimeString().slice(0, 8)
}

function readInitialTheme(): ThemeMode {
  try {
    return window.localStorage.getItem('alice_debug_theme') === 'dark' ? 'dark' : 'light'
  } catch {
    return 'light'
  }
}

function readInitialUiLang(): UiLang {
  try {
    return window.localStorage.getItem('alice_console_lang') === 'en' ? 'en' : 'zh'
  } catch {
    return 'zh'
  }
}

function formatToolSummary(name: string, result: Record<string, unknown>): string {
  if (name === 'get_arm_pose_status') {
    const inRest = Boolean(result.in_rest_envelope)
    const delta = typeof result.max_rest_delta_deg === 'number' ? result.max_rest_delta_deg : 0
    return inRest ? `Rest 在位 (偏差 ${delta}°)` : `偏离 Rest (偏差 ${delta}°)`
  }
  if (name === 'return_arm_to_rest') {
    if (result.ok) {
      const phases = Array.isArray(result.phases_executed) ? result.phases_executed.join(' → ') : 'rest'
      const err = typeof result.max_rest_error_deg === 'number' ? ` · 误差 ${result.max_rest_error_deg}°` : ''
      return `轨迹 ${phases}${err}`
    }
    return String(result.message ?? result.error ?? result.reason ?? '回位被拦截')
  }
  if (name === 'inspect_sorting_station') {
    if (result.ok && result.inventory && typeof result.inventory === 'object') {
      const inv = result.inventory as Record<string, unknown>
      const unk =
        Array.isArray(inv.unknown_objects) && inv.unknown_objects.length > 0
          ? ` · 异物:${inv.unknown_objects.join(',')}`
          : ''
      return `绿垫 果${inv.guoren ?? 0}/南${inv.nangua ?? 0}/麻${inv.mahua ?? 0} · 仓 左${inv.bin_left ?? 0}/中${inv.bin_middle ?? 0}/右${inv.bin_right ?? 0}${unk}`
    }
    return String(result.error ?? result.reason ?? '扫描失败')
  }
  if (name === 'execute_vla_pick_and_place') {
    const label = String(result.name_zh ?? result.sku_id ?? '物料')
    const sr = String(result.stop_reason ?? '')
    const dur = typeof result.duration_s === 'number' ? ` · ${result.duration_s}s` : ''
    if (result.ok) {
      return `${label} → ${result.bin_label_zh ?? '归仓'} (${sr}${dur})`
    }
    return String(result.reason ?? result.error ?? `${label} 结束 (${sr || 'stopped'}${dur})`)
  }
  if (name === 'query_run_logs') {
    const scope = String(result.scope ?? 'recent_turns')
    const count = typeof result.count === 'number' ? result.count : Array.isArray(result.entries) ? result.entries.length : 0
    return `检索历史日志 (${scope}) · 命中 ${count} 条`
  }
  if (name === 'trigger_estop') return '持位急停已锁死'
  if (name === 'reset_estop') return '急停已解除'
  return String(result.reason ?? result.message ?? (result.ok ? '执行成功' : result.error ?? '执行失败'))
}

function formatProviderLabel(meta?: ChatTurnMeta): string {
  if (!meta?.provider) return ''
  if (meta.provider === 'core-harness') return 'Core Harness · 就绪'
  if (meta.provider === 'safety_fastpath' || meta.provider === 'harness_safety_fastpath') {
    return `急停快车道${meta.latencyMs ? ` · ${meta.latencyMs} ms` : ''}`
  }
  if (meta.provider === 'unavailable' || meta.provider === 'factory_offline_router') {
    const r = meta.fallbackReason ?? ''
    const low = r.toLowerCase()
    const latSuffix = meta.latencyMs && meta.latencyMs >= 100 ? ` · ${(meta.latencyMs / 1000).toFixed(1)}s` : ''
    if (
      low.includes('timeout') ||
      low.includes('connecterror') ||
      low.includes('proxy') ||
      low.includes('connection')
    ) {
      return `云端连接超时${r ? `（${r}）` : ''}${latSuffix}`
    }
    if (low.includes('api key') || low.includes('未配置') || low.includes('401') || low.includes('403')) {
      return `API 密钥未就绪${r ? `（${r}）` : ''}`
    }
    return `云端调用异常${r ? `（${r}）` : ''}${latSuffix}`
  }
  const prov =
    meta.provider === 'openai'
      ? 'OpenAI'
      : meta.provider === 'deepseek'
        ? 'DeepSeek'
        : meta.provider === 'ollama_native'
          ? 'Ollama'
          : meta.provider
  const model = meta.model ? ` ${meta.model}` : ''
  const reactTag =
    meta.reactRounds !== undefined || meta.exitCondition
      ? ` · ReAct ${meta.reactRounds ?? 1}R${meta.exitCondition ? ` (${meta.exitCondition})` : ''}`
      : ''
  const ms = meta.latencyMs ? ` · ${Math.round(meta.latencyMs)} ms` : ''
  const tok = meta.usage
    ? ` · in:${meta.usage.input_tokens ?? 0} cot:${meta.usage.reasoning_tokens ?? 0} out:${meta.usage.output_tokens ?? 0}`
    : ''
  const deg = meta.routeDegraded
    ? ` · ⚠ 已降级${meta.routeDegradationReason ? `(${meta.routeDegradationReason})` : ''}`
    : ''
  return `${prov}${model}${reactTag}${ms}${tok}${deg}`
}

export interface EngineeringConsoleProps {
  onSwitchTo3dFactory?: () => void
}

export function EngineeringConsole({ onSwitchTo3dFactory }: EngineeringConsoleProps = {}) {
  const [theme, setTheme] = useState<ThemeMode>(readInitialTheme)
  const [uiLang, setUiLang] = useState<UiLang>(readInitialUiLang)
  const [langSyncRev, setLangSyncRev] = useState<number>(0)
  const isEn = uiLang === 'en'
  const [activeTab, setActiveTab] = useState<DashboardTab>('cockpit')
  const [keyModalOpen, setKeyModalOpen] = useState<boolean>(false)
  const [expandedSteps, setExpandedSteps] = useState<Record<string, boolean>>({})
  const [safetyLevel, setSafetyLevel] = useState<SafetySupervisionLevel>('balanced')
  const [switchingSafetyLevel, setSwitchingSafetyLevel] = useState<boolean>(false)
  const [autoSortMode, setAutoSortMode] = useState<'off' | 'sorting' | 'watching'>('off')
  const [autoSortCycleCount, setAutoSortCycleCount] = useState<number>(0)
  const [ghostHintIdx, setGhostHintIdx] = useState<number>(0)

  // Minimalist Config-Driven Startup Gate (`PASS` vs `SHALL NOT PASS`)
  const [gateState, setGateState] = useState<GateVerdictState>('checking')
  const [configCheck, setConfigCheck] = useState<ConfigCheckResponse | null>(null)
  const [switchingModel, setSwitchingModel] = useState<boolean>(false)
  const [switchingPolicyId, setSwitchingPolicyId] = useState<string | null>(null)
  const [policySwitchError, setPolicySwitchError] = useState<string | null>(null)
  const [connectError, setConnectError] = useState<string | null>(null)
  const [disconnectNotice, setDisconnectNotice] = useState<string | null>(null)
  const [estopActionError, setEstopActionError] = useState<string | null>(null)
  const [warmupStage, setWarmupStage] = useState<WarmupStageInfo | null>(null)
  const startupCheckRanRef = useRef<boolean>(false)
  const autoEnteredRef = useRef<boolean>(false)

  const [snapshot, setSnapshot] = useState<StationSnapshot>({
    backend: 'lerobot-rollout',
    policy_id: 'smolvla-sort-en3-96ep-v2',
    policy_family: 'smolvla',
    worker_state: 'disconnected',
    worker_error: null,
    warmup_stage: null,
    estop_latched: false,
    estop_reason: null,
    avatar_mood: 'idle',
    arm_pose: DEFAULT_ARM_POSE,
    inventory: DEFAULT_INVENTORY,
    queue: [],
  })
  const [preflight, setPreflight] = useState<VlaPreflightResponse | null>(null)
  const [cameras, setCameras] = useState<CamerasListResponse | null>(null)
  const [health, setHealth] = useState<HealthSummary | null>(null)
  const [traces, setTraces] = useState<DebugTraceEntry[]>([])
  const [streamRev, setStreamRev] = useState<number>(1)
  const [wsConnected, setWsConnected] = useState<boolean>(false)
  const [passiveDisconnect, setPassiveDisconnect] = useState<PassiveDisconnectState>(INITIAL_PASSIVE_DISCONNECT)
  const [retryingConnection, setRetryingConnection] = useState<boolean>(false)
  const [expandedWatchCards, setExpandedWatchCards] = useState<Record<string, boolean>>({})
  const [busy, setBusy] = useState<string | null>(null)
  const [preflightOpen, setPreflightOpen] = useState<boolean>(false)
  const [logsOpen, setLogsOpen] = useState<boolean>(false)
  const [logs, setLogs] = useState<EventLogEntry[]>([])
  const [clearingCollisionLock, setClearingCollisionLock] = useState<boolean>(false)
  const [reactLoopHud, setReactLoopHud] = useState<ReactLoopHudState>({
    active: false,
    stage: 'idle',
    roundIdx: 0,
    worldVersion: 0,
    workspaceZone: 'ZONE_REST',
    handPresent: false,
    collisionHardLocked: false,
    estopLatched: false,
    workerState: 'disconnected',
    rates: { s2VlmHz: 0, s2SentinelHz: 0, s1VlaHz: 0, s0EstopMs: 1.0 },
  })

  // Right-side Chatbot -> Harness -> ReAct state (per-session ID shared with 3D GUI via sessionStorage!)
  const [sessionId, setSessionId] = useState<string>(() => getOrCreateActiveSessionId())
  const [contextState, setContextState] = useState<ConversationContextState | null>(null)
  const [chatInput, setChatInput] = useState<string>('')
  const [isStreaming, setIsStreaming] = useState<boolean>(false)
  const [expandedCot, setExpandedCot] = useState<Record<string, boolean>>({})
  const [expandedToolJson, setExpandedToolJson] = useState<Record<string, boolean>>({})
  const [messages, setMessages] = useState<ChatMessageItem[]>([
    {
      id: 'welcome-init',
      role: 'assistant',
      text: readInitialUiLang() === 'en' ? DEFAULT_GREETING_EN : DEFAULT_GREETING_ZH,
      ts: nowTimeStr(),
      meta: { provider: 'core-harness', model: 'opening' },
    },
  ])

  const chatScrollRef = useRef<HTMLDivElement | null>(null)
  const chatFrozenBodyRef = useRef<HTMLDivElement | null>(null)
  const estopOverlayCardRef = useRef<HTMLDivElement | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const preflightPopoverRef = useRef<HTMLDivElement | null>(null)
  const autoSortModeRef = useRef<'off' | 'sorting' | 'watching'>('off')
  autoSortModeRef.current = autoSortMode
  const isStreamingRef = useRef<boolean>(false)
  isStreamingRef.current = isStreaming
  const snapshotRef = useRef<StationSnapshot>(snapshot)
  snapshotRef.current = snapshot
  const handPresentRef = useRef<boolean>(false)
  handPresentRef.current = reactLoopHud.handPresent
  const collisionLockedRef = useRef<boolean>(false)
  collisionLockedRef.current = Boolean(snapshot.collision_hard_locked) || reactLoopHud.collisionHardLocked
  const autoSortDebounceRef = useRef<number | null>(null)
  const handClearBackupTimerRef = useRef<number | null>(null)
  const autoSortCooldownUntilRef = useRef<number>(0)
  const quietInspectInFlightRef = useRef<boolean>(false)
  const activeWatchCardIdRef = useRef<string | null>(null)
  const wasWsConnectedRef = useRef<boolean>(false)
  const wsGraceTimerRef = useRef<number | null>(null)
  const wsRetryCountRef = useRef<number>(0)
  const triggerAutoSortCycleRef = useRef<(reason: string) => void>(() => undefined)
  const runQuietWatchInspectRef = useRef<(reason: string) => void>(() => undefined)
  const appendWatchLogRef = useRef<
    (icon: string, text: string, opts?: { tone?: WatchLoopLogEntry['tone']; status?: 'watching' | 'woken' | 'stopped'; incTick?: boolean }) => void
  >(() => undefined)
  const stopAutoSortRef = useRef<(reason: string, opts?: { cancelTurn?: boolean; silent?: boolean }) => void>(
    () => undefined,
  )
  const topImgRef = useRef<HTMLImageElement | null>(null)
  const wristImgRef = useRef<HTMLImageElement | null>(null)
  const mainImgRef = useRef<HTMLImageElement | null>(null)
  const camWsRef = useRef<WebSocket | null>(null)
  const workerStateRef = useRef<StationSnapshot['worker_state']>(snapshot.worker_state)
  workerStateRef.current = snapshot.worker_state
  const camUrlRefs = useRef<Record<'top' | 'wrist' | 'main', string | null>>({
    top: null,
    wrist: null,
    main: null,
  })

  const toggleTheme = () => {
    setTheme((prev) => {
      const next: ThemeMode = prev === 'light' ? 'dark' : 'light'
      try {
        window.localStorage.setItem('alice_debug_theme', next)
      } catch {
        /* ignore */
      }
      return next
    })
  }

  const toggleUiLang = useCallback(async () => {
    const next: UiLang = uiLang === 'zh' ? 'en' : 'zh'
    setUiLang(next)
    try {
      window.localStorage.setItem('alice_console_lang', next)
    } catch {
      /* ignore */
    }
    const langCode = next === 'en' ? 'en-US' : 'zh-CN'
    const nextGreeting =
      health?.opening_greetings?.[langCode] ?? (next === 'en' ? DEFAULT_GREETING_EN : DEFAULT_GREETING_ZH)
    setMessages((prev) =>
      prev.length === 1 && prev[0].id.startsWith('welcome-') ? [{ ...prev[0], text: nextGreeting }] : prev,
    )
    try {
      await fetch('/api/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ language: langCode }),
      })
      setLangSyncRev((v) => v + 1)
    } catch {
      /* ignore */
    }
  }, [health?.opening_greetings, uiLang])

  useEffect(() => {
    let hasLocalLang = false
    try {
      hasLocalLang = Boolean(window.localStorage.getItem('alice_console_lang'))
    } catch {
      hasLocalLang = false
    }
    void fetch('/api/settings')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!hasLocalLang) {
          const lang = data?.settings?.language
          if (lang === 'en-US') setUiLang('en')
          else if (lang === 'zh-CN') setUiLang('zh')
        }
        const lvl = normalizeSafetyLevel(data?.settings?.system2?.safety_level)
        if (lvl) {
          setSafetyLevel(lvl)
          setReactLoopHud((prev) => ({ ...prev, safetyLevel: lvl }))
        }
      })
      .catch(() => undefined)
  }, [])

  const pushLog = useCallback((sev: EventLogEntry['sev'], text: string) => {
    setLogs((prev) => [{ id: `${Date.now()}-${Math.random()}`, ts: nowTimeStr(), sev, text }, ...prev].slice(0, 100))
  }, [])

  const pushChatEvent = useCallback((sev: EventLogEntry['sev'], text: string) => {
    setMessages((prev) =>
      [...prev, { id: `ev-${Date.now()}-${Math.random()}`, role: 'event' as const, sev, text, ts: nowTimeStr() }].slice(-100),
    )
  }, [])

  useEffect(() => {
    const el = chatScrollRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [messages])

  useEffect(() => {
    if (!preflightOpen) return
    const onDocClick = (e: MouseEvent) => {
      if (preflightOpen && preflightPopoverRef.current && !preflightPopoverRef.current.contains(e.target as Node)) {
        setPreflightOpen(false)
      }
    }
    document.addEventListener('mousedown', onDocClick)
    return () => document.removeEventListener('mousedown', onDocClick)
  }, [preflightOpen])

  const refreshTraces = useCallback(async () => {
    try {
      const r = await fetch('/api/harness/traces?limit=150')
      if (r.ok) {
        const d = (await r.json()) as { entries?: DebugTraceEntry[] }
        if (Array.isArray(d.entries)) setTraces(d.entries)
      }
    } catch {
      /* offline */
    }
  }, [])

  const clearTraces = useCallback(async () => {
    await fetch('/api/harness/traces', { method: 'DELETE' }).catch(() => undefined)
    setTraces([])
  }, [])

  // Hydrate shared station-01 conversation history so every 3D GUI text/voice turn is immediately visible in Debug
  useEffect(() => {
    let cancelled = false
    void fetch(`/api/conversation/${encodeURIComponent(sessionId)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then(
        (
          data: {
            events?: Array<{
              seq?: number
              source?: string
              role?: string
              event_type?: string
              text?: string
              timestamp_iso?: string
            }>
          } | null,
        ) => {
          if (cancelled || !data?.events?.length) return
          const hydrated: ChatMessageItem[] = []
          for (const ev of data.events) {
            if (
              (ev.role === 'user' || ev.role === 'assistant') &&
              (ev.event_type === 'message' || ev.event_type === 'proactive') &&
              ev.text?.trim()
            ) {
              const d = ev.timestamp_iso ? new Date(ev.timestamp_iso) : new Date()
              const ts = Number.isNaN(d.getTime())
                ? nowTimeStr()
                : d.toLocaleTimeString('zh-CN', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' })
              hydrated.push({
                id: `shared-${ev.seq ?? hydrated.length}`,
                role: ev.role === 'user' ? 'user' : 'assistant',
                text: ev.text.trim(),
                ts,
                meta: ev.role === 'assistant' ? { provider: ev.source || 'shared-session' } : undefined,
              })
            }
          }
          if (hydrated.length > 0) {
            setMessages(hydrated)
          }
        },
      )
      .catch(() => undefined)
    return () => {
      cancelled = true
    }
  }, [sessionId])

  const refreshMeta = useCallback(async () => {
    try {
      const [pfRes, camRes, healthRes] = await Promise.all([
        fetch('/api/vla/preflight'),
        fetch('/api/cameras'),
        fetch('/api/health'),
      ])
      if (pfRes.ok) {
        setPreflight((await pfRes.json()) as VlaPreflightResponse)
      }
      if (camRes.ok) {
        setCameras((await camRes.json()) as CamerasListResponse)
      }
      if (healthRes.ok) {
        const hData = (await healthRes.json()) as HealthSummary
        setHealth(hData)
        const langKey = uiLang === 'en' ? 'en-US' : 'zh-CN'
        const greeting = hData.opening_greetings?.[langKey]
        if (greeting) {
          setMessages((prev) =>
            prev.length === 1 && prev[0].id === 'welcome-init' ? [{ ...prev[0], text: greeting }] : prev,
          )
        }
      }
    } catch {
      /* offline */
    }
  }, [uiLang])

  useEffect(() => {
    void refreshMeta()
    void refreshTraces()
    let ws: WebSocket | null = null
    let closed = false
    const connectWs = () => {
      if (closed) return
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      ws = new WebSocket(`${proto}//${window.location.host}/ws/state?role=debug`)
      ws.onopen = () => {
        const wasOffline = wasWsConnectedRef.current
        wasWsConnectedRef.current = true
        wsRetryCountRef.current = 0
        if (wsGraceTimerRef.current !== null) {
          window.clearTimeout(wsGraceTimerRef.current)
          wsGraceTimerRef.current = null
        }
        setWsConnected(true)
        setPassiveDisconnect(INITIAL_PASSIVE_DISCONNECT)
        pushLog('ok', wasOffline ? 'WS /ws/state reconnected' : 'WS /ws/state connected')
        if (wasOffline) {
          pushChatEvent('ok', '✅ 已重新连接至后端服务，正在同步最新机械臂状态')
          void refreshMeta()
        }
      }
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data)
          if (msg.type === 'react_loop_state') {
            const st = String(msg.stage ?? 'idle')
            const validStage: ReactLoopStage =
              st === 'observe' || st === 'think' || st === 'act' || st === 'supervise' ? st : 'idle'
            const rObj = (msg.rates && typeof msg.rates === 'object' ? msg.rates : {}) as Record<string, unknown>
            const wsSafety = normalizeSafetyLevel(msg.safety_level)
            if (wsSafety) setSafetyLevel(wsSafety)
            setReactLoopHud((prev) => ({
              ...prev,
              active: Boolean(msg.active),
              stage: validStage,
              roundIdx: typeof msg.round_idx === 'number' ? msg.round_idx : prev.roundIdx,
              provider: typeof msg.provider === 'string' && msg.provider ? msg.provider : prev.provider,
              model: typeof msg.model === 'string' && msg.model ? msg.model : prev.model,
              note: typeof msg.note === 'string' ? msg.note : prev.note,
              safetyLevel: wsSafety ?? prev.safetyLevel,
              degraded: typeof msg.degraded === 'boolean' ? msg.degraded : prev.degraded,
              degradationReason:
                typeof msg.degradation_reason === 'string' ? msg.degradation_reason : prev.degradationReason,
              worldVersion: typeof msg.world_version === 'number' ? msg.world_version : prev.worldVersion,
              workspaceZone: typeof msg.workspace_zone === 'string' ? msg.workspace_zone : prev.workspaceZone,
              handPresent: Boolean(msg.hand_present),
              collisionHardLocked: Boolean(msg.collision_hard_locked),
              estopLatched: Boolean(msg.estop_latched),
              workerState: typeof msg.worker_state === 'string' ? msg.worker_state : prev.workerState,
              rates: {
                s2VlmHz: typeof rObj.s2_vlm_hz === 'number' ? rObj.s2_vlm_hz : prev.rates.s2VlmHz,
                s2SentinelHz: typeof rObj.s2_sentinel_hz === 'number' ? rObj.s2_sentinel_hz : prev.rates.s2SentinelHz,
                s1VlaHz: typeof rObj.s1_vla_hz === 'number' ? rObj.s1_vla_hz : prev.rates.s1VlaHz,
                s0EstopMs: typeof rObj.s0_estop_ms === 'number' ? rObj.s0_estop_ms : prev.rates.s0EstopMs,
              },
            }))
            return
          }
          if (msg.type === 'human_help_required') {
            setReactLoopHud((prev) => ({ ...prev, collisionHardLocked: true }))
            stopAutoSortRef.current('collision_hard_locked', { cancelTurn: false, silent: true })
            const line = `🛑 物理碰撞/卡阻原地锁止（${msg.anomaly_class ?? 'COLLISION_OR_JAM'}）：绝不自动松爪，请人工介入协助！`
            pushLog('err', `[SAFETY] ${line}`)
            pushChatEvent('err', line)
            return
          }
          if (msg.type === 'collision_lock_cleared') {
            const ws = (msg.world_state && typeof msg.world_state === 'object' ? msg.world_state : null) as Record<
              string,
              unknown
            > | null
            setReactLoopHud((prev) => ({
              ...prev,
              collisionHardLocked: false,
              worldVersion: typeof ws?.world_version === 'number' ? ws.world_version : prev.worldVersion,
            }))
            if (msg.snapshot) {
              setSnapshot((prev) => ({ ...prev, ...msg.snapshot }))
            }
            pushLog('ok', `[SAFETY] 碰撞硬锁已由人工排查解除 (${msg.reason ?? 'operator'})`)
            pushChatEvent('ok', '🔓 物理碰撞硬锁已解除，机械臂恢复可调度状态')
            return
          }
          if (msg.type === 'world_event') {
            const ws = (msg.world_state && typeof msg.world_state === 'object' ? msg.world_state : null) as Record<
              string,
              unknown
            > | null
            const sentinel = (ws?.sentinel && typeof ws.sentinel === 'object' ? ws.sentinel : null) as Record<
              string,
              unknown
            > | null
            const evObj = (msg.event && typeof msg.event === 'object' ? msg.event : null) as Record<
              string,
              unknown
            > | null
            const wsSafety = normalizeSafetyLevel(ws?.safety_level)
            if (wsSafety) setSafetyLevel(wsSafety)
            setReactLoopHud((prev) => ({
              ...prev,
              safetyLevel: wsSafety ?? prev.safetyLevel,
              worldVersion:
                typeof msg.world_version === 'number'
                  ? msg.world_version
                  : typeof ws?.world_version === 'number'
                    ? ws.world_version
                    : prev.worldVersion,
              workspaceZone: typeof ws?.workspace_zone === 'string' ? ws.workspace_zone : prev.workspaceZone,
              handPresent: typeof ws?.hand_present === 'boolean' ? ws.hand_present : prev.handPresent,
              collisionHardLocked:
                typeof ws?.collision_hard_locked === 'boolean' ? ws.collision_hard_locked : prev.collisionHardLocked,
              rates: {
                ...prev.rates,
                s2SentinelHz:
                  typeof sentinel?.sentinel_hz === 'number' ? sentinel.sentinel_hz : prev.rates.s2SentinelHz,
              },
            }))
            // Continuous Auto Sorting Mode: full hand-feeding + mat-change + settle wakeup loop
            const evType = String(evObj?.event_type ?? '')
            const handNow = typeof ws?.hand_present === 'boolean' ? ws.hand_present : handPresentRef.current
            const lockedNow =
              typeof ws?.collision_hard_locked === 'boolean' ? ws.collision_hard_locked : collisionLockedRef.current
            if (autoSortModeRef.current === 'watching' && !snapshotRef.current.estop_latched && !lockedNow) {
              if (evType === 'HUMAN_INTRUSION_DETECTED') {
                if (autoSortDebounceRef.current !== null) {
                  window.clearTimeout(autoSortDebounceRef.current)
                  autoSortDebounceRef.current = null
                }
                if (handClearBackupTimerRef.current !== null) {
                  window.clearTimeout(handClearBackupTimerRef.current)
                  handClearBackupTimerRef.current = null
                }
                appendWatchLogRef.current(
                  '🖐',
                  '哨兵感知人手伸入绿垫放料，机械臂在 Rest 安全避让等待…',
                  { tone: 'hand', status: 'watching' },
                )
              } else if (evType === 'HUMAN_CLEARED') {
                appendWatchLogRef.current(
                  '✅',
                  '人手已离开绿垫，等待画面稳定并检测新料…',
                  { tone: 'ok', status: 'watching' },
                )
                // Backup quiet VLM check 900ms after hand withdraws in case subtle item diff < 0.055
                if (handClearBackupTimerRef.current !== null) {
                  window.clearTimeout(handClearBackupTimerRef.current)
                }
                handClearBackupTimerRef.current = window.setTimeout(() => {
                  handClearBackupTimerRef.current = null
                  if (autoSortModeRef.current === 'watching' && !isStreamingRef.current && !handPresentRef.current) {
                    runQuietWatchInspectRef.current('hand_cleared_confirm')
                  }
                }, 900)
              } else if (evType === 'MAT_CHANGED_SETTLED' && !isStreamingRef.current && !handNow) {
                if (handClearBackupTimerRef.current !== null) {
                  window.clearTimeout(handClearBackupTimerRef.current)
                  handClearBackupTimerRef.current = null
                }
                const evPayload = (evObj?.payload && typeof evObj.payload === 'object' ? evObj.payload : null) as Record<
                  string,
                  unknown
                > | null
                const diffNum = typeof evPayload?.mat_diff_score === 'number' ? evPayload.mat_diff_score : null
                appendWatchLogRef.current(
                  '🎯',
                  `台面变化已静止稳定${diffNum !== null ? `（diff=${diffNum.toFixed(2)}）` : ''} → 立即唤醒 System-2 分拣！`,
                  { tone: 'ok', status: 'woken' },
                )
                if (autoSortDebounceRef.current !== null) {
                  window.clearTimeout(autoSortDebounceRef.current)
                }
                autoSortDebounceRef.current = window.setTimeout(() => {
                  autoSortDebounceRef.current = null
                  triggerAutoSortCycleRef.current('mat_changed_settled')
                }, 350)
              }
            }
            return
          }
          if (msg.type === 'station_agent_step' && msg.step && typeof msg.step === 'object') {
            const stepObj = msg.step as Record<string, unknown>
            const st = String(stepObj.stage ?? '')
            const hudStage: ReactLoopStage =
              st === 'vlm_observe' ? 'supervise' : st === 'tool_call' ? 'act' : st === 'llm_think' ? 'think' : 'observe'
            setReactLoopHud((prev) => ({
              ...prev,
              active: true,
              stage: hudStage,
              note: typeof stepObj.detail === 'string' ? stepObj.detail : prev.note,
            }))
            pushLog('info', `[S2 Step] ${String(stepObj.label ?? st)} · ${String(stepObj.detail ?? '').slice(0, 120)}`)
            return
          }
          if (msg.type === 'trace_recorded' && msg.entry) {
            setTraces((prev) => {
              const next = [msg.entry as DebugTraceEntry, ...prev.filter((t) => t.id !== msg.entry.id)]
              return next.slice(0, 200)
            })
            return
          }
          if (msg.type === 'worker_warmup_stage' && msg.warmup_stage) {
            setWarmupStage(msg.warmup_stage as WarmupStageInfo)
            return
          }
          if (msg.type === 'snapshot') {
            setSnapshot((prev) => ({ ...prev, ...msg }))
            if (msg.warmup_stage !== undefined) {
              setWarmupStage(msg.warmup_stage as WarmupStageInfo | null)
            }
            if (msg.world_state && typeof msg.world_state === 'object') {
              const ws = msg.world_state as Record<string, unknown>
              const sent = (ws.sentinel && typeof ws.sentinel === 'object' ? ws.sentinel : null) as Record<
                string,
                unknown
              > | null
              const wsSafety = normalizeSafetyLevel(ws.safety_level)
              if (wsSafety) setSafetyLevel(wsSafety)
              setReactLoopHud((prev) => ({
                ...prev,
                safetyLevel: wsSafety ?? prev.safetyLevel,
                worldVersion: typeof ws.world_version === 'number' ? ws.world_version : prev.worldVersion,
                workspaceZone: typeof ws.workspace_zone === 'string' ? ws.workspace_zone : prev.workspaceZone,
                handPresent: typeof ws.hand_present === 'boolean' ? ws.hand_present : prev.handPresent,
                collisionHardLocked: Boolean(ws.collision_hard_locked ?? msg.collision_hard_locked),
                rates: {
                  ...prev.rates,
                  s2SentinelHz: typeof sent?.sentinel_hz === 'number' ? sent.sentinel_hz : prev.rates.s2SentinelHz,
                },
              }))
            }
          } else if (msg.snapshot) {
            setSnapshot((prev) => ({ ...prev, ...msg.snapshot }))
            if (msg.snapshot.warmup_stage !== undefined) {
              setWarmupStage(msg.snapshot.warmup_stage as WarmupStageInfo | null)
            }
            if (msg.snapshot.world_state && typeof msg.snapshot.world_state === 'object') {
              const ws = msg.snapshot.world_state as Record<string, unknown>
              setReactLoopHud((prev) => ({
                ...prev,
                worldVersion: typeof ws.world_version === 'number' ? ws.world_version : prev.worldVersion,
                workspaceZone: typeof ws.workspace_zone === 'string' ? ws.workspace_zone : prev.workspaceZone,
                handPresent: typeof ws.hand_present === 'boolean' ? ws.hand_present : prev.handPresent,
                collisionHardLocked: Boolean(ws.collision_hard_locked ?? msg.snapshot.collision_hard_locked),
              }))
            }
          } else if (msg.type === 'arm_pose' && msg.arm_pose) {
            setSnapshot((prev) => ({ ...prev, arm_pose: msg.arm_pose }))
          } else if (msg.type === 'inventory_updated' && msg.inventory) {
            setSnapshot((prev) => ({ ...prev, inventory: msg.inventory }))
          }

          if (msg.type === 'retract_started') {
            const line = `System 0 安全归位启动（reason=${msg.reason ?? 'operator'}）`
            pushLog('s0', `[System 0] ${line}`)
            pushChatEvent('s0', line)
          } else if (msg.type === 'retract_completed') {
            const phases = Array.isArray(msg.phases_executed) ? msg.phases_executed.join(' → ') : 'rest'
            const line = `System 0 已回到 Rest（${phases}，误差 ${msg.max_rest_error_deg ?? 0}°）`
            pushLog(msg.reached_rest ? 'ok' : 'err', `[System 0] ${line}`)
            pushChatEvent(msg.reached_rest ? 'ok' : 'err', line)
          } else if (msg.type === 'estop_latched') {
            stopAutoSortRef.current('estop_latched', { cancelTurn: false, silent: true })
            setSnapshot((prev) => applyEstopLatchSnapshot(prev, String(msg.reason ?? 'E-Stop')))
            pushLog('err', `[E-STOP] LATCHED (${msg.reason ?? 'operator'}) · torque held in place`)
            pushChatEvent('err', `持位急停 E-Stop 已锁死（${msg.reason ?? 'operator'}），右侧对话框已冻结`)
          } else if (msg.type === 'estop_cleared') {
            const releasedByDisconnect = Boolean(msg.torque_released || msg.snapshot?.worker_state === 'disconnected')
            if (releasedByDisconnect) {
              stopAutoSortRef.current('disconnect', { cancelTurn: false, silent: true })
            }
            setSnapshot((prev) =>
              releasedByDisconnect
                ? applyDisconnectToGateSnapshot(prev, msg.snapshot)
                : applyEstopResumeSnapshot(prev, msg.snapshot),
            )
            if (releasedByDisconnect) {
              pushLog('info', `[E-STOP] Cleared via disconnect (${msg.reason ?? 'disconnect'}) · torque released`)
              pushChatEvent('info', '已断开连接并释放电机力矩（卸力），急停锁已清除')
            } else {
              pushLog('ok', '[E-STOP] Cleared -> ready')
              pushChatEvent('ok', '急停已解除，右侧对话框已恢复，真机待命')
            }
          } else if (msg.type === 'vla_worker_state') {
            if (msg.worker_state !== 'warming_up') {
              setWarmupStage(null)
            }
            if (msg.worker_state === 'disconnected' || msg.worker_state === 'fault') {
              stopAutoSortRef.current(`worker_${msg.worker_state}`, { cancelTurn: false, silent: true })
            }
            if (msg.worker_state === 'fault' && isRealWorkerConnected(workerStateRef.current)) {
              setPassiveDisconnect({
                active: true,
                dismissed: false,
                kind: 'worker_fault',
                reason: String(msg.worker_error ?? 'SO-101 硬件控制进程异常退出'),
                sinceTs: nowTimeStr(),
                retryCount: 0,
              })
            }
            pushLog('info', `[Worker] state -> ${msg.worker_state}${msg.worker_error ? ` (${msg.worker_error})` : ''}`)
            void refreshMeta()
          } else if (msg.type === 'policy_switched') {
            const line =
              msg.mode === 'hot_switched'
                ? `VLA 策略已零掉臂热切换至 ${msg.policy_id} (${msg.policy_family}) · 持位待命`
                : `默认 VLA 策略已切换为 ${msg.policy_id} (${msg.policy_family})`
            pushLog('ok', `[Policy] ${line}`)
            pushChatEvent('ok', line)
            void refreshMeta()
          } else if (msg.type === 'item_completed') {
            const line = `单步 VLA 抓放完成：${msg.item?.label_zh ?? ''}（${msg.item?.stop_reason ?? 'early_stop_rest'}）`
            pushLog('ok', `[VLA] ${line}`)
            pushChatEvent('ok', line)
          }
        } catch {
          /* ignore */
        }
      }
      ws.onclose = () => {
        setWsConnected(false)
        if (wasWsConnectedRef.current && !closed) {
          wsRetryCountRef.current += 1
          const nextAttempt = wsRetryCountRef.current
          setPassiveDisconnect((prev) => (prev.active ? { ...prev, retryCount: nextAttempt } : prev))
          if (wsGraceTimerRef.current === null) {
            wsGraceTimerRef.current = window.setTimeout(() => {
              wsGraceTimerRef.current = null
              stopAutoSortRef.current('backend_ws_disconnected', { cancelTurn: false, silent: true })
              abortRef.current?.abort()
              setPreflightOpen(false)
              setPassiveDisconnect((prev) =>
                prev.active
                  ? { ...prev, retryCount: wsRetryCountRef.current }
                  : {
                      active: true,
                      dismissed: false,
                      kind: 'backend_ws',
                      reason: '后端服务或 WebSocket 通道 (/ws/state) 已中断（如终端已关闭程序）',
                      sinceTs: nowTimeStr(),
                      retryCount: wsRetryCountRef.current,
                    },
              )
            }, 2200)
          }
        }
        if (!closed) setTimeout(connectWs, 1500)
      }
    }
    connectWs()
    return () => {
      closed = true
      if (wsGraceTimerRef.current !== null) {
        window.clearTimeout(wsGraceTimerRef.current)
        wsGraceTimerRef.current = null
      }
      ws?.close()
    }
  }, [pushChatEvent, pushLog, refreshMeta, refreshTraces])

  // Auto-freeze right-side dialog state whenever E-Stop latches (including keyboard inertness & overlay focus)
  useEffect(() => {
    const bodyEl = chatFrozenBodyRef.current as (HTMLDivElement & { inert?: boolean }) | null
    if (bodyEl) {
      bodyEl.inert = Boolean(snapshot.estop_latched)
    }
    if (snapshot.estop_latched) {
      stopAutoSortRef.current('estop_latched', { cancelTurn: false, silent: true })
      abortRef.current?.abort()
      window.requestAnimationFrame(() => {
        estopOverlayCardRef.current?.focus()
      })
    } else {
      setEstopActionError(null)
    }
  }, [snapshot.estop_latched])

  // Global Esc shortcut: close open popovers/modals first; otherwise privileged <1 ms hold-position E-Stop
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (keyModalOpen) {
          setKeyModalOpen(false)
          return
        }
        if (preflightOpen) {
          setPreflightOpen(false)
          return
        }
        if (
          !shouldTriggerEscEstop({
            keyModalOpen,
            actionsMenuOpen: false,
            preflightOpen,
            hasOpenDialog: Boolean(document.querySelector('[role="dialog"]')),
            workerState: snapshot.worker_state,
            estopLatched: snapshot.estop_latched,
          })
        ) {
          return
        }
        stopAutoSortRef.current('keyboard_esc', { cancelTurn: false, silent: true })
        abortRef.current?.abort()
        void fetch('/api/estop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'keyboard_esc' }),
        })
          .then((r) => (r.ok ? r.json() : null))
          .then((data) => {
            if (data?.ok) {
              setSnapshot((prev) => applyEstopLatchSnapshot(prev, String(data.reason ?? 'keyboard_esc')))
            }
          })
          .catch(() => undefined)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [keyModalOpen, preflightOpen, snapshot.estop_latched, snapshot.worker_state])

  const connectRealHardware = useCallback(async () => {
    setBusy('connect_hw')
    setConnectError(null)
    setDisconnectNotice(null)
    setEstopActionError(null)
    setWarmupStage({ step: 1, total: 4, label: '正在准备独占串口与双摄租约…' })
    try {
      const r = await fetch('/api/vla/connect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dry_sim_worker: false }),
      })
      const data = await r.json()
      if (!data.ok) {
        const msg = String(data.error ?? '真机连接失败')
        setConnectError(msg)
        pushLog('err', `Connect failed: ${msg}`)
        pushChatEvent('err', `启动真机失败：${msg}`)
      } else {
        if (data.snapshot) {
          setSnapshot((prev) => ({ ...prev, ...data.snapshot }))
        }
        setStreamRev((v) => v + 1)
        const activePol = data.snapshot?.policy_id ?? snapshot.policy_id
        const msg = `SO-101 真机驱动已接管且 ${activePol} 已载入 GPU 持位待命！现在可通过对话或「🤖 自动分拣模式」启动 ReAct 闭环分拣。`
        pushLog('ok', msg)
        pushChatEvent('ok', msg)
      }
    } catch (err) {
      setConnectError(`连接请求失败：${String(err)}`)
    } finally {
      setBusy(null)
      setWarmupStage(null)
      await refreshMeta()
    }
  }, [pushChatEvent, pushLog, refreshMeta])

  const runStartupConfigCheck = useCallback(
    async (opts?: { skipAutoEnter?: boolean }) => {
      setGateState('checking')
      setConnectError(null)
      try {
        const r = await fetch('/api/config/check', { method: 'POST' })
        const data = (await r.json()) as ConfigCheckResponse
        setConfigCheck(data)
        const cfgSafety = normalizeSafetyLevel(data.active_summary?.safety_level)
        if (cfgSafety) {
          setSafetyLevel(cfgSafety)
          setReactLoopHud((prev) => ({ ...prev, safetyLevel: cfgSafety }))
        }
        if (data.preflight) {
          setPreflight(data.preflight)
        }
        await refreshMeta()
        if (data.verdict === 'PASS') {
          setGateState('pass')
          pushLog(
            'ok',
            `[Config PASS] ${data.active_summary.ai_provider} · ${data.active_summary.ai_model} (${data.passed_count}/${data.total_count})`,
          )
          if (
            shouldAutoEnterOnGatePass({
              autoEnterConfig: Boolean(data.active_summary.auto_enter_on_pass),
              alreadyAutoEntered: autoEnteredRef.current,
              skipAutoEnter: opts?.skipAutoEnter,
            })
          ) {
            autoEnteredRef.current = true
            void connectRealHardware()
          }
        } else {
          setGateState('shall_not_pass')
          pushLog('err', `[SHALL NOT PASS] ${data.failed_items.map((x) => x.label_zh).join(' | ')}`)
        }
      } catch (err) {
        setGateState('shall_not_pass')
        setConfigCheck({
          ok: false,
          verdict: 'SHALL_NOT_PASS',
          passed_count: 0,
          total_count: 1,
          failed_items: [
            {
              key: 'backend_unreachable',
              label_zh: '后端网关连通性 (/api/config/check)',
              config_field: 'backend service',
              current_value: String(err),
              fix_hint_zh: '请确认后端 uvicorn 进程在线后点击「重新检查 config.yaml」。',
              ok: false,
              required: true,
            },
          ],
          all_items: [],
          config_status: { config_file: 'config/config.yaml', exists: false, valid: false, error: String(err) },
          preflight: preflight as VlaPreflightResponse,
          worker_state: 'disconnected',
          active_summary: {
            config_file: 'config/config.yaml',
            auto_enter_on_pass: false,
            ai_provider: 'unknown',
            ai_model: 'unknown',
            reasoning_effort: 'low',
            policy_id: 'smolvla-sort-en3-96ep-v2',
            max_duration_s: 20,
            stop_on_rest: true,
            slice_timeout_s: 20,
            follower_port: '',
            top_camera: '',
            wrist_camera: '',
            main_camera: '',
          },
        })
      }
    },
    [connectRealHardware, preflight, pushLog, refreshMeta],
  )

  useEffect(() => {
    if (startupCheckRanRef.current) return
    startupCheckRanRef.current = true
    void runStartupConfigCheck()
  }, [runStartupConfigCheck])

  const handleClearCollisionLock = useCallback(async () => {
    setClearingCollisionLock(true)
    try {
      const r = await fetch('/api/vla/collision-lock/clear', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason: 'operator_console_inspected_and_cleared' }),
      })
      const data = await r.json().catch(() => ({}))
      if (r.ok && data?.ok !== false) {
        setReactLoopHud((prev) => ({ ...prev, collisionHardLocked: false }))
        if (data?.snapshot) {
          setSnapshot((prev) => ({ ...prev, ...data.snapshot }))
        }
        pushLog('ok', '[SAFETY] 碰撞硬锁已解除 (POST /api/vla/collision-lock/clear)')
      } else {
        pushLog('err', `[SAFETY] 解除碰撞硬锁失败: ${String(data?.error ?? `HTTP ${r.status}`)}`)
      }
    } catch (err) {
      pushLog('err', `[SAFETY] 解除碰撞硬锁请求异常: ${String(err)}`)
    } finally {
      setClearingCollisionLock(false)
    }
  }, [pushLog])

  const refreshContextState = useCallback(
    async (sid?: string) => {
      const targetSid = sid || sessionId
      if (!targetSid) return
      try {
        const r = await fetch(`/api/conversation/${encodeURIComponent(targetSid)}/context`)
        if (!r.ok) return
        const data = (await r.json()) as ConversationContextState
        if (data && data.ok) {
          setContextState(data)
        }
      } catch {
        /* ignore transient poll error */
      }
    },
    [sessionId],
  )

  useEffect(() => {
    void refreshContextState(sessionId)
  }, [langSyncRev, refreshContextState, sessionId])

  const handleCompactContext = useCallback(async () => {
    try {
      const r = await fetch(`/api/conversation/${encodeURIComponent(sessionId)}/compact`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ keep_recent_messages: 2, reason: 'manual_ui_panel' }),
      })
      if (!r.ok) return
      const data = await r.json()
      if (data?.context_state) {
        setContextState(data.context_state as ConversationContextState)
      } else {
        await refreshContextState(sessionId)
      }
      pushLog(
        'ok',
        data?.compacted
          ? `[Context] 已压缩跨轮记忆（折叠 ${data.dropped_messages ?? 0} 条）`
          : '[Context] 当前无需压缩或处于无记忆模式',
      )
    } catch (err) {
      pushLog('err', `手动压缩上下文失败：${String(err)}`)
    }
  }, [pushLog, refreshContextState, sessionId])

  const handleChangeMemoryMode = useCallback(
    async (nextMode: MemoryMode) => {
      try {
        const r = await fetch('/api/settings', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ system2: { memory_mode: nextMode } }),
        })
        if (!r.ok) {
          pushLog('err', `切换记忆模式失败 (HTTP ${r.status})`)
          return
        }
        await refreshContextState(sessionId)
        pushLog('ok', `[Context] 记忆模式已切换 → ${nextMode} (已写入 config.yaml)`)
      } catch (err) {
        pushLog('err', `切换记忆模式异常：${String(err)}`)
      }
    },
    [pushLog, refreshContextState, sessionId],
  )

  const switchAiVlmModel = useCallback(
    async (presetId: string, opts?: { recheckGate?: boolean }) => {
      const preset = AI_VLM_MODEL_PRESETS.find((p) => p.id === presetId)
      if (!preset) return
      setSwitchingModel(true)
      try {
        const r = await fetch('/api/settings', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(preset.patch),
        })
        if (!r.ok) {
          pushLog('err', `切换模型失败 (HTTP ${r.status})`)
          return
        }
        pushLog('info', `[VLM/AI] 切换模型 → ${preset.provider} · ${preset.model} (已写入 config.yaml)`)
        if (opts?.recheckGate) {
          await runStartupConfigCheck({ skipAutoEnter: true })
        } else {
          setConfigCheck((prev) =>
            prev
              ? {
                  ...prev,
                  active_summary: {
                    ...prev.active_summary,
                    ai_provider: preset.provider,
                    ai_model: preset.model,
                    reasoning_effort: preset.defaultEffort ?? prev.active_summary.reasoning_effort,
                  },
                }
              : prev,
          )
          await refreshMeta()
          void refreshContextState(sessionId)
          pushChatEvent('info', `已切换大脑 & 双摄 VLM 模型：${preset.provider} · ${preset.model}`)
        }
      } catch (err) {
        pushLog('err', `切换模型请求异常：${String(err)}`)
      } finally {
        setSwitchingModel(false)
      }
    },
    [pushChatEvent, pushLog, refreshContextState, refreshMeta, runStartupConfigCheck, sessionId],
  )

  const switchReasoningEffort = useCallback(
    async (effort: ReasoningEffort, opts?: { recheckGate?: boolean }) => {
      setSwitchingModel(true)
      try {
        const r = await fetch('/api/settings', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ openai_reasoning_effort: effort }),
        })
        if (!r.ok) return
        pushLog('info', `[VLM/AI] OpenAI reasoning_effort → ${effort} (已写入 config.yaml)`)
        if (opts?.recheckGate) {
          await runStartupConfigCheck({ skipAutoEnter: true })
        } else {
          setConfigCheck((prev) =>
            prev
              ? { ...prev, active_summary: { ...prev.active_summary, reasoning_effort: effort } }
              : prev,
          )
          await refreshMeta()
        }
      } catch (err) {
        pushLog('err', `切换思考档位失败：${String(err)}`)
      } finally {
        setSwitchingModel(false)
      }
    },
    [pushLog, refreshMeta, runStartupConfigCheck],
  )

  const switchSafetyLevel = useCallback(
    async (nextLevel: SafetySupervisionLevel, opts?: { silent?: boolean }) => {
      setSwitchingSafetyLevel(true)
      try {
        const r = await fetch('/api/settings', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ system2: { safety_level: nextLevel } }),
        })
        if (!r.ok) {
          pushLog('err', `切换安全监督等级失败 (HTTP ${r.status})`)
          return
        }
        setSafetyLevel(nextLevel)
        setReactLoopHud((prev) => ({ ...prev, safetyLevel: nextLevel }))
        setConfigCheck((prev) =>
          prev
            ? {
                ...prev,
                active_summary: {
                  ...prev.active_summary,
                  safety_level: nextLevel,
                },
              }
            : prev,
        )
        const meta = SAFETY_LEVEL_OPTIONS.find((o) => o.id === nextLevel)
        pushLog('ok', `[Safety] 监督等级已切换 → ${nextLevel} (${meta?.labelZh ?? nextLevel})`)
        if (!opts?.silent) {
          pushChatEvent(
            'info',
            isEn
              ? `Safety supervision level updated to ${meta?.labelEn ?? nextLevel}`
              : `安全监督等级已实时调整为「${meta?.labelZh ?? nextLevel}」（已写入 config.yaml）`,
          )
        }
      } catch (err) {
        pushLog('err', `切换安全监督等级异常：${String(err)}`)
      } finally {
        setSwitchingSafetyLevel(false)
      }
    },
    [isEn, pushChatEvent, pushLog],
  )

  const selectOrSwitchVlaPolicy = useCallback(
    async (policyId: string, opts?: { recheckGate?: boolean }) => {
      setSwitchingPolicyId(policyId)
      setPolicySwitchError(null)
      try {
        const r = await fetch('/api/vla/switch-policy', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ policy_id: policyId }),
        })
        const data = (await r.json()) as PolicySwitchResponse
        if (!r.ok || !data.ok) {
          const err = String(data.error ?? `HTTP ${r.status}`)
          setPolicySwitchError(err)
          pushLog('err', `[VLA Policy] Switch failed: ${err}`)
          pushChatEvent('err', `VLA 策略切换失败：${err}`)
          return
        }
        if (data.snapshot) {
          setSnapshot((prev) => ({ ...prev, ...data.snapshot }))
        } else {
          setSnapshot((prev) => ({
            ...prev,
            policy_id: data.policy_id,
            policy_family: data.policy_family,
          }))
        }
        const tag = data.mode === 'hot_switched' ? '零掉臂热切换成功 (IDLE)' : '已写入 config.yaml'
        pushLog('ok', `[VLA Policy] ${data.policy_id} (${data.policy_family}) · ${tag}`)
        if (opts?.recheckGate) {
          await runStartupConfigCheck({ skipAutoEnter: true })
        } else {
          await refreshMeta()
        }
      } catch (err) {
        const msg = `切换 VLA 策略异常：${String(err)}`
        setPolicySwitchError(msg)
        pushLog('err', msg)
      } finally {
        setSwitchingPolicyId(null)
      }
    },
    [pushChatEvent, pushLog, refreshMeta, runStartupConfigCheck],
  )

  const disconnectWorker = async (
    reason = 'operator_disconnect',
    opts?: { fromEstop?: boolean },
  ) => {
    setBusy('disconnect')
    setEstopActionError(null)
    autoEnteredRef.current = true
    stopAutoSortRef.current('operator_disconnect', { cancelTurn: false, silent: true })
    abortRef.current?.abort()
    // Immediately drop the multiplexed camera WebSocket before backend teardown so V4L2 handles release at t=0
    if (camWsRef.current) {
      try {
        camWsRef.current.close(1000, 'operator_disconnect')
      } catch {
        /* ignore */
      }
      camWsRef.current = null
    }
    try {
      const r = await fetch('/api/vla/disconnect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason }),
      })
      if (!r.ok) {
        throw new Error(`HTTP ${r.status}`)
      }
      const data = await r.json()
      setSnapshot((prev) => applyDisconnectToGateSnapshot(prev, data?.snapshot))
      setConnectError(null)
      setPreflightOpen(false)
      setActiveTab('cockpit')
      setDisconnectNotice(
        opts?.fromEstop
          ? '急停后已断开真机控制程序、自动关闭全部相机占用通道并释放电机力矩（卸力 · 等价 Ctrl+C），已回到启动门禁（Gate）。'
          : '已断开真机控制程序、自动关闭全部相机占用通道并释放电机力矩（卸力 · 等价 Ctrl+C），已回到启动门禁（Gate）。',
      )
      setStreamRev((v) => v + 1)
      pushLog('info', `Worker disconnected cleanly (${reason}) · cameras + serial + torque released -> Startup Gate`)
      pushChatEvent('info', '已断开连接、关闭三路相机通道、释放电机力矩（卸力）并返回启动门禁')
      if (!configCheck) {
        void runStartupConfigCheck({ skipAutoEnter: true })
      }
    } catch (err) {
      const msg = `断开连接失败：${String(err)}`
      setEstopActionError(msg)
      pushLog('err', msg)
    } finally {
      setBusy(null)
      await refreshMeta()
    }
  }

  const cancelActiveTurn = useCallback(
    async (reason = 'ui_stop_button') => {
      abortRef.current?.abort()
      await fetch('/api/chat/cancel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, reason }),
      }).catch(() => undefined)
    },
    [sessionId],
  )

  // Direct deterministic hardware controls (zero LLM latency, <35 ms bidirectional preemption)
  const directReturnToRest = useCallback(async () => {
    if (snapshot.estop_latched) return
    stopAutoSortRef.current('ui_direct_return_to_rest', { cancelTurn: false, silent: true })
    abortRef.current?.abort()
    pushLog('s0', '[Direct REST] POST /api/vla/return-to-rest (preempts active task <35 ms)')
    try {
      const r = await fetch('/api/vla/return-to-rest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason: 'ui_direct_return_to_rest' }),
      })
      const data = await r.json()
      if (!data.ok && data.reason !== 'preempted_by_new_task') {
        const msg = String(data.message ?? data.error ?? data.reason ?? '回 Rest 未完成')
        pushLog('err', `[Direct REST] Return-to-Rest: ${msg}`)
        pushChatEvent('err', `回 Rest 未完成：${msg}`)
      }
    } catch (err) {
      pushLog('err', `Return-to-Rest request failed: ${String(err)}`)
    }
  }, [pushChatEvent, pushLog, snapshot.estop_latched])

  const directCancelHold = useCallback(async () => {
    if (snapshot.estop_latched) return
    stopAutoSortRef.current('ui_direct_cancel_hold', { cancelTurn: false, silent: true })
    abortRef.current?.abort()
    pushLog('info', '[Direct REST] POST /api/vla/cancel (hold current position)')
    try {
      await fetch('/api/vla/cancel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason: 'ui_direct_cancel_hold' }),
      })
      pushChatEvent('info', '已暂停当前动作，机械臂保持原地持位（IDLE）')
    } catch (err) {
      pushLog('err', `Cancel request failed: ${String(err)}`)
    }
  }, [pushChatEvent, pushLog, snapshot.estop_latched])

  const directPickSku = useCallback(
    async (sku: 'guoren' | 'nangua' | 'mahua') => {
      if (snapshot.estop_latched) return
      stopAutoSortRef.current('ui_direct_pick', { cancelTurn: false, silent: true })
      abortRef.current?.abort()
      const label = `${SKU_META[sku].nameZh} → ${SKU_META[sku].binLabelZh}`
      pushLog('info', `[Direct REST] POST /api/vla/sort (${sku}, native 30Hz passthrough)`)
      pushChatEvent('info', `直控启动原生 VLA 抓取：${label}`)
      try {
        const r = await fetch('/api/vla/sort', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId, items: [{ sku_id: sku, quantity: 1 }] }),
        })
        const data = await r.json()
        if (!data.ok && !data.cancelled) {
          const msg = String(data.reason ?? data.error ?? data.stop_reason ?? '未完成')
          pushLog('err', `[Direct REST] ${sku} ended: ${msg}`)
          pushChatEvent('err', `${SKU_META[sku].nameZh} 结束：${msg}`)
        }
      } catch (err) {
        pushLog('err', `Direct pick failed: ${String(err)}`)
      }
    },
    [pushChatEvent, pushLog, sessionId, snapshot.estop_latched],
  )

  const directInspectStation = useCallback(async () => {
    if (snapshot.estop_latched) return
    pushLog('info', '[Direct REST] POST /api/vlm/inspect (TOP + WRIST)')
    try {
      const r = await fetch('/api/vlm/inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ update_live_inventory: true }),
      })
      const data = await r.json()
      if (r.ok && data.ok && data.inventory) {
        const inv = data.inventory as StationInventory
        pushChatEvent(
          'ok',
          `双摄扫描完成：绿垫 果${inv.guoren}/南${inv.nangua}/麻${inv.mahua} · 仓 左${inv.bin_left}/中${inv.bin_middle}/右${inv.bin_right}`,
        )
      } else {
        pushChatEvent('err', `双摄扫描失败：${String(data.detail ?? data.error ?? r.status)}`)
      }
    } catch (err) {
      pushLog('err', `Direct inspect failed: ${String(err)}`)
    }
  }, [pushChatEvent, pushLog, snapshot.estop_latched])

  const triggerEstop = async (reason = 'chatbot_estop_button') => {
    stopAutoSortRef.current('estop_button', { cancelTurn: false, silent: true })
    abortRef.current?.abort()
    setEstopActionError(null)
    try {
      const r = await fetch('/api/estop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason }),
      })
      if (!r.ok) {
        throw new Error(`HTTP ${r.status}`)
      }
      const data = await r.json()
      if (data?.ok) {
        setSnapshot((prev) => applyEstopLatchSnapshot(prev, String(data.reason ?? reason)))
      }
    } catch (err) {
      pushLog('err', `E-Stop request failed: ${String(err)}`)
    }
  }

  const resumeFromEstop = async () => {
    setBusy('resume_estop')
    setEstopActionError(null)
    try {
      const r = await fetch('/api/estop/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      })
      if (!r.ok) {
        throw new Error(`HTTP ${r.status}`)
      }
      const data = await r.json()
      if (!data?.ok) {
        throw new Error(String(data?.error ?? '解除急停失败'))
      }
      setSnapshot((prev) => applyEstopResumeSnapshot(prev, data.snapshot))
    } catch (err) {
      const msg = `恢复失败：${String(err)}`
      setEstopActionError(msg)
      pushLog('err', msg)
    } finally {
      setBusy(null)
    }
  }

  const handleClearChat = async () => {
    if (snapshot.estop_latched) return
    stopAutoSortRef.current('clear_chat', { cancelTurn: false, silent: true })
    await cancelActiveTurn('clear_chat')
    await fetch(`/api/conversation/${encodeURIComponent(sessionId)}`, { method: 'DELETE' }).catch(() => undefined)
    const nextSid = createNewActiveSessionId()
    setSessionId(nextSid)
    const langKey = isEn ? 'en-US' : 'zh-CN'
    const greeting = health?.opening_greetings?.[langKey] ?? (isEn ? DEFAULT_GREETING_EN : DEFAULT_GREETING_ZH)
    setMessages([
      {
        id: `welcome-${nextSid}`,
        role: 'assistant',
        text: greeting,
        ts: nowTimeStr(),
        meta: { provider: 'core-harness', model: 'opening' },
      },
    ])
    pushLog('info', `Started new session (${nextSid})`)
  }

  const sendHarnessMessage = useCallback(
    async (rawText: string, opts?: { allowPreempt?: boolean; fromAutoSort?: boolean }) => {
      if (snapshot.estop_latched) return
      const text = rawText.trim()
      if (!text) return
      if (isStreaming && !opts?.allowPreempt) return

      if (!opts?.fromAutoSort && autoSortModeRef.current !== 'off') {
        stopAutoSortRef.current('manual_chat_override', { cancelTurn: false, silent: false })
      }

      if (isStreaming && opts?.allowPreempt) {
        abortRef.current?.abort()
        await fetch('/api/chat/cancel', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId, reason: 'preempt_for_new_command' }),
        }).catch(() => undefined)
      }

      if (!opts?.fromAutoSort) {
        setChatInput('')
      }
      const userMsgId = `u-${Date.now()}-${Math.random()}`
      const botMsgId = `a-${Date.now()}-${Math.random()}`
      const ts = nowTimeStr()

      setMessages((prev) => [
        ...prev,
        { id: userMsgId, role: 'user', text, ts },
        { id: botMsgId, role: 'assistant', text: '', reasoning: '', harnessSteps: [], ts, streaming: true, tools: [] },
      ])
      setExpandedSteps((prev) => ({ ...prev, [botMsgId]: true }))
      pushLog('info', `[Chatbot -> ReAct] ${text}`)
      setIsStreaming(true)

      const ctrl = new AbortController()
      abortRef.current = ctrl

      const patchBot = (updater: (m: ChatMessageItem) => ChatMessageItem) => {
        setMessages((prev) => prev.map((m) => (m.id === botMsgId ? updater(m) : m)))
      }

      try {
        const res = await fetch('/api/chat/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text,
            session_id: sessionId,
            speak: false,
            stateless_history: Boolean(opts?.fromAutoSort),
          }),
          signal: ctrl.signal,
        })
        if (!res.ok || !res.body) {
          throw new Error(`HTTP ${res.status}`)
        }

        const reader = res.body.getReader()
        const decoder = new TextDecoder()
        let buffer = ''

        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          buffer += decoder.decode(value, { stream: true })
          const parts = buffer.split('\n\n')
          buffer = parts.pop() ?? ''

          for (const block of parts) {
            const dataLine = block.split('\n').find((line) => line.startsWith('data:'))
            if (!dataLine) continue
            const rawJson = dataLine.slice(5).trim()
            if (!rawJson) continue
            let ev: Record<string, unknown>
            try {
              ev = JSON.parse(rawJson) as Record<string, unknown>
            } catch {
              continue
            }

            const evType = String(ev.type ?? '')
            if (evType === 'meta') {
              const evDegraded = Boolean(ev.route_degraded)
              const evDegReason =
                typeof ev.route_degradation_reason === 'string' ? ev.route_degradation_reason : undefined
              if (ev.context_budget && typeof ev.context_budget === 'object') {
                const liveBudget = ev.context_budget as ContextBudgetSnapshot
                setContextState((prev) =>
                  prev
                    ? { ...prev, memory_mode: liveBudget.memory_mode, context_budget: liveBudget }
                    : prev,
                )
              }
              setReactLoopHud((prev) => ({
                ...prev,
                provider: typeof ev.provider === 'string' && ev.provider ? ev.provider : prev.provider,
                model: typeof ev.model === 'string' && ev.model ? ev.model : prev.model,
                degraded: evDegraded,
                degradationReason: evDegReason ?? '',
              }))
              patchBot((m) => ({
                ...m,
                meta: {
                  ...m.meta,
                  provider: typeof ev.provider === 'string' ? ev.provider : m.meta?.provider,
                  model: typeof ev.model === 'string' ? ev.model : m.meta?.model,
                  routeDegraded: evDegraded,
                  routeDegradationReason: evDegReason,
                },
              }))
            } else if (evType === 'harness_step' && ev.step_data && typeof ev.step_data === 'object') {
              const stepObj = ev.step_data as HarnessStepRecord
              patchBot((m) => ({
                ...m,
                harnessSteps: [...(m.harnessSteps ?? []), stepObj],
              }))
            } else if (evType === 'reasoning_delta' && typeof ev.delta === 'string') {
              patchBot((m) => ({ ...m, reasoning: (m.reasoning ?? '') + ev.delta }))
            } else if (evType === 'text_delta' && typeof ev.delta === 'string') {
              patchBot((m) => ({ ...m, text: m.text + ev.delta }))
            } else if (evType === 'tool_call') {
              if (ev.silent) continue
              const callId = String(ev.call_id ?? `${ev.name}-${Date.now()}`)
              const name = String(ev.name ?? 'tool')
              pushLog(name === 'return_arm_to_rest' ? 's0' : 'info', `[ReAct Tool Call] ${name}`)
              patchBot((m) => ({
                ...m,
                tools: [...(m.tools ?? []), { callId, name, status: 'running', summary: '真机/视觉执行中…', args: ev.arguments }],
              }))
            } else if (evType === 'tool_result') {
              if (ev.silent) continue
              const callId = String(ev.call_id ?? '')
              const name = String(ev.name ?? 'tool')
              const resultObj = (ev.result && typeof ev.result === 'object' ? ev.result : {}) as Record<string, unknown>
              const ok = resultObj.ok !== false
              const summary = formatToolSummary(name, resultObj)
              pushLog(name === 'return_arm_to_rest' ? 's0' : ok ? 'ok' : 'err', `[ReAct Observe] ${name} -> ${summary}`)
              patchBot((m) => {
                const existing = m.tools ?? []
                const idx = existing.findIndex((t) => (callId && t.callId === callId) || (t.name === name && t.status === 'running'))
                if (idx >= 0) {
                  const next = [...existing]
                  next[idx] = { ...next[idx], status: ok ? 'ok' : 'error', summary, result: resultObj }
                  return { ...m, tools: next }
                }
                return {
                  ...m,
                  tools: [
                    ...existing,
                    { callId: callId || `${name}-${Date.now()}`, name, status: ok ? 'ok' : 'error', summary, result: resultObj },
                  ],
                }
              })
            } else if (evType === 'done') {
              const llmMeta = (ev.llm_meta && typeof ev.llm_meta === 'object' ? ev.llm_meta : {}) as Record<string, unknown>
              const reply = typeof ev.reply === 'string' ? ev.reply : ''
              const finalReasoning = typeof ev.reasoning === 'string' ? ev.reasoning : ''
              const finalSteps = Array.isArray(ev.harness_steps) ? (ev.harness_steps as HarnessStepRecord[]) : undefined
              const routeDegraded = Boolean(llmMeta.route_degraded)
              const routeDegradationReason =
                typeof llmMeta.route_degradation_reason === 'string' ? llmMeta.route_degradation_reason : undefined
              if (llmMeta.context_budget && typeof llmMeta.context_budget === 'object') {
                const finalBudget = llmMeta.context_budget as ContextBudgetSnapshot
                setContextState((prev) =>
                  prev
                    ? { ...prev, memory_mode: finalBudget.memory_mode, context_budget: finalBudget }
                    : prev,
                )
              }
              setReactLoopHud((prev) => ({
                ...prev,
                degraded: routeDegraded,
                degradationReason: routeDegradationReason ?? '',
              }))
              patchBot((m) => ({
                ...m,
                text: m.text.trim() ? m.text : reply || '指令已处理。',
                reasoning: m.reasoning?.trim() ? m.reasoning : finalReasoning,
                harnessSteps: finalSteps && finalSteps.length > 0 ? finalSteps : m.harnessSteps,
                streaming: false,
                meta: {
                  provider: typeof llmMeta.provider === 'string' ? llmMeta.provider : m.meta?.provider,
                  model: typeof llmMeta.model === 'string' ? llmMeta.model : m.meta?.model,
                  api: typeof llmMeta.api === 'string' ? llmMeta.api : undefined,
                  ttftMs: typeof llmMeta.ttft_ms === 'number' ? llmMeta.ttft_ms : undefined,
                  reactRounds: typeof llmMeta.react_rounds === 'number' ? llmMeta.react_rounds : undefined,
                  exitCondition: typeof llmMeta.exit_condition === 'string' ? llmMeta.exit_condition : undefined,
                  usage:
                    llmMeta.usage && typeof llmMeta.usage === 'object'
                      ? (llmMeta.usage as ChatTurnMeta['usage'])
                      : undefined,
                  latencyMs:
                    typeof llmMeta.total_latency_ms === 'number'
                      ? llmMeta.total_latency_ms
                      : typeof llmMeta.latency_ms === 'number'
                        ? llmMeta.latency_ms
                        : undefined,
                  fallbackUsed: Boolean(llmMeta.fallback_used) || routeDegraded,
                  fallbackReason:
                    typeof llmMeta.fallback_reason === 'string' ? llmMeta.fallback_reason : routeDegradationReason,
                  routeDegraded,
                  routeDegradationReason,
                },
              }))
            } else if (evType === 'error') {
              patchBot((m) => ({
                ...m,
                text: m.text || `请求失败：${String(ev.error ?? '未知错误')}`,
                streaming: false,
              }))
            }
          }
        }
        patchBot((m) => (m.streaming ? { ...m, streaming: false } : m))
      } catch (err) {
        const isAbort = err instanceof DOMException && err.name === 'AbortError'
        patchBot((m) => ({
          ...m,
          text: m.text || (isAbort ? '（已中断旧轮次）' : `对话请求失败：${String(err)}`),
          streaming: false,
        }))
      } finally {
        if (abortRef.current === ctrl) {
          setIsStreaming(false)
          abortRef.current = null
        }
        void refreshContextState(sessionId)
      }
    },
    [isStreaming, pushLog, refreshContextState, sessionId, snapshot.estop_latched],
  )

  const appendWatchLog = useCallback(
    (
      icon: string,
      text: string,
      opts?: { tone?: WatchLoopLogEntry['tone']; status?: 'watching' | 'woken' | 'stopped'; incTick?: boolean },
    ) => {
      const ts = nowTimeStr()
      const entry: WatchLoopLogEntry = { ts, icon, text, tone: opts?.tone ?? 'info' }
      const existingId = activeWatchCardIdRef.current
      if (!existingId) {
        const newId = `watch-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`
        activeWatchCardIdRef.current = newId
        setExpandedWatchCards((prev) => ({ ...prev, [newId]: true }))
        setMessages((prev) =>
          [
            ...prev,
            {
              id: newId,
              role: 'watch_loop' as const,
              text: `${icon} ${text}`,
              ts,
              watchEntries: [entry],
              watchStatus: opts?.status ?? 'watching',
              watchTicks: opts?.incTick ? 1 : 0,
            },
          ].slice(-100),
        )
      } else {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === existingId
              ? {
                  ...m,
                  text: `${icon} ${text}`,
                  ts,
                  watchStatus: opts?.status ?? m.watchStatus ?? 'watching',
                  watchTicks: (m.watchTicks ?? 0) + (opts?.incTick ? 1 : 0),
                  watchEntries: [...(m.watchEntries ?? []), entry].slice(-12),
                }
              : m,
          ),
        )
      }
      if (opts?.status === 'woken' || opts?.status === 'stopped') {
        activeWatchCardIdRef.current = null
      }
    },
    [],
  )
  appendWatchLogRef.current = appendWatchLog

  const stopAutoSortMode = useCallback(
    (reason = 'operator_stop', opts?: { cancelTurn?: boolean; silent?: boolean }) => {
      if (autoSortDebounceRef.current !== null) {
        window.clearTimeout(autoSortDebounceRef.current)
        autoSortDebounceRef.current = null
      }
      if (handClearBackupTimerRef.current !== null) {
        window.clearTimeout(handClearBackupTimerRef.current)
        handClearBackupTimerRef.current = null
      }
      const wasOn = autoSortModeRef.current !== 'off'
      autoSortModeRef.current = 'off'
      setAutoSortMode('off')
      if (activeWatchCardIdRef.current) {
        appendWatchLog('⏹', isEn ? `Watch loop stopped (${reason})` : '已停止自动分拣循环值守', {
          tone: 'info',
          status: 'stopped',
        })
      }
      if (opts?.cancelTurn) {
        void cancelActiveTurn(`autosort_${reason}`)
      }
      if (wasOn) {
        pushLog('info', `[AutoSort] Stopped (${reason})`)
        if (!opts?.silent) {
          pushChatEvent(
            'info',
            isEn ? 'Auto Sorting Mode stopped.' : '已退出自动分拣模式，恢复手动自然语言对话模式。',
          )
        }
      }
    },
    [appendWatchLog, cancelActiveTurn, isEn, pushChatEvent, pushLog],
  )
  stopAutoSortRef.current = stopAutoSortMode

  const runAutoSortCycle = useCallback(
    async (triggerReason: string) => {
      if (autoSortModeRef.current === 'off') return
      if (isStreamingRef.current) return
      if (Date.now() < autoSortCooldownUntilRef.current) return
      const snap = snapshotRef.current
      if (snap.estop_latched || !isRealWorkerConnected(snap.worker_state) || collisionLockedRef.current) {
        stopAutoSortMode('safety_or_disconnect', { cancelTurn: false, silent: true })
        return
      }
      if (handPresentRef.current) {
        pushLog('info', `[AutoSort] Deferred (${triggerReason}): hand detected on mat`)
        return
      }
      autoSortCooldownUntilRef.current = Date.now() + 1500
      if (handClearBackupTimerRef.current !== null) {
        window.clearTimeout(handClearBackupTimerRef.current)
        handClearBackupTimerRef.current = null
      }
      activeWatchCardIdRef.current = null
      autoSortModeRef.current = 'sorting'
      setAutoSortMode('sorting')
      setAutoSortCycleCount((c) => c + 1)
      pushLog('info', `[AutoSort] Starting ReAct sorting cycle (${triggerReason})`)
      const prompt = isEn ? AUTO_SORT_CYCLE_PROMPT_EN : AUTO_SORT_CYCLE_PROMPT_ZH
      try {
        await sendHarnessMessage(prompt, { fromAutoSort: true })
      } finally {
        const latest = snapshotRef.current
        const currentMode = autoSortModeRef.current as 'off' | 'sorting' | 'watching'
        if (
          currentMode !== 'off' &&
          !latest.estop_latched &&
          !collisionLockedRef.current &&
          isRealWorkerConnected(latest.worker_state)
        ) {
          autoSortModeRef.current = 'watching'
          setAutoSortMode('watching')
          setReactLoopHud((prev) => ({
            ...prev,
            active: true,
            stage: 'observe',
            note: isEn ? 'Auto-sorting watching mat for new items…' : '自动分拣持续值守中 · 等待新料放上绿垫…',
          }))
          appendWatchLog(
            '🔄',
            isEn
              ? 'Entered continuous watch loop: 5 Hz CPU sentinel + 6s dual-cam VLM scan active.'
              : '进入持续值守循环：5 Hz 哨兵 + 每 6 秒双摄 VLM 观测持续运行中，放上新零食自动开抓。',
            { tone: 'info', status: 'watching' },
          )
        }
      }
    },
    [appendWatchLog, isEn, pushLog, sendHarnessMessage, stopAutoSortMode],
  )
  triggerAutoSortCycleRef.current = (reason: string) => {
    void runAutoSortCycle(reason)
  }

  const runQuietWatchInspect = useCallback(
    async (triggerReason: string) => {
      if (autoSortModeRef.current !== 'watching' || isStreamingRef.current || quietInspectInFlightRef.current) return
      const snap = snapshotRef.current
      if (
        snap.estop_latched ||
        snap.worker_state !== 'ready_holding' ||
        handPresentRef.current ||
        collisionLockedRef.current
      ) {
        return
      }
      quietInspectInFlightRef.current = true
      const t0 = performance.now()
      try {
        const r = await fetch('/api/vlm/inspect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ update_live_inventory: true }),
        })
        if (!r.ok) return
        const data = await r.json()
        const inv = data?.inventory as StationInventory | undefined
        if (!inv) return
        const dtMs = Math.max(80, Math.round(typeof data?.meta?.latency_ms === 'number' ? data.meta.latency_ms : performance.now() - t0))
        const instHz = Math.min(5.0, 1000 / dtMs)
        const modelLabel = typeof data?.meta?.model === 'string' && data.meta.model ? data.meta.model : 'vlm'
        setReactLoopHud((prev) => ({
          ...prev,
          active: true,
          stage: 'observe',
          model: modelLabel,
          rates: { ...prev.rates, s2VlmHz: instHz },
        }))
        const g = inv.guoren ?? 0
        const n = inv.nangua ?? 0
        const m = inv.mahua ?? 0
        const totalOnMat = g + n + m
        if (totalOnMat > 0 && autoSortModeRef.current === 'watching' && !isStreamingRef.current) {
          appendWatchLog(
            '🎯',
            isEn
              ? `Dual-cam scan (${dtMs}ms · ${instHz.toFixed(2)} Hz) spotted snacks (M:${g}/P:${n}/T:${m}) → waking ReAct!`
              : `双摄巡检（${dtMs} ms · ${instHz.toFixed(2)} Hz）发现新零食（果${g}/南${n}/麻${m}）→ 立即唤醒自动分拣！`,
            { tone: 'ok', status: 'woken', incTick: true },
          )
          triggerAutoSortCycleRef.current(`${triggerReason}_vlm_detected_${totalOnMat}`)
        } else if (autoSortModeRef.current === 'watching') {
          appendWatchLog(
            '👁',
            isEn
              ? `Watch scan (${dtMs}ms · ${instHz.toFixed(2)} Hz) → mat clear (bins ${inv.bin_left ?? 0}/${inv.bin_middle ?? 0}/${inv.bin_right ?? 0}), standing by`
              : `双摄巡检（${dtMs} ms · ${instHz.toFixed(2)} Hz）→ 绿垫无零食（仓 左${inv.bin_left ?? 0}/中${inv.bin_middle ?? 0}/右${inv.bin_right ?? 0}），继续循环值守`,
            { tone: 'info', status: 'watching', incTick: true },
          )
        }
      } catch {
        /* ignore transient watch inspect error */
      } finally {
        quietInspectInFlightRef.current = false
      }
    },
    [appendWatchLog, isEn],
  )
  runQuietWatchInspectRef.current = (reason: string) => {
    void runQuietWatchInspect(reason)
  }

  const toggleAutoSortMode = useCallback(() => {
    if (autoSortModeRef.current !== 'off') {
      stopAutoSortMode('operator_toggle_off', { cancelTurn: true })
      return
    }
    const snap = snapshotRef.current
    if (snap.estop_latched || !isRealWorkerConnected(snap.worker_state) || collisionLockedRef.current) {
      return
    }
    autoSortModeRef.current = 'sorting'
    setAutoSortMode('sorting')
    setAutoSortCycleCount(0)
    pushChatEvent(
      'ok',
      isEn
        ? '🤖 Auto Sorting Mode started: Alice will clear the mat and stay watching for newly placed snacks.'
        : '🤖 已开启自动分拣模式：Alice 将持续扫描并清空绿垫，清完后保持值守，放上新零食自动开抓。',
    )
    void runAutoSortCycle('manual_start')
  }, [isEn, pushChatEvent, runAutoSortCycle, stopAutoSortMode])

  // Continuous 6s dual-cam VLM watch heartbeat while in 'watching' state (updates live watch log card & HUD Hz)
  useEffect(() => {
    if (autoSortMode !== 'watching') return
    const interval = window.setInterval(() => {
      runQuietWatchInspectRef.current('periodic_6s_watch')
    }, 6000)
    return () => {
      window.clearInterval(interval)
    }
  }, [autoSortMode])

  useEffect(() => {
    return () => {
      if (autoSortDebounceRef.current !== null) {
        window.clearTimeout(autoSortDebounceRef.current)
      }
      if (handClearBackupTimerRef.current !== null) {
        window.clearTimeout(handClearBackupTimerRef.current)
      }
    }
  }, [])

  const retryPassiveReconnect = useCallback(async () => {
    setRetryingConnection(true)
    try {
      const r = await fetch('/api/health')
      if (r.ok) {
        setPassiveDisconnect(INITIAL_PASSIVE_DISCONNECT)
        await refreshMeta()
        await runStartupConfigCheck({ skipAutoEnter: true })
      }
    } catch {
      /* backend still unreachable */
    } finally {
      setRetryingConnection(false)
    }
  }, [refreshMeta, runStartupConfigCheck])

  const returnToGateFromDisconnect = useCallback(() => {
    stopAutoSortMode('passive_disconnect_return_gate', { cancelTurn: false, silent: true })
    setPassiveDisconnect(INITIAL_PASSIVE_DISCONNECT)
    setSnapshot((prev) => applyDisconnectToGateSnapshot(prev))
    setActiveTab('cockpit')
    setDisconnectNotice(
      isEn
        ? 'Returned to Startup Gate after disconnect. Restart the backend / hardware if needed, then click Re-check.'
        : '断连后已返回启动门禁。如终端已关闭程序，请重新启动服务后点击下方「重新检查 config.yaml」。',
    )
    void runStartupConfigCheck({ skipAutoEnter: true })
  }, [isEn, runStartupConfigCheck, stopAutoSortMode])

  // Rotate italic translucent floating prompt hints every 5s when composer is empty
  const ghostHints = isEn ? GHOST_PROMPT_HINTS_EN : GHOST_PROMPT_HINTS_ZH
  const activeGhostHint = ghostHints[ghostHintIdx % ghostHints.length]
  useEffect(() => {
    if (chatInput.length > 0 || snapshot.estop_latched) return
    const timer = window.setInterval(() => {
      setGhostHintIdx((idx) => (idx + 1) % ghostHints.length)
    }, 5000)
    return () => window.clearInterval(timer)
  }, [chatInput.length, ghostHints.length, snapshot.estop_latched])

  const handleComposerKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (snapshot.estop_latched) return
    if (e.key === 'Tab' && chatInput.length === 0 && !e.shiftKey) {
      e.preventDefault()
      setChatInput(activeGhostHint)
      return
    }
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      void sendHarnessMessage(chatInput)
    }
  }

  const activeLayer = snapshot.estop_latched
    ? 'estop_lock'
    : snapshot.worker_state === 'returning_rest' || snapshot.arm_pose.layer === 'system0_retract'
      ? 'system0_retract'
      : snapshot.worker_state === 'running_sort' || snapshot.arm_pose.layer === 'system1_vla'
        ? 'system1_vla'
        : 'idle'

  const isWarming = snapshot.worker_state === 'warming_up' || busy === 'connect_hw'
  const isRealConnected = isRealWorkerConnected(snapshot.worker_state)
  const isChatFrozen = isChatPanelFrozen(snapshot)
  const isArmMoving =
    !snapshot.estop_latched &&
    (snapshot.worker_state === 'running_sort' ||
      snapshot.worker_state === 'returning_rest' ||
      snapshot.arm_pose.layer === 'system1_vla' ||
      snapshot.arm_pose.layer === 'system0_retract')

  const showStartupGate = shouldShowStartupGate(activeTab, gateState, snapshot.worker_state)

  const topRole = cameras?.roles?.top
  const wristRole = cameras?.roles?.wrist
  const mainRole = cameras?.roles?.main
  const wsCamRolesKey = [topRole?.online ? 'top' : '', wristRole?.online ? 'wrist' : '', mainRole?.online ? 'main' : '']
    .filter(Boolean)
    .join(',')

  // Single multiplexed binary WebSocket for TOP/WRIST/MAIN (ONLY opened AFTER Startup Gate closes!)
  useEffect(() => {
    if (activeTab !== 'cockpit' || showStartupGate || !wsCamRolesKey) return
    let closed = false
    let ws: WebSocket | null = null
    let timer: number | null = null
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'

    const connectCamWs = () => {
      if (closed) return
      ws = new WebSocket(`${proto}://${window.location.host}/ws/cameras?roles=${wsCamRolesKey}&fps=12&rev=${streamRev}`)
      camWsRef.current = ws
      ws.binaryType = 'arraybuffer'
      ws.onmessage = (ev) => {
        if (!(ev.data instanceof ArrayBuffer) || ev.data.byteLength < 2) return
        const view = new Uint8Array(ev.data)
        const role = view[0] === 0 ? 'top' : view[0] === 1 ? 'wrist' : view[0] === 2 ? 'main' : null
        if (!role) return
        const imgEl =
          role === 'top' ? topImgRef.current : role === 'wrist' ? wristImgRef.current : mainImgRef.current
        if (!imgEl) return
        const url = URL.createObjectURL(new Blob([view.subarray(1)], { type: 'image/jpeg' }))
        const prev = camUrlRefs.current[role]
        camUrlRefs.current[role] = url
        imgEl.src = url
        if (prev) URL.revokeObjectURL(prev)
      }
      ws.onclose = (ev) => {
        if (camWsRef.current === ws) {
          camWsRef.current = null
        }
        if (
          shouldReconnectCameraWs({
            effectClosed: closed,
            closeCode: ev.code,
            workerState: workerStateRef.current,
          })
        ) {
          timer = window.setTimeout(connectCamWs, 1200)
        }
      }
    }
    connectCamWs()
    return () => {
      closed = true
      if (timer !== null) window.clearTimeout(timer)
      if (camWsRef.current === ws) {
        camWsRef.current = null
      }
      ws?.close()
    }
  }, [activeTab, showStartupGate, wsCamRolesKey, streamRev])

  useEffect(() => {
    const urls = camUrlRefs.current
    return () => {
      for (const k of ['top', 'wrist', 'main'] as const) {
        if (urls[k]) {
          URL.revokeObjectURL(urls[k]!)
          urls[k] = null
        }
      }
    }
  }, [])

  const activeSummary = configCheck?.active_summary
  const activeProvider = activeSummary?.ai_provider ?? health?.active_pipeline?.text_chat_llm?.provider ?? 'openai'
  const activeChatModel = activeSummary?.ai_model ?? health?.active_pipeline?.text_chat_llm?.model ?? 'gpt-6.2-sol'
  const activeModelKey = `${activeProvider}:${activeChatModel}`
  const activeEffort = (activeSummary?.reasoning_effort ?? 'low') as ReasoningEffort
  const configFileLabel = activeSummary?.config_file ?? health?.config_status?.config_file ?? 'config/config.yaml'
  const manifestPolicies: ManifestPolicyInfo[] =
    preflight?.policies?.length
      ? preflight.policies
      : configCheck?.preflight?.policies?.length
        ? configCheck.preflight.policies
        : []
  const activePolicyId = snapshot.policy_id || preflight?.policy_id || activeSummary?.policy_id || 'smolvla-sort-en3-96ep-v2'
  const canHotSwitchPolicy = !switchingPolicyId && (!isRealConnected || (snapshot.worker_state === 'ready_holding' && !snapshot.estop_latched))

  const preflightItems: VlaPreflightCheckItem[] = preflight?.checks_zh?.length
    ? preflight.checks_zh
    : Object.entries(preflight?.checks ?? {}).map(([k, ok]) => ({
        key: k,
        label_zh: FALLBACK_PREFLIGHT_LABELS_ZH[k] ?? k,
        ok: Boolean(ok),
        required: k !== 'main_camera_ready',
      }))
  const pfPassed = preflightItems.filter((i) => i.ok).length
  const pfTotal = preflightItems.length
  const flowRefreshKey = `${activeProvider}:${activeChatModel}|${snapshot.worker_state}|${snapshot.estop_latched}|${uiLang}|${langSyncRev}`

  const inRestEnvelope = snapshot.arm_pose.in_rest_envelope !== false
  const restDeltaDeg = snapshot.arm_pose.max_rest_delta_deg ?? 0

  const connGuard = computeConnectionGuardState({
    wsConnected,
    workerState: snapshot.worker_state,
    passiveDisconnect,
  })

  const journeyTone: 'warn' | 'ready' | 'active' | 'estop' = connGuard.isOffline
    ? 'estop'
    : snapshot.estop_latched
      ? 'estop'
      : isArmMoving
        ? 'active'
        : connGuard.isTrulyOnline
          ? 'ready'
          : 'warn'

  const topStatusPillLabel = (() => {
    if (connGuard.isOffline) {
      return isEn
        ? '🔌 Disconnected · Reconnecting…'
        : '🔌 服务已断开 · 等待重连'
    }
    if (snapshot.estop_latched) return isEn ? '🛑 E-Stop Latched (Torque Held)' : '🛑 持位急停已锁死'
    if (isWarming) {
      return warmupStage
        ? `⏳ [${warmupStage.step}/${warmupStage.total}] ${warmupStage.label}`
        : isEn
          ? '⏳ Connecting SO-101 & loading VLA policy…'
          : '⏳ 正在接管串口并加载 VLA 策略…'
    }
    if (snapshot.worker_state === 'returning_rest') {
      return isEn ? '↩ System 0 Returning to Rest' : '↩ System 0 零掉臂回位中'
    }
    if (isArmMoving) {
      return isEn
        ? `⚡ 30Hz Sorting (${snapshot.arm_pose.control_hz.toFixed(0)} Hz)`
        : `⚡ 30Hz 分拣执行中 (${snapshot.arm_pose.control_hz.toFixed(0)} Hz)`
    }
    if (connGuard.isTrulyOnline) {
      return isEn
        ? `✅ Hardware Online · ${activeProvider}:${activeChatModel}`
        : `✅ 真机在线 · ${activeProvider}:${activeChatModel}`
    }
    return isEn
      ? `🦾 Standby (${pfTotal ? `${pfPassed}/${pfTotal}` : '…'})`
      : `🦾 待连接 (${pfTotal ? `${pfPassed}/${pfTotal}` : '…'})`
  })()

  const composerPlaceholder = snapshot.estop_latched
    ? isEn
      ? 'E-Stop latched · Chat frozen: choose Resume or Disconnect…'
      : '急停已锁死 · 右侧对话框已冻结：请选择「恢复」或「断开连接」…'
    : isArmMoving
      ? isEn
        ? 'Robot running: click Direct buttons to hot-switch, Return Rest, or press Esc for E-Stop…'
        : '真机运行中：随时可点左侧直控按钮热切换、点「↩ 回 Rest」或按 Esc 急停…'
      : isEn
        ? 'Command Alice in natural language (Standard Tool-Calling · Native LeRobot)… Enter to send'
        : '输入自然语言指挥 Alice（标准 Tool-Calling · 原生 LeRobot 透传）… Enter 发送'

  const runtimeConnectErr = connectError ?? (snapshot.worker_state === 'fault' ? snapshot.worker_error : null)
  const displayedFailedItems: VlaPreflightCheckItem[] = [
    ...(runtimeConnectErr
      ? [
          {
            key: 'runtime_connect_fault',
            label_zh: 'SO-101 串口 / 双摄 / VLA 策略接管异常',
            config_field: 'robot.follower_port / cameras.top / cameras.wrist',
            current_value: runtimeConnectErr,
            fix_hint_zh: `请确认无其他程序占用串口或摄像头，核对 ${configFileLabel} 后点下方「重新检查 config.yaml」。`,
            ok: false,
            required: true,
          },
        ]
      : []),
    ...(configCheck?.failed_items ?? []),
  ]
  const isGateFailed = gateState === 'shall_not_pass' || displayedFailedItems.length > 0
  const hasModelProbeResult = Boolean(configCheck && (configCheck.ai_probe || configCheck.vlm_probe))
  const isAiVlmProbeFailed = hasModelProbeResult
    ? configCheck?.ai_probe?.ok === false || configCheck?.vlm_probe?.ok === false
    : (configCheck?.failed_items ?? []).some(
        (it) => it.key === 'ai_model_ready' || it.key === 'vlm_model_ready' || it.key === 'ai_llm_ready',
      )
  const isAiVlmProbePassed = hasModelProbeResult && !isAiVlmProbeFailed
  const modelProbeErrShort =
    configCheck?.ai_probe?.ok === false
      ? configCheck.ai_probe.error || 'AI 探活失败'
      : configCheck?.vlm_probe?.ok === false
        ? configCheck.vlm_probe.error || 'VLM 探活失败'
        : ''

  return (
    <div className="eng-root" data-theme={theme}>
      {/* Clean Single-Row 3-Zone Top Bar (NO browser tooltip attribute on header!) */}
      <header className="eng-topbar">
        <div className="eng-topbar-left">
          <button
            type="button"
            className="eng-brand-home"
            onClick={() => setActiveTab('cockpit')}
            title={
              isEn
                ? 'Back to Hardware Cockpit (Alice Sorting Factory Harness v2.0.1)'
                : '返回真机主控台 (Alice Sorting Factory Harness v2.0.1)'
            }
          >
            <span className="eng-brand-dot" />
            <span>Alice Sorting Factory</span>
            <span className="eng-version-chip">{isEn ? 'Naive Mode · v2.0.1' : '朴素模式 · v2.0.1'}</span>
          </button>

          <nav className="eng-tabs" role="tablist" aria-label={isEn ? 'Console navigation' : '调试台主导航'}>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'cockpit'}
              className={`eng-tab-btn ${activeTab === 'cockpit' ? 'active' : ''}`}
              onClick={() => setActiveTab('cockpit')}
            >
              {isEn ? '🏠 Cockpit' : '🏠 主控台'}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'flow'}
              className={`eng-tab-btn ${activeTab === 'flow' ? 'active' : ''}`}
              onClick={() => setActiveTab('flow')}
            >
              {isEn ? '🗺 Architecture' : '🗺 Harness 架构'}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'traces'}
              className={`eng-tab-btn ${activeTab === 'traces' ? 'active' : ''}`}
              onClick={() => setActiveTab('traces')}
            >
              {isEn ? `📜 Session Logs (${traces.length})` : `📜 会话日志 (${traces.length})`}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'compare'}
              className={`eng-tab-btn ${activeTab === 'compare' ? 'active' : ''}`}
              onClick={() => setActiveTab('compare')}
            >
              {isEn ? '⚖️ Compare' : '⚖️ 三模型对比'}
            </button>
          </nav>
        </div>

        {/* Center Zone: Pure Real-Hardware & Config Status Pill */}
        <div className="eng-topbar-center" ref={preflightPopoverRef}>
          <button
            type="button"
            className={`eng-journey-pill tone-${journeyTone} ${preflightOpen ? 'open' : ''}`}
            onClick={() => setPreflightOpen((v) => !v)}
          >
            <span>{topStatusPillLabel}</span>
            <span className={`eng-ws-chip ${wsConnected ? 'ok' : 'off'}`}>
              {wsConnected ? '● WS' : isEn ? '○ Retry' : '○ 重连'}
            </span>
            <span className="eng-caret-icon">▾</span>
          </button>

          {preflightOpen && (
            <div className="eng-popover eng-popover-center" role="dialog" aria-label="config.yaml preflight overview">
              {connGuard.isOffline && (
                <div className="eng-popover-offline-warn">
                  🔌 {isEn ? 'Backend disconnected — items below are cached prior to disconnect.' : '后端服务已断开，以下仅为断连前的缓存体检快照。'}
                </div>
              )}
              <div className="eng-popover-title">
                📄 {configFileLabel} {isEn ? 'Live Preflight' : '实时体检'}（{pfTotal ? `${pfPassed}/${pfTotal}` : '…'}）
              </div>
              <div className="eng-gate-hw-grid">
                {preflightItems.map((item) => (
                  <div key={item.key} className={`eng-gate-hw-row ${item.ok ? 'ok' : 'miss'}`}>
                    <span>
                      {item.ok ? '✓' : '✗'} {item.label_zh}
                    </span>
                    <span>{item.ok ? 'PASS' : item.required ? (isEn ? 'FAIL' : '未通过') : isEn ? 'OPT' : '可选'}</span>
                  </div>
                ))}
              </div>
              <div className="eng-popover-meta">
                <span>
                  {isEn ? 'Active Brain LLM + Dual-Cam VLM' : '生效大脑 LLM + 双摄 VLM'}：{activeProvider} · {activeChatModel}
                  {isEn ? ' (TOP + WRIST only)' : '（仅 TOP+WRIST 视角）'}
                </span>
              </div>
              <div className="eng-popover-actions">
                <button type="button" className="eng-btn" onClick={() => void runStartupConfigCheck()}>
                  {isEn ? '🔄 Re-check config.yaml' : '🔄 重新检查 config.yaml'}
                </button>
                <button
                  type="button"
                  className="eng-btn"
                  onClick={() => {
                    setStreamRev((v) => v + 1)
                    setPreflightOpen(false)
                  }}
                >
                  {isEn ? '📷 Refresh Cameras' : '📷 刷新三路实拍流'}
                </button>
                {isRealConnected && (
                  <button
                    type="button"
                    className="eng-btn"
                    disabled={isArmMoving || busy !== null}
                    onClick={() => {
                      setPreflightOpen(false)
                      void disconnectWorker(
                        snapshot.estop_latched ? 'estop_disconnect_release_torque' : 'operator_disconnect',
                        { fromEstop: snapshot.estop_latched },
                      )
                    }}
                  >
                    {isEn ? '⏏ Disconnect (Release Torque)' : '⏏ 断开连接（卸力回门禁）'}
                  </button>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Right Zone: Minimal Utility Controls (Disconnect, Safety Level, Keys, EN/ZH, Theme, 3D Stage) */}
        <div className="eng-topbar-right">
          {connGuard.isTrulyOnline && (
            <button
              type="button"
              className="eng-btn eng-disconnect-top-btn"
              disabled={isArmMoving || busy !== null}
              onClick={() =>
                void disconnectWorker(
                  snapshot.estop_latched ? 'estop_disconnect_release_torque' : 'operator_topbar_disconnect',
                  { fromEstop: snapshot.estop_latched },
                )
              }
              title={
                isEn
                  ? 'Safely disconnect SO-101, close all 3 cameras, release motor torque (Ctrl+C equiv.), and return to Startup Gate'
                  : '安全断开 SO-101 真机、关闭三路相机并释放电机力矩（卸力 · 等价 Ctrl+C）返回启动门禁'
              }
            >
              {isEn ? '⏏ Disconnect' : '⏏ 断开'}
            </button>
          )}
          <label
            className={`eng-safety-select-wrap lvl-${safetyLevel}`}
            title={
              isEn
                ? 'Safety supervision level (applies live to Tier-2A OpenCV hand detection, Tier-2B VLM supervision & L1 collision guard)'
                : '实时调整安全监督等级（热生效于 Tier-2A 人手检测、Tier-2B VLM 监督与 L1 碰撞阈值，并自动写入 config.yaml）'
            }
          >
            <span className="eng-safety-ic">🛡</span>
            <select
              className="eng-safety-select"
              aria-label={isEn ? 'Safety Supervision Level' : '安全监督等级'}
              value={safetyLevel}
              disabled={switchingSafetyLevel || isChatFrozen}
              onChange={(e) => void switchSafetyLevel(e.target.value as SafetySupervisionLevel)}
            >
              {SAFETY_LEVEL_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {isEn ? `Safety: ${opt.shortEn}` : `安全:${opt.shortZh}`}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            className="eng-btn"
            onClick={() => setKeyModalOpen(true)}
            title={isEn ? 'Isolated API Key Manager (Env & .api.key/)' : '独立 API Key 管理（写入系统环境变量 & .api.key/）'}
          >
            {isEn ? '🔑 Keys' : '🔑 密钥'}
          </button>
          <button
            type="button"
            className="eng-btn"
            onClick={() => void toggleUiLang()}
            title={
              isEn
                ? 'Switch UI & System-2 Prompt to Simplified Chinese (简体中文)'
                : 'Switch UI & System-2 Prompt to English (EN)'
            }
          >
            {isEn ? '🌐 中文' : '🌐 EN'}
          </button>
          <button
            type="button"
            className="eng-btn"
            onClick={toggleTheme}
            title={
              theme === 'light'
                ? isEn
                  ? 'Switch to Dark Theme'
                  : '切换至深色主题 (Dark)'
                : isEn
                  ? 'Switch to Light Theme'
                  : '切换至浅色主题 (Light)'
            }
          >
            {theme === 'light' ? (isEn ? '☾ Dark' : '☾ 深色') : isEn ? '☀ Light' : '☀ 浅色'}
          </button>
          {onSwitchTo3dFactory ? (
            <button
              type="button"
              className="eng-btn eng-link-btn"
              onClick={onSwitchTo3dFactory}
              title={isEn ? 'Switch to 3D Factory Mode (keeps live connection & session)' : '切换至 3D 工厂模式（保持真机连接与会话）'}
            >
              {isEn ? '🏭 3D Factory Mode ↩' : '🏭 3D 工厂模式 ↩'}
            </button>
          ) : (
            <a
              href="?mode=3d-factory"
              className="eng-btn eng-link-btn"
              title={isEn ? 'Open 3D Factory Mode' : '切换至 3D 工厂模式 (3D Factory Mode)'}
            >
              {isEn ? '🏭 3D Factory Mode ↩' : '🏭 3D 工厂模式 ↩'}
            </a>
          )}
        </div>
      </header>

      {/* Tab 1: Pure Real-Hardware Cockpit */}
      <main className="eng-main-grid" hidden={activeTab !== 'cockpit'}>
        {/* Left Column: Stacked TOP + WRIST (Robot AI-Visible Views) + Verified Inventory Strip */}
        <section className="eng-cam-stack" aria-label={isEn ? 'Robot AI-visible cameras' : '机器人视角摄像头（AI 可见）'}>
          <div className="eng-panel eng-cam-card">
            <div className="eng-panel-hd">
              <div className="eng-cam-hd-left">
                <span>{isEn ? 'TOP · Overhead' : 'TOP · 俯视'}</span>
                <span
                  className="eng-vis-badge ai"
                  title={isEn ? 'Overhead camera visible to VLM & active VLA policy' : '机器人俯视镜头：供 VLM 扫描盘点与当前 VLA 策略闭环使用'}
                >
                  {isEn ? '🤖 AI Visible · View 1' : '🤖 AI 可见 · 视角 1'}
                </span>
              </div>
              <span className="eng-panel-hd-meta">
                {topRole?.mode === 'bypass_readonly'
                  ? `${topRole.resolved_device ?? '/dev/shm'} · ${isEn ? 'zero-lock relay' : '零争用旁路'}`
                  : topRole?.online
                    ? `${topRole.resolved_device ?? 'V4L2'} · ${topRole.width ?? 640}×${topRole.height ?? 480}`
                    : isEn
                      ? 'standby'
                      : '待接管'}
              </span>
            </div>
            <div className="eng-cam-viewport">
              {topRole?.online ? (
                <img
                  ref={topImgRef}
                  src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
                  alt="TOP camera live stream"
                  className="eng-cam-img"
                />
              ) : (
                <div className="eng-cam-placeholder">
                  {isEn
                    ? `TOP camera standby (${activeSummary?.top_camera || 'see config.yaml'})`
                    : `TOP 俯视相机待接管（${activeSummary?.top_camera || '见 config.yaml'}）`}
                </div>
              )}
              {connGuard.isOffline && (
                <div className="eng-cam-offline-mask">
                  <span>🔌 {isEn ? 'Disconnected' : '服务已断开 · 画面已停止'}</span>
                </div>
              )}
            </div>
          </div>

          <div className="eng-panel eng-cam-card">
            <div className="eng-panel-hd">
              <div className="eng-cam-hd-left">
                <span>{isEn ? 'WRIST · Gripper' : 'WRIST · 腕部'}</span>
                <span
                  className="eng-vis-badge ai"
                  title={
                    isEn
                      ? 'Wrist camera (rot180 upright) visible to VLM & active VLA policy'
                      : '机器人腕部镜头（已 rot180 正立）：供 VLM 辅助确认与当前 VLA 策略闭环使用'
                  }
                >
                  {isEn ? '🤖 AI Visible · View 2' : '🤖 AI 可见 · 视角 2'}
                </span>
              </div>
              <span className="eng-panel-hd-meta">
                {wristRole?.mode === 'bypass_readonly'
                  ? `${wristRole.resolved_device ?? '/dev/shm'} · ${isEn ? 'upright relay' : '正立旁路'}`
                  : wristRole?.online
                    ? `rot180=${String(wristRole.rotate_180 ?? true)}`
                    : isEn
                      ? 'standby'
                      : '待接管'}
              </span>
            </div>
            <div className="eng-cam-viewport">
              {wristRole?.online ? (
                <img
                  ref={wristImgRef}
                  src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
                  alt="WRIST camera live stream"
                  className="eng-cam-img"
                />
              ) : (
                <div className="eng-cam-placeholder">
                  {isEn
                    ? `WRIST camera standby (${activeSummary?.wrist_camera || 'see config.yaml'})`
                    : `WRIST 腕部相机待接管（${activeSummary?.wrist_camera || '见 config.yaml'}）`}
                </div>
              )}
              {connGuard.isOffline && (
                <div className="eng-cam-offline-mask">
                  <span>🔌 {isEn ? 'Disconnected' : '服务已断开 · 画面已停止'}</span>
                </div>
              )}
            </div>
          </div>

          <div className="eng-panel eng-inv-strip" aria-label={isEn ? 'Dual-cam measured mat and bin counts' : '双摄实测绿垫与仓位计数'}>
            {(['guoren', 'nangua', 'mahua'] as const).map((sku) => {
              const binCount =
                sku === 'guoren'
                  ? snapshot.inventory.bin_left
                  : sku === 'nangua'
                    ? snapshot.inventory.bin_middle
                    : snapshot.inventory.bin_right
              return (
                <div
                  key={sku}
                  className="eng-inv-cell"
                  title={
                    snapshot.inventory.source === 'unscanned'
                      ? isEn
                        ? 'Not yet scanned by dual-cam VLM'
                        : '尚未执行双摄 VLM 盘点'
                      : isEn
                        ? `Last scan: mat ${snapshot.inventory[sku]} / bin ${binCount}`
                        : `最近双摄实测：绿垫 ${snapshot.inventory[sku]} 包 / 归仓 ${binCount} 包`
                  }
                >
                  <span className="eng-inv-dot" style={{ background: SKU_META[sku].color }} />
                  <span className="eng-inv-name">{isEn ? SKU_SHORT_EN[sku] : SKU_SHORT_2[sku]}</span>
                  <strong>
                    {snapshot.inventory.source === 'unscanned' ? '—' : `${snapshot.inventory[sku]}/${binCount}`}
                  </strong>
                </div>
              )
            })}
          </div>
        </section>

        {/* Center Column: MAIN 4:3 Camera (Human-Only) + Read-Only 6-DoF & Rest Envelope Telemetry */}
        <section className="eng-center-col" aria-label={isEn ? 'Main camera & live joint telemetry' : '主视角监控与实测关节遥测'}>
          <div className="eng-panel eng-main-cam-card">
            <div className="eng-panel-hd">
              <div className="eng-cam-hd-left">
                <span>{isEn ? 'MAIN · 3rd-Person View' : 'MAIN · 第三视角主摄'}</span>
                <span
                  className="eng-vis-badge human"
                  title={
                    isEn
                      ? 'Human operator view only — strictly excluded from VLM / LLM / VLA'
                      : '仅用于人类操作者第三视角观察与录屏，代码层严禁传入 VLM / LLM / VLA'
                  }
                >
                  {isEn ? '👁 Human-Only · Hidden from AI' : '👁 仅人类观察 · AI 不可见'}
                </span>
              </div>
              <span className="eng-panel-hd-meta">
                {mainRole?.online
                  ? `${mainRole.resolved_device ?? 'V4L2'} · ${mainRole.width ?? 1280}×${mainRole.height ?? 960}`
                  : isEn
                    ? 'standby'
                    : '待连接'}
              </span>
            </div>
            <div className="eng-cam-viewport">
              {mainRole?.online ? (
                <img
                  ref={mainImgRef}
                  src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
                  alt="MAIN camera live stream"
                  className="eng-cam-img"
                />
              ) : (
                <div className="eng-cam-placeholder">
                  {isEn
                    ? `MAIN 3rd-person camera (${activeSummary?.main_camera || 'see config.yaml cameras.main'})`
                    : `MAIN 第三视角相机（${activeSummary?.main_camera || '见 config.yaml cameras.main'}）`}
                </div>
              )}
              {connGuard.isOffline && (
                <div className="eng-cam-offline-mask">
                  <span>🔌 {isEn ? 'Service Disconnected · Live Video Paused' : '后端服务已断开 · 实时画面已停止更新'}</span>
                </div>
              )}

              {/* Frosted-Glass System 2/1/0 ReAct Cycle HUD anchored top-left over MAIN 3rd-person camera */}
              <SystemLoopMiniHud
                loopState={{
                  ...reactLoopHud,
                  active: reactLoopHud.active || isStreaming || autoSortMode !== 'off',
                  safetyLevel,
                  estopLatched: snapshot.estop_latched || reactLoopHud.estopLatched,
                  collisionHardLocked: Boolean(snapshot.collision_hard_locked) || reactLoopHud.collisionHardLocked,
                  workerState: connGuard.isOffline ? 'disconnected' : snapshot.worker_state,
                  rates: {
                    ...reactLoopHud.rates,
                    s1VlaHz:
                      snapshot.arm_pose.control_hz > 0
                        ? snapshot.arm_pose.control_hz
                        : reactLoopHud.rates.s1VlaHz,
                  },
                }}
                activePolicyLabel={getPolicyShortName({
                  id: activePolicyId,
                  family: snapshot.policy_family || 'smolvla',
                })}
                activeVlmLabel={
                  activeChatModel || health?.active_pipeline?.vision_vlm?.model || 'alice-sys2-qwen3vl-4b-instruct:v1'
                }
                variant="naive-main-tl"
                isEn={isEn}
                safetyLevel={safetyLevel}
                loopMode={autoSortMode}
                onClearCollisionLock={handleClearCollisionLock}
                clearingCollisionLock={clearingCollisionLock}
              />
            </div>
          </div>

          {/* Hardware Telemetry & Direct Zero-LLM Hot-Switch Controls */}
          <div className="eng-panel eng-telemetry-dock">
            <div className="eng-pose-summary-bar">
              <div className="eng-pose-badges">
                <span className={`eng-mode-chip mode-${activeLayer}`}>
                  {snapshot.estop_latched
                    ? 'ESTOP_HOLD'
                    : snapshot.worker_state === 'returning_rest' || activeLayer === 'system0_retract'
                      ? 'GO_REST'
                      : snapshot.worker_state === 'running_sort' || activeLayer === 'system1_vla'
                        ? isEn
                          ? 'VLA_RUN · Native'
                          : 'VLA_RUN · 原生透传'
                        : 'IDLE'}
                </span>
                <span className={`eng-rest-badge ${inRestEnvelope ? 'in-rest' : 'out-rest'}`}>
                  {inRestEnvelope
                    ? isEn
                      ? `✓ Rest OK (${restDeltaDeg.toFixed(1)}°)`
                      : `✓ Rest 在位 (${restDeltaDeg.toFixed(1)}°)`
                    : isEn
                      ? `⚠ Off Rest (${restDeltaDeg.toFixed(1)}°)`
                      : `⚠ 偏离 Rest (${restDeltaDeg.toFixed(1)}°)`}
                </span>
                <span>
                  {isEn ? 'Rate' : '控频'}: <b>{snapshot.arm_pose.control_hz.toFixed(1)} Hz</b>
                </span>
                <span>
                  {isEn ? 'Cap' : '时长'}:{' '}
                  <b>
                    {isArmMoving && typeof snapshot.arm_pose.elapsed_s === 'number'
                      ? `${snapshot.arm_pose.elapsed_s.toFixed(1)}s / `
                      : ''}
                    {activeSummary?.max_duration_s ?? snapshot.arm_pose.max_duration_s ?? 20}s
                  </b>
                </span>
                <span>
                  {isEn ? 'Stop-on-Rest' : '回位早停'}:{' '}
                  <b>
                    {(activeSummary?.stop_on_rest ?? snapshot.arm_pose.stop_on_rest ?? true) ? 'ON' : 'OFF'}
                  </b>
                </span>
              </div>
              {isRealConnected && (
                <button
                  type="button"
                  className="eng-mini-btn"
                  disabled={isArmMoving || busy !== null}
                  onClick={() =>
                    void disconnectWorker(
                      snapshot.estop_latched ? 'estop_disconnect_release_torque' : 'operator_disconnect',
                      { fromEstop: snapshot.estop_latched },
                    )
                  }
                >
                  {isEn ? '⏏ Disconnect' : '⏏ 断开并卸力'}
                </button>
              )}
            </div>

            <div className="eng-vla-switch-bar" aria-label={isEn ? 'VLA Model Switcher' : 'VLA 策略热切换栏'}>
              <span className="eng-direct-label">{isEn ? 'VLA Policy:' : 'VLA 策略:'}</span>
              <div className="eng-vla-pill-row">
                {manifestPolicies.map((pol) => {
                  const isCurrent = pol.id === activePolicyId
                  const gate = getPolicyGateBadge(pol, isEn)
                  const isLoadingThis = switchingPolicyId === pol.id
                  const vram = pol.estimated_vram_gb ?? pol.vram_estimate_gb
                  return (
                    <button
                      key={pol.id}
                      type="button"
                      className={`eng-vla-pill ${isCurrent ? 'active' : ''} ${pol.weights_present ? 'ready' : 'missing'}`}
                      style={isCurrent ? { borderColor: getPolicyColor(pol.family) } : undefined}
                      disabled={isCurrent || !canHotSwitchPolicy || isWarming}
                      onClick={() => void selectOrSwitchVlaPolicy(pol.id)}
                      title={
                        isRealConnected
                          ? isEn
                            ? `Zero-drop hot-switch in IDLE to ${pol.id} (${vram.toFixed(1)} GB · ${pol.inference_precision ?? ''})`
                            : `在 IDLE 持位状态零掉臂热切换至 ${pol.id}（${vram.toFixed(1)} GB · ${pol.inference_precision ?? ''}）`
                          : isEn
                            ? `Select ${pol.id} in config.yaml`
                            : `选中 ${pol.id} 并写入 config.yaml`
                      }
                    >
                      <span className={`eng-vla-dot ${pol.weights_present ? 'ok' : 'miss'}`} />
                      <strong>{isLoadingThis ? '⏳' : getPolicyShortName(pol)}</strong>
                      <span className="eng-vla-meta">{vram.toFixed(1)}G</span>
                      <span className={`eng-vla-gate ${gate.tone}`} title={gate.title}>
                        {gate.tone === 'pass'
                          ? isEn
                            ? 'EVAL PASS'
                            : '离线全过'
                          : isEn
                            ? 'EVAL NOTE'
                            : '离线提示'}
                      </span>
                    </button>
                  )
                })}
              </div>
              {policySwitchError && <span className="eng-vla-err">{policySwitchError}</span>}
            </div>

            <div className="eng-direct-bar" aria-label={isEn ? 'Zero-LLM direct hardware hot-switch buttons' : '直连硬件热切换调试按钮（零 LLM）'}>
              <span className="eng-direct-label">{isEn ? 'Direct (0-LLM):' : '直控 (零LLM):'}</span>
              <button
                type="button"
                className="eng-mini-btn"
                disabled={!isRealConnected || isChatFrozen || isWarming}
                onClick={() => void directPickSku('guoren')}
                title={
                  isEn
                    ? 'Direct /api/vla/sort for Macadamia Crisp (Left bin) with live preemption'
                    : '直连 /api/vla/sort 抓取夏威夷果仁酥（左仓），支持运行中热切换'
                }
              >
                {isEn ? '🥜 Macad.' : '🥜 直抓果仁'}
              </button>
              <button
                type="button"
                className="eng-mini-btn"
                disabled={!isRealConnected || isChatFrozen || isWarming}
                onClick={() => void directPickSku('nangua')}
                title={
                  isEn
                    ? 'Direct /api/vla/sort for Pumpkin Seed Crisp (Middle bin) with live preemption'
                    : '直连 /api/vla/sort 抓取南瓜仁酥（中仓），支持运行中热切换'
                }
              >
                {isEn ? '🎃 Pumpk.' : '🎃 直抓南瓜'}
              </button>
              <button
                type="button"
                className="eng-mini-btn"
                disabled={!isRealConnected || isChatFrozen || isWarming}
                onClick={() => void directPickSku('mahua')}
                title={
                  isEn
                    ? 'Direct /api/vla/sort for Fried Dough Twist (Right bin) with live preemption'
                    : '直连 /api/vla/sort 抓取小麻花（右仓），支持运行中热切换'
                }
              >
                {isEn ? '🥨 Twist' : '🥨 直抓麻花'}
              </button>
              <button
                type="button"
                className="eng-mini-btn"
                disabled={!isRealConnected || isChatFrozen || isWarming}
                onClick={() => void directInspectStation()}
                title={
                  isEn
                    ? 'Direct /api/vlm/inspect (TOP + WRIST only) to refresh station counts'
                    : '直连 /api/vlm/inspect（仅 TOP+WRIST）刷新台面计数'
                }
              >
                {isEn ? '🔍 Scan' : '🔍 扫描'}
              </button>
              <button
                type="button"
                className="eng-mini-btn"
                disabled={!isRealConnected || isChatFrozen || isWarming}
                onClick={() => void directCancelHold()}
                title={
                  isEn
                    ? 'Preempt active VLA or Return-to-Rest and hold current position (IDLE, torque kept)'
                    : '立即中断当前 VLA 或回 Rest 并在原地持位（IDLE，不卸力）'
                }
              >
                {isEn ? '⏸ Pause Hold' : '⏸ 暂停持位'}
              </button>
            </div>

            <div className="eng-joint-strip">
              {JOINT_ORDER.map(({ key, label }) => {
                const val = snapshot.arm_pose.joints_deg?.[key] ?? REST_POSE_DEG[key]
                const rest = REST_POSE_DEG[key]
                const dev = Math.abs(val - rest)
                const pct = Math.min(100, (dev / 120) * 100)
                return (
                  <div key={key} className="eng-joint-cell">
                    <div className="eng-joint-top">
                      <span>{label}</span>
                      <span>{val.toFixed(1)}°</span>
                    </div>
                    <div className="eng-joint-bar-bg">
                      <div className="eng-joint-bar-fill" style={{ width: `${pct}%` }} />
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </section>

        {/* Right Column: Chatbot Shell -> Harness Exoskeleton -> Multi-Round ReAct Loop */}
        <aside
          className={`eng-panel eng-chat-panel ${isChatFrozen ? 'is-estop-frozen' : ''}`}
          aria-label={isEn ? 'Alice Chatbot · Harness ReAct Dialog' : 'Alice Chatbot · Harness ReAct 对话框'}
        >
          <div className="eng-chat-body-shell" ref={chatFrozenBodyRef} aria-hidden={isChatFrozen}>
          <div className="eng-chat-header">
            <div className="eng-chat-title-row">
              <div className="eng-chat-title">
                <span className={`eng-status-dot ${isChatFrozen ? 'estop' : 'ready'}`} />
                <strong>{isEn ? 'Alice Chatbot · ReAct Loop' : 'Alice Chatbot · ReAct 闭环'}</strong>
              </div>
              <div className="eng-chat-header-actions">
                <ContextMemoryPanel
                  sessionId={sessionId}
                  contextState={contextState}
                  isEn={isEn}
                  theme={theme}
                  placement="down"
                  disabled={isChatFrozen}
                  onRefresh={() => refreshContextState(sessionId)}
                  onCompact={handleCompactContext}
                  onChangeMemoryMode={handleChangeMemoryMode}
                />
                <button
                  type="button"
                  className={`eng-mini-btn ${logsOpen ? 'active' : ''}`}
                  disabled={isChatFrozen}
                  onClick={() => setLogsOpen((v) => !v)}
                >
                  {isEn ? `IPC Logs (${logs.length})` : `IPC 日志 (${logs.length})`}
                </button>
                <button
                  type="button"
                  className="eng-mini-btn"
                  disabled={isChatFrozen}
                  onClick={() => void handleClearChat()}
                >
                  {isEn ? 'New Chat' : '新对话'}
                </button>
              </div>
            </div>

            {/* Interactive System 2 & Dual-Camera VLM Model Switcher (Synced to config/config.yaml) */}
            <div className="eng-api-bar">
              <label
                className="eng-api-select-wrap"
                title={
                  isEn
                    ? 'Switch System 2 ReAct & Dual-Cam VLM model live (saved to config/config.yaml)'
                    : '实时切换 System 2 ReAct & 双摄 VLM 模型（自动写入 config/config.yaml）'
                }
              >
                <span className="eng-api-tag">{isEn ? 'Model' : '模型'}</span>
                <select
                  className="eng-api-select"
                  value={activeModelKey}
                  disabled={switchingModel || isChatFrozen}
                  onChange={(e) => void switchAiVlmModel(e.target.value)}
                >
                  {!AI_VLM_MODEL_PRESETS.some((p) => p.id === activeModelKey) && (
                    <option value={activeModelKey}>
                      {activeProvider} · {activeChatModel}
                    </option>
                  )}
                  {AI_VLM_MODEL_PRESETS.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </label>
              {activeProvider === 'openai' && (
                <label
                  className="eng-cot-select-wrap"
                  title={
                    isEn
                      ? 'OpenAI reasoning effort (gpt-6.2 min low; gpt-5.4 supports none)'
                      : 'OpenAI 思考档位（gpt-6.2 最低 low；gpt-5.4 支持 none）'
                  }
                >
                  <span className="eng-api-tag">{isEn ? 'Think' : '思考'}</span>
                  <select
                    className="eng-api-select"
                    value={activeEffort}
                    disabled={switchingModel || isChatFrozen}
                    onChange={(e) => void switchReasoningEffort(e.target.value as ReasoningEffort)}
                  >
                    {!activeChatModel.toLowerCase().startsWith('gpt-6') && <option value="none">none</option>}
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                  </select>
                </label>
              )}
              <span
                className="eng-vlm-chip"
                title={isEn ? 'TOP + WRIST robot views only (MAIN excluded)' : '仅使用 TOP+WRIST 双机器人视角（不含 MAIN）'}
              >
                👁 TOP+WRIST
              </span>
            </div>
            {autoSortMode !== 'off' && !isChatFrozen && (
              <div className={`eng-autosort-banner mode-${autoSortMode}`} role="status">
                <span className="eng-autosort-dot" />
                <span>
                  {autoSortMode === 'sorting'
                    ? isEn
                      ? `Auto Sorting active (Cycle #${Math.max(1, autoSortCycleCount)}) · Running VLM scan & VLA pick-and-place…`
                      : `自动分拣运行中（第 ${Math.max(1, autoSortCycleCount)} 轮）· 持续 VLM 盘点与 VLA 抓放…`
                    : isEn
                      ? 'Auto Sorting watching · Place new snacks on the green mat to sort automatically'
                      : '自动分拣持续值守中 · 放上新零食后自动开抓（点击下方停止）'}
                </span>
              </div>
            )}
          </div>

          {/* Scrollable Multi-Round ReAct Conversation Feed */}
          <div className="eng-chat-scroll" ref={chatScrollRef}>
            {messages.map((msg) => {
              if (msg.role === 'event') {
                return (
                  <div key={msg.id} className={`eng-chat-event sev-${msg.sev ?? 'info'}`}>
                    <span>
                      [{msg.ts}] {msg.text}
                    </span>
                  </div>
                )
              }
              if (msg.role === 'watch_loop') {
                const entries = msg.watchEntries ?? []
                const isLiveWatch = msg.watchStatus === 'watching'
                const wOpen = expandedWatchCards[msg.id] ?? isLiveWatch
                return (
                  <div key={msg.id} className={`eng-watch-card st-${msg.watchStatus ?? 'watching'}`}>
                    <button
                      type="button"
                      className="eng-watch-card-hd"
                      aria-expanded={wOpen}
                      onClick={() => setExpandedWatchCards((prev) => ({ ...prev, [msg.id]: !wOpen }))}
                    >
                      <span className="eng-watch-card-title">
                        <span className={`eng-watch-pulse ${isLiveWatch ? 'live' : ''}`} />
                        <strong>
                          {isLiveWatch
                            ? isEn
                              ? `🔄 Auto-Sort Watch Loop (${msg.watchTicks ?? 0} scans)`
                              : `🔄 自动分拣循环值守日志（已观测 ${msg.watchTicks ?? 0} 次）`
                            : msg.watchStatus === 'woken'
                              ? isEn
                                ? `🎯 New Items Detected · Woke ReAct (${msg.watchTicks ?? 0} scans)`
                                : `🎯 发现新零食 · 已唤醒分拣（共观测 ${msg.watchTicks ?? 0} 次）`
                              : isEn
                                ? `⏹ Watch Loop Stopped (${msg.watchTicks ?? 0} scans)`
                                : `⏹ 自动分拣值守已结束（共观测 ${msg.watchTicks ?? 0} 次）`}
                        </strong>
                      </span>
                      <span className="eng-watch-card-toggle">
                        {msg.ts} {wOpen ? '▾' : '▸'}
                      </span>
                    </button>
                    {wOpen && entries.length > 0 && (
                      <ul className="eng-watch-log-list">
                        {entries.map((ent, idx) => (
                          <li key={`${msg.id}-${idx}`} className={`eng-watch-log-row tone-${ent.tone ?? 'info'}`}>
                            <span className="eng-watch-log-ts">[{ent.ts}]</span>
                            <span>
                              {ent.icon} {ent.text}
                            </span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                )
              }
              const steps = msg.harnessSteps ?? []
              const hasSteps = steps.length > 0
              const stepsOpen = expandedSteps[msg.id] ?? hasSteps
              const hasCot = Boolean(msg.reasoning && msg.reasoning.trim())
              const cotOpen = expandedCot[msg.id] ?? Boolean(msg.streaming && hasCot)
              return (
                <div key={msg.id} className={`eng-msg-row role-${msg.role}`}>
                  <div className={`eng-bubble role-${msg.role}`}>
                    {hasSteps && (
                      <div className="eng-steps-box">
                        <button
                          type="button"
                          className="eng-steps-toggle"
                          aria-expanded={stepsOpen}
                          onClick={() => setExpandedSteps((prev) => ({ ...prev, [msg.id]: !stepsOpen }))}
                        >
                          <span>
                            {stepsOpen ? '▾' : '▸'}{' '}
                            {isEn ? `⛓ ReAct Thinking & Steps (${steps.length})` : `⛓ ReAct 完整思维链（${steps.length} 步）`}
                          </span>
                          <span className="eng-steps-last">{steps[steps.length - 1]?.label}</span>
                        </button>
                        {stepsOpen && (
                          <ol className="eng-steps-inline-list">
                            {steps.map((st) => (
                              <li key={st.step} className={`eng-steps-inline-item st-${st.status}`}>
                                <span className="eng-steps-idx">{st.step}</span>
                                <div className="eng-steps-body">
                                  <div className="eng-steps-line1">
                                    <strong>{st.label}</strong>
                                    <span>{st.latency_ms} ms</span>
                                  </div>
                                  <StepThoughtDetails step={st} isEn={isEn} />
                                </div>
                              </li>
                            ))}
                          </ol>
                        )}
                      </div>
                    )}

                    {hasCot && (
                      <div className="eng-cot-box">
                        <button
                          type="button"
                          className="eng-cot-toggle"
                          aria-expanded={cotOpen}
                          onClick={() => setExpandedCot((prev) => ({ ...prev, [msg.id]: !cotOpen }))}
                        >
                          <span>
                            {cotOpen ? '▾' : '▸'}{' '}
                            {isEn
                              ? `🧠 System 2 Reasoning (${msg.reasoning!.length} chars`
                              : `🧠 System 2 推理链（${msg.reasoning!.length} 字`}
                            {msg.meta?.usage?.reasoning_tokens ? ` · ${msg.meta.usage.reasoning_tokens} tok` : ''}
                            {isEn ? ')' : '）'}
                          </span>
                        </button>
                        {cotOpen && <pre className="eng-cot-inline-pre">{msg.reasoning}</pre>}
                      </div>
                    )}

                    {msg.tools && msg.tools.length > 0 && (
                      <div className="eng-tool-list">
                        {msg.tools.map((t) => {
                          const tOpen = Boolean(expandedToolJson[t.callId])
                          return (
                            <div key={t.callId} className={`eng-tool-card st-${t.status}`}>
                              <button
                                type="button"
                                className="eng-tool-hd-btn"
                                aria-expanded={tOpen}
                                onClick={() => setExpandedToolJson((prev) => ({ ...prev, [t.callId]: !tOpen }))}
                              >
                                <span className="eng-tool-name">
                                  {tOpen ? '▾' : '▸'} ⚙ {t.name}
                                </span>
                                <span className="eng-tool-st">
                                  {t.status === 'running'
                                    ? isEn
                                      ? 'Running…'
                                      : '执行中…'
                                    : t.status === 'ok'
                                      ? 'OK'
                                      : isEn
                                        ? 'Stopped'
                                        : '中止/待裁决'}
                                </span>
                              </button>
                              <div className="eng-tool-summary">{t.summary}</div>
                              {tOpen && (
                                <pre className="eng-tool-json">
                                  {JSON.stringify({ arguments: t.args ?? {}, result: t.result ?? {} }, null, 2)}
                                </pre>
                              )}
                            </div>
                          )
                        })}
                      </div>
                    )}

                    <div className="eng-bubble-text">
                      {msg.text ||
                        (msg.streaming
                          ? isEn
                            ? 'Running ReAct loop & syncing hardware observations…'
                            : 'ReAct 闭环推理与真机观测同步中…'
                          : '')}
                      {msg.streaming && <span className="eng-caret" />}
                    </div>

                    <div className="eng-bubble-foot">
                      <span>{msg.ts}</span>
                      {msg.meta?.provider && (
                        <span className={`eng-meta-pill ${msg.meta.fallbackUsed ? 'fallback' : ''}`}>
                          {formatProviderLabel(msg.meta)}
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              )
            })}
          </div>

          {logsOpen && (
            <div className="eng-logs-drawer">
              <div className="eng-logs-drawer-hd">
                <span>{isEn ? 'Live IPC / WS Diagnostic Stream (vla-ipc-v2)' : '实时 IPC / WS 诊断流（vla-ipc-v2）'}</span>
                <div style={{ display: 'flex', gap: 6 }}>
                  <button
                    type="button"
                    className="eng-mini-btn"
                    onClick={() => {
                      setLogsOpen(false)
                      setActiveTab('traces')
                    }}
                  >
                    {isEn ? '🗂 Session Logs →' : '🗂 按会话查看完整日志 →'}
                  </button>
                  <button type="button" className="eng-mini-btn" onClick={() => setLogsOpen(false)}>
                    {isEn ? 'Hide' : '收起'}
                  </button>
                </div>
              </div>
              <ul className="eng-log-list">
                {logs.length === 0 ? (
                  <li className="eng-log-row">{isEn ? 'Waiting for events…' : '等待事件流…'}</li>
                ) : (
                  logs.map((entry) => (
                    <li key={entry.id} className={`eng-log-row sev-${entry.sev}`}>
                      [{entry.ts}] {entry.text}
                    </li>
                  ))
                )}
              </ul>
            </div>
          )}

          {/* Streamlined 3-Control Chatbot Action Bar: ① E-Stop · ② Return Rest · ③ Continuous Auto Sorting Mode */}
          <div className="eng-chat-ctrl-bar" aria-label={isEn ? 'Robot safety and auto-sorting bar' : '机械臂安全与自动分拣控制栏'}>
            <button
              type="button"
              className={`eng-ctrl-estop ${isChatFrozen ? 'latched' : ''}`}
              disabled={isChatFrozen}
              onClick={() => void triggerEstop('chatbot_estop_button')}
              title={
                isEn
                  ? 'Hardware privileged bypass (<1 ms SIGUSR1): locks current pose with torque held and freezes chat'
                  : '硬件特权旁路 (<1 ms SIGUSR1)：原地锁死当前关节角不掉臂，冻结右侧对话框并弹出恢复/断开连接'
              }
            >
              {isChatFrozen
                ? isEn
                  ? '🛑 E-Stop Latched (Frozen)'
                  : '🛑 急停已触发（已冻结）'
                : isEn
                  ? '🛑 E-Stop (Hold Torque)'
                  : '🛑 急停（持位不卸力）'}
            </button>

            <button
              type="button"
              className="eng-ctrl-rest"
              disabled={isChatFrozen || isWarming || !isRealConnected}
              onClick={() => void directReturnToRest()}
              title={
                isEn
                  ? 'Direct POST /api/vla/return-to-rest (<35 ms preemption, zero LLM)'
                  : '直连 POST /api/vla/return-to-rest（<35 ms 立即抢占并安全归位，不经 LLM）'
              }
            >
              {isEn ? '↩ Return Rest' : '↩ 回 Rest'}
            </button>

            <button
              type="button"
              className={`eng-ctrl-autosort-btn ${autoSortMode !== 'off' ? 'is-running' : ''}`}
              disabled={isChatFrozen || isWarming || !isRealConnected || reactLoopHud.collisionHardLocked}
              aria-pressed={autoSortMode !== 'off'}
              onClick={toggleAutoSortMode}
              title={
                autoSortMode === 'off'
                  ? isEn
                    ? 'Start continuous VLM + VLA auto sorting: clears all items on the mat and keeps watching for newly placed snacks'
                    : '开启持续自动分拣模式：自动盘点并逐包清空绿垫，清完后保持值守，放上新零食即自动开抓'
                  : isEn
                    ? 'Stop continuous auto sorting mode and return to manual chat'
                    : '停止持续自动分拣模式，恢复手动自然语言对话'
              }
            >
              {autoSortMode === 'off'
                ? isEn
                  ? '🤖 Auto Sorting'
                  : '🤖 自动分拣模式'
                : isEn
                  ? '⏹ Stop Auto Sort'
                  : '⏹ 停止自动分拣'}
            </button>
          </div>

          {/* Multi-Line Harness Chat Composer with Italic Translucent Ghost Prompt Hint */}
          <form
            className="eng-composer"
            onSubmit={(e) => {
              e.preventDefault()
              if (!isChatFrozen) void sendHarnessMessage(chatInput)
            }}
          >
            <div className="eng-composer-input-wrap">
              <textarea
                className="eng-composer-input"
                rows={2}
                disabled={isChatFrozen}
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                onKeyDown={handleComposerKeyDown}
                placeholder={isChatFrozen ? composerPlaceholder : ''}
                aria-label={isEn ? 'Natural-language command input' : '自然语言指挥输入框'}
              />
              {chatInput.length === 0 && !isChatFrozen && (
                <span className="eng-ghost-prompt" aria-hidden="true">
                  {activeGhostHint}
                </span>
              )}
            </div>
            {isStreaming ? (
              <button
                type="button"
                className="eng-send-btn stop"
                disabled={isChatFrozen}
                onClick={() => {
                  if (autoSortModeRef.current !== 'off') {
                    stopAutoSortMode('ui_stop_button', { cancelTurn: true })
                  } else {
                    void cancelActiveTurn('ui_stop_button')
                  }
                }}
              >
                {isEn ? 'Stop' : '停止'}
              </button>
            ) : (
              <button type="submit" className="eng-send-btn" disabled={isChatFrozen || !chatInput.trim()}>
                {isEn ? 'Send' : '发送'}
              </button>
            )}
          </form>
          </div>

          {/* Frozen Right-Side Dialog Overlay on E-Stop: Two Explicit Choices (Resume / Disconnect) */}
          {isChatFrozen && (
            <div
              className="eng-chat-estop-overlay"
              role="alertdialog"
              aria-modal="false"
              aria-label={isEn ? 'E-Stop Latched · Chat Frozen' : '急停已触发 · 对话框已冻结'}
            >
              <div className="eng-chat-estop-card" ref={estopOverlayCardRef} tabIndex={-1}>
                <div className="eng-chat-estop-badge">
                  {isEn ? '🛑 E-STOP LATCHED · CHAT FROZEN' : '🛑 E-STOP LATCHED · 对话框已冻结'}
                </div>
                <h4>{isEn ? 'Robot Arm Locked in Place (Torque Held)' : '机械臂已原地持位锁死'}</h4>
                <p className="eng-chat-estop-reason">
                  {isEn ? 'Source:' : '触发来源：'} <code>{snapshot.estop_reason ?? 'operator_estop'}</code>
                </p>
                <div className="eng-chat-estop-notes">
                  <div>
                    <strong>{isEn ? 'Resume' : '恢复'}</strong>
                    {isEn
                      ? ': Keep holding torque, clear E-Stop latch, and unlock the chat panel.'
                      : '：保持当前持位力矩，解除急停锁并解冻右侧对话框继续操作。'}
                  </div>
                  <div>
                    <strong>{isEn ? 'Disconnect (Ctrl+C equiv.)' : '断开连接（等价 Ctrl+C）'}</strong>
                    {isEn ? (
                      <>
                        : Stop the hardware worker, <strong>release all motor torque</strong>, and return to the Startup Gate.
                      </>
                    ) : (
                      <>
                        ：终止真机控制进程、<strong>释放全部电机力矩（卸力）</strong>并回到进入前的启动门禁（Gate）。
                      </>
                    )}
                  </div>
                  <div className="eng-chat-estop-warn">
                    {isEn
                      ? '⚠️ If the arm is suspended mid-air, support it by hand before clicking Disconnect.'
                      : '⚠️ 若机械臂当前处于悬空姿态，点击「断开连接」前请先用手托住臂身，防止卸力下坠。'}
                  </div>
                </div>
                {estopActionError && <div className="eng-chat-estop-err">{estopActionError}</div>}
                <div className="eng-estop-action-row">
                  <button
                    type="button"
                    className="eng-estop-btn resume"
                    disabled={busy !== null}
                    onClick={() => void resumeFromEstop()}
                  >
                    {busy === 'resume_estop' ? (isEn ? '⏳ Resuming…' : '⏳ 恢复中…') : isEn ? '▶ Resume' : '▶ 恢复'}
                  </button>
                  <button
                    type="button"
                    className="eng-estop-btn disconnect"
                    disabled={busy !== null}
                    onClick={() => void disconnectWorker('estop_disconnect_release_torque', { fromEstop: true })}
                  >
                    {busy === 'disconnect'
                      ? isEn
                        ? '⏳ Disconnecting…'
                        : '⏳ 断开并卸力中…'
                      : isEn
                        ? '⏏ Disconnect'
                        : '⏏ 断开连接'}
                  </button>
                </div>
              </div>
            </div>
          )}
        </aside>
      </main>

      {/* Tab 2: 3-Diagram Harness & Standalone ReAct State Machine View */}
      {activeTab === 'flow' && (
        <HarnessFlowView activeLayer={activeLayer} isStreaming={isStreaming} refreshKey={flowRefreshKey} uiLang={uiLang} />
      )}

      {/* Tab 3: Live Message Exchange & Full Preserved CoT Debugger */}
      {activeTab === 'traces' && (
        <InteractionTraceView
          traces={traces}
          onRefresh={() => void refreshTraces()}
          onClear={() => void clearTraces()}
          uiLang={uiLang}
        />
      )}

      {/* Tab 4: 16 GB Sequential 3-Model Direct Comparison View */}
      {activeTab === 'compare' && (
        <PolicyCompareView
          policies={manifestPolicies}
          isRealConnected={isRealConnected}
          uiLang={uiLang}
        />
      )}

      {/* Minimalist Config-Driven Startup Gate (`PASS` vs `SHALL NOT PASS`) */}
      {showStartupGate && (
        <div className="eng-modal-backdrop eng-gate-backdrop" role="presentation">
          <div
            className="eng-modal eng-gate-modal eng-gate-modal-compact"
            role="dialog"
            aria-modal="true"
            aria-label="Config 启动门禁（PASS / SHALL NOT PASS）"
          >
            <div className="eng-modal-hd">
              <div className="eng-node-modal-title-wrap">
                <span className="eng-node-layer-pill layer-tool">
                  {isEn
                    ? `CONFIG GATE · Startup Connectivity Check (v2.0.1 · ${configFileLabel})`
                    : `CONFIG GATE · 参数配置连通性门禁 (v2.0.1 · ${configFileLabel})`}
                </span>
                <h3>
                  {isEn
                    ? `Verify ${configFileLabel}, Hardware & AI Connectivity`
                    : `启动前校验 ${configFileLabel} 与真机/AI 连通性`}
                </h3>
              </div>
              <button
                type="button"
                className="eng-btn"
                onClick={() => void toggleUiLang()}
                title={isEn ? 'Switch to Simplified Chinese' : 'Switch to English'}
              >
                {isEn ? '🌐 中文' : '🌐 EN'}
              </button>
            </div>

            <div className="eng-modal-body eng-gate-body">
              {disconnectNotice && (
                <div className="eng-gate-disconnect-notice" role="status">
                  <strong>⏏ {disconnectNotice}</strong>
                  <span>
                    {isEn
                      ? 'After inspection or power-cycling, click "Re-check config.yaml" or "✅ PASS · Enter Cockpit" below.'
                      : '排查完毕或重新上电后，可点击下方「重新检查 config.yaml」或「✅ PASS · 进入主控台」。'}
                  </span>
                </div>
              )}
              {gateState === 'checking' ? (
                <div className="eng-gate-probing-box">
                  <span className="eng-gate-spinner" aria-hidden="true" />
                  <div>
                    <strong>
                      {isEn
                        ? `Reading ${configFileLabel} and probing AI + SO-101 hardware connectivity…`
                        : `正在读取 ${configFileLabel} 并探测 AI 与 SO-101 硬件连通性…`}
                    </strong>
                    <p className="eng-modal-sub">
                      {isEn
                        ? 'Checking YAML config, .api.key secrets, live LLM response, serial bus, and V4L2 camera nodes'
                        : '校验 YAML 配置、.api.key 密钥、模型实时响应及串口/双摄设备节点'}
                    </p>
                  </div>
                </div>
              ) : (
                <>
                  {/* Direct VLM / System-2 AI Model Switcher right on the Startup Gate */}
                  <div className="eng-gate-model-switcher">
                    <div className="eng-gate-list-hd">
                      <span>
                        {isEn
                          ? `🧠 Select / Switch VLM & System-2 Model (saved to ${configFileLabel} & probed live):`
                          : `🧠 选择 / 切换 VLM & 对话大脑模型（自动写入 ${configFileLabel} 并立即重新探活）：`}
                      </span>
                      {activeProvider === 'openai' && (
                        <label className="eng-cot-select-wrap">
                          <span className="eng-api-tag">{isEn ? 'Think' : '思考'}</span>
                          <select
                            className="eng-api-select"
                            value={activeEffort}
                            disabled={switchingModel || isWarming}
                            onChange={(e) =>
                              void switchReasoningEffort(e.target.value as ReasoningEffort, { recheckGate: true })
                            }
                          >
                            {!activeChatModel.toLowerCase().startsWith('gpt-6') && <option value="none">none</option>}
                            <option value="low">low</option>
                            <option value="medium">medium</option>
                            <option value="high">high</option>
                          </select>
                        </label>
                      )}
                    </div>
                    <div className="eng-gate-preset-grid">
                      {AI_VLM_MODEL_PRESETS.map((p) => {
                        const isCurrent = p.id === activeModelKey
                        const cardProbeCls = !isCurrent
                          ? ''
                          : isAiVlmProbePassed
                            ? 'probe-ok'
                            : isAiVlmProbeFailed
                              ? 'probe-err'
                              : ''
                        return (
                          <button
                            key={p.id}
                            type="button"
                            className={`eng-gate-preset-card ${isCurrent ? 'current' : ''} ${cardProbeCls}`}
                            disabled={switchingModel || isWarming}
                            onClick={() => void switchAiVlmModel(p.id, { recheckGate: true })}
                          >
                            <div className="eng-gate-card-top">
                              <strong>{p.label}</strong>
                            </div>
                            <div className="eng-gate-card-status">
                              {isCurrent ? (
                                switchingModel ? (
                                  <span>{isEn ? '⏳ Probing…' : '⏳ 切换探测中…'}</span>
                                ) : isAiVlmProbePassed ? (
                                  <span className="ok-txt">
                                    {isEn ? '✓ Model Connected' : '✓ 模型已连通'}
                                    {activeSummary?.ai_latency_ms ? ` · ${activeSummary.ai_latency_ms} ms` : ''}
                                  </span>
                                ) : isAiVlmProbeFailed ? (
                                  <span className="err-txt" title={modelProbeErrShort}>
                                    {isEn ? '● Selected (Model Unreachable)' : '● 当前选中（模型未连通）'}
                                  </span>
                                ) : (
                                  <span>{isEn ? '● Selected (Pending Probe)' : '● 当前选中（待检查）'}</span>
                                )
                              ) : (
                                <span>{isEn ? 'Click to switch & probe' : '点击切换并探活'}</span>
                              )}
                            </div>
                          </button>
                        )
                      })}
                    </div>
                  </div>

                  {/* VLA 3-Model Policy Switcher right on the Startup Gate */}
                  {manifestPolicies.length > 0 && (
                    <div className="eng-gate-model-switcher">
                      <div className="eng-gate-list-hd">
                        <span>
                          {isEn
                            ? `🦾 Select System-1 VLA Policy (SmolVLA V2 · π₀.₅ V2 · GR00T N1.7 V2 -> saved to ${configFileLabel}; badges show 192-frame offline eval, not startup errors):`
                            : `🦾 选择 System-1 VLA 分拣策略（SmolVLA V2 · π₀.₅ V2 · GR00T N1.7 V2，写入 ${configFileLabel}；橙色标签为离线 192 帧评测提示，非启动报错）：`}
                        </span>
                      </div>
                      <div className="eng-gate-preset-grid">
                        {manifestPolicies.map((pol) => {
                          const isCurrent = pol.id === activePolicyId
                          const gate = getPolicyGateBadge(pol, isEn)
                          const vram = pol.estimated_vram_gb ?? pol.vram_estimate_gb
                          const isBusyPol = switchingPolicyId === pol.id
                          return (
                            <button
                              key={pol.id}
                              type="button"
                              className={`eng-gate-preset-card ${isCurrent ? 'current' : ''} ${
                                isCurrent ? (pol.weights_present ? 'probe-ok' : 'probe-err') : ''
                              }`}
                              disabled={Boolean(switchingPolicyId) || isWarming}
                              onClick={() => void selectOrSwitchVlaPolicy(pol.id, { recheckGate: true })}
                            >
                              <div className="eng-gate-card-top">
                                <span className={`eng-vla-dot ${pol.weights_present ? 'ok' : 'miss'}`} />
                                <strong>{getPolicyShortName(pol)}</strong>
                                <span className="eng-vla-meta">{vram.toFixed(1)} GB</span>
                                <span className={`eng-vla-gate ${gate.tone}`} title={gate.title}>{gate.text}</span>
                              </div>
                              <div className="eng-gate-card-status">
                                {isBusyPol ? (
                                  <span>{isEn ? '⏳ Switching…' : '⏳ 切换并校验中…'}</span>
                                ) : (
                                  <span className={pol.weights_present ? 'ok-txt' : 'err-txt'}>
                                    {pol.weights_present
                                      ? isCurrent
                                        ? isEn
                                          ? '✓ Active · Weights Ready'
                                          : '✓ 当前生效 · 权重就绪'
                                        : isEn
                                          ? 'Local Ready · Click to select'
                                          : '本地已就绪 · 点击切换'
                                      : isEn
                                        ? 'Weights not pulled (pull_policy.py)'
                                        : '权重未下载（需 pull_policy.py）'}
                                    {pol.offline_v2_metrics
                                      ? ` · H15 ${pol.offline_v2_metrics.h15_arm5_mae_deg}°`
                                      : ''}
                                  </span>
                                )}
                              </div>
                            </button>
                          )
                        })}
                      </div>
                      {policySwitchError && <div className="eng-vla-err">⚠ {policySwitchError}</div>}
                    </div>
                  )}

                  {/* Safety Supervision Level Switcher right on the Startup Gate */}
                  <div className="eng-gate-model-switcher">
                    <div className="eng-gate-list-hd">
                      <span>
                        {isEn
                          ? `🛡 Safety Supervision Level (Tier-2A Hand Sentinel · Tier-2B VLM · L1 Collision Guard -> saved to ${configFileLabel}):`
                          : `🛡 选择安全监督等级（统一控制 Tier-2A 人手检测 / Tier-2B VLM 监督 / L1 碰撞阈值，自动写入 ${configFileLabel}）：`}
                      </span>
                    </div>
                    <div className="eng-gate-safety-grid">
                      {SAFETY_LEVEL_OPTIONS.map((opt) => {
                        const isCur = opt.id === safetyLevel
                        return (
                          <button
                            key={opt.id}
                            type="button"
                            className={`eng-gate-preset-card eng-gate-safety-card ${isCur ? 'current probe-ok' : ''}`}
                            disabled={switchingSafetyLevel || isWarming}
                            onClick={() => void switchSafetyLevel(opt.id, { silent: true })}
                          >
                            <div className="eng-gate-card-top">
                              <strong>{isEn ? opt.labelEn : opt.labelZh}</strong>
                            </div>
                            <div className="eng-gate-card-status">
                              <span>{isEn ? opt.descEn : opt.descZh}</span>
                            </div>
                          </button>
                        )
                      })}
                    </div>
                  </div>

                  {isGateFailed ? (
                    <>
                      <div className="eng-verdict-banner fail">
                        <div className="eng-verdict-badge fail">SHALL NOT PASS</div>
                        <div>
                          <strong>
                            {isEn
                              ? `Startup check failed (${displayedFailedItems.length} item${displayedFailedItems.length === 1 ? '' : 's'} failed)`
                              : `启动检查未通过（共 ${displayedFailedItems.length} 项未 PASS）`}
                          </strong>
                          <div className="eng-verdict-sub">
                            {isEn ? (
                              <>
                                Switch to another available VLM above, or update <code>{configFileLabel}</code> / add an API key and click Re-check.
                              </>
                            ) : (
                              <>
                                可直接点击上方切换其他可用 VLM 模型，或按提示修改 <code>{configFileLabel}</code> / 录入 API Key 后点「重新检查」。
                              </>
                            )}
                          </div>
                        </div>
                      </div>

                      <div className="eng-failed-list" role="list" aria-label={isEn ? 'Failed check items' : '未通过检查项列表'}>
                        {displayedFailedItems.map((item) => (
                          <div key={item.key} className="eng-failed-card" role="listitem">
                            <div className="eng-failed-card-top">
                              <strong>✗ {item.label_zh}</strong>
                              {item.config_field && <code className="eng-failed-field">{item.config_field}</code>}
                            </div>
                            {item.current_value && (
                              <div className="eng-failed-cur">
                                {isEn ? 'Current value:' : '当前状态 / 值：'} {item.current_value}
                              </div>
                            )}
                            {item.fix_hint_zh && <div className="eng-failed-hint">👉 {item.fix_hint_zh}</div>}
                          </div>
                        ))}
                      </div>

                      <div className="eng-gate-pass-footnote">
                        {isEn
                          ? `${configCheck?.passed_count ?? 0}/${configCheck?.total_count ?? 0} required checks passed. Changes take effect immediately without restarting the backend.`
                          : `其余 ${configCheck?.passed_count ?? 0}/${configCheck?.total_count ?? 0} 项必选检查已通过。无需重启后端服务，切换模型或改完配置立即生效。`}
                      </div>
                    </>
                  ) : (
                    <>
                      <div className="eng-verdict-banner pass">
                        <div className="eng-verdict-badge pass">PASS</div>
                        <div>
                          <strong>
                            {isEn
                              ? `All ${configCheck?.passed_count ?? 11}/${configCheck?.total_count ?? 11} config & connectivity checks passed`
                              : `全部 ${configCheck?.passed_count ?? 11}/${configCheck?.total_count ?? 11} 项配置与连通性检查通过`}
                          </strong>
                          <div className="eng-verdict-sub">
                            {isEn ? (
                              <>
                                Locked parameters from <code>{configFileLabel}</code>. Confirm workspace is clear before entering the cockpit.
                              </>
                            ) : (
                              <>
                                已锁定 <code>{configFileLabel}</code> 参数，确认工作台无障碍后即可进入主控台。
                              </>
                            )}
                          </div>
                        </div>
                      </div>

                      <div className="eng-pass-summary-grid" aria-label={isEn ? 'Active locked config summary' : '即将生效的唯一配置参数'}>
                        <div className="eng-pass-summary-cell highlight">
                          <span>{isEn ? 'Dialogue Brain / Dual-Cam VLM' : '对话大脑 / 独立双摄 VLM'}</span>
                          <strong>
                            {activeSummary?.ai_provider} · {activeSummary?.ai_model}
                          </strong>
                          <small>
                            VLM: {activeSummary?.vlm_provider ?? activeSummary?.ai_provider} ·{' '}
                            {activeSummary?.vlm_model ?? activeSummary?.ai_model} (TOP:
                            {activeSummary?.vlm_detail ?? 'high'}/{activeSummary?.vlm_max_image_dim ?? 768}px)
                            {activeSummary?.ai_latency_ms
                              ? ` · ${isEn ? 'RTT' : '连通'} ${activeSummary.ai_latency_ms} ms`
                              : ''}
                          </small>
                        </div>

                        <div className="eng-pass-summary-cell">
                          <span>{isEn ? 'SO-101 Follower Serial Bus' : 'SO-101 从臂串口总线'}</span>
                          <strong>{activeSummary?.follower_port || (isEn ? 'Ready' : '已就绪')}</strong>
                          <small>
                            {isEn ? 'Policy' : '策略'}: {activeSummary?.policy_id} · {isEn ? 'Cap' : '上限'}{' '}
                            {activeSummary?.max_duration_s ?? 20}s · {isEn ? 'Stop-on-Rest' : '回位早停'}{' '}
                            {(activeSummary?.stop_on_rest ?? true) ? 'ON' : 'OFF'}
                          </small>
                        </div>

                        <div className="eng-pass-summary-cell">
                          <span>{isEn ? 'AI-Visible Robot Cameras' : 'AI 可见双机器人视角'}</span>
                          <strong>TOP: {activeSummary?.top_camera}</strong>
                          <small>WRIST: {activeSummary?.wrist_camera}</small>
                        </div>

                        <div className="eng-pass-summary-cell">
                          <span>{isEn ? '3rd-Person Main Cam (Human-Only)' : '第三视角主摄（仅人类观察）'}</span>
                          <strong>{activeSummary?.main_camera || (isEn ? 'Disabled' : '未启用')}</strong>
                          <small>{isEn ? `Configured in ${configFileLabel}` : `端口与硬件参数见 ${configFileLabel}`}</small>
                        </div>
                      </div>

                      <div className="eng-gate-connect-box">
                        <div style={{ flex: 1 }}>
                          <strong>
                            {isWarming
                              ? warmupStage
                                ? `[${warmupStage.step}/${warmupStage.total}] ${warmupStage.label}`
                                : isEn
                                  ? 'Connecting SO-101 serial bus & loading active VLA weights…'
                                  : '正在接管 SO-101 串口并加载当前 VLA 模型…'
                              : isEn
                                ? 'Confirm workspace is clear and enter Cockpit'
                                : '确认台面安全后进入主控台'}
                          </strong>
                          <div className="eng-modal-sub">
                            {isEn
                              ? 'Exclusive CameraHub lease · Single-owner actor (0 ms torque drop) · Esc hold-position E-Stop'
                              : 'CameraHub 独占租约防抢占 · 单线程硬件 Actor 0 ms 掉力矩持位待命 · 支持 Esc 急停'}
                          </div>
                          {isWarming && (
                            <div className="eng-warmup-bar">
                              <div
                                className="eng-warmup-bar-fill"
                                style={{
                                  width: `${Math.min(100, Math.round(((warmupStage?.step ?? 1) / (warmupStage?.total ?? 4)) * 100))}%`,
                                }}
                              />
                            </div>
                          )}
                        </div>

                        <button
                          type="button"
                          className="eng-gate-connect-cta pass-cta"
                          disabled={isWarming || switchingModel}
                          onClick={() => void connectRealHardware()}
                        >
                          {isWarming
                            ? isEn
                              ? '⏳ Connecting…'
                              : '⏳ 正在加载进入…'
                            : isEn
                              ? '✅ PASS · Enter Cockpit'
                              : '✅ PASS · 进入主控台'}
                        </button>
                      </div>
                    </>
                  )}
                </>
              )}
            </div>

            <div className="eng-modal-ft eng-node-modal-ft">
              <div className="eng-node-modal-nav">
                <button
                  type="button"
                  className={`eng-btn ${isGateFailed ? 'primary' : ''}`}
                  disabled={gateState === 'checking' || isWarming}
                  onClick={() => void runStartupConfigCheck()}
                >
                  {isEn ? '🔄 Re-check config.yaml' : '🔄 重新检查 config.yaml'}
                </button>
                <button
                  type="button"
                  className="eng-btn"
                  disabled={isWarming}
                  onClick={() => setKeyModalOpen(true)}
                >
                  {isEn ? '🔑 API Keys (.api.key)' : '🔑 录入 API Key (.api.key)'}
                </button>
                <button type="button" className="eng-btn" onClick={() => setActiveTab('flow')}>
                  {isEn ? '🗺 Architecture' : '🗺 查看架构图'}
                </button>
                <button type="button" className="eng-btn" onClick={() => setActiveTab('traces')}>
                  {isEn ? '📜 Traces' : '📜 追踪日志'}
                </button>
                <button type="button" className="eng-btn" onClick={() => setActiveTab('compare')}>
                  {isEn ? '⚖️ Compare 3 Models' : '⚖️ 三模型对比'}
                </button>
                {onSwitchTo3dFactory && (
                  <button type="button" className="eng-btn" onClick={onSwitchTo3dFactory}>
                    {isEn ? '🏭 3D Factory Mode' : '🏭 3D 工厂模式'}
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Explicit Passive Disconnect Alert Modal (Backend Ctrl+C / Network Drop / Worker Fault) */}
      {connGuard.showDisconnectModal && (
        <div className="eng-modal-backdrop eng-disconnect-backdrop" role="presentation">
          <div
            className="eng-modal eng-disconnect-modal"
            role="alertdialog"
            aria-modal="true"
            aria-label={isEn ? 'Connection Disconnected' : '连接已断开'}
          >
            <div className="eng-modal-hd">
              <div className="eng-node-modal-title-wrap">
                <span className="eng-disconnect-badge">
                  {passiveDisconnect.kind === 'worker_fault'
                    ? isEn
                      ? '⚠ HARDWARE WORKER DISCONNECTED'
                      : '⚠ 真机控制进程已意外断开'
                    : isEn
                      ? '🔌 BACKEND SERVICE DISCONNECTED'
                      : '🔌 后端服务连接已断开'}
                </span>
                <h3>
                  {passiveDisconnect.kind === 'worker_fault'
                    ? isEn
                      ? 'SO-101 Hardware Control Process Disconnected'
                      : 'SO-101 真机控制程序已断开'
                    : isEn
                      ? 'Connection to Alice Sorting Factory Lost'
                      : '与 Alice Sorting Factory 后端连接已中断'}
                </h3>
              </div>
            </div>
            <div className="eng-modal-body eng-disconnect-body">
              <p className="eng-disconnect-reason">
                <strong>{isEn ? 'Details:' : '断连详情：'}</strong>
                {passiveDisconnect.reason ||
                  (isEn
                    ? 'WebSocket /ws/state closed unexpectedly.'
                    : 'WebSocket /ws/state 已中断，无法继续同步真机与相机状态。')}
              </p>
              <div className="eng-disconnect-meta">
                <span>
                  {isEn ? 'Disconnected at:' : '断连时间：'} <code>{passiveDisconnect.sinceTs || nowTimeStr()}</code>
                </span>
                <span>
                  {isEn
                    ? `Auto-reconnect probe: active (attempt #${Math.max(1, passiveDisconnect.retryCount)})`
                    : `后台自动重连探测中（第 ${Math.max(1, passiveDisconnect.retryCount)} 次）`}
                </span>
              </div>
              <div className="eng-chat-estop-warn">
                {isEn
                  ? '⚠️ If you closed the backend terminal (Ctrl+C), motor torque has been released. Support the arm if needed before restarting.'
                  : '⚠️ 若你刚刚在终端关闭了程序（Ctrl+C），机械臂电机力矩已释放；自动分拣循环已停止，实时画面已暂停更新。'}
              </div>
              <div className="eng-disconnect-actions">
                <button
                  type="button"
                  className="eng-btn primary"
                  disabled={retryingConnection}
                  onClick={() => void retryPassiveReconnect()}
                >
                  {retryingConnection
                    ? isEn
                      ? '⏳ Checking…'
                      : '⏳ 正在探测恢复…'
                    : isEn
                      ? '🔄 Retry Connection Now'
                      : '🔄 立即重试连接'}
                </button>
                <button type="button" className="eng-btn" onClick={returnToGateFromDisconnect}>
                  {isEn ? '🚪 Return to Startup Gate' : '🚪 返回启动门禁'}
                </button>
                <button
                  type="button"
                  className="eng-btn"
                  onClick={() => setPassiveDisconnect((prev) => ({ ...prev, dismissed: true }))}
                >
                  {isEn ? 'Dismiss (Inspect Logs)' : '暂闭弹窗（查看日志）'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Dedicated .api.key & System-Env API Key Manager Modal */}
      <ApiKeyManagerModal
        open={keyModalOpen}
        onClose={() => setKeyModalOpen(false)}
        onKeysChanged={() => {
          void runStartupConfigCheck()
        }}
      />
    </div>
  )
}
