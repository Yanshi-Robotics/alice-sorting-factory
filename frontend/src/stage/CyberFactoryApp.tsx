import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ApiKeyManagerModal } from '../components/ApiKeyManagerModal'
import { ContextMemoryPanel } from '../components/ContextMemoryPanel'
import {
  SystemLoopMiniHud,
  type ReactLoopHudState,
  type ReactLoopStage,
} from '../components/SystemLoopMiniHud'
import {
  INITIAL_PASSIVE_DISCONNECT,
  applyDisconnectToGateSnapshot,
  applyEstopLatchSnapshot,
  applyEstopResumeSnapshot,
  computeConnectionGuardState,
  isRealWorkerConnected,
  shouldTriggerEscEstop,
  type PassiveDisconnectState,
} from '../console/estopGateState'
import {
  playGateCheckpointPa,
  playGateDeniedTone,
  playGateOpenSequence,
  preloadGateAudioCues,
  stopGateCheckpointPa,
} from '../core/audio/GateAudioCue'
import { LipSyncEngine } from '../core/audio/LipSyncEngine'
import { resolveActivePipeline, resolveActiveVlmModel, type VlmBackendKind } from '../core/pipelineSummary'
import { useFaceLookAt } from '../core/presence/useFaceLookAt'
import { useDevicePreferences } from '../core/useDevicePreferences'
import {
  buildFactoryProactiveCue,
  FACTORY_AFK_LINE_ZH,
  FACTORY_GREETING_ZH,
  useProactiveFactoryHost,
} from '../core/voice/ProactiveHostEngine'
import {
  inferFactoryExpressionFromText,
  VoiceSessionClient,
} from '../core/voice/VoiceSessionClient'
import {
  isPhysicalRobotTool,
  useAutoSortLoop,
} from '../hooks/useAutoSortLoop'
import { useCameraStreamCanvas } from '../hooks/useCameraStreamCanvas'
import {
  SKU_META,
  type ActiveVoiceTransport,
  type AppRuntimeSettings,
  type ArmPoseState,
  type ChatBubble,
  type CompanionEmotion,
  type CompanionGesture,
  type CompanionSpeechState,
  type ConfigCheckResponse,
  type ContextBudgetSnapshot,
  type ConversationContextState,
  type FactoryCameraMode,
  type FactoryDebugMode,
  type FactorySeatState,
  type GateAccessStatus,
  type HealthStatus,
  type InteractionMode,
  type ManifestPolicyInfo,
  type MemoryMode,
  type MicroLifeCue,
  type RealtimeBillingSummary,
  type SafetySupervisionLevel,
  type SkuSlotId,
  type StationInventory,
  type StationSnapshot,
  type VoiceConnectionState,
  type VoiceLatencyTelemetry,
  type VoicesCatalogResponse,
  type VoiceTestOptions,
  type VoiceTier,
} from '../types/factory'
import { getPolicyShortName } from '../console/PolicyCompareView'
import { getOrCreateActiveSessionId } from '../console/sessionStore'
import { CyberGateEntryOverlay, type GateMicPermissionStatus } from '../ui/stage/CyberGateEntryOverlay'
import { EstopFrozenModal } from '../ui/stage/EstopFrozenModal'
import { FactoryQuickControlDrawer } from '../ui/stage/FactoryQuickControlDrawer'
import { FactorySettingsModal } from '../ui/stage/FactorySettingsModal'
import { FactorySubtitleBar } from '../ui/stage/FactorySubtitleBar'
import { PolicyCompareModal } from '../ui/stage/PolicyCompareModal'
import { TopFactoryBar } from '../ui/stage/TopFactoryBar'
import { UserPortraitPanel } from '../ui/stage/UserPortraitPanel'
import { WaitingOutsideOverlay } from '../ui/stage/WaitingOutsideOverlay'
import { CyberFactoryStage } from './CyberFactoryStage'
import { FactoryAliceAvatar } from './FactoryAliceAvatar'
import { isExteriorCameraMode } from './sceneConfig'

const SESSION_ID = getOrCreateActiveSessionId()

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
  confidence: 1,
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
  estop_held: false,
  joints_deg: {
    'shoulder_pan.pos': 0.9,
    'shoulder_lift.pos': -103.5,
    'elbow_flex.pos': 93.9,
    'wrist_flex.pos': 74.1,
    'wrist_roll.pos': 14.3,
    'gripper.pos': 1.0,
  },
  control_hz: 0,
}

const DEFAULT_SETTINGS: AppRuntimeSettings = {
  startup: { auto_enter_on_pass: false },
  interaction_mode: 'voice',
  voice_tier: 'cloud_realtime',
  realtime_transport: 'auto',
  realtime_model: 'gpt-realtime',
  realtime_voice: 'marin',
  realtime_transcribe_model: 'gpt-4o-transcribe',
  openai_chat_model: 'gpt-6.2-sol',
  openai_reasoning_effort: 'low',
  gemini_live_model: 'gemini-3.8-live',
  gemini_voice: 'Kore',
  gemini_chat_model: 'gemini-3.8-flash',
  gemini_tts_model: 'gemini-3.8-flash-tts',
  hybrid_llm_provider: 'deepseek',
  hybrid_llm_model: 'deepseek-v4-pro',
  hybrid_tts_mode: 'local',
  openai_tts_model: 'gpt-4o-mini-tts',
  openai_tts_voice: 'marin',
  local_tts_engine: 'kokoro_v1_1',
  kokoro_speaker_id: 57,
  tts_speed: 0.98,
  tts_pitch_semitones: 0.0,
  kokoro_blend_speaker_id: null,
  kokoro_blend_weight: 0.0,
  speak_on_text: false,
  proactive_mode: 'gentle',
  render_quality: 'cinema',
  realtime_session_warn_usd: 1.0,
  realtime_session_max_usd: 2.5,
  language: 'zh-CN',
  language_drift_policy: 'soft',
  full_duplex: true,
  proxy_mode: 'auto',
  socks5_proxy_url: 'socks5://127.0.0.1:1081',
  ollama: {
    base_url: 'http://127.0.0.1:11434',
    chat_model: 'qwen3:4b',
    vlm_model: 'qwen3-vl:8b',
    num_gpu: 0,
    num_ctx: 8192,
    auto_clamp_num_ctx: true,
    disable_thinking: true,
    keep_alive: '5m',
    temperature: 0.65,
  },
  vlm: {
    backend: 'openai',
    openai_model: 'gpt-6.2-astra',
    deepseek_model: 'deepseek-v4-pro',
    gemini_model: 'gemini-3.8-flash',
    reasoning_effort: 'low',
    detail: 'high',
    timeout_s: 45,
    max_image_dim: 768,
  },
  system2: {
    memory_mode: 'stateless_logs',
    safety_level: 'balanced',
  },
  cameras: {
    tabletop_source: 'camera',
    user: 'browser',
    main: null,
    top: null,
    wrist: null,
    wrist_rotate_180: true,
    mjpeg_fps: 15,
  },
  robot: {
    backend: 'lerobot-rollout',
    task_protocol: 'dual-snack-sorting-sort-v1',
    policy_id: 'smolvla-sort-en3-96ep-v2',
    policy_family: 'smolvla',
    checkpoint_path: '',
    base_vlm_path: '',
    vla_python_executable: '',
    device: 'cuda',
    fps: 30,
    follower_port: '/dev/ttyACM0',
    follower_id: 'so101-follower',
    calibration_dir: '',
    profile_path: '',
    rollout_duration_s: 20,
    stop_on_rest: true,
    n_action_steps: 30,
  },
  recording: {
    video_enabled: true,
    render_composite: true,
    video_fps: 10,
    video_max_runs: 15,
    video_max_total_gb: 5.0,
    record_audio: true,
  },
}

function unwrapSettingsPayload(raw: unknown): Partial<AppRuntimeSettings> {
  if (!raw || typeof raw !== 'object') return {}
  const obj = raw as { settings?: Partial<AppRuntimeSettings> }
  if (obj.settings && typeof obj.settings === 'object') {
    return obj.settings
  }
  return raw as Partial<AppRuntimeSettings>
}

function mergeRuntimeSettings(prev: AppRuntimeSettings, next: Partial<AppRuntimeSettings>): AppRuntimeSettings {
  return {
    ...prev,
    ...next,
    startup: { ...prev.startup, ...(next.startup ?? {}) },
    ollama: { ...prev.ollama, ...(next.ollama ?? {}) },
    vlm: { ...prev.vlm, ...(next.vlm ?? {}) },
    system2: { ...(prev.system2 ?? {}), ...(next.system2 ?? {}) },
    cameras: { ...prev.cameras, ...(next.cameras ?? {}) },
    robot: { ...prev.robot, ...(next.robot ?? {}) },
    recording: {
      ...(prev.recording ?? DEFAULT_SETTINGS.recording!),
      ...(next.recording ?? {}),
    },
  }
}

function formatToolActivityChip(name: string, status: 'running' | 'done' | 'error'): string | null {
  if (status !== 'running') return null
  if (name === 'dispatch_station_task') return '🧠 转交后台 VLM ReAct 编排…'
  if (name === 'cancel_station_task') return '⏹ 取消后台分拣任务…'
  if (name === 'get_station_status') return '📡 读取工位实时状态…'
  if (name === 'inspect_sorting_station') return '🔍 双摄 VLM 盘点中…'
  if (name === 'execute_vla_pick_and_place') return '🦾 下发 VLA 策略分拣…'
  if (name === 'return_arm_to_rest') return '↩ 机械臂平滑归位…'
  if (name === 'pause_arm_hold') return '⏸ 暂停持位检查…'
  if (name === 'wait_for_workspace_event') return '⏳ 等待工作区事件…'
  if (name === 'get_arm_pose_status') return '📐 读取关节姿态…'
  if (name === 'query_run_logs') return '📜 检索历史运行日志…'
  return `⚙ ${name}…`
}

interface StageUrlBootParams {
  gateS1: boolean
  qaPreviewWorkshop: boolean
  qaHideHud: boolean
  qaSubtitle: string | null
  cam: FactoryCameraMode | null
  debug: FactoryDebugMode
  gateStatusOverride: GateAccessStatus | null
  gateOpenOverride: boolean
  inspectorOverride: boolean
}

function readStageBootParams(): StageUrlBootParams {
  const params = new URLSearchParams(window.location.search)
  const gateS1 = params.get('gate') === 's1'
  const qaPreviewWorkshop = params.get('qaPreview') === 'workshop'
  const qaHideHud = params.get('qaHideHud') === '1'
  const qaSubtitle = params.get('qaSubtitle')
  const rawCam = params.get('cam') as FactoryCameraMode | null
  const validCams: FactoryCameraMode[] = [
    'gate_s1',
    'airlock_entrance',
    'waiting_outside',
    'gate_entry',
    'gate_lookdown',
    'console_seated',
    'workshop_seated',
    'telemetry_wall',
    'monitor_inspector',
    'bench_closeup',
    'steep_lookdown',
  ]
  const cam = rawCam && validCams.includes(rawCam) ? rawCam : null
  const rawDbg = Number(params.get('debug') ?? '0')
  const debug = (Number.isInteger(rawDbg) && rawDbg >= 0 && rawDbg <= 7 ? rawDbg : 0) as FactoryDebugMode
  const rawGate = params.get('gateStatus') ?? params.get('qaGateStatus')
  const gateStatusOverride: GateAccessStatus | null =
    rawGate === 'pass'
      ? 'pass'
      : rawGate === 'checking'
        ? 'checking'
        : rawGate === 'shall_not_pass'
          ? 'shall_not_pass'
          : null
  const gateOpenOverride = params.get('gateOpen') === '1'
  const inspectorOverride = params.get('inspector') === '1'
  return {
    gateS1,
    qaPreviewWorkshop,
    qaHideHud,
    qaSubtitle,
    cam,
    debug,
    gateStatusOverride,
    gateOpenOverride,
    inspectorOverride,
  }
}

export interface CyberFactoryAppProps {
  allowResumeLiveWorkshop?: boolean
  onSwitchToNaive?: () => void
}

export default function CyberFactoryApp({
  allowResumeLiveWorkshop = false,
  onSwitchToNaive,
}: CyberFactoryAppProps = {}) {
  const boot = useMemo(() => readStageBootParams(), [])

  const lipSyncEngine = useMemo(() => new LipSyncEngine(), [])
  const voiceClientRef = useRef<VoiceSessionClient | null>(null)
  const micStreamRef = useRef<MediaStream | null>(null)
  const greetedRef = useRef(false)
  const gatePromptAttemptedRef = useRef(false)
  const enteringRef = useRef(false)
  const chatAbortRef = useRef<AbortController | null>(null)

  // Wait for fast /api/vla/status handshake before playing Gate PA when returning from in-app Debug
  // (so returning to an already-live Workshop NEVER leaks Gate PA audio!).
  const [bootStateResolved, setBootStateResolved] = useState<boolean>(
    !allowResumeLiveWorkshop || boot.gateS1 || boot.qaPreviewWorkshop,
  )

  const [seatState, setSeatState] = useState<FactorySeatState>(
    boot.gateS1 || boot.qaPreviewWorkshop ? 'workshop' : 'gate',
  )
  const [cameraMode, setCameraMode] = useState<FactoryCameraMode>(
    boot.cam ??
      (boot.gateS1
        ? 'gate_s1'
        : boot.qaPreviewWorkshop
          ? boot.inspectorOverride
            ? 'monitor_inspector'
            : 'workshop_seated'
          : 'gate_entry'),
  )
  const [debugMode] = useState<FactoryDebugMode>(boot.debug)
  const [gateOpen, setGateOpen] = useState<boolean>(boot.gateOpenOverride)
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(boot.inspectorOverride)
  const [drawerOpen, setDrawerOpen] = useState<boolean>(false)
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false)
  const [settingsInitialTab, setSettingsInitialTab] = useState<'voice_vlm' | 'pipeline' | 'recording' | 'visual' | 'hardware'>('voice_vlm')
  const [keyModalOpen, setKeyModalOpen] = useState<boolean>(false)
  const [compareModalOpen, setCompareModalOpen] = useState<boolean>(false)
  const [manifestPolicies, setManifestPolicies] = useState<ManifestPolicyInfo[]>([])
  const [switchingPolicyId, setSwitchingPolicyId] = useState<string | null>(null)
  const [policySwitchNotice, setPolicySwitchNotice] = useState<string | null>(null)
  const [policySwitchError, setPolicySwitchError] = useState<string | null>(null)
  const [aliceLoaded, setAliceLoaded] = useState<boolean>(false)

  const [settings, setSettings] = useState<AppRuntimeSettings>(DEFAULT_SETTINGS)
  const [health, setHealth] = useState<HealthStatus | null>(null)
  const [voicesCatalog, setVoicesCatalog] = useState<VoicesCatalogResponse | null>(null)
  const [configCheck, setConfigCheck] = useState<ConfigCheckResponse | null>(null)
  const [checkingConfig, setCheckingConfig] = useState<boolean>(false)
  const [entering, setEntering] = useState<boolean>(false)
  const [enterStatusText, setEnterStatusText] = useState<string | null>(null)
  const [enterError, setEnterError] = useState<string | null>(null)
  const [wsConnected3d, setWsConnected3d] = useState<boolean>(false)
  const [passiveDisconnect3d, setPassiveDisconnect3d] = useState<PassiveDisconnectState>(INITIAL_PASSIVE_DISCONNECT)
  const wasWsConnected3dRef = useRef<boolean>(false)
  const wsGrace3dRef = useRef<number | null>(null)
  const wsRetry3dRef = useRef<number>(0)

  const [snapshot, setSnapshot] = useState<StationSnapshot>({
    backend: 'lerobot-rollout',
    policy_id: 'smolvla-sort-en3-96ep-v2',
    policy_family: 'smolvla',
    worker_state: 'disconnected',
    worker_error: null,
    estop_latched: false,
    estop_reason: null,
    avatar_mood: 'idle',
    arm_pose: DEFAULT_ARM_POSE,
    inventory: DEFAULT_INVENTORY,
    queue: [],
  })
  const [clearingCollisionLock, setClearingCollisionLock] = useState<boolean>(false)
  const [switchingSafetyLevel, setSwitchingSafetyLevel] = useState<boolean>(false)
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

  // Voice & companion choreography state
  const {
    selectedMicDeviceId,
    setSelectedMicDeviceId,
    selectedUserCamDeviceId,
    setSelectedUserCamDeviceId,
    gazeCameraEnabled,
    setGazeCameraEnabled,
  } = useDevicePreferences()

  const [gatePaWaitingGesture, setGatePaWaitingGesture] = useState<boolean>(false)
  const [micPermission, setMicPermission] = useState<GateMicPermissionStatus>('unknown')
  const [audioInputDevices, setAudioInputDevices] = useState<MediaDeviceInfo[]>([])
  const [videoInputDevices, setVideoInputDevices] = useState<MediaDeviceInfo[]>([])
  const [micLabel, setMicLabel] = useState<string>('')
  const [micLevel, setMicLevel] = useState<number>(0)
  const [voiceState, setVoiceState] = useState<VoiceConnectionState>('disconnected')
  const [voiceTransport, setVoiceTransport] = useState<ActiveVoiceTransport>('idle')
  const [voiceMuted, setVoiceMuted] = useState<boolean>(false)
  const [voiceNotice, setVoiceNotice] = useState<string | null>(null)
  const [speechState, setSpeechState] = useState<CompanionSpeechState>('idle')
  const [emotion, setEmotion] = useState<CompanionEmotion>('warm_smile')
  const [gesture, setGesture] = useState<CompanionGesture>('none')
  const [gestureSeq, setGestureSeq] = useState<number>(0)
  const [microLifeCue, setMicroLifeCue] = useState<MicroLifeCue>('none')
  const [billing, setBilling] = useState<RealtimeBillingSummary | null>(null)
  const [voiceTelemetry, setVoiceTelemetry] = useState<VoiceLatencyTelemetry | null>(null)
  const [activeToolLabel, setActiveToolLabel] = useState<string | null>(null)
  const [testingVoice, setTestingVoice] = useState<boolean>(false)
  const [pureShowcase, setPureShowcase] = useState<boolean>(false)

  // Chat & subtitles
  const [chatInput, setChatInput] = useState<string>('')
  const [contextState, setContextState] = useState<ConversationContextState | null>(null)
  const [subtitleText, setSubtitleText] = useState<string>(
    boot.qaSubtitle ?? (boot.qaPreviewWorkshop ? FACTORY_GREETING_ZH : ''),
  )
  const [userTranscript, setUserTranscript] = useState<string>('')
  const [messages, setMessages] = useState<ChatBubble[]>([])
  const [sendingChat, setSendingChat] = useState<boolean>(false)
  const [busyAction, setBusyAction] = useState<string | null>(null)
  const [statusNotice, setStatusNotice] = useState<string | null>(null)
  const [waitingMessage, setWaitingMessage] = useState<string>(FACTORY_AFK_LINE_ZH)

  // Proactive / AFK & strict 5s complete-silence activity tracking
  const [hasInteractedOnce, setHasInteractedOnce] = useState<boolean>(false)
  const [lastInteractionMs, setLastInteractionMs] = useState<number>(() => Date.now())
  const [lastActivityEndMs, setLastActivityEndMs] = useState<number>(() => Date.now())
  const [userSpeaking, setUserSpeaking] = useState<boolean>(false)
  const [stationAgentBusy, setStationAgentBusy] = useState<boolean>(false)
  const [activeRunId, setActiveRunId] = useState<string | null>(null)
  const [videoRecordingActive, setVideoRecordingActive] = useState<boolean>(false)

  // Optional local operator face gaze tracking
  const [portraitVideoEl, setPortraitVideoEl] = useState<HTMLVideoElement | null>(null)
  const { gazeRef, status: gazeStatus, facePresent } = useFaceLookAt({
    videoElement: portraitVideoEl,
    active: gazeCameraEnabled && seatState === 'workshop',
  })

  const hardwareConnected = isRealWorkerConnected(snapshot.worker_state)

  // Multiplexed 3-screen live WebSocket camera textures (TOP + WRIST + MAIN)
  const cameraCanvases = useCameraStreamCanvas({
    enabled: seatState === 'workshop' && hardwareConnected,
    workerState: snapshot.worker_state,
    fps: settings.cameras.mjpeg_fps || 12,
  })

  const triggerAvatarCue = useCallback((emo: CompanionEmotion, gest: CompanionGesture = 'none') => {
    setEmotion(emo)
    if (gest !== 'none') {
      setGesture(gest)
      setGestureSeq((s) => s + 1)
    }
  }, [])

  const markOperatorInteraction = useCallback(() => {
    const now = Date.now()
    setHasInteractedOnce(true)
    setLastInteractionMs(now)
    setLastActivityEndMs(now)
  }, [])

  const appendMessage = useCallback(
    (role: 'operator' | 'alice', text: string, harnessSteps?: ChatBubble['harnessSteps']) => {
      const clean = text.trim()
      if (!clean) return
      setMessages((prev) => [
        ...prev.slice(-40),
        {
          id: `${role}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          role,
          text: clean,
          timestampIso: new Date().toISOString(),
          ...(harnessSteps && harnessSteps.length > 0 ? { harnessSteps } : {}),
        },
      ])
    },
    [],
  )

  // Cleanup LipSyncEngine, Gate PA audio & voice client on unmount
  useEffect(() => {
    return () => {
      stopGateCheckpointPa()
      voiceClientRef.current?.stop()
      if (micStreamRef.current) {
        micStreamRef.current.getTracks().forEach((t) => t.stop())
        micStreamRef.current = null
      }
      lipSyncEngine.dispose()
    }
  }, [lipSyncEngine])

  // Load settings, health, voices immediately (<20 ms) so UI never flashes stale "missing key",
  // while deep /api/config/check (LLM + 6-servo bus + live 3-camera probe) runs concurrently.
  const refreshSystemState = useCallback(async () => {
    setCheckingConfig(true)
    const fastPromise = Promise.all([
      fetch('/api/settings').catch(() => null),
      fetch('/api/health').catch(() => null),
      fetch('/api/voices').catch(() => null),
      fetch('/api/vla/policies').catch(() => null),
    ]).then(async ([settingsRes, healthRes, voicesRes, policiesRes]) => {
      if (settingsRes?.ok) {
        const s = unwrapSettingsPayload(await settingsRes.json())
        setSettings((prev) => mergeRuntimeSettings(prev, s))
      }
      if (healthRes?.ok) {
        const h = (await healthRes.json()) as HealthStatus
        setHealth(h)
        if (Array.isArray(h.policies) && h.policies.length > 0) {
          setManifestPolicies(h.policies)
        }
      }
      if (voicesRes?.ok) setVoicesCatalog((await voicesRes.json()) as VoicesCatalogResponse)
      if (policiesRes?.ok) {
        const pd = (await policiesRes.json()) as { policies?: ManifestPolicyInfo[] }
        if (Array.isArray(pd.policies)) setManifestPolicies(pd.policies)
      }
    })

    const checkPromise = fetch('/api/config/check', { method: 'POST' })
      .then(async (checkRes) => {
        if (checkRes?.ok) {
          const data = (await checkRes.json()) as ConfigCheckResponse
          setConfigCheck(data)
        }
      })
      .catch(() => null)

    try {
      await Promise.all([fastPromise, checkPromise])
    } finally {
      setCheckingConfig(false)
    }
  }, [])

  useEffect(() => {
    let cancelled = false

    const bootstrapSession = async () => {
      // Check current hardware worker state FIRST:
      // 1. Fresh page load / browser refresh (`allowResumeLiveWorkshop === false`):
      //    ALWAYS stay at GATE-01 and release any lingering worker/camera channels BEFORE /api/config/check probes them!
      // 2. In-app return from Debug Maintenance (`allowResumeLiveWorkshop === true`):
      //    If hardware is already connected, resume Workshop directly WITHOUT firing Gate PA audio!
      if (!boot.gateS1 && !boot.qaPreviewWorkshop) {
        try {
          const stRes = await fetch('/api/vla/status')
          if (stRes.ok && !cancelled) {
            const stData = (await stRes.json()) as Partial<StationSnapshot>
            const activeWorker = isRealWorkerConnected(stData.worker_state ?? 'disconnected')
            if (allowResumeLiveWorkshop) {
              setSnapshot((prev) => ({ ...prev, ...stData }))
              if (activeWorker) {
                stopGateCheckpointPa()
                setGateOpen(true)
                setSeatState('workshop')
                setCameraMode(boot.cam ?? 'workshop_seated')
              }
              setBootStateResolved(true)
            } else if (activeWorker || stData.worker_state === 'warming_up') {
              const elevatedEstop =
                Boolean(stData.estop_latched) && stData.arm_pose?.in_rest_envelope === false
              if (elevatedEstop) {
                setSnapshot((prev) => ({ ...prev, ...stData }))
                setEnterError('检测到机械臂处于悬空急停持位状态，已保留安全锁止防坠落；请在朴素模式确认姿态后手动复位。')
              } else {
                setCheckingConfig(true)
                const discRes = await fetch('/api/vla/disconnect', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ reason: 'fresh_page_gate_reset', safe_park_first: true }),
                }).catch(() => null)
                if (discRes?.ok && !cancelled) {
                  const discData = (await discRes.json()) as { snapshot?: Partial<StationSnapshot>; preserved_elevated_estop?: boolean }
                  if (discData.snapshot) {
                    setSnapshot((prev) => ({ ...prev, ...discData.snapshot }))
                  }
                  if (discData.preserved_elevated_estop) {
                    setEnterError('检测到机械臂处于悬空急停持位状态，已保留安全锁止防坠落；请在朴素模式确认姿态后手动复位。')
                  }
                }
              }
            }
          }
        } catch {
          /* ignore */
        } finally {
          if (!cancelled) setBootStateResolved(true)
        }
      } else {
        setBootStateResolved(true)
      }

      if (!cancelled) {
        void refreshSystemState()
      }
    }

    void bootstrapSession()
    // Hydrate shared station-01 conversation history so records stay continuous across 3D GUI <-> Debug Maintenance
    void fetch(`/api/conversation/${encodeURIComponent(SESSION_ID)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data: { events?: Array<{ seq?: number; role?: string; event_type?: string; text?: string; timestamp_iso?: string }> } | null) => {
        const events = data?.events ?? []
        const restored: ChatBubble[] = []
        for (const ev of events) {
          if ((ev.role === 'user' || ev.role === 'assistant') && (ev.event_type === 'message' || ev.event_type === 'proactive') && ev.text?.trim()) {
            restored.push({
              id: `sync-${ev.seq ?? restored.length}`,
              role: ev.role === 'user' ? 'operator' : 'alice',
              text: ev.text.trim(),
              timestampIso: ev.timestamp_iso ?? new Date().toISOString(),
            })
          }
        }
        if (restored.length > 0) {
          setMessages(restored.slice(-40))
          const lastAlice = [...restored].reverse().find((m) => m.role === 'alice')
          if (lastAlice && !boot.qaSubtitle) setSubtitleText(lastAlice.text)
        }
      })
      .catch(() => {})

    return () => {
      cancelled = true
    }
  }, [refreshSystemState, allowResumeLiveWorkshop, boot.gateS1, boot.qaPreviewWorkshop, boot.cam, boot.qaSubtitle])

  // Live /ws/state telemetry subscription (drives VLM ReAct progress & backend-verified completion readout)
  const seatStateRef = useRef<FactorySeatState>(seatState)
  seatStateRef.current = seatState
  const langRef = useRef(settings.language)
  langRef.current = settings.language
  const speechStateRef = useRef<CompanionSpeechState>(speechState)
  speechStateRef.current = speechState
  const userSpeakingRef = useRef<boolean>(userSpeaking)
  userSpeakingRef.current = userSpeaking
  const lastReportedTaskIdRef = useRef<string | null>(null)

  // Dual-lane continuous Auto-Sort patrol loop on `${SESSION_ID}:autosort` (stateless_history=true).
  // Runs completely independently of voice/text small talk on `SESSION_ID`; yields only on explicit
  // physical robot commands, E-Stop, collision hard-lock, or hardware disconnect.
  const autoSort = useAutoSortLoop({
    baseSessionId: SESSION_ID,
    isEn: settings.language === 'en-US',
    snapshot,
    handPresent: reactLoopHud.handPresent,
    collisionHardLocked: Boolean(snapshot.collision_hard_locked) || reactLoopHud.collisionHardLocked,
    onCycleStart: (cycleIdx) => {
      setLastActivityEndMs(Date.now())
      setStatusNotice(
        langRef.current === 'en-US'
          ? `🔄 Auto-sort cycle #${cycleIdx} running (chat stays independent)`
          : `🔄 循环分拣第 ${cycleIdx} 轮启动（期间可随时语音闲聊）`,
      )
    },
    onCycleTool: (toolName, status) => {
      if (status === 'running') {
        setActiveToolLabel(formatToolActivityChip(toolName, 'running'))
      } else {
        setActiveToolLabel(null)
      }
    },
    onCycleComplete: ({ reply, steps, cancelled }) => {
      setActiveToolLabel(null)
      setLastActivityEndMs(Date.now())
      if (cancelled) return
      if (reply) {
        appendMessage('alice', reply, steps as unknown as ChatBubble['harnessSteps'])
        if (speechStateRef.current === 'idle' && !userSpeakingRef.current) {
          setSubtitleText(reply)
        }
        setStatusNotice(reply.slice(0, 88))
      }
    },
    onWatchEvent: (ev) => {
      setStatusNotice(`${ev.icon} ${ev.text}`)
    },
    onVlmRateMeasured: (hz, modelLabel) => {
      setReactLoopHud((prev) => ({
        ...prev,
        model: modelLabel || prev.model,
        rates: { ...prev.rates, s2VlmHz: Number(hz.toFixed(2)) },
      }))
    },
    onModeChange: (nextMode) => {
      if (nextMode === 'off') {
        setActiveToolLabel(null)
      }
    },
  })
  const autoSortRef = useRef(autoSort)
  autoSortRef.current = autoSort

  const refreshRunStatus = useCallback(async () => {
    try {
      const r = await fetch('/api/runs/current')
      if (!r.ok) return
      const d = (await r.json()) as { run_id?: string | null; video_active?: boolean }
      setActiveRunId(d.run_id ?? null)
      setVideoRecordingActive(Boolean(d.video_active))
    } catch {
      /* ignore */
    }
  }, [])

  // Passive Gate pages connect with `?role=gate` (never hold a hardware lease); entering/active Workshop uses `?role=workshop`.
  const wsSessionRole: 'gate' | 'workshop' = seatState === 'gate' && !entering ? 'gate' : 'workshop'

  useEffect(() => {
    let ws: WebSocket | null = null
    let closed = false
    let retryTimer = 0

    const connect = () => {
      if (closed) return
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      ws = new WebSocket(`${proto}//${window.location.host}/ws/state?role=${wsSessionRole}`)
      ws.onopen = () => {
        wasWsConnected3dRef.current = true
        wsRetry3dRef.current = 0
        if (wsGrace3dRef.current !== null) {
          window.clearTimeout(wsGrace3dRef.current)
          wsGrace3dRef.current = null
        }
        setWsConnected3d(true)
        setPassiveDisconnect3d(INITIAL_PASSIVE_DISCONNECT)
      }
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data)) as Record<string, unknown>
          if (msg.type === 'react_loop_state') {
            const st = String(msg.stage ?? 'idle')
            const validStage: ReactLoopStage =
              st === 'observe' || st === 'think' || st === 'act' || st === 'supervise' ? st : 'idle'
            const rObj = (msg.rates && typeof msg.rates === 'object' ? msg.rates : {}) as Record<string, unknown>
            const msgSid = typeof msg.session_id === 'string' ? msg.session_id : ''
            const autoRunning = autoSortRef.current.mode !== 'off'
            const isSmallTalkIdleReset =
              autoRunning && Boolean(msgSid) && msgSid !== autoSortRef.current.autoSortSessionId && !msg.active
            setReactLoopHud((prev) => ({
              ...prev,
              active: isSmallTalkIdleReset ? prev.active : Boolean(msg.active),
              stage: isSmallTalkIdleReset ? prev.stage : validStage,
              roundIdx: typeof msg.round_idx === 'number' ? msg.round_idx : prev.roundIdx,
              provider: typeof msg.provider === 'string' && msg.provider ? msg.provider : prev.provider,
              model: typeof msg.model === 'string' && msg.model ? msg.model : prev.model,
              note: isSmallTalkIdleReset ? prev.note : typeof msg.note === 'string' ? msg.note : prev.note,
              safetyLevel:
                msg.safety_level === 'relaxed' ||
                msg.safety_level === 'balanced' ||
                msg.safety_level === 'strict' ||
                msg.safety_level === 'paranoid'
                  ? msg.safety_level
                  : prev.safetyLevel,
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
            autoSortRef.current.stop('collision_hard_lock', { cancelTurn: false, silent: true })
            setReactLoopHud((prev) => ({ ...prev, collisionHardLocked: true }))
            const isEn = langRef.current === 'en-US'
            const alertMsg =
              typeof msg.message === 'string' && msg.message.trim()
                ? msg.message.trim()
                : isEn
                  ? 'Collision or jam detected! Arm is hard-locked in place without releasing the gripper. Please inspect and clear the obstacle.'
                  : '检测到机械臂碰撞或卡阻，已原地硬锁止（绝不自动松爪），请人工排查并排除障碍！'
            setStatusNotice(`🛑 ${alertMsg}`)
            setSubtitleText(alertMsg)
            appendMessage('alice', `🛑 ${alertMsg}`)
            triggerAvatarCue('apologetic', 'shrug')
            if (
              voiceClientRef.current?.isConnected() &&
              voiceClientRef.current.getTransport() === 'openai_webrtc'
            ) {
              voiceClientRef.current.narrateVerifiedCompletion(alertMsg, false, isEn)
            }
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
            if (msg.snapshot && typeof msg.snapshot === 'object') {
              setSnapshot((prev) => ({ ...prev, ...(msg.snapshot as Partial<StationSnapshot>) }))
            }
            setStatusNotice('🔓 碰撞硬锁已解除，机械臂已恢复就绪')
            triggerAvatarCue('warm_smile', 'nod')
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
            const handNow = typeof ws?.hand_present === 'boolean' ? ws.hand_present : undefined
            const lockedNow = typeof ws?.collision_hard_locked === 'boolean' ? ws.collision_hard_locked : undefined
            const matDiffScore =
              typeof sentinel?.mat_diff_score === 'number'
                ? sentinel.mat_diff_score
                : typeof msg.mat_diff_score === 'number'
                  ? msg.mat_diff_score
                  : null
            setReactLoopHud((prev) => ({
              ...prev,
              worldVersion:
                typeof msg.world_version === 'number'
                  ? msg.world_version
                  : typeof ws?.world_version === 'number'
                    ? ws.world_version
                    : prev.worldVersion,
              workspaceZone: typeof ws?.workspace_zone === 'string' ? ws.workspace_zone : prev.workspaceZone,
              handPresent: typeof handNow === 'boolean' ? handNow : prev.handPresent,
              collisionHardLocked: typeof lockedNow === 'boolean' ? lockedNow : prev.collisionHardLocked,
              rates: {
                ...prev.rates,
                s2SentinelHz:
                  typeof sentinel?.sentinel_hz === 'number' ? sentinel.sentinel_hz : prev.rates.s2SentinelHz,
              },
            }))
            if (typeof msg.event_type === 'string' && msg.event_type) {
              autoSortRef.current.handleWorldEvent(msg.event_type, { handNow, lockedNow, matDiffScore })
            }
            return
          }
          if (msg.type === 'snapshot') {
            const snap = msg as unknown as Partial<StationSnapshot>
            setSnapshot((prev) => ({ ...prev, ...snap }))
            if ('active_run_id' in snap) setActiveRunId(snap.active_run_id ?? null)
            if ('video_recording_active' in snap) setVideoRecordingActive(Boolean(snap.video_recording_active))
            if (snap.world_state && typeof snap.world_state === 'object') {
              const ws = snap.world_state as Record<string, unknown>
              const sent = (ws.sentinel && typeof ws.sentinel === 'object' ? ws.sentinel : null) as Record<
                string,
                unknown
              > | null
              setReactLoopHud((prev) => ({
                ...prev,
                worldVersion: typeof ws.world_version === 'number' ? ws.world_version : prev.worldVersion,
                workspaceZone: typeof ws.workspace_zone === 'string' ? ws.workspace_zone : prev.workspaceZone,
                handPresent: typeof ws.hand_present === 'boolean' ? ws.hand_present : prev.handPresent,
                collisionHardLocked: Boolean(ws.collision_hard_locked ?? snap.collision_hard_locked),
                rates: {
                  ...prev.rates,
                  s2SentinelHz: typeof sent?.sentinel_hz === 'number' ? sent.sentinel_hz : prev.rates.s2SentinelHz,
                },
              }))
            }
          } else if (msg.snapshot && typeof msg.snapshot === 'object') {
            const snap = msg.snapshot as Partial<StationSnapshot>
            setSnapshot((prev) => ({ ...prev, ...snap }))
            if ('active_run_id' in snap) setActiveRunId(snap.active_run_id ?? null)
            if ('video_recording_active' in snap) setVideoRecordingActive(Boolean(snap.video_recording_active))
            if (snap.world_state && typeof snap.world_state === 'object') {
              const ws = snap.world_state as Record<string, unknown>
              setReactLoopHud((prev) => ({
                ...prev,
                worldVersion: typeof ws.world_version === 'number' ? ws.world_version : prev.worldVersion,
                workspaceZone: typeof ws.workspace_zone === 'string' ? ws.workspace_zone : prev.workspaceZone,
                handPresent: typeof ws.hand_present === 'boolean' ? ws.hand_present : prev.handPresent,
                collisionHardLocked: Boolean(ws.collision_hard_locked ?? snap.collision_hard_locked),
              }))
            }
          } else if (msg.type === 'arm_pose' && msg.arm_pose) {
            setSnapshot((prev) => ({ ...prev, arm_pose: msg.arm_pose as ArmPoseState }))
          } else if (msg.type === 'inventory_updated' && msg.inventory) {
            setSnapshot((prev) => ({ ...prev, inventory: msg.inventory as StationInventory }))
            voiceClientRef.current?.refreshWebRtcInstructions()
          } else if (msg.type === 'harness.session_update') {
            voiceClientRef.current?.applyHarnessSessionUpdate({
              instructions: typeof msg.instructions === 'string' ? msg.instructions : undefined,
              tools: Array.isArray(msg.tools) ? msg.tools : undefined,
              asr_language: typeof msg.asr_language === 'string' ? msg.asr_language : undefined,
              asr_prompt: typeof msg.asr_prompt === 'string' ? msg.asr_prompt : undefined,
            })
          } else if (msg.type === 'vla_worker_state' || msg.type === 'retract_completed') {
            voiceClientRef.current?.refreshWebRtcInstructions()
            void refreshRunStatus()
          } else if (msg.type === 'policy_switched') {
            const nextPid = typeof msg.policy_id === 'string' ? msg.policy_id : null
            const nextFam = typeof msg.policy_family === 'string' ? msg.policy_family : null
            if (nextPid) {
              setSettings((prev) => ({
                ...prev,
                robot: {
                  ...prev.robot,
                  policy_id: nextPid,
                  policy_family: (nextFam as AppRuntimeSettings['robot']['policy_family']) || prev.robot.policy_family,
                },
              }))
            }
            voiceClientRef.current?.refreshWebRtcInstructions()
          } else if (msg.type === 'estop_latched') {
            autoSortRef.current.stop('estop_latched', { cancelTurn: false, silent: true })
            setSnapshot((prev) => applyEstopLatchSnapshot(prev, String(msg.reason ?? 'E-Stop')))
            setStationAgentBusy(false)
            setActiveToolLabel(null)
            voiceClientRef.current?.interrupt()
            voiceClientRef.current?.refreshWebRtcInstructions()
            triggerAvatarCue('apologetic', 'shrug')
          } else if (msg.type === 'estop_cleared') {
            setSnapshot((prev) => applyEstopResumeSnapshot(prev))
            voiceClientRef.current?.refreshWebRtcInstructions()
            triggerAvatarCue('warm_smile', 'nod')
          } else if (msg.type === 'station_agent_progress') {
            setStationAgentBusy(true)
            setLastActivityEndMs(Date.now())
            const stage = String(msg.stage ?? '')
            const toolName =
              (typeof msg.tool_name === 'string' && msg.tool_name) ||
              (typeof msg.tool === 'string' ? msg.tool : '')
            const summary = typeof msg.summary === 'string' ? msg.summary : ''
            if (toolName && stage === 'tool_done') {
              setActiveToolLabel(`✓ ${toolName}${summary ? ` · ${summary.slice(0, 26)}` : ''}`)
            } else if (toolName) {
              setActiveToolLabel(formatToolActivityChip(toolName, 'running'))
            } else if (stage === 'accepted' || stage === 'thinking' || stage === 'dispatched') {
              setActiveToolLabel('🧠 VLM 编排大脑推理中…')
            } else if (summary) {
              setActiveToolLabel(`🧠 ${summary.slice(0, 32)}`)
            }
          } else if (msg.type === 'station_agent_step' && msg.step && typeof msg.step === 'object') {
            const stepObj = msg.step as Record<string, unknown>
            const st = String(stepObj.stage ?? '')
            const detail = String(stepObj.detail ?? '').trim()
            const label = String(stepObj.label ?? st).trim()
            const hudStage: ReactLoopStage =
              st === 'vlm_observe' ? 'supervise' : st === 'tool_call' ? 'act' : st === 'llm_think' ? 'think' : 'observe'
            setStationAgentBusy(true)
            setLastActivityEndMs(Date.now())
            setReactLoopHud((prev) => ({
              ...prev,
              active: true,
              stage: hudStage,
              note: detail || prev.note,
            }))
            if (st === 'vlm_observe') {
              setActiveToolLabel(`🛡 实时视觉监督 · ${(detail || label).slice(0, 28)}`)
            } else if (label) {
              setActiveToolLabel(`🧠 ${label.slice(0, 32)}`)
            }
          } else if (msg.type === 'station_agent_completed') {
            setStationAgentBusy(false)
            setActiveToolLabel(null)
            setLastActivityEndMs(Date.now())
            const taskId = typeof msg.task_id === 'string' ? msg.task_id : null
            if (seatStateRef.current === 'workshop' && (!taskId || taskId !== lastReportedTaskIdRef.current)) {
              if (taskId) lastReportedTaskIdRef.current = taskId
              voiceClientRef.current?.refreshWebRtcInstructions()
              const ok = msg.ok !== false
              const reply = String(msg.reply ?? '').trim()
              const isEn = langRef.current === 'en-US'
              const emo: CompanionEmotion = ok ? 'celebrating' : 'apologetic'
              const gest: CompanionGesture = ok ? 'celebrate' : 'shrug'
              triggerAvatarCue(emo, gest)
              if (reply) {
                setSubtitleText(reply)
                appendMessage('alice', reply)
                // Only WebRTC needs client-side narration push; ws_relay / gemini_live subscribe server-side.
                if (
                  voiceClientRef.current?.isConnected() &&
                  voiceClientRef.current.getTransport() === 'openai_webrtc'
                ) {
                  voiceClientRef.current.narrateVerifiedCompletion(reply, ok, isEn)
                }
              }
            }
          }
        } catch {
          /* ignore */
        }
      }
      ws.onclose = () => {
        setWsConnected3d(false)
        if (wasWsConnected3dRef.current && !closed) {
          wsRetry3dRef.current += 1
          const nextAttempt = wsRetry3dRef.current
          setPassiveDisconnect3d((prev) => (prev.active ? { ...prev, retryCount: nextAttempt } : prev))
          if (wsGrace3dRef.current === null) {
            wsGrace3dRef.current = window.setTimeout(() => {
              wsGrace3dRef.current = null
              voiceClientRef.current?.stop()
              setPassiveDisconnect3d((prev) =>
                prev.active
                  ? { ...prev, retryCount: wsRetry3dRef.current }
                  : {
                      active: true,
                      dismissed: false,
                      kind: 'backend_ws',
                      reason: '后端服务或 WebSocket 通道 (/ws/state) 已中断（如终端已关闭程序）',
                      sinceTs: new Date().toTimeString().slice(0, 8),
                      retryCount: wsRetry3dRef.current,
                    },
              )
            }, 2200)
          }
        }
        if (!closed) retryTimer = window.setTimeout(connect, 1500)
      }
    }

    connect()
    void refreshRunStatus()
    return () => {
      closed = true
      window.clearTimeout(retryTimer)
      if (wsGrace3dRef.current !== null) {
        window.clearTimeout(wsGrace3dRef.current)
        wsGrace3dRef.current = null
      }
      ws?.close()
    }
  }, [triggerAvatarCue, appendMessage, refreshRunStatus, wsSessionRole])

  // Auto-open Workshop ONLY when returning in-app from Debug Maintenance (`allowResumeLiveWorkshop === true`).
  // Fresh page loads / browser refreshes ALWAYS stay at GATE-01 and undergo fresh security verification.
  const autoVoiceAttemptedRef = useRef(false)
  useEffect(() => {
    if (allowResumeLiveWorkshop && !boot.gateS1 && seatState === 'gate' && hardwareConnected) {
      stopGateCheckpointPa()
      setGateOpen(true)
      setSeatState('workshop')
      setCameraMode(boot.cam ?? 'workshop_seated')
    }
  }, [allowResumeLiveWorkshop, boot.gateS1, boot.cam, seatState, hardwareConnected])

  // Global Esc shortcut -> instant hold-position E-Stop & H shortcut -> Pure Showcase Mode
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const inEditable = Boolean(
        target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable),
      )
      if ((e.key === 'h' || e.key === 'H') && !inEditable && !keyModalOpen && !settingsOpen && seatState === 'workshop') {
        setPureShowcase((v) => !v)
        return
      }
      if (e.key !== 'Escape') return
      if (keyModalOpen) {
        setKeyModalOpen(false)
        return
      }
      if (settingsOpen) {
        setSettingsOpen(false)
        return
      }
      if (
        shouldTriggerEscEstop({
          keyModalOpen,
          actionsMenuOpen: drawerOpen,
          preflightOpen: false,
          hasOpenDialog: settingsOpen,
          workerState: snapshot.worker_state,
          estopLatched: snapshot.estop_latched,
        })
      ) {
        void fetch('/api/estop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'keyboard_esc' }),
        })
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [keyModalOpen, settingsOpen, drawerOpen, seatState, snapshot.worker_state, snapshot.estop_latched])

  // Passively enumerate audio/video devices (NEVER silently calls getUserMedia on page load!)
  const refreshMediaDevices = useCallback(async () => {
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.enumerateDevices) return
    try {
      const devices = await navigator.mediaDevices.enumerateDevices()
      const audioIns = devices.filter((d) => d.kind === 'audioinput')
      const videoIns = devices.filter((d) => d.kind === 'videoinput')
      setAudioInputDevices(audioIns)
      setVideoInputDevices(videoIns)
      const labeled = audioIns.find((d) => Boolean(d.label))
      if (labeled && !micLabel) setMicLabel(labeled.label)
    } catch {
      /* ignore */
    }
  }, [micLabel])

  useEffect(() => {
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      setMicPermission('unsupported')
      return
    }
    let active = true
    let permStatus: PermissionStatus | null = null
    void refreshMediaDevices()

    const onDeviceChange = () => void refreshMediaDevices()
    navigator.mediaDevices.addEventListener?.('devicechange', onDeviceChange)

    if (navigator.permissions?.query) {
      void navigator.permissions
        .query({ name: 'microphone' as PermissionName })
        .then((st) => {
          if (!active) return
          permStatus = st
          const sync = () => {
            if (!active) return
            if (st.state === 'granted' || st.state === 'denied' || st.state === 'prompt') {
              setMicPermission(st.state)
            }
          }
          sync()
          st.onchange = sync
        })
        .catch(() => {
          if (active) setMicPermission('prompt')
        })
    } else {
      setMicPermission('prompt')
    }

    return () => {
      active = false
      if (permStatus) permStatus.onchange = null
      navigator.mediaDevices.removeEventListener?.('devicechange', onDeviceChange)
    }
  }, [refreshMediaDevices])

  // Lazily construct VoiceSessionClient wired to avatar + subtitles
  const getOrCreateVoiceClient = useCallback(() => {
    if (voiceClientRef.current) return voiceClientRef.current
    const client = new VoiceSessionClient(lipSyncEngine, {
      onConnectionState: (st, tr, detail) => {
        setVoiceState(st)
        setVoiceTransport(tr)
        if (st === 'connected') {
          setVoiceNotice(null)
        } else if (detail && st === 'error') {
          setStatusNotice(detail)
          setVoiceNotice(`语音连接异常：${detail}（可点左侧「🎙 激活语音」重试）`)
        }
      },
      onSpeechState: (st) => {
        setSpeechState(st)
        setLastActivityEndMs(Date.now())
      },
      onUserSpeechActive: (active) => {
        setUserSpeaking(active)
        setLastActivityEndMs(Date.now())
      },
      onUserTranscript: (text, isFinal) => {
        setUserTranscript(text)
        setLastActivityEndMs(Date.now())
        if (isFinal) {
          markOperatorInteraction()
          appendMessage('operator', text)
        }
      },
      onAssistantTextDelta: (_delta, full) => {
        setSubtitleText(full)
        setLastActivityEndMs(Date.now())
      },
      onAssistantTextDone: (text) => {
        setSubtitleText(text)
        appendMessage('alice', text)
        setUserTranscript('')
        setLastActivityEndMs(Date.now())
      },
      onHallucinationGuard: (matched) => {
        setStatusNotice(`⚠ 幻觉拦截告警：语音前端疑似未经后台 VLM 核验即宣称画面/分拣结果（${matched}），已写入 Run 审计日志。`)
      },
      onExpression: (emo, gest) => {
        triggerAvatarCue(emo, gest)
      },
      onToolActivity: (toolName, status) => {
        setActiveToolLabel(formatToolActivityChip(toolName, status))
        // Dual-lane rule: small talk never stops Auto-Sort; only explicit physical robot commands yield it.
        if (status === 'running' && isPhysicalRobotTool(toolName) && autoSortRef.current.mode !== 'off') {
          autoSortRef.current.stop('operator_voice_command', { cancelTurn: true })
        }
      },
      onTelemetry: (t) => {
        setVoiceTelemetry(t)
      },
      onMicLevel: (rms) => {
        setMicLevel(rms)
      },
      onBilling: (b, warn) => {
        setBilling(b)
        if (warn) {
          setStatusNotice(warn)
          setVoiceNotice(warn)
        }
      },
      onBudgetExceeded: (msg) => {
        setStatusNotice(msg)
        setVoiceNotice(msg)
      },
      onEstopTriggered: (reason) => {
        setStatusNotice(`语音极速急停已触发：${reason}`)
        triggerAvatarCue('apologetic', 'shrug')
      },
      onError: (msg) => {
        setStatusNotice(msg)
        setVoiceNotice(`语音通道提示：${msg}`)
      },
    })
    voiceClientRef.current = client
    return client
  }, [lipSyncEngine, markOperatorInteraction, appendMessage, triggerAvatarCue])

  const handleUpdateSettings = useCallback(
    async (patch: Record<string, unknown>): Promise<AppRuntimeSettings | null> => {
      try {
        const r = await fetch('/api/settings', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(patch),
        })
        if (r.ok) {
          const unwrapped = unwrapSettingsPayload(await r.json())
          let mergedNext: AppRuntimeSettings | null = null
          setSettings((prev) => {
            mergedNext = mergeRuntimeSettings(prev, unwrapped)
            return mergedNext
          })
          void refreshSystemState()
          return mergedNext
        }
      } catch {
        /* offline preview */
      }
      return null
    },
    [refreshSystemState],
  )

  const handleSelectVlmBackend = useCallback(
    (backend: VlmBackendKind, model?: string) => {
      const vlmPatch: Record<string, unknown> = { backend }
      const patch: Record<string, unknown> = { ai_provider: backend, vlm: vlmPatch }
      if (backend === 'ollama') {
        const effModel = model || settings.ollama.vlm_model || 'alice-sys2-qwen3vl-4b-instruct:v1'
        vlmPatch.max_image_dim = 448
        vlmPatch.detail = 'low'
        patch.ollama = {
          chat_model: effModel,
          vlm_model: effModel,
          num_gpu: 'auto',
          keep_alive: '30m',
          temperature: 0.0,
        }
        patch.system2 = {
          profile: 'local_first_hybrid',
          fast_provider: 'ollama',
          fast_model: effModel,
        }
      } else if (model) {
        if (backend === 'openai') {
          vlmPatch.openai_model = model
          patch.openai_chat_model = model
        } else if (backend === 'gemini') {
          vlmPatch.gemini_model = model
          patch.gemini_chat_model = model
        } else if (backend === 'deepseek') {
          vlmPatch.deepseek_model = model
          patch.hybrid_llm_provider = 'deepseek'
          patch.hybrid_llm_model = model
        }
      }
      void handleUpdateSettings(patch)
    },
    [handleUpdateSettings, settings.ollama.vlm_model],
  )

  const handleQuickSaveKey = useCallback(
    async (provider: 'openai' | 'gemini' | 'deepseek', apiKey: string): Promise<string | null> => {
      try {
        const r = await fetch('/api/keys', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ provider, api_key: apiKey }),
        })
        if (!r.ok) {
          const body = (await r.json().catch(() => ({}))) as { detail?: string }
          return body.detail ?? `保存失败 (HTTP ${r.status})`
        }
        await refreshSystemState()
        return null
      } catch (err) {
        return `请求失败：${String(err)}`
      }
    },
    [refreshSystemState],
  )

  const acquireUserMicrophone = useCallback(
    async (deviceIdOverride?: string): Promise<MediaStream> => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setMicPermission('unsupported')
        throw new Error('当前浏览器不支持麦克风采集，请切换「纯文字模式」。')
      }
      const chosenId = deviceIdOverride ?? selectedMicDeviceId
      const existing = micStreamRef.current
      if (existing && existing.getAudioTracks().some((t) => t.readyState === 'live') && !deviceIdOverride) {
        setMicPermission('granted')
        return existing
      }
      if (existing) {
        existing.getTracks().forEach((t) => t.stop())
        micStreamRef.current = null
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
          ...(chosenId ? { deviceId: { exact: chosenId } } : {}),
        },
        video: false,
      })
      micStreamRef.current = stream
      const track = stream.getAudioTracks()[0]
      setMicLabel(track?.label || '默认麦克风')
      setMicPermission('granted')
      void refreshMediaDevices()
      return stream
    },
    [selectedMicDeviceId, refreshMediaDevices],
  )

  const handleTestMicrophone = useCallback(async () => {
    setMicPermission('checking')
    setEnterError(null)
    try {
      const ctx = lipSyncEngine.unlockAudioContextSync()
      void preloadGateAudioCues(ctx)
      await acquireUserMicrophone()
    } catch {
      setMicPermission('denied')
      setEnterError('麦克风授权失败：请在浏览器地址栏允许麦克风访问，或切换「纯文字模式」。')
    }
  }, [lipSyncEngine, acquireUserMicrophone])

  const startVoiceIfNeeded = useCallback(
    async (targetSettings: AppRuntimeSettings, preAcquiredStream?: MediaStream | null): Promise<boolean> => {
      if (targetSettings.interaction_mode !== 'voice') return false
      const client = getOrCreateVoiceClient()
      setVoiceNotice('正在激活实时语音通道…')
      try {
        await client.start({
          sessionId: SESSION_ID,
          settings: targetSettings,
          micStream: preAcquiredStream ?? micStreamRef.current,
          micDeviceId: selectedMicDeviceId || undefined,
          initialMuted: false,
        })
        setVoiceMuted(false)
        setVoiceNotice(null)
        return true
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err)
        setStatusNotice(`语音通道未能连接，已保留文字指令可用：${msg}`)
        setVoiceNotice(`语音未激活：${msg}（可点击左侧「🎙 激活语音」重试）`)
        return false
      }
    },
    [getOrCreateVoiceClient, selectedMicDeviceId],
  )

  // Auto-resume real-time voice when returning from Debug into an already-connected Workshop
  useEffect(() => {
    if (
      boot.gateS1 ||
      boot.qaPreviewWorkshop ||
      seatState !== 'workshop' ||
      !hardwareConnected ||
      entering ||
      settings.interaction_mode !== 'voice' ||
      voiceState !== 'disconnected' ||
      autoVoiceAttemptedRef.current
    ) {
      return
    }
    autoVoiceAttemptedRef.current = true
    if (micPermission === 'granted') {
      lipSyncEngine.unlockAudioContextSync()
      void startVoiceIfNeeded(settings)
    } else {
      setVoiceNotice('实时语音已就绪，点击左侧「🎙 激活语音」立即恢复麦克风对讲。')
    }
  }, [
    boot.gateS1,
    boot.qaPreviewWorkshop,
    seatState,
    hardwareConnected,
    entering,
    settings,
    voiceState,
    micPermission,
    lipSyncEngine,
    startVoiceIfNeeded,
  ])

  const deliverOpeningGreeting = useCallback(
    async (isWelcomeBack = false) => {
      if (!isWelcomeBack && greetedRef.current) return
      greetedRef.current = true
      const cue = buildFactoryProactiveCue(isWelcomeBack ? 'welcome_back' : 'greeting', 0, settings.language)
      triggerAvatarCue(cue.emotion, cue.gesture)
      setSubtitleText(cue.text)

      if (voiceClientRef.current?.isConnected() && voiceClientRef.current.triggerProactiveCue(cue)) {
        return
      }
      appendMessage('alice', cue.text)
      try {
        const r = await fetch('/api/proactive/trigger', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            session_id: SESSION_ID,
            trigger: isWelcomeBack ? 'welcome_back' : 'greeting',
            speak: settings.interaction_mode === 'voice',
          }),
        })
        if (r.ok) {
          const d = (await r.json()) as {
            text?: string
            audio_wav_b64?: string | null
            audio_wav_base64?: string | null
          }
          if (d.text) setSubtitleText(d.text)
          const wav = d.audio_wav_b64 ?? d.audio_wav_base64
          if (wav) {
            setSpeechState('speaking')
            await lipSyncEngine.playWavBase64(wav)
            setSpeechState('idle')
          }
        }
      } catch {
        /* fallback text already shown */
      }
    },
    [settings.language, settings.interaction_mode, triggerAvatarCue, appendMessage, lipSyncEngine],
  )

  // Passive permission only at Gate (per realtime-companion-app §1.2): never auto-prompt getUserMedia() on mount.
  // Users authorize microphone explicitly via the Gate button or primary Enter CTA.

  // Play fixed electronic female facility PA announcement at GATE-01 (independent of user voice tier,
  // works in both voice & text mode, never moves Alice's mouth since Alice wears a black mask at the Gate).
  const triggerGateSystemPa = useCallback(
    async (kind: 'intro' | 'fail'): Promise<boolean> => {
      if (enteringRef.current) return false
      const ctx = lipSyncEngine.unlockAudioContextSync()
      const started = await playGateCheckpointPa(ctx, kind, 0.88)
      if (!started) {
        setGatePaWaitingGesture(true)
      } else {
        setGatePaWaitingGesture(false)
      }
      return started
    },
    [lipSyncEngine],
  )

  const gateFailAnnouncedRef = useRef(false)

  // Hard kill-switch: Gate PA voice MUST immediately stop whenever leaving GATE-01 or entering Workshop
  useEffect(() => {
    if (seatState !== 'gate' || entering) {
      stopGateCheckpointPa()
      setGatePaWaitingGesture(false)
    }
  }, [seatState, entering])

  // Auto-play fixed facility PA checkpoint announcement on Gate load (only after bootStateResolved confirms we stay at Gate)
  useEffect(() => {
    if (!bootStateResolved || boot.gateS1 || boot.qaHideHud || seatState !== 'gate' || entering) return
    if (gatePromptAttemptedRef.current) return
    gatePromptAttemptedRef.current = true
    void triggerGateSystemPa('intro')
  }, [bootStateResolved, boot.gateS1, boot.qaHideHud, seatState, entering, triggerGateSystemPa])

  // If deep check later returns SHALL_NOT_PASS, announce fixed PA warning once cleanly
  useEffect(() => {
    if (!bootStateResolved || boot.gateS1 || boot.qaHideHud || seatState !== 'gate' || entering) return
    if (configCheck?.verdict === 'SHALL_NOT_PASS') {
      if (!gateFailAnnouncedRef.current) {
        gateFailAnnouncedRef.current = true
        void triggerGateSystemPa('fail')
      }
    } else if (configCheck?.verdict === 'PASS') {
      gateFailAnnouncedRef.current = false
    }
  }, [bootStateResolved, boot.gateS1, boot.qaHideHud, seatState, entering, configCheck?.verdict, triggerGateSystemPa])

  // Silent one-shot unlock if browser autoplay policy blocked cold PA playback before first user gesture
  useEffect(() => {
    if (seatState !== 'gate' || !gatePaWaitingGesture || entering) return
    const onFirstGesture = (ev: Event) => {
      const target = ev.target as HTMLElement | null
      if (target?.closest?.('.primary-cyber-btn')) return
      window.removeEventListener('pointerdown', onFirstGesture, true)
      window.removeEventListener('keydown', onFirstGesture, true)
      const kind: 'intro' | 'fail' = configCheck?.verdict === 'SHALL_NOT_PASS' ? 'fail' : 'intro'
      void triggerGateSystemPa(kind)
    }
    window.addEventListener('pointerdown', onFirstGesture, true)
    window.addEventListener('keydown', onFirstGesture, true)
    return () => {
      window.removeEventListener('pointerdown', onFirstGesture, true)
      window.removeEventListener('keydown', onFirstGesture, true)
    }
  }, [seatState, gatePaWaitingGesture, entering, configCheck?.verdict, triggerGateSystemPa])

  // Strict Real-Hardware + Plan + Gate Entry Workshop flow:
  // 1. Synchronously unlock AudioContext & silence any Gate PA announcement
  // 2. Verify microphone (already granted at Gate in voice mode) + final deep /api/config/check === PASS
  // 3. Connect real SO-101 VLA worker FIRST (never falsely open doors or say "Access granted" if hardware connect fails!)
  // 4. Once real hardware is live & holding: slide open 3D armored blast doors + play door SFX + fixed female electronic PA
  // 5. Enter 3D Workshop (Alice unmasks & puts away wand) -> activate live real-time voice + Alice greeting!
  const handleEnterWorkshop = useCallback(async () => {
    enteringRef.current = true
    setEntering(true)
    setEnterError(null)
    setGatePaWaitingGesture(false)
    stopGateCheckpointPa()
    lipSyncEngine.stopAllPlayback()
    setEnterStatusText('正在核验门禁音频与麦克风授权…')

    const audioCtx = lipSyncEngine.unlockAudioContextSync()
    let liveMicStream: MediaStream | null = null
    try {
      await lipSyncEngine.ensureInitialized()
      void preloadGateAudioCues(audioCtx ?? lipSyncEngine.getAudioContext())

      if (settings.interaction_mode === 'voice') {
        try {
          liveMicStream = await acquireUserMicrophone()
        } catch (micErr) {
          setMicPermission('denied')
          playGateDeniedTone(lipSyncEngine.getAudioContext() ?? audioCtx)
          setEnterError(
            `麦克风未授权，无法以语音方案进入：${micErr instanceof Error ? micErr.message : String(micErr)}（请先在门禁允许麦克风或切换纯文字方案）`,
          )
          return
        }
      }

      // Step 2: Re-verify deep /api/config/check === PASS (6-servo bus + live V4L2 frames + active plan voice/AI stack)
      setEnterStatusText('正在深度核验 6 舵机电机、三路相机与方案链路…')
      const checkRes = await fetch('/api/config/check', { method: 'POST' })
      const checkData = (await checkRes.json()) as ConfigCheckResponse
      setConfigCheck(checkData)
      if (checkData.verdict !== 'PASS') {
        playGateDeniedTone(lipSyncEngine.getAudioContext() ?? audioCtx)
        setEnterError('入场深度安检未全项 PASS（请查看上方标红项），装甲闸门维持锁定。')
        enteringRef.current = false
        void triggerGateSystemPa('fail')
        return
      }

      // Step 3: Connect real SO-101 VLA worker BEFORE opening armored doors & playing "Access granted"
      const activePolName = getPolicyShortName({
        id: settings.robot.policy_id,
        family: settings.robot.policy_family,
      })
      setEnterStatusText(`安检 PASS · 正在上电接管 SO-101 机械臂与加载 ${activePolName}…`)
      const connRes = await fetch('/api/vla/connect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dry_sim_worker: false }),
      })
      const connData = (await connRes.json()) as { ok?: boolean; error?: string }
      if (!connRes.ok || !connData.ok) {
        setGateOpen(false)
        playGateDeniedTone(lipSyncEngine.getAudioContext() ?? audioCtx)
        triggerAvatarCue('apologetic', 'gate_block')
        setEnterError(connData.error ?? 'SO-101 真机连接失败，请检查串口、供电与相机后重试。')
        return
      }

      // Step 4: Real hardware is live & holding -> open armored blast doors + play door SFX + female electronic PA!
      setEnterStatusText('真机已就位 · 正在开启装甲闸门并播报入场语音…')
      setGateOpen(true)
      triggerAvatarCue('warm_smile', 'gate_welcome')
      void playGateOpenSequence(lipSyncEngine.getAudioContext() ?? audioCtx, {
        paDelaySec: 0.42,
        doorGain: 0.84,
        paGain: 0.94,
      })

      await new Promise((r) => window.setTimeout(r, 3200))
      setSeatState('workshop')
      setCameraMode('workshop_seated')

      // Step 5: Activate live 4-tier real-time voice immediately upon entering the Workshop
      const voiceConnected = await startVoiceIfNeeded(settings, liveMicStream)
      if (voiceConnected) {
        await new Promise((r) => window.setTimeout(r, 350))
      }
      await deliverOpeningGreeting(false)
    } catch (err) {
      setGateOpen(false)
      playGateDeniedTone(lipSyncEngine.getAudioContext() ?? audioCtx)
      setEnterError(`进入车间失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      enteringRef.current = false
      setEntering(false)
      setEnterStatusText(null)
    }
  }, [
    lipSyncEngine,
    settings,
    acquireUserMicrophone,
    triggerAvatarCue,
    startVoiceIfNeeded,
    deliverOpeningGreeting,
    triggerGateSystemPa,
  ])

  // Proactive Host Engine + 60s mid-session AFK waiting-outside guard
  // Strict D2 gate: idle banter ONLY when no conversation/VLM ReAct/robot motion AND >= 5s complete silence!
  const robotBusy =
    snapshot.worker_state === 'running_sort' ||
    snapshot.worker_state === 'returning_rest' ||
    snapshot.worker_state === 'warming_up'
  const conversationActive = userSpeaking || speechState !== 'idle' || sendingChat

  useProactiveFactoryHost({
    active: !boot.gateS1 && !boot.qaPreviewWorkshop && seatState === 'workshop',
    mode: settings.proactive_mode,
    seatState,
    language: settings.language,
    busy: settingsOpen || keyModalOpen,
    estopLatched: snapshot.estop_latched,
    conversationActive,
    stationAgentBusy: stationAgentBusy || autoSort.mode !== 'off',
    robotMoving: robotBusy,
    hasInteractedOnce,
    lastInteractionMs,
    lastActivityEndMs,
    onIdleCue: (cue) => {
      triggerAvatarCue(cue.emotion, cue.gesture)
      setSubtitleText(cue.text)
      if (voiceClientRef.current?.isConnected()) {
        voiceClientRef.current.triggerProactiveCue(cue)
      }
    },
    onMicroLifeCue: (cue) => {
      setMicroLifeCue(cue)
      window.setTimeout(() => setMicroLifeCue('none'), 3800)
    },
    onAfkKickout: (cue) => {
      setWaitingMessage(cue.text)
      setSubtitleText(cue.text)
      triggerAvatarCue('teasing', 'wave')
      voiceClientRef.current?.stop()
      setSeatState('waiting_outside')
      setCameraMode('waiting_outside')
      setInspectorOpen(false)
      setDrawerOpen(false)
    },
  })

  const handleReturnFromWaitingOutside = useCallback(async () => {
    lipSyncEngine.unlockAudioContextSync()
    markOperatorInteraction()
    setSeatState('workshop')
    setCameraMode('workshop_seated')
    await startVoiceIfNeeded(settings)
    await deliverOpeningGreeting(true)
  }, [lipSyncEngine, markOperatorInteraction, startVoiceIfNeeded, settings, deliverOpeningGreeting])

  const handleCancelChat = useCallback(() => {
    chatAbortRef.current?.abort()
    chatAbortRef.current = null
    setSendingChat(false)
    setActiveToolLabel(null)
    setSpeechState('idle')
    void fetch('/api/chat/cancel', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: SESSION_ID, reason: 'gui_stop' }),
    }).catch(() => {})
  }, [])

  const refreshContextState = useCallback(async () => {
    try {
      const r = await fetch(`/api/conversation/${encodeURIComponent(SESSION_ID)}/context`)
      if (!r.ok) return
      const data = (await r.json()) as ConversationContextState
      if (data && data.ok) setContextState(data)
    } catch {
      /* ignore transient fetch error */
    }
  }, [])

  useEffect(() => {
    void refreshContextState()
  }, [refreshContextState])

  const handleCompactContext = useCallback(async () => {
    try {
      const r = await fetch(`/api/conversation/${encodeURIComponent(SESSION_ID)}/compact`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ keep_recent_messages: 2, reason: 'manual_3d_panel' }),
      })
      if (!r.ok) return
      const data = await r.json()
      if (data?.context_state) {
        setContextState(data.context_state as ConversationContextState)
      } else {
        await refreshContextState()
      }
    } catch {
      /* ignore */
    }
  }, [refreshContextState])

  const handleChangeMemoryMode = useCallback(
    async (nextMode: MemoryMode) => {
      try {
        const r = await fetch('/api/settings', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ system2: { memory_mode: nextMode } }),
        })
        if (!r.ok) return
        setSettings((prev) => ({
          ...prev,
          system2: { ...(prev.system2 ?? {}), memory_mode: nextMode },
        }))
        await refreshContextState()
      } catch {
        /* ignore */
      }
    },
    [refreshContextState],
  )

  const handleSubmitChat = useCallback(async () => {
    const text = chatInput.trim()
    if (!text || snapshot.estop_latched || sendingChat) return
    setChatInput('')
    markOperatorInteraction()
    appendMessage('operator', text)

    // Route through active voice session if connected
    if (voiceClientRef.current?.isConnected()) {
      const sent = voiceClientRef.current.sendText(text)
      if (sent) return
    }

    const ctrl = new AbortController()
    chatAbortRef.current = ctrl
    setSendingChat(true)
    setActiveToolLabel(null)
    setSpeechState('thinking')
    let streamedReply = ''
    const collectedSteps: NonNullable<ChatBubble['harnessSteps']> = []

    try {
      const r = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text,
          session_id: SESSION_ID,
          speak: settings.interaction_mode === 'voice' && settings.speak_on_text,
        }),
        signal: ctrl.signal,
      })
      if (!r.ok || !r.body) {
        setStatusNotice(`指令返回异常 (${r.status})`)
        return
      }
      const reader = r.body.getReader()
      const decoder = new TextDecoder()
      let buf = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buf += decoder.decode(value, { stream: true })
        const parts = buf.split('\n\n')
        buf = parts.pop() ?? ''
        for (const chunk of parts) {
          const line = chunk
            .split('\n')
            .find((l) => l.startsWith('data:'))
          if (!line) continue
          const jsonStr = line.slice(5).trim()
          if (!jsonStr) continue
          let ev: Record<string, unknown>
          try {
            ev = JSON.parse(jsonStr) as Record<string, unknown>
          } catch {
            continue
          }
          const evType = String(ev.type ?? '')
          if (evType === 'meta' && ev.context_budget && typeof ev.context_budget === 'object') {
            const liveBudget = ev.context_budget as ContextBudgetSnapshot
            setContextState((prev) =>
              prev ? { ...prev, memory_mode: liveBudget.memory_mode, context_budget: liveBudget } : prev,
            )
          } else if (evType === 'text_delta' && typeof ev.delta === 'string') {
            streamedReply += ev.delta
            setSubtitleText(streamedReply)
          } else if (evType === 'tool_call') {
            const tname = String(ev.name ?? '')
            setActiveToolLabel(formatToolActivityChip(tname, 'running'))
            if (isPhysicalRobotTool(tname) && autoSortRef.current.mode !== 'off') {
              autoSortRef.current.stop('operator_chat_command', { cancelTurn: true })
            }
            if (tname === 'inspect_sorting_station') triggerAvatarCue('curious', 'point_monitors')
            else if (tname === 'execute_vla_pick_and_place') triggerAvatarCue('focused_serving', 'dispatch')
          } else if (evType === 'tool_result') {
            setActiveToolLabel(null)
          } else if (evType === 'expression') {
            const emo = String(ev.emotion ?? 'warm_smile') as CompanionEmotion
            const gest = String(ev.gesture ?? 'none') as CompanionGesture
            triggerAvatarCue(emo, gest)
          } else if (evType === 'harness_step') {
            const stepObj = (ev.step_data ?? ev.step) as NonNullable<ChatBubble['harnessSteps']>[number] | undefined
            if (stepObj && typeof stepObj === 'object') {
              collectedSteps.push(stepObj)
            }
          } else if (evType === 'done') {
            const llmMeta =
              ev.llm_meta && typeof ev.llm_meta === 'object' ? (ev.llm_meta as Record<string, unknown>) : null
            if (llmMeta?.context_budget && typeof llmMeta.context_budget === 'object') {
              const finalBudget = llmMeta.context_budget as ContextBudgetSnapshot
              setContextState((prev) =>
                prev ? { ...prev, memory_mode: finalBudget.memory_mode, context_budget: finalBudget } : prev,
              )
            }
            const finalText = String(ev.reply ?? streamedReply).trim()
            const finalSteps = Array.isArray(ev.harness_steps)
              ? (ev.harness_steps as NonNullable<ChatBubble['harnessSteps']>)
              : collectedSteps
            if (finalText) {
              streamedReply = finalText
              setSubtitleText(finalText)
              appendMessage('alice', finalText, finalSteps)
              const inferred = inferFactoryExpressionFromText(finalText)
              triggerAvatarCue(inferred.emotion, inferred.gesture)
            }
          } else if (evType === 'error') {
            setStatusNotice(`流式对话异常：${String(ev.error ?? 'unknown')}`)
          }
        }
      }

      if (streamedReply && settings.speak_on_text && settings.interaction_mode === 'voice') {
        try {
          const ttsRes = await fetch('/api/voice/test', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: streamedReply.slice(0, 280), language: settings.language }),
          })
          if (ttsRes.ok) {
            const ttsData = (await ttsRes.json()) as { audio_wav_b64?: string; audio_wav_base64?: string }
            const wav = ttsData.audio_wav_b64 ?? ttsData.audio_wav_base64
            if (wav) {
              setSpeechState('speaking')
              await lipSyncEngine.playWavBase64(wav)
            }
          }
        } catch {
          /* non-fatal TTS */
        }
      }
    } catch (err) {
      if ((err as { name?: string })?.name !== 'AbortError') {
        setStatusNotice(`请求失败：${String(err)}`)
      }
    } finally {
      chatAbortRef.current = null
      setSendingChat(false)
      setActiveToolLabel(null)
      setSpeechState('idle')
      void refreshContextState()
    }
  }, [
    chatInput,
    snapshot.estop_latched,
    sendingChat,
    markOperatorInteraction,
    appendMessage,
    settings.interaction_mode,
    settings.speak_on_text,
    settings.language,
    triggerAvatarCue,
    lipSyncEngine,
    refreshContextState,
  ])

  const handleTestVoice = useCallback(
    async (opts?: VoiceTestOptions) => {
      setTestingVoice(true)
      lipSyncEngine.unlockAudioContextSync()
      const effLang = opts?.language ?? settings.language
      try {
        const body: Record<string, unknown> = {
          text:
            opts?.text ??
            (effLang === 'en-US'
              ? "Hi, I'm Alice from Cyber Sorting Bay 01! All three cameras and SO-101 telemetry are online."
              : '嗨，我是 01 号赛博分拣工位的值守官 Alice！三路监控与 SO-101 机械臂已经准备就绪啦。'),
          language: effLang,
        }
        if (opts?.voice) body.voice = opts.voice
        if (opts?.engine) body.engine = opts.engine
        if (opts?.tier_override) body.tier_override = opts.tier_override
        if (opts?.local_engine_override) body.local_engine_override = opts.local_engine_override
        if (typeof opts?.kokoro_speaker_id === 'number') body.kokoro_speaker_id = opts.kokoro_speaker_id
        if (typeof opts?.tts_speed === 'number') body.tts_speed = opts.tts_speed
        if (typeof opts?.tts_pitch_semitones === 'number') body.tts_pitch_semitones = opts.tts_pitch_semitones

        const r = await fetch('/api/voice/test', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        })
        const d = (await r.json()) as {
          ok?: boolean
          audio_wav_b64?: string
          audio_wav_base64?: string
          detail?: string
        }
        const wav = d.audio_wav_b64 ?? d.audio_wav_base64
        if (r.ok && wav) {
          setSpeechState('speaking')
          triggerAvatarCue('warm_smile', 'wave')
          await lipSyncEngine.playWavBase64(wav)
          setSpeechState('idle')
        } else {
          setStatusNotice(d.detail ?? '音色试听失败，请确认对应语音引擎或密钥已就绪')
        }
      } catch (err) {
        setStatusNotice(`音色试听失败：${String(err)}`)
      } finally {
        setTestingVoice(false)
      }
    },
    [lipSyncEngine, settings.language, triggerAvatarCue],
  )

  const handleClearCollisionLock = useCallback(async () => {
    setClearingCollisionLock(true)
    try {
      const r = await fetch('/api/vla/collision-lock/clear', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason: 'operator_3d_stage_inspected_and_cleared' }),
      })
      const data = await r.json().catch(() => ({}))
      if (r.ok && data?.ok !== false) {
        setReactLoopHud((prev) => ({ ...prev, collisionHardLocked: false }))
        if (data?.snapshot && typeof data.snapshot === 'object') {
          setSnapshot((prev) => ({ ...prev, ...(data.snapshot as Partial<StationSnapshot>) }))
        }
        setStatusNotice('🔓 碰撞硬锁已解除，机械臂恢复可调度状态')
      } else {
        setStatusNotice(`解除碰撞硬锁失败：${String(data?.error ?? `HTTP ${r.status}`)}`)
      }
    } catch (err) {
      setStatusNotice(`解除碰撞硬锁请求异常：${String(err)}`)
    } finally {
      setClearingCollisionLock(false)
    }
  }, [])

  const handleSwitchSafetyLevel = useCallback(
    async (nextLevel: SafetySupervisionLevel) => {
      setSwitchingSafetyLevel(true)
      const handAct = nextLevel === 'relaxed' ? 'warn_only' : nextLevel === 'paranoid' ? 'estop' : 'pause_hold'
      try {
        const r = await fetch('/api/settings', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            system2: {
              safety_level: nextLevel,
              human_intrusion_action: handAct,
            },
          }),
        })
        if (r.ok) {
          const unwrapped = unwrapSettingsPayload(await r.json())
          setSettings((prev) => mergeRuntimeSettings(prev, unwrapped))
          setReactLoopHud((prev) => ({ ...prev, safetyLevel: nextLevel }))
          const labelZh =
            nextLevel === 'relaxed'
              ? '宽松（仅告警）'
              : nextLevel === 'strict'
                ? '严格（高灵敏）'
                : nextLevel === 'paranoid'
                  ? '急停级（最高）'
                  : '平衡（推荐）'
          setStatusNotice(
            langRef.current === 'en-US'
              ? `🛡 Safety level switched to ${nextLevel}`
              : `🛡 安全监督等级已切换为：${labelZh}`,
          )
          void refreshSystemState()
        }
      } catch {
        /* ignore transient fetch error */
      } finally {
        setSwitchingSafetyLevel(false)
      }
    },
    [refreshSystemState],
  )

  const handleSaveSettings = useCallback(
    async (nextDraft: AppRuntimeSettings): Promise<string | null> => {
      const prev = settings
      try {
        const r = await fetch('/api/settings?validate_readiness=true', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(nextDraft),
        })
        if (!r.ok) {
          const errBody = (await r.json().catch(() => ({}))) as { detail?: string }
          return errBody.detail ?? `保存失败 (HTTP ${r.status})`
        }
        const unwrapped = unwrapSettingsPayload(await r.json())
        const saved = mergeRuntimeSettings(prev, unwrapped)
        setSettings(saved)
        void refreshSystemState()
        void refreshContextState()

        // Hot-apply or cleanly reconnect active voice session in Workshop
        if (seatState === 'workshop') {
          const voiceTransportChanged =
            saved.interaction_mode !== prev.interaction_mode ||
            saved.voice_tier !== prev.voice_tier ||
            saved.realtime_model !== prev.realtime_model ||
            saved.realtime_voice !== prev.realtime_voice ||
            saved.realtime_transport !== prev.realtime_transport ||
            saved.gemini_live_model !== prev.gemini_live_model ||
            saved.gemini_voice !== prev.gemini_voice ||
            saved.local_tts_engine !== prev.local_tts_engine

          if (saved.interaction_mode === 'text') {
            voiceClientRef.current?.stop()
          } else if (voiceTransportChanged) {
            await startVoiceIfNeeded(saved)
          } else {
            if (saved.full_duplex !== prev.full_duplex) {
              voiceClientRef.current?.setFullDuplex(saved.full_duplex)
            }
            if (saved.language !== prev.language || saved.proactive_mode !== prev.proactive_mode) {
              voiceClientRef.current?.refreshWebRtcInstructions()
            }
          }
        }
        return null
      } catch (err) {
        return `保存请求异常：${String(err)}`
      }
    },
    [settings, refreshSystemState, refreshContextState, seatState, startVoiceIfNeeded],
  )

  const handleToggleLiveVideo = useCallback(async (enabled: boolean) => {
    try {
      const r = await fetch('/api/runs/current/video', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled }),
      })
      if (r.ok) {
        const d = (await r.json()) as { run_id?: string | null; video_active?: boolean }
        setActiveRunId(d.run_id ?? activeRunId)
        setVideoRecordingActive(Boolean(d.video_active))
      }
    } catch {
      /* ignore */
    }
  }, [activeRunId])

  const openSettingsTab = useCallback((tab: 'voice_vlm' | 'pipeline' | 'recording' | 'visual' | 'hardware' = 'voice_vlm') => {
    setSettingsInitialTab(tab)
    setSettingsOpen(true)
  }, [])

  const handleToggleLanguage = useCallback(async () => {
    const nextLang = settings.language === 'en-US' ? 'zh-CN' : 'en-US'
    await handleUpdateSettings({ language: nextLang })
    voiceClientRef.current?.refreshWebRtcInstructions()
  }, [settings.language, handleUpdateSettings])

  const handleToggleVoiceButton = useCallback(async () => {
    lipSyncEngine.unlockAudioContextSync()
    if (settings.interaction_mode === 'text') {
      await handleUpdateSettings({ interaction_mode: 'voice' })
      await startVoiceIfNeeded({ ...settings, interaction_mode: 'voice' })
      return
    }
    const client = getOrCreateVoiceClient()
    if (voiceState === 'connected') {
      const nextMuted = !voiceMuted
      client.setMicMuted(nextMuted)
      setVoiceMuted(nextMuted)
    } else {
      await startVoiceIfNeeded(settings)
    }
  }, [lipSyncEngine, settings, handleUpdateSettings, startVoiceIfNeeded, getOrCreateVoiceClient, voiceState, voiceMuted])

  const handleToggleInspector = useCallback(() => {
    setInspectorOpen((prev) => {
      const next = !prev
      setCameraMode(next ? 'monitor_inspector' : 'workshop_seated')
      return next
    })
  }, [])

  const handleSwitchPolicy = useCallback(
    async (policyId: string) => {
      if (!policyId || switchingPolicyId) return
      setSwitchingPolicyId(policyId)
      setPolicySwitchError(null)
      setPolicySwitchNotice(null)
      try {
        const r = await fetch('/api/vla/switch-policy', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ policy_id: policyId }),
        })
        const d = (await r.json().catch(() => ({}))) as {
          ok?: boolean
          mode?: string
          policy_id?: string
          policy_family?: AppRuntimeSettings['robot']['policy_family']
          checkpoint_path?: string
          base_vlm_path?: string
          n_action_steps?: number
          vram_used_gb?: number
          load_time_s?: number
          error?: string
          detail?: string
          snapshot?: Partial<StationSnapshot>
        }
        if (!r.ok || !d.ok) {
          setPolicySwitchError(d.error || d.detail || `策略切换失败 (HTTP ${r.status})`)
          return
        }
        if (d.snapshot) {
          setSnapshot((prev) => ({ ...prev, ...d.snapshot }))
        }
        const nextId = d.policy_id ?? policyId
        const nextFam = d.policy_family ?? settings.robot.policy_family
        setSettings((prev) => ({
          ...prev,
          robot: {
            ...prev.robot,
            policy_id: nextId,
            policy_family: nextFam,
            checkpoint_path: d.checkpoint_path ?? prev.robot.checkpoint_path,
            base_vlm_path: d.base_vlm_path ?? prev.robot.base_vlm_path,
            n_action_steps: d.n_action_steps ?? prev.robot.n_action_steps,
          },
        }))
        const shortName = getPolicyShortName({ id: nextId, family: nextFam })
        const msg =
          d.mode === 'hot_switched'
            ? `已零掉力矩热切至 ${shortName} (${(d.vram_used_gb ?? 0).toFixed(1)} GB · ${(d.load_time_s ?? 0).toFixed(1)}s)`
            : `已切换默认 VLA 策略为 ${shortName}，正在同步入场体检…`
        setPolicySwitchNotice(msg)
        setStatusNotice(msg)
        void refreshSystemState()
      } catch (err) {
        setPolicySwitchError(`策略切换请求异常：${String(err)}`)
      } finally {
        setSwitchingPolicyId(null)
      }
    },
    [switchingPolicyId, settings.robot.policy_family, refreshSystemState],
  )

  const handleSwitchNaiveMode = useCallback(() => {
    autoSortRef.current.stop('switch_to_naive', { cancelTurn: true, silent: true })
    voiceClientRef.current?.stop()
    if (onSwitchToNaive) {
      onSwitchToNaive()
      return
    }
    const url = new URL(window.location.href)
    url.searchParams.set('mode', 'naive')
    url.searchParams.delete('gate')
    url.searchParams.delete('qaPreview')
    window.location.assign(url.toString())
  }, [onSwitchToNaive])

  // Direct zero-LLM robot controls
  const runRobotOp = useCallback(
    async (tag: string, fn: () => Promise<void>) => {
      setBusyAction(tag)
      setStatusNotice(null)
      markOperatorInteraction()
      try {
        await fn()
      } finally {
        setBusyAction(null)
      }
    },
    [markOperatorInteraction],
  )

  const handleSortSku = useCallback(
    (sku: SkuSlotId) =>
      void runRobotOp(sku, async () => {
        autoSortRef.current.stop('manual_sku_sort', { cancelTurn: true })
        triggerAvatarCue('focused_serving', 'dispatch')
        const r = await fetch('/api/vla/sort', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: SESSION_ID, items: [{ sku_id: sku, quantity: 1 }] }),
        })
        const d = (await r.json()) as { ok?: boolean; reason?: string }
        setStatusNotice(d.reason ?? (d.ok ? `已下发 ${SKU_META[sku].nameZh} 分拣指令` : '下发失败'))
      }),
    [runRobotOp, triggerAvatarCue],
  )

  const handleAutoSort = useCallback(() => {
    markOperatorInteraction()
    autoSort.toggle()
  }, [autoSort, markOperatorInteraction])

  const handleVlmInspect = useCallback(
    () =>
      void runRobotOp('vlm', async () => {
        triggerAvatarCue('curious', 'point_monitors')
        const r = await fetch('/api/vlm/inspect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ update_live_inventory: true }),
        })
        const d = (await r.json()) as { detail?: string; meta?: { latency_ms?: number } }
        setStatusNotice(r.ok ? `双摄盘点完成 (${d.meta?.latency_ms ?? 0} ms)` : d.detail ?? 'VLM 盘点失败')
      }),
    [runRobotOp, triggerAvatarCue],
  )

  const handlePauseHold = useCallback(
    () =>
      void runRobotOp('pause', async () => {
        autoSortRef.current.stop('manual_pause', { cancelTurn: true })
        const r = await fetch('/api/vla/cancel', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'gui_drawer_pause_hold' }),
        })
        setStatusNotice(r.ok ? '已暂停当前分拣并维持安全持位' : `暂停请求失败 (HTTP ${r.status})`)
      }),
    [runRobotOp],
  )

  const handleReturnRest = useCallback(
    () =>
      void runRobotOp('rest', async () => {
        autoSortRef.current.stop('manual_return_rest', { cancelTurn: true })
        const r = await fetch('/api/vla/return-to-rest', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'gui_drawer_return_rest' }),
        })
        setStatusNotice(r.ok ? '已请求机械臂平滑退回 Rest 安全包络' : `归位请求失败 (HTTP ${r.status})`)
      }),
    [runRobotOp],
  )

  const handleDisconnectToGate = useCallback(
    () =>
      void runRobotOp('disconnect', async () => {
        autoSortRef.current.stop('disconnect_to_gate', { cancelTurn: true, silent: true })
        voiceClientRef.current?.stop()
        await fetch('/api/vla/disconnect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'operator_disconnect_gui', safe_park_first: true }),
        })
        setSnapshot((prev) => applyDisconnectToGateSnapshot(prev))
        setGateOpen(false)
        setInspectorOpen(false)
        setDrawerOpen(false)
        setPureShowcase(false)
        setSeatState('gate')
        setCameraMode('gate_entry')
        gatePromptAttemptedRef.current = false
        await refreshSystemState()
      }),
    [runRobotOp, refreshSystemState],
  )

  const handleEstopClick = useCallback(async () => {
    setBusyAction('estop')
    try {
      const endpoint = snapshot.estop_latched ? '/api/estop/reset' : '/api/estop'
      const r = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason: 'gui_top_bar' }),
      })
      if (r.ok && snapshot.estop_latched) {
        setSnapshot((prev) => applyEstopResumeSnapshot(prev))
      } else if (r.ok && !snapshot.estop_latched) {
        setSnapshot((prev) => applyEstopLatchSnapshot(prev, 'gui_top_bar'))
      }
    } finally {
      setBusyAction(null)
    }
  }, [snapshot.estop_latched])

  const effectiveGateStatus: GateAccessStatus =
    boot.gateStatusOverride ??
    (checkingConfig && !configCheck
      ? 'checking'
      : configCheck?.verdict === 'PASS'
        ? 'pass'
        : 'shall_not_pass')

  const isExterior = isExteriorCameraMode(cameraMode)
  const resolvedPipeline = useMemo(() => resolveActivePipeline(settings, health), [settings, health])
  const connGuard3d = computeConnectionGuardState({
    wsConnected: wsConnected3d,
    workerState: snapshot.worker_state,
    passiveDisconnect: passiveDisconnect3d,
  })

  return (
    <div className="factory-root">
      <CyberFactoryStage
        cameraMode={cameraMode}
        debugMode={debugMode}
        renderQuality={settings.render_quality}
        gateS1Mode={boot.gateS1}
        gateStatus={effectiveGateStatus}
        gateOpen={gateOpen || boot.gateOpenOverride}
        inspectorOpen={inspectorOpen}
        estopLatched={snapshot.estop_latched}
        conveyorRunning={snapshot.worker_state === 'running_sort'}
        hardwareConnected={hardwareConnected}
        liveCameraTextures={cameraCanvases.textures}
        liveCameraStatus={cameraCanvases.liveStatus}
        aliceLoaded={aliceLoaded}
        armPose={snapshot.arm_pose}
        inventory={snapshot.inventory}
        onClickMonitor={() => {
          if (boot.gateS1) {
            setInspectorOpen((v) => {
              const next = !v
              setCameraMode(next ? 'monitor_inspector' : 'gate_s1')
              return next
            })
          } else if (seatState === 'workshop') {
            handleToggleInspector()
          }
        }}
        characterSlot={
          <FactoryAliceAvatar
            isExterior={isExterior}
            gateStatus={effectiveGateStatus}
            gateOpen={gateOpen || boot.gateOpenOverride}
            speechState={speechState}
            emotion={emotion}
            gesture={gesture}
            gestureSeq={gestureSeq}
            armPose={snapshot.arm_pose}
            lipSyncEngine={lipSyncEngine}
            faceGazeRef={gazeRef}
            microLifeCue={microLifeCue}
            disabled={boot.gateS1}
            onLoaded={() => setAliceLoaded(true)}
          />
        }
      />

      {boot.gateS1 && (
        <div className="gate-s1-badge">
          GATE S1 PURE SCENE · CAM={cameraMode} · DEBUG={debugMode}
        </div>
      )}

      {/* Exterior Cyber Gate Entry Overlay (right-docked, unobstructed left-center Alice + Gate) */}
      {!boot.gateS1 && !boot.qaHideHud && seatState === 'gate' && (
        <CyberGateEntryOverlay
          settings={settings}
          health={health}
          configCheck={configCheck}
          gateStatus={effectiveGateStatus}
          checkingConfig={checkingConfig}
          entering={entering}
          enterStatusText={enterStatusText}
          enterError={enterError}
          micPermission={micPermission}
          audioInputDevices={audioInputDevices}
          videoInputDevices={videoInputDevices}
          selectedMicDeviceId={selectedMicDeviceId}
          selectedUserCamDeviceId={selectedUserCamDeviceId}
          micLabel={micLabel}
          gazeCameraEnabled={gazeCameraEnabled}
          policies={manifestPolicies}
          switchingPolicyId={switchingPolicyId}
          policySwitchError={policySwitchError}
          onSelectPolicy={(pid) => void handleSwitchPolicy(pid)}
          onOpenCompareModal={() => setCompareModalOpen(true)}
          onSelectInteractionMode={(mode: InteractionMode) => void handleUpdateSettings({ interaction_mode: mode })}
          onSelectVoiceTier={(tier: VoiceTier) => void handleUpdateSettings({ voice_tier: tier })}
          onSelectVoiceModel={(patch) => void handleUpdateSettings(patch)}
          onSelectVlmBackend={handleSelectVlmBackend}
          onSelectMicDevice={(deviceId: string) => {
            setSelectedMicDeviceId(deviceId)
            if (micStreamRef.current) {
              micStreamRef.current.getTracks().forEach((t) => t.stop())
              micStreamRef.current = null
            }
          }}
          onSelectUserCamDevice={setSelectedUserCamDeviceId}
          onTestMicrophone={() => void handleTestMicrophone()}
          onToggleGazeCamera={setGazeCameraEnabled}
          onQuickSaveKey={handleQuickSaveKey}
          onRecheckConfig={() => void refreshSystemState()}
          onOpenKeyModal={() => setKeyModalOpen(true)}
          onOpenSettings={() => setSettingsOpen(true)}
          onEnterWorkshop={() => void handleEnterWorkshop()}
        />
      )}

      {/* 60s Mid-Session AFK Waiting Outside Overlay */}
      {!boot.gateS1 && !boot.qaHideHud && seatState === 'waiting_outside' && (
        <WaitingOutsideOverlay
          message={waitingMessage}
          onReturnToWorkshop={() => void handleReturnFromWaitingOutside()}
        />
      )}

      {/* Interior 3D Workshop HUD */}
      {!boot.gateS1 && !boot.qaHideHud && seatState === 'workshop' && (
        <>
          <TopFactoryBar
            snapshot={snapshot}
            voiceState={voiceState}
            voiceTransport={voiceTransport}
            voiceMuted={voiceMuted}
            interactionMode={settings.interaction_mode}
            language={settings.language}
            modelPillLabel={resolvedPipeline.topPillLabel}
            modelPillBillable={resolvedPipeline.billable}
            activePolicyShortLabel={getPolicyShortName({
              id: snapshot.policy_id || settings.robot.policy_id,
              family: snapshot.policy_family || settings.robot.policy_family,
            })}
            activeRunId={activeRunId}
            videoRecordingActive={videoRecordingActive}
            inspectorOpen={inspectorOpen}
            drawerOpen={drawerOpen}
            pureShowcase={pureShowcase}
            onToggleVoice={() => void handleToggleVoiceButton()}
            onToggleLanguage={() => void handleToggleLanguage()}
            onToggleInspector={handleToggleInspector}
            onToggleDrawer={() => setDrawerOpen((v) => !v)}
            onTogglePureShowcase={() => setPureShowcase((v) => !v)}
            onOpenSettings={() => openSettingsTab('voice_vlm')}
            onOpenCompareModal={() => setCompareModalOpen(true)}
            onOpenRecordingSettings={() => openSettingsTab('recording')}
            onEstopClick={() => void handleEstopClick()}
            backendOffline={connGuard3d.isOffline}
            onDisconnectClick={hardwareConnected ? handleDisconnectToGate : undefined}
          />

          {!pureShowcase && (
            <>
              <FactoryQuickControlDrawer
                open={drawerOpen}
                isEn={settings.language === 'en-US'}
                snapshot={snapshot}
                messages={messages}
                busyAction={busyAction}
                statusNotice={statusNotice}
                hardwareConnected={hardwareConnected}
                autoSortMode={autoSort.mode}
                autoSortCycleCount={autoSort.cycleCount}
                autoSortWatchNote={autoSort.watchNote}
                policies={manifestPolicies}
                activePolicyId={snapshot.policy_id || settings.robot.policy_id}
                switchingPolicyId={switchingPolicyId}
                policySwitchError={policySwitchError}
                onSwitchPolicy={(pid) => void handleSwitchPolicy(pid)}
                onOpenCompareModal={() => setCompareModalOpen(true)}
                onClose={() => setDrawerOpen(false)}
                onSortSku={handleSortSku}
                onAutoSort={handleAutoSort}
                onVlmInspect={handleVlmInspect}
                onPauseHold={handlePauseHold}
                onReturnRest={handleReturnRest}
                onDisconnectToGate={handleDisconnectToGate}
              />

              <FactorySubtitleBar
                subtitleText={subtitleText}
                userTranscript={userTranscript}
                speechState={speechState}
                voiceState={voiceState}
                voiceTransport={voiceTransport}
                voiceMuted={voiceMuted}
                fullDuplex={settings.full_duplex}
                interactionMode={settings.interaction_mode}
                estopLatched={snapshot.estop_latched}
                sending={sendingChat}
                isEn={settings.language === 'en-US'}
                activeToolLabel={activeToolLabel}
                voiceNotice={voiceNotice}
                chatInput={chatInput}
                lipSyncEngine={lipSyncEngine}
                autoSortMode={autoSort.mode}
                autoSortCycleCount={autoSort.cycleCount}
                autoSortDisabled={!hardwareConnected || Boolean(snapshot.collision_hard_locked) || reactLoopHud.collisionHardLocked}
                autoSortWatchNote={autoSort.watchNote}
                onToggleAutoSort={handleAutoSort}
                contextSlot={
                  <ContextMemoryPanel
                    sessionId={SESSION_ID}
                    contextState={contextState}
                    isEn={settings.language === 'en-US'}
                    theme="dark"
                    placement="up"
                    disabled={snapshot.estop_latched}
                    onRefresh={refreshContextState}
                    onCompact={handleCompactContext}
                    onChangeMemoryMode={handleChangeMemoryMode}
                  />
                }
                onChatInputChange={setChatInput}
                onSubmitChat={() => void handleSubmitChat()}
                onCancelChat={handleCancelChat}
                onToggleVoiceOrMute={() => void handleToggleVoiceButton()}
                onPttStart={() => voiceClientRef.current?.pushToTalkStart()}
                onPttEnd={() => voiceClientRef.current?.pushToTalkEnd()}
                onInterrupt={() => voiceClientRef.current?.interrupt()}
              />

              <UserPortraitPanel
                active={gazeCameraEnabled}
                deviceId={selectedUserCamDeviceId || undefined}
                status={gazeStatus}
                facePresent={facePresent}
                onVideoElementChange={setPortraitVideoEl}
                onDisable={() => setGazeCameraEnabled(false)}
              />

              {/* Left-bottom safe-corner simplified System 2 / 1 / 0 ReAct loop & real-time Hz HUD */}
              <SystemLoopMiniHud
                loopState={{
                  ...reactLoopHud,
                  active: reactLoopHud.active || sendingChat || stationAgentBusy || autoSort.mode === 'sorting',
                  estopLatched: snapshot.estop_latched || reactLoopHud.estopLatched,
                  collisionHardLocked: Boolean(snapshot.collision_hard_locked) || reactLoopHud.collisionHardLocked,
                  workerState: snapshot.worker_state,
                  rates: {
                    ...reactLoopHud.rates,
                    s1VlaHz:
                      snapshot.arm_pose.control_hz > 0
                        ? snapshot.arm_pose.control_hz
                        : reactLoopHud.rates.s1VlaHz,
                  },
                }}
                activePolicyLabel={getPolicyShortName({
                  id: snapshot.policy_id || settings.robot.policy_id,
                  family: snapshot.policy_family || settings.robot.policy_family,
                })}
                activeVlmLabel={resolveActiveVlmModel(settings) || 'qwen3-vl:4b-instruct'}
                variant="3d-left-bl"
                isEn={settings.language === 'en-US'}
                safetyLevel={settings.system2?.safety_level ?? reactLoopHud.safetyLevel ?? 'balanced'}
                loopMode={autoSort.mode}
                onChangeSafetyLevel={handleSwitchSafetyLevel}
                switchingSafetyLevel={switchingSafetyLevel}
                onClearCollisionLock={handleClearCollisionLock}
                clearingCollisionLock={clearingCollisionLock}
              />
            </>
          )}

          <EstopFrozenModal
            open={snapshot.estop_latched}
            reason={snapshot.estop_reason}
            busy={busyAction !== null}
            onResume={() => void handleEstopClick()}
            onDisconnect={handleDisconnectToGate}
          />
        </>
      )}

      {/* Categorized Settings Modal (Draft Transaction Semantics) */}
      <FactorySettingsModal
        open={settingsOpen}
        initialTab={settingsInitialTab}
        settings={settings}
        health={health}
        voicesCatalog={voicesCatalog}
        billing={billing}
        telemetry={voiceTelemetry}
        micLevel={micLevel}
        audioInputDevices={audioInputDevices}
        videoInputDevices={videoInputDevices}
        selectedMicDeviceId={selectedMicDeviceId}
        selectedUserCamDeviceId={selectedUserCamDeviceId}
        gazeCameraEnabled={gazeCameraEnabled}
        testingVoice={testingVoice}
        activeRunId={activeRunId}
        videoRecordingActive={videoRecordingActive}
        switchingPolicyId={switchingPolicyId}
        onToggleLiveVideo={handleToggleLiveVideo}
        onHotSwitchPolicy={handleSwitchPolicy}
        onOpenCompareModal={() => setCompareModalOpen(true)}
        onClose={() => setSettingsOpen(false)}
        onSaveSettings={handleSaveSettings}
        onTestVoice={handleTestVoice}
        onSelectMicDevice={(deviceId: string) => {
          setSelectedMicDeviceId(deviceId)
          if (micStreamRef.current) {
            micStreamRef.current.getTracks().forEach((t) => t.stop())
            micStreamRef.current = null
          }
        }}
        onSelectUserCamDevice={setSelectedUserCamDeviceId}
        onToggleGazeCamera={setGazeCameraEnabled}
        onOpenKeyModal={() => setKeyModalOpen(true)}
      />

      {/* In-3D 3-Model Policy Switch & Direct Comparison Modal */}
      <PolicyCompareModal
        open={compareModalOpen}
        policies={manifestPolicies}
        activePolicyId={snapshot.policy_id || settings.robot.policy_id}
        workerState={snapshot.worker_state}
        isRealConnected={hardwareConnected}
        switchingPolicyId={switchingPolicyId}
        switchNotice={policySwitchNotice}
        switchError={policySwitchError}
        uiLang={settings.language === 'en-US' ? 'en' : 'zh'}
        onSwitchPolicy={(pid) => void handleSwitchPolicy(pid)}
        onClose={() => setCompareModalOpen(false)}
      />

      {/* Discreet low-key switch -> Naive Mode (shared backend kernel & station-01 session, zero torque drop) */}
      {!boot.gateS1 && !boot.qaHideHud && !pureShowcase && (
        <button
          type="button"
          className="maintenance-corner-btn"
          onClick={handleSwitchNaiveMode}
          title="切换至朴素模式 Naive Mode（零 3D 工程台、Harness 架构、三模型对比与追踪记录，共享 station-01 会话）"
          aria-label="切换至朴素模式 Naive Mode"
        >
          🧰 朴素模式
        </button>
      )}

      {/* Shared Phase 1 API Key Manager Modal (.api.key/ + os.environ) */}
      {connGuard3d.showDisconnectModal && (
        <div className="eng-modal-backdrop eng-disconnect-backdrop" role="presentation">
          <div className="eng-modal eng-disconnect-modal" role="alertdialog" aria-modal="true" aria-label="连接已断开">
            <div className="eng-modal-hd">
              <div className="eng-node-modal-title-wrap">
                <span className="eng-disconnect-badge">🔌 后端服务连接已断开</span>
                <h3>与 Alice Sorting Factory 后端连接已中断</h3>
              </div>
            </div>
            <div className="eng-modal-body eng-disconnect-body">
              <p className="eng-disconnect-reason">
                <strong>断连详情：</strong>
                {passiveDisconnect3d.reason}
              </p>
              <div className="eng-disconnect-meta">
                <span>
                  断连时间：<code>{passiveDisconnect3d.sinceTs}</code>
                </span>
                <span>后台自动重连探测中（第 {Math.max(1, passiveDisconnect3d.retryCount)} 次）</span>
              </div>
              <div className="eng-disconnect-actions">
                <button
                  type="button"
                  className="eng-btn primary"
                  onClick={() => {
                    void refreshSystemState()
                  }}
                >
                  🔄 立即重试连接
                </button>
                <button
                  type="button"
                  className="eng-btn"
                  onClick={() => {
                    setPassiveDisconnect3d(INITIAL_PASSIVE_DISCONNECT)
                    setSnapshot((prev) => applyDisconnectToGateSnapshot(prev))
                    setGateOpen(false)
                    setSeatState('gate')
                    setCameraMode('gate_entry')
                  }}
                >
                  🚪 返回入场门禁
                </button>
                <button
                  type="button"
                  className="eng-btn"
                  onClick={() => setPassiveDisconnect3d((prev) => ({ ...prev, dismissed: true }))}
                >
                  暂闭弹窗
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      <ApiKeyManagerModal
        open={keyModalOpen}
        onClose={() => setKeyModalOpen(false)}
        onKeysChanged={() => void refreshSystemState()}
      />
    </div>
  )
}
