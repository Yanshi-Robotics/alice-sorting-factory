import { describe, expect, it } from 'vitest'
import {
  WS_CAMERA_CLOSE_HARDWARE_DISCONNECTED,
  applyDisconnectToGateSnapshot,
  applyEstopLatchSnapshot,
  applyEstopResumeSnapshot,
  isChatPanelFrozen,
  isRealWorkerConnected,
  shouldAutoEnterOnGatePass,
  shouldReconnectCameraWs,
  shouldShowStartupGate,
  shouldTriggerEscEstop,
} from '../console/estopGateState'
import { FACTORY_CAMERA_PRESETS, computeAdaptivePullback } from '../stage/sceneConfig'
import { resolveActivePipeline } from '../core/pipelineSummary'
import { canTriggerIdleBanter, PROACTIVE_SILENCE_GATE_MS } from '../core/voice/ProactiveHostEngine'
import {
  detectClientVoiceHallucination,
  tagHydrationMessageIfExpired,
} from '../core/voice/VoiceSessionClient'
import {
  computeJointBounds,
  getPolicyColor,
  getPolicyGateBadge,
  sliceTrajectoryForHorizon,
} from '../console/PolicyCompareView'
import { generateSessionId } from '../console/sessionStore'
import { SKU_META, type AppRuntimeSettings, type StationSnapshot } from '../types/factory'

function makeConnectedSnapshot(): StationSnapshot {
  return {
    backend: 'lerobot-rollout',
    policy_id: 'smolvla-sort-en3-96ep-v2',
    policy_family: 'smolvla',
    worker_state: 'ready_holding',
    worker_error: null,
    warmup_stage: null,
    estop_latched: false,
    estop_reason: null,
    avatar_mood: 'idle',
    arm_pose: {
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
      in_rest_envelope: true,
      max_rest_delta_deg: 0,
      joints_deg: {},
      control_hz: 30,
    },
    inventory: {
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
    },
    queue: [],
  }
}

describe('alice-sorting-factory stage & SKU contracts', () => {
  it('maps all 3 physical SKUs to exact canonical English instructions and bins', () => {
    expect(SKU_META.guoren.bin).toBe('left')
    expect(SKU_META.guoren.instructionEn).toBe('Put the brown macadamia snack into the left box.')
    expect(SKU_META.nangua.bin).toBe('middle')
    expect(SKU_META.nangua.instructionEn).toBe('Put the pumpkin seed crisp into the middle box.')
    expect(SKU_META.mahua.bin).toBe('right')
    expect(SKU_META.mahua.instructionEn).toBe('Put the yellow twist snack into the right box.')
  })

  it('defines all required Gate S1 & S67 camera presets with zero-crop adaptive pullback', () => {
    expect(FACTORY_CAMERA_PRESETS.gate_s1.fov).toBeLessThanOrEqual(48)
    expect(FACTORY_CAMERA_PRESETS.airlock_entrance.position[0]).toBeGreaterThan(0.5)
    expect(FACTORY_CAMERA_PRESETS.steep_lookdown.position[1]).toBeGreaterThan(2.0)
    expect(computeAdaptivePullback(16 / 9)).toBe(0)
    expect(computeAdaptivePullback(4 / 3)).toBeGreaterThan(0.18)
  })
})

describe('E-Stop frozen dialog & disconnect-to-gate state transitions', () => {
  it('freezes right-side chat on E-Stop while keeping cockpit cameras visible, then supports Resume or Disconnect to Gate', () => {
    const ready = makeConnectedSnapshot()
    expect(isRealWorkerConnected(ready.worker_state)).toBe(true)
    expect(shouldShowStartupGate('cockpit', 'pass', ready.worker_state)).toBe(false)
    expect(isChatPanelFrozen(ready)).toBe(false)

    // 1. E-Stop latches -> dialog freezes, cockpit stays visible with Resume / Disconnect buttons
    const estopped = applyEstopLatchSnapshot(ready, 'chatbot_estop_button')
    expect(estopped.estop_latched).toBe(true)
    expect(estopped.worker_state).toBe('estop_latched')
    expect(estopped.arm_pose.layer).toBe('estop_lock')
    expect(estopped.arm_pose.estop_held).toBe(true)
    expect(isChatPanelFrozen(estopped)).toBe(true)
    expect(shouldShowStartupGate('cockpit', 'pass', estopped.worker_state)).toBe(false)

    // 2a. Option 1: Resume -> unfreezes dialog and restores ready_holding
    const resumed = applyEstopResumeSnapshot(estopped)
    expect(resumed.estop_latched).toBe(false)
    expect(resumed.worker_state).toBe('ready_holding')
    expect(resumed.arm_pose.estop_held).toBe(false)
    expect(isChatPanelFrozen(resumed)).toBe(false)
    expect(shouldShowStartupGate('cockpit', 'pass', resumed.worker_state)).toBe(false)

    // 2b. Option 2: Disconnect (Ctrl+C equivalent) -> clears E-Stop, disconnects, returns immediately to Startup Gate
    const disconnected = applyDisconnectToGateSnapshot(estopped)
    expect(disconnected.worker_state).toBe('disconnected')
    expect(disconnected.estop_latched).toBe(false)
    expect(disconnected.estop_reason).toBeNull()
    expect(disconnected.arm_pose.estop_held).toBe(false)
    expect(disconnected.arm_pose.control_hz).toBe(0)
    expect(isRealWorkerConnected(disconnected.worker_state)).toBe(false)
    expect(isChatPanelFrozen(disconnected)).toBe(false)
    expect(shouldShowStartupGate('cockpit', 'pass', disconnected.worker_state)).toBe(true)

    // After explicit disconnect, auto_enter_on_pass MUST NOT re-connect automatically
    expect(
      shouldAutoEnterOnGatePass({ autoEnterConfig: true, alreadyAutoEntered: true, skipAutoEnter: false }),
    ).toBe(false)
    expect(
      shouldAutoEnterOnGatePass({ autoEnterConfig: true, alreadyAutoEntered: false, skipAutoEnter: true }),
    ).toBe(false)
    expect(
      shouldAutoEnterOnGatePass({ autoEnterConfig: true, alreadyAutoEntered: false, skipAutoEnter: false }),
    ).toBe(true)

    // Startup Gate MUST NEVER cover an already-connected or E-Stopped cockpit even if config check is re-running or fails
    expect(shouldShowStartupGate('cockpit', 'checking', 'estop_latched')).toBe(false)
    expect(shouldShowStartupGate('cockpit', 'shall_not_pass', 'estop_latched')).toBe(false)
    expect(shouldShowStartupGate('cockpit', 'checking', 'ready_holding')).toBe(false)
    expect(shouldShowStartupGate('cockpit', 'shall_not_pass', 'disconnected')).toBe(true)
    expect(shouldShowStartupGate('cockpit', 'pass', 'warming_up')).toBe(true)
    expect(shouldShowStartupGate('cockpit', 'pass', 'fault')).toBe(true)

    // Esc shortcut MUST fire E-Stop ONLY when connected and not yet latched (no duplicate spam / no disconnected latch)
    expect(
      shouldTriggerEscEstop({
        keyModalOpen: false,
        actionsMenuOpen: false,
        preflightOpen: false,
        hasOpenDialog: false,
        workerState: 'running_sort',
        estopLatched: false,
      }),
    ).toBe(true)
    expect(
      shouldTriggerEscEstop({
        keyModalOpen: false,
        actionsMenuOpen: false,
        preflightOpen: false,
        hasOpenDialog: false,
        workerState: 'estop_latched',
        estopLatched: true,
      }),
    ).toBe(false)
    expect(
      shouldTriggerEscEstop({
        keyModalOpen: false,
        actionsMenuOpen: false,
        preflightOpen: false,
        hasOpenDialog: false,
        workerState: 'disconnected',
        estopLatched: false,
      }),
    ).toBe(false)

    // Camera WS MUST NEVER auto-reconnect after server closes with 4000 (hardware_disconnected) or while disconnected
    expect(
      shouldReconnectCameraWs({
        effectClosed: false,
        closeCode: WS_CAMERA_CLOSE_HARDWARE_DISCONNECTED,
        workerState: 'ready_holding',
      }),
    ).toBe(false)
    expect(
      shouldReconnectCameraWs({
        effectClosed: false,
        closeCode: 1006,
        workerState: 'disconnected',
      }),
    ).toBe(false)
    expect(
      shouldReconnectCameraWs({
        effectClosed: false,
        closeCode: 1006,
        workerState: 'fault',
      }),
    ).toBe(false)
    expect(
      shouldReconnectCameraWs({
        effectClosed: true,
        closeCode: 1006,
        workerState: 'ready_holding',
      }),
    ).toBe(false)
    expect(
      shouldReconnectCameraWs({
        effectClosed: false,
        closeCode: 1006,
        workerState: 'ready_holding',
      }),
    ).toBe(true)
  })
})

describe('Proactive idle banter strict 5s silence gate (D2) & Voice Hallucination Guard', () => {
  it('blocks idle banter during conversation, VLM ReAct, robot motion, or < 5s silence, and allows >= 5s silence', () => {
    const base = {
      active: true,
      mode: 'gentle' as const,
      seatState: 'workshop' as const,
      busy: false,
      estopLatched: false,
      conversationActive: false,
      stationAgentBusy: false,
      robotMoving: false,
      nowMs: 100_000,
      lastActivityEndMs: 100_000 - PROACTIVE_SILENCE_GATE_MS,
    }
    expect(PROACTIVE_SILENCE_GATE_MS).toBe(5_000)
    expect(canTriggerIdleBanter(base)).toBe(true)
    expect(canTriggerIdleBanter({ ...base, lastActivityEndMs: 100_000 - 4_999 })).toBe(false)
    expect(canTriggerIdleBanter({ ...base, conversationActive: true })).toBe(false)
    expect(canTriggerIdleBanter({ ...base, stationAgentBusy: true })).toBe(false)
    expect(canTriggerIdleBanter({ ...base, robotMoving: true })).toBe(false)
    expect(canTriggerIdleBanter({ ...base, estopLatched: true })).toBe(false)
    expect(canTriggerIdleBanter({ ...base, mode: 'off' })).toBe(false)
  })

  it('detects voice front-end vision/sort hallucination claims and tags expired hydrated history', () => {
    expect(
      detectClientVoiceHallucination('我看到绿垫上有一包夏威夷果仁酥和两包小麻花，现在准备分拣到左仓。'),
    ).not.toBeNull()
    expect(detectClientVoiceHallucination('好的，已交给后台视觉和分拣系统扫描工作台，请稍等。')).toBeNull()
    expect(detectClientVoiceHallucination('你好！欢迎来到 01 号赛博分拣工厂！')).toBeNull()

    expect(tagHydrationMessageIfExpired('assistant', '绿垫上还有两包南瓜仁酥')).toMatch(
      /^\[HISTORICAL_EXPIRED_CONTEXT/,
    )
    expect(tagHydrationMessageIfExpired('assistant', '今天状态真不错')).toBe('今天状态真不错')
  })

  it('exposes unified VLM ReAct orchestrator & thin voice front-end honestly in top pipeline pill', () => {
    const s = {
      interaction_mode: 'voice',
      voice_tier: 'cloud_realtime',
      realtime_model: 'gpt-realtime',
      realtime_voice: 'marin',
      openai_chat_model: 'gpt-6.2-sol',
      gemini_live_model: 'gemini-3.8-live',
      gemini_voice: 'Kore',
      gemini_chat_model: 'gemini-3.8-flash',
      hybrid_llm_model: 'deepseek-v4-pro',
      local_tts_engine: 'kokoro_v1_1',
      kokoro_speaker_id: 57,
      ollama: { chat_model: 'qwen3:4b', vlm_model: 'qwen3-vl:8b' },
      vlm: { backend: 'openai', openai_model: 'gpt-6.2-astra', detail: 'high', max_image_dim: 768 },
      robot: { policy_family: 'smolvla', policy_id: 'smolvla-sort-en3-96ep-v2' },
    } as unknown as AppRuntimeSettings
    const p = resolveActivePipeline(s, null)
    expect(p.brainLabel).toContain('VLM ReAct')
    expect(p.brainLabel).toContain('gpt-6.2-astra')
    expect(p.topPillLabel).toContain('VLM编排/视觉 gpt-6.2-astra')
  })
})

describe('V2 3-Model Debug Direct Comparison tab & pure chart helpers', () => {
  it('allows opening the compare tab without hardware connection (zero Startup Gate block)', () => {
    expect(shouldShowStartupGate('compare', 'shall_not_pass', 'disconnected')).toBe(false)
    expect(shouldShowStartupGate('compare', 'checking', 'disconnected')).toBe(false)
    expect(shouldShowStartupGate('compare', 'pass', 'ready_holding')).toBe(false)
  })

  it('derives honest V2 gate badges, slices 15/40 horizons, and computes non-degenerate joint bounds', () => {
    const passBadge = getPolicyGateBadge(
      {
        offline_v2_metrics: {
          h15_arm5_mae_deg: 4.067,
          t0_overall_mae_deg: 2.592,
          pan_spread_deg: 17.002,
          do_nothing_gate_passed: true,
          language_gate_passed: true,
          all_gates_passed: true,
        },
      },
      true,
    )
    expect(passBadge.tone).toBe('pass')
    expect(passBadge.text).toBe('Offline: ALL PASS')
    expect(passBadge.title).toContain('192-frame')

    const langFailBadge = getPolicyGateBadge(
      {
        offline_v2_metrics: {
          h15_arm5_mae_deg: 3.705,
          t0_overall_mae_deg: 2.309,
          pan_spread_deg: 2.156,
          do_nothing_gate_passed: true,
          language_gate_passed: false,
          all_gates_passed: false,
        },
      },
      true,
    )
    expect(langFailBadge.tone).toBe('warn')
    expect(langFailBadge.text).toBe('Offline: Lang Fail')
    expect(langFailBadge.title).toContain('non-blocking')

    const dnFailBadge = getPolicyGateBadge(
      {
        offline_v2_metrics: {
          h15_arm5_mae_deg: 5.561,
          t0_overall_mae_deg: 4.379,
          pan_spread_deg: 11.926,
          do_nothing_gate_passed: false,
          language_gate_passed: true,
          all_gates_passed: false,
        },
      },
      true,
    )
    expect(dnFailBadge.tone).toBe('warn')
    expect(dnFailBadge.text).toBe('Offline: DN Fail')
    expect(dnFailBadge.title).toContain('non-blocking')

    const zhLangFail = getPolicyGateBadge(
      {
        offline_v2_metrics: {
          h15_arm5_mae_deg: 3.705,
          t0_overall_mae_deg: 2.309,
          pan_spread_deg: 2.156,
          do_nothing_gate_passed: true,
          language_gate_passed: false,
          all_gates_passed: false,
        },
      },
      false,
    )
    expect(zhLangFail.text).toBe('离线: 语言未过')
    expect(zhLangFail.title).toContain('非启动报错')

    const traj40 = Array.from({ length: 40 }, (_, i) => [i, 0, 0, 0, 0, 1])
    const traj15 = traj40.slice(0, 15)
    expect(sliceTrajectoryForHorizon({ h15_traj: traj15, h40_traj: traj40 }, 15)).toHaveLength(15)
    expect(sliceTrajectoryForHorizon({ h15_traj: traj15, h40_traj: traj40 }, 40)).toHaveLength(40)

    const b = computeJointBounds([[0, 5, 10]], -2)
    expect(b.min).toBeLessThan(-2)
    expect(b.max).toBeGreaterThan(10)
    expect(getPolicyColor('smolvla')).not.toBe(getPolicyColor('pi05'))
    expect(getPolicyColor('pi05')).not.toBe(getPolicyColor('groot'))

    const s1 = generateSessionId(new Date('2026-12-04T21:40:12+08:00'))
    const s2 = generateSessionId(new Date('2026-12-04T21:40:13+08:00'))
    expect(s1).toMatch(/^sess-\d{8}-\d{6}-[0-9a-f]{4}$/)
    expect(s1).not.toBe(s2)
  })
})

