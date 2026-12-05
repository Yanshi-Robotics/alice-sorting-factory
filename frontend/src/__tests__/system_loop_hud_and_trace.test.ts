import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { createElement } from 'react'
import { SystemLoopMiniHud, type ReactLoopHudState } from '../components/SystemLoopMiniHud'
import { StepThoughtDetails, type HarnessStepRecord } from '../console/InteractionTraceView'
import { AI_VLM_MODEL_PRESETS } from '../console/EngineeringConsole'
import { INITIAL_PASSIVE_DISCONNECT, computeConnectionGuardState } from '../console/estopGateState'
import { VLM_PROVIDER_CATALOG } from '../core/pipelineSummary'
import { LipSyncEngine } from '../core/audio/LipSyncEngine'
import { autoSortSessionIdFor, isPhysicalRobotTool } from '../hooks/useAutoSortLoop'
import { FactoryQuickControlDrawer } from '../ui/stage/FactoryQuickControlDrawer'
import { FactorySubtitleBar } from '../ui/stage/FactorySubtitleBar'
import type { StationSnapshot } from '../types/factory'

describe('Phase P5 SystemLoopMiniHud & StepThoughtDetails', () => {
  const activeState: ReactLoopHudState = {
    active: true,
    stage: 'supervise',
    roundIdx: 2,
    provider: 'ollama',
    model: 'qwen3-vl:4b',
    worldVersion: 14,
    workspaceZone: 'ZONE_BIN_2',
    handPresent: false,
    collisionHardLocked: false,
    estopLatched: false,
    workerState: 'running_sort',
    rates: {
      s2VlmHz: 0.94,
      s2SentinelHz: 5.0,
      s1VlaHz: 30.0,
      s0EstopMs: 1.0,
    },
  }

  it('renders simplified System 2 / 1 / 0 rates and active ReAct stage in Naive & 3D variants', () => {
    const htmlNaive = renderToStaticMarkup(
      createElement(SystemLoopMiniHud, {
        loopState: activeState,
        activePolicyLabel: 'SmolVLA V2',
        activeVlmLabel: 'qwen3-vl:4b',
        variant: 'naive-left-br',
      }),
    )
    expect(htmlNaive).toContain('variant-naive-left-br')
    expect(htmlNaive).toContain('qwen3-vl:4b')
    expect(htmlNaive).toContain('0.94 Hz')
    expect(htmlNaive).toContain('30.0 Hz')
    expect(htmlNaive).toContain('R2')
    expect(htmlNaive).toContain('v14')
    expect(htmlNaive).toContain('2号中仓')

    const html3d = renderToStaticMarkup(
      createElement(SystemLoopMiniHud, {
        loopState: { ...activeState, collisionHardLocked: true },
        activePolicyLabel: 'SmolVLA V2',
        activeVlmLabel: 'qwen3-vl:4b',
        variant: '3d-left-bl',
      }),
    )
    expect(html3d).toContain('variant-3d-left-bl')
    expect(html3d).toContain('is-critical')
    expect(html3d).toContain('碰撞卡阻原地锁止')
  })

  it('renders VLM supervision observation thumbnail, Hz badge, world_version, and release_mode in chat chain', () => {
    const step: HarnessStepRecord = {
      step: 3,
      stage: 'vlm_observe',
      label: '视觉监督 #1 · qwen3-vl:4b (0.94 Hz)',
      status: 'warning',
      latency_ms: 820,
      detail: '[anomaly/WRONG_SKU_GRASPED] 夹爪抓错为果仁酥',
      visual_analysis: {
        tick_id: 'tk-1',
        observation_kind: 'supervision_tick',
        provider: 'ollama',
        model: 'qwen3-vl:4b',
        measured_rolling_hz: 0.94,
        world_version: 14,
        gripper_loaded: true,
        gripped_sku: 'guoren',
        anomaly_class: 'WRONG_SKU_GRASPED',
        camera_views: ['TOP', 'WRIST'],
        frame_urls: { top: '/api/runs/r1/top.jpg', wrist: '/api/runs/r1/wrist.jpg' },
        notes: '目标为 nangua 但夹爪抓住了棕色 guoren',
      },
      telemetry: {
        recommended_release_mode: 'carry_to_mat_and_release',
        human_help_required: false,
      },
    }
    const html = renderToStaticMarkup(createElement(StepThoughtDetails, { step, isEn: false }))
    expect(html).toContain('0.94 Hz')
    expect(html).toContain('v14')
    expect(html).toContain('WRONG_SKU_GRASPED')
    expect(html).toContain('/api/runs/r1/top.jpg')
    expect(html).toContain('/api/runs/r1/wrist.jpg')
    expect(html).toContain('release=carry_to_mat_and_release')
  })

  it('never fakes 5.0 Hz when sentinel rate is 0 and renders operator unlock button on collision lock (B07/B08)', () => {
    const htmlDisconnected = renderToStaticMarkup(
      createElement(SystemLoopMiniHud, {
        loopState: {
          ...activeState,
          active: false,
          stage: 'idle',
          workerState: 'disconnected',
          rates: { s2VlmHz: 0, s2SentinelHz: 0, s1VlaHz: 0, s0EstopMs: 1.0 },
        },
        activePolicyLabel: 'SmolVLA V2',
        activeVlmLabel: 'alice-sys2-qwen3vl-4b-instruct:v1',
        variant: 'naive-left-br',
      }),
    )
    expect(htmlDisconnected).not.toContain('5.0 Hz')
    expect(htmlDisconnected).not.toContain('2A')
    expect(htmlDisconnected).toContain('S2 哨兵')
    expect(htmlDisconnected).toContain('已停')

    const htmlZeroConnected = renderToStaticMarkup(
      createElement(SystemLoopMiniHud, {
        loopState: {
          ...activeState,
          workerState: 'ready_holding',
          collisionHardLocked: true,
          rates: { s2VlmHz: 0, s2SentinelHz: 0, s1VlaHz: 0, s0EstopMs: 1.0 },
        },
        activePolicyLabel: 'SmolVLA V2',
        activeVlmLabel: 'alice-sys2-qwen3vl-4b-instruct:v1',
        variant: '3d-left-bl',
        onClearCollisionLock: () => undefined,
      }),
    )
    expect(htmlZeroConnected).not.toContain('5.0 Hz')
    expect(htmlZeroConnected).not.toContain('2A')
    expect(htmlZeroConnected).toContain('0 Hz')
    expect(htmlZeroConnected).toContain('解除碰撞锁')
  })

  it('keeps System-2 presets strictly orthogonal to voice_tier and configures Ollama v2 defaults (B03/B21)', () => {
    expect(AI_VLM_MODEL_PRESETS.length).toBeGreaterThanOrEqual(8)
    for (const preset of AI_VLM_MODEL_PRESETS) {
      expect(preset.patch).not.toHaveProperty('voice_tier')
      expect(preset.patch.ai_provider).toBe(preset.provider)
    }
    const fineTuned = AI_VLM_MODEL_PRESETS.find((p) => p.id === 'ollama:alice-sys2-qwen3vl-4b-instruct:v1')
    expect(fineTuned).toBeDefined()
    expect(fineTuned?.patch.ollama).toMatchObject({
      chat_model: 'alice-sys2-qwen3vl-4b-instruct:v1',
      vlm_model: 'alice-sys2-qwen3vl-4b-instruct:v1',
      num_gpu: 'auto',
      keep_alive: '30m',
      temperature: 0.0,
    })
    expect(fineTuned?.patch.vlm).toMatchObject({
      backend: 'ollama',
      max_image_dim: 448,
      detail: 'low',
    })
    expect(fineTuned?.patch.system2).toMatchObject({
      profile: 'local_first_hybrid',
      fast_provider: 'ollama',
      fast_model: 'alice-sys2-qwen3vl-4b-instruct:v1',
    })

    const ollamaCatalog = VLM_PROVIDER_CATALOG.find((v) => v.id === 'ollama')
    expect(ollamaCatalog?.models[0]?.id).toBe('alice-sys2-qwen3vl-4b-instruct:v1')
    expect(ollamaCatalog?.models.every((m) => m.id.includes('-instruct'))).toBe(true)
  })

  it('renders frosted-glass naive-main-tl variant with safety level chip and amber failover bar (v2.1 P0/P1/P2)', () => {
    const htmlMainTl = renderToStaticMarkup(
      createElement(SystemLoopMiniHud, {
        loopState: {
          ...activeState,
          safetyLevel: 'strict',
          degraded: true,
          degradationReason: 'vram_insufficient_fallback_openai',
        },
        activePolicyLabel: 'SmolVLA V2',
        activeVlmLabel: 'alice-sys2-qwen3vl-4b-instruct:v1',
        variant: 'naive-main-tl',
        safetyLevel: 'strict',
      }),
    )
    expect(htmlMainTl).toContain('variant-naive-main-tl')
    expect(htmlMainTl).toContain('sys-loop-safety-chip lvl-strict')
    expect(htmlMainTl).toContain('严格')
    expect(htmlMainTl).toContain('sys-loop-degrade-bar')
    expect(htmlMainTl).toContain('已自动降级')

    const htmlRelaxedEn = renderToStaticMarkup(
      createElement(SystemLoopMiniHud, {
        loopState: { ...activeState, degraded: false },
        activePolicyLabel: 'SmolVLA V2',
        activeVlmLabel: 'alice-sys2-qwen3vl-4b-instruct:v1',
        variant: 'naive-main-tl',
        safetyLevel: 'relaxed',
        isEn: true,
      }),
    )
    expect(htmlRelaxedEn).toContain('lvl-relaxed')
    expect(htmlRelaxedEn).toContain('Relaxed')
    expect(htmlRelaxedEn).not.toContain('sys-loop-degrade-bar')
  })

  it('renders single-line VLM title + nested sub-box, 4-row HUD clockwise loop beam, idle feeding, and disconnect guard (v2.1.1)', () => {
    // 1. Single-line VLM title + nested sub-box in StepThoughtDetails
    const step: HarnessStepRecord = {
      step: 1,
      stage: 'vlm_observe',
      label: '双摄扫描',
      status: 'ok',
      latency_ms: 846,
      detail: '绿垫无零食',
      visual_analysis: {
        observation_kind: 'inspect',
        provider: 'ollama_native',
        model: 'alice-sys2-qwen3vl-4b-instruct:v1',
        measured_rolling_hz: 1.18,
        confidence: 0.96,
        world_version: 2,
        camera_views: ['TOP', 'WRIST'],
        notes: '绿垫无零食',
      },
    }
    const visualHtml = renderToStaticMarkup(createElement(StepThoughtDetails, { step, isEn: false }))
    expect(visualHtml).toContain('eng-step-visual-title')
    expect(visualHtml).toContain('👁 视觉画面分析 · TOP+WRIST · 96%')
    expect(visualHtml).toContain('eng-step-visual-body')
    expect(visualHtml).toContain('eng-step-model-pill')

    // 2. 4-row precise HUD + idle feeding calm state + clockwise rotating beam in loopMode
    const hudFeedingLoop = renderToStaticMarkup(
      createElement(SystemLoopMiniHud, {
        loopState: {
          ...activeState,
          workerState: 'ready_holding',
          handPresent: true,
        },
        activePolicyLabel: 'SmolVLA V2',
        activeVlmLabel: 'alice-sys2-qwen3vl-4b-instruct:v1',
        variant: 'naive-main-tl',
        safetyLevel: 'relaxed',
        loopMode: 'watching',
      }),
    )
    expect(hudFeedingLoop).toContain('S2 大脑')
    expect(hudFeedingLoop).toContain('S2 哨兵')
    expect(hudFeedingLoop).toContain('S1 动作')
    expect(hudFeedingLoop).toContain('S0 护栏')
    expect(hudFeedingLoop).toContain('is-loop-mode')
    expect(hudFeedingLoop).toContain('loop-watching')
    expect(hudFeedingLoop).toContain('🔄 值守')
    expect(hudFeedingLoop).toContain('is-feeding')
    expect(hudFeedingLoop).toContain('放料中')
    expect(hudFeedingLoop).not.toContain('is-warn')
    expect(hudFeedingLoop).not.toContain('is-critical')

    // 3. Passive disconnect guard clears "truly online" and shows disconnect modal
    const guardOnline = computeConnectionGuardState({
      wsConnected: true,
      workerState: 'ready_holding',
      passiveDisconnect: INITIAL_PASSIVE_DISCONNECT,
    })
    expect(guardOnline).toEqual({ isOffline: false, showDisconnectModal: false, isTrulyOnline: true })

    const guardDropped = computeConnectionGuardState({
      wsConnected: false,
      workerState: 'ready_holding',
      passiveDisconnect: {
        active: true,
        dismissed: false,
        kind: 'backend_ws',
        reason: 'backend stopped',
        sinceTs: '17:24:00',
        retryCount: 2,
      },
    })
    expect(guardDropped).toEqual({ isOffline: true, showDisconnectModal: true, isTrulyOnline: false })

    const guardDismissed = computeConnectionGuardState({
      wsConnected: false,
      workerState: 'ready_holding',
      passiveDisconnect: {
        active: true,
        dismissed: true,
        kind: 'backend_ws',
        reason: 'backend stopped',
        sinceTs: '17:24:00',
        retryCount: 3,
      },
    })
    expect(guardDismissed).toEqual({ isOffline: true, showDisconnectModal: false, isTrulyOnline: false })
  })

  it('keeps 3D Factory Mode zero-clutter with inline HUD safety switcher, compact Auto-Sort pill, and dual-lane helpers', () => {
    // 1. Dual-lane session ID & physical tool classification
    expect(autoSortSessionIdFor('station-01')).toBe('station-01:autosort')
    expect(autoSortSessionIdFor('station-01:autosort')).toBe('station-01:autosort')
    expect(isPhysicalRobotTool('dispatch_station_task')).toBe(true)
    expect(isPhysicalRobotTool('cancel_station_task')).toBe(true)
    expect(isPhysicalRobotTool('execute_vla_pick_and_place')).toBe(true)
    expect(isPhysicalRobotTool('return_arm_to_rest')).toBe(true)
    expect(isPhysicalRobotTool('pause_arm_hold')).toBe(true)
    expect(isPhysicalRobotTool('trigger_estop')).toBe(true)
    expect(isPhysicalRobotTool('set_avatar_expression')).toBe(false)
    expect(isPhysicalRobotTool('query_run_logs')).toBe(false)
    expect(isPhysicalRobotTool('get_station_status')).toBe(false)

    // 2. 3D SystemLoopMiniHud activates rotating beam in loopMode & turns existing shield chip into interactive menu button
    const html3dInteractive = renderToStaticMarkup(
      createElement(SystemLoopMiniHud, {
        loopState: { ...activeState, workerState: 'ready_holding' },
        activePolicyLabel: 'SmolVLA V2',
        activeVlmLabel: 'alice-sys2-qwen3vl-4b-instruct:v1',
        variant: '3d-left-bl',
        safetyLevel: 'balanced',
        loopMode: 'watching',
        onChangeSafetyLevel: () => undefined,
      }),
    )
    expect(html3dInteractive).toContain('variant-3d-left-bl')
    expect(html3dInteractive).toContain('is-loop-mode loop-watching')
    expect(html3dInteractive).toContain('sys-loop-safety-chip is-interactive lvl-balanced')
    expect(html3dInteractive).toContain('aria-haspopup="menu"')

    // 3. FactorySubtitleBar renders ONLY 1 compact Auto-Sort pill in header (zero extra rows or Rest button)
    const lipSync = new LipSyncEngine()
    const baseSubProps = {
      subtitleText: '你好，我在值守中。',
      userTranscript: '',
      speechState: 'idle' as const,
      voiceState: 'connected' as const,
      voiceTransport: 'openai_webrtc' as const,
      voiceMuted: false,
      fullDuplex: true,
      interactionMode: 'voice' as const,
      estopLatched: false,
      sending: false,
      chatInput: '',
      lipSyncEngine: lipSync,
      onToggleAutoSort: () => undefined,
      onChatInputChange: () => undefined,
      onSubmitChat: () => undefined,
      onToggleVoiceOrMute: () => undefined,
      onInterrupt: () => undefined,
    }
    const subOff = renderToStaticMarkup(createElement(FactorySubtitleBar, { ...baseSubProps, autoSortMode: 'off' }))
    expect(subOff).toContain('autosort-header-pill mode-off')
    expect(subOff).toContain('🔄 循环分拣')
    expect(subOff).not.toContain('回 Rest')

    const subSorting = renderToStaticMarkup(
      createElement(FactorySubtitleBar, { ...baseSubProps, autoSortMode: 'sorting', autoSortCycleCount: 2 }),
    )
    expect(subSorting).toContain('autosort-header-pill mode-sorting')
    expect(subSorting).toContain('⏹ 分拣中 #2')

    const subWatching = renderToStaticMarkup(
      createElement(FactorySubtitleBar, { ...baseSubProps, autoSortMode: 'watching', autoSortCycleCount: 2 }),
    )
    expect(subWatching).toContain('autosort-header-pill mode-watching')
    expect(subWatching).toContain('⏹ 值守中')

    // 4. FactoryQuickControlDrawer upgrades existing Auto-Sort button in-place & reflects English mode
    const mockSnap: StationSnapshot = {
      backend: 'lerobot-rollout',
      policy_id: 'smolvla-sort-en3-96ep-v2',
      policy_family: 'smolvla',
      worker_state: 'ready_holding',
      worker_error: null,
      estop_latched: false,
      estop_reason: null,
      avatar_mood: 'idle',
      arm_pose: {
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
        joints_deg: {},
        control_hz: 0,
      },
      inventory: {
        guoren: 0,
        nangua: 0,
        mahua: 0,
        bin_left: 0,
        bin_middle: 0,
        bin_right: 0,
        unknown_objects: [],
        source: 'vlm',
        verification_state: 'verified',
        confidence: 1,
        notes: '',
        observed_at_iso: '',
      },
      queue: [],
    }
    const drawerHtml = renderToStaticMarkup(
      createElement(FactoryQuickControlDrawer, {
        open: true,
        isEn: true,
        snapshot: mockSnap,
        messages: [],
        busyAction: null,
        statusNotice: null,
        hardwareConnected: true,
        autoSortMode: 'watching',
        autoSortCycleCount: 3,
        autoSortWatchNote: 'Watching mat · clear',
        policies: [],
        activePolicyId: 'smolvla-sort-en3-96ep-v2',
        switchingPolicyId: null,
        policySwitchError: null,
        onSwitchPolicy: () => undefined,
        onOpenCompareModal: () => undefined,
        onClose: () => undefined,
        onSortSku: () => undefined,
        onAutoSort: () => undefined,
        onVlmInspect: () => undefined,
        onPauseHold: () => undefined,
        onReturnRest: () => undefined,
        onDisconnectToGate: () => undefined,
      }),
    )
    expect(drawerHtml).toContain('autosort-active mode-watching')
    expect(drawerHtml).toContain('Stop Auto-Sort Watch')
    expect(drawerHtml).toContain('Watching mat · clear')
  })
})
