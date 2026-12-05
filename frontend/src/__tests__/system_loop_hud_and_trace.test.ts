import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { createElement } from 'react'
import { SystemLoopMiniHud, type ReactLoopHudState } from '../components/SystemLoopMiniHud'
import { StepThoughtDetails, type HarnessStepRecord } from '../console/InteractionTraceView'
import { AI_VLM_MODEL_PRESETS } from '../console/EngineeringConsole'
import { INITIAL_PASSIVE_DISCONNECT, computeConnectionGuardState } from '../console/estopGateState'
import { VLM_PROVIDER_CATALOG } from '../core/pipelineSummary'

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
})
