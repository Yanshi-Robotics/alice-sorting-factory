import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { createElement } from 'react'
import { SystemLoopMiniHud, type ReactLoopHudState } from '../components/SystemLoopMiniHud'
import { StepThoughtDetails, type HarnessStepRecord } from '../console/InteractionTraceView'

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
})
