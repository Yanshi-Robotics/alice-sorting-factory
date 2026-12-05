import { useEffect, useState } from 'react'
import type { SafetySupervisionLevel } from '../types/factory'

export type ReactLoopStage = 'idle' | 'observe' | 'think' | 'act' | 'supervise'

export interface ReactLoopHudState {
  active: boolean
  stage: ReactLoopStage
  roundIdx: number
  provider?: string
  model?: string
  note?: string
  safetyLevel?: SafetySupervisionLevel
  degraded?: boolean
  degradationReason?: string
  worldVersion: number
  workspaceZone: string
  handPresent: boolean
  collisionHardLocked: boolean
  estopLatched: boolean
  workerState: string
  rates: {
    s2VlmHz: number
    s2SentinelHz: number
    s1VlaHz: number
    s0EstopMs: number
  }
}

export interface SystemLoopMiniHudProps {
  loopState: ReactLoopHudState
  activePolicyLabel: string
  activeVlmLabel: string
  variant: 'naive-main-tl' | 'naive-left-br' | '3d-left-bl'
  isEn?: boolean
  safetyLevel?: SafetySupervisionLevel
  onClearCollisionLock?: () => void | Promise<void>
  clearingCollisionLock?: boolean
}

function formatSafetyLevelShort(level: SafetySupervisionLevel | undefined, isEn: boolean): string {
  switch (level) {
    case 'relaxed':
      return isEn ? 'Relaxed' : '宽松'
    case 'strict':
      return isEn ? 'Strict' : '严格'
    case 'paranoid':
      return isEn ? 'Paranoid' : '急停级'
    default:
      return isEn ? 'Balanced' : '平衡'
  }
}

const STAGES: Array<{ id: ReactLoopStage; zh: string; en: string; icon: string }> = [
  { id: 'observe', zh: '观测', en: 'Obs', icon: '👁' },
  { id: 'think', zh: '思考', en: 'Think', icon: '🧠' },
  { id: 'act', zh: '动作', en: 'Act', icon: '🦾' },
  { id: 'supervise', zh: '监督', en: 'Sup', icon: '🛡' },
]

function formatZoneShort(zone: string, isEn: boolean): string {
  switch (zone) {
    case 'ZONE_REST':
      return 'REST'
    case 'ZONE_MAT':
      return isEn ? 'MAT' : '绿垫'
    case 'ZONE_BIN_1':
      return isEn ? 'BIN-1' : '1号左仓'
    case 'ZONE_BIN_2':
      return isEn ? 'BIN-2' : '2号中仓'
    case 'ZONE_BIN_3':
      return isEn ? 'BIN-3' : '3号右仓'
    default:
      return isEn ? 'TRANSIT' : '过渡区'
  }
}

/**
 * Highly simplified floating System 2 / 1 / 0 ReAct cycle & real-time Hz HUD.
 * - Anchored in Naive Mode left-column bottom-right (`naive-left-br`) and 3D Mode left-bottom (`3d-left-bl`).
 * - Auto-expands and lights up when entering an active ReAct observation/supervision loop or safety alert.
 */
export function SystemLoopMiniHud({
  loopState,
  activePolicyLabel,
  activeVlmLabel,
  variant,
  isEn = false,
  safetyLevel,
  onClearCollisionLock,
  clearingCollisionLock = false,
}: SystemLoopMiniHudProps) {
  const [collapsed, setCollapsed] = useState<boolean>(false)

  const effSafetyLevel = safetyLevel ?? loopState.safetyLevel ?? 'balanced'
  const isAlert = loopState.collisionHardLocked || loopState.estopLatched || loopState.handPresent
  const isEngaged = loopState.active || loopState.stage !== 'idle' || isAlert

  useEffect(() => {
    if (isEngaged) {
      setCollapsed(false)
    }
  }, [isEngaged])

  const s2Model = loopState.model || activeVlmLabel || 'qwen3-vl:4b-instruct'
  const s2VlmHzText =
    loopState.rates.s2VlmHz > 0
      ? `${loopState.rates.s2VlmHz.toFixed(2)} Hz`
      : loopState.active
        ? '0.5–1.0 Hz'
        : '0 Hz'
  const s2SentHzText =
    loopState.rates.s2SentinelHz > 0
      ? `${loopState.rates.s2SentinelHz.toFixed(1)} Hz`
      : loopState.workerState === 'disconnected' || loopState.workerState === 'fault'
        ? 'IDLE'
        : '0 Hz'
  const s1HzText =
    loopState.rates.s1VlaHz > 0
      ? `${loopState.rates.s1VlaHz.toFixed(1)} Hz`
      : loopState.workerState === 'running_sort'
        ? '30 Hz'
        : 'IDLE'

  const s0Status = loopState.collisionHardLocked
    ? isEn
      ? 'COLLISION LOCK · HUMAN HELP'
      : '碰撞锁止 · 需人工'
    : loopState.estopLatched
      ? isEn
        ? 'E-STOP HOLD (<1ms)'
        : '急停锁位 (<1ms)'
      : loopState.handPresent
        ? isEn
          ? 'HAND DETECTED'
          : '检测到人手'
        : `${formatZoneShort(loopState.workspaceZone, isEn)} · <${loopState.rates.s0EstopMs.toFixed(0)}ms`

  const rootCls = [
    'sys-loop-hud',
    `variant-${variant}`,
    isEngaged ? 'is-active' : 'is-idle',
    loopState.collisionHardLocked || loopState.estopLatched ? 'is-critical' : '',
    !loopState.collisionHardLocked && !loopState.estopLatched && loopState.handPresent ? 'is-warn' : '',
    collapsed ? 'is-collapsed' : '',
  ]
    .filter(Boolean)
    .join(' ')

  if (collapsed) {
    return (
      <button
        type="button"
        className={rootCls}
        onClick={() => setCollapsed(false)}
        aria-label={isEn ? 'Expand System 2/1/0 ReAct HUD' : '展开 System 2/1/0 循环状态'}
      >
        <span className={`sys-loop-dot ${isAlert ? 'err' : isEngaged ? 'live' : 'idle'}`} />
        <span className="sys-loop-pill-txt">
          S2 {s2VlmHzText} · S1 {s1HzText}
        </span>
      </button>
    )
  }

  return (
    <div
      className={rootCls}
      role="status"
      aria-live="polite"
      aria-label={isEn ? 'System 2/1/0 ReAct Loop Monitor' : 'System 2/1/0 ReAct 运行循环监视器'}
    >
      <div className="sys-loop-hd">
        <div className="sys-loop-title">
          <span className={`sys-loop-dot ${isAlert ? 'err' : isEngaged ? 'live' : 'idle'}`} />
          <strong>{isEn ? 'ReAct Loop · S2/S1/S0' : 'ReAct 观测循环 · S2/S1/S0'}</strong>
          {loopState.roundIdx > 0 && loopState.active && (
            <span className="sys-loop-round">R{loopState.roundIdx}</span>
          )}
        </div>
        <div className="sys-loop-hd-right">
          <span
            className={`sys-loop-safety-chip lvl-${effSafetyLevel}`}
            title={isEn ? `Safety level: ${effSafetyLevel}` : `当前安全监督等级：${formatSafetyLevelShort(effSafetyLevel, false)}`}
          >
            🛡 {formatSafetyLevelShort(effSafetyLevel, isEn)}
          </span>
          {loopState.worldVersion > 0 && <span className="sys-loop-ver">v{loopState.worldVersion}</span>}
          <button
            type="button"
            className="sys-loop-collapse-btn"
            onClick={() => setCollapsed(true)}
            title={isEn ? 'Minimize' : '收起'}
          >
            –
          </button>
        </div>
      </div>

      {/* 4-Stage ReAct Cycle Ring */}
      <div className="sys-loop-stages" aria-label="ReAct cycle stages">
        {STAGES.map((st, idx) => {
          const isCur = loopState.stage === st.id
          return (
            <div key={st.id} className="sys-loop-stage-wrap">
              <span className={`sys-loop-stage ${isCur ? 'current' : ''}`}>
                <span className="sys-loop-stage-ic">{st.icon}</span>
                <span>{isEn ? st.en : st.zh}</span>
              </span>
              {idx < STAGES.length - 1 && <span className="sys-loop-arrow">→</span>}
            </div>
          )
        })}
      </div>

      {/* 3 Highly Simplified System Rows */}
      <div className="sys-loop-rows">
        <div className="sys-loop-row tier-s2">
          <span className="sys-loop-tag">S2</span>
          <span className="sys-loop-name" title={s2Model}>
            {s2Model}
          </span>
          <span className="sys-loop-hz">
            <b>{s2VlmHzText}</b>
            <small>2A {s2SentHzText}</small>
          </span>
        </div>

        <div className="sys-loop-row tier-s1">
          <span className="sys-loop-tag">S1</span>
          <span className="sys-loop-name" title={activePolicyLabel}>
            {activePolicyLabel}
          </span>
          <span className="sys-loop-hz">
            <b>{s1HzText}</b>
          </span>
        </div>

        <div className={`sys-loop-row tier-s0 ${isAlert ? 'alert' : ''}`}>
          <span className="sys-loop-tag">S0</span>
          <span className="sys-loop-name">{isEn ? 'Safety / Release' : '安全 / 持位'}</span>
          <span className="sys-loop-hz">
            <b>{s0Status}</b>
          </span>
        </div>
      </div>

      {loopState.degraded && (
        <div className="sys-loop-degrade-bar" title={loopState.degradationReason || ''}>
          ⚠ {isEn ? 'Failover active' : '已自动降级'} · {(loopState.degradationReason || 'router_failover').slice(0, 38)}
        </div>
      )}

      {loopState.collisionHardLocked && (
        <div className="sys-loop-alert-bar">
          <span>
            🛑 {isEn ? 'COLLISION HARD-LOCK · HUMAN HELP REQUIRED' : '碰撞卡阻原地锁止 · 禁松爪 · 请人工介入'}
          </span>
          {onClearCollisionLock && (
            <button
              type="button"
              className="sys-loop-unlock-btn"
              disabled={clearingCollisionLock}
              onClick={() => void onClearCollisionLock()}
            >
              {clearingCollisionLock
                ? isEn
                  ? 'Clearing…'
                  : '解除中…'
                : isEn
                  ? '🔓 Inspected · Clear Lock'
                  : '🔓 排查完毕 · 解除碰撞锁'}
            </button>
          )}
        </div>
      )}
    </div>
  )
}
