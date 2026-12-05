import { useEffect, useRef, useState } from 'react'
import { SAFETY_LEVEL_OPTIONS } from '../hooks/useAutoSortLoop'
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
  loopMode?: 'off' | 'sorting' | 'watching'
  onChangeSafetyLevel?: (next: SafetySupervisionLevel) => void | Promise<void>
  switchingSafetyLevel?: boolean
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

function compactModelLabel(raw: string): string {
  const s = (raw || '').trim()
  if (!s) return 'qwen3-vl:4b'
  if (s.startsWith('alice-sys2-qwen3vl-4b-instruct')) return 'alice-sys2-4b'
  return s.length > 20 ? `${s.slice(0, 18)}…` : s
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
      return isEn ? 'Rest OK' : 'Rest 在位'
    case 'ZONE_MAT':
      return isEn ? 'Over Mat' : '绿垫上方'
    case 'ZONE_BIN_1':
      return isEn ? 'Bin 1' : '1号左仓'
    case 'ZONE_BIN_2':
      return isEn ? 'Bin 2' : '2号中仓'
    case 'ZONE_BIN_3':
      return isEn ? 'Bin 3' : '3号右仓'
    default:
      return isEn ? 'Transit' : '过渡区'
  }
}

/**
 * Frosted-glass 4-row System 2 / 1 / 0 ReAct Cycle & Real-Time Hz HUD.
 * - One precise metric per row (zero cryptic abbreviations):
 *   S2 大脑 (VLM双摄推理 Hz) · S2 哨兵 (CPU俯视监测 Hz) · S1 动作 (VLA控频 Hz) · S0 护栏 (急停/碰撞/放料状态)
 * - Outer clockwise rotating light beam activates whenever continuous Auto Sorting Mode (`loopMode !== 'off'`) runs.
 */
export function SystemLoopMiniHud({
  loopState,
  activePolicyLabel,
  activeVlmLabel,
  variant,
  isEn = false,
  safetyLevel,
  loopMode = 'off',
  onChangeSafetyLevel,
  switchingSafetyLevel = false,
  onClearCollisionLock,
  clearingCollisionLock = false,
}: SystemLoopMiniHudProps) {
  const [collapsed, setCollapsed] = useState<boolean>(false)
  const [safetyMenuOpen, setSafetyMenuOpen] = useState<boolean>(false)
  const safetyMenuRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!safetyMenuOpen) return
    const onPointerDown = (ev: MouseEvent) => {
      if (safetyMenuRef.current && !safetyMenuRef.current.contains(ev.target as Node)) {
        setSafetyMenuOpen(false)
      }
    }
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        setSafetyMenuOpen(false)
      }
    }
    document.addEventListener('mousedown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('mousedown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [safetyMenuOpen])

  const effSafetyLevel = safetyLevel ?? loopState.safetyLevel ?? 'balanced'
  const isArmActive = loopState.workerState === 'running_sort' || loopState.workerState === 'returning_rest'
  const isHardAlert = loopState.collisionHardLocked || loopState.estopLatched
  const isMotionHandAlert = !isHardAlert && loopState.handPresent && isArmActive
  const isIdleFeeding = !isHardAlert && loopState.handPresent && !isArmActive
  const isLoopActive = loopMode !== 'off'
  const isEngaged = loopState.active || loopState.stage !== 'idle' || isHardAlert || isMotionHandAlert || isLoopActive

  useEffect(() => {
    if (isEngaged) {
      setCollapsed(false)
    }
  }, [isEngaged])

  const s2ModelFull = loopState.model || activeVlmLabel || 'alice-sys2-qwen3vl-4b-instruct:v1'
  const s2ModelShort = compactModelLabel(s2ModelFull)
  const s2VlmHzText =
    loopState.rates.s2VlmHz > 0
      ? `${loopState.rates.s2VlmHz.toFixed(2)} Hz`
      : loopMode === 'watching'
        ? isEn
          ? 'Watching'
          : '值守中'
        : loopState.active
          ? isEn
            ? 'Running…'
            : '推理中…'
          : isEn
            ? 'Standby'
            : '待命'
  const s2SentHzText =
    loopState.rates.s2SentinelHz > 0
      ? `${loopState.rates.s2SentinelHz.toFixed(1)} Hz`
      : loopState.workerState === 'disconnected' || loopState.workerState === 'fault'
        ? isEn
          ? 'OFF'
          : '已停'
        : '0 Hz'
  const s1HzText =
    loopState.rates.s1VlaHz > 0
      ? `${loopState.rates.s1VlaHz.toFixed(1)} Hz`
      : loopState.workerState === 'running_sort'
        ? '30.0 Hz'
        : isEn
          ? 'IDLE'
          : '持位待命'

  const s0Status = loopState.collisionHardLocked
    ? isEn
      ? 'COLLISION LOCK'
      : '碰撞锁止 · 需人工'
    : loopState.estopLatched
      ? isEn
        ? 'E-STOP HOLD'
        : '急停锁位'
      : isMotionHandAlert
        ? isEn
          ? '⚠ HAND IN MOTION'
          : '⚠ 运动中遇手'
        : isIdleFeeding
          ? isEn
            ? '🖐 Feeding…'
            : '🖐 放料中 · 等手离'
          : formatZoneShort(loopState.workspaceZone, isEn)

  const rootCls = [
    'sys-loop-hud',
    `variant-${variant}`,
    isEngaged ? 'is-active' : 'is-idle',
    isLoopActive ? `is-loop-mode loop-${loopMode}` : '',
    isHardAlert ? 'is-critical' : '',
    isMotionHandAlert ? 'is-warn' : '',
    isIdleFeeding ? 'is-feeding' : '',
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
        <span className={`sys-loop-dot ${isHardAlert || isMotionHandAlert ? 'err' : isEngaged ? 'live' : 'idle'}`} />
        <span className="sys-loop-pill-txt">
          {isLoopActive ? '🔄 ' : ''}VLM {s2VlmHzText} · VLA {s1HzText}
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
          <span className={`sys-loop-dot ${isHardAlert || isMotionHandAlert ? 'err' : isEngaged ? 'live' : 'idle'}`} />
          <strong>{isEn ? 'ReAct · S2/S1/S0' : 'ReAct 循环 · S2/S1/S0'}</strong>
          {isLoopActive && (
            <span className={`sys-loop-mode-chip mode-${loopMode}`}>
              {loopMode === 'sorting' ? (isEn ? '🔄 SORT' : '🔄 分拣') : isEn ? '🔄 WATCH' : '🔄 值守'}
            </span>
          )}
          {loopState.roundIdx > 0 && loopState.active && !isLoopActive && (
            <span className="sys-loop-round">R{loopState.roundIdx}</span>
          )}
        </div>
        <div className="sys-loop-hd-right">
          {onChangeSafetyLevel ? (
            <div className="sys-loop-safety-wrap" ref={safetyMenuRef}>
              <button
                type="button"
                className={`sys-loop-safety-chip is-interactive lvl-${effSafetyLevel}`}
                aria-haspopup="menu"
                aria-expanded={safetyMenuOpen}
                aria-label={isEn ? 'Switch safety supervision level' : '切换安全监督等级'}
                disabled={switchingSafetyLevel}
                onClick={() => setSafetyMenuOpen((v) => !v)}
                title={
                  isEn
                    ? `Safety level: ${effSafetyLevel} (click to switch)`
                    : `当前安全监督等级：${formatSafetyLevelShort(effSafetyLevel, false)}（点击切换 4 档）`
                }
              >
                🛡 {formatSafetyLevelShort(effSafetyLevel, isEn)} ▾
              </button>
              {safetyMenuOpen && (
                <div
                  className={`sys-loop-safety-popover ${variant === 'naive-main-tl' ? 'dir-down' : 'dir-up'}`}
                  role="menu"
                  aria-label={isEn ? 'Safety supervision level options' : '安全监督等级选项'}
                >
                  {SAFETY_LEVEL_OPTIONS.map((opt) => {
                    const selected = opt.id === effSafetyLevel
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        role="menuitemradio"
                        aria-checked={selected}
                        className={`sys-loop-safety-opt lvl-${opt.id} ${selected ? 'is-selected' : ''}`}
                        onClick={() => {
                          setSafetyMenuOpen(false)
                          if (opt.id !== effSafetyLevel) {
                            void onChangeSafetyLevel(opt.id)
                          }
                        }}
                      >
                        <span className="sys-loop-safety-opt-top">
                          <strong>{isEn ? opt.labelEn : opt.labelZh}</strong>
                          {selected && <span className="sys-loop-safety-check">✓</span>}
                        </span>
                        <small>{isEn ? opt.descEn : opt.descZh}</small>
                      </button>
                    )
                  })}
                </div>
              )}
            </div>
          ) : (
            <span
              className={`sys-loop-safety-chip lvl-${effSafetyLevel}`}
              title={isEn ? `Safety level: ${effSafetyLevel}` : `当前安全监督等级：${formatSafetyLevelShort(effSafetyLevel, false)}`}
            >
              🛡 {formatSafetyLevelShort(effSafetyLevel, isEn)}
            </span>
          )}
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

      {/* 4 Precise Rows — One Clear Metric Per Row, Zero Jargon */}
      <div className="sys-loop-rows">
        <div
          className="sys-loop-row tier-s2"
          title={
            isEn
              ? `System-2 Vision-Language Model (${s2ModelFull}): live measured TOP+WRIST dual-camera inference rate`
              : `System-2 视觉大脑（${s2ModelFull}）：双摄（TOP+WRIST）识图与语义决策的实测推理频次`
          }
        >
          <span className="sys-loop-tag">{isEn ? 'S2 VLM' : 'S2 大脑'}</span>
          <span className="sys-loop-name" title={s2ModelFull}>
            {isEn ? `Vision · ${s2ModelShort}` : `双摄推理 · ${s2ModelShort}`}
          </span>
          <span className="sys-loop-hz">
            <b>{s2VlmHzText}</b>
          </span>
        </div>

        <div
          className="sys-loop-row tier-s2-watch"
          title={
            isEn
              ? 'System-2 CPU OpenCV Sentinel (0 VRAM): scans TOP camera at 5 Hz for human hands and mat changes'
              : 'System-2 纯 CPU 视觉哨兵（0 显存）：以 5 Hz 扫描俯视绿垫，实时感知人手与放料变化'
          }
        >
          <span className="sys-loop-tag">{isEn ? 'S2 Watch' : 'S2 哨兵'}</span>
          <span className="sys-loop-name">{isEn ? 'Hand & Mat (CPU)' : '台面/人手监测 (CPU)'}</span>
          <span className="sys-loop-hz">
            <b>{s2SentHzText}</b>
          </span>
        </div>

        <div
          className="sys-loop-row tier-s1"
          title={
            isEn
              ? `System-1 VLA Policy (${activePolicyLabel}): 30 Hz closed-loop joint control frequency`
              : `System-1 动作策略（${activePolicyLabel}）：机械臂 30 Hz 闭环关节控制实测频次`
          }
        >
          <span className="sys-loop-tag">{isEn ? 'S1 VLA' : 'S1 动作'}</span>
          <span className="sys-loop-name" title={activePolicyLabel}>
            {isEn ? `Control · ${activePolicyLabel}` : `关节控制 · ${activePolicyLabel}`}
          </span>
          <span className="sys-loop-hz">
            <b>{s1HzText}</b>
          </span>
        </div>

        <div
          className={`sys-loop-row tier-s0 ${isHardAlert || isMotionHandAlert ? 'alert' : isIdleFeeding ? 'feeding' : ''}`}
          title={
            isEn
              ? `System-0 Hardware Guard (<${loopState.rates.s0EstopMs.toFixed(0)}ms E-Stop preemption, collision lock & safe retract)`
              : `System-0 硬件护栏（<${loopState.rates.s0EstopMs.toFixed(0)}ms 急停抢占、L1 碰撞硬锁与防掉臂归位）`
          }
        >
          <span className="sys-loop-tag">{isEn ? 'S0 Guard' : 'S0 护栏'}</span>
          <span className="sys-loop-name">
            {isEn
              ? `Safety (<${loopState.rates.s0EstopMs.toFixed(0)}ms)`
              : `急停/碰撞保护 (<${loopState.rates.s0EstopMs.toFixed(0)}ms)`}
          </span>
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
