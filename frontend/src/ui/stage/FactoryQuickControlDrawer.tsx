import {
  SKU_META,
  type ChatBubble,
  type ManifestPolicyInfo,
  type SkuSlotId,
  type StationSnapshot,
} from '../../types/factory'
import { getPolicyColor, getPolicyShortName } from '../../console/PolicyCompareView'
import { StepThoughtDetails, type HarnessStepRecord } from '../../console/InteractionTraceView'
import type { AutoSortMode } from '../../hooks/useAutoSortLoop'

const JOINT_ORDER: Array<{ key: string; label: string }> = [
  { key: 'shoulder_pan.pos', label: 'PAN' },
  { key: 'shoulder_lift.pos', label: 'LIFT' },
  { key: 'elbow_flex.pos', label: 'ELBOW' },
  { key: 'wrist_flex.pos', label: 'W_FLEX' },
  { key: 'wrist_roll.pos', label: 'W_ROLL' },
  { key: 'gripper.pos', label: 'GRIP' },
]

export interface FactoryQuickControlDrawerProps {
  open: boolean
  isEn?: boolean
  snapshot: StationSnapshot
  messages: ChatBubble[]
  busyAction: string | null
  statusNotice: string | null
  hardwareConnected: boolean
  autoSortMode?: AutoSortMode
  autoSortCycleCount?: number
  autoSortWatchNote?: string
  policies: ManifestPolicyInfo[]
  activePolicyId: string
  switchingPolicyId: string | null
  policySwitchError: string | null
  onSwitchPolicy: (policyId: string) => void
  onOpenCompareModal: () => void
  onClose: () => void
  onSortSku: (sku: SkuSlotId) => void
  onAutoSort: () => void
  onVlmInspect: () => void
  onPauseHold: () => void
  onReturnRest: () => void
  onDisconnectToGate: () => void
}

export function FactoryQuickControlDrawer({
  open,
  isEn = false,
  snapshot,
  messages,
  busyAction,
  statusNotice,
  hardwareConnected,
  autoSortMode = 'off',
  autoSortCycleCount = 0,
  autoSortWatchNote,
  policies,
  activePolicyId,
  switchingPolicyId,
  policySwitchError,
  onSwitchPolicy,
  onOpenCompareModal,
  onClose,
  onSortSku,
  onAutoSort,
  onVlmInspect,
  onPauseHold,
  onReturnRest,
  onDisconnectToGate,
}: FactoryQuickControlDrawerProps) {
  if (!open) return null
  const disabledOps = busyAction !== null || snapshot.estop_latched || !hardwareConnected
  const canSwitchPolicyNow =
    switchingPolicyId === null &&
    !snapshot.estop_latched &&
    snapshot.worker_state !== 'warming_up' &&
    snapshot.worker_state !== 'running_sort' &&
    snapshot.worker_state !== 'returning_rest'

  return (
    <aside className="dispatch-drawer" aria-label="车间直控与遥测抽屉">
      <div className="drawer-title-row">
        <strong>🎛 车间零延迟直控与遥测</strong>
        <button type="button" className="mini-toggle-btn" onClick={onClose}>
          收起
        </button>
      </div>

      {/* Live 3-Model VLA Policy Hot-Switch & Compare Test */}
      <div className="drawer-section">
        <div className="drawer-title-row">
          <span>🦾 VLA 策略热切 ({hardwareConnected ? 'IDLE 0 ms 掉力矩' : '离机预选'})</span>
          <button type="button" className="mini-toggle-btn ok" onClick={onOpenCompareModal}>
            ⚖️ 三模型对比
          </button>
        </div>
        <div className="drawer-policy-row">
          {policies.map((pol) => {
            const active = pol.id === activePolicyId
            return (
              <button
                key={pol.id}
                type="button"
                className={`mini-toggle-btn drawer-policy-btn ${active ? 'ok' : ''}`}
                style={{ borderColor: active ? getPolicyColor(pol.family) : undefined }}
                disabled={!canSwitchPolicyNow || !pol.weights_present}
                onClick={() => onSwitchPolicy(pol.id)}
                title={`${pol.label} (${(pol.estimated_vram_gb ?? pol.vram_estimate_gb).toFixed(1)} GB · H=${pol.chunk_size ?? 50})`}
              >
                {switchingPolicyId === pol.id ? '切换中…' : getPolicyShortName(pol)}
              </button>
            )
          })}
        </div>
        {policySwitchError && <p className="gate-check-hint">{policySwitchError}</p>}
      </div>

      {/* Zero-LLM Direct Sort Buttons */}
      <div className="drawer-section">
        <div className="drawer-title-row">
          <span>三格料盒 / 绿垫分拣直控</span>
          <button type="button" className="mini-toggle-btn" disabled={disabledOps} onClick={onVlmInspect}>
            🔍 双摄扫描
          </button>
        </div>
        <div className="bin-grid-3">
          {(['guoren', 'nangua', 'mahua'] as const).map((sku) => {
            const meta = SKU_META[sku]
            const binCnt =
              sku === 'guoren'
                ? snapshot.inventory.bin_left
                : sku === 'nangua'
                  ? snapshot.inventory.bin_middle
                  : snapshot.inventory.bin_right
            return (
              <button
                key={sku}
                type="button"
                className="sku-sort-card"
                style={{ borderColor: meta.color }}
                disabled={disabledOps}
                onClick={() => onSortSku(sku)}
              >
                <span className="sku-code" style={{ color: meta.color }}>
                  {meta.slotCode}
                </span>
                <strong>{meta.nameZh}</strong>
                <small>
                  垫 {snapshot.inventory[sku]} · 仓 {binCnt}
                </small>
              </button>
            )
          })}
        </div>

        {snapshot.inventory.unknown_objects.length > 0 && (
          <div className="foreign-alert">
            未知异物拦截：{snapshot.inventory.unknown_objects.join('、')}
          </div>
        )}

        <button
          type="button"
          className={`primary-cyber-btn compact ${autoSortMode !== 'off' ? `autosort-active mode-${autoSortMode}` : ''}`}
          disabled={autoSortMode === 'off' ? disabledOps : false}
          aria-pressed={autoSortMode !== 'off'}
          onClick={onAutoSort}
        >
          {autoSortMode === 'sorting'
            ? isEn
              ? `⏹ Stop Auto-Sort Loop (Cycle #${Math.max(1, autoSortCycleCount)})`
              : `⏹ 停止循环分拣（第 ${Math.max(1, autoSortCycleCount)} 轮运行中）`
            : autoSortMode === 'watching'
              ? isEn
                ? '⏹ Stop Auto-Sort Watch (5 Hz Sentinel + 6s Scan)'
                : '⏹ 停止循环值守（5 Hz 哨兵 + 6s 双摄值守中）'
              : isEn
                ? '🔄 Start Continuous Auto-Sort (Dual-Cam Patrol + Chat Independent)'
                : '🔄 开启循环自动分拣（双摄值守 · 边聊边分拣）'}
        </button>
        {autoSortMode !== 'off' && autoSortWatchNote && <p className="drawer-hint">{autoSortWatchNote}</p>}

        <div className="drawer-action-row">
          <button type="button" className="mini-toggle-btn" disabled={disabledOps} onClick={onPauseHold}>
            ⏸ 暂停持位
          </button>
          <button type="button" className="mini-toggle-btn" disabled={disabledOps} onClick={onReturnRest}>
            ↩ 回 Rest 安全位
          </button>
          <button type="button" className="danger-outline-btn compact" onClick={onDisconnectToGate}>
            🔌 断开返回闸门
          </button>
        </div>

        {statusNotice && <p className="status-notice">{statusNotice}</p>}
      </div>

      {/* 6-Joint SO-101 Live Angles */}
      <div className="drawer-section">
        <div className="drawer-title-row">
          <span>SO-101 六关节遥测</span>
          <small className="drawer-hint">
            {snapshot.policy_id} · {snapshot.arm_pose.control_hz.toFixed(1)} Hz
          </small>
        </div>
        <div className="joint-grid-6">
          {JOINT_ORDER.map((j) => {
            const val = snapshot.arm_pose.joints_deg?.[j.key]
            return (
              <div key={j.key} className="joint-cell">
                <span>{j.label}</span>
                <strong>{typeof val === 'number' ? `${val.toFixed(1)}°` : '--'}</strong>
              </div>
            )
          })}
        </div>
      </div>

      {/* Atomic Queue */}
      <div className="drawer-section">
        <div className="drawer-title-row">
          <span>分拣队列 ({snapshot.queue.length})</span>
        </div>
        {snapshot.queue.length === 0 ? (
          <p className="drawer-hint">暂无排队任务</p>
        ) : (
          <ul className="queue-list">
            {snapshot.queue
              .slice(-5)
              .reverse()
              .map((q) => (
                <li key={q.id} className={`q-row status-${q.status}`}>
                  <span>{q.label_zh}</span>
                  <span className="q-badge">{q.status}</span>
                </li>
              ))}
          </ul>
        )}
      </div>

      {/* Recent Conversation Log + Full ReAct VLM Thinking Chain */}
      <div className="drawer-section">
        <span>最近对话与 VLM 思维链</span>
        <div className="drawer-chat-log">
          {messages.length === 0 ? (
            <p className="drawer-hint">等待对话或指令…</p>
          ) : (
            messages.slice(-8).map((m) => {
              const steps = Array.isArray(m.harnessSteps) ? (m.harnessSteps as unknown as HarnessStepRecord[]) : []
              return (
                <div key={m.id} className={`drawer-msg role-${m.role}`}>
                  <div>
                    <strong>{m.role === 'alice' ? 'Alice' : '你'}：</strong>
                    <span>{m.text}</span>
                  </div>
                  {steps.length > 0 && (
                    <details className="drawer-react-steps" open={steps.some((s) => Boolean(s.visual_analysis))}>
                      <summary>⛓ ReAct 观测与思维链（{steps.length} 步）</summary>
                      <div className="drawer-react-steps-body">
                        {steps.map((st) => (
                          <div key={st.step} className="drawer-react-step-card">
                            <div className="drawer-react-step-hd">
                              <strong>
                                #{st.step} {st.label}
                              </strong>
                              <span>{st.latency_ms} ms</span>
                            </div>
                            <StepThoughtDetails step={st} isEn={Boolean(isEn)} />
                          </div>
                        ))}
                      </div>
                    </details>
                  )}
                </div>
              )
            })
          )}
        </div>
      </div>
    </aside>
  )
}
