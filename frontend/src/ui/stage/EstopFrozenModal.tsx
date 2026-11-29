export interface EstopFrozenModalProps {
  open: boolean
  reason: string | null
  busy: boolean
  onResume: () => void
  onDisconnect: () => void
}

export function EstopFrozenModal({
  open,
  reason,
  busy,
  onResume,
  onDisconnect,
}: EstopFrozenModalProps) {
  if (!open) return null
  return (
    <div className="estop-banner-overlay" role="alertdialog" aria-modal="true" aria-label="急停持位锁死">
      <div className="estop-card">
        <div className="estop-eyebrow">EMERGENCY STOP // HOLD-POSITION LATCHED</div>
        <h2>🛑 SO-101 已立即持位急停</h2>
        <p>
          当前机械臂维持安全持位锁死，对话与分拣下发已冻结；左侧三屏实时监控仍持续刷新供您核查现场状态。
        </p>
        {reason && <div className="estop-reason">触发来源：{reason}</div>}
        <div className="estop-actions">
          <button type="button" className="primary-cyber-btn" disabled={busy} onClick={onResume}>
            {busy ? '正在恢复…' : '解除急停 · 恢复持位待命'}
          </button>
          <button type="button" className="danger-outline-btn" disabled={busy} onClick={onDisconnect}>
            安全断开真机并返回闸门
          </button>
        </div>
      </div>
    </div>
  )
}
