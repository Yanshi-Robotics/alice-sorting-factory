import { PolicyCompareView, getPolicyColor, getPolicyGateBadge, getPolicyShortName } from '../../console/PolicyCompareView'
import type { ManifestPolicyInfo, VlaWorkerState } from '../../types/factory'

export interface PolicyCompareModalProps {
  open: boolean
  policies: ManifestPolicyInfo[]
  activePolicyId: string
  workerState: VlaWorkerState
  isRealConnected: boolean
  switchingPolicyId: string | null
  switchNotice: string | null
  switchError: string | null
  uiLang: 'zh' | 'en'
  onSwitchPolicy: (policyId: string) => void
  onClose: () => void
}

export function PolicyCompareModal({
  open,
  policies,
  activePolicyId,
  workerState,
  isRealConnected,
  switchingPolicyId,
  switchNotice,
  switchError,
  uiLang,
  onSwitchPolicy,
  onClose,
}: PolicyCompareModalProps) {
  if (!open) return null
  const isEn = uiLang === 'en'
  const busyArm =
    workerState === 'warming_up' ||
    workerState === 'running_sort' ||
    workerState === 'returning_rest' ||
    workerState === 'estop_latched'

  return (
    <div className="factory-modal-backdrop" onMouseDown={onClose}>
      <div
        className="factory-settings-modal factory-compare-modal"
        role="dialog"
        aria-modal="true"
        aria-label={isEn ? '3D Factory Mode · VLA Model Switch & Comparison' : '3D 工厂模式 · VLA 三模型切换与对比测试'}
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="settings-modal-hd">
          <div>
            <div className="settings-title-line">
              <strong>
                {isEn
                  ? '⚖️ 3D Factory Mode · VLA Policy Switch & Direct Comparison'
                  : '⚖️ 3D 工厂模式 · VLA 三模型热切与直出对比测试'}
              </strong>
              <span className="draft-dirty-badge">
                {isRealConnected ? (isEn ? 'LIVE IDLE HOT-SWITCH' : '连机 IDLE 零掉臂热切') : isEn ? 'OFFLINE / PRE-CONNECT' : '离机预选 / 无真机对比'}
              </span>
            </div>
            <div className="settings-modal-sub">
              {isEn
                ? 'Switch active System-1 weights directly inside 3D Factory Mode, or benchmark SmolVLA V2 / π₀.₅ V2 / GR00T N1.7 V2 sequentially on one frozen observation.'
                : '无需切出 3D 工厂模式：可直接切换当前 System-1 策略权重，或基于同一帧实时双摄 / 本地 24 ep V2 Dev 样本顺序跑通三模型对比测试。'}
            </div>
          </div>
          <button type="button" className="mini-toggle-btn" onClick={onClose}>
            ✕ {isEn ? 'Close' : '关闭'}
          </button>
        </div>

        <div className="factory-compare-modal-body eng-root" data-theme="dark">
          {/* Quick 3-Model Active Switch Bar */}
          <div className="factory-policy-strip">
            <div className="factory-policy-strip-hd">
              <span>
                {isEn
                  ? 'Active System-1 VLA Policy (click to select or IDLE hot-switch):'
                  : '当前激活 System-1 VLA 策略（点击即切换；连机 IDLE 态零掉力矩热切）：'}
              </span>
              {switchingPolicyId && (
                <span className="tier-pill warn">
                  {isEn ? `Switching to ${switchingPolicyId}…` : `正在热切至 ${switchingPolicyId}…`}
                </span>
              )}
            </div>
            <div className="factory-policy-chip-grid">
              {policies.map((pol) => {
                const isActive = pol.id === activePolicyId
                const badge = getPolicyGateBadge(pol, isEn)
                const vram = (pol.estimated_vram_gb ?? pol.vram_estimate_gb).toFixed(1)
                return (
                  <button
                    key={pol.id}
                    type="button"
                    className={`factory-policy-card ${isActive ? 'active' : ''}`}
                    style={{ borderColor: isActive ? getPolicyColor(pol.family) : undefined }}
                    disabled={switchingPolicyId !== null || busyArm || !pol.weights_present}
                    onClick={() => onSwitchPolicy(pol.id)}
                  >
                    <div className="factory-policy-card-top">
                      <strong>{getPolicyShortName(pol)}</strong>
                      <span className={`tier-pill ${isActive ? 'ok' : badge.tone === 'pass' ? 'ok' : 'warn'}`} title={badge.title}>
                        {isActive ? (isEn ? 'ACTIVE' : '当前生效') : badge.text}
                      </span>
                    </div>
                    <small>
                      {pol.weights_present ? '✓ 本地就绪' : '⚠ 未下载'} · {vram} GB · H={pol.chunk_size ?? 50}
                    </small>
                  </button>
                )
              })}
            </div>
            {switchNotice && <div className="status-notice">{switchNotice}</div>}
            {switchError && <div className="gate-blocker-note">{switchError}</div>}
          </div>

          <PolicyCompareView policies={policies} isRealConnected={isRealConnected} uiLang={uiLang} />
        </div>
      </div>
    </div>
  )
}
