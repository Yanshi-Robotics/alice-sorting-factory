import type {
  ActiveVoiceTransport,
  LanguageMode,
  StationSnapshot,
  VoiceConnectionState,
} from '../../types/factory'

export interface TopFactoryBarProps {
  snapshot: StationSnapshot
  voiceState: VoiceConnectionState
  voiceTransport: ActiveVoiceTransport
  voiceMuted: boolean
  interactionMode: 'voice' | 'text'
  language: LanguageMode
  modelPillLabel: string
  modelPillBillable: boolean
  activePolicyShortLabel?: string
  activeRunId?: string | null
  videoRecordingActive?: boolean
  inspectorOpen: boolean
  drawerOpen: boolean
  pureShowcase: boolean
  onToggleVoice: () => void
  onToggleLanguage: () => void
  onToggleInspector: () => void
  onToggleDrawer: () => void
  onTogglePureShowcase: () => void
  onOpenSettings: () => void
  onOpenCompareModal?: () => void
  onOpenRecordingSettings?: () => void
  onEstopClick: () => void
  backendOffline?: boolean
  onDisconnectClick?: () => void
}

function workerStatusText(snapshot: StationSnapshot): string {
  if (snapshot.estop_latched) return '急停锁死'
  switch (snapshot.worker_state) {
    case 'warming_up':
      return snapshot.warmup_stage
        ? `预热 ${snapshot.warmup_stage.step}/${snapshot.warmup_stage.total}`
        : 'VLA 预热中…'
    case 'ready_holding':
      return 'SO-101 持位待命'
    case 'running_sort':
      return `分拣运行 ${snapshot.arm_pose.control_hz.toFixed(0)} Hz`
    case 'returning_rest':
      return '回 Rest 中'
    case 'fault':
      return '真机故障'
    default:
      return '待机预览'
  }
}

function voiceBadgeLabel(
  mode: 'voice' | 'text',
  state: VoiceConnectionState,
  transport: ActiveVoiceTransport,
  muted: boolean,
): string {
  if (mode === 'text') return '⌨ 文字模式'
  if (state === 'connecting') return '🎙 语音连接中…'
  if (state === 'reconnecting') return '🔄 语音重连中…'
  if (state === 'connected') {
    const tag =
      transport === 'openai_webrtc'
        ? 'WebRTC'
        : transport === 'openai_ws_relay'
          ? 'OAI-WS'
          : transport === 'gemini_live_ws'
            ? 'Gemini'
            : '本地语音'
    return muted ? `🔇 ${tag} 已静音` : `🎙 ${tag} 在线`
  }
  if (state === 'error') return '⚠ 语音重连'
  return '🎙 开启语音'
}

export function TopFactoryBar({
  snapshot,
  voiceState,
  voiceTransport,
  voiceMuted,
  interactionMode,
  language,
  modelPillLabel,
  modelPillBillable,
  activePolicyShortLabel,
  activeRunId,
  videoRecordingActive,
  inspectorOpen,
  drawerOpen,
  pureShowcase,
  onToggleVoice,
  onToggleLanguage,
  onToggleInspector,
  onToggleDrawer,
  onTogglePureShowcase,
  onOpenSettings,
  onOpenCompareModal,
  onOpenRecordingSettings,
  onEstopClick,
  backendOffline = false,
  onDisconnectClick,
}: TopFactoryBarProps) {
  if (pureShowcase) {
    return (
      <div className="pure-showcase-dock">
        <button
          type="button"
          className="ghost-cyber-btn"
          onClick={onTogglePureShowcase}
          title="恢复界面 HUD (快捷键 H)"
        >
          👁 恢复界面 (H)
        </button>
        <button type="button" className="estop-cyber-btn" onClick={onEstopClick}>
          {snapshot.estop_latched ? '解除急停' : '🛑 急停 (Esc)'}
        </button>
      </div>
    )
  }

  return (
    <>
      <header className="top-cyber-bar">
        <div className="top-left-group">
          <span className="brand-chip">STATION-01 · ALICE SORTING</span>
          <span className={`vla-pill state-${backendOffline ? 'estop' : snapshot.estop_latched ? 'estop' : snapshot.worker_state}`}>
            {backendOffline ? '🔌 服务已断开 · 重连中' : workerStatusText(snapshot)}
          </span>
          <button
            type="button"
            className={`model-pill-btn ${modelPillBillable ? 'cloud' : 'local'}`}
            onClick={onOpenSettings}
            title="当前生效语音薄前端与统一 VLM 编排/视觉大脑（点击打开设置中心修改）"
          >
            <span className="model-pill-dot" />
            <span>{modelPillLabel}</span>
            {!modelPillBillable && <em className="model-pill-free">$0</em>}
          </button>
          {activePolicyShortLabel && (
            <button
              type="button"
              className="ghost-cyber-btn vla-policy-top-btn"
              onClick={onOpenCompareModal ?? onOpenSettings}
              title="当前激活 System-1 VLA 策略（点击打开三模型热切与直出对比测试弹窗）"
            >
              🦾 {activePolicyShortLabel} · ⚖️ 对比
            </button>
          )}
          {(activeRunId || videoRecordingActive) && (
            <button
              type="button"
              className="ghost-cyber-btn"
              onClick={onOpenRecordingSettings ?? onOpenSettings}
              title={
                videoRecordingActive
                  ? `当前 Run (${activeRunId ?? ''}) 正在录制全量日志 + 三摄视频（点击进入录像与配额设置）`
                  : `当前 Run (${activeRunId ?? ''}) 正在记录全量结构化日志/VLM原图（录像已关，点击配置）`
              }
              style={{
                borderColor: videoRecordingActive ? 'rgba(255, 86, 86, 0.7)' : 'rgba(84, 214, 180, 0.45)',
                color: videoRecordingActive ? '#ff9696' : '#9eead4',
              }}
            >
              {videoRecordingActive ? '● REC 录像' : '📝 全量录档'}
            </button>
          )}
        </div>

        <div className="top-right-group">
          <button
            type="button"
            className="ghost-cyber-btn"
            onClick={onToggleLanguage}
            title="一键切换中文锁 / 英文锁并实时推送给语音引擎"
          >
            {language === 'en-US' ? 'EN·英文锁' : '中文·锁'}
          </button>
          <button
            type="button"
            className={`ghost-cyber-btn ${voiceState === 'connected' && !voiceMuted ? 'active' : ''}`}
            onClick={onToggleVoice}
          >
            {voiceBadgeLabel(interactionMode, voiceState, voiceTransport, voiceMuted)}
          </button>
          <button
            type="button"
            className={`ghost-cyber-btn ${inspectorOpen ? 'active' : ''}`}
            onClick={onToggleInspector}
          >
            {inspectorOpen ? '返回工位视角' : '📺 三屏特写'}
          </button>
          <button
            type="button"
            className={`ghost-cyber-btn ${drawerOpen ? 'active' : ''}`}
            onClick={onToggleDrawer}
          >
            🎛 车间直控
          </button>
          <button
            type="button"
            className="ghost-cyber-btn"
            onClick={onTogglePureShowcase}
            title="隐藏周边 HUD 便于录屏展示（按 H 切换，急停 Esc 始终有效）"
          >
            纯净 (H)
          </button>
          <button type="button" className="ghost-cyber-btn" onClick={onOpenSettings}>
            ⚙ 设置
          </button>
          {onDisconnectClick && !backendOffline && (
            <button
              type="button"
              className="ghost-cyber-btn"
              onClick={onDisconnectClick}
              title="安全断开 SO-101 真机、释放力矩（卸力）并返回入场门禁"
              style={{ borderColor: 'rgba(248, 113, 113, 0.55)', color: '#fecaca' }}
            >
              ⏏ 断开
            </button>
          )}
          <button type="button" className="estop-cyber-btn" onClick={onEstopClick}>
            {snapshot.estop_latched ? '解除急停' : '🛑 急停 (Esc)'}
          </button>
        </div>
      </header>

      {/* Top floating inspector bar when zoomed into the 3-screen telemetry bay (zero bottom HUD overlap) */}
      {inspectorOpen && (
        <div className="floating-inspector-bar" role="region" aria-label="三屏监控特写控制条">
          <span className="inspector-bar-label">📺 三联监控特写：TOP 俯视 · WRIST 腕部 · MAIN 主视角</span>
          <button type="button" className="mini-toggle-btn ok" onClick={onToggleInspector}>
            ↩ 返回工位主视角
          </button>
        </div>
      )}
    </>
  )
}
