import { useState } from 'react'
import {
  evaluateAllVlmBackendsReadiness,
  evaluateAllVoiceTiersReadiness,
  getVlmProviderMeta,
  getVoiceTierMeta,
  resolveActiveVlmModel,
  VLM_PROVIDER_CATALOG,
  VOICE_TIER_CATALOG,
  type VlmBackendKind,
} from '../../core/pipelineSummary'
import type {
  AppRuntimeSettings,
  ConfigCheckResponse,
  GateAccessStatus,
  HealthStatus,
  InteractionMode,
  ManifestPolicyInfo,
  VoiceTier,
} from '../../types/factory'
import { getPolicyColor, getPolicyGateBadge, getPolicyShortName } from '../../console/PolicyCompareView'

export type GateMicPermissionStatus = 'unknown' | 'prompt' | 'granted' | 'denied' | 'unsupported' | 'checking'

export interface CyberGateEntryOverlayProps {
  settings: AppRuntimeSettings
  health: HealthStatus | null
  configCheck: ConfigCheckResponse | null
  gateStatus: GateAccessStatus
  checkingConfig: boolean
  entering: boolean
  enterStatusText: string | null
  enterError: string | null
  micPermission: GateMicPermissionStatus
  audioInputDevices: readonly MediaDeviceInfo[]
  videoInputDevices: readonly MediaDeviceInfo[]
  selectedMicDeviceId: string
  selectedUserCamDeviceId: string
  micLabel: string
  gazeCameraEnabled: boolean
  policies: ManifestPolicyInfo[]
  switchingPolicyId: string | null
  policySwitchError: string | null
  onSelectPolicy: (policyId: string) => void
  onOpenCompareModal: () => void
  onSelectInteractionMode: (mode: InteractionMode) => void
  onSelectVoiceTier: (tier: VoiceTier) => void
  onSelectVoiceModel: (patch: Record<string, unknown>) => void
  onSelectVlmBackend: (backend: VlmBackendKind, model?: string) => void
  onSelectMicDevice: (deviceId: string) => void
  onSelectUserCamDevice: (deviceId: string) => void
  onTestMicrophone: () => void
  onToggleGazeCamera: (enabled: boolean) => void
  onQuickSaveKey: (provider: 'openai' | 'gemini' | 'deepseek', apiKey: string) => Promise<string | null>
  onRecheckConfig: () => void
  onOpenKeyModal: () => void
  onOpenSettings: () => void
  onEnterWorkshop: () => void
}

export function CyberGateEntryOverlay({
  settings,
  health,
  configCheck,
  gateStatus,
  checkingConfig,
  entering,
  enterStatusText,
  enterError,
  micPermission,
  audioInputDevices,
  videoInputDevices,
  selectedMicDeviceId,
  selectedUserCamDeviceId,
  micLabel,
  gazeCameraEnabled,
  policies,
  switchingPolicyId,
  policySwitchError,
  onSelectPolicy,
  onOpenCompareModal,
  onSelectInteractionMode,
  onSelectVoiceTier,
  onSelectVoiceModel,
  onSelectVlmBackend,
  onSelectMicDevice,
  onSelectUserCamDevice,
  onTestMicrophone,
  onToggleGazeCamera,
  onQuickSaveKey,
  onRecheckConfig,
  onOpenKeyModal,
  onOpenSettings,
  onEnterWorkshop,
}: CyberGateEntryOverlayProps) {
  const [inlineKeyDrafts, setInlineKeyDrafts] = useState<Record<string, string>>({})
  const [savingInlineKey, setSavingInlineKey] = useState<string | null>(null)
  const [inlineKeyErr, setInlineKeyErr] = useState<string | null>(null)

  const voiceReadiness = evaluateAllVoiceTiersReadiness(health)
  const vlmReadiness = evaluateAllVlmBackendsReadiness(health)
  const selectedTierMeta = getVoiceTierMeta(settings.voice_tier)
  const selectedTierReadiness = voiceReadiness[settings.voice_tier]
  const selectedVlmMeta = getVlmProviderMeta(settings.vlm.backend)
  const selectedVlmReadiness = vlmReadiness[settings.vlm.backend]
  const activeVlmModel = resolveActiveVlmModel(settings)
  const isVoiceMode = settings.interaction_mode === 'voice'

  const voiceStackOk = isVoiceMode ? selectedTierReadiness.readyForVoice : selectedTierReadiness.readyForText
  const vlmStackOk = selectedVlmReadiness.ready
  const micVerified = !isVoiceMode || micPermission === 'granted'

  const planSynced = Boolean(
    configCheck &&
      configCheck.active_summary?.interaction_mode === settings.interaction_mode &&
      configCheck.active_summary?.voice_tier === settings.voice_tier &&
      (!configCheck.active_summary?.vlm_provider || configCheck.active_summary.vlm_provider === settings.vlm.backend) &&
      (!configCheck.active_summary?.vlm_model || configCheck.active_summary.vlm_model === activeVlmModel),
  )

  const hardwarePass = !checkingConfig && gateStatus === 'pass' && configCheck?.verdict === 'PASS' && planSynced
  const canEnter = Boolean(hardwarePass && voiceStackOk && vlmStackOk && micVerified)

  const failedItems = configCheck?.failed_items ?? []
  const allItems = configCheck?.all_items ?? []

  // First ready fallback voice tier & VLM backend for 1-click recovery chip
  const readyFallbackTier = !voiceStackOk
    ? VOICE_TIER_CATALOG.find((t) => {
        const r = voiceReadiness[t.id]
        return isVoiceMode ? r.readyForVoice : r.readyForText
      })
    : null
  const readyFallbackVlm = !vlmStackOk
    ? VLM_PROVIDER_CATALOG.find((v) => vlmReadiness[v.id].ready)
    : null

  const extraTotal = isVoiceMode ? 3 : 2
  const extraPassed =
    (voiceStackOk ? 1 : 0) + (vlmStackOk ? 1 : 0) + (isVoiceMode ? (micVerified ? 1 : 0) : 0)
  const totalCheckCount = (configCheck?.total_count ?? 0) + extraTotal
  const passedCheckCount = (configCheck?.passed_count ?? 0) + extraPassed

  let primaryBtnLabel = isVoiceMode
    ? `🚪 开启闸门 · 进入车间（${selectedTierMeta.title} + ${selectedVlmMeta.title}）`
    : `🚪 开启闸门 · 纯文字进入（${selectedTierMeta.title} + ${selectedVlmMeta.title}）`
  if (entering) {
    primaryBtnLabel = enterStatusText || '正在连接真机并开启装甲闸门…'
  } else if (checkingConfig || !planSynced) {
    primaryBtnLabel = '⏳ 正在核验当前语音 + VLM 与真机设备…'
  } else if (!voiceStackOk) {
    primaryBtnLabel = `🔒 语音模型「${selectedTierMeta.title}」未就绪`
  } else if (!vlmStackOk) {
    primaryBtnLabel = `🔒 VLM 视觉模型「${selectedVlmMeta.title}」未就绪`
  } else if (!micVerified) {
    primaryBtnLabel = '🔒 请先点击上方授权麦克风（或切纯文字）'
  } else if (!hardwarePass) {
    primaryBtnLabel = '🔒 相机 / 舵机 / 模型探活全部 PASS 后解锁'
  }

  const micCheckSummary =
    micPermission === 'granted'
      ? `已获得收音授权（${micLabel || (audioInputDevices.length > 0 ? `${audioInputDevices.length} 台设备` : '默认麦克风')}）`
      : micPermission === 'checking'
        ? '正在请求浏览器麦克风权限，请在弹窗点击「允许」…'
        : micPermission === 'denied'
          ? '麦克风权限被拒绝，请在浏览器地址栏允许后点上方重试，或切换「纯文字」'
          : micPermission === 'unsupported'
            ? '当前浏览器不支持麦克风采集，请切换「纯文字」'
            : '尚未授权 —— 点击上方「🎙 检测并授权麦克风」（不会静默弹窗）'

  const handleSaveInlineKey = async (provider: 'openai' | 'gemini' | 'deepseek') => {
    const val = (inlineKeyDrafts[provider] ?? '').trim()
    if (!val) return
    setSavingInlineKey(provider)
    setInlineKeyErr(null)
    try {
      const err = await onQuickSaveKey(provider, val)
      if (err) {
        setInlineKeyErr(err)
      } else {
        setInlineKeyDrafts((prev) => ({ ...prev, [provider]: '' }))
      }
    } finally {
      setSavingInlineKey(null)
    }
  }

  const missingKeyProviders = new Set<'openai' | 'gemini' | 'deepseek'>()
  if (selectedTierMeta.requiresKey && !health?.keys?.[selectedTierMeta.requiresKey]?.ready) {
    missingKeyProviders.add(selectedTierMeta.requiresKey)
  }
  if (selectedVlmMeta.requiresKey && !health?.keys?.[selectedVlmMeta.requiresKey]?.ready) {
    missingKeyProviders.add(selectedVlmMeta.requiresKey)
  }

  const needsLocalSherpaCli =
    isVoiceMode &&
    selectedTierMeta.requiresLocalSherpa &&
    !Boolean(health?.sherpa?.all_local_speech_ready)
  const needsOllamaCli =
    (selectedTierMeta.requiresOllama || selectedVlmMeta.requiresOllama) &&
    !Boolean(health?.ollama?.online)

  return (
    <aside className="cyber-gate-panel" aria-label="Alice 赛博分拣工厂入口门禁">
      <div className="cyber-gate-hd">
        <div>
          <div className="card-eyebrow">STATION-01 // WASTELAND SORTING GATE</div>
          <h1>Alice 赛博分拣工厂</h1>
        </div>
        <span
          className={`gate-verdict-badge verdict-${canEnter ? 'pass' : checkingConfig || gateStatus === 'checking' ? 'checking' : 'shall_not_pass'}`}
        >
          {canEnter ? 'PASS · 放行' : checkingConfig || gateStatus === 'checking' ? 'CHECKING…' : 'SHALL NOT PASS'}
        </span>
      </div>

      <p className="card-lead">
        请分别确认 <strong>语音/对话模型</strong> 与 <strong>TOP+WRIST 双摄 VLM 视觉理解模型</strong>（完全独立、可自由混搭），安检全项通过后解锁装甲门。
      </p>

      {/* Block 1: Interaction Mode + Passive/On-demand Mic + Optional User Gaze Camera */}
      <section className="gate-block">
        <div className="gate-block-title">
          <strong>1. 交互模式与本地外设</strong>
          <div className="seg-pair">
            <button
              type="button"
              className={`seg-mini ${isVoiceMode ? 'active' : ''}`}
              disabled={entering}
              onClick={() => onSelectInteractionMode('voice')}
            >
              🎙 实时语音 + 文字
            </button>
            <button
              type="button"
              className={`seg-mini ${!isVoiceMode ? 'active' : ''}`}
              disabled={entering}
              onClick={() => onSelectInteractionMode('text')}
            >
              ⌨ 纯文字
            </button>
          </div>
        </div>

        <div className="gate-device-row">
          {isVoiceMode && (
            <>
              <button
                type="button"
                className={`mini-toggle-btn ${micPermission === 'granted' ? 'ok' : !micVerified ? 'err' : ''}`}
                disabled={micPermission === 'checking' || entering}
                onClick={onTestMicrophone}
              >
                {micPermission === 'granted'
                  ? '✓ 麦克风已通过'
                  : micPermission === 'denied'
                    ? '⚠ 重试麦克风授权'
                    : micPermission === 'checking'
                      ? '等待浏览器授权…'
                      : '🎙 检测并授权麦克风'}
              </button>
              {audioInputDevices.length > 0 && (
                <select
                  className="gate-mic-select"
                  value={selectedMicDeviceId}
                  disabled={entering}
                  onChange={(e) => onSelectMicDevice(e.target.value)}
                  aria-label="选择麦克风输入设备"
                >
                  <option value="">默认系统麦克风</option>
                  {audioInputDevices.map((d, idx) => (
                    <option key={d.deviceId || idx} value={d.deviceId}>
                      {d.label || `麦克风设备 #${idx + 1}`}
                    </option>
                  ))}
                </select>
              )}
            </>
          )}
          <label className="gate-checkbox-pill">
            <input
              type="checkbox"
              checked={gazeCameraEnabled}
              disabled={entering}
              onChange={(e) => onToggleGazeCamera(e.target.checked)}
            />
            <span>👁 本地视线追踪（可选）</span>
          </label>
          {gazeCameraEnabled && videoInputDevices.length > 0 && (
            <select
              className="gate-mic-select"
              value={selectedUserCamDeviceId}
              disabled={entering}
              onChange={(e) => onSelectUserCamDevice(e.target.value)}
              aria-label="选择用户前置摄像头"
            >
              <option value="">默认前置镜头（避开机器人三摄）</option>
              {videoInputDevices.map((d, idx) => (
                <option key={d.deviceId || idx} value={d.deviceId}>
                  {d.label || `摄像头 #${idx + 1}`}
                </option>
              ))}
            </select>
          )}
        </div>
      </section>

      {/* Block 2: Voice / Dialogue Model (Decoupled from VLM) */}
      <section className="gate-block">
        <div className="gate-block-title">
          <strong>2. 语音与对话模型（Voice · 实时听讲与调度）</strong>
          <div className="gate-title-actions">
            <button type="button" className="mini-toggle-btn" disabled={entering} onClick={onOpenSettings}>
              ⚙ 音色与高级设置 →
            </button>
          </div>
        </div>

        <div className="tier-grid-2">
          {VOICE_TIER_CATALOG.map((tier) => {
            const r = voiceReadiness[tier.id]
            const ready = isVoiceMode ? r.readyForVoice : r.readyForText
            const selected = settings.voice_tier === tier.id
            return (
              <button
                key={tier.id}
                type="button"
                disabled={entering}
                className={`tier-card ${selected ? 'selected' : ''}`}
                onClick={() => onSelectVoiceTier(tier.id)}
              >
                <div className="tier-card-top">
                  <span className="tier-name">{tier.title}</span>
                  <span className={`tier-pill ${ready ? 'ok' : 'warn'}`}>{ready ? '就绪' : tier.badge}</span>
                </div>
                <small className="tier-desc">{r.reasonZh}</small>
              </button>
            )
          })}
        </div>

        {/* Inline voice model sub-selector */}
        <div className="gate-inline-subrow">
          <span className="gate-sub-label">当前语音/对话模型</span>
          {settings.voice_tier === 'cloud_realtime' ? (
            <select
              className="gate-mic-select"
              disabled={entering}
              value={isVoiceMode ? settings.realtime_model : settings.openai_chat_model}
              onChange={(e) =>
                onSelectVoiceModel(
                  isVoiceMode ? { realtime_model: e.target.value } : { openai_chat_model: e.target.value },
                )
              }
            >
              {isVoiceMode ? (
                <>
                  <option value="gpt-realtime">gpt-realtime（旗舰推荐 · 音色 {settings.realtime_voice}）</option>
                  <option value="gpt-realtime-mini">gpt-realtime-mini（轻量省钱 · 音色 {settings.realtime_voice}）</option>
                </>
              ) : (
                <>
                  <option value="gpt-6.2-sol">gpt-6.2-sol（旗舰规划）</option>
                  <option value="gpt-6.2-astra">gpt-6.2-astra</option>
                  <option value="gpt-5.4">gpt-5.4（极速）</option>
                </>
              )}
            </select>
          ) : settings.voice_tier === 'gemini_live' ? (
            <select
              className="gate-mic-select"
              disabled={entering}
              value={settings.gemini_live_model}
              onChange={(e) => onSelectVoiceModel({ gemini_live_model: e.target.value })}
            >
              <option value="gemini-3.8-live">gemini-3.8-live（低延迟 · 音色 {settings.gemini_voice}）</option>
              <option value="gemini-3.8-live-extended-thinking">gemini-3.8-live-extended-thinking</option>
            </select>
          ) : (
            <span className="gate-sub-value">
              {selectedTierMeta.voiceEngineLabel}
            </span>
          )}
          {readyFallbackTier && (
            <button
              type="button"
              className="mini-toggle-btn ok"
              disabled={entering}
              onClick={() => onSelectVoiceTier(readyFallbackTier.id)}
            >
              一键切至就绪：{readyFallbackTier.title}
            </button>
          )}
        </div>
      </section>

      {/* Block 3: Independent VLM Vision Understanding Model (TOP + WRIST) */}
      <section className="gate-block gate-vlm-block">
        <div className="gate-block-title">
          <strong>3. VLM 视觉理解模型（TOP+WRIST 双摄识物 · 独立可选）</strong>
          <span className={`tier-pill ${vlmStackOk ? 'ok' : 'warn'}`}>
            {vlmStackOk ? `✓ ${selectedVlmMeta.title} 就绪` : selectedVlmReadiness.reasonZh}
          </span>
        </div>

        <div className="vlm-provider-pills">
          {VLM_PROVIDER_CATALOG.map((vp) => {
            const vr = vlmReadiness[vp.id]
            const selected = settings.vlm.backend === vp.id
            return (
              <button
                key={vp.id}
                type="button"
                disabled={entering}
                className={`vlm-chip-btn ${selected ? 'selected' : ''}`}
                onClick={() => onSelectVlmBackend(vp.id)}
              >
                <span>{vp.title}</span>
                <em className={`vlm-dot ${vr.ready ? 'ok' : 'warn'}`} />
              </button>
            )
          })}
        </div>

        <div className="gate-inline-subrow">
          <span className="gate-sub-label">视觉模型</span>
          <select
            className="gate-mic-select"
            disabled={entering}
            value={activeVlmModel}
            onChange={(e) => onSelectVlmBackend(settings.vlm.backend, e.target.value)}
            aria-label="选择 VLM 双摄视觉理解模型"
          >
            {selectedVlmMeta.models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
            {!selectedVlmMeta.models.some((m) => m.id === activeVlmModel) && (
              <option value={activeVlmModel}>{activeVlmModel}</option>
            )}
          </select>
          <span className="gate-sub-chip">
            TOP:{settings.vlm.detail ?? 'high'} · {settings.vlm.max_image_dim}px
          </span>
          {readyFallbackVlm && (
            <button
              type="button"
              className="mini-toggle-btn ok"
              disabled={entering}
              onClick={() => onSelectVlmBackend(readyFallbackVlm.id)}
            >
              一键切至 {readyFallbackVlm.title}
            </button>
          )}
        </div>
      </section>

      {/* Inline Quick API Key Paste + CLI Hints when dependencies are missing */}
      {(missingKeyProviders.size > 0 || needsLocalSherpaCli || needsOllamaCli) && (
        <section className="gate-block gate-quickfix-box">
          <div className="gate-block-title">
            <strong>⚡ 快速修复缺失依赖</strong>
            <button type="button" className="mini-toggle-btn" disabled={entering} onClick={onOpenKeyModal}>
              🔑 完整密钥管理
            </button>
          </div>
          {Array.from(missingKeyProviders).map((prov) => (
            <div key={prov} className="inline-key-row">
              <span className="inline-key-label">{prov.toUpperCase()} Key</span>
              <input
                type="password"
                placeholder={`粘贴 ${prov.toUpperCase()}_API_KEY（仅写入本机 0600 密钥库）`}
                value={inlineKeyDrafts[prov] ?? ''}
                disabled={savingInlineKey === prov}
                onChange={(e) => setInlineKeyDrafts((prev) => ({ ...prev, [prov]: e.target.value }))}
              />
              <button
                type="button"
                className="mini-toggle-btn ok"
                disabled={savingInlineKey === prov || !(inlineKeyDrafts[prov] ?? '').trim()}
                onClick={() => void handleSaveInlineKey(prov)}
              >
                {savingInlineKey === prov ? '保存中…' : '保存'}
              </button>
            </div>
          ))}
          {inlineKeyErr && <div className="gate-check-hint">{inlineKeyErr}</div>}
          {needsLocalSherpaCli && (
            <div className="cli-hint-row">
              本机语音模型缺失：请在项目根运行 <code>make download-models</code>（或切回云端语音/纯文字）
            </div>
          )}
          {needsOllamaCli && (
            <div className="cli-hint-row">
              本机 Ollama 离线：请先运行 <code>ollama serve</code> 并确认已拉取对应模型
            </div>
          )}
        </section>
      )}

      {/* Block 4: System-1 VLA Policy Selector & Pre-Connect 3-Model Comparison */}
      <section className="gate-block">
        <div className="gate-block-title">
          <strong>4. System-1 VLA 策略模型（SmolVLA V2 / π₀.₅ V2 / GR00T N1.7 V2）</strong>
          <div className="gate-title-actions">
            <button
              type="button"
              className="mini-toggle-btn ok"
              disabled={entering}
              onClick={onOpenCompareModal}
              title="无需接真机，直接打开三模型直出对比测试弹窗（支持 V2 Dev 样本与实时双摄）"
            >
              ⚖️ 三模型对比测试
            </button>
          </div>
        </div>
        <div className="gate-check-hint" style={{ marginTop: '-2px', marginBottom: '6px' }}>
          注：卡片标签反映离线 192 帧基准评测结果（非启动报错）；本地权重就绪即可切换与测试。
        </div>
        <div className="gate-policy-grid">
          {policies.map((pol) => {
            const selected = settings.robot.policy_id === pol.id
            const badge = getPolicyGateBadge(pol, false)
            const vram = (pol.estimated_vram_gb ?? pol.vram_estimate_gb).toFixed(1)
            return (
              <button
                key={pol.id}
                type="button"
                className={`tier-card gate-policy-card ${selected ? 'selected' : ''}`}
                style={{ borderColor: selected ? getPolicyColor(pol.family) : undefined }}
                disabled={entering || switchingPolicyId !== null || !pol.weights_present}
                onClick={() => onSelectPolicy(pol.id)}
              >
                <div className="tier-card-top">
                  <span className="tier-name">{getPolicyShortName(pol)}</span>
                  <span className={`tier-pill ${badge.tone === 'pass' ? 'ok' : 'warn'}`} title={badge.title}>
                    {switchingPolicyId === pol.id ? '切换中…' : badge.text}
                  </span>
                </div>
                <small className="tier-desc">
                  {pol.weights_present ? '✓ 本地权重就绪' : '⚠ 未下载'} · {vram} GB · H={pol.chunk_size ?? 50}
                </small>
              </button>
            )
          })}
        </div>
        {policySwitchError && <div className="gate-check-hint">{policySwitchError}</div>}
      </section>

      {/* Block 5: Combined Plan + VLM + Mic + Cameras + Motors Gate Checklist */}
      <section className="gate-block">
        <div className="gate-block-title">
          <strong>
            5. 入场综合安检 ({configCheck ? `${passedCheckCount}/${totalCheckCount}` : '…'})
          </strong>
          <div className="gate-title-actions">
            <button type="button" className="mini-toggle-btn" disabled={entering} onClick={onOpenKeyModal}>
              🔑 密钥
            </button>
            <button
              type="button"
              className="mini-toggle-btn"
              disabled={checkingConfig || entering}
              onClick={onRecheckConfig}
            >
              {checkingConfig ? '核验中…' : '🔄 重新检测'}
            </button>
          </div>
        </div>

        <div className="gate-checklist">
          {/* Mandatory Voice/Dialogue Stack Row */}
          <div className={`gate-check-row ${voiceStackOk ? 'pass' : 'fail'}`}>
            <span className="gate-check-icon">{voiceStackOk ? '✓' : '✕'}</span>
            <div className="gate-check-copy">
              <div className="gate-check-label">
                <span>语音/对话模型：{selectedTierMeta.title}</span>
              </div>
              <small className={voiceStackOk ? 'gate-check-sub' : 'gate-check-hint'}>{selectedTierReadiness.reasonZh}</small>
            </div>
          </div>

          {/* Mandatory Independent VLM Vision Row */}
          <div className={`gate-check-row ${vlmStackOk ? 'pass' : 'fail'}`}>
            <span className="gate-check-icon">{vlmStackOk ? '✓' : '✕'}</span>
            <div className="gate-check-copy">
              <div className="gate-check-label">
                <span>VLM 双摄视觉理解：{selectedVlmMeta.title} · {activeVlmModel}</span>
              </div>
              <small className={vlmStackOk ? 'gate-check-sub' : 'gate-check-hint'}>{selectedVlmReadiness.reasonZh}</small>
            </div>
          </div>

          {/* Mandatory Browser Microphone Check at Gate when Voice Mode is Selected */}
          {isVoiceMode && (
            <div className={`gate-check-row ${micVerified ? 'pass' : 'fail'}`}>
              <span className="gate-check-icon">{micVerified ? '✓' : '✕'}</span>
              <div className="gate-check-copy">
                <div className="gate-check-label">
                  <span>麦克风实机收音授权（语音方案必检）</span>
                </div>
                <small className={micVerified ? 'gate-check-sub' : 'gate-check-hint'}>{micCheckSummary}</small>
              </div>
            </div>
          )}

          {allItems.length === 0 ? (
            <div className="gate-check-row pending">正在读取 /api/config/check 实机核验结果…</div>
          ) : (
            allItems.map((item) => (
              <div
                key={item.key}
                className={`gate-check-row ${item.ok ? 'pass' : item.required ? 'fail' : 'opt'}`}
              >
                <span className="gate-check-icon">{item.ok ? '✓' : item.required ? '✕' : '•'}</span>
                <div className="gate-check-copy">
                  <div className="gate-check-label">
                    <span>{item.label_zh}</span>
                    {!item.required && <em className="opt-tag">可选</em>}
                  </div>
                  {item.current_value && (
                    <small className={item.ok ? 'gate-check-sub' : 'gate-check-hint'}>{item.current_value}</small>
                  )}
                  {!item.ok && item.fix_hint_zh && <small className="gate-check-hint">{item.fix_hint_zh}</small>}
                </div>
              </div>
            ))
          )}
        </div>

        {!hardwarePass && failedItems.length > 0 && (
          <div className="gate-blocker-note">
            当前存在 {failedItems.length} 项必检未通过，装甲闸门保持锁定。
          </div>
        )}
        {enterError && <div className="gate-blocker-note">{enterError}</div>}
      </section>

      {/* Primary CTA */}
      <div className="cyber-gate-actions">
        <button
          type="button"
          className={`primary-cyber-btn ${canEnter ? 'pass-ready' : ''}`}
          disabled={!canEnter || entering || checkingConfig}
          onClick={onEnterWorkshop}
        >
          {primaryBtnLabel}
        </button>
      </div>
    </aside>
  )
}
