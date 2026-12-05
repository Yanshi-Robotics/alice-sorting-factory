import { useEffect, useMemo, useState } from 'react'
import {
  evaluateAllVlmBackendsReadiness,
  evaluateAllVoiceTiersReadiness,
  getVlmProviderMeta,
  resolveActivePipeline,
  resolveActiveVlmModel,
  VLM_PROVIDER_CATALOG,
  VOICE_TIER_CATALOG,
  type VlmBackendKind,
} from '../../core/pipelineSummary'
import type {
  AppRuntimeSettings,
  HealthStatus,
  InteractionMode,
  LanguageMode,
  LocalTtsEngine,
  ManifestPolicyInfo,
  MemoryMode,
  ProactiveMode,
  RealtimeBillingSummary,
  RealtimeTransport,
  RecordingConfigSettings,
  RenderQuality,
  RunStorageSummary,
  VoiceLatencyTelemetry,
  VoicesCatalogResponse,
  VoiceTestOptions,
  VoiceTier,
} from '../../types/factory'

export type SettingsTab = 'voice_vlm' | 'pipeline' | 'recording' | 'visual' | 'hardware'

export interface FactorySettingsModalProps {
  open: boolean
  initialTab?: SettingsTab
  settings: AppRuntimeSettings
  health: HealthStatus | null
  voicesCatalog: VoicesCatalogResponse | null
  billing: RealtimeBillingSummary | null
  telemetry: VoiceLatencyTelemetry | null
  micLevel: number
  audioInputDevices: readonly MediaDeviceInfo[]
  videoInputDevices: readonly MediaDeviceInfo[]
  selectedMicDeviceId: string
  selectedUserCamDeviceId: string
  gazeCameraEnabled: boolean
  testingVoice: boolean
  activeRunId?: string | null
  videoRecordingActive?: boolean
  switchingPolicyId?: string | null
  onToggleLiveVideo?: (enabled: boolean) => Promise<void> | void
  onHotSwitchPolicy?: (policyId: string) => Promise<void> | void
  onOpenCompareModal?: () => void
  onClose: () => void
  onSaveSettings: (next: AppRuntimeSettings) => Promise<string | null>
  onTestVoice: (opts?: VoiceTestOptions) => Promise<void>
  onSelectMicDevice: (deviceId: string) => void
  onSelectUserCamDevice: (deviceId: string) => void
  onToggleGazeCamera: (enabled: boolean) => void
  onOpenKeyModal: () => void
}

const DEFAULT_RECORDING: RecordingConfigSettings = {
  video_enabled: true,
  render_composite: true,
  video_fps: 10,
  video_max_runs: 15,
  video_max_total_gb: 5.0,
  record_audio: true,
}

function cloneSettings(s: AppRuntimeSettings): AppRuntimeSettings {
  return {
    ...s,
    startup: { ...s.startup },
    ollama: { ...s.ollama },
    vlm: { ...s.vlm },
    system2: { ...(s.system2 ?? {}) },
    cameras: { ...s.cameras },
    robot: { ...s.robot },
    recording: { ...DEFAULT_RECORDING, ...(s.recording ?? {}) },
  }
}

export function FactorySettingsModal({
  open,
  initialTab,
  settings,
  health,
  voicesCatalog,
  billing,
  telemetry,
  micLevel,
  audioInputDevices,
  videoInputDevices,
  selectedMicDeviceId,
  selectedUserCamDeviceId,
  gazeCameraEnabled,
  testingVoice,
  activeRunId,
  videoRecordingActive,
  switchingPolicyId,
  onToggleLiveVideo,
  onHotSwitchPolicy,
  onOpenCompareModal,
  onClose,
  onSaveSettings,
  onTestVoice,
  onSelectMicDevice,
  onSelectUserCamDevice,
  onToggleGazeCamera,
  onOpenKeyModal,
}: FactorySettingsModalProps) {
  const [tab, setTab] = useState<SettingsTab>(initialTab ?? 'voice_vlm')
  const [draft, setDraft] = useState<AppRuntimeSettings>(() => cloneSettings(settings))
  const [saving, setSaving] = useState(false)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [auditioningId, setAuditioningId] = useState<string | null>(null)
  const [runStorage, setRunStorage] = useState<RunStorageSummary | null>(null)
  const [togglingLiveVideo, setTogglingLiveVideo] = useState(false)
  const [manifestPolicies, setManifestPolicies] = useState<ManifestPolicyInfo[]>([])

  useEffect(() => {
    if (open) {
      setDraft(cloneSettings(settings))
      setSaveError(null)
      if (initialTab) setTab(initialTab)
      let active = true
      void fetch('/api/vla/policies')
        .then((r) => (r.ok ? r.json() : null))
        .then((d: { policies?: ManifestPolicyInfo[] } | null) => {
          if (active && Array.isArray(d?.policies)) {
            setManifestPolicies(d.policies)
          }
        })
        .catch(() => {})
      return () => {
        active = false
      }
    }
  }, [open, settings, initialTab])

  useEffect(() => {
    if (!open || tab !== 'recording') return
    let active = true
    void fetch('/api/runs/current')
      .then((r) => (r.ok ? r.json() : null))
      .then((d: { storage?: RunStorageSummary } | null) => {
        if (active && d?.storage) setRunStorage(d.storage)
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [open, tab, videoRecordingActive])

  const isDirty = useMemo(() => JSON.stringify(draft) !== JSON.stringify(cloneSettings(settings)), [draft, settings])

  if (!open) return null

  const draftRec: RecordingConfigSettings = { ...DEFAULT_RECORDING, ...(draft.recording ?? {}) }
  const updateRecording = (patch: Partial<RecordingConfigSettings>) => {
    setDraft((p) => ({
      ...p,
      recording: { ...DEFAULT_RECORDING, ...(p.recording ?? {}), ...patch },
    }))
  }

  const voiceReadiness = evaluateAllVoiceTiersReadiness(health)
  const vlmReadiness = evaluateAllVlmBackendsReadiness(health)
  const isVoiceMode = draft.interaction_mode === 'voice'
  const draftVoiceReady = isVoiceMode
    ? voiceReadiness[draft.voice_tier].readyForVoice
    : voiceReadiness[draft.voice_tier].readyForText
  const draftVlmReady = vlmReadiness[draft.vlm.backend].ready
  const canSave = !saving && draftVoiceReady && draftVlmReady

  const draftVlmMeta = getVlmProviderMeta(draft.vlm.backend)
  const draftVlmModel = resolveActiveVlmModel(draft)
  const pipeline = resolveActivePipeline(draft, health)
  const backendPipe = health?.active_pipeline

  const realtimeVoices = voicesCatalog?.realtime_voices ?? [
    { id: 'marin', label: 'Marin · 干脆利落（默认推荐）', gender: 'female', recommended: true },
    { id: 'shimmer', label: 'Shimmer · 灵动清亮', gender: 'female' },
    { id: 'coral', label: 'Coral · 温暖俏皮', gender: 'female' },
    { id: 'sage', label: 'Sage · 温柔知性', gender: 'female' },
    { id: 'ballad', label: 'Ballad · 故事感', gender: 'female' },
    { id: 'alloy', label: 'Alloy · 中性平衡', gender: 'neutral' },
    { id: 'verse', label: 'Verse · 磁性男声', gender: 'male' },
    { id: 'cedar', label: 'Cedar · 沉稳男声', gender: 'male' },
  ]
  const femaleRealtimeVoices = realtimeVoices.filter((v) => !v.gender || v.gender === 'female')
  const otherRealtimeVoices = realtimeVoices.filter((v) => v.gender && v.gender !== 'female')

  const geminiVoices = voicesCatalog?.gemini_voices ?? [
    { id: 'Kore', label: 'Kore · 干脆利落（默认推荐）', gender: 'female', recommended: true },
    { id: 'Aoede', label: 'Aoede · 轻快灵动', gender: 'female' },
    { id: 'Zephyr', label: 'Zephyr · 清亮元气', gender: 'female' },
    { id: 'Leda', label: 'Leda · 甜美青春', gender: 'female' },
    { id: 'Sulafat', label: 'Sulafat · 温暖柔和', gender: 'female' },
    { id: 'Puck', label: 'Puck · 轻快男声', gender: 'male' },
  ]

  const kokoroVoices = voicesCatalog?.kokoro_voices ?? [
    { id: 'zf_099', speaker_id: 57, label: '绯夜 · 干练松弛（推荐 #57）', recommended: true },
    { id: 'zf_077', speaker_id: 44, label: '星澄 · 清透元气 (#44)' },
    { id: 'zf_074', speaker_id: 41, label: '清羽 · 轻快俏皮 (#41)' },
    { id: 'zf_018', speaker_id: 12, label: '夜璃 · 温柔知性 (#12)' },
  ]

  const updateDraftVlmBackend = (backend: VlmBackendKind, model?: string) => {
    setDraft((prev) => {
      const next = cloneSettings(prev)
      next.ai_provider = backend
      next.vlm.backend = backend
      const targetModel = model ?? getVlmProviderMeta(backend).models[0]?.id
      if (model) {
        if (backend === 'openai') {
          next.vlm.openai_model = model
          next.openai_chat_model = model
        } else if (backend === 'gemini') {
          next.vlm.gemini_model = model
          next.gemini_chat_model = model
        } else if (backend === 'deepseek') {
          next.vlm.deepseek_model = model
          next.hybrid_llm_provider = 'deepseek'
          next.hybrid_llm_model = model
        } else {
          next.ollama.vlm_model = model
          next.ollama.chat_model = model
        }
      } else if (targetModel) {
        if (backend === 'openai' && !next.vlm.openai_model) next.vlm.openai_model = targetModel
        else if (backend === 'gemini' && !next.vlm.gemini_model) next.vlm.gemini_model = targetModel
        else if (backend === 'deepseek' && !next.vlm.deepseek_model) next.vlm.deepseek_model = targetModel
        else if (backend === 'ollama' && !next.ollama.vlm_model) {
          next.ollama.vlm_model = targetModel
          next.ollama.chat_model = targetModel
        }
      }
      if (backend === 'ollama') {
        next.ollama.num_gpu = 'auto'
        next.ollama.keep_alive = '30m'
        next.ollama.temperature = 0.0
      }
      return next
    })
  }

  const runAudition = async (key: string, opts: VoiceTestOptions) => {
    setAuditioningId(key)
    try {
      await onTestVoice({
        language: draft.language,
        ...opts,
      })
    } finally {
      setAuditioningId(null)
    }
  }

  const handleBackdropClick = () => {
    if (isDirty) {
      setSaveError('存在未保存的草稿更改：请点击底部「保存设置」应用，或点击「取消」放弃。')
      return
    }
    onClose()
  }

  const handleSave = async () => {
    setSaving(true)
    setSaveError(null)
    try {
      const err = await onSaveSettings(draft)
      if (err) {
        setSaveError(err)
      } else {
        onClose()
      }
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="factory-modal-backdrop" onMouseDown={handleBackdropClick}>
      <div
        className="factory-settings-modal wide"
        role="dialog"
        aria-modal="true"
        aria-label="Alice 分拣工厂设置中心"
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="settings-modal-hd">
          <div>
            <div className="settings-title-line">
              <strong>⚙ Alice 赛博分拣工厂 · 设置中心</strong>
              {isDirty && <span className="draft-dirty-badge">未保存更改</span>}
            </div>
            <div className="settings-modal-sub">
              单源同步 <code>config/config.yaml</code> · 语音：{pipeline.tierTitle} · 视觉 VLM：{draftVlmMeta.title} ({draftVlmModel})
            </div>
          </div>
          <button type="button" className="mini-toggle-btn" onClick={onClose}>
            ✕ 关闭
          </button>
        </div>

        <div className="settings-modal-body">
          <nav className="settings-sidebar" aria-label="设置分类">
            <button
              type="button"
              className={`settings-nav-item ${tab === 'voice_vlm' ? 'active' : ''}`}
              onClick={() => setTab('voice_vlm')}
            >
              🎙 语音、音色与 VLM
            </button>
            <button
              type="button"
              className={`settings-nav-item ${tab === 'pipeline' ? 'active' : ''}`}
              onClick={() => setTab('pipeline')}
            >
              📡 运行链路、显存与延迟
            </button>
            <button
              type="button"
              className={`settings-nav-item ${tab === 'recording' ? 'active' : ''}`}
              onClick={() => setTab('recording')}
            >
              🎥 运行录档与录像
            </button>
            <button
              type="button"
              className={`settings-nav-item ${tab === 'visual' ? 'active' : ''}`}
              onClick={() => setTab('visual')}
            >
              👁 画质与视线镜头
            </button>
            <button
              type="button"
              className={`settings-nav-item ${tab === 'hardware' ? 'active' : ''}`}
              onClick={() => setTab('hardware')}
            >
              🔑 密钥、代理与预算
            </button>
          </nav>

          <div className="settings-content">
            {tab === 'voice_vlm' && (
              <div className="settings-pane">
                {/* Section A: Interaction Mode & Voice Tier */}
                <div className="settings-section-card">
                  <div className="settings-section-hd">A. 实时语音薄前端（听/说/闲聊 · 严禁直接控臂或看图）</div>
                  <div className="settings-row">
                    <label>交互模式</label>
                    <div className="seg-pair">
                      {(['voice', 'text'] as InteractionMode[]).map((m) => (
                        <button
                          key={m}
                          type="button"
                          className={`seg-mini ${draft.interaction_mode === m ? 'active' : ''}`}
                          onClick={() => setDraft((p) => ({ ...p, interaction_mode: m }))}
                        >
                          {m === 'voice' ? '🎙 语音 + 文字' : '⌨ 纯文字'}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="tier-grid-2">
                    {VOICE_TIER_CATALOG.map((t) => {
                      const r = voiceReadiness[t.id]
                      const ready = isVoiceMode ? r.readyForVoice : r.readyForText
                      const selected = draft.voice_tier === t.id
                      return (
                        <button
                          key={t.id}
                          type="button"
                          className={`tier-card ${selected ? 'selected' : ''}`}
                          onClick={() => setDraft((p) => ({ ...p, voice_tier: t.id as VoiceTier }))}
                        >
                          <div className="tier-card-top">
                            <span className="tier-name">{t.title}</span>
                            <span className={`tier-pill ${ready ? 'ok' : 'warn'}`}>{ready ? '就绪' : t.badge}</span>
                          </div>
                          <small className="tier-desc">{r.reasonZh}</small>
                        </button>
                      )
                    })}
                  </div>

                  {/* Per-tier model & transport selectors */}
                  {draft.voice_tier === 'cloud_realtime' && (
                    <div className="settings-grid-2">
                      <div className="settings-field">
                        <label>OpenAI Realtime 语音模型</label>
                        <select
                          className="settings-select"
                          value={draft.realtime_model}
                          onChange={(e) => setDraft((p) => ({ ...p, realtime_model: e.target.value }))}
                        >
                          <option value="gpt-realtime">gpt-realtime（旗舰推荐）</option>
                          <option value="gpt-realtime-mini">gpt-realtime-mini（轻量省钱）</option>
                        </select>
                      </div>
                      <div className="settings-field">
                        <label>传输模式</label>
                        <select
                          className="settings-select"
                          value={draft.realtime_transport}
                          onChange={(e) =>
                            setDraft((p) => ({ ...p, realtime_transport: e.target.value as RealtimeTransport }))
                          }
                        >
                          <option value="auto">自动（WebRTC 优先 / WS 容灾）</option>
                          <option value="webrtc">仅 WebRTC 直连</option>
                          <option value="ws_relay">仅后端 WS 中继</option>
                        </select>
                      </div>
                      <div className="settings-field">
                        <label>纯文字对话模型</label>
                        <select
                          className="settings-select"
                          value={draft.openai_chat_model}
                          onChange={(e) => setDraft((p) => ({ ...p, openai_chat_model: e.target.value }))}
                        >
                          <option value="gpt-6.2-sol">gpt-6.2-sol</option>
                          <option value="gpt-6.2-astra">gpt-6.2-astra</option>
                          <option value="gpt-5.4">gpt-5.4</option>
                        </select>
                      </div>
                    </div>
                  )}

                  {draft.voice_tier === 'gemini_live' && (
                    <div className="settings-grid-2">
                      <div className="settings-field">
                        <label>Gemini Live 模型</label>
                        <select
                          className="settings-select"
                          value={draft.gemini_live_model}
                          onChange={(e) => setDraft((p) => ({ ...p, gemini_live_model: e.target.value }))}
                        >
                          <option value="gemini-3.8-live">gemini-3.8-live（低延迟推荐）</option>
                          <option value="gemini-3.8-live-extended-thinking">gemini-3.8-live-extended-thinking</option>
                        </select>
                      </div>
                      <div className="settings-field">
                        <label>文字对话模型</label>
                        <input
                          className="settings-input"
                          value={draft.gemini_chat_model}
                          onChange={(e) => setDraft((p) => ({ ...p, gemini_chat_model: e.target.value }))}
                        />
                      </div>
                    </div>
                  )}

                  {draft.voice_tier === 'hybrid_balanced' && (
                    <div className="settings-field">
                      <label>DeepSeek 对话模型</label>
                      <select
                        className="settings-select"
                        value={draft.hybrid_llm_model}
                        onChange={(e) => setDraft((p) => ({ ...p, hybrid_llm_model: e.target.value }))}
                      >
                        <option value="deepseek-flash">deepseek-flash（多模态推荐）</option>
                        <option value="deepseek-chat">deepseek-chat（纯文本）</option>
                      </select>
                    </div>
                  )}

                  {draft.voice_tier === 'local_offline' && (
                    <div className="settings-field">
                      <label>Ollama 本机对话模型</label>
                      <input
                        className="settings-input"
                        value={draft.ollama.chat_model}
                        onChange={(e) =>
                          setDraft((p) => ({ ...p, ollama: { ...p.ollama, chat_model: e.target.value } }))
                        }
                      />
                    </div>
                  )}
                </div>

                {/* Section B: Unified VLM System-2 ReAct Orchestrator & Dual-Cam Vision */}
                <div className="settings-section-card vlm-accent">
                  <div className="settings-section-hd">
                    <span>B. VLM 唯一具身 ReAct 编排与双摄视觉大脑（System-2 + TOP/WRIST）</span>
                    <span className={`tier-pill ${draftVlmReady ? 'ok' : 'warn'}`}>
                      {draftVlmReady ? '✓ 已就绪' : vlmReadiness[draft.vlm.backend].reasonZh}
                    </span>
                  </div>

                  <div className="vlm-provider-pills">
                    {VLM_PROVIDER_CATALOG.map((vp) => {
                      const vr = vlmReadiness[vp.id]
                      return (
                        <button
                          key={vp.id}
                          type="button"
                          className={`vlm-chip-btn ${draft.vlm.backend === vp.id ? 'selected' : ''}`}
                          onClick={() => updateDraftVlmBackend(vp.id)}
                        >
                          <span>{vp.title}</span>
                          <em className={`vlm-dot ${vr.ready ? 'ok' : 'warn'}`} />
                        </button>
                      )
                    })}
                  </div>

                  <div className="settings-grid-2">
                    <div className="settings-field">
                      <label>VLM 模型</label>
                      <select
                        className="settings-select"
                        value={draftVlmModel}
                        onChange={(e) => updateDraftVlmBackend(draft.vlm.backend, e.target.value)}
                      >
                        {draftVlmMeta.models.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label}
                          </option>
                        ))}
                        {!draftVlmMeta.models.some((m) => m.id === draftVlmModel) && (
                          <option value={draftVlmModel}>{draftVlmModel}</option>
                        )}
                      </select>
                    </div>

                    <div className="settings-field">
                      <label>TOP 俯视图像分辨率上限</label>
                      <select
                        className="settings-select"
                        value={String(draft.vlm.max_image_dim)}
                        onChange={(e) =>
                          setDraft((p) => ({
                            ...p,
                            vlm: { ...p.vlm, max_image_dim: Number.parseInt(e.target.value, 10) },
                          }))
                        }
                      >
                        <option value="448">448 px（本地 4B 极速推荐）</option>
                        <option value="640">640 px（最快）</option>
                        <option value="768">768 px（推荐平衡）</option>
                        <option value="1024">1024 px（最高细节）</option>
                      </select>
                    </div>

                    <div className="settings-field">
                      <label>安全监督等级（Tier-2A 手部哨兵 & L1 碰撞门槛）</label>
                      <select
                        className="settings-select"
                        value={draft.system2?.safety_level ?? 'balanced'}
                        onChange={(e) => {
                          const lvl = e.target.value as 'relaxed' | 'balanced' | 'strict' | 'paranoid'
                          const handAct = lvl === 'relaxed' ? 'warn_only' : lvl === 'paranoid' ? 'estop' : 'pause_hold'
                          setDraft((p) => ({
                            ...p,
                            system2: {
                              ...(p.system2 ?? {}),
                              safety_level: lvl,
                              human_intrusion_action: handAct,
                            },
                          }))
                        }}
                      >
                        <option value="relaxed">宽松 · 演示（人手仅告警不打断，仅严重过载锁止）</option>
                        <option value="balanced">平衡 · 推荐（排除暖光臂与静态零食，真手安全回垫）</option>
                        <option value="strict">严格 · 护栏（2 帧快响人手入侵，更低过载门槛）</option>
                        <option value="paranoid">最高警觉 · 急停级（人手/异常即硬件急停锁位）</option>
                      </select>
                    </div>

                    <div className="settings-field">
                      <label>上下文记忆模式（v2.0.1 无状态日志检索默认）</label>
                      <select
                        className="settings-select"
                        value={draft.system2?.memory_mode ?? 'stateless_logs'}
                        onChange={(e) => {
                          const nextMode = e.target.value as MemoryMode
                          setDraft((p) => ({
                            ...p,
                            system2: {
                              ...(p.system2 ?? {}),
                              memory_mode: nextMode,
                            },
                          }))
                        }}
                      >
                        <option value="stateless_logs">无状态 + 按需查日志（默认推荐 · 最低显存/最高规则服从）</option>
                        <option value="rolling_compact">滚动压缩摘要（保留近期 2 轮 + 确定性摘要）</option>
                        <option value="full_with_auto_compact">完整历史 + 阈值自动压缩（75% 软阈值 / 88% 硬阈值）</option>
                      </select>
                    </div>

                    {draft.vlm.backend === 'ollama' && (
                      <>
                        <div className="settings-field">
                          <label>Ollama 上下文窗口 (num_ctx)</label>
                          <select
                            className="settings-select"
                            value={String(draft.ollama.num_ctx ?? 8192)}
                            onChange={(e) =>
                              setDraft((p) => ({
                                ...p,
                                ollama: {
                                  ...p.ollama,
                                  num_ctx: Number.parseInt(e.target.value, 10) || 8192,
                                },
                              }))
                            }
                          >
                            <option value="4096">4K (4096 · 极省显存)</option>
                            <option value="8192">8K (8192 · 16 GB 推荐)</option>
                            <option value="16384">16K (16384 · 16 GB 安全上限)</option>
                            <option value="32768">32K (32768 · 需 ≥24 GB VRAM)</option>
                            <option value="65536">64K (65536 · 大显存)</option>
                            <option value="131072">128K (131072 · 超大显存)</option>
                            <option value="262144">256K (262144 · 满窗模式)</option>
                          </select>
                        </div>
                        <div className="settings-field">
                          <label className="settings-check-label">
                            <input
                              type="checkbox"
                              checked={draft.ollama.auto_clamp_num_ctx !== false}
                              onChange={(e) =>
                                setDraft((p) => ({
                                  ...p,
                                  ollama: { ...p.ollama, auto_clamp_num_ctx: e.target.checked },
                                }))
                              }
                            />
                            <span>启用 16 GB 显存自动护栏（防 KV Cache 挤爆 Pi0.5/VLA）</span>
                          </label>
                        </div>
                      </>
                    )}

                    {draft.vlm.backend === 'openai' && (
                      <>
                        <div className="settings-field">
                          <label>OpenAI TOP 图像细节</label>
                          <select
                            className="settings-select"
                            value={draft.vlm.detail ?? 'high'}
                            onChange={(e) =>
                              setDraft((p) => ({
                                ...p,
                                vlm: { ...p.vlm, detail: e.target.value as 'low' | 'auto' | 'high' },
                              }))
                            }
                          >
                            <option value="high">high（推荐 · 防三仓边界抖动）</option>
                            <option value="auto">auto</option>
                            <option value="low">low（最快省钱）</option>
                          </select>
                        </div>
                        <div className="settings-field">
                          <label>OpenAI VLM 推理深度</label>
                          <select
                            className="settings-select"
                            value={draft.vlm.reasoning_effort ?? 'low'}
                            onChange={(e) =>
                              setDraft((p) => ({
                                ...p,
                                vlm: {
                                  ...p.vlm,
                                  reasoning_effort: e.target.value as 'none' | 'low' | 'medium' | 'high',
                                },
                              }))
                            }
                          >
                            <option value="low">low（推荐）</option>
                            <option value="medium">medium</option>
                            <option value="none">none（仅 gpt-5.4）</option>
                          </select>
                        </div>
                      </>
                    )}
                  </div>
                </div>

                {/* Section C: Per-Voice Audition Cards + Kokoro Speed/Pitch */}
                <div className="settings-section-card">
                  <div className="settings-section-hd">C. Alice 音色选择与草稿即时试听</div>

                  {draft.voice_tier === 'cloud_realtime' && (
                    <>
                      <div className="voice-card-grid">
                        {femaleRealtimeVoices.map((v) => {
                          const active = draft.realtime_voice === v.id
                          return (
                            <div key={v.id} className={`voice-choice-card ${active ? 'selected' : ''}`}>
                              <span className="voice-choice-name">{v.label}</span>
                              <div className="voice-choice-actions">
                                <button
                                  type="button"
                                  className="mini-toggle-btn"
                                  disabled={testingVoice}
                                  onClick={() =>
                                    void runAudition(v.id, {
                                      tier_override: 'cloud_realtime',
                                      engine: 'openai',
                                      voice: v.id,
                                    })
                                  }
                                >
                                  {auditioningId === v.id ? '播放中…' : '▶ 试听'}
                                </button>
                                <button
                                  type="button"
                                  className={`mini-toggle-btn ${active ? 'ok' : ''}`}
                                  onClick={() => setDraft((p) => ({ ...p, realtime_voice: v.id }))}
                                >
                                  {active ? '✓ 已选' : '选用'}
                                </button>
                              </div>
                            </div>
                          )
                        })}
                      </div>
                      {otherRealtimeVoices.length > 0 && (
                        <details className="voice-fold">
                          <summary>更多中性 / 男声选项 ({otherRealtimeVoices.length})</summary>
                          <div className="voice-card-grid">
                            {otherRealtimeVoices.map((v) => {
                              const active = draft.realtime_voice === v.id
                              return (
                                <div key={v.id} className={`voice-choice-card ${active ? 'selected' : ''}`}>
                                  <span className="voice-choice-name">{v.label}</span>
                                  <div className="voice-choice-actions">
                                    <button
                                      type="button"
                                      className="mini-toggle-btn"
                                      disabled={testingVoice}
                                      onClick={() =>
                                        void runAudition(v.id, {
                                          tier_override: 'cloud_realtime',
                                          engine: 'openai',
                                          voice: v.id,
                                        })
                                      }
                                    >
                                      {auditioningId === v.id ? '播放中…' : '▶ 试听'}
                                    </button>
                                    <button
                                      type="button"
                                      className={`mini-toggle-btn ${active ? 'ok' : ''}`}
                                      onClick={() => setDraft((p) => ({ ...p, realtime_voice: v.id }))}
                                    >
                                      {active ? '✓ 已选' : '选用'}
                                    </button>
                                  </div>
                                </div>
                              )
                            })}
                          </div>
                        </details>
                      )}
                    </>
                  )}

                  {draft.voice_tier === 'gemini_live' && (
                    <div className="voice-card-grid">
                      {geminiVoices.map((v) => {
                        const active = draft.gemini_voice === v.id
                        return (
                          <div key={v.id} className={`voice-choice-card ${active ? 'selected' : ''}`}>
                            <span className="voice-choice-name">{v.label}</span>
                            <div className="voice-choice-actions">
                              <button
                                type="button"
                                className="mini-toggle-btn"
                                disabled={testingVoice}
                                onClick={() =>
                                  void runAudition(v.id, {
                                    tier_override: 'gemini_live',
                                    engine: 'gemini',
                                    voice: v.id,
                                  })
                                }
                              >
                                {auditioningId === v.id ? '播放中…' : '▶ 试听'}
                              </button>
                              <button
                                type="button"
                                className={`mini-toggle-btn ${active ? 'ok' : ''}`}
                                onClick={() => setDraft((p) => ({ ...p, gemini_voice: v.id }))}
                              >
                                {active ? '✓ 已选' : '选用'}
                              </button>
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  )}

                  {(draft.voice_tier === 'hybrid_balanced' || draft.voice_tier === 'local_offline') && (
                    <>
                      <div className="settings-row">
                        <label>本地 CPU TTS 引擎 (0 GB VRAM)</label>
                        <select
                          className="settings-select"
                          value={draft.local_tts_engine}
                          onChange={(e) =>
                            setDraft((p) => ({ ...p, local_tts_engine: e.target.value as LocalTtsEngine }))
                          }
                        >
                          <option value="kokoro_v1_1">Kokoro v1.1（24 kHz 多音色推荐）</option>
                          <option value="matcha">Matcha zh-en（16 kHz 轻量备用）</option>
                        </select>
                      </div>
                      <div className="voice-card-grid">
                        {kokoroVoices.map((v) => {
                          const sid = v.speaker_id ?? Number.parseInt(v.id, 10)
                          const active = draft.kokoro_speaker_id === sid
                          return (
                            <div key={v.id} className={`voice-choice-card ${active ? 'selected' : ''}`}>
                              <span className="voice-choice-name">{v.label}</span>
                              <div className="voice-choice-actions">
                                <button
                                  type="button"
                                  className="mini-toggle-btn"
                                  disabled={testingVoice}
                                  onClick={() =>
                                    void runAudition(String(sid), {
                                      tier_override: draft.voice_tier,
                                      local_engine_override: draft.local_tts_engine,
                                      kokoro_speaker_id: sid,
                                      tts_speed: draft.tts_speed,
                                      tts_pitch_semitones: draft.tts_pitch_semitones,
                                    })
                                  }
                                >
                                  {auditioningId === String(sid) ? '播放中…' : '▶ 试听'}
                                </button>
                                <button
                                  type="button"
                                  className={`mini-toggle-btn ${active ? 'ok' : ''}`}
                                  onClick={() => setDraft((p) => ({ ...p, kokoro_speaker_id: sid }))}
                                >
                                  {active ? '✓ 已选' : '选用'}
                                </button>
                              </div>
                            </div>
                          )
                        })}
                      </div>
                      <div className="settings-grid-3">
                        <div className="settings-field">
                          <label>自定义 Speaker ID (3–57)：#{draft.kokoro_speaker_id}</label>
                          <input
                            type="range"
                            min={3}
                            max={57}
                            step={1}
                            value={draft.kokoro_speaker_id}
                            onChange={(e) =>
                              setDraft((p) => ({ ...p, kokoro_speaker_id: Number.parseInt(e.target.value, 10) }))
                            }
                          />
                        </div>
                        <div className="settings-field">
                          <label>语速：{draft.tts_speed.toFixed(2)}×</label>
                          <input
                            type="range"
                            min={0.8}
                            max={1.2}
                            step={0.02}
                            value={draft.tts_speed}
                            onChange={(e) =>
                              setDraft((p) => ({ ...p, tts_speed: Number.parseFloat(e.target.value) }))
                            }
                          />
                        </div>
                        <div className="settings-field">
                          <label>音调：{draft.tts_pitch_semitones >= 0 ? '+' : ''}{draft.tts_pitch_semitones.toFixed(1)} st</label>
                          <input
                            type="range"
                            min={-3}
                            max={3}
                            step={0.5}
                            value={draft.tts_pitch_semitones}
                            onChange={(e) =>
                              setDraft((p) => ({ ...p, tts_pitch_semitones: Number.parseFloat(e.target.value) }))
                            }
                          />
                        </div>
                      </div>
                    </>
                  )}
                </div>

                {/* Section D: Mic, Duplex, Language & Proactive Controls */}
                <div className="settings-section-card">
                  <div className="settings-section-hd">D. 麦克风、双工打断、语言锁与主动互动</div>

                  <div className="settings-row">
                    <label>麦克风输入设备</label>
                    <select
                      className="settings-select"
                      value={selectedMicDeviceId}
                      onChange={(e) => onSelectMicDevice(e.target.value)}
                    >
                      <option value="">默认系统麦克风</option>
                      {audioInputDevices.map((d, idx) => (
                        <option key={d.deviceId || idx} value={d.deviceId}>
                          {d.label || `麦克风设备 #${idx + 1}`}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="settings-row">
                    <label>实时收音电平（建议戴耳机防回声）</label>
                    <div className="mic-meter-track">
                      <div
                        className="mic-meter-fill"
                        style={{ width: `${Math.min(100, Math.round(micLevel * 280))}%` }}
                      />
                    </div>
                  </div>

                  <div className="settings-row">
                    <label>全双工随时插话（关闭则切为按住说话 PTT）</label>
                    <button
                      type="button"
                      className={`seg-mini ${draft.full_duplex ? 'active' : ''}`}
                      onClick={() => setDraft((p) => ({ ...p, full_duplex: !p.full_duplex }))}
                    >
                      {draft.full_duplex ? '✓ 全双工插话' : '🎙 按住说话 PTT'}
                    </button>
                  </div>

                  <div className="settings-row">
                    <label>打字输入时也朗读回复</label>
                    <button
                      type="button"
                      className={`seg-mini ${draft.speak_on_text ? 'active' : ''}`}
                      onClick={() => setDraft((p) => ({ ...p, speak_on_text: !p.speak_on_text }))}
                    >
                      {draft.speak_on_text ? '🔊 开启朗读' : '静音文字'}
                    </button>
                  </div>

                  <div className="settings-row">
                    <label>对话主语言锁定</label>
                    <div className="seg-pair">
                      {(['zh-CN', 'en-US', 'auto'] as LanguageMode[]).map((lang) => (
                        <button
                          key={lang}
                          type="button"
                          className={`seg-mini ${draft.language === lang ? 'active' : ''}`}
                          onClick={() => setDraft((p) => ({ ...p, language: lang }))}
                        >
                          {lang === 'zh-CN' ? '中文锁定' : lang === 'en-US' ? 'English Lock' : '自动'}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="settings-row">
                    <label>主动闲聊频率（仅无对话/无任务且完全静默 5s 后开启）</label>
                    <div className="seg-pair">
                      {(['off', 'gentle', 'lively'] as ProactiveMode[]).map((pm) => (
                        <button
                          key={pm}
                          type="button"
                          className={`seg-mini ${draft.proactive_mode === pm ? 'active' : ''}`}
                          onClick={() => setDraft((p) => ({ ...p, proactive_mode: pm }))}
                        >
                          {pm === 'off' ? '关闭' : pm === 'gentle' ? '温和 (25–80s)' : '活泼 (15–48s)'}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {tab === 'pipeline' && (
              <div className="settings-pane">
                {backendPipe?.billing_notice && (
                  <div className="settings-info-box">
                    <strong>后端权威计费与路由声明：</strong>
                    <span>{backendPipe.billing_notice}</span>
                  </div>
                )}

                <div className="pipeline-ssot-grid">
                  <div className="ssot-row">
                    <span>1. 语音识别 (ASR)</span>
                    <strong>
                      {backendPipe?.voice_asr
                        ? `${backendPipe.voice_asr.provider} · ${backendPipe.voice_asr.model} (${backendPipe.voice_asr.cost_hint ?? ''})`
                        : pipeline.voiceLabel}
                    </strong>
                  </div>
                  <div className="ssot-row">
                    <span>2. 实时语音薄前端 (Voice Front-End · 禁止直接控臂)</span>
                    <strong>
                      {backendPipe?.voice_llm
                        ? `${backendPipe.voice_llm.provider} · ${backendPipe.voice_llm.model}${backendPipe.voice_llm.transport ? ` · ${backendPipe.voice_llm.transport}` : ''}`
                        : pipeline.voiceLabel}
                    </strong>
                  </div>
                  <div className="ssot-row">
                    <span>3. 语音合成 (TTS)</span>
                    <strong>
                      {backendPipe?.voice_tts
                        ? `${backendPipe.voice_tts.provider} · ${backendPipe.voice_tts.model}`
                        : pipeline.voiceLabel}
                    </strong>
                  </div>
                  <div className="ssot-row highlight-vlm">
                    <span>4. 唯一 System-2 VLM ReAct 编排大脑 (统一调度)</span>
                    <strong>
                      {backendPipe?.react_orchestrator_vlm
                        ? `${backendPipe.react_orchestrator_vlm.provider} · ${backendPipe.react_orchestrator_vlm.model} (${backendPipe.react_orchestrator_vlm.reasoning_effort ?? 'low'})`
                        : pipeline.brainLabel}
                    </strong>
                  </div>
                  <div className="ssot-row">
                    <span>5. 主动迎宾播报 (Proactive · 静默≥5s)</span>
                    <strong>
                      {backendPipe?.proactive_tts
                        ? `${backendPipe.proactive_tts.provider} · ${backendPipe.proactive_tts.model}`
                        : '同步主声道'}
                    </strong>
                  </div>
                  <div className="ssot-row highlight-vlm">
                    <span>6. 双摄视觉理解 (TOP+WRIST VLM)</span>
                    <strong>
                      {backendPipe?.vision_vlm
                        ? `${backendPipe.vision_vlm.provider} · ${backendPipe.vision_vlm.model} (TOP:${backendPipe.vision_vlm.detail ?? draft.vlm.detail}/${backendPipe.vision_vlm.max_image_dim ?? draft.vlm.max_image_dim}px)`
                        : pipeline.vlmLabel}
                    </strong>
                  </div>
                  <div className="ssot-row">
                    <span>System-1 策略执行 (VLA)</span>
                    <strong>{pipeline.vlaLabel}</strong>
                  </div>
                </div>

                {/* GPU / VRAM Coexistence Telemetry */}
                {health?.gpu && (
                  <div className="settings-section-card">
                    <div className="settings-section-hd">GPU 与显存共存守卫</div>
                    <div className="pipeline-ssot-grid">
                      <div className="ssot-row">
                        <span>显卡型号</span>
                        <strong>{health.gpu.gpu_name || (health.gpu.available ? 'NVIDIA GPU' : '未检测到独立 GPU')}</strong>
                      </div>
                      {health.gpu.available && (
                        <div className="ssot-row">
                          <span>当前显存占用</span>
                          <strong>
                            {health.gpu.used_gb ?? 0} GB / {health.gpu.total_gb ?? 0} GB（空闲 {health.gpu.free_gb ?? 0} GB）
                          </strong>
                        </div>
                      )}
                      {health.vram && (
                        <div className="ssot-row">
                          <span>当前 VLA 策略 ({draft.robot.policy_family.toUpperCase()}) + 本地模型预计总占用</span>
                          <strong className={health.vram.status === 'safe' ? 'txt-ok' : 'txt-warn'}>
                            {health.vram.projected_total_gb} GB / 预算 {health.vram.budget_gb} GB ({health.vram.status})
                          </strong>
                        </div>
                      )}
                    </div>
                    {health.vram?.warnings?.map((w, idx) => (
                      <div key={idx} className="gate-blocker-note">
                        {w}
                      </div>
                    ))}
                  </div>
                )}

                {/* Latency & Session Cost Telemetry */}
                <div className="settings-section-card">
                  <div className="settings-section-hd">实时语音遥测与会话费用</div>
                  <div className="pipeline-ssot-grid">
                    <div className="ssot-row">
                      <span>本次实时语音估算费用</span>
                      <strong>
                        ${(billing?.total_usd ?? 0).toFixed(4)} / 上限 ${draft.realtime_session_max_usd.toFixed(2)}
                      </strong>
                    </div>
                    {telemetry && (
                      <div className="ssot-row">
                        <span>端到端延迟 (ASR / LLM TTFT / TTS / E2E)</span>
                        <strong>
                          {telemetry.asr_ms ?? '-'}ms / {telemetry.llm_ttft_ms ?? '-'}ms / {telemetry.tts_ms ?? '-'}ms /{' '}
                          {telemetry.e2e_ttfa_ms ?? '-'}ms
                        </strong>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {tab === 'recording' && (
              <div className="settings-pane">
                <div className="settings-info-box">
                  <strong>始终全量录档铁律（永不关闭、永不被滚动清理）：</strong>
                  <span>
                    每次运行自动在 <code>temp/runs/&lt;YYYY-MM-DD&gt;/run-.../</code> 完整保存统一时间线
                    <code>timeline.jsonl</code>、VLM 实发原图 <code>vlm/frames/*.jpg</code>、ReAct 思考与工具链、
                    SO-101 轨迹、语音转写/音频、<code>subtitles.srt</code> 与 <code>report.md</code>。
                  </span>
                </div>

                {activeRunId && onToggleLiveVideo && (
                  <div className="settings-section-card">
                    <div className="settings-section-hd">
                      <span>当前活动 Run 实时录像控制</span>
                      <span className={`tier-pill ${videoRecordingActive ? 'ok' : 'warn'}`}>
                        {videoRecordingActive ? '● 录像中' : '仅全量日志'}
                      </span>
                    </div>
                    <div className="settings-row">
                      <label>
                        当前场次：<code>{activeRunId}</code>
                      </label>
                      <button
                        type="button"
                        className={`seg-mini ${videoRecordingActive ? 'active' : ''}`}
                        disabled={togglingLiveVideo}
                        onClick={async () => {
                          setTogglingLiveVideo(true)
                          try {
                            await onToggleLiveVideo(!videoRecordingActive)
                          } finally {
                            setTogglingLiveVideo(false)
                          }
                        }}
                      >
                        {videoRecordingActive ? '⏹ 立即停止本场录像（日志继续）' : '● 立即开启本场三摄录像'}
                      </button>
                    </div>
                  </div>
                )}

                <div className="settings-section-card">
                  <div className="settings-section-hd">三摄视频录制开关（0 MB 显存 CPU libx264）</div>
                  <div className="settings-row">
                    <label>默认在每次连接真机时开启三摄视频录像</label>
                    <button
                      type="button"
                      className={`seg-mini ${draftRec.video_enabled ? 'active' : ''}`}
                      onClick={() => updateRecording({ video_enabled: !draftRec.video_enabled })}
                    >
                      {draftRec.video_enabled ? '🎥 录像默认开启' : '⏸ 录像默认关闭（仅存日志）'}
                    </button>
                  </div>

                  <div className="settings-row">
                    <label>结束 Run 后后台合成三屏对齐复盘视频 (composite_sync.mp4)</label>
                    <button
                      type="button"
                      className={`seg-mini ${draftRec.render_composite ? 'active' : ''}`}
                      onClick={() => updateRecording({ render_composite: !draftRec.render_composite })}
                    >
                      {draftRec.render_composite ? '✓ 自动合成三屏 MP4' : '仅保留单摄 MP4'}
                    </button>
                  </div>

                  <div className="settings-row">
                    <label>同时录制语音双轨音频（操作员麦克风 + Alice 输出）</label>
                    <button
                      type="button"
                      className={`seg-mini ${draftRec.record_audio ? 'active' : ''}`}
                      onClick={() => updateRecording({ record_audio: !draftRec.record_audio })}
                    >
                      {draftRec.record_audio ? '🎙 开启双轨音频录档' : '仅存文字转写'}
                    </button>
                  </div>

                  <div className="settings-row">
                    <label>录像帧率（与实时流共享内存，零 V4L2 冲突）</label>
                    <select
                      className="settings-select"
                      value={String(draftRec.video_fps)}
                      onChange={(e) => updateRecording({ video_fps: Number.parseInt(e.target.value, 10) || 10 })}
                    >
                      <option value="5">5 fps（超省空间）</option>
                      <option value="10">10 fps（推荐平衡）</option>
                      <option value="15">15 fps（高流畅）</option>
                    </select>
                  </div>
                </div>

                <div className="settings-section-card">
                  <div className="settings-section-hd">视频滚动配额上限（仅清理最旧 MP4，永久保留全部日志与 VLM 原图）</div>
                  <div className="settings-grid-2">
                    <div className="settings-field">
                      <label>最多保留含视频场次数 (video_max_runs)</label>
                      <input
                        type="number"
                        min={1}
                        max={200}
                        step={1}
                        className="settings-input"
                        value={draftRec.video_max_runs}
                        onChange={(e) =>
                          updateRecording({
                            video_max_runs: Math.max(1, Math.min(200, Number.parseInt(e.target.value, 10) || 15)),
                          })
                        }
                      />
                    </div>
                    <div className="settings-field">
                      <label>视频总容量上限 GB (video_max_total_gb)</label>
                      <input
                        type="number"
                        min={0.5}
                        max={100}
                        step={0.5}
                        className="settings-input"
                        value={draftRec.video_max_total_gb}
                        onChange={(e) =>
                          updateRecording({
                            video_max_total_gb: Math.max(0.5, Math.min(100, Number.parseFloat(e.target.value) || 5.0)),
                          })
                        }
                      />
                    </div>
                  </div>

                  {runStorage && (
                    <div className="pipeline-ssot-grid" style={{ marginTop: 10 }}>
                      <div className="ssot-row">
                        <span>已存档场次（含视频 / 总计）</span>
                        <strong>
                          {runStorage.runs_with_video} / {runStorage.total_runs} 场
                        </strong>
                      </div>
                      <div className="ssot-row">
                        <span>当前视频总占用 / 配额上限</span>
                        <strong>
                          {runStorage.video_total_mb.toFixed(1)} MB ({runStorage.video_total_gb.toFixed(3)} GB) /{' '}
                          {runStorage.video_max_total_gb} GB
                        </strong>
                      </div>
                      <div className="ssot-row">
                        <span>结构化日志 + VLM 原图占用（永不自动清理）</span>
                        <strong>{runStorage.logs_total_mb.toFixed(2)} MB</strong>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

            {tab === 'visual' && (
              <div className="settings-pane">
                <div className="settings-row">
                  <label>3D 渲染画质</label>
                  <div className="seg-pair">
                    {(['cinema', 'fast'] as RenderQuality[]).map((q) => (
                      <button
                        key={q}
                        type="button"
                        className={`seg-mini ${draft.render_quality === q ? 'active' : ''}`}
                        onClick={() => setDraft((p) => ({ ...p, render_quality: q }))}
                      >
                        {q === 'cinema' ? '电影级 AgX + Bloom' : '高性能 Fast'}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="settings-row">
                  <label>本地操作员视线追踪（BlazeFace 离线）</label>
                  <button
                    type="button"
                    className={`seg-mini ${gazeCameraEnabled ? 'active' : ''}`}
                    onClick={() => onToggleGazeCamera(!gazeCameraEnabled)}
                  >
                    {gazeCameraEnabled ? '👁 已开启' : '已关闭'}
                  </button>
                </div>

                <div className="settings-row">
                  <label>用户前置镜头设备（独立于机器人三摄）</label>
                  <select
                    className="settings-select"
                    value={selectedUserCamDeviceId}
                    onChange={(e) => onSelectUserCamDevice(e.target.value)}
                  >
                    <option value="">默认前置摄像头</option>
                    {videoInputDevices.map((d, idx) => (
                      <option key={d.deviceId || idx} value={d.deviceId}>
                        {d.label || `摄像头 #${idx + 1}`}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="settings-info-box">
                  <strong>60 秒离席节能守卫 & 舞台形象：</strong>
                  <span>
                    互动后连续 60 秒无操作自动切回闸门外节能待命并暂停云端计费；3D 舞台采用内置定制废土工装 Alice 模型。
                  </span>
                </div>
              </div>
            )}

            {tab === 'hardware' && (
              <div className="settings-pane">
                <div className="settings-row">
                  <label>API 密钥库（.api.key/ 物理隔离，保护在用 Voice & VLM 密钥）</label>
                  <button type="button" className="mini-toggle-btn" onClick={onOpenKeyModal}>
                    🔑 打开 API Key 管理
                  </button>
                </div>

                <div className="settings-row">
                  <label>网络代理模式</label>
                  <select
                    className="settings-select"
                    value={draft.proxy_mode}
                    onChange={(e) =>
                      setDraft((p) => ({ ...p, proxy_mode: e.target.value as 'auto' | 'direct' | 'socks5' }))
                    }
                  >
                    <option value="auto">自动（直连 / SOCKS5 自动容灾）</option>
                    <option value="direct">仅直连 (direct)</option>
                    <option value="socks5">强制 SOCKS5</option>
                  </select>
                </div>

                <div className="settings-row">
                  <label>SOCKS5 代理地址</label>
                  <input
                    className="settings-input"
                    value={draft.socks5_proxy_url}
                    onChange={(e) => setDraft((p) => ({ ...p, socks5_proxy_url: e.target.value }))}
                  />
                </div>

                <div className="settings-grid-2">
                  <div className="settings-field">
                    <label>云端实时语音预警线 (USD)</label>
                    <input
                      type="number"
                      step={0.5}
                      min={0}
                      max={100}
                      className="settings-input"
                      value={draft.realtime_session_warn_usd}
                      onChange={(e) =>
                        setDraft((p) => ({
                          ...p,
                          realtime_session_warn_usd: Math.max(0, Number.parseFloat(e.target.value) || 0),
                        }))
                      }
                    />
                  </div>
                  <div className="settings-field">
                    <label>云端实时语音硬熔断上限 (USD)</label>
                    <input
                      type="number"
                      step={0.5}
                      min={0}
                      max={200}
                      className="settings-input"
                      value={draft.realtime_session_max_usd}
                      onChange={(e) =>
                        setDraft((p) => ({
                          ...p,
                          realtime_session_max_usd: Math.max(0, Number.parseFloat(e.target.value) || 0),
                        }))
                      }
                    />
                  </div>
                </div>

                <div className="settings-section-card">
                  <div className="settings-section-hd">
                    <span>SO-101 机械臂 VLA 策略选择（SmolVLA V2 / π₀.₅ V2 / GR00T N1.7 V2）</span>
                    {onOpenCompareModal && (
                      <button
                        type="button"
                        className="mini-toggle-btn ok"
                        onClick={() => {
                          onClose()
                          onOpenCompareModal()
                        }}
                      >
                        ⚖️ 三模型直出对比
                      </button>
                    )}
                  </div>
                  {(() => {
                    const wState = health?.worker_state ?? 'disconnected'
                    const workerConnected =
                      wState === 'warming_up' ||
                      wState === 'ready_holding' ||
                      wState === 'running_sort' ||
                      wState === 'returning_rest' ||
                      wState === 'estop_latched'
                    const canHotSwitchIdle = wState === 'ready_holding' && Boolean(onHotSwitchPolicy)
                    const policyBusy =
                      Boolean(switchingPolicyId) ||
                      wState === 'warming_up' ||
                      wState === 'running_sort' ||
                      wState === 'returning_rest' ||
                      wState === 'estop_latched'
                    const onSelectPolicy = (pid: string) => {
                      const found = manifestPolicies.find((p) => p.id === pid)
                      if (!found) {
                        setDraft((p) => ({ ...p, robot: { ...p.robot, policy_id: pid } }))
                        return
                      }
                      const defaultBase =
                        found.offline_base_deps?.[0] ??
                        (found.family === 'pi05'
                          ? 'google/paligemma-3b-pt-224'
                          : found.family === 'groot'
                            ? 'policies/base/cosmos-reason2-2b-processor'
                            : 'policies/base/smolvlm2-500m')
                      setDraft((p) => ({
                        ...p,
                        robot: {
                          ...p.robot,
                          policy_id: found.id,
                          policy_family: found.family,
                          checkpoint_path: found.local_dir ?? `policies/${found.local_subdir ?? ''}`,
                          base_vlm_path: defaultBase,
                          n_action_steps: found.recommended_n_action_steps || 30,
                        },
                      }))
                    }
                    const selectedPolicyChanged = draft.robot.policy_id !== settings.robot.policy_id
                    return (
                      <>
                        <div className="settings-row">
                          <label htmlFor="settings-vla-policy-select">当前 / 默认 VLA 策略权重</label>
                          <select
                            id="settings-vla-policy-select"
                            className="settings-select"
                            disabled={policyBusy}
                            value={draft.robot.policy_id}
                            onChange={(e) => onSelectPolicy(e.target.value)}
                          >
                            {manifestPolicies.length === 0 && (
                              <option value={draft.robot.policy_id}>{draft.robot.policy_id}</option>
                            )}
                            {manifestPolicies.map((pol) => {
                              const vram = (pol.estimated_vram_gb ?? pol.vram_estimate_gb).toFixed(1)
                              const readyTag = pol.weights_present ? '✓ 本地就绪' : '⚠ 未下载'
                              return (
                                <option key={pol.id} value={pol.id}>
                                  {pol.label} [{readyTag} · {vram} GB · H={pol.chunk_size ?? 50}]
                                </option>
                              )
                            })}
                          </select>
                        </div>
                        {canHotSwitchIdle && selectedPolicyChanged && onHotSwitchPolicy && (
                          <div className="settings-row">
                            <label>机械臂当前处于 IDLE 持位待命，可直接零掉力矩原地热切</label>
                            <button
                              type="button"
                              className="mini-toggle-btn ok"
                              disabled={Boolean(switchingPolicyId)}
                              onClick={() => void onHotSwitchPolicy(draft.robot.policy_id)}
                            >
                              {switchingPolicyId ? '⏳ 热切中…' : '⚡ 立即热切（0 ms 掉力矩）'}
                            </button>
                          </div>
                        )}
                        {workerConnected && !canHotSwitchIdle && (
                          <div className="gate-blocker-note">
                            当前真机状态（{wState}）：请等待机械臂回到 <code>ready_holding</code> (IDLE) 持位待命态后再执行零掉臂热切换，或先断开连接。
                          </div>
                        )}
                        <div className="pipeline-ssot-grid">
                          <div className="ssot-row">
                            <span>策略家族 / 步长 (n_action_steps)</span>
                            <strong>
                              {draft.robot.policy_family.toUpperCase()} · {draft.robot.n_action_steps} steps
                            </strong>
                          </div>
                          <div className="ssot-row">
                            <span>单次抓取最大时长 / 自然回 Rest 收尾</span>
                            <strong>
                              {draft.robot.rollout_duration_s}s · {draft.robot.stop_on_rest ? 'stop_on_rest=true' : '固定时长'}
                            </strong>
                          </div>
                          <div className="ssot-row">
                            <span>串口设备</span>
                            <strong>{draft.robot.follower_port || '自动读取 config.yaml'}</strong>
                          </div>
                        </div>
                      </>
                    )
                  })()}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Draft Transaction Footer */}
        <div className="settings-modal-ft">
          <div className="settings-ft-msg">
            {saveError ? (
              <span className="gate-check-hint">{saveError}</span>
            ) : !draftVoiceReady ? (
              <span className="gate-check-hint">语音模型未就绪：{voiceReadiness[draft.voice_tier].reasonZh}</span>
            ) : !draftVlmReady ? (
              <span className="gate-check-hint">VLM 视觉模型未就绪：{vlmReadiness[draft.vlm.backend].reasonZh}</span>
            ) : isDirty ? (
              <span>点击「保存设置」写入 config/config.yaml 并热同步语音/视觉链路</span>
            ) : (
              <span>所有配置已与后端同步</span>
            )}
          </div>
          <div className="settings-ft-actions">
            <button type="button" className="mini-toggle-btn" disabled={saving} onClick={onClose}>
              取消
            </button>
            <button
              type="button"
              className={`primary-cyber-btn compact ${canSave ? 'pass-ready' : ''}`}
              style={{ width: 'auto' }}
              disabled={!canSave || !isDirty}
              onClick={() => void handleSave()}
            >
              {saving ? '保存中…' : '保存设置'}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
