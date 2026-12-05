import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type {
  RunDetailResponse,
  RunManifestSummary,
  RunStorageSummary,
  RunTimelineEvent,
} from '../types/factory'

export interface StepVisualAnalysis {
  inspection_id?: string | null
  tick_id?: string | null
  observation_kind?: string | null
  run_id?: string | null
  model?: string | null
  provider?: string | null
  tier?: string | null
  configured_hz?: number | null
  measured_rolling_hz?: number | null
  instant_hz?: number | null
  latency_ms?: number | null
  world_version?: number | null
  arm_moving?: boolean | null
  anomaly_class?: string | null
  gripper_loaded?: boolean | null
  gripped_sku?: string | null
  recommended_stop?: string | null
  camera_views?: string[]
  excluded_views?: string[]
  frame_urls?: Record<string, string>
  on_mat?: Record<string, number>
  bins?: Record<string, number>
  unknown_objects?: string[]
  confidence?: number | null
  notes?: string
  arm_in_rest_envelope?: boolean | null
  max_rest_delta_deg?: number | null
  occlusion_warning?: string | null
}

export interface HarnessStepRecord {
  step: number
  stage: string
  label: string
  status: 'ok' | 'warning' | 'error' | 'skipped' | string
  latency_ms: number
  detail: string
  thought?: string
  visual_analysis?: StepVisualAnalysis
  tool_name?: string
  tool_args?: Record<string, unknown>
  telemetry?: Record<string, unknown>
}

export interface DebugTraceEntry {
  id: string
  seq: number
  timestamp_iso: string
  kind: 'llm_turn' | 'tool_exec' | 'vlm_inspect' | 'vla_ipc' | 'ws_event' | string
  title: string
  direction: string
  status: 'ok' | 'error' | 'warning' | 'running' | string
  summary: string
  latency_ms: number | null
  provider: string | null
  model: string | null
  reasoning: string
  has_reasoning: boolean
  session_id: string | null
  turn_id: string | null
  payload: Record<string, unknown>
}

export interface HarnessSessionSummary {
  session_key: string
  session_id: string
  is_system_only: boolean
  title: string
  started_at_iso: string
  last_timestamp_iso: string
  max_seq: number
  status: 'ok' | 'warning' | 'error' | string
  models: string[]
  turn_count: number
  tool_call_count: number
  vlm_count: number
  hardware_event_count: number
  total_events: number
  has_reasoning: boolean
}

export interface HarnessSessionToolCall {
  call_id: string
  name: string
  round?: number
  arguments?: Record<string, unknown>
  result?: Record<string, unknown>
  duration_ms?: number | null
  summary?: string
  reasoning?: string
  status?: string
  visual_analysis?: StepVisualAnalysis | null
  telemetry?: Record<string, unknown> | null
}

export interface HarnessSessionVlmInspection {
  id?: string
  timestamp_iso?: string
  inspection_id?: string | null
  provider?: string | null
  model?: string | null
  latency_ms?: number | null
  camera_views?: string[]
  frame_urls?: Record<string, string>
  inventory?: Record<string, unknown>
  notes?: string
  summary?: string
  status?: string
}

export interface HarnessSessionTurn {
  turn_id: string
  started_at_iso: string
  ended_at_iso: string
  status: 'ok' | 'warning' | 'error' | string
  title: string
  provider: string | null
  model: string | null
  latency_ms: number | null
  user_text: string
  reply_text: string
  reasoning: string
  action: string
  react_rounds: number
  harness_steps: HarnessStepRecord[]
  tool_calls: HarnessSessionToolCall[]
  vlm_inspections: HarnessSessionVlmInspection[]
  llm_meta: Record<string, unknown>
  trace_ids: string[]
}

export interface SessionVlmModelRate {
  provider: string
  model: string
  tier: string
  count: number
  effective_hz: number
  instant_hz_p50: number
  latency_p50_ms: number | null
  latency_p95_ms: number | null
  first_timestamp_iso?: string | null
  last_timestamp_iso?: string | null
}

export interface SessionVlmRateSegment {
  segment_index: number
  provider: string
  model: string
  tier: string
  started_at_iso: string
  ended_at_iso: string
  observation_count: number
  measured_hz: number
  avg_latency_ms: number | null
}

export interface HarnessSessionDetail extends HarnessSessionSummary {
  vlm_model_breakdown?: SessionVlmModelRate[]
  vlm_rate_segments?: SessionVlmRateSegment[]
  turns: HarnessSessionTurn[]
  hardware_events: DebugTraceEntry[]
  raw_events: DebugTraceEntry[]
}

interface InteractionTraceViewProps {
  traces: DebugTraceEntry[]
  onRefresh: () => void
  onClear: () => void
  uiLang?: 'zh' | 'en'
}

const KIND_FILTERS: Array<{ id: string; zh: string; en: string }> = [
  { id: 'all', zh: '全部交互', en: 'All Events' },
  { id: 'llm_turn', zh: 'Harness 轮次', en: 'Harness Turns' },
  { id: 'tool_exec', zh: 'Tool 执行', en: 'Tool Calls' },
  { id: 'vlm_inspect', zh: 'VLM 双摄识物', en: 'Dual-Cam VLM' },
  { id: 'vlm_supervise', zh: 'VLM 过程监督', en: 'VLM Supervise' },
  { id: 'vla_ipc', zh: 'VLA IPC', en: 'VLA IPC' },
  { id: 'ws_event', zh: 'WS 状态', en: 'WS State' },
]

function kindLabel(k: string): string {
  switch (k) {
    case 'llm_turn':
      return 'HARNESS'
    case 'tool_exec':
      return 'TOOL'
    case 'vlm_inspect':
      return 'VLM'
    case 'vlm_supervise':
      return 'VLM SUP'
    case 'vla_ipc':
      return 'VLA IPC'
    case 'ws_event':
      return 'WS'
    default:
      return k.toUpperCase()
  }
}

function shortTime(iso: string): string {
  try {
    return new Date(iso).toTimeString().slice(0, 8)
  } catch {
    return iso.slice(11, 19)
  }
}

function shortDateTime(iso: string): string {
  try {
    const d = new Date(iso)
    if (Number.isNaN(d.getTime())) return iso.slice(0, 19)
    const pad = (n: number) => String(n).padStart(2, '0')
    return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`
  } catch {
    return iso.slice(5, 19)
  }
}

function extractHarnessSteps(payload: Record<string, unknown>): HarnessStepRecord[] {
  const raw = payload?.harness_steps
  if (!Array.isArray(raw)) return []
  return raw
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((item, idx) => ({
      step: typeof item.step === 'number' ? item.step : idx + 1,
      stage: String(item.stage ?? 'step'),
      label: String(item.label ?? '步骤'),
      status: String(item.status ?? 'ok'),
      latency_ms: typeof item.latency_ms === 'number' ? item.latency_ms : 0,
      detail: String(item.detail ?? ''),
      thought: typeof item.thought === 'string' && item.thought.trim() ? item.thought : undefined,
      visual_analysis:
        item.visual_analysis && typeof item.visual_analysis === 'object'
          ? (item.visual_analysis as StepVisualAnalysis)
          : undefined,
      tool_name: typeof item.tool_name === 'string' ? item.tool_name : undefined,
      tool_args:
        item.tool_args && typeof item.tool_args === 'object'
          ? (item.tool_args as Record<string, unknown>)
          : undefined,
      telemetry:
        item.telemetry && typeof item.telemetry === 'object'
          ? (item.telemetry as Record<string, unknown>)
          : undefined,
    }))
}

function formatRelTime(ms: number): string {
  const clamped = Math.max(0, Math.round(ms))
  const totalSec = clamped / 1000
  const mins = Math.floor(totalSec / 60)
  const secs = (totalSec % 60).toFixed(1).padStart(4, '0')
  return `${String(mins).padStart(2, '0')}:${secs}`
}

/**
 * Shared transparent step renderer used in BOTH the live chat ReAct chain
 * and the Session Log Detail pane so every thought, VLM frame, visual analysis,
 * and VLA/Rest-Watcher telemetry is visible in one place.
 */
export function StepThoughtDetails({ step, isEn = false }: { step: HarnessStepRecord; isEn?: boolean }) {
  const va = step.visual_analysis
  const tel = step.telemetry
  const frameEntries = va?.frame_urls ? Object.entries(va.frame_urls).filter(([, u]) => Boolean(u)) : []
  const rw =
    tel && tel.rest_watcher && typeof tel.rest_watcher === 'object'
      ? (tel.rest_watcher as Record<string, unknown>)
      : null

  return (
    <div className="eng-step-rich">
      {step.detail && <div className="eng-step-detail eng-pre-wrap">{step.detail}</div>}

      {step.thought && (
        <div className="eng-step-thought">
          <div className="eng-step-subhd">
            {isEn ? '💭 Thought & Decision Rationale' : '💭 本步思考与决策依据'}
          </div>
          <pre className="eng-step-thought-pre">{step.thought}</pre>
        </div>
      )}

      {va && (
        <div className="eng-step-visual">
          <div className="eng-step-visual-title">
            {va.observation_kind === 'supervision_tick'
              ? isEn
                ? '🛡 In-Motion VLM Supervision'
                : '🛡 运动中 VLM 视觉监督'
              : isEn
                ? '👁 Visual Observation'
                : '👁 视觉画面分析'}{' '}
            · {(va.camera_views && va.camera_views.length > 0 ? va.camera_views : ['TOP', 'WRIST']).join('+')}
            {typeof va.confidence === 'number' ? ` · ${Math.round(va.confidence * 100)}%` : ''}
          </div>
          <div className="eng-step-visual-body">
            <div className="eng-step-visual-badges">
              {va.model && (
                <span className="eng-pill neutral eng-step-model-pill" title={`${va.provider ? `${va.provider} · ` : ''}${va.model}`}>
                  {va.provider ? `${va.provider}·` : ''}
                  {va.model}
                </span>
              )}
              {(typeof va.measured_rolling_hz === 'number' && va.measured_rolling_hz > 0) ||
              (typeof va.instant_hz === 'number' && va.instant_hz > 0) ? (
                <span className="eng-pill ok">
                  {(va.measured_rolling_hz && va.measured_rolling_hz > 0
                    ? va.measured_rolling_hz
                    : va.instant_hz ?? 0
                  ).toFixed(2)}{' '}
                  Hz
                </span>
              ) : null}
              {typeof va.world_version === 'number' && va.world_version > 0 && (
                <span className="eng-pill neutral">v{va.world_version}</span>
              )}
              {va.arm_moving && (
                <span className="eng-pill warn">{isEn ? 'IN-MOTION' : '运动快照'}</span>
              )}
              {typeof va.gripper_loaded === 'boolean' && (
                <span className={`eng-pill ${va.gripper_loaded ? 'warn' : 'neutral'}`}>
                  {va.gripper_loaded
                    ? isEn
                      ? `GRIPPED${va.gripped_sku ? `:${va.gripped_sku}` : ''}`
                      : `夹爪持物${va.gripped_sku ? `(${va.gripped_sku})` : ''}`
                    : isEn
                      ? 'JAW EMPTY'
                      : '空爪'}
                </span>
              )}
              {va.anomaly_class && va.anomaly_class !== 'none' && (
                <span className="eng-pill err">⚠ {va.anomaly_class}</span>
              )}
              {(va.inspection_id || va.tick_id) && (
                <span className="eng-mono-muted">{va.inspection_id || va.tick_id}</span>
              )}
            </div>
            {frameEntries.length > 0 && (
              <div className="eng-step-frames">
                {frameEntries.map(([view, url]) => (
                  <a
                    key={view}
                    href={url}
                    target="_blank"
                    rel="noreferrer"
                    className="eng-step-frame-card"
                    title={isEn ? `Open ${view.toUpperCase()} raw frame` : `新窗口打开 ${view.toUpperCase()} 送审原图`}
                  >
                    <img src={url} alt={`${view} VLM frame`} />
                    <span>{view.toUpperCase()}</span>
                  </a>
                ))}
              </div>
            )}
            {va.notes && <div className="eng-step-visual-notes">{va.notes}</div>}
            {va.occlusion_warning && <div className="eng-step-visual-warn">⚠ {va.occlusion_warning}</div>}
          </div>
        </div>
      )}

      {Boolean(
        tel &&
          (tel.policy_id ||
            tel.canonical_instruction ||
            rw ||
            tel.recommended_release_mode ||
            tel.human_help_required),
      ) && (
        <div className="eng-step-telemetry">
          {Boolean(tel?.policy_id) && (
            <span className="eng-pill neutral">VLA: {String(tel?.policy_id)}</span>
          )}
          {Boolean(tel?.stop_reason) && (
            <span className={`eng-pill ${tel?.stop_reason === 'early_stop_rest' ? 'ok' : 'warn'}`}>
              stop={String(tel?.stop_reason)}
            </span>
          )}
          {typeof tel?.avg_hz === 'number' && tel.avg_hz > 0 && (
            <span className="eng-pill neutral">{tel.avg_hz} Hz</span>
          )}
          {Boolean(tel?.recommended_release_mode) && (
            <span className="eng-pill warn">release={String(tel?.recommended_release_mode)}</span>
          )}
          {Boolean(tel?.human_help_required) && (
            <span className="eng-pill err">🛑 HUMAN HELP REQUIRED</span>
          )}
          {rw && (
            <span className={`eng-pill ${rw.triggered ? 'ok' : 'neutral'}`}>
              RestWatch: 离位 {String(rw.max_excursion_deg ?? '—')}° · 回Rest={rw.entered_rest_after_excursion ? '是' : '否'} · 驻留 {String(rw.peak_rest_hold_s ?? 0)}s
            </span>
          )}
        </div>
      )}
    </div>
  )
}

export function InteractionTraceView({ traces, onRefresh, onClear, uiLang = 'zh' }: InteractionTraceViewProps) {
  const isEn = uiLang === 'en'
  const [viewMode, setViewMode] = useState<'sessions' | 'runs' | 'live'>('sessions')

  // Session-grouped Logs state (default view!)
  const [sessionsList, setSessionsList] = useState<HarnessSessionSummary[]>([])
  const [sessionsLoading, setSessionsLoading] = useState(false)
  const [includeSystemSessions, setIncludeSystemSessions] = useState(false)
  const [sessionSearch, setSessionSearch] = useState('')
  const [selectedSessionKey, setSelectedSessionKey] = useState<string | null>(null)
  const [sessionDetail, setSessionDetail] = useState<HarnessSessionDetail | null>(null)
  const [sessionDetailLoading, setSessionDetailLoading] = useState(false)
  const [expandedTurnJson, setExpandedTurnJson] = useState<Record<string, boolean>>({})
  const [showHwEvents, setShowHwEvents] = useState(false)
  const [showRawSessionJson, setShowRawSessionJson] = useState(false)

  // Live raw event stream state
  const [kindFilter, setKindFilter] = useState<string>('all')
  const [search, setSearch] = useState<string>('')
  const [selectedId, setSelectedId] = useState<string | null>(null)

  // Correlated Runs Archive Replay state
  const [runsList, setRunsList] = useState<RunManifestSummary[]>([])
  const [runsStorage, setRunsStorage] = useState<RunStorageSummary | null>(null)
  const [runsLoading, setRunsLoading] = useState(false)
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)
  const [runDetail, setRunDetail] = useState<RunDetailResponse | null>(null)
  const [runDetailLoading, setRunDetailLoading] = useState(false)
  const [runCategoryFilter, setRunCategoryFilter] = useState<string>('all')
  const [selectedVideoRel, setSelectedVideoRel] = useState<string | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)

  const loadSessionsList = useCallback(async () => {
    setSessionsLoading(true)
    try {
      const r = await fetch(`/api/harness/sessions?limit=50&include_system=${includeSystemSessions ? 'true' : 'false'}`)
      if (!r.ok) return
      const d = (await r.json()) as { sessions?: HarnessSessionSummary[] }
      const list = Array.isArray(d.sessions) ? d.sessions : []
      setSessionsList(list)
      setSelectedSessionKey((prev) => {
        if (prev && list.some((s) => s.session_key === prev)) return prev
        return list[0]?.session_key ?? null
      })
    } catch {
      /* ignore */
    } finally {
      setSessionsLoading(false)
    }
  }, [includeSystemSessions])

  const loadSessionDetail = useCallback(async (sessionKey: string) => {
    setSessionDetailLoading(true)
    try {
      const r = await fetch(`/api/harness/sessions/${encodeURIComponent(sessionKey)}`)
      if (!r.ok) {
        setSessionDetail(null)
        return
      }
      const d = (await r.json()) as { session?: HarnessSessionDetail }
      setSessionDetail(d.session ?? null)
    } catch {
      /* ignore */
    } finally {
      setSessionDetailLoading(false)
    }
  }, [])

  const loadRunsList = useCallback(async () => {
    setRunsLoading(true)
    try {
      const r = await fetch('/api/runs?limit=50')
      if (!r.ok) return
      const d = (await r.json()) as {
        runs?: RunManifestSummary[]
        storage?: RunStorageSummary
      }
      const list = Array.isArray(d.runs) ? d.runs : []
      setRunsList(list)
      if (d.storage) setRunsStorage(d.storage)
      if (list.length > 0 && !selectedRunId) {
        setSelectedRunId(list[0].run_id)
      }
    } catch {
      /* ignore */
    } finally {
      setRunsLoading(false)
    }
  }, [selectedRunId])

  const loadRunDetail = useCallback(async (runId: string) => {
    setRunDetailLoading(true)
    try {
      const r = await fetch(`/api/runs/${encodeURIComponent(runId)}`)
      if (!r.ok) return
      const d = (await r.json()) as RunDetailResponse
      setRunDetail(d)
      const vids = d.manifest?.files?.video_files ?? []
      const preferred = vids.find((v) => v.endsWith('composite_sync.mp4')) ?? vids[0] ?? null
      setSelectedVideoRel(preferred)
    } catch {
      /* ignore */
    } finally {
      setRunDetailLoading(false)
    }
  }, [])

  useEffect(() => {
    if (viewMode === 'sessions') {
      void loadSessionsList()
    }
  }, [viewMode, loadSessionsList, traces.length])

  useEffect(() => {
    if (viewMode === 'sessions' && selectedSessionKey) {
      void loadSessionDetail(selectedSessionKey)
    } else if (!selectedSessionKey) {
      setSessionDetail(null)
    }
  }, [viewMode, selectedSessionKey, loadSessionDetail, traces.length])

  useEffect(() => {
    if (viewMode === 'runs') {
      void loadRunsList()
    }
  }, [viewMode, loadRunsList])

  useEffect(() => {
    if (viewMode === 'runs' && selectedRunId) {
      void loadRunDetail(selectedRunId)
    }
  }, [viewMode, selectedRunId, loadRunDetail])

  const seekToEvent = (ev: RunTimelineEvent) => {
    const el = videoRef.current
    if (!el || !Number.isFinite(ev.t_rel_ms)) return
    const targetSec = Math.max(0, ev.t_rel_ms / 1000)
    try {
      el.currentTime = targetSec
      void el.play().catch(() => {})
    } catch {
      /* ignore */
    }
  }

  const filteredSessions = useMemo(() => {
    const q = sessionSearch.trim().toLowerCase()
    if (!q) return sessionsList
    return sessionsList.filter(
      (s) =>
        s.title.toLowerCase().includes(q) ||
        s.session_key.toLowerCase().includes(q) ||
        s.session_id.toLowerCase().includes(q) ||
        s.models.some((m) => m.toLowerCase().includes(q)),
    )
  }, [sessionsList, sessionSearch])

  const filteredRunTimeline = useMemo(() => {
    const list = runDetail?.timeline ?? []
    if (runCategoryFilter === 'all') return list
    return list.filter((ev) => ev.category === runCategoryFilter)
  }, [runDetail, runCategoryFilter])

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase()
    return traces.filter((t) => {
      if (kindFilter !== 'all' && t.kind !== kindFilter) return false
      if (!q) return true
      const userTxt = typeof t.payload?.user_text === 'string' ? t.payload.user_text : ''
      const replyTxt = typeof t.payload?.reply === 'string' ? t.payload.reply : ''
      const stepsTxt = extractHarnessSteps(t.payload)
        .map((s) => `${s.label} ${s.detail} ${s.thought ?? ''}`)
        .join(' ')
      return (
        t.title.toLowerCase().includes(q) ||
        t.summary.toLowerCase().includes(q) ||
        t.direction.toLowerCase().includes(q) ||
        (t.reasoning || '').toLowerCase().includes(q) ||
        stepsTxt.toLowerCase().includes(q) ||
        (t.model || '').toLowerCase().includes(q) ||
        (t.turn_id || '').toLowerCase().includes(q) ||
        userTxt.toLowerCase().includes(q) ||
        replyTxt.toLowerCase().includes(q)
      )
    })
  }, [traces, kindFilter, search])

  const selected = useMemo(
    () => filtered.find((t) => t.id === selectedId) ?? filtered[0] ?? null,
    [filtered, selectedId],
  )

  const exportSanitizedJson = () => {
    const payload =
      viewMode === 'sessions' && sessionDetail
        ? { exported_at: new Date().toISOString(), session: sessionDetail }
        : { exported_at: new Date().toISOString(), count: filtered.length, traces: filtered }
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download =
      viewMode === 'sessions' && sessionDetail
        ? `alice-session-${sessionDetail.session_key}.json`
        : `alice-debug-dashboard-traces-${Date.now()}.json`
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const llmMeta = (selected?.payload?.llm_meta && typeof selected.payload.llm_meta === 'object'
    ? selected.payload.llm_meta
    : null) as Record<string, unknown> | null
  const usage = (llmMeta?.usage && typeof llmMeta.usage === 'object' ? llmMeta.usage : null) as Record<string, number> | null
  const apiModeStr = typeof llmMeta?.api === 'string' ? llmMeta.api : ''
  const guardToolStr = typeof llmMeta?.harness_action_guard_triggered === 'string' ? llmMeta.harness_action_guard_triggered : ''
  const followupErrStr = typeof llmMeta?.followup_error === 'string' ? llmMeta.followup_error : ''
  const ttftMs = typeof llmMeta?.ttft_ms === 'number' ? llmMeta.ttft_ms : null
  const selectedSteps = selected ? extractHarnessSteps(selected.payload) : []
  const cameraViews = Array.isArray(selected?.payload?.camera_views)
    ? (selected!.payload.camera_views as unknown[]).map(String)
    : []

  return (
    <div className="eng-subpage trace-page">
      <div className="eng-subpage-hd">
        <div>
          <h2>{isEn ? 'Session Logs, Thinking Chain & Replay' : '会话日志、思维链追踪与运行复盘'}</h2>
          <p className="eng-subpage-sub">
            {isEn
              ? 'Organized by chat session (newest on top): inspect every user turn, full ReAct thinking chain, dual-cam VLM input frames & visual analysis, and VLA/Rest-Watcher telemetry.'
              : '默认按独立会话（Session）分组展示，最新会话置顶；点击左侧任意会话即可完整回溯对话内容、每步模型思考、VLM 送审原图与视觉分析、工具入参及机械臂遥测。'}
          </p>
        </div>
        <div className="eng-subpage-actions">
          <button
            type="button"
            className={`eng-chip-btn ${viewMode === 'sessions' ? 'tone-primary' : ''}`}
            onClick={() => setViewMode('sessions')}
          >
            {isEn ? `🗂 Sessions (${sessionsList.length})` : `🗂 按会话查看 (${sessionsList.length})`}
          </button>
          <button
            type="button"
            className={`eng-chip-btn ${viewMode === 'runs' ? 'tone-primary' : ''}`}
            onClick={() => setViewMode('runs')}
          >
            {isEn ? '📼 Runs Video Replay' : '📼 运行录档与视频复盘'}
          </button>
          <button
            type="button"
            className={`eng-chip-btn ${viewMode === 'live' ? 'tone-primary' : ''}`}
            onClick={() => setViewMode('live')}
          >
            {isEn ? `📡 Raw Event Stream (${traces.length})` : `📡 原始事件流 (${traces.length})`}
          </button>

          {viewMode === 'sessions' ? (
            <>
              <button
                type="button"
                className="eng-btn"
                onClick={() => {
                  onRefresh()
                  void loadSessionsList()
                  if (selectedSessionKey) void loadSessionDetail(selectedSessionKey)
                }}
              >
                {sessionsLoading ? (isEn ? 'Loading…' : '刷新中…') : isEn ? 'Refresh' : '刷新'}
              </button>
              <button type="button" className="eng-btn" disabled={!sessionDetail} onClick={exportSanitizedJson}>
                {isEn ? 'Export Session JSON' : '导出本会话 JSON'}
              </button>
              <button
                type="button"
                className="eng-btn"
                disabled={traces.length === 0}
                onClick={() => {
                  onClear()
                  setSessionsList([])
                  setSessionDetail(null)
                  setSelectedSessionKey(null)
                }}
              >
                {isEn ? 'Clear Logs' : '清空记录'}
              </button>
            </>
          ) : viewMode === 'live' ? (
            <>
              <button type="button" className="eng-btn" onClick={onRefresh}>
                {isEn ? 'Refresh' : '刷新'}
              </button>
              <button type="button" className="eng-btn" disabled={filtered.length === 0} onClick={exportSanitizedJson}>
                {isEn ? 'Export Redacted JSON' : '导出脱敏 JSON'}
              </button>
              <button type="button" className="eng-btn" disabled={traces.length === 0} onClick={onClear}>
                {isEn ? 'Clear Logs' : '清空记录'}
              </button>
            </>
          ) : (
            <button type="button" className="eng-btn" onClick={() => void loadRunsList()}>
              {runsLoading ? (isEn ? 'Loading…' : '加载中…') : isEn ? 'Refresh Runs' : '刷新录档列表'}
            </button>
          )}
        </div>
      </div>

      {viewMode === 'sessions' ? (
        <>
          <div className="eng-trace-toolbar">
            <input
              type="text"
              className="eng-input eng-trace-search"
              value={sessionSearch}
              onChange={(e) => setSessionSearch(e.target.value)}
              placeholder={isEn ? 'Search sessions by prompt, session ID, or model…' : '按首句指令、Session ID 或模型名称搜索会话…'}
            />
            <label className="eng-inline-toggle">
              <input
                type="checkbox"
                checked={includeSystemSessions}
                onChange={(e) => setIncludeSystemSessions(e.target.checked)}
              />
              <span>{isEn ? 'Include standalone hardware/benchmark events' : '显示无对话的纯硬件/评测事件'}</span>
            </label>
            <span className="eng-mono-muted">
              {isEn ? `${filteredSessions.length} session(s) · newest on top` : `共 ${filteredSessions.length} 个会话 · 最新在顶`}
            </span>
          </div>

          <div className="eng-trace-split">
            {/* Left Sidebar: Sessions List (Newest First) */}
            <div className="eng-card eng-trace-list-pane">
              <div className="eng-card-hd">
                <span>{isEn ? 'Sessions (Newest First)' : '会话列表（最新在最上）'}</span>
              </div>
              <div className="eng-trace-list">
                {filteredSessions.length === 0 ? (
                  <div className="eng-empty-state">
                    {isEn
                      ? 'No sessions recorded yet. Send a command in Cockpit or click "New Chat" to create a new session.'
                      : '暂无会话日志。在「🏠 主控台」发送指令或点击「新对话」开启新会话后，这里将按时间倒序自动归档每个会话。'}
                  </div>
                ) : (
                  filteredSessions.map((sess) => (
                    <button
                      key={sess.session_key}
                      type="button"
                      className={`eng-trace-row ${selectedSessionKey === sess.session_key ? 'selected' : ''} st-${sess.status}`}
                      onClick={() => {
                        setSelectedSessionKey(sess.session_key)
                        setShowHwEvents(false)
                        setShowRawSessionJson(false)
                      }}
                    >
                      <div className="eng-trace-row-top">
                        <span className={`eng-kind-badge ${sess.is_system_only ? 'kind-vla_ipc' : 'kind-llm_turn'}`}>
                          {sess.is_system_only ? 'SYS' : isEn ? 'SESSION' : '会话'}
                        </span>
                        <strong className="eng-trace-row-title">{sess.title}</strong>
                        <span className="eng-mono-muted">{shortDateTime(sess.last_timestamp_iso)}</span>
                      </div>
                      <div className="eng-trace-row-mid">
                        {sess.session_key}
                        {sess.models.length > 0 ? ` · ${sess.models.join(', ')}` : ''}
                      </div>
                      <div className="eng-trace-row-foot">
                        <div className="eng-trace-row-tags">
                          <span className="eng-pill neutral">
                            {isEn ? `${sess.turn_count} turns` : `${sess.turn_count} 轮对话`}
                          </span>
                          {sess.tool_call_count > 0 && (
                            <span className="eng-pill ok">
                              ⚙ {sess.tool_call_count}{isEn ? ' tools' : ' 工具'}
                            </span>
                          )}
                          {sess.vlm_count > 0 && (
                            <span className="eng-pill ok">
                              👁 {sess.vlm_count}{isEn ? ' VLM' : ' 识物'}
                            </span>
                          )}
                          {sess.has_reasoning && (
                            <span className="eng-pill cot">{isEn ? '🧠 CoT' : '🧠 思维链'}</span>
                          )}
                          {sess.status === 'error' && <span className="eng-pill err">ERR</span>}
                          {sess.status === 'warning' && <span className="eng-pill warn">WARN</span>}
                        </div>
                      </div>
                    </button>
                  ))
                )}
              </div>
            </div>

            {/* Right Pane: Selected Session Conversation + Full Thinking Chain + Tool/VLM Calls */}
            <div className="eng-card eng-trace-detail-pane">
              {sessionDetailLoading ? (
                <div className="eng-empty-state">{isEn ? 'Loading session details…' : '正在加载该会话详情…'}</div>
              ) : !sessionDetail ? (
                <div className="eng-empty-state">
                  {isEn
                    ? 'Select a session on the left to inspect its full conversation, step-by-step thinking chain, VLM vision analysis, and tool calls.'
                    : '在左侧点击任意会话，即可查看该会话的完整对话、逐步骤思维链、VLM 看图分析与工具调用详情。'}
                </div>
              ) : (
                <div className="eng-trace-detail-scroll">
                  <div className="eng-trace-detail-hd">
                    <div>
                      <strong>🗂 {sessionDetail.title}</strong>
                      <div className="eng-mono-muted" style={{ marginTop: 4 }}>
                        Session: {sessionDetail.session_key} · {shortDateTime(sessionDetail.started_at_iso)} →{' '}
                        {shortDateTime(sessionDetail.last_timestamp_iso)}
                        {sessionDetail.models.length > 0 ? ` · ${sessionDetail.models.join(' / ')}` : ''}
                      </div>
                    </div>
                    <div className="eng-trace-detail-badges">
                      <span
                        className={`eng-pill ${
                          sessionDetail.status === 'ok'
                            ? 'ok'
                            : sessionDetail.status === 'error'
                              ? 'err'
                              : 'warn'
                        }`}
                      >
                        {sessionDetail.status.toUpperCase()}
                      </span>
                      <span className="eng-pill neutral">
                        {sessionDetail.turn_count} {isEn ? 'turns' : '轮'} · {sessionDetail.tool_call_count}{' '}
                        {isEn ? 'tools' : '工具'} · {sessionDetail.vlm_count} VLM
                      </span>
                    </div>
                  </div>

                  {/* Multi-VLM Distinct Measured Hz & Chronological Segment Comparison Strip */}
                  {sessionDetail.vlm_model_breakdown && sessionDetail.vlm_model_breakdown.length > 0 && (
                    <div className="eng-vlm-hz-strip" aria-label={isEn ? 'Per-VLM Observation Rates' : '会话内各 VLM 观测频率对比'}>
                      <div className="eng-vlm-hz-hd">
                        <strong>
                          {isEn ? '📡 Per-VLM Observation Rates in Session' : '📡 本会话各 VLM 实测观测频率（分模型统计）'}
                        </strong>
                        {sessionDetail.vlm_model_breakdown.length > 1 && (
                          <span className="eng-pill ok">
                            {isEn
                              ? `${sessionDetail.vlm_model_breakdown.length} VLM models switched`
                              : `同会话切换 ${sessionDetail.vlm_model_breakdown.length} 个 VLM`}
                          </span>
                        )}
                      </div>
                      <div className="eng-vlm-hz-cards">
                        {sessionDetail.vlm_model_breakdown.map((row) => (
                          <div
                            key={`${row.provider}:${row.model}:${row.tier}`}
                            className="eng-vlm-hz-card"
                          >
                            <div className="eng-vlm-hz-model">
                              <strong>{row.model}</strong>
                              <span className="eng-mono-muted">
                                {row.provider} · {row.tier}
                              </span>
                            </div>
                            <div className="eng-vlm-hz-metrics">
                              <span className="eng-pill ok">{row.effective_hz.toFixed(2)} Hz</span>
                              <span className="eng-mono-muted">
                                {row.count}
                                {isEn ? ' obs' : '次'}
                                {row.latency_p50_ms !== null ? ` · p50 ${Math.round(row.latency_p50_ms)}ms` : ''}
                                {row.latency_p95_ms !== null ? ` / p95 ${Math.round(row.latency_p95_ms)}ms` : ''}
                              </span>
                            </div>
                          </div>
                        ))}
                      </div>
                      {sessionDetail.vlm_rate_segments && sessionDetail.vlm_rate_segments.length > 1 && (
                        <div className="eng-vlm-seg-timeline">
                          <span className="eng-mono-muted">{isEn ? 'Timeline:' : '切换时段：'}</span>
                          {sessionDetail.vlm_rate_segments.map((seg, si) => (
                            <span key={seg.segment_index} className="eng-vlm-seg-chip">
                              #{seg.segment_index} {seg.model} ({seg.measured_hz.toFixed(2)} Hz · {seg.observation_count}
                              {isEn ? 'x' : '次'})
                              {si < (sessionDetail.vlm_rate_segments?.length ?? 0) - 1 ? ' → ' : ''}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {/* Chronological Conversation Turns */}
                  {sessionDetail.turns.length === 0 ? (
                    <div className="eng-muted-box">
                      {isEn
                        ? 'This session contains only hardware/IPC state events (expand below).'
                        : '该会话仅包含硬件连接/IPC 状态事件，请展开下方硬件事件列表查看。'}
                    </div>
                  ) : (
                    <div className="eng-sess-turns-list">
                      {sessionDetail.turns.map((turn, idx) => {
                        const tUsage =
                          turn.llm_meta && typeof turn.llm_meta.usage === 'object'
                            ? (turn.llm_meta.usage as Record<string, number>)
                            : null
                        const jsonOpen = Boolean(expandedTurnJson[turn.turn_id])
                        return (
                          <div key={turn.turn_id} className={`eng-sess-turn-card st-${turn.status}`}>
                            <div className="eng-sess-turn-hd">
                              <div className="eng-sess-turn-hd-left">
                                <span className="eng-pill neutral">
                                  {isEn ? `Turn #${idx + 1}` : `第 ${idx + 1} 轮`}
                                </span>
                                <strong>{turn.model || turn.provider || 'Agent'}</strong>
                                {turn.react_rounds > 0 && (
                                  <span className="eng-pill ok">ReAct {turn.react_rounds}R</span>
                                )}
                                <span
                                  className={`eng-pill ${
                                    turn.status === 'ok' ? 'ok' : turn.status === 'error' ? 'err' : 'warn'
                                  }`}
                                >
                                  {turn.status.toUpperCase()}
                                </span>
                              </div>
                              <div className="eng-mono-muted">
                                {shortTime(turn.started_at_iso)}
                                {turn.latency_ms !== null ? ` · ${(turn.latency_ms / 1000).toFixed(2)}s` : ''}
                                {tUsage
                                  ? ` · in:${tUsage.input_tokens ?? 0} cot:${tUsage.reasoning_tokens ?? 0} out:${tUsage.output_tokens ?? 0}`
                                  : ''}
                              </div>
                            </div>

                            {/* User Prompt */}
                            {turn.user_text && (
                              <div className="eng-sess-user-msg">
                                <span className="eng-sess-role-tag user">{isEn ? '👤 User' : '👤 用户'}</span>
                                <div className="eng-pre-wrap">{turn.user_text}</div>
                              </div>
                            )}

                            {/* Comprehensive Step-by-Step Thinking Chain & Vision/Tool Calls */}
                            {turn.harness_steps.length > 0 && (
                              <div className="eng-trace-section" style={{ marginTop: 8, marginBottom: 8 }}>
                                <h4>
                                  {isEn
                                    ? `⛓ Complete Thinking Chain & Tool Execution (${turn.harness_steps.length} steps)`
                                    : `⛓ 完整思维链与执行步骤（${turn.harness_steps.length} 步）`}
                                </h4>
                                <ol className="eng-step-timeline">
                                  {turn.harness_steps.map((st) => (
                                    <li key={st.step} className={`eng-step-item st-${st.status}`}>
                                      <span className="eng-step-num">{st.step}</span>
                                      <div className="eng-step-content">
                                        <div className="eng-step-top">
                                          <strong>{st.label}</strong>
                                          <span className="eng-step-stage">{st.stage}</span>
                                          <span className="eng-step-ms">{st.latency_ms} ms</span>
                                        </div>
                                        <StepThoughtDetails step={st} isEn={isEn} />
                                      </div>
                                    </li>
                                  ))}
                                </ol>
                              </div>
                            )}

                            {/* Full Consolidated Reasoning Text (if not already completely captured inside steps) */}
                            {turn.reasoning && (
                              <details className="eng-sess-details">
                                <summary>
                                  {isEn
                                    ? `🧠 Full Consolidated Reasoning Transcript (${turn.reasoning.length} chars)`
                                    : `🧠 完整思考链原文汇总（${turn.reasoning.length} 字）`}
                                </summary>
                                <pre className="eng-cot-pre" style={{ marginTop: 6 }}>
                                  {turn.reasoning}
                                </pre>
                              </details>
                            )}

                            {/* Assistant Reply */}
                            {turn.reply_text && (
                              <div className="eng-sess-bot-msg">
                                <span className="eng-sess-role-tag bot">{isEn ? '🤖 Alice' : '🤖 Alice 回复'}</span>
                                <div className="eng-pre-wrap">{turn.reply_text}</div>
                              </div>
                            )}

                            {/* Tool Call Raw Arguments & Results */}
                            {turn.tool_calls.length > 0 && (
                              <div style={{ marginTop: 6 }}>
                                <button
                                  type="button"
                                  className="eng-mini-btn"
                                  onClick={() =>
                                    setExpandedTurnJson((prev) => ({ ...prev, [turn.turn_id]: !jsonOpen }))
                                  }
                                >
                                  {jsonOpen ? '▾' : '▸'}{' '}
                                  {isEn
                                    ? `Tool Call I/O JSON (${turn.tool_calls.length})`
                                    : `查看工具调用完整入参/出参 JSON（${turn.tool_calls.length} 次）`}
                                </button>
                                {jsonOpen && (
                                  <pre className="eng-code-block" style={{ marginTop: 6 }}>
                                    {JSON.stringify(turn.tool_calls, null, 2)}
                                  </pre>
                                )}
                              </div>
                            )}
                          </div>
                        )
                      })}
                    </div>
                  )}

                  {/* Collapsible Hardware IPC & WS Events attached to this Session */}
                  {sessionDetail.hardware_events.length > 0 && (
                    <div className="eng-trace-section" style={{ marginTop: 12 }}>
                      <button
                        type="button"
                        className="eng-mini-btn"
                        onClick={() => setShowHwEvents((v) => !v)}
                      >
                        {showHwEvents ? '▾' : '▸'}{' '}
                        {isEn
                          ? `Hardware IPC & WS Events (${sessionDetail.hardware_events.length})`
                          : `🔌 关联硬件 IPC / WS 状态事件（${sessionDetail.hardware_events.length} 条）`}
                      </button>
                      {showHwEvents && (
                        <ol className="eng-step-timeline" style={{ marginTop: 8 }}>
                          {sessionDetail.hardware_events.map((hw) => (
                            <li key={hw.id} className={`eng-step-item st-${hw.status}`}>
                              <span className="eng-step-num">{shortTime(hw.timestamp_iso)}</span>
                              <div className="eng-step-content">
                                <div className="eng-step-top">
                                  <strong>{hw.title}</strong>
                                  <span className="eng-step-stage">{kindLabel(hw.kind)}</span>
                                </div>
                                <div className="eng-step-detail">{hw.summary || hw.direction}</div>
                              </div>
                            </li>
                          ))}
                        </ol>
                      )}
                    </div>
                  )}

                  {/* Collapsible Raw Redacted Session JSON */}
                  <div className="eng-trace-section" style={{ marginTop: 10 }}>
                    <button
                      type="button"
                      className="eng-mini-btn"
                      onClick={() => setShowRawSessionJson((v) => !v)}
                    >
                      {showRawSessionJson ? '▾' : '▸'}{' '}
                      {isEn
                        ? `Raw Redacted Session Events (${sessionDetail.raw_events.length})`
                        : `{} 本会话全部原始脱敏报文（${sessionDetail.raw_events.length} 条）`}
                    </button>
                    {showRawSessionJson && (
                      <pre className="eng-code-block" style={{ marginTop: 8 }}>
                        {JSON.stringify(sessionDetail.raw_events, null, 2)}
                      </pre>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        </>
      ) : viewMode === 'runs' ? (
        <>
          {runsStorage && (
            <div className="eng-trace-toolbar" style={{ justifyContent: 'space-between' }}>
              <span>
                {isEn
                  ? `Runs: ${runsStorage.total_runs} total (${runsStorage.runs_with_video} with MP4) · Video: ${runsStorage.video_total_mb.toFixed(1)} MB / ${runsStorage.video_max_total_gb} GB cap · Logs & VLM frames: ${runsStorage.logs_total_mb.toFixed(2)} MB (never pruned)`
                  : `已归档 ${runsStorage.total_runs} 场（含视频 ${runsStorage.runs_with_video} 场）· 视频占用 ${runsStorage.video_total_mb.toFixed(1)} MB / 上限 ${runsStorage.video_max_total_gb} GB（最多保留 ${runsStorage.video_max_runs} 场 MP4）· 全量日志与 VLM 原图 ${runsStorage.logs_total_mb.toFixed(2)} MB（永久保留）`}
              </span>
            </div>
          )}

          <div className="eng-trace-split">
            <div className="eng-card eng-trace-list-pane">
              <div className="eng-card-hd">
                <span>{isEn ? 'Recorded Runs (Newest First)' : '历史运行场次（最新在顶）'}</span>
              </div>
              <div className="eng-trace-list">
                {runsList.length === 0 ? (
                  <div className="eng-empty-state">
                    {isEn
                      ? 'No persisted runs found under temp/runs/ yet. Connect SO-101 or trigger a VLM ReAct turn to generate a correlated run archive.'
                      : '当前 temp/runs/ 尚无运行录档。连接 SO-101 或发起一次 VLM 盘点/分拣后，此处将展示完整时间线、VLM 原图、语音与视频复盘。'}
                  </div>
                ) : (
                  runsList.map((run) => {
                    const hasVideo = (run.files?.video_files?.length ?? 0) > 0
                    const guards = run.counters?.hallucination_guards ?? 0
                    return (
                      <button
                        key={run.run_id}
                        type="button"
                        className={`eng-trace-row ${selectedRunId === run.run_id ? 'selected' : ''} ${guards > 0 ? 'st-warning' : 'st-ok'}`}
                        onClick={() => setSelectedRunId(run.run_id)}
                      >
                        <div className="eng-trace-row-top">
                          <span className={`eng-kind-badge ${hasVideo ? 'kind-vlm_inspect' : 'kind-ws_event'}`}>
                            {hasVideo ? '🎬 MP4' : run.video_pruned_at ? '✂ 已清视频' : '📝 全量日志'}
                          </span>
                          <strong className="eng-trace-row-title">{run.run_id}</strong>
                          <span className="eng-mono-muted">{run.duration_s != null ? `${run.duration_s}s` : run.status}</span>
                        </div>
                        <div className="eng-trace-row-mid">
                          VLM: {run.orchestrator_vlm?.model ?? '—'} · Voice: {run.voice_tier ?? '—'} · {run.trigger}
                        </div>
                        <div className="eng-trace-row-foot">
                          <div className="eng-trace-row-tags">
                            <span className="eng-pill neutral">ReAct {run.counters?.react_turns ?? 0}</span>
                            <span className="eng-pill neutral">VLM {run.counters?.vlm_inspections ?? 0}</span>
                            <span className="eng-pill neutral">VLA {run.counters?.rollouts ?? 0}</span>
                            <span className="eng-pill neutral">语音 {run.counters?.voice_events ?? 0}</span>
                            {guards > 0 && <span className="eng-pill err">⚠ 幻觉拦截 {guards}</span>}
                          </div>
                        </div>
                      </button>
                    )
                  })
                )}
              </div>
            </div>

            <div className="eng-card eng-trace-detail-pane">
              {runDetailLoading ? (
                <div className="eng-empty-state">{isEn ? 'Loading run detail…' : '正在加载该场运行录档…'}</div>
              ) : !runDetail ? (
                <div className="eng-empty-state">
                  {isEn ? 'Select a run on the left to inspect correlated video, audio, VLM frames, and timeline.' : '在左侧选择任意一场运行录档以查看视频、双轨音频、VLM 实发原图与统一时间线。'}
                </div>
              ) : (
                <div className="eng-trace-detail-scroll">
                  <div className="eng-trace-detail-hd">
                    <div>
                      <strong>📼 {runDetail.manifest.run_id}</strong>
                      <div className="eng-mono-muted" style={{ marginTop: 4 }}>
                        {runDetail.manifest.started_at_iso} → {runDetail.manifest.ended_at_iso ?? 'RUNNING'} · VLM{' '}
                        {runDetail.manifest.orchestrator_vlm?.model ?? '—'}
                      </div>
                    </div>
                    <div className="eng-trace-detail-badges">
                      {runDetail.manifest.files?.report && (
                        <a
                          className="eng-btn"
                          href={`/api/runs/${encodeURIComponent(runDetail.manifest.run_id)}/files/${runDetail.manifest.files.report}`}
                          target="_blank"
                          rel="noreferrer"
                        >
                          📄 report.md
                        </a>
                      )}
                      {runDetail.manifest.files?.subtitles && (
                        <a
                          className="eng-btn"
                          href={`/api/runs/${encodeURIComponent(runDetail.manifest.run_id)}/files/${runDetail.manifest.files.subtitles}`}
                          target="_blank"
                          rel="noreferrer"
                        >
                          💬 subtitles.srt
                        </a>
                      )}
                    </div>
                  </div>

                  {(runDetail.manifest.files?.video_files?.length ?? 0) > 0 ? (
                    <div className="eng-trace-section">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                        <h4>{isEn ? '🎬 Synchronized Video (Click any timeline event below to seek)' : '🎬 三摄同步视频（点击下方任意事件即精准跳转至对应秒数）'}</h4>
                        <div className="eng-filter-pills">
                          {(runDetail.manifest.files?.video_files ?? []).map((vf) => (
                            <button
                              key={vf}
                              type="button"
                              className={`eng-chip-btn ${selectedVideoRel === vf ? 'tone-primary' : ''}`}
                              onClick={() => setSelectedVideoRel(vf)}
                            >
                              {vf.replace('video/', '')}
                            </button>
                          ))}
                        </div>
                      </div>
                      {selectedVideoRel && (
                        <video
                          ref={videoRef}
                          key={`${runDetail.manifest.run_id}/${selectedVideoRel}`}
                          src={`/api/runs/${encodeURIComponent(runDetail.manifest.run_id)}/files/${selectedVideoRel}`}
                          controls
                          style={{ width: '100%', maxHeight: 360, borderRadius: 8, background: '#070b10' }}
                        />
                      )}
                    </div>
                  ) : (
                    <div className="eng-muted-box" style={{ marginBottom: 12 }}>
                      {runDetail.manifest.video_pruned_at
                        ? `本场视频已按滚动配额于 ${runDetail.manifest.video_pruned_at} 自动清理，下方全量时间线、VLM 原图、ReAct 链路与语音记录完好无损。`
                        : '本场运行未开启视频录像（仅保留完整结构化日志、VLM 原图与语音记录）。'}
                    </div>
                  )}

                  {(runDetail.manifest.files?.audio_files?.length ?? 0) > 0 && (
                    <div className="eng-trace-section">
                      <h4>{isEn ? '🎙 Dual-Track Voice Audio' : '🎙 语音双轨录音'}</h4>
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 10 }}>
                        {(runDetail.manifest.files?.audio_files ?? []).map((af) => (
                          <div key={af} className="eng-io-box">
                            <div className="eng-mono-muted" style={{ marginBottom: 4 }}>{af}</div>
                            <audio
                              controls
                              src={`/api/runs/${encodeURIComponent(runDetail.manifest.run_id)}/files/${af}`}
                              style={{ width: '100%', height: 32 }}
                            />
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {runDetail.vlm_inspections.length > 0 && (
                    <div className="eng-trace-section">
                      <h4>
                        {isEn
                          ? `👁 Exact VLM Input Frames & Counts (${runDetail.vlm_inspections.length})`
                          : `👁 VLM 实际送审双摄原图与识别结论（${runDetail.vlm_inspections.length} 次）`}
                      </h4>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                        {runDetail.vlm_inspections.map((insp, idx) => {
                          const frames = (
                            (insp.frames && typeof insp.frames === 'object'
                              ? insp.frames
                              : insp.frame_files && typeof insp.frame_files === 'object'
                                ? insp.frame_files
                                : {}) as Record<string, string>
                          )
                          const tMs = typeof insp.t_rel_ms === 'number' ? insp.t_rel_ms : 0
                          return (
                            <div key={String(insp.inspection_id ?? idx)} className="eng-io-box">
                              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                                <strong>
                                  {String(insp.inspection_id ?? `insp-${idx + 1}`)} · {formatRelTime(tMs)} · {String(insp.provider ?? '')}/{String(insp.model ?? '')}
                                </strong>
                                <span className="eng-mono-muted">{String(insp.latency_ms ?? 0)} ms</span>
                              </div>
                              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'flex-start' }}>
                                {Object.entries(frames).map(([viewName, relPath]) => (
                                  <div key={viewName} style={{ textAlign: 'center' }}>
                                    <img
                                      src={`/api/runs/${encodeURIComponent(runDetail.manifest.run_id)}/files/${relPath}`}
                                      alt={`${viewName} VLM input`}
                                      style={{ maxWidth: 200, maxHeight: 150, borderRadius: 6, border: '1px solid rgba(255,255,255,0.14)' }}
                                    />
                                    <div className="eng-mono-muted">{viewName.toUpperCase()}</div>
                                  </div>
                                ))}
                                <pre className="eng-code-block" style={{ flex: 1, minWidth: 220, margin: 0, maxHeight: 165 }}>
                                  {JSON.stringify(insp.inventory ?? insp.parsed ?? {}, null, 2)}
                                </pre>
                              </div>
                            </div>
                          )
                        })}
                      </div>
                    </div>
                  )}

                  <div className="eng-trace-section">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                      <h4>
                        {isEn
                          ? `⛓ Unified Correlated Timeline (${filteredRunTimeline.length} events)`
                          : `⛓ 统一对齐时间线（${filteredRunTimeline.length} 条 · 点击跳转视频时间点）`}
                      </h4>
                      <div className="eng-filter-pills">
                        {(['all', 'voice', 'react', 'vlm', 'robot', 'guard'] as const).map((cat) => (
                          <button
                            key={cat}
                            type="button"
                            className={`eng-chip-btn ${runCategoryFilter === cat ? 'tone-primary' : ''}`}
                            onClick={() => setRunCategoryFilter(cat)}
                          >
                            {cat.toUpperCase()}
                          </button>
                        ))}
                      </div>
                    </div>
                    <ol className="eng-step-timeline">
                      {filteredRunTimeline.map((ev) => (
                        <li
                          key={ev.seq}
                          className={`eng-step-item ${ev.category === 'guard' ? 'st-error' : 'st-ok'}`}
                          onClick={() => seekToEvent(ev)}
                          style={{ cursor: selectedVideoRel ? 'pointer' : 'default' }}
                          title={selectedVideoRel ? `点击跳转视频至 ${formatRelTime(ev.t_rel_ms)}` : undefined}
                        >
                          <span className="eng-step-num">{formatRelTime(ev.t_rel_ms)}</span>
                          <div className="eng-step-content">
                            <div className="eng-step-top">
                              <strong>
                                [{ev.category.toUpperCase()}] {ev.event_type}
                              </strong>
                              <span className="eng-step-stage">
                                {[ev.turn_id, ev.task_id, ev.inspection_id, ev.pick_id].filter(Boolean).join(' · ') || `#${ev.seq}`}
                              </span>
                            </div>
                            <div className="eng-step-detail">{ev.summary}</div>
                          </div>
                        </li>
                      ))}
                    </ol>
                  </div>
                </div>
              )}
            </div>
          </div>
        </>
      ) : (
        <>
          <div className="eng-trace-toolbar">
            <div className="eng-filter-pills">
              {KIND_FILTERS.map((f) => (
                <button
                  key={f.id}
                  type="button"
                  className={`eng-chip-btn ${kindFilter === f.id ? 'tone-primary' : ''}`}
                  onClick={() => setKindFilter(f.id)}
                >
                  {isEn ? f.en : f.zh}
                </button>
              ))}
            </div>
            <input
              type="text"
              className="eng-input eng-trace-search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder={isEn ? 'Search steps, tool names, prompts, models, turn_id…' : '搜索流程步骤、工具名、指令、模型、turn_id…'}
            />
            <span className="eng-mono-muted">
              {isEn ? `Showing ${filtered.length} / ${traces.length}` : `显示 ${filtered.length} / ${traces.length} 条`}
            </span>
          </div>

          <div className="eng-trace-split">
            <div className="eng-card eng-trace-list-pane">
              <div className="eng-card-hd">
                <span>{isEn ? 'Live Interaction Feed (Newest First)' : '原始交互事件流（最新在顶）'}</span>
              </div>
              <div className="eng-trace-list">
                {filtered.length === 0 ? (
                  <div className="eng-empty-state">
                    {isEn
                      ? 'No trace records yet. Switch back to "🏠 Cockpit" and send a command to inspect the live Harness chain.'
                      : '暂无交互记录。切回「🏠 主控台」发送一条指令后，此处将实时捕获完整 Harness 步骤链、工具入参/出参与 VLA IPC 报文。'}
                  </div>
                ) : (
                  filtered.map((item) => {
                    const stepsCount = extractHarnessSteps(item.payload).length
                    return (
                      <button
                        key={item.id}
                        type="button"
                        className={`eng-trace-row ${selected?.id === item.id ? 'selected' : ''} st-${item.status}`}
                        onClick={() => setSelectedId(item.id)}
                      >
                        <div className="eng-trace-row-top">
                          <span className={`eng-kind-badge kind-${item.kind}`}>{kindLabel(item.kind)}</span>
                          <strong className="eng-trace-row-title">
                            #{item.seq} {item.title}
                          </strong>
                          <span className="eng-mono-muted">{shortTime(item.timestamp_iso)}</span>
                        </div>
                        <div className="eng-trace-row-mid">{item.direction}</div>
                        <div className="eng-trace-row-foot">
                          <span className="eng-trace-row-sum">{item.summary || '—'}</span>
                          <div className="eng-trace-row-tags">
                            {stepsCount > 0 && <span className="eng-pill ok">⛓ {stepsCount}{isEn ? ' steps' : '步'}</span>}
                            {item.has_reasoning && (
                              <span className="eng-pill cot">
                                🧠 {isEn ? `CoT ${item.reasoning.length}c` : `思考 ${item.reasoning.length}字`}
                              </span>
                            )}
                            {item.latency_ms !== null && <span className="eng-pill neutral">{item.latency_ms} ms</span>}
                          </div>
                        </div>
                      </button>
                    )
                  })
                )}
              </div>
            </div>

            <div className="eng-card eng-trace-detail-pane">
              {!selected ? (
                <div className="eng-empty-state">
                  {isEn
                    ? 'Select any trace record on the left to inspect its step-by-step Harness execution chain, latencies, and redacted JSON payload.'
                    : '在左侧点击任意交互记录以查看 Harness 逐步骤执行链、耗时拆解与完整脱敏 JSON。'}
                </div>
              ) : (
                <div className="eng-trace-detail-scroll">
                  <div className="eng-trace-detail-hd">
                    <div>
                      <span className={`eng-kind-badge kind-${selected.kind}`}>{kindLabel(selected.kind)}</span>{' '}
                      <strong>
                        #{selected.seq} {selected.title}
                      </strong>
                      <div className="eng-mono-muted" style={{ marginTop: 4 }}>
                        {selected.direction} · {selected.timestamp_iso}
                      </div>
                    </div>
                    <div className="eng-trace-detail-badges">
                      <span className={`eng-pill ${selected.status === 'ok' ? 'ok' : selected.status === 'error' ? 'err' : 'warn'}`}>
                        {selected.status.toUpperCase()}
                      </span>
                      {selected.latency_ms !== null && <span className="eng-pill neutral">{selected.latency_ms} ms</span>}
                    </div>
                  </div>

                  {(usage || llmMeta || cameraViews.length > 0) && (
                    <div className="eng-trace-metrics">
                      {selected.model && (
                        <div>
                          <span>{isEn ? 'Model' : '模型'}</span>
                          <strong>{selected.model}</strong>
                        </div>
                      )}
                      {apiModeStr && (
                        <div>
                          <span>{isEn ? 'API Mode' : 'API 协议'}</span>
                          <strong>{apiModeStr}</strong>
                        </div>
                      )}
                      {cameraViews.length > 0 && (
                        <div>
                          <span>{isEn ? 'AI Vision Views' : 'AI 视觉视角'}</span>
                          <strong>
                            {cameraViews.map((v) => v.toUpperCase()).join(' + ')}
                            {isEn ? ' (No MAIN)' : '（不含 MAIN）'}
                          </strong>
                        </div>
                      )}
                      {ttftMs !== null && (
                        <div>
                          <span>{isEn ? 'TTFT' : '首字延迟 TTFT'}</span>
                          <strong>{ttftMs} ms</strong>
                        </div>
                      )}
                      {usage && (
                        <div>
                          <span>Input Tokens</span>
                          <strong>{usage.input_tokens ?? 0}</strong>
                        </div>
                      )}
                      {usage && (
                        <div>
                          <span>Output Tokens</span>
                          <strong>{usage.output_tokens ?? 0}</strong>
                        </div>
                      )}
                      {usage && (usage.reasoning_tokens ?? 0) > 0 && (
                        <div>
                          <span>Model Thinking Tokens</span>
                          <strong>{usage.reasoning_tokens}</strong>
                        </div>
                      )}
                      {guardToolStr && (
                        <div>
                          <span>Action Guard</span>
                          <strong>{guardToolStr}</strong>
                        </div>
                      )}
                      {followupErrStr && (
                        <div>
                          <span>{isEn ? 'Round-2 Error' : 'Round-2 错误'}</span>
                          <strong>{followupErrStr}</strong>
                        </div>
                      )}
                    </div>
                  )}

                  {selectedSteps.length > 0 && (
                    <div className="eng-trace-section">
                      <h4>
                        {isEn
                          ? `⛓ Harness Execution Chain (${selectedSteps.length} steps)`
                          : `⛓ Harness 编排流程链（${selectedSteps.length} 步全链路留档）`}
                      </h4>
                      <ol className="eng-step-timeline">
                        {selectedSteps.map((st) => (
                          <li key={st.step} className={`eng-step-item st-${st.status}`}>
                            <span className="eng-step-num">{st.step}</span>
                            <div className="eng-step-content">
                              <div className="eng-step-top">
                                <strong>{st.label}</strong>
                                <span className="eng-step-stage">{st.stage}</span>
                                <span className="eng-step-ms">{st.latency_ms} ms</span>
                              </div>
                              <StepThoughtDetails step={st} isEn={isEn} />
                            </div>
                          </li>
                        ))}
                      </ol>
                    </div>
                  )}

                  {selected.has_reasoning ? (
                    <div className="eng-trace-section">
                      <h4>{isEn ? '🧠 Model Deep-Reasoning Output' : '🧠 模型侧深度思考与视觉分析'}</h4>
                      <pre className="eng-cot-pre">{selected.reasoning}</pre>
                    </div>
                  ) : selected.kind === 'llm_turn' ? (
                    <div className="eng-muted-box">
                      {isEn
                        ? 'No model-side reasoning text emitted for this turn. Check the step-by-step chain above or switch Think to low/medium/high.'
                        : '该轮未返回独立推理文本；可查看上方每步决策依据，或在主控台将「思考」设为 low/medium/high。'}
                    </div>
                  ) : null}

                  {selected.kind === 'llm_turn' && (
                    <div className="eng-trace-section">
                      <h4>{isEn ? 'User Prompt & Final Reply' : '对话输入与最终回复'}</h4>
                      <div className="eng-io-pair">
                        <div>
                          <span className="eng-io-label">{isEn ? 'User Input' : '用户输入 (User)'}</span>
                          <div className="eng-io-box">{String(selected.payload.user_text ?? '')}</div>
                        </div>
                        <div>
                          <span className="eng-io-label">{isEn ? 'Alice Reply (Assistant)' : 'Alice 回复 (Assistant)'}</span>
                          <div className="eng-io-box">{String(selected.payload.reply ?? '')}</div>
                        </div>
                      </div>
                    </div>
                  )}

                  <div className="eng-trace-section">
                    <h4>{isEn ? 'Full Redacted Structured Payload' : '完整结构化交互载荷（已自动脱敏）'}</h4>
                    <pre className="eng-code-block">{JSON.stringify(selected.payload, null, 2)}</pre>
                  </div>
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  )
}
