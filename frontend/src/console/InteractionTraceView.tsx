import { useMemo, useState } from 'react'

export interface HarnessStepRecord {
  step: number
  stage: string
  label: string
  status: 'ok' | 'warning' | 'error' | 'skipped' | string
  latency_ms: number
  detail: string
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
    }))
}

export function InteractionTraceView({ traces, onRefresh, onClear, uiLang = 'zh' }: InteractionTraceViewProps) {
  const isEn = uiLang === 'en'
  const [kindFilter, setKindFilter] = useState<string>('all')
  const [search, setSearch] = useState<string>('')
  const [selectedId, setSelectedId] = useState<string | null>(null)

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase()
    return traces.filter((t) => {
      if (kindFilter !== 'all' && t.kind !== kindFilter) return false
      if (!q) return true
      const userTxt = typeof t.payload?.user_text === 'string' ? t.payload.user_text : ''
      const replyTxt = typeof t.payload?.reply === 'string' ? t.payload.reply : ''
      const stepsTxt = extractHarnessSteps(t.payload)
        .map((s) => `${s.label} ${s.detail}`)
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
    const blob = new Blob(
      [JSON.stringify({ exported_at: new Date().toISOString(), count: filtered.length, traces: filtered }, null, 2)],
      { type: 'application/json' },
    )
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `alice-debug-dashboard-traces-${Date.now()}.json`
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
          <h2>{isEn ? 'Harness Execution Traces & Interaction Debugger' : 'Harness 流程追踪与信息交互调试台'}</h2>
          <p className="eng-subpage-sub">
            {isEn
              ? 'Records every Harness orchestration turn (preemption → prompt compilation → ReAct reasoning → ToolExecutor → dual-cam VLM → VLA IPC → summary) with automatic key and host-path redaction.'
              : '完整记录每一轮 Harness 编排步骤链（意图分流 → Prompt 编译 → 旗舰模型决策 → ToolExecutor → 双机器人视角 VLM → VLA IPC → 事实汇总），所有密钥与本机路径自动脱敏。'}
          </p>
        </div>
        <div className="eng-subpage-actions">
          <button type="button" className="eng-btn" onClick={onRefresh}>
            {isEn ? 'Refresh' : '刷新'}
          </button>
          <button type="button" className="eng-btn" disabled={filtered.length === 0} onClick={exportSanitizedJson}>
            {isEn ? 'Export Redacted JSON' : '导出脱敏 JSON'}
          </button>
          <button type="button" className="eng-btn" disabled={traces.length === 0} onClick={onClear}>
            {isEn ? 'Clear Logs' : '清空记录'}
          </button>
        </div>
      </div>

      {/* Filter & Search Bar */}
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

      {/* Master-Detail Split */}
      <div className="eng-trace-split">
        <div className="eng-card eng-trace-list-pane">
          <div className="eng-card-hd">
            <span>{isEn ? 'Live Interaction Feed (Newest First)' : '实时交互事件流（最新在顶）'}</span>
          </div>
          <div className="eng-trace-list">
            {filtered.length === 0 ? (
              <div className="eng-empty-state">
                {isEn
                  ? 'No trace records yet. Switch back to "🏠 Cockpit" and send a command (e.g. "Scan the station" or "Return to rest") to inspect the live Harness chain, tool payloads, and VLA IPC frames.'
                  : '暂无交互记录。切回「🏠 主控台」发送一条指令（如“扫描台面”或“回到 rest”），此处将实时捕获完整 Harness 步骤链、工具入参/出参与 VLA IPC 报文。'}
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

              {/* Primary Debug Artifact: Harness Step-by-Step Execution Chain */}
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
                          <div className="eng-step-detail">{st.detail}</div>
                        </div>
                      </li>
                    ))}
                  </ol>
                </div>
              )}

              {/* Optional Model-Side Deep Thinking Block */}
              {selected.has_reasoning ? (
                <div className="eng-trace-section">
                  <h4>{isEn ? '🧠 Model Deep-Reasoning Output' : '🧠 模型侧深度思考文本（可选开启）'}</h4>
                  <pre className="eng-cot-pre">{selected.reasoning}</pre>
                </div>
              ) : selected.kind === 'llm_turn' ? (
                <div className="eng-muted-box">
                  {isEn ? (
                    <>
                      This turn ran in low-latency mode without emitted reasoning tokens. To inspect model CoT, set Think to <code>low/medium/high</code> or switch to <code>DeepSeek</code> in the Cockpit header.
                    </>
                  ) : (
                    <>
                      当前 API 运行在极速低延迟模式（模型侧深度思考关闭以加快响应）；如需查看模型内部思考草稿，可在主控台右侧将「思考」切换为 <code>low/medium/high</code> 或切换 <code>DeepSeek</code>。
                    </>
                  )}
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
    </div>
  )
}
