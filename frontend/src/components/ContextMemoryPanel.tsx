/**
 * DeepSeek-Harness-inspired Context Occupancy & Memory Inspector Panel (`ContextMemoryPanel`).
 *
 * Mirrors `@deepseek-ai/dsh-client-ui-conversation/ContextMeter.tsx`:
 * - Compact 14x14px SVG progress ring + percentage pill in the chat bar
 * - Click-open floating popover with 4-segment stacked bar (System / Tools / Turn Obs / Memory)
 * - Live Memory & Log inspector showing `memory_mode`, injected live WorldState or compaction summary,
 *   archived RunRecorder log counts (for on-demand `query_run_logs`), mode switcher, and manual Compact.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import type { ConversationContextState, MemoryMode } from '../types/factory'
import './ContextMemoryPanel.css'

const RING_RADIUS = 5.5
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS

function formatCompactTokens(value: number): string {
  const n = Math.max(0, Math.round(value))
  if (n < 1_000) return String(n)
  if (n < 1_000_000) {
    const k = n / 1_000
    return k >= 100 ? `${Math.round(k)}K` : `${Math.round(k * 10) / 10}K`
  }
  const m = n / 1_000_000
  return `${Math.round(m * 10) / 10}M`
}

export interface ContextMemoryPanelProps {
  sessionId: string
  contextState: ConversationContextState | null
  isEn?: boolean
  theme?: 'light' | 'dark'
  placement?: 'down' | 'up'
  defaultOpen?: boolean
  disabled?: boolean
  onRefresh?: () => Promise<void> | void
  onCompact?: () => Promise<void> | void
  onChangeMemoryMode?: (mode: MemoryMode) => Promise<void> | void
}

const MODE_OPTIONS: Array<{
  id: MemoryMode
  shortZh: string
  shortEn: string
  pillZh: string
  pillEn: string
}> = [
  { id: 'stateless_logs', shortZh: '无记忆·查日志', shortEn: '0-Mem · Logs', pillZh: '无记忆', pillEn: '0-Mem' },
  { id: 'rolling_compact', shortZh: '轮后即压缩', shortEn: 'Rolling', pillZh: '轮后压缩', pillEn: 'Rolling' },
  { id: 'full_with_auto_compact', shortZh: '长记忆·75%压缩', shortEn: 'Full · Auto', pillZh: '长记忆', pillEn: 'Full' },
]

export function ContextMemoryPanel({
  sessionId,
  contextState,
  isEn = false,
  theme = 'light',
  placement = 'down',
  defaultOpen = false,
  disabled = false,
  onRefresh,
  onCompact,
  onChangeMemoryMode,
}: ContextMemoryPanelProps) {
  const [open, setOpen] = useState(defaultOpen)
  const [compacting, setCompacting] = useState(false)
  const [switchingMode, setSwitchingMode] = useState(false)
  const rootRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!open) return
    const onPointerDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  const handleToggle = useCallback(() => {
    setOpen((prev) => {
      const next = !prev
      if (next && onRefresh) {
        void onRefresh()
      }
      return next
    })
  }, [onRefresh])

  const handleCompactClick = useCallback(async () => {
    if (!onCompact || compacting) return
    setCompacting(true)
    try {
      await onCompact()
    } finally {
      setCompacting(false)
    }
  }, [compacting, onCompact])

  const handleModeSelect = useCallback(
    async (mode: MemoryMode) => {
      if (!onChangeMemoryMode || switchingMode || contextState?.memory_mode === mode) return
      setSwitchingMode(true)
      try {
        await onChangeMemoryMode(mode)
      } finally {
        setSwitchingMode(false)
      }
    },
    [contextState?.memory_mode, onChangeMemoryMode, switchingMode],
  )

  const budget = contextState?.context_budget
  const pct = budget ? Math.min(100, Math.max(0, Math.round(budget.percent))) : 0
  const usedTokens = budget?.used_tokens ?? 0
  const limitTokens = budget?.limit_tokens ?? 8192
  const breakdown = budget?.breakdown
  const memMode: MemoryMode = contextState?.memory_mode ?? budget?.memory_mode ?? 'stateless_logs'
  const modeOpt = MODE_OPTIONS.find((m) => m.id === memMode) ?? MODE_OPTIONS[0]

  const toneClass = pct >= 75 ? 'is-danger' : pct >= 55 ? 'is-warn' : 'is-ok'
  const prefixTilde = budget?.usage_source === 'provider' ? '' : '~'

  const rows = [
    {
      key: 'system_tokens',
      label: isEn ? 'System Prompt (KV Cached)' : '系统提示词（静态前缀）',
      colorClass: 'cmp-seg-system',
      tokens: breakdown?.system_tokens ?? 0,
    },
    {
      key: 'tools_tokens',
      label: isEn ? 'Tool Schemas' : '工具定义（Schema）',
      colorClass: 'cmp-seg-tools',
      tokens: breakdown?.tools_tokens ?? 0,
    },
    {
      key: 'message_tokens',
      label: isEn ? 'Current Turn & Obs' : '本轮对话与观测',
      colorClass: 'cmp-seg-messages',
      tokens: breakdown?.message_tokens ?? 0,
    },
    {
      key: 'memory_tokens',
      label: isEn ? 'Cross-Turn Memory' : '跨轮记忆（Memory）',
      colorClass: 'cmp-seg-memory',
      tokens: breakdown?.memory_tokens ?? 0,
    },
  ]

  const breakdownTotal = rows.reduce((acc, r) => acc + r.tokens, 0)
  const segments =
    breakdownTotal > 0
      ? rows
          .map((r) => ({
            key: r.key,
            colorClass: r.colorClass,
            widthPct: (pct * r.tokens) / breakdownTotal,
          }))
          .filter((s) => s.widthPct > 0.2)
      : pct > 0
        ? [{ key: 'total', colorClass: 'cmp-seg-messages', widthPct: pct }]
        : []

  const memPreview = contextState?.memory_preview
  const archiveLogs = contextState?.archive_logs

  return (
    <div ref={rootRef} className={`cmp-root cmp-theme-${theme} cmp-place-${placement}`}>
      <button
        type="button"
        className={`cmp-trigger ${toneClass} ${open ? 'is-open' : ''}`}
        disabled={disabled}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={
          isEn
            ? `Context ${pct}% used (${modeOpt.pillEn})`
            : `上下文已用 ${pct}%（${modeOpt.pillZh}）`
        }
        title={
          isEn
            ? `Context ${prefixTilde}${formatCompactTokens(usedTokens)} / ${formatCompactTokens(limitTokens)} (${pct}%) · Click to inspect Context & Memory`
            : `上下文 ${prefixTilde}${formatCompactTokens(usedTokens)} / ${formatCompactTokens(limitTokens)} (${pct}%) · 点击查看 Context 占比与 Memory 内容`
        }
        onClick={handleToggle}
      >
        <svg viewBox="0 0 14 14" width="14" height="14" className="cmp-ring" aria-hidden="true">
          <circle className="cmp-ring-track" cx="7" cy="7" r={RING_RADIUS} />
          <circle
            className="cmp-ring-fill"
            cx="7"
            cy="7"
            r={RING_RADIUS}
            strokeDasharray={`${(RING_CIRCUMFERENCE * pct) / 100} ${RING_CIRCUMFERENCE}`}
            transform="rotate(-90 7 7)"
          />
        </svg>
        <span className="cmp-pct-text">{pct}%</span>
        <span className="cmp-mode-chip">{isEn ? modeOpt.pillEn : modeOpt.pillZh}</span>
      </button>

      {open && (
        <div
          className="cmp-popover"
          role="dialog"
          aria-label={isEn ? 'Context & Memory Inspector' : 'Context 占用与 Memory 观测面板'}
        >
          <div className="cmp-header">
            <div className="cmp-headline">
              <span>{isEn ? 'Context used' : '上下文已用'}</span>
              <strong className={`cmp-headline-pct ${toneClass}`}>{pct}%</strong>
              {budget?.usage_source === 'provider' && (
                <span className="cmp-source-tag" title={isEn ? 'Provider exact token count' : '模型接口实测 token'}>
                  {isEn ? 'Exact' : '实测'}
                </span>
              )}
            </div>
            <div className="cmp-figures">
              {`${prefixTilde}${formatCompactTokens(usedTokens)} / ${formatCompactTokens(limitTokens)}`}
            </div>
          </div>

          {budget?.clamped_for_vram && (
            <div className="cmp-vram-note">
              {isEn
                ? `VRAM guard active (${budget.clamp_reason || 'co-resident protection'})`
                : `已启用显存同卡保护（${budget.clamp_reason || '防 OOM 钳位'}）`}
            </div>
          )}

          {/* 4-segment stacked occupancy bar (DSH ContextMeter pattern) */}
          <div className="cmp-bar" aria-hidden="true">
            {segments.map((seg) => (
              <div
                key={seg.key}
                className={`cmp-bar-seg ${seg.colorClass}`}
                style={{ width: `${Math.min(100, seg.widthPct)}%` }}
              />
            ))}
          </div>

          <dl className="cmp-rows">
            {rows.map((r) => (
              <div key={r.key} className="cmp-row">
                <dt>
                  <span className={`cmp-swatch ${r.colorClass}`} aria-hidden="true" />
                  {r.label}
                </dt>
                <dd>{r.tokens === 0 ? '0' : `~${formatCompactTokens(r.tokens)}`}</dd>
              </div>
            ))}
          </dl>

          <div className="cmp-divider" />

          {/* Memory Mode & Live Memory Content Section */}
          <div className="cmp-section-hd">
            <span>{isEn ? 'Memory Policy' : '记忆模式（Memory）'}</span>
            {budget?.in_turn_pruned && (
              <span className="cmp-badge-pruned">{isEn ? 'In-turn folded' : '已触发轮内折叠'}</span>
            )}
          </div>

          {onChangeMemoryMode && (
            <div className="cmp-mode-group" role="group" aria-label={isEn ? 'Memory mode' : '记忆模式切换'}>
              {MODE_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={`cmp-mode-btn ${memMode === opt.id ? 'is-active' : ''}`}
                  disabled={switchingMode}
                  onClick={() => void handleModeSelect(opt.id)}
                >
                  {isEn ? opt.shortEn : opt.shortZh}
                </button>
              ))}
            </div>
          )}

          <div className="cmp-memory-box">
            {memMode === 'stateless_logs' ? (
              <div className="cmp-stateless-info">
                <div className="cmp-stateless-lead">
                  {isEn
                    ? 'Zero cross-turn LLM memory (0 tokens). Past events stay in RunRecorder logs and are queried on demand via query_run_logs.'
                    : '跨轮聊天记忆：空（0 tokens）。历史记录全部归档在 RunRecorder 日志中，问及时由 Agent 按需调 query_run_logs 检索。'}
                </div>
                {archiveLogs && (
                  <div className="cmp-archive-stats">
                    {isEn
                      ? `Archived logs: ${archiveLogs.turns} turns · ${archiveLogs.rollouts} picks · ${archiveLogs.inspections} scans`
                      : `可查归档日志：${archiveLogs.turns} 轮对话 · ${archiveLogs.rollouts} 次抓放 · ${archiveLogs.inspections} 次扫描`}
                  </div>
                )}
              </div>
            ) : (
              <div className="cmp-stateful-info">
                <div className="cmp-stateful-meta">
                  {isEn
                    ? `Active memory: ${memPreview?.active_history_messages ?? 0} msgs · Compactions: ${memPreview?.compaction_count ?? 0}`
                    : `当前注入记忆：${memPreview?.active_history_messages ?? 0} 条 · 已压缩 ${memPreview?.compaction_count ?? 0} 次`}
                </div>
                {memPreview?.active_summary ? (
                  <pre className="cmp-summary-pre">{memPreview.active_summary}</pre>
                ) : memPreview && memPreview.retained_items.length > 0 ? (
                  <ul className="cmp-retained-list">
                    {memPreview.retained_items.map((it, i) => (
                      <li key={`${it.ts}-${i}`}>
                        <span className="cmp-role-tag">{it.role === 'user' ? (isEn ? 'Op' : '操作员') : 'Alice'}</span>
                        <span className="cmp-item-txt">
                          {it.tool_summary ? `[${it.tool_summary}] ` : ''}
                          {it.preview}
                        </span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <div className="cmp-empty-note">
                    {isEn ? 'No retained cross-turn memory yet.' : '当前会话暂无跨轮记忆内容。'}
                  </div>
                )}
              </div>
            )}
          </div>

          {contextState?.live_state_preview && (
            <div className="cmp-live-state">
              <div className="cmp-live-hd">
                {isEn ? 'Tail-injected Live WorldState (every step)' : '每步末尾贴身注入 · 实时工位状态'}
              </div>
              <pre className="cmp-live-pre">{contextState.live_state_preview}</pre>
            </div>
          )}

          <div className="cmp-footer">
            <span className="cmp-sid" title={sessionId}>
              {budget?.model ? `${budget.provider}/${budget.model}` : sessionId.slice(0, 18)}
            </span>
            <div className="cmp-footer-actions">
              {memMode !== 'stateless_logs' && onCompact && (
                <button
                  type="button"
                  className="cmp-action-btn"
                  disabled={compacting || (memPreview?.active_history_messages ?? 0) === 0}
                  onClick={() => void handleCompactClick()}
                >
                  {compacting ? (isEn ? 'Compacting…' : '压缩中…') : isEn ? 'Compact' : '立即压缩'}
                </button>
              )}
              {onRefresh && (
                <button type="button" className="cmp-action-btn" onClick={() => void onRefresh()}>
                  {isEn ? 'Refresh' : '刷新'}
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
