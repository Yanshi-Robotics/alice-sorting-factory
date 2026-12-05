import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { ContextMemoryPanel } from '../components/ContextMemoryPanel'
import type { ConversationContextState } from '../types/factory'

const STATELESS_STATE: ConversationContextState = {
  ok: true,
  session_id: 's-demo-01',
  memory_mode: 'stateless_logs',
  context_budget: {
    used_tokens: 3010,
    limit_tokens: 8192,
    usage_ratio: 0.3674,
    percent: 37,
    usage_source: 'provider',
    provider: 'ollama',
    model: 'alice-sys2-qwen3vl-4b-instruct:v1',
    memory_mode: 'stateless_logs',
    soft_threshold_ratio: 0.75,
    hard_threshold_ratio: 0.88,
    clamped_for_vram: true,
    clamp_reason: '16GB GPU + pi05 (8192 max)',
    in_turn_pruned: false,
    compacted: false,
    compaction_count: 0,
    breakdown: {
      system_tokens: 1320,
      tools_tokens: 940,
      message_tokens: 750,
      memory_tokens: 0,
      total_tokens: 3010,
    },
  },
  memory_preview: {
    total_session_messages: 6,
    active_history_messages: 0,
    compaction_count: 0,
    active_summary: '',
    retained_items: [],
  },
  archive_logs: {
    run_id: 'run-20261205-demo',
    active: true,
    turns: 12,
    rollouts: 5,
    inspections: 9,
    events: 24,
  },
  live_state_preview: 'WorldVersion: v8 · Rest=在位 (Δ=0.8°) · 绿垫 果1/南0/麻1',
  rule_reminder: '【每步规则复核】仅以最新观测为准，问及历史才调 query_run_logs。',
}

const STATEFUL_HIGH_STATE: ConversationContextState = {
  ...STATELESS_STATE,
  memory_mode: 'full_with_auto_compact',
  context_budget: {
    ...STATELESS_STATE.context_budget,
    used_tokens: 6550,
    usage_ratio: 0.7996,
    percent: 80,
    usage_source: 'estimated',
    memory_mode: 'full_with_auto_compact',
    clamped_for_vram: false,
    in_turn_pruned: true,
    compacted: true,
    compaction_count: 2,
    breakdown: {
      system_tokens: 1320,
      tools_tokens: 940,
      message_tokens: 2100,
      memory_tokens: 2190,
      total_tokens: 6550,
    },
  },
  memory_preview: {
    total_session_messages: 14,
    active_history_messages: 4,
    compaction_count: 2,
    active_summary: '历史会话摘要（共折叠 10 条）：\n- 助手 [execute_vla_pick_and_place(ok)]: 已把南瓜仁酥归仓',
    retained_items: [
      { role: 'user', ts: '22:10:00', preview: '继续扫描绿垫', tool_summary: '' },
    ],
  },
}

describe('ContextMemoryPanel (DSH-inspired Context & Memory Inspector)', () => {
  it('renders compact SVG ring trigger pill with percentage & 0-Mem mode chip when closed', () => {
    const html = renderToStaticMarkup(
      createElement(ContextMemoryPanel, {
        sessionId: 's-demo-01',
        contextState: STATELESS_STATE,
        isEn: false,
        theme: 'light',
      }),
    )
    expect(html).toContain('cmp-ring')
    expect(html).toContain('37%')
    expect(html).toContain('无记忆')
    expect(html).toContain('is-ok')
    expect(html).not.toContain('role="dialog"')
  })

  it('renders full popover with 4-segment bar, VRAM clamp notice, archive log counts, and live WorldState in stateless_logs mode', () => {
    const html = renderToStaticMarkup(
      createElement(ContextMemoryPanel, {
        sessionId: 's-demo-01',
        contextState: STATELESS_STATE,
        isEn: false,
        theme: 'light',
        placement: 'down',
        defaultOpen: true,
        onRefresh: () => undefined,
        onCompact: () => undefined,
        onChangeMemoryMode: () => undefined,
      }),
    )
    expect(html).toContain('role="dialog"')
    expect(html).toContain('实测')
    expect(html).toContain('3K / 8.2K')
    expect(html).toContain('已启用显存同卡保护')
    expect(html).toContain('cmp-seg-system')
    expect(html).toContain('cmp-seg-tools')
    expect(html).toContain('cmp-seg-messages')
    expect(html).toContain('query_run_logs')
    expect(html).toContain('12 轮对话 · 5 次抓放 · 9 次扫描')
    expect(html).toContain('WorldVersion: v8')
    // Compact button hidden in stateless_logs mode (nothing to compact)
    expect(html).not.toContain('立即压缩')
  })

  it('renders danger ring, active memory summary, in-turn fold badge, and Compact button in stateful mode (dark up placement)', () => {
    const html = renderToStaticMarkup(
      createElement(ContextMemoryPanel, {
        sessionId: 's-demo-01',
        contextState: STATEFUL_HIGH_STATE,
        isEn: true,
        theme: 'dark',
        placement: 'up',
        defaultOpen: true,
        onRefresh: () => undefined,
        onCompact: () => undefined,
        onChangeMemoryMode: () => undefined,
      }),
    )
    expect(html).toContain('cmp-theme-dark')
    expect(html).toContain('cmp-place-up')
    expect(html).toContain('is-danger')
    expect(html).toContain('80%')
    expect(html).toContain('In-turn folded')
    expect(html).toContain('Active memory: 4 msgs · Compactions: 2')
    expect(html).toContain('execute_vla_pick_and_place(ok)')
    expect(html).toContain('Compact')
  })
})
