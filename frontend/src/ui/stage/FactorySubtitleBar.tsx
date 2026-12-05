import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { LipSyncEngine } from '../../core/audio/LipSyncEngine'
import {
  GHOST_PROMPT_HINTS_EN,
  GHOST_PROMPT_HINTS_ZH,
  type AutoSortMode,
} from '../../hooks/useAutoSortLoop'
import type {
  ActiveVoiceTransport,
  CompanionSpeechState,
  VoiceConnectionState,
} from '../../types/factory'

export interface FactorySubtitleBarProps {
  subtitleText: string
  userTranscript: string
  speechState: CompanionSpeechState
  voiceState: VoiceConnectionState
  voiceTransport: ActiveVoiceTransport
  voiceMuted: boolean
  fullDuplex: boolean
  interactionMode: 'voice' | 'text'
  estopLatched: boolean
  sending: boolean
  isEn?: boolean
  activeToolLabel?: string | null
  voiceNotice?: string | null
  chatInput: string
  lipSyncEngine: LipSyncEngine
  contextSlot?: ReactNode
  autoSortMode?: AutoSortMode
  autoSortCycleCount?: number
  autoSortDisabled?: boolean
  autoSortWatchNote?: string
  onToggleAutoSort?: () => void
  onChatInputChange: (val: string) => void
  onSubmitChat: () => void
  onCancelChat?: () => void
  onToggleVoiceOrMute: () => void
  onPttStart?: () => void
  onPttEnd?: () => void
  onInterrupt: () => void
}

export function FactorySubtitleBar({
  subtitleText,
  userTranscript,
  speechState,
  voiceState,
  voiceTransport,
  voiceMuted,
  fullDuplex,
  interactionMode,
  estopLatched,
  sending,
  isEn = false,
  activeToolLabel,
  voiceNotice,
  chatInput,
  lipSyncEngine,
  contextSlot,
  autoSortMode = 'off',
  autoSortCycleCount = 0,
  autoSortDisabled = false,
  autoSortWatchNote,
  onToggleAutoSort,
  onChatInputChange,
  onSubmitChat,
  onCancelChat,
  onToggleVoiceOrMute,
  onPttStart,
  onPttEnd,
  onInterrupt,
}: FactorySubtitleBarProps) {
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const speechStateRef = useRef<CompanionSpeechState>(speechState)
  speechStateRef.current = speechState
  const [ghostIdx, setGhostIdx] = useState<number>(0)

  useEffect(() => {
    if (chatInput || estopLatched) return
    const hints = isEn ? GHOST_PROMPT_HINTS_EN : GHOST_PROMPT_HINTS_ZH
    const timer = window.setInterval(() => {
      setGhostIdx((prev) => (prev + 1) % hints.length)
    }, 5200)
    return () => window.clearInterval(timer)
  }, [chatInput, estopLatched, isEn])

  // Pure canvas waveform renderer: 0 React re-renders per frame!
  useEffect(() => {
    let raf = 0
    let lastDraw = 0
    const BAR_COUNT = 16
    const draw = (now: number) => {
      if (now - lastDraw >= 45) {
        lastDraw = now
        const canvas = waveCanvasRef.current
        const ctx = canvas?.getContext('2d')
        if (canvas && ctx) {
          const w = canvas.width
          const h = canvas.height
          ctx.clearRect(0, 0, w, h)
          const frame = lipSyncEngine.getLatestFrame()
          const micLvl = lipSyncEngine.getMicLevel()
          const st = speechStateRef.current
          const wf = frame.waveform
          const barW = 3
          const gap = (w - BAR_COUNT * barW) / (BAR_COUNT - 1)
          ctx.fillStyle =
            st === 'speaking'
              ? '#34d399'
              : st === 'listening'
                ? '#fbbf24'
                : 'rgba(126, 232, 244, 0.42)'
          for (let i = 0; i < BAR_COUNT; i += 1) {
            const sample = frame.speaking
              ? Math.min(1, Math.abs(wf[Math.floor((i / BAR_COUNT) * wf.length)] ?? 0) * 2.8 + frame.energy * 0.55)
              : st === 'listening'
                ? Math.min(1, micLvl * 3.8 * (0.65 + 0.35 * Math.sin(now * 0.01 + i * 0.7)))
                : 0.1
            const barH = Math.max(2, Math.round(Math.max(0.1, sample) * (h - 2)))
            const x = Math.round(i * (barW + gap))
            const y = Math.round((h - barH) / 2)
            ctx.beginPath()
            ctx.roundRect(x, y, barW, barH, 2)
            ctx.fill()
          }
        }
      }
      raf = requestAnimationFrame(draw)
    }
    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, [lipSyncEngine])

  const stateLabel =
    estopLatched
      ? '急停冻结'
      : speechState === 'speaking'
        ? '播报中'
        : speechState === 'listening'
          ? '聆听中'
          : speechState === 'thinking'
            ? '思考中'
            : '待命中'

  const showPtt = !fullDuplex && interactionMode === 'voice' && voiceState === 'connected' && !estopLatched
  const ghostHints = isEn ? GHOST_PROMPT_HINTS_EN : GHOST_PROMPT_HINTS_ZH
  const ghostHint = ghostHints[ghostIdx % ghostHints.length]
  const autoSortPillLabel =
    autoSortMode === 'sorting'
      ? isEn
        ? `⏹ Sorting #${Math.max(1, autoSortCycleCount)}`
        : `⏹ 分拣中 #${Math.max(1, autoSortCycleCount)}`
      : autoSortMode === 'watching'
        ? isEn
          ? '⏹ Watching'
          : '⏹ 值守中'
        : isEn
          ? '🔄 Auto-Sort'
          : '🔄 循环分拣'
  const autoSortPillTitle =
    autoSortWatchNote ||
    (autoSortMode !== 'off'
      ? isEn
        ? 'Click to stop continuous Auto-Sort loop (small talk runs independently)'
        : '点击停止持续循环分拣（期间语音闲聊互不干扰）'
      : isEn
        ? 'Start continuous Auto-Sort patrol loop (independent from voice small talk)'
        : '开启持续循环分拣与值守（独立通道运行，期间可照常和 Alice 语音闲聊）')

  return (
    <footer className="bottom-subtitle-hud" aria-label={isEn ? 'Alice Subtitle & Command Bar' : 'Alice 字幕与对话输入栏'}>
      <div className="alice-caption-header">
        <div className="alice-tag-group">
          <span className={`alice-status-dot state-${estopLatched ? 'estop' : speechState}`} />
          <span className="alice-tag">ALICE · 废土分拣值守官 · {stateLabel}</span>
          {voiceState === 'connected' && (
            <span className="alice-transport-chip">
              {voiceTransport === 'openai_webrtc'
                ? 'OpenAI WebRTC'
                : voiceTransport === 'openai_ws_relay'
                  ? 'OpenAI WS'
                  : voiceTransport === 'gemini_live_ws'
                    ? 'Gemini Live'
                    : 'Local CPU'}
            </span>
          )}
          {activeToolLabel && <span className="alice-tool-chip">{activeToolLabel}</span>}
        </div>

        <div className="alice-caption-right">
          {onToggleAutoSort && (
            <button
              type="button"
              className={`autosort-header-pill mode-${autoSortMode}`}
              disabled={autoSortMode === 'off' && (estopLatched || autoSortDisabled)}
              aria-pressed={autoSortMode !== 'off'}
              onClick={onToggleAutoSort}
              title={autoSortPillTitle}
            >
              {autoSortPillLabel}
            </button>
          )}
          {contextSlot}
          <canvas
            ref={waveCanvasRef}
            className="alice-waveform-canvas"
            width={92}
            height={20}
            aria-hidden="true"
          />
        </div>
      </div>

      <div className="alice-caption-body">
        <p className="alice-subtitle-text">
          {subtitleText || '左手边三块监控屏实时同步俯视、腕部与主视角——直接说话或输入「开始分拣」「扫描工作台」即可调度。'}
        </p>
        {userTranscript && <div className="user-transcript-echo">你：{userTranscript}</div>}
        {voiceNotice && <div className="voice-inline-notice">{voiceNotice}</div>}
      </div>

      <form
        className="command-input-row"
        onSubmit={(e) => {
          e.preventDefault()
          onSubmitChat()
        }}
      >
        <button
          type="button"
          className={`voice-ctrl-btn ${
            voiceState === 'connected'
              ? voiceMuted
                ? 'muted'
                : 'live'
              : voiceState === 'connecting' || voiceState === 'reconnecting'
                ? 'connecting'
                : 'idle'
          }`}
          disabled={estopLatched || voiceState === 'connecting'}
          onClick={onToggleVoiceOrMute}
          title={
            voiceState === 'connected'
              ? voiceMuted
                ? '取消静音继续说话'
                : '点击静音麦克风'
              : '点击立即激活实时语音对话'
          }
        >
          {voiceState === 'connected'
            ? voiceMuted
              ? '🔇 已静音'
              : fullDuplex
                ? '🎙 收音中'
                : '🎙 半双工'
            : voiceState === 'connecting'
              ? '⏳ 连接语音…'
              : voiceState === 'reconnecting'
                ? '🔄 重连中…'
                : interactionMode === 'voice'
                  ? '🎙 激活语音'
                  : '🎙 切语音'}
        </button>

        {showPtt && (
          <button
            type="button"
            className="voice-ctrl-btn ptt"
            onPointerDown={() => onPttStart?.()}
            onPointerUp={() => onPttEnd?.()}
            onPointerLeave={() => onPttEnd?.()}
            onPointerCancel={() => onPttEnd?.()}
            title="半双工模式：按住按钮说话，松开发送"
          >
            ✋ 按住说话
          </button>
        )}

        <input
          type="text"
          value={chatInput}
          disabled={estopLatched}
          onChange={(e) => onChatInputChange(e.target.value)}
          placeholder={
            estopLatched
              ? isEn
                ? 'E-Stop latched: clear E-Stop first to resume conversation and control'
                : '急停锁死中：请先点击顶部或弹窗中的「解除急停」恢复对话与调度'
              : isEn
                ? `Try: "${ghostHint}"`
                : `对 Alice 下达指令或闲聊，例如：「${ghostHint}」`
          }
        />

        {speechState === 'speaking' && (
          <button type="button" className="voice-ctrl-btn interrupt" onClick={onInterrupt}>
            ⏹ 打断
          </button>
        )}

        {sending && onCancelChat ? (
          <button type="button" className="voice-ctrl-btn interrupt" onClick={onCancelChat}>
            ⏹ 停止
          </button>
        ) : (
          <button type="submit" className="send-cyber-btn" disabled={estopLatched || sending || !chatInput.trim()}>
            {sending ? '执行中…' : '发送'}
          </button>
        )}
      </form>
    </footer>
  )
}
