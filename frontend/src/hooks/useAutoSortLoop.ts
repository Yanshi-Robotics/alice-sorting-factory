/**
 * Shared Continuous Auto-Sorting Loop (`useAutoSortLoop`) & UI Constants.
 *
 * Dual-Lane Concurrency Design (v2.0.2):
 * - Runs continuous patrol / pick cycles on a dedicated session lane `${baseSessionId}:autosort`
 *   with `stateless_history: true`, completely decoupled from `${baseSessionId}` (voice / text chat).
 * - Small talk on Voice (WebRTC / Gemini Live / /ws/voice) or Text runs concurrently without
 *   blocking or stopping Auto-Sort.
 * - Only explicit physical commands (`dispatch_station_task`, `cancel_station_task`, or direct
 *   physical robot tools), E-Stop, collision hard-lock, or hardware disconnect yield/stop the loop.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { isRealWorkerConnected } from '../console/estopGateState'
import type { HarnessStepRecord } from '../console/InteractionTraceView'
import type { SafetySupervisionLevel, StationInventory, StationSnapshot } from '../types/factory'

export type AutoSortMode = 'off' | 'sorting' | 'watching'

export const AUTO_SORT_CYCLE_PROMPT_ZH =
  '自动分拣巡检：请先用双摄（TOP+WRIST）盘点绿垫上的可分拣零食；如果绿垫上有零食，请逐包抓取归仓并复检直到清空；如果绿垫已经没有可分拣零食，请简洁告知“绿垫已空，继续值守”。'

export const AUTO_SORT_CYCLE_PROMPT_EN =
  'Auto-sorting cycle: scan the green mat using TOP+WRIST first; if any sortable snacks are present, pick and place each item into its matching bin and verify until clear; if the mat is already empty, concisely report that the mat is clear and standing by.'

export const GHOST_PROMPT_HINTS_ZH: readonly string[] = [
  '桌面上现在有什么？',
  '帮我把绿垫上的零食全部分拣归仓',
  '抓取绿垫上的夏威夷果仁酥放到 1 号左仓',
  '机械臂现在在 Rest 安全位置吗？',
  '刚才抓了几包零食？',
]

export const GHOST_PROMPT_HINTS_EN: readonly string[] = [
  "What's on the green mat right now?",
  'Sort all snacks on the green mat into their bins',
  'Pick the macadamia crisp into the left bin',
  'Is the robot arm currently at its Rest pose?',
  'How many snacks were sorted just now?',
]

export const SAFETY_LEVEL_OPTIONS: ReadonlyArray<{
  id: SafetySupervisionLevel
  shortZh: string
  shortEn: string
  labelZh: string
  labelEn: string
  descZh: string
  descEn: string
}> = [
  {
    id: 'relaxed',
    shortZh: '宽松',
    shortEn: 'Relaxed',
    labelZh: '宽松（仅告警）',
    labelEn: 'Relaxed (Warn Only)',
    descZh: '强暖光/演示调试适用：不因单次视觉波动中断动作，仅严重冲突告警',
    descEn: 'Best for warm studio lighting & demos: warn-only on minor visual flickers',
  },
  {
    id: 'balanced',
    shortZh: '平衡',
    shortEn: 'Balanced',
    labelZh: '平衡（推荐）',
    labelEn: 'Balanced (Recommended)',
    descZh: '过滤暖光臂身与包装反光误检，确认人手伸入后自动回垫松爪归位',
    descEn: 'Filters warm arm/pouch reflections; smoothly retracts & releases on real hand intrusion',
  },
  {
    id: 'strict',
    shortZh: '严格',
    shortEn: 'Strict',
    labelZh: '严格（高灵敏）',
    labelEn: 'Strict (Sensitive)',
    descZh: '较高灵敏度监测人手与碰撞负载，检测到异常即刻触发安全回撤',
    descEn: 'Higher sensitivity for hand intrusion & load anomalies with rapid safe retract',
  },
  {
    id: 'paranoid',
    shortZh: '急停级',
    shortEn: 'Paranoid',
    labelZh: '急停级（最高）',
    labelEn: 'Paranoid (Max E-Stop)',
    descZh: '最高防护等级：监测到人手或异常立即原地持位急停（E-Stop）',
    descEn: 'Maximum protection: latches hold-position E-Stop immediately on detection',
  },
]

export const PHYSICAL_ROBOT_TOOL_NAMES = new Set<string>([
  'execute_vla_pick_and_place',
  'return_arm_to_rest',
  'pause_arm_hold',
  'dispatch_station_task',
  'cancel_station_task',
  'trigger_estop',
])

export function isPhysicalRobotTool(toolName: string): boolean {
  return PHYSICAL_ROBOT_TOOL_NAMES.has((toolName || '').trim())
}

export function autoSortSessionIdFor(baseSessionId: string): string {
  const clean = (baseSessionId || 'default').trim() || 'default'
  return clean.endsWith(':autosort') ? clean : `${clean}:autosort`
}

export function normalizeSafetyLevel(val: unknown): SafetySupervisionLevel | null {
  if (val === 'relaxed' || val === 'balanced' || val === 'strict' || val === 'paranoid') {
    return val
  }
  return null
}

export interface AutoSortWatchEvent {
  icon: string
  text: string
  tone: 'info' | 'hand' | 'ok'
  status: 'watching' | 'woken' | 'stopped'
  incTick?: boolean
}

export interface AutoSortCycleOutcome {
  reply: string
  steps: HarnessStepRecord[]
  cancelled: boolean
}

export interface UseAutoSortLoopOptions {
  baseSessionId: string
  isEn: boolean
  snapshot: StationSnapshot
  handPresent: boolean
  collisionHardLocked: boolean
  onCycleStart?: (cycleIdx: number, reason: string) => void
  onCycleStep?: (step: HarnessStepRecord) => void
  onCycleTool?: (name: string, status: 'running' | 'done') => void
  onCycleComplete?: (outcome: AutoSortCycleOutcome) => void
  onWatchEvent?: (ev: AutoSortWatchEvent) => void
  onVlmRateMeasured?: (hz: number, modelLabel: string) => void
  onModeChange?: (mode: AutoSortMode, reason: string) => void
}

export function useAutoSortLoop({
  baseSessionId,
  isEn,
  snapshot,
  handPresent,
  collisionHardLocked,
  onCycleStart,
  onCycleStep,
  onCycleTool,
  onCycleComplete,
  onWatchEvent,
  onVlmRateMeasured,
  onModeChange,
}: UseAutoSortLoopOptions) {
  const [mode, setMode] = useState<AutoSortMode>('off')
  const [cycleCount, setCycleCount] = useState<number>(0)
  const [watchTicks, setWatchTicks] = useState<number>(0)
  const [watchNote, setWatchNote] = useState<string>('')

  const modeRef = useRef<AutoSortMode>('off')
  modeRef.current = mode
  const cycleCountRef = useRef<number>(0)
  const inFlightRef = useRef<boolean>(false)
  const quietInspectInFlightRef = useRef<boolean>(false)
  const abortRef = useRef<AbortController | null>(null)
  const debounceTimerRef = useRef<number | null>(null)
  const handClearTimerRef = useRef<number | null>(null)
  const cooldownUntilRef = useRef<number>(0)
  const snapshotRef = useRef<StationSnapshot>(snapshot)
  snapshotRef.current = snapshot
  const handPresentRef = useRef<boolean>(handPresent)
  handPresentRef.current = handPresent
  const collisionLockedRef = useRef<boolean>(collisionHardLocked)
  collisionLockedRef.current = collisionHardLocked

  const callbacksRef = useRef({
    onCycleStart,
    onCycleStep,
    onCycleTool,
    onCycleComplete,
    onWatchEvent,
    onVlmRateMeasured,
    onModeChange,
  })
  callbacksRef.current = {
    onCycleStart,
    onCycleStep,
    onCycleTool,
    onCycleComplete,
    onWatchEvent,
    onVlmRateMeasured,
    onModeChange,
  }

  const clearTimers = useCallback(() => {
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current)
      debounceTimerRef.current = null
    }
    if (handClearTimerRef.current !== null) {
      window.clearTimeout(handClearTimerRef.current)
      handClearTimerRef.current = null
    }
  }, [])

  const stop = useCallback(
    (reason = 'operator_stop', opts?: { cancelTurn?: boolean; silent?: boolean }) => {
      clearTimers()
      const wasActive = modeRef.current !== 'off'
      modeRef.current = 'off'
      setMode('off')
      setWatchNote('')
      abortRef.current?.abort()
      abortRef.current = null
      inFlightRef.current = false

      if (opts?.cancelTurn) {
        const autoSid = autoSortSessionIdFor(baseSessionId)
        void fetch('/api/chat/cancel', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: autoSid, reason: `autosort_${reason}` }),
        }).catch(() => undefined)
      }

      if (wasActive) {
        if (!opts?.silent) {
          callbacksRef.current.onWatchEvent?.({
            icon: '⏹',
            text: isEn ? `Auto-sort loop stopped (${reason})` : '已停止自动分拣循环值守',
            tone: 'info',
            status: 'stopped',
          })
        }
        callbacksRef.current.onModeChange?.('off', reason)
      }
    },
    [baseSessionId, clearTimers, isEn],
  )

  const runCycleRef = useRef<(reason: string) => void>(() => undefined)

  const runQuietInspect = useCallback(
    async (triggerReason: string) => {
      if (modeRef.current !== 'watching' || inFlightRef.current || quietInspectInFlightRef.current) return
      const snap = snapshotRef.current
      if (
        snap.estop_latched ||
        snap.worker_state !== 'ready_holding' ||
        handPresentRef.current ||
        collisionLockedRef.current
      ) {
        return
      }
      quietInspectInFlightRef.current = true
      const t0 = performance.now()
      try {
        const r = await fetch('/api/vlm/inspect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ update_live_inventory: true }),
        })
        if (!r.ok) return
        const data = await r.json()
        const inv = data?.inventory as StationInventory | undefined
        if (!inv) return
        const dtMs = Math.max(
          80,
          Math.round(typeof data?.meta?.latency_ms === 'number' ? data.meta.latency_ms : performance.now() - t0),
        )
        const instHz = Math.min(5.0, 1000 / dtMs)
        const modelLabel = typeof data?.meta?.model === 'string' && data.meta.model ? data.meta.model : 'vlm'
        callbacksRef.current.onVlmRateMeasured?.(instHz, modelLabel)

        const g = inv.guoren ?? 0
        const n = inv.nangua ?? 0
        const m = inv.mahua ?? 0
        const totalOnMat = g + n + m
        setWatchTicks((prev) => prev + 1)

        if (totalOnMat > 0 && modeRef.current === 'watching' && !inFlightRef.current) {
          const msg = isEn
            ? `Dual-cam scan (${dtMs}ms) spotted snacks (${g}/${n}/${m}) → sorting!`
            : `双摄巡检（${dtMs} ms）发现新零食（果${g}/南${n}/麻${m}）→ 唤醒分拣！`
          setWatchNote(msg)
          callbacksRef.current.onWatchEvent?.({
            icon: '🎯',
            text: msg,
            tone: 'ok',
            status: 'woken',
            incTick: true,
          })
          runCycleRef.current(`${triggerReason}_vlm_detected_${totalOnMat}`)
        } else if (modeRef.current === 'watching') {
          const msg = isEn
            ? `Watching mat · clear (${dtMs}ms · ${instHz.toFixed(1)} Hz)`
            : `值守巡检 · 绿垫空（${dtMs} ms · ${instHz.toFixed(1)} Hz）`
          setWatchNote(msg)
          callbacksRef.current.onWatchEvent?.({
            icon: '👁',
            text: msg,
            tone: 'info',
            status: 'watching',
            incTick: true,
          })
        }
      } catch {
        /* ignore transient watch inspect error */
      } finally {
        quietInspectInFlightRef.current = false
      }
    },
    [isEn],
  )

  const runCycle = useCallback(
    async (triggerReason: string) => {
      if (modeRef.current === 'off' || inFlightRef.current) return
      if (Date.now() < cooldownUntilRef.current) return
      const snap = snapshotRef.current
      if (snap.estop_latched || !isRealWorkerConnected(snap.worker_state) || collisionLockedRef.current) {
        stop('safety_or_disconnect', { cancelTurn: false, silent: true })
        return
      }
      if (handPresentRef.current) {
        return
      }

      cooldownUntilRef.current = Date.now() + 1500
      clearTimers()
      inFlightRef.current = true
      modeRef.current = 'sorting'
      setMode('sorting')
      const nextCycle = cycleCountRef.current + 1
      cycleCountRef.current = nextCycle
      setCycleCount(nextCycle)
      setWatchNote(isEn ? `Auto-sorting cycle #${nextCycle}…` : `自动分拣第 ${nextCycle} 轮运行中…`)
      callbacksRef.current.onModeChange?.('sorting', triggerReason)
      callbacksRef.current.onCycleStart?.(nextCycle, triggerReason)

      const ctrl = new AbortController()
      abortRef.current = ctrl
      const autoSid = autoSortSessionIdFor(baseSessionId)
      const prompt = isEn ? AUTO_SORT_CYCLE_PROMPT_EN : AUTO_SORT_CYCLE_PROMPT_ZH
      const collectedSteps: HarnessStepRecord[] = []
      let streamedReply = ''
      let cancelled = false

      try {
        const res = await fetch('/api/chat/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text: prompt,
            session_id: autoSid,
            speak: false,
            stateless_history: true,
          }),
          signal: ctrl.signal,
        })
        if (!res.ok || !res.body) {
          throw new Error(`HTTP ${res.status}`)
        }
        const reader = res.body.getReader()
        const decoder = new TextDecoder()
        let buf = ''
        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          buf += decoder.decode(value, { stream: true })
          const parts = buf.split('\n\n')
          buf = parts.pop() ?? ''
          for (const chunk of parts) {
            const line = chunk.split('\n').find((l) => l.startsWith('data:'))
            if (!line) continue
            const rawJson = line.slice(5).trim()
            if (!rawJson) continue
            let ev: Record<string, unknown>
            try {
              ev = JSON.parse(rawJson) as Record<string, unknown>
            } catch {
              continue
            }
            const evType = String(ev.type ?? '')
            if (evType === 'text_delta' && typeof ev.delta === 'string') {
              streamedReply += ev.delta
            } else if (evType === 'tool_call' && !ev.silent) {
              callbacksRef.current.onCycleTool?.(String(ev.name ?? ''), 'running')
            } else if (evType === 'tool_result' && !ev.silent) {
              callbacksRef.current.onCycleTool?.(String(ev.name ?? ''), 'done')
            } else if (evType === 'harness_step') {
              const stepObj = (ev.step_data ?? ev.step) as HarnessStepRecord | undefined
              if (stepObj && typeof stepObj === 'object') {
                collectedSteps.push(stepObj)
                callbacksRef.current.onCycleStep?.(stepObj)
              }
            } else if (evType === 'done') {
              const llmMeta = ev.llm_meta as Record<string, unknown> | undefined
              const interrupted = Boolean(llmMeta?.interrupted_reason) || ev.action === 'cancelled'
              const finalReply = typeof ev.reply === 'string' && ev.reply.trim() ? ev.reply.trim() : streamedReply.trim()
              const finalSteps = Array.isArray(ev.harness_steps)
                ? (ev.harness_steps as HarnessStepRecord[])
                : collectedSteps
              streamedReply = finalReply
              if (interrupted) {
                cancelled = true
                modeRef.current = 'off'
                setMode('off')
                setWatchNote('')
                callbacksRef.current.onModeChange?.('off', 'preempted')
              }
              callbacksRef.current.onCycleComplete?.({
                reply: finalReply,
                steps: finalSteps,
                cancelled: interrupted,
              })
            }
          }
        }
      } catch (err) {
        cancelled = err instanceof DOMException && err.name === 'AbortError'
        if (!cancelled) {
          callbacksRef.current.onCycleComplete?.({
            reply: streamedReply,
            steps: collectedSteps,
            cancelled: false,
          })
        }
      } finally {
        if (abortRef.current === ctrl) {
          abortRef.current = null
        }
        inFlightRef.current = false
        const latest = snapshotRef.current
        if (
          modeRef.current !== 'off' &&
          !cancelled &&
          !latest.estop_latched &&
          !collisionLockedRef.current &&
          isRealWorkerConnected(latest.worker_state)
        ) {
          modeRef.current = 'watching'
          setMode('watching')
          const watchMsg = isEn
            ? 'Watching mat · 5 Hz sentinel + 6s dual-cam scan'
            : '值守中 · 5 Hz 哨兵 + 6s 双摄巡检'
          setWatchNote(watchMsg)
          callbacksRef.current.onModeChange?.('watching', 'cycle_complete')
          callbacksRef.current.onWatchEvent?.({
            icon: '🔄',
            text: watchMsg,
            tone: 'info',
            status: 'watching',
          })
        }
      }
    },
    [baseSessionId, clearTimers, isEn, stop],
  )

  runCycleRef.current = (reason: string) => {
    void runCycle(reason)
  }

  const toggle = useCallback(() => {
    if (modeRef.current !== 'off') {
      stop('operator_toggle_off', { cancelTurn: true })
      return
    }
    const snap = snapshotRef.current
    if (snap.estop_latched || !isRealWorkerConnected(snap.worker_state) || collisionLockedRef.current) {
      return
    }
    modeRef.current = 'sorting'
    setMode('sorting')
    cycleCountRef.current = 0
    setCycleCount(0)
    setWatchTicks(0)
    callbacksRef.current.onWatchEvent?.({
      icon: '🤖',
      text: isEn
        ? 'Auto-sort loop started: clears the mat and keeps watching while chat stays independent.'
        : '已开启持续循环分拣：清完绿垫自动保持值守，期间可照常和 Alice 语音闲聊。',
      tone: 'ok',
      status: 'watching',
    })
    void runCycle('manual_start')
  }, [isEn, runCycle, stop])

  const handleWorldEvent = useCallback(
    (evType: string, opts?: { handNow?: boolean; lockedNow?: boolean; matDiffScore?: number | null }) => {
      if (modeRef.current !== 'watching') return
      if (snapshotRef.current.estop_latched || (opts?.lockedNow ?? collisionLockedRef.current)) {
        stop('safety_lock', { cancelTurn: false, silent: true })
        return
      }
      const handNow = opts?.handNow ?? handPresentRef.current
      if (evType === 'HUMAN_INTRUSION_DETECTED') {
        clearTimers()
        const msg = isEn ? 'Hand feeding on mat · arm yielding at Rest…' : '🖐 人手放料中 · Rest 安全避让…'
        setWatchNote(msg)
        callbacksRef.current.onWatchEvent?.({ icon: '🖐', text: msg, tone: 'hand', status: 'watching' })
      } else if (evType === 'HUMAN_CLEARED') {
        const msg = isEn ? 'Hand clear · checking mat for new snacks…' : '✅ 人手已离 · 等待稳定检测新料…'
        setWatchNote(msg)
        callbacksRef.current.onWatchEvent?.({ icon: '✅', text: msg, tone: 'ok', status: 'watching' })
        if (handClearTimerRef.current !== null) window.clearTimeout(handClearTimerRef.current)
        handClearTimerRef.current = window.setTimeout(() => {
          handClearTimerRef.current = null
          if (modeRef.current === 'watching' && !inFlightRef.current && !handPresentRef.current) {
            void runQuietInspect('hand_cleared_confirm')
          }
        }, 900)
      } else if (evType === 'MAT_CHANGED_SETTLED' && !inFlightRef.current && !handNow) {
        if (handClearTimerRef.current !== null) {
          window.clearTimeout(handClearTimerRef.current)
          handClearTimerRef.current = null
        }
        const diffLabel =
          typeof opts?.matDiffScore === 'number' ? ` (diff=${opts.matDiffScore.toFixed(2)})` : ''
        const msg = isEn
          ? `Mat settled${diffLabel} → waking System-2 sort!`
          : `🎯 台面已稳定${diffLabel} → 唤醒自动分拣！`
        setWatchNote(msg)
        callbacksRef.current.onWatchEvent?.({ icon: '🎯', text: msg, tone: 'ok', status: 'woken' })
        if (debounceTimerRef.current !== null) window.clearTimeout(debounceTimerRef.current)
        debounceTimerRef.current = window.setTimeout(() => {
          debounceTimerRef.current = null
          runCycleRef.current('mat_changed_settled')
        }, 350)
      }
    },
    [clearTimers, isEn, runQuietInspect, stop],
  )

  // Periodic 6s quiet dual-camera watch heartbeat while in 'watching' state
  useEffect(() => {
    if (mode !== 'watching') return
    const timer = window.setInterval(() => {
      void runQuietInspect('periodic_6s_watch')
    }, 6000)
    return () => window.clearInterval(timer)
  }, [mode, runQuietInspect])

  // Auto-stop if hardware disconnects, E-Stop latches, or collision hard-locks
  useEffect(() => {
    if (mode === 'off') return
    if (snapshot.estop_latched || collisionHardLocked || !isRealWorkerConnected(snapshot.worker_state)) {
      stop('safety_or_disconnect', { cancelTurn: false, silent: true })
    }
  }, [collisionHardLocked, mode, snapshot.estop_latched, snapshot.worker_state, stop])

  // Cleanup timers and abort controller on unmount
  useEffect(() => {
    return () => {
      clearTimers()
      abortRef.current?.abort()
    }
  }, [clearTimers])

  return {
    mode,
    cycleCount,
    watchTicks,
    watchNote,
    autoSortSessionId: autoSortSessionIdFor(baseSessionId),
    toggle,
    stop,
    handleWorldEvent,
  }
}
