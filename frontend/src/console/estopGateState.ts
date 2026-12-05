import type { StationSnapshot } from '../types/factory'

export type DashboardTab = 'cockpit' | 'flow' | 'traces' | 'compare'
export type GateVerdictState = 'checking' | 'pass' | 'shall_not_pass'
export const WS_CAMERA_CLOSE_HARDWARE_DISCONNECTED = 4000

export function isRealWorkerConnected(workerState: StationSnapshot['worker_state']): boolean {
  return (
    workerState === 'ready_holding' ||
    workerState === 'running_sort' ||
    workerState === 'returning_rest' ||
    workerState === 'estop_latched'
  )
}

export function shouldReconnectCameraWs(opts: {
  effectClosed: boolean
  closeCode: number
  workerState: StationSnapshot['worker_state']
}): boolean {
  if (opts.effectClosed) return false
  if (opts.closeCode === WS_CAMERA_CLOSE_HARDWARE_DISCONNECTED) return false
  return isRealWorkerConnected(opts.workerState)
}

export function shouldShowStartupGate(
  activeTab: DashboardTab,
  _gateState: GateVerdictState,
  workerState: StationSnapshot['worker_state'],
): boolean {
  // Never cover a live connected or E-Stopped cockpit with the Startup Gate
  // (e.g. if the operator re-runs config check from the top popover or refreshes while latched).
  return activeTab === 'cockpit' && !isRealWorkerConnected(workerState)
}

export function shouldTriggerEscEstop(opts: {
  keyModalOpen: boolean
  actionsMenuOpen: boolean
  preflightOpen: boolean
  hasOpenDialog: boolean
  workerState: StationSnapshot['worker_state']
  estopLatched: boolean
}): boolean {
  if (opts.keyModalOpen || opts.actionsMenuOpen || opts.preflightOpen || opts.hasOpenDialog) {
    return false
  }
  if (opts.estopLatched) {
    return false
  }
  return isRealWorkerConnected(opts.workerState)
}

export function isChatPanelFrozen(snapshot: Pick<StationSnapshot, 'estop_latched'>): boolean {
  return Boolean(snapshot.estop_latched)
}

export function shouldAutoEnterOnGatePass(opts: {
  autoEnterConfig: boolean
  alreadyAutoEntered: boolean
  skipAutoEnter?: boolean
}): boolean {
  return Boolean(opts.autoEnterConfig && !opts.alreadyAutoEntered && !opts.skipAutoEnter)
}

export function applyEstopLatchSnapshot(prev: StationSnapshot, reason: string): StationSnapshot {
  return {
    ...prev,
    worker_state: isRealWorkerConnected(prev.worker_state) ? 'estop_latched' : prev.worker_state,
    estop_latched: true,
    estop_reason: reason,
    arm_pose: {
      ...prev.arm_pose,
      layer: 'estop_lock',
      retract_phase: null,
      estop_held: true,
    },
  }
}

export function applyEstopResumeSnapshot(
  prev: StationSnapshot,
  serverSnapshot?: Partial<StationSnapshot> | null,
): StationSnapshot {
  return {
    ...prev,
    ...(serverSnapshot ?? {}),
    worker_state:
      serverSnapshot?.worker_state ??
      (prev.worker_state === 'estop_latched' ? 'ready_holding' : prev.worker_state),
    estop_latched: false,
    estop_reason: null,
    arm_pose: {
      ...prev.arm_pose,
      ...(serverSnapshot?.arm_pose ?? {}),
      layer: serverSnapshot?.arm_pose?.layer ?? 'idle',
      retract_phase: null,
      estop_held: false,
    },
  }
}

export function applyDisconnectToGateSnapshot(
  prev: StationSnapshot,
  serverSnapshot?: Partial<StationSnapshot> | null,
): StationSnapshot {
  return {
    ...prev,
    ...(serverSnapshot ?? {}),
    worker_state: 'disconnected',
    worker_error: null,
    warmup_stage: null,
    estop_latched: false,
    estop_reason: null,
    avatar_mood: 'idle',
    arm_pose: {
      ...prev.arm_pose,
      ...(serverSnapshot?.arm_pose ?? {}),
      layer: 'idle',
      retract_phase: null,
      sim_phase: 'idle',
      estop_held: false,
      control_hz: 0,
    },
  }
}

export interface PassiveDisconnectState {
  active: boolean
  dismissed: boolean
  kind: 'backend_ws' | 'worker_fault'
  reason: string
  sinceTs: string
  retryCount: number
}

export const INITIAL_PASSIVE_DISCONNECT: PassiveDisconnectState = {
  active: false,
  dismissed: false,
  kind: 'backend_ws',
  reason: '',
  sinceTs: '',
  retryCount: 0,
}

export interface ConnectionGuardSummary {
  /** True when the backend WS or hardware worker has passively dropped; NEVER show green "Online". */
  isOffline: boolean
  /** True when the explicit Disconnect Alert Modal should be visible. */
  showDisconnectModal: boolean
  /** True only when BOTH hardware worker and backend WS are genuinely alive. */
  isTrulyOnline: boolean
}

export function computeConnectionGuardState(opts: {
  wsConnected: boolean
  workerState: StationSnapshot['worker_state']
  passiveDisconnect: PassiveDisconnectState
}): ConnectionGuardSummary {
  const isOffline = Boolean(opts.passiveDisconnect.active || (!opts.wsConnected && opts.passiveDisconnect.sinceTs))
  const showDisconnectModal = Boolean(opts.passiveDisconnect.active && !opts.passiveDisconnect.dismissed)
  const isTrulyOnline = Boolean(opts.wsConnected && !isOffline && isRealWorkerConnected(opts.workerState))
  return { isOffline, showDisconnectModal, isTrulyOnline }
}
