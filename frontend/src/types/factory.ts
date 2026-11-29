export type SkuSlotId = 'guoren' | 'nangua' | 'mahua'
export type BinId = 'left' | 'middle' | 'right'
export type RobotBackendKind = 'lerobot-rollout'
export type PolicyFamily = 'smolvla' | 'pi05' | 'groot'
export type VlaWorkerState =
  | 'disconnected'
  | 'preflight'
  | 'warming_up'
  | 'ready_holding'
  | 'running_sort'
  | 'returning_rest'
  | 'estop_latched'
  | 'fault'
export type LanguageMode = 'zh-CN' | 'en-US' | 'auto'
export type InteractionMode = 'voice' | 'text'
export type VoiceTier = 'cloud_realtime' | 'gemini_live' | 'hybrid_balanced' | 'local_offline'
export type RenderQuality = 'cinema' | 'fast'
export type FactoryCameraMode = 'gate_s1' | 'airlock_entrance' | 'console_seated' | 'telemetry_wall' | 'bench_closeup' | 'steep_lookdown'
export type FactoryDebugMode = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7

export interface StationInventory {
  guoren: number
  nangua: number
  mahua: number
  bin_left: number
  bin_middle: number
  bin_right: number
  unknown_objects: string[]
  source: 'unscanned' | 'vlm' | 'manual'
  verification_state?: 'verified' | 'estimated_open_loop' | 'stale'
  confidence: number
  notes: string
  observed_at_iso: string
}

export interface ArmPoseState {
  mode?: string
  layer?: string
  phase: string
  retract_phase?: string | null
  sim_phase: string
  target_sku: SkuSlotId | null
  target_bin: BinId | null
  grasped_sku: SkuSlotId | null
  gripper_open: number
  progress: number
  elapsed_s?: number
  max_duration_s?: number
  stop_on_rest?: boolean
  estop_held: boolean
  in_rest_envelope?: boolean
  max_rest_delta_deg?: number
  joints_deg: Record<string, number>
  control_hz: number
}

export interface CameraRoleInfo {
  role: string
  source: string | null
  resolved_device?: string | null
  mode: string
  online: boolean
  already_oriented?: boolean
  rotate_180?: boolean
  width: number | null
  height: number | null
  aspect: number | null
}

export interface CamerasListResponse {
  ok: boolean
  tabletop_source: 'simulation' | 'camera'
  mjpeg_fps: number
  roles: Record<string, CameraRoleInfo>
}

export interface SortingQueueItem {
  id: string
  sku_id: SkuSlotId
  target_bin: BinId
  instruction: string
  label_zh: string
  sequence_index: number
  total_in_batch: number
  status: string
  attempt: number
  verification_status: string
  error_message: string | null
  hz: number | null
  duration_s: number | null
  stop_reason: string | null
}

export interface ManifestPolicyInfo {
  id: string
  label: string
  family: PolicyFamily
  protocol_id: string
  weights_present: boolean
  weights_size_mib: number
  vram_estimate_gb: number
  recommended_n_action_steps: number
  status: string
}

export interface VlaPreflightCheckItem {
  key: string
  label_zh: string
  config_field?: string
  current_value?: string
  fix_hint_zh?: string
  ok: boolean
  required: boolean
}

export interface WarmupStageInfo {
  step: number
  total: number
  label: string
}

export interface VlaPreflightResponse {
  ok: boolean
  ready: boolean
  missing: string[]
  missing_zh?: string[]
  checks: Record<string, boolean>
  checks_zh?: VlaPreflightCheckItem[]
  worker_state: VlaWorkerState
  protocol: string
  policy_id: string
  policy_family: PolicyFamily
  policies: ManifestPolicyInfo[]
  summary: string
}

export interface ConfigCheckActiveSummary {
  config_file: string
  auto_enter_on_pass: boolean
  ai_provider: string
  ai_model: string
  reasoning_effort: string
  ai_latency_ms?: number | null
  policy_id: string
  max_duration_s?: number
  stop_on_rest?: boolean
  slice_timeout_s?: number
  follower_port: string
  top_camera: string
  wrist_camera: string
  main_camera: string
}

export interface ConfigCheckResponse {
  ok: boolean
  verdict: 'PASS' | 'SHALL_NOT_PASS'
  passed_count: number
  total_count: number
  failed_items: VlaPreflightCheckItem[]
  all_items: VlaPreflightCheckItem[]
  config_status: {
    config_file: string
    exists: boolean
    valid: boolean
    error?: string | null
  }
  preflight: VlaPreflightResponse
  worker_state: VlaWorkerState
  active_summary: ConfigCheckActiveSummary
}

export interface StationSnapshot {
  backend: RobotBackendKind
  policy_id: string
  policy_family: PolicyFamily
  worker_state: VlaWorkerState
  worker_error: string | null
  warmup_stage?: WarmupStageInfo | null
  estop_latched: boolean
  estop_reason: string | null
  avatar_mood: string
  arm_pose: ArmPoseState
  inventory: StationInventory
  queue: SortingQueueItem[]
}

export interface ChatBubble {
  id: string
  role: 'operator' | 'alice'
  text: string
  timestampIso: string
}

export const SKU_META: Record<
  SkuSlotId,
  { slotCode: string; bin: BinId; binLabelZh: string; nameZh: string; color: string; instructionEn: string }
> = {
  guoren: {
    slotCode: 'BIN-01',
    bin: 'left',
    binLabelZh: '1 号左仓',
    nameZh: '夏威夷果仁酥',
    color: '#a86f46',
    instructionEn: 'Put the brown macadamia snack into the left box.',
  },
  nangua: {
    slotCode: 'BIN-02',
    bin: 'middle',
    binLabelZh: '2 号中仓',
    nameZh: '南瓜仁酥',
    color: '#4ea874',
    instructionEn: 'Put the pumpkin seed crisp into the middle box.',
  },
  mahua: {
    slotCode: 'BIN-03',
    bin: 'right',
    binLabelZh: '3 号右仓',
    nameZh: '小麻花',
    color: '#e6ae3c',
    instructionEn: 'Put the yellow twist snack into the right box.',
  },
}
