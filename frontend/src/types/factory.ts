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
export type WorkerState = VlaWorkerState
export type UiBootMode = '3d-factory' | 'naive'
export type LanguageMode = 'zh-CN' | 'en-US' | 'auto'
export type InteractionMode = 'voice' | 'text'
export type VoiceTier = 'cloud_realtime' | 'gemini_live' | 'hybrid_balanced' | 'local_offline'
export type RealtimeTransport = 'auto' | 'webrtc' | 'ws_relay'
export type LocalTtsEngine = 'kokoro_v1_1' | 'kokoro' | 'matcha'
export type ProactiveMode = 'off' | 'gentle' | 'lively'
export type RenderQuality = 'cinema' | 'fast'
export type GateAccessStatus = 'checking' | 'pass' | 'shall_not_pass'
export type FactorySeatState = 'gate' | 'workshop' | 'waiting_outside'
export type FactoryCameraMode =
  | 'gate_s1'
  | 'airlock_entrance'
  | 'waiting_outside'
  | 'gate_entry'
  | 'gate_lookdown'
  | 'console_seated'
  | 'workshop_seated'
  | 'telemetry_wall'
  | 'monitor_inspector'
  | 'bench_closeup'
  | 'steep_lookdown'
export type FactoryDebugMode = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7

export type CompanionSpeechState = 'idle' | 'listening' | 'thinking' | 'speaking'
export type CompanionEmotion =
  | 'neutral'
  | 'warm_smile'
  | 'playful'
  | 'focused_serving'
  | 'celebrating'
  | 'apologetic'
  | 'curious'
  | 'shy'
  | 'surprised'
  | 'teasing'

export type CompanionGesture =
  | 'none'
  | 'wave'
  | 'nod'
  | 'dispatch'
  | 'point_monitors'
  | 'celebrate'
  | 'bow'
  | 'think'
  | 'heart'
  | 'shrug'
  | 'gate_block'
  | 'gate_welcome'

export type MicroLifeCue =
  | 'none'
  | 'glance_monitors'
  | 'gentle_smile'
  | 'subtle_nod'
  | 'curious_tilt'
  | 'playful_wink'
  | 'think_chin'
  | 'warm_heart'

export type ActiveVoiceTransport =
  | 'idle'
  | 'openai_webrtc'
  | 'openai_ws_relay'
  | 'gemini_live_ws'
  | 'local_ws'

export type VoiceConnectionState = 'disconnected' | 'connecting' | 'connected' | 'reconnecting' | 'error'

export type ProactiveTriggerKind =
  | 'greeting'
  | 'idle_banter'
  | 'robot_milestone'
  | 'afk_kickout'
  | 'welcome_back'

export interface LipSyncVisemeWeights {
  jawOpen: number
  mouthFunnel: number
  mouthPucker: number
  mouthStretch: number
  mouthSmile: number
  mouthClose: number
  mouthShrugUpper: number
  mouthRollLower: number
}

export interface VrmVisemeWeights {
  aa: number
  ih: number
  ou: number
  ee: number
  oh: number
}

export interface LipSyncFrame {
  rms: number
  energy: number
  zcr: number
  speaking: boolean
  viseme: LipSyncVisemeWeights
  vrmVisemes?: VrmVisemeWeights
  source?: 'wlipsync' | 'worklet' | 'analyser'
  waveform: number[]
  timestampMs: number
}

export const EMPTY_VRM_VISEMES: VrmVisemeWeights = {
  aa: 0,
  ih: 0,
  ou: 0,
  ee: 0,
  oh: 0,
}

export const EMPTY_LIPSYNC_FRAME: LipSyncFrame = {
  rms: 0,
  energy: 0,
  zcr: 0,
  speaking: false,
  viseme: {
    jawOpen: 0,
    mouthFunnel: 0,
    mouthPucker: 0,
    mouthStretch: 0,
    mouthSmile: 0,
    mouthClose: 0,
    mouthShrugUpper: 0,
    mouthRollLower: 0,
  },
  vrmVisemes: { ...EMPTY_VRM_VISEMES },
  waveform: Array.from({ length: 24 }, () => 0),
  timestampMs: 0,
}

export interface VoiceLatencyTelemetry {
  asr_ms?: number | null
  llm_ttft_ms?: number | null
  llm_total_ms?: number | null
  tts_ms?: number | null
  e2e_ttfa_ms?: number | null
  provider?: string | null
  model?: string | null
}

export interface RealtimeBillingSummary {
  total_usd: number
  input_audio_tokens?: number
  output_audio_tokens?: number
  warn_usd?: number
  max_usd?: number
}

export interface RecordingConfigSettings {
  video_enabled: boolean
  render_composite: boolean
  video_fps: number
  video_max_runs: number
  video_max_total_gb: number
  record_audio: boolean
}

export interface RunStorageSummary {
  total_runs: number
  runs_with_video: number
  video_total_bytes: number
  video_total_mb: number
  video_total_gb: number
  logs_total_bytes: number
  logs_total_mb: number
  video_max_runs: number
  video_max_total_gb: number
  video_enabled_setting: boolean
  render_composite_setting: boolean
  video_fps_setting: number
}

export interface RunManifestSummary {
  schema_version?: string
  run_id: string
  trigger: string
  status: string
  started_at_iso: string
  ended_at_iso?: string | null
  duration_s?: number
  orchestrator_vlm?: { provider?: string; model?: string; reasoning_effort?: string }
  voice_tier?: string
  realtime_model?: string
  policy_id?: string
  policy_family?: string
  recording?: {
    logs_always_complete?: boolean
    video_enabled?: boolean
    video_active?: boolean
    render_composite?: boolean
    video_fps?: number
  }
  counters?: Record<string, number>
  files?: {
    timeline?: string
    react_turns?: string
    vlm_inspections?: string
    vlm_frames?: string[]
    robot_rollouts?: string
    robot_retracts?: string
    robot_joints?: string
    voice_transcripts?: string
    audio_files?: string[]
    video_files?: string[]
    subtitles?: string | null
    report?: string | null
  }
  video_pruned_at?: string | null
  video_pruned_reason?: string | null
}

export interface RunTimelineEvent {
  run_id: string
  seq: number
  timestamp_iso: string
  t_rel_ms: number
  category: string
  event_type: string
  turn_id?: string | null
  task_id?: string | null
  call_id?: string | null
  inspection_id?: string | null
  pick_id?: string | null
  summary: string
  payload: Record<string, unknown>
}

export interface RunDetailResponse {
  ok: boolean
  manifest: RunManifestSummary
  timeline: RunTimelineEvent[]
  react_turns: Array<Record<string, unknown>>
  vlm_inspections: Array<Record<string, unknown>>
  robot_rollouts: Array<Record<string, unknown>>
  voice_transcripts: Array<Record<string, unknown>>
  audio_tracks: Array<Record<string, unknown>>
}

export type SafetySupervisionLevel = 'relaxed' | 'balanced' | 'strict' | 'paranoid'
export type MemoryMode = 'stateless_logs' | 'rolling_compact' | 'full_with_auto_compact'

export interface ContextBreakdown {
  system_tokens: number
  tools_tokens: number
  memory_tokens: number
  message_tokens: number
  total_tokens: number
}

export interface ContextBudgetSnapshot {
  used_tokens: number
  limit_tokens: number
  usage_ratio: number
  percent: number
  memory_mode: MemoryMode
  breakdown: ContextBreakdown
  soft_threshold_ratio: number
  hard_threshold_ratio: number
  usage_source: 'provider' | 'estimated'
  provider_input_tokens?: number | null
  in_turn_pruned: boolean
  compacted: boolean
  compaction_count: number
  requested_limit_tokens?: number | null
  clamped_for_vram: boolean
  clamp_reason: string
  model: string
  provider: string
}

export interface ConversationContextState {
  ok: boolean
  session_id: string
  memory_mode: MemoryMode
  context_budget: ContextBudgetSnapshot
  memory_preview: {
    active_summary: string
    active_history_messages: number
    total_session_messages: number
    compaction_count: number
    retained_items: Array<{
      role: string
      preview: string
      tool_summary?: string
      ts: string
    }>
  }
  live_state_preview: string
  rule_reminder: string
  archive_logs: {
    run_id: string | null
    active: boolean
    turns: number
    rollouts: number
    inspections: number
    events: number
  }
}

export interface System2RuntimeSettings {
  profile?: 'local_first_hybrid' | 'local_offline' | 'cloud_api_edge' | 'remote_lan_vlm'
  fast_provider?: 'ollama' | 'openai' | 'deepseek' | 'gemini'
  fast_model?: string
  safety_level?: SafetySupervisionLevel
  human_intrusion_action?: 'pause_hold' | 'estop' | 'warn_only'
  sentinel_hz?: number
  vlm_supervise_active_hz?: number
  vlm_supervise_watch_hz?: number
  memory_mode?: MemoryMode
  context_compact_soft_ratio?: number
  context_compact_hard_ratio?: number
  context_keep_recent_messages?: number
}

export interface AppRuntimeSettings {
  startup: {
    auto_enter_on_pass: boolean
  }
  interaction_mode: InteractionMode
  voice_tier: VoiceTier
  ai_provider?: 'openai' | 'deepseek' | 'gemini' | 'ollama' | null
  realtime_transport: RealtimeTransport
  realtime_model: string
  realtime_voice: string
  realtime_transcribe_model: string
  openai_chat_model: string
  openai_reasoning_effort: 'none' | 'low' | 'medium' | 'high' | 'xhigh'
  gemini_live_model: string
  gemini_voice: string
  gemini_chat_model: string
  gemini_tts_model: string
  hybrid_llm_provider: 'openai' | 'gemini' | 'deepseek'
  hybrid_llm_model: string
  hybrid_tts_mode: 'local' | 'openai'
  openai_tts_model: string
  openai_tts_voice: string
  local_tts_engine: LocalTtsEngine
  kokoro_speaker_id: number
  tts_speed: number
  tts_pitch_semitones: number
  kokoro_blend_speaker_id: number | null
  kokoro_blend_weight: number
  speak_on_text: boolean
  proactive_mode: ProactiveMode
  render_quality: RenderQuality
  realtime_session_warn_usd: number
  realtime_session_max_usd: number
  language: LanguageMode
  language_drift_policy: 'soft' | 'hard'
  full_duplex: boolean
  proxy_mode: 'auto' | 'direct' | 'socks5'
  socks5_proxy_url: string
  ollama: {
    base_url: string
    chat_model: string
    vlm_model: string
    num_gpu: number | 'auto'
    num_ctx: number
    auto_clamp_num_ctx?: boolean
    disable_thinking: boolean
    keep_alive: string | number
    temperature: number
  }
  vlm: {
    backend: 'openai' | 'deepseek' | 'gemini' | 'ollama'
    openai_model: string
    deepseek_model: string
    gemini_model: string
    reasoning_effort?: 'none' | 'low' | 'medium' | 'high' | 'xhigh'
    detail?: 'low' | 'auto' | 'high'
    timeout_s: number
    max_image_dim: number
  }
  system2?: System2RuntimeSettings
  cameras: {
    tabletop_source: 'simulation' | 'camera'
    user: string | null
    main: string | null
    top: string | null
    wrist: string | null
    wrist_rotate_180: boolean
    mjpeg_fps: number
  }
  robot: {
    backend: RobotBackendKind
    task_protocol: string
    policy_id: string
    policy_family: PolicyFamily
    checkpoint_path: string
    base_vlm_path: string
    vla_python_executable: string
    device: 'cuda' | 'cpu'
    fps: number
    follower_port: string
    follower_id: string
    calibration_dir: string
    profile_path: string
    rollout_duration_s: number
    stop_on_rest: boolean
    n_action_steps: number
  }
  recording?: RecordingConfigSettings
}

export interface PipelineSlotInfo {
  provider: string
  model: string
  api_endpoint?: string
  transport?: string
  route?: string
  voice_id?: string
  voice_label?: string
  backend?: string
  detail?: string
  max_image_dim?: number
  reasoning_effort?: string
  location?: string
  location_label?: string
  billable?: boolean
  cost_hint?: string
}

export interface ActivePipelineTelemetry {
  interaction_mode?: InteractionMode
  mode_id?: VoiceTier
  mode_label?: string
  is_local_llm?: boolean
  ollama_online?: boolean
  voice_asr?: PipelineSlotInfo
  voice_llm?: PipelineSlotInfo
  voice_tts?: PipelineSlotInfo
  react_orchestrator_vlm?: PipelineSlotInfo
  text_chat_llm?: PipelineSlotInfo
  proactive_tts?: PipelineSlotInfo
  vision_vlm?: PipelineSlotInfo
  keys_ready?: Record<string, boolean>
  billing_notice?: string
}

export interface VramTelemetry {
  status: 'safe' | 'warning' | 'conflict'
  budget_gb: number
  local_voice_vram_gb: number
  estimated_vla_vram_gb: number
  projected_total_gb: number
  effective_ollama_num_gpu: number
  ollama_num_gpu_clamped: boolean
  warnings: string[]
}

export interface HealthStatus {
  ok?: boolean
  app?: string
  version?: string
  default_ui_mode?: UiBootMode
  worker_state?: VlaWorkerState
  policies?: ManifestPolicyInfo[]
  keys?: Record<string, { ready: boolean; source?: string }>
  ollama?: { online: boolean; base_url?: string; models?: string[] }
  sherpa?: {
    all_local_speech_ready: boolean
    silero_vad?: { ready: boolean }
    sense_voice_int8?: { ready: boolean }
    kokoro_v1_1?: { ready: boolean }
    matcha_zh_en?: { ready: boolean }
  }
  gpu?: { available: boolean; gpu_name?: string | null; used_gb?: number | null; total_gb?: number | null; free_gb?: number | null }
  vram?: VramTelemetry
  active_pipeline?: ActivePipelineTelemetry
}

export interface VoiceTestOptions {
  text?: string
  voice?: string
  engine?: 'openai' | 'realtime' | 'gemini' | 'kokoro_v1_1' | 'kokoro' | 'matcha'
  tier_override?: VoiceTier
  local_engine_override?: LocalTtsEngine
  kokoro_speaker_id?: number
  tts_speed?: number
  tts_pitch_semitones?: number
  language?: LanguageMode
}

export interface VoiceCatalogOption {
  id: string
  label: string
  label_en?: string
  gender?: string
  recommended?: boolean
  speaker_id?: number
  speaker_name?: string
  description?: string
}

export interface VoicesCatalogResponse {
  ok: boolean
  active: {
    interaction_mode: InteractionMode
    voice_tier: VoiceTier
    realtime_model: string
    realtime_voice: string
    gemini_live_model: string
    gemini_voice: string
    openai_tts_model?: string
    openai_tts_voice?: string
    local_tts_engine: LocalTtsEngine
    kokoro_speaker_id: number
    kokoro_speaker_name: string
    tts_speed?: number
    tts_pitch_semitones?: number
  }
  realtime_models: VoiceCatalogOption[]
  realtime_voices: VoiceCatalogOption[]
  gemini_models: VoiceCatalogOption[]
  gemini_voices: VoiceCatalogOption[]
  openai_tts_voices: VoiceCatalogOption[]
  kokoro_voices: VoiceCatalogOption[]
  local_engines: VoiceCatalogOption[]
}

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

export interface OfflineV2Metrics {
  best_step?: number
  h15_arm5_mae_deg: number
  h15_gripper_mae_pct?: number
  t0_overall_mae_deg: number
  t0_arm5_mae_deg?: number
  h40_arm5_mae_deg?: number
  pan_spread_deg: number
  l1_lr_deg?: number
  pan_monotonic_strict?: boolean
  state_ood_neg1_frames?: number | null
  do_nothing_gate_passed: boolean
  language_gate_passed: boolean
  all_gates_passed: boolean
}

export interface ManifestPolicyInfo {
  id: string
  label: string
  family: PolicyFamily
  local_subdir?: string
  local_dir?: string
  hf_repo_id?: string
  hf_repo?: string
  revision?: string
  hf_revision?: string
  training_archive_repo_id?: string
  weights_sha256?: string
  weights_size_gib?: number
  protocol_id: string
  weights_present: boolean
  weights_size_mib: number
  base_deps_ready?: boolean
  base_deps_detail?: string
  offline_base_deps?: string[]
  chunk_size?: number
  estimated_vram_gb?: number
  vram_estimate_gb: number
  inference_precision?: string
  recommended_n_action_steps: number
  status: string
  physical_evaluation_status?: string
  offline_v2_metrics?: OfflineV2Metrics | null
}

export interface PolicySwitchResponse {
  ok: boolean
  mode: 'config_updated' | 'hot_switched' | 'rejected' | 'error'
  policy_id: string
  policy_family: PolicyFamily
  checkpoint_path?: string
  n_action_steps?: number
  chunk_size?: number
  vram_used_gb?: number
  load_time_s?: number
  inference_precision?: string
  torque_held?: boolean
  worker_state: VlaWorkerState
  error?: string | null
  snapshot?: StationSnapshot | null
}

export type CompareSource = 'live_cameras' | 'v2_dev_sample' | 'inline'

export interface PolicyCompareDevSample {
  sample_idx: number
  episode_index: number
  dataset_index: number
  progress: number
  task: string
  label: string
}

export interface PolicyCompareDevSamplesResponse {
  ok: boolean
  available: boolean
  dataset_repo: string
  samples: PolicyCompareDevSample[]
}

export interface PolicyCompareRequestPayload {
  policy_ids: string[]
  source: CompareSource
  task: string
  sample_idx?: number
  include_language_probe: boolean
  seed?: number
  mock_mode?: boolean
}

export interface PolicyCompareLanguageProbeResult {
  window: string
  head_window?: string
  tail_pan_by_prompt: Record<string, number>
  head_pan_by_prompt?: Record<string, number>
  pan_spread_deg: number
  pan_monotonic_strict: boolean
  pan_physical_left_gt_mid_gt_right?: boolean
  l1_lr_deg: number
  pairwise_pan_tail_deg?: Record<string, number>
  pairwise_l1_tail_deg?: Record<string, number>
  language_gate_passed: boolean
}

export interface PolicyCompareModelResult {
  policy_id: string
  label: string
  policy_family: PolicyFamily
  ok: boolean
  error?: string | null
  load_ms: number
  infer_ms: number
  peak_vram_gib: number
  chunk_horizon: number
  inference_precision: string
  t0: number[]
  h15_traj: number[][]
  h40_traj: number[][]
  language_probe?: PolicyCompareLanguageProbeResult | null
  gt_metrics?: {
    t0_mae_deg?: number
    t0_arm5_mae_deg?: number
    h15_arm5_mae_deg?: number
    h15_gripper_mae_pct?: number | null
    h40_arm5_mae_deg?: number
    per_joint_t0_abs_err?: number[]
  } | null
  offline_v2_metrics?: OfflineV2Metrics | null
}

export interface PolicyComparePairwiseDelta {
  model_a: string
  model_b: string
  t0_mae_deg: number
  t0_arm5_mae_deg: number
  t0_per_joint_abs_diff: number[]
  h15_mae_deg: number
  h15_arm5_mae_deg: number
  h15_gripper_mae_pct: number
}

export interface PolicyCompareObservation {
  source: CompareSource
  task: string
  state_deg: number[]
  top_jpg_b64: string
  wrist_jpg_b64: string
  sample_idx?: number | null
  episode_index?: number | null
  progress?: number | null
  gt_chunk?: number[][] | null
}

export interface PolicyCompareResponse {
  ok: boolean
  compare_id: string
  created_at_iso: string
  source: CompareSource
  task: string
  seed: number
  sequential_16gb_mode: boolean
  mock_mode: boolean
  receipt_path?: string | null
  observation: PolicyCompareObservation
  results: PolicyCompareModelResult[]
  pairwise_deltas: PolicyComparePairwiseDelta[]
  error?: string | null
}

export interface VlaPreflightCheckItem {
  key: string
  group?: 'config' | 'voice' | 'vlm' | 'hardware'
  provider?: string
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
  vlm_provider?: 'openai' | 'deepseek' | 'gemini' | 'ollama'
  vlm_model?: string
  vlm_reasoning_effort?: string
  vlm_detail?: 'low' | 'auto' | 'high'
  vlm_max_image_dim?: number
  vlm_latency_ms?: number | null
  voice_provider?: string
  voice_model?: string
  interaction_mode?: InteractionMode
  voice_tier?: VoiceTier
  realtime_model?: string
  realtime_voice?: string
  gemini_live_model?: string
  gemini_voice?: string
  local_tts_engine?: LocalTtsEngine
  kokoro_speaker_id?: number
  full_duplex?: boolean
  speak_on_text?: boolean
  language?: LanguageMode
  local_speech_ready?: boolean
  policy_id: string
  safety_level?: SafetySupervisionLevel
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
  ai_probe?: {
    ok: boolean
    provider?: string
    model?: string
    latency_ms?: number | null
    error?: string | null
  }
  vlm_probe?: {
    ok: boolean
    provider?: string
    model?: string
    latency_ms?: number | null
    error?: string | null
  }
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
  collision_hard_locked?: boolean
  collision_reason?: string
  world_state?: Record<string, unknown> | null
  avatar_mood: string
  arm_pose: ArmPoseState
  inventory: StationInventory
  queue: SortingQueueItem[]
  active_run_id?: string | null
  video_recording_active?: boolean
}

export interface ChatBubble {
  id: string
  role: 'operator' | 'alice'
  text: string
  timestampIso: string
  harnessSteps?: Array<{
    step: number
    stage: string
    label: string
    status: string
    latency_ms: number
    detail: string
    thought?: string
    visual_analysis?: Record<string, unknown>
    tool_name?: string
    tool_args?: Record<string, unknown>
    telemetry?: Record<string, unknown>
  }>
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
