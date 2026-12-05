import type { AppRuntimeSettings, HealthStatus, VoiceTier } from '../types/factory'

export type VlmBackendKind = 'openai' | 'gemini' | 'deepseek' | 'ollama'

export interface VoiceTierMeta {
  id: VoiceTier
  provider: 'openai' | 'gemini' | 'deepseek' | 'ollama'
  title: string
  subtitle: string
  badge: string
  voiceEngineLabel: string
  requiresKey: 'openai' | 'gemini' | 'deepseek' | null
  requiresLocalSherpa: boolean
  requiresOllama: boolean
}

export const VOICE_TIER_CATALOG: readonly VoiceTierMeta[] = [
  {
    id: 'cloud_realtime',
    provider: 'openai',
    title: 'OpenAI Realtime 语音',
    subtitle: 'gpt-realtime 原生低延迟全双工（WebRTC 优先 / WS 自动容灾）',
    badge: '旗舰实时',
    voiceEngineLabel: 'gpt-realtime (WebRTC / WS)',
    requiresKey: 'openai',
    requiresLocalSherpa: false,
    requiresOllama: false,
  },
  {
    id: 'gemini_live',
    provider: 'gemini',
    title: 'Gemini 3.8 Live 语音',
    subtitle: 'gemini-3.8-live 原生双工语音中继（AI Studio 含免费额度）',
    badge: '原生双工',
    voiceEngineLabel: 'gemini-3.8-live (WS Relay)',
    requiresKey: 'gemini',
    requiresLocalSherpa: false,
    requiresOllama: false,
  },
  {
    id: 'hybrid_balanced',
    provider: 'deepseek',
    title: 'DeepSeek + 本地声纹',
    subtitle: '国内直连 DeepSeek 对话 + 本机 CPU SenseVoice ASR & Kokoro TTS',
    badge: '国内直连',
    voiceEngineLabel: 'SenseVoice INT8 + Kokoro v1.1 (0 GB VRAM)',
    requiresKey: 'deepseek',
    requiresLocalSherpa: true,
    requiresOllama: false,
  },
  {
    id: 'local_offline',
    provider: 'ollama',
    title: 'Ollama 全离线语音',
    subtitle: '零云端费用：本机 Ollama + Silero VAD + SenseVoice + Kokoro v1.1',
    badge: '$0 离线',
    voiceEngineLabel: 'Ollama + Kokoro v1.1 (100% 本地)',
    requiresKey: null,
    requiresLocalSherpa: true,
    requiresOllama: true,
  },
]

export interface VlmProviderMeta {
  id: VlmBackendKind
  title: string
  subtitle: string
  badge: string
  requiresKey: 'openai' | 'gemini' | 'deepseek' | null
  requiresOllama: boolean
  models: ReadonlyArray<{ id: string; label: string; recommended?: boolean }>
}

export const VLM_PROVIDER_CATALOG: readonly VlmProviderMeta[] = [
  {
    id: 'openai',
    title: 'OpenAI Vision',
    subtitle: 'TOP+WRIST 双摄高精度识物，支持 high 细节与推理深度调节',
    badge: '推荐精度',
    requiresKey: 'openai',
    requiresOllama: false,
    models: [
      { id: 'gpt-5.4-mini', label: 'gpt-5.4-mini（快思考推荐）', recommended: true },
      { id: 'gpt-6.2-astra', label: 'gpt-6.2-astra（深度复盘）' },
      { id: 'gpt-6.2-sol', label: 'gpt-6.2-sol（旗舰通用）' },
      { id: 'gpt-5.4', label: 'gpt-5.4（高精度快响应）' },
    ],
  },
  {
    id: 'gemini',
    title: 'Gemini Vision',
    subtitle: '低延迟多模态视觉理解，性价比高',
    badge: '快速高性价比',
    requiresKey: 'gemini',
    requiresOllama: false,
    models: [{ id: 'gemini-3.8-flash', label: 'gemini-3.8-flash（推荐）', recommended: true }],
  },
  {
    id: 'deepseek',
    title: 'DeepSeek Vision',
    subtitle: '国内直连多模态接口（仅 deepseek-flash 支持图像输入）',
    badge: '国内直连',
    requiresKey: 'deepseek',
    requiresOllama: false,
    models: [
      { id: 'deepseek-flash', label: 'deepseek-flash（多模态推荐）', recommended: true },
    ],
  },
  {
    id: 'ollama',
    title: 'Ollama 本地 VLM',
    subtitle: '100% 本机视觉识别（$0 API 费，16GB GPU 与 SmolVLA V2 同驻）',
    badge: '$0 离线',
    requiresKey: null,
    requiresOllama: true,
    models: [
      {
        id: 'alice-sys2-qwen3vl-4b-instruct:v1',
        label: 'alice-sys2-qwen3vl-4b-instruct:v1（微调专用推荐 · 16GB 同驻）',
        recommended: true,
      },
      { id: 'qwen3-vl:4b-instruct', label: 'qwen3-vl:4b-instruct（本机原版基座 · 16GB 同驻）' },
      { id: 'qwen3-vl:2b-instruct', label: 'qwen3-vl:2b-instruct（极致轻量）' },
      { id: 'qwen3-vl:8b-instruct', label: 'qwen3-vl:8b-instruct（大参数）' },
    ],
  },
]

export function getVoiceTierMeta(tier: VoiceTier): VoiceTierMeta {
  return VOICE_TIER_CATALOG.find((t) => t.id === tier) ?? VOICE_TIER_CATALOG[0]
}

export function getVlmProviderMeta(backend: VlmBackendKind): VlmProviderMeta {
  return VLM_PROVIDER_CATALOG.find((v) => v.id === backend) ?? VLM_PROVIDER_CATALOG[0]
}

export function resolveActiveVlmModel(settings: AppRuntimeSettings): string {
  if (settings.vlm.backend === 'openai') return settings.vlm.openai_model
  if (settings.vlm.backend === 'deepseek') return settings.vlm.deepseek_model
  if (settings.vlm.backend === 'gemini') return settings.vlm.gemini_model
  return settings.ollama.vlm_model
}

export interface TierReadiness {
  tier: VoiceTier
  readyForVoice: boolean
  readyForText: boolean
  reasonZh: string
}

export interface VlmReadiness {
  backend: VlmBackendKind
  ready: boolean
  reasonZh: string
}

export function evaluateAllVoiceTiersReadiness(
  health: HealthStatus | null,
): Record<VoiceTier, TierReadiness> {
  const keys = health?.keys ?? {}
  const sherpaReady = Boolean(health?.sherpa?.all_local_speech_ready)
  const ollamaOnline = Boolean(health?.ollama?.online)

  const openaiKey = Boolean(keys.openai?.ready)
  const geminiKey = Boolean(keys.gemini?.ready)
  const deepseekKey = Boolean(keys.deepseek?.ready)

  return {
    cloud_realtime: {
      tier: 'cloud_realtime',
      readyForVoice: openaiKey,
      readyForText: openaiKey,
      reasonZh: openaiKey ? 'OpenAI Key 已就绪' : '缺少 OpenAI API Key (.api.key/openai.key)',
    },
    gemini_live: {
      tier: 'gemini_live',
      readyForVoice: geminiKey,
      readyForText: geminiKey,
      reasonZh: geminiKey ? 'Gemini Key 已就绪' : '缺少 Gemini API Key (.api.key/gemini.key)',
    },
    hybrid_balanced: {
      tier: 'hybrid_balanced',
      readyForVoice: deepseekKey && sherpaReady,
      readyForText: deepseekKey,
      reasonZh: !deepseekKey
        ? '缺少 DeepSeek API Key (.api.key/deepseek.key)'
        : sherpaReady
          ? 'DeepSeek Key + 本地 CPU 语音已就绪'
          : 'DeepSeek 文字就绪；语音需下载 backend/models 本地语音包',
    },
    local_offline: {
      tier: 'local_offline',
      readyForVoice: ollamaOnline && sherpaReady,
      readyForText: ollamaOnline,
      reasonZh: !ollamaOnline
        ? '本机 Ollama 未启动或不可达'
        : sherpaReady
          ? 'Ollama + 本地 CPU 语音全离线就绪'
          : 'Ollama 文字就绪；语音需下载 backend/models 本地语音包',
    },
  }
}

export function evaluateAllVlmBackendsReadiness(
  health: HealthStatus | null,
): Record<VlmBackendKind, VlmReadiness> {
  const keys = health?.keys ?? {}
  const ollamaOnline = Boolean(health?.ollama?.online)
  const openaiKey = Boolean(keys.openai?.ready)
  const geminiKey = Boolean(keys.gemini?.ready)
  const deepseekKey = Boolean(keys.deepseek?.ready)

  return {
    openai: {
      backend: 'openai',
      ready: openaiKey,
      reasonZh: openaiKey ? 'OpenAI Key 已就绪' : '缺少 OpenAI API Key',
    },
    gemini: {
      backend: 'gemini',
      ready: geminiKey,
      reasonZh: geminiKey ? 'Gemini Key 已就绪' : '缺少 Gemini API Key',
    },
    deepseek: {
      backend: 'deepseek',
      ready: deepseekKey,
      reasonZh: deepseekKey ? 'DeepSeek Key 已就绪' : '缺少 DeepSeek API Key',
    },
    ollama: {
      backend: 'ollama',
      ready: ollamaOnline,
      reasonZh: ollamaOnline ? '本机 Ollama 在线 ($0)' : '本机 Ollama 离线（运行 ollama serve）',
    },
  }
}

export interface ResolvedActivePipeline {
  tier: VoiceTier
  tierTitle: string
  interactionMode: 'voice' | 'text'
  brainLabel: string
  voiceLabel: string
  vlmLabel: string
  vlaLabel: string
  billable: boolean
  topPillLabel: string
}

export function resolveActivePipeline(settings: AppRuntimeSettings, health?: HealthStatus | null): ResolvedActivePipeline {
  const meta = getVoiceTierMeta(settings.voice_tier)
  const isText = settings.interaction_mode === 'text'

  let brainLabel = settings.openai_chat_model
  let voiceLabel = isText ? '纯文字模式（零语音费用）' : `${settings.realtime_model} · ${settings.realtime_voice}`
  let shortVoice = isText ? `${settings.openai_chat_model} 文字` : settings.realtime_model
  let billable = true

  if (settings.voice_tier === 'gemini_live') {
    brainLabel = settings.gemini_chat_model
    voiceLabel = isText ? '纯文字模式（零语音费用）' : `${settings.gemini_live_model} · ${settings.gemini_voice}`
    shortVoice = isText ? `${settings.gemini_chat_model} 文字` : settings.gemini_live_model
  } else if (settings.voice_tier === 'hybrid_balanced') {
    brainLabel = settings.hybrid_llm_model
    voiceLabel = isText
      ? '纯文字模式'
      : `SenseVoice + ${settings.local_tts_engine === 'matcha' ? 'Matcha' : `Kokoro #${settings.kokoro_speaker_id}`}`
    shortVoice = isText ? `${settings.hybrid_llm_model} 文字` : `DeepSeek + Kokoro`
  } else if (settings.voice_tier === 'local_offline') {
    brainLabel = settings.ollama.chat_model
    voiceLabel = isText
      ? '纯文字模式（$0 本地）'
      : `SenseVoice + ${settings.local_tts_engine === 'matcha' ? 'Matcha' : `Kokoro #${settings.kokoro_speaker_id}`} ($0 本地)`
    shortVoice = isText ? `Ollama $0` : `Ollama + Kokoro $0`
    billable = false
  }

  const vlmModel = resolveActiveVlmModel(settings)
  const vlmBillable = settings.vlm.backend !== 'ollama'
  const effectiveBillable =
    typeof health?.active_pipeline?.is_local_llm === 'boolean'
      ? !health.active_pipeline.is_local_llm || vlmBillable
      : billable || vlmBillable

  return {
    tier: settings.voice_tier,
    tierTitle: meta.title,
    interactionMode: settings.interaction_mode,
    brainLabel: `VLM ReAct · ${settings.vlm.backend.toUpperCase()} · ${vlmModel}`,
    voiceLabel,
    vlmLabel: `${settings.vlm.backend.toUpperCase()} · ${vlmModel} (TOP:${settings.vlm.detail ?? 'high'}/${settings.vlm.max_image_dim}px)`,
    vlaLabel: `${settings.robot.policy_family.toUpperCase()} · ${settings.robot.policy_id}`,
    billable: effectiveBillable,
    topPillLabel: isText ? `文字 · VLM编排/视觉 ${vlmModel}` : `语音 ${shortVoice} · VLM编排/视觉 ${vlmModel}`,
  }
}
