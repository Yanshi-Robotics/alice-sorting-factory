import * as THREE from 'three'
import { describe, expect, it } from 'vitest'
import { resolveBootMode } from '../App'
import { FormantVisemeAnalyzer } from '../core/audio/formantDsp'
import { GATE_DOOR_OPEN_SFX_URL, GATE_WELCOME_PA_URL } from '../core/audio/GateAudioCue'
import { formantVisemeToVrmVisemes, mapWLipSyncToVrmVisemes } from '../core/audio/LipSyncEngine'
import {
  evaluateAllVlmBackendsReadiness,
  evaluateAllVoiceTiersReadiness,
  resolveActivePipeline,
} from '../core/pipelineSummary'
import { FacePresenceDebouncer } from '../core/presence/useFaceLookAt'
import { buildFactoryProactiveCue, IDLE_BANTER_EN, IDLE_BANTER_ZH } from '../core/voice/ProactiveHostEngine'
import {
  extractInlineExpressionTags,
  inferFactoryExpressionFromText,
  isAsrSilenceHallucination,
  isVoiceEstopIntent,
  VoiceSessionClient,
} from '../core/voice/VoiceSessionClient'
import { verifyMonitorScreenGeometryUvAndNormal } from '../stage/ConveyorRobotMonitor'
import { ALICE_GATE_POS, FACTORY_VRMA_CLIP_URLS, VRM_ALICE_WASTELAND_URL } from '../stage/sceneConfig'
import type { AppRuntimeSettings, HealthStatus } from '../types/factory'

describe('Dual boot mode resolution (3D Factory Mode vs Naive Mode)', () => {
  it('enforces URL query > window.__ALICE_BOOT_MODE__ > VITE_DEFAULT_UI_MODE > 3d-factory default', () => {
    expect(resolveBootMode('', undefined, undefined)).toBe('3d-factory')
    expect(resolveBootMode('', 'naive', '3d-factory')).toBe('naive')
    expect(resolveBootMode('', '3d-factory', 'naive')).toBe('3d-factory')
    expect(resolveBootMode('', undefined, 'naive')).toBe('naive')
    expect(resolveBootMode('?mode=naive', '3d-factory', '3d-factory')).toBe('naive')
    expect(resolveBootMode('?mode=3d-factory', 'naive', 'naive')).toBe('3d-factory')
    expect(resolveBootMode('?gate=s1', 'naive', 'naive')).toBe('3d-factory')
    // Legacy aliases are not silently mapped; unknown values fall back to default 3d-factory
    expect(resolveBootMode('?mode=debug', undefined, undefined)).toBe('3d-factory')
  })
})

describe('3-screen control-room geometry & Wasteland Alice contracts', () => {
  it('validates upright [0,1] UV and +Z normal on monitor screen quads and rejects inverted quads', () => {
    const goodGeom = new THREE.PlaneGeometry(0.4, 0.3)
    const goodMesh = new THREE.Mesh(goodGeom)
    const goodRes = verifyMonitorScreenGeometryUvAndNormal(goodMesh)
    expect(goodRes.ok).toBe(true)
    expect(goodRes.normalZ).toBeGreaterThan(0.99)

    // Inverted normal (-Z) must fail
    const badGeom = new THREE.PlaneGeometry(0.4, 0.3)
    badGeom.rotateY(Math.PI)
    const badRes = verifyMonitorScreenGeometryUvAndNormal(new THREE.Mesh(badGeom))
    expect(badRes.ok).toBe(false)
    expect(badRes.normalZ).toBeLessThan(-0.99)
  })

  it('anchors Wasteland Alice grounded on exterior wet apron (y = 0) and defines all 11 VRMA clips & Gate audio cues', () => {
    expect(VRM_ALICE_WASTELAND_URL).toBe('/models/vrm/alice-wasteland-v1.vrm')
    expect(ALICE_GATE_POS[1]).toBe(0)
    expect(Object.keys(FACTORY_VRMA_CLIP_URLS)).toHaveLength(11)
    expect(GATE_DOOR_OPEN_SFX_URL).toBe('/audio/gate_blast_door_open.wav')
    expect(GATE_WELCOME_PA_URL).toBe('/audio/gate_welcome_pa.wav')
  })
})

describe('LipSyncEngine viseme mapping & formant DSP', () => {
  it('maps wLipSync MFCC weights to VRM 1.0 5-vowel visemes and silences below noise floor', () => {
    const silent = mapWLipSyncToVrmVisemes({ A: 0.9 }, 0.01)
    expect(silent.aa).toBe(0)

    const active = mapWLipSyncToVrmVisemes({ A: 0.8, O: 0.2 }, 0.65)
    expect(active.aa).toBeGreaterThan(active.oh)
    expect(active.aa).toBeGreaterThan(0.4)

    const formant = formantVisemeToVrmVisemes(
      {
        jawOpen: 0.85,
        mouthFunnel: 0.1,
        mouthPucker: 0.05,
        mouthStretch: 0.1,
        mouthSmile: 0.2,
        mouthClose: 0.0,
        mouthShrugUpper: 0.0,
        mouthRollLower: 0.0,
      },
      0.8,
    )
    expect(formant.aa).toBeGreaterThan(0.6)

    const analyzer = new FormantVisemeAnalyzer(16000)
    const tone = new Float32Array(512)
    for (let i = 0; i < tone.length; i += 1) {
      tone[i] = Math.sin((2 * Math.PI * 520 * i) / 16000) * 0.35
    }
    const frame = analyzer.analyzeBuffer(tone, 100)
    expect(frame.speaking).toBe(true)
    expect(frame.waveform).toHaveLength(24)
  })
})

describe('4-tier VoiceSessionClient & pipelineSummary helpers', () => {
  it('evaluates readiness across all 4 tiers accurately', () => {
    const health: HealthStatus = {
      keys: {
        openai: { ready: true },
        gemini: { ready: false },
        deepseek: { ready: true },
      },
      ollama: { online: true },
      sherpa: { all_local_speech_ready: false },
    }
    const r = evaluateAllVoiceTiersReadiness(health)
    expect(r.cloud_realtime.readyForVoice).toBe(true)
    expect(r.gemini_live.readyForVoice).toBe(false)
    expect(r.hybrid_balanced.readyForText).toBe(true)
    expect(r.hybrid_balanced.readyForVoice).toBe(false)
    expect(r.local_offline.readyForText).toBe(true)
    expect(r.local_offline.readyForVoice).toBe(false)
  })

  it('resolves single-source-of-truth active pipeline summary', () => {
    const base = {
      interaction_mode: 'voice',
      voice_tier: 'gemini_live',
      openai_chat_model: 'gpt-6.2-sol',
      realtime_model: 'gpt-realtime',
      realtime_voice: 'marin',
      gemini_live_model: 'gemini-3.8-live',
      gemini_voice: 'Kore',
      gemini_chat_model: 'gemini-3.8-flash',
      hybrid_llm_model: 'deepseek-v4-pro',
      local_tts_engine: 'kokoro_v1_1',
      kokoro_speaker_id: 45,
      ollama: { chat_model: 'qwen3.5:9b', vlm_model: 'qwen3.5:9b' },
      vlm: { backend: 'gemini', openai_model: 'gpt-6.2-sol', deepseek_model: 'deepseek-v4-pro', gemini_model: 'gemini-3.8-flash' },
      robot: { policy_family: 'smolvla', policy_id: 'smolvla-sort-en3-96ep-v2' },
    } as unknown as AppRuntimeSettings
    const summary = resolveActivePipeline(base)
    expect(summary.tier).toBe('gemini_live')
    expect(summary.voiceLabel).toContain('gemini-3.8-live')
    expect(summary.vlaLabel).toContain('smolvla-sort-en3-96ep-v2')
  })

  it('detects ASR silence hallucinations, voice E-Stop fast-path, and inline expression tags', () => {
    expect(isAsrSilenceHallucination('Thank you for watching.')).toBe(true)
    expect(isAsrSilenceHallucination('开始分拣小麻花')).toBe(false)

    expect(isVoiceEstopIntent('快急停！')).toBe(true)
    expect(isVoiceEstopIntent('急停')).toBe(true)
    expect(isVoiceEstopIntent('emergency stop now')).toBe(true)
    expect(isVoiceEstopIntent('开始分拣小麻花')).toBe(false)

    const parsed = extractInlineExpressionTags('[emotion=celebrating][gesture=celebrate] 搞定啦！小麻花已入右盒！')
    expect(parsed.emotion).toBe('celebrating')
    expect(parsed.gesture).toBe('celebrate')
    expect(parsed.cleanText).toBe('搞定啦！小麻花已入右盒！')

    expect(inferFactoryExpressionFromText('看看左侧三屏监控画面').gesture).toBe('point_monitors')
    expect(inferFactoryExpressionFromText('已触发急停锁死').emotion).toBe('apologetic')
  })
})

describe('FacePresenceDebouncer & ProactiveHostEngine cues', () => {
  it('enforces 1.2s presence confirm and 4.0s absence hysteresis', () => {
    const d = new FacePresenceDebouncer(1200, 4000)
    expect(d.update(true, 0)).toBe(false)
    expect(d.update(true, 1000)).toBe(false)
    expect(d.update(true, 1250)).toBe(true)
    expect(d.update(false, 2000)).toBe(true)
    expect(d.update(false, 5900)).toBe(true)
    expect(d.update(false, 6100)).toBe(false)
  })

  it('builds domain-native Cyber Sorting Factory cues in ZH and EN', () => {
    const zhGreet = buildFactoryProactiveCue('greeting', 0, 'zh-CN')
    expect(zhGreet.text).toContain('监控屏')
    expect(zhGreet.gesture).toBe('wave')

    const enMilestone = buildFactoryProactiveCue('robot_milestone', 1, 'en-US')
    expect(enMilestone.emotion).toBe('celebrating')
    expect(enMilestone.gesture).toBe('celebrate')

    // 12+ shuffled non-repeating banter deck in both ZH and EN
    expect(IDLE_BANTER_ZH.length).toBeGreaterThanOrEqual(12)
    expect(IDLE_BANTER_EN.length).toBeGreaterThanOrEqual(12)
  })

  it('decouples VLM readiness and active pipeline display from voice tier', () => {
    const health: HealthStatus = {
      keys: { openai: { ready: true }, gemini: { ready: true }, deepseek: { ready: false } },
      ollama: { online: false },
      sherpa: { all_local_speech_ready: false },
    }
    const vlmR = evaluateAllVlmBackendsReadiness(health)
    expect(vlmR.openai.ready).toBe(true)
    expect(vlmR.gemini.ready).toBe(true)
    expect(vlmR.deepseek.ready).toBe(false)
    expect(vlmR.ollama.ready).toBe(false)

    const mixedSettings = {
      interaction_mode: 'voice',
      voice_tier: 'gemini_live',
      openai_chat_model: 'gpt-6.2-sol',
      realtime_model: 'gpt-realtime',
      realtime_voice: 'marin',
      gemini_live_model: 'gemini-3.8-live',
      gemini_voice: 'Kore',
      gemini_chat_model: 'gemini-3.8-flash',
      hybrid_llm_model: 'deepseek-v4-pro',
      local_tts_engine: 'kokoro_v1_1',
      kokoro_speaker_id: 57,
      ollama: { chat_model: 'qwen3:4b', vlm_model: 'qwen3-vl:8b' },
      vlm: {
        backend: 'openai',
        openai_model: 'gpt-6.2-astra',
        deepseek_model: 'deepseek-v4-pro',
        gemini_model: 'gemini-3.8-flash',
        detail: 'high',
        max_image_dim: 768,
      },
      robot: { policy_family: 'smolvla', policy_id: 'smolvla-sort-en3-96ep-v2' },
    } as unknown as AppRuntimeSettings
    const summary = resolveActivePipeline(mixedSettings, health)
    expect(summary.voiceLabel).toContain('gemini-3.8-live')
    expect(summary.vlmLabel).toContain('OPENAI · gpt-6.2-astra')
    expect(summary.topPillLabel).toContain('gpt-6.2-astra')
  })

  it('enforces tool_choice=none and preserves base instructions on WebRTC triggerProactiveCue', () => {
    const sent: Array<Record<string, unknown>> = []
    const fakeLipSync = {
      stopPlayback: () => {},
      stopAllPlayback: () => {},
      hasActiveScheduledPlayback: () => false,
      setMicLevel: () => {},
    }
    const client = new VoiceSessionClient(fakeLipSync as never)
    const internal = client as unknown as {
      state: string
      transport: string
      sessionInstructions: string
      dc: { readyState: string; send: (s: string) => void }
    }
    internal.state = 'connected'
    internal.transport = 'openai_webrtc'
    internal.sessionInstructions = 'BASE_FACTORY_INSTRUCTIONS'
    internal.dc = {
      readyState: 'open',
      send: (s: string) => sent.push(JSON.parse(s) as Record<string, unknown>),
    }

    const ok = client.triggerProactiveCue({
      trigger: 'robot_milestone',
      factualEventText: '[STATION_EVENT] pick_finished status=completed inventory=stale',
      prompt: '请用一句话汇报分拣完成。',
    })
    expect(ok).toBe(true)
    expect(sent).toHaveLength(2)
    expect(sent[0].type).toBe('conversation.item.create')
    expect(sent[1].type).toBe('response.create')
    const respCfg = sent[1].response as { tool_choice?: string; instructions?: string }
    expect(respCfg.tool_choice).toBe('none')
    expect(respCfg.instructions).toContain('BASE_FACTORY_INSTRUCTIONS')
    expect(respCfg.instructions).toContain('请用一句话汇报分拣完成')
  })
})
