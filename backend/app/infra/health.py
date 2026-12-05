"""Zero-cost system health diagnostics (keys, Ollama, sherpa-onnx, GPU VRAM guardrails)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import httpx

from .settings import (
    AppRuntimeSettings,
    KOKORO_ID_TO_NAME,
    active_ai_provider_and_model,
    effective_ollama_num_gpu,
)

DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def detect_sherpa_models(models_dir: Path | None = None) -> dict[str, Any]:
    root = models_dir or DEFAULT_MODELS_DIR
    vad_path = root / "silero_vad_v5.onnx"
    if not vad_path.is_file():
        vad_path = root / "silero_vad.onnx"

    sv_dirs = (
        sorted(d for d in root.glob("sherpa-onnx-sense-voice-*") if d.is_dir())
        if root.is_dir()
        else []
    )
    sv_dir = sv_dirs[-1] if sv_dirs else None
    sv_model = (sv_dir / "model.int8.onnx") if sv_dir else None
    sv_tokens = (sv_dir / "tokens.txt") if sv_dir else None
    sv_ready = bool(sv_model and sv_model.is_file() and sv_tokens and sv_tokens.is_file())

    kokoro_dir = root / "kokoro-multi-lang-v1_1"
    kokoro_ready = all(
        (kokoro_dir / name).is_file()
        for name in ("model.onnx", "voices.bin", "tokens.txt")
    )

    matcha_dir = root / "matcha-icefall-zh-en"
    matcha_ready = all(
        (matcha_dir / name).is_file()
        for name in ("model-steps-3.onnx", "vocos-16khz-univ.onnx", "tokens.txt", "lexicon.txt")
    )

    try:
        from .settings import REPO_ROOT
        rel_models_dir = root.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except Exception:
        rel_models_dir = root.name

    return {
        "models_dir": rel_models_dir,
        "silero_vad": {"ready": vad_path.is_file(), "file": vad_path.name},
        "sense_voice_int8": {
            "ready": sv_ready,
            "dir": sv_dir.name if sv_dir else None,
        },
        "kokoro_v1_1": {"ready": kokoro_ready, "dir": kokoro_dir.name},
        "matcha_zh_en": {"ready": matcha_ready, "dir": matcha_dir.name},
        "all_local_speech_ready": bool(
            vad_path.is_file() and sv_ready and (kokoro_ready or matcha_ready)
        ),
    }


def query_gpu_vram() -> dict[str, Any]:
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                used_mib = int(parts[1])
                total_mib = int(parts[2])
                free_mib = int(parts[3])
                return {
                    "available": True,
                    "gpu_name": parts[0],
                    "used_mib": used_mib,
                    "total_mib": total_mib,
                    "free_mib": free_mib,
                    "used_gb": round(used_mib / 1024.0, 2),
                    "total_gb": round(total_mib / 1024.0, 2),
                    "free_gb": round(free_mib / 1024.0, 2),
                }
    except Exception:
        pass
    return {
        "available": False,
        "gpu_name": None,
        "used_mib": None,
        "total_mib": None,
        "free_mib": None,
        "used_gb": None,
        "total_gb": None,
        "free_gb": None,
    }


async def query_ollama_status(
    base_url: str,
    *,
    client_factory: Any = httpx.AsyncClient,
) -> dict[str, Any]:
    try:
        try:
            cm = client_factory(timeout=1.5, trust_env=False)
        except TypeError:
            cm = client_factory(timeout=1.5)
        async with cm as client:
            tags_r = await client.get(f"{base_url.rstrip('/')}/api/tags")
            if tags_r.status_code != 200:
                return {"online": False, "base_url": base_url, "models": [], "loaded": []}
            models = [m.get("name", "") for m in tags_r.json().get("models", [])]
            ps_r = await client.get(f"{base_url.rstrip('/')}/api/ps")
            loaded = (
                [m.get("name", "") for m in ps_r.json().get("models", [])]
                if ps_r.status_code == 200
                else []
            )
            return {
                "online": True,
                "base_url": base_url,
                "models": models,
                "loaded": loaded,
            }
    except Exception:
        return {"online": False, "base_url": base_url, "models": [], "loaded": []}


def evaluate_vram_coexistence(
    settings: AppRuntimeSettings, gpu: dict[str, Any]
) -> dict[str, Any]:
    warnings: list[str] = []
    status = "safe"

    eff_num_gpu, num_gpu_clamped = effective_ollama_num_gpu(settings)
    raw_num_gpu = settings.ollama.num_gpu
    ollama_wants_gpu = (
        eff_num_gpu != 0
        if raw_num_gpu == "auto"
        else (isinstance(raw_num_gpu, int) and raw_num_gpu != 0)
    )

    voice_vram_gb = 0.0
    if settings.voice_tier == "local_offline" and eff_num_gpu != 0:
        voice_vram_gb = 3.2  # qwen3:4b Q4_K_M on GPU
    if settings.vlm.backend == "ollama" and eff_num_gpu != 0:
        vlm_name = (settings.ollama.vlm_model or "").lower()
        est_vlm = 4.2 if "4b" in vlm_name else (2.4 if "2b" in vlm_name else 6.0)
        voice_vram_gb = max(voice_vram_gb, est_vlm)

    nominal_vla_vram_gb = {"smolvla": 2.5, "pi05": 8.0, "groot": 8.5}[
        settings.robot.policy_family
    ]
    vla_vram_gb = nominal_vla_vram_gb

    if (
        settings.robot.policy_family in ("pi05", "groot")
        and ollama_wants_gpu
        and (settings.voice_tier == "local_offline" or settings.vlm.backend == "ollama")
    ):
        status = "conflict"
        clamp_note = (
            "（运行时 VRAM 护栏已自动强制降为 num_gpu=0 纯 CPU 执行。）"
            if num_gpu_clamped
            else ""
        )
        warnings.append(
            f"{settings.robot.policy_family.upper()} (~{nominal_vla_vram_gb:.1f} GB) 与 Ollama GPU 模式 "
            f"(num_gpu={settings.ollama.num_gpu}) 共存存在 OOM 风险；请将 Ollama 设为 num_gpu=0（纯 CPU）。{clamp_note}"
        )

    current_used_gb = gpu.get("used_gb") or 0.0
    projected_gb = round(current_used_gb + voice_vram_gb + vla_vram_gb, 2)
    if projected_gb > settings.vram_guardrail.budget_gb:
        status = "conflict" if status == "conflict" else "warning"
        warnings.append(
            f"预计显存占用 {projected_gb:.2f} GB 超过预算上限 {settings.vram_guardrail.budget_gb:.1f} GB。"
        )
    elif projected_gb > settings.vram_guardrail.warn_threshold_gb and status == "safe":
        status = "warning"
        warnings.append(
            f"预计显存占用 {projected_gb:.2f} GB 接近警戒线 {settings.vram_guardrail.warn_threshold_gb:.1f} GB。"
        )

    return {
        "status": status,
        "budget_gb": settings.vram_guardrail.budget_gb,
        "local_voice_vram_gb": voice_vram_gb,
        "estimated_vla_vram_gb": vla_vram_gb,
        "projected_total_gb": projected_gb,
        "effective_ollama_num_gpu": eff_num_gpu,
        "ollama_num_gpu_clamped": num_gpu_clamped,
        "warnings": warnings,
    }


def build_active_pipeline_summary(
    settings: AppRuntimeSettings,
    *,
    ollama_online: bool = False,
    keys: dict[str, Any] | None = None,
    active_realtime_route: str | None = None,
) -> dict[str, Any]:
    """Build backend-authoritative summary of EVERY active API, model, compute location, and billing state."""
    eff_num_gpu, _ = effective_ollama_num_gpu(settings)
    ollama_loc = "local_gpu" if eff_num_gpu != 0 else "local_cpu"
    ollama_loc_label = "本机 GPU" if eff_num_gpu != 0 else "本机 CPU"
    is_text_mode = settings.interaction_mode == "text"

    kokoro_name = KOKORO_ID_TO_NAME.get(
        settings.kokoro_speaker_id, f"sid_{settings.kokoro_speaker_id}"
    )
    local_tts_model = (
        "Matcha-Icefall zh-en"
        if settings.local_tts_engine == "matcha"
        else f"Kokoro v1.1 (#{settings.kokoro_speaker_id} {kokoro_name})"
    )

    route_label = (
        "SOCKS5 代理"
        if active_realtime_route == "socks5" or settings.proxy_mode == "socks5"
        else ("直连 direct" if active_realtime_route == "direct" or settings.proxy_mode == "direct" else "自动路由 (直连/SOCKS5)")
    )

    # Independent System-2 text/ReAct chat LLM (decoupled from voice_tier when ai_provider is set)
    ai_prov, ai_mod = active_ai_provider_and_model(settings)
    if ai_prov == "openai":
        is_oa_responses = ai_mod.strip().lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
        text_chat_llm = {
            "provider": "OpenAI Responses API" if is_oa_responses else "OpenAI Chat API",
            "model": ai_mod,
            "api_endpoint": (
                "https://api.openai.com/v1/responses"
                if is_oa_responses
                else "https://api.openai.com/v1/chat/completions"
            ),
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "SSE 流式按量",
        }
    elif ai_prov == "gemini":
        text_chat_llm = {
            "provider": "Gemini API (OpenAI 兼容)",
            "model": ai_mod,
            "api_endpoint": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "AI Studio 有免费档 / 极低按量",
        }
    elif ai_prov == "deepseek":
        text_chat_llm = {
            "provider": "DeepSeek API",
            "model": ai_mod,
            "api_endpoint": "https://api.deepseek.com/chat/completions",
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "国内直连 · SSE 流式按量",
        }
    else:
        text_chat_llm = {
            "provider": "Ollama (本机)",
            "model": ai_mod,
            "api_endpoint": settings.ollama.base_url,
            "location": ollama_loc,
            "location_label": ollama_loc_label,
            "billable": False,
            "cost_hint": "$0 免费" if ollama_online else "Ollama 离线",
        }

    text_disabled_channel = {
        "provider": "纯文字模式 · 已关闭",
        "model": "不调用语音/麦克风",
        "location": "local_cpu",
        "location_label": "已关闭",
        "billable": False,
        "cost_hint": "$0",
    }

    if is_text_mode:
        series_name_map = {
            "cloud_realtime": "OpenAI API Key 系列 · 纯文字模式",
            "gemini_live": "Gemini API Key 系列 · 纯文字模式",
            "hybrid_balanced": "DeepSeek API Key 系列 · 纯文字模式",
            "local_offline": "Ollama 本地系列 · 纯文字模式",
        }
        mode_label = series_name_map.get(settings.voice_tier, "纯文字模式")
        is_local_llm = settings.voice_tier == "local_offline"
        voice_asr = dict(text_disabled_channel)
        voice_llm = {
            **text_chat_llm,
            "transport": "本机 HTTP 流式" if is_local_llm else "SSE 实时流式",
            "route": "127.0.0.1 本机"
            if is_local_llm
            else ("直连 direct" if settings.voice_tier == "hybrid_balanced" else route_label),
        }
        voice_tts = dict(text_disabled_channel)
        proactive_tts = {
            "provider": "纯文字静音迎宾",
            "model": "仅文字气泡与 3D 表情手势（零 TTS）",
            "location": "local_cpu",
            "location_label": "已静音",
            "billable": False,
            "cost_hint": "$0 免费",
        }
        if is_local_llm:
            billing_notice = (
                f"当前为纯文字模式 · 100% 本机 Ollama ({settings.ollama.chat_model})，$0 API 费，无需下载本机语音模型。"
                if ollama_online
                else f"当前为纯文字模式（Ollama 本地系列），但本机 Ollama ({settings.ollama.base_url}) 当前离线。"
            )
        elif settings.voice_tier == "gemini_live":
            billing_notice = (
                f"当前为纯文字模式 · Gemini API ({settings.gemini_chat_model})，不开启麦克风与实时语音，AI Studio 提供免费档。"
            )
        elif settings.voice_tier == "hybrid_balanced":
            billing_notice = (
                f"当前为纯文字模式 · DeepSeek API ({settings.hybrid_llm_model})，国内直连且无需下载本机语音模型。"
            )
        else:
            billing_notice = (
                f"当前为纯文字模式 · OpenAI Chat API ({settings.openai_chat_model})，不开启麦克风与 Realtime 音频计费。"
            )
    elif settings.voice_tier == "cloud_realtime":
        mode_label = "OpenAI API Key 系列（实时语音）"
        is_local_llm = False
        transport_label = {
            "auto": "WebRTC 优先 / WS 自动降级",
            "webrtc": "WebRTC UDP 直连",
            "ws_relay": "后端 WS 中继",
        }.get(settings.realtime_transport, settings.realtime_transport)
        voice_asr = {
            "provider": "OpenAI Realtime API",
            "model": settings.realtime_transcribe_model,
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "按音频计费",
        }
        voice_llm = {
            "provider": "OpenAI Realtime API",
            "model": settings.realtime_model,
            "api_endpoint": "wss://api.openai.com/v1/realtime",
            "transport": transport_label,
            "route": route_label,
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "按量计费" if "mini" in settings.realtime_model else "旗舰高价按量",
        }
        voice_tts = {
            "provider": "OpenAI Realtime 原生音频",
            "model": f"{settings.realtime_model} ({settings.realtime_voice})",
            "voice_id": settings.realtime_voice,
            "voice_label": settings.realtime_voice,
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "含于 Realtime 音频输出",
        }
        proactive_tts = {
            "provider": "OpenAI Realtime 原生播报",
            "model": f"{settings.realtime_voice} (连麦原声)",
            "voice_label": settings.realtime_voice,
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "连麦走 OpenAI 原声，未连麦静音文字（0 本地模型依赖）",
        }
        billing_notice = (
            f"当前为 OpenAI 系列实时语音（{settings.realtime_model} · {settings.realtime_voice}，{transport_label}），"
            f"文字对话固定走 OpenAI {settings.openai_chat_model}。"
        )
    elif settings.voice_tier == "gemini_live":
        mode_label = "Gemini API Key 系列（Gemini 3.8 Live）"
        is_local_llm = False
        voice_asr = {
            "provider": "Gemini 3.8 Live API",
            "model": f"{settings.gemini_live_model} (16k PCM)",
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "AI Studio 有免费档 / $0.005/min",
        }
        voice_llm = {
            "provider": "Gemini 3.8 Live API",
            "model": settings.gemini_live_model,
            "api_endpoint": "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
            "transport": "后端 WS 中继 (自动续连)",
            "route": route_label,
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "Free Tier 免费 / Paid 极低按量",
        }
        voice_tts = {
            "provider": "Gemini 3.8 Live 原生音频",
            "model": f"{settings.gemini_live_model} ({settings.gemini_voice})",
            "voice_id": settings.gemini_voice,
            "voice_label": settings.gemini_voice,
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "含于 Live 音频输出 ($0.018/min)",
        }
        proactive_tts = {
            "provider": "Gemini 3.8 Live 原生播报",
            "model": f"{settings.gemini_voice} (连麦原声)",
            "voice_label": settings.gemini_voice,
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "连麦走 Gemini 原声，未连麦静音文字（0 本地模型依赖）",
        }
        billing_notice = (
            f"当前为 Gemini 系列实时语音（{settings.gemini_live_model} · {settings.gemini_voice}），"
            f"AI Studio 提供免费档，文字对话固定走 {settings.gemini_chat_model}。"
        )
    elif settings.voice_tier == "hybrid_balanced":
        mode_label = "DeepSeek API Key 系列（本机 CPU 语音 + DeepSeek 大脑）"
        is_local_llm = False
        voice_asr = {
            "provider": "sherpa-onnx (本机)",
            "model": "Silero VAD v5 + SenseVoice INT8",
            "location": "local_cpu",
            "location_label": "本机 CPU",
            "billable": False,
            "cost_hint": "$0 免费",
        }
        voice_llm = {
            "provider": "DeepSeek API",
            "model": settings.hybrid_llm_model,
            "api_endpoint": "https://api.deepseek.com/chat/completions",
            "transport": "SSE 实时流式",
            "route": "直连 direct",
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "仅文本 Token（国内直连）",
        }
        voice_tts = {
            "provider": "sherpa-onnx (本机)",
            "model": local_tts_model,
            "voice_id": str(settings.kokoro_speaker_id),
            "voice_label": kokoro_name if settings.local_tts_engine != "matcha" else "Matcha",
            "location": "local_cpu",
            "location_label": "本机 CPU",
            "billable": False,
            "cost_hint": "$0 免费",
        }
        proactive_tts = {
            "provider": "sherpa-onnx (本机)",
            "model": local_tts_model,
            "voice_label": kokoro_name if settings.local_tts_engine != "matcha" else "Matcha",
            "location": "local_cpu",
            "location_label": "本机 CPU",
            "billable": False,
            "cost_hint": "$0 免费（绝不消耗云端额度）",
        }
        billing_notice = (
            f"当前听觉与开口 100% 本机 CPU ($0)，仅对话大脑调用 DeepSeek ({settings.hybrid_llm_model}) 文本 Token。"
        )
    else:
        mode_label = "Ollama 本地系列（100% 本机离线）"
        is_local_llm = True
        voice_asr = {
            "provider": "sherpa-onnx (本机)",
            "model": "Silero VAD v5 + SenseVoice INT8",
            "location": "local_cpu",
            "location_label": "本机 CPU",
            "billable": False,
            "cost_hint": "$0 免费",
        }
        voice_llm = {
            "provider": "Ollama (本机)",
            "model": settings.ollama.chat_model,
            "api_endpoint": settings.ollama.base_url,
            "transport": "本机 HTTP 流式",
            "route": "127.0.0.1 本机",
            "location": ollama_loc,
            "location_label": ollama_loc_label,
            "billable": False,
            "cost_hint": "$0 免费" if ollama_online else "Ollama 当前离线",
        }
        voice_tts = {
            "provider": "sherpa-onnx (本机)",
            "model": local_tts_model,
            "voice_id": str(settings.kokoro_speaker_id),
            "voice_label": kokoro_name if settings.local_tts_engine != "matcha" else "Matcha",
            "location": "local_cpu",
            "location_label": "本机 CPU",
            "billable": False,
            "cost_hint": "$0 免费",
        }
        proactive_tts = {
            "provider": "sherpa-onnx (本机)",
            "model": local_tts_model,
            "voice_label": kokoro_name if settings.local_tts_engine != "matcha" else "Matcha",
            "location": "local_cpu",
            "location_label": "本机 CPU",
            "billable": False,
            "cost_hint": "$0 免费（绝不消耗云端额度）",
        }
        billing_notice = (
            f"当前 100% 本机推理（Ollama {settings.ollama.chat_model} + {local_tts_model}，$0 API 费）"
            if ollama_online
            else f"已选 Ollama 本地系列，但本机 Ollama ({settings.ollama.base_url}) 当前离线；请启动 Ollama 或切换其他系列。"
        )

    if settings.vlm.backend == "ollama":
        vision_vlm = {
            "backend": "ollama",
            "provider": "Ollama VLM (本机)",
            "model": settings.ollama.vlm_model,
            "detail": settings.vlm.detail,
            "max_image_dim": settings.vlm.max_image_dim,
            "reasoning_effort": "off",
            "location": ollama_loc,
            "location_label": ollama_loc_label,
            "billable": False,
            "cost_hint": "$0 免费" if ollama_online else "Ollama 离线",
        }
    elif settings.vlm.backend == "deepseek":
        vision_vlm = {
            "backend": "deepseek",
            "provider": "DeepSeek Vision API",
            "model": settings.vlm.deepseek_model,
            "detail": settings.vlm.detail,
            "max_image_dim": settings.vlm.max_image_dim,
            "reasoning_effort": "default",
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "国内直连 · 仅盘点时调用",
        }
    elif settings.vlm.backend == "gemini":
        vision_vlm = {
            "backend": "gemini",
            "provider": "Gemini Vision API",
            "model": settings.vlm.gemini_model,
            "detail": settings.vlm.detail,
            "max_image_dim": settings.vlm.max_image_dim,
            "reasoning_effort": "default",
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "仅盘点时调用",
        }
    else:
        vision_vlm = {
            "backend": "openai",
            "provider": "OpenAI Vision API",
            "model": settings.vlm.openai_model,
            "detail": settings.vlm.detail,
            "max_image_dim": settings.vlm.max_image_dim,
            "reasoning_effort": settings.vlm.reasoning_effort,
            "location": "cloud",
            "location_label": "云端 API",
            "billable": True,
            "cost_hint": "仅盘点时调用",
        }

    keys_ready = {
        k: bool(v.get("ready")) if isinstance(v, dict) else False
        for k, v in (keys or {}).items()
    }

    react_orchestrator_vlm = {
        **vision_vlm,
        "role": "system2_vlm_react_orchestrator",
        "role_label": "System-2 唯一 VLM ReAct 编排大脑（全模式统一）",
        "cost_hint": "任务规划 + 双摄盘点统一走此 VLM（严禁 Realtime 直控机械臂）",
    }
    if not is_text_mode and settings.voice_tier in ("cloud_realtime", "gemini_live"):
        voice_llm = {
            **voice_llm,
            "role": "voice_frontend_only",
            "role_label": "低延迟语音薄前端（听/说/闲聊 + 仅 3 个桥接工具，零机械臂直控权）",
        }
        billing_notice = (
            f"{billing_notice} 具身 ReAct 编排与双摄识物统一由 VLM（{vision_vlm['provider']} · {vision_vlm['model']}）承担，"
            f"语音模型仅作薄前端。"
        )

    return {
        "interaction_mode": settings.interaction_mode,
        "mode_id": settings.voice_tier,
        "mode_label": mode_label,
        "is_local_llm": is_local_llm,
        "ollama_online": ollama_online,
        "voice_asr": voice_asr,
        "voice_llm": voice_llm,
        "voice_tts": voice_tts,
        "text_chat_llm": react_orchestrator_vlm,
        "react_orchestrator_vlm": react_orchestrator_vlm,
        "proactive_tts": proactive_tts,
        "vision_vlm": vision_vlm,
        "keys_ready": keys_ready,
        "billing_notice": billing_notice,
    }


async def collect_health_status(
    settings: AppRuntimeSettings,
    *,
    models_dir: Path | None = None,
    client_factory: Any = httpx.AsyncClient,
) -> dict[str, Any]:
    from .secrets import check_all_keys_readiness

    keys = check_all_keys_readiness()
    sherpa = detect_sherpa_models(models_dir)
    gpu = query_gpu_vram()
    ollama = await query_ollama_status(settings.ollama.base_url, client_factory=client_factory)
    vram = evaluate_vram_coexistence(settings, gpu)
    pipeline = build_active_pipeline_summary(settings, ollama_online=bool(ollama.get("online")), keys=keys)
    return {
        "ok": True,
        "keys": keys,
        "sherpa": sherpa,
        "gpu": gpu,
        "ollama": ollama,
        "vram": vram,
        "active_pipeline": pipeline,
    }
