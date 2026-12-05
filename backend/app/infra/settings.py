"""Config-driven runtime settings (`config/config.yaml` SSOT), policy scanner, and voice catalogs for alice-sorting-factory v2.0.0."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

InteractionMode = Literal["voice", "text"]
VoiceTier = Literal["cloud_realtime", "gemini_live", "hybrid_balanced", "local_offline"]
RealtimeTransport = Literal["auto", "webrtc", "ws_relay"]
RealtimeModel = Literal["gpt-realtime", "gpt-realtime-mini"]
RealtimeVoice = Literal["sage", "shimmer", "marin", "ballad", "coral", "alloy", "verse", "cedar"]
GeminiLiveModel = Literal["gemini-3.8-live", "gemini-3.8-live-extended-thinking"]
GeminiVoice = Literal[
    "Kore", "Aoede", "Leda", "Zephyr", "Sulafat", "Vindemiatrix",
    "Despina", "Callirrhoe", "Puck", "Charon", "Fenrir", "Orus",
]
LanguageMode = Literal["zh-CN", "en-US", "auto"]
LanguageDriftPolicy = Literal["soft", "hard"]
VlaTaskProtocol = Literal["dual-snack-sorting-sort-v1", "dual-snack-sorting-v1"]
LocalTtsEngine = Literal["kokoro_v1_1", "kokoro", "matcha"]
TabletopSource = Literal["simulation", "camera"]
CloudLlmProvider = Literal["openai", "gemini", "deepseek"]
VlmBackendKind = Literal["openai", "deepseek", "gemini", "ollama"]
RobotBackendKind = Literal["lerobot-rollout"]
PolicyFamily = Literal["smolvla", "pi05", "groot"]
ProxyMode = Literal["auto", "direct", "socks5"]
ProactiveMode = Literal["off", "gentle", "lively"]
RenderQuality = Literal["cinema", "fast"]

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "config"
USER_CONFIG_PATH = CONFIG_DIR / "config.yaml"
EXAMPLE_CONFIG_PATH = CONFIG_DIR / "config.example.yaml"
DEFAULT_SETTINGS_PATH = REPO_ROOT / "temp" / "local" / "settings.local.json"
DEFAULT_MODELS_DIR = REPO_ROOT / "backend" / "models"
POLICIES_DIR = REPO_ROOT / "policies"
POLICIES_MANIFEST_PATH = POLICIES_DIR / "MANIFEST.json"
HARDWARE_DIR = REPO_ROOT / "hardware"
LOCAL_CAMERAS_PATH = HARDWARE_DIR / "cameras.local.json"
EXAMPLE_CAMERAS_PATH = HARDWARE_DIR / "cameras.example.json"
DEFAULT_VLA_PYTHON = REPO_ROOT / "vla-runtime" / ".venv" / "bin" / "python"

SUPPORTED_REALTIME_VOICES: tuple[RealtimeVoice, ...] = (
    "marin", "sage", "shimmer", "ballad", "coral", "alloy", "verse", "cedar",
)
SUPPORTED_GEMINI_VOICES: tuple[GeminiVoice, ...] = (
    "Kore", "Aoede", "Leda", "Zephyr", "Sulafat", "Vindemiatrix",
    "Despina", "Callirrhoe", "Puck", "Charon", "Fenrir", "Orus",
)
_GEMINI_VOICE_BY_LOWER: dict[str, GeminiVoice] = {v.lower(): v for v in SUPPORTED_GEMINI_VOICES}
SUPPORTED_OPENAI_TTS_VOICES: tuple[str, ...] = (
    "marin", "sage", "shimmer", "ballad", "coral", "alloy", "verse", "cedar",
    "ash", "echo", "fable", "nova", "onyx",
)

REALTIME_MODEL_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "gpt-realtime",
        "label": "GPT Realtime（旗舰表现力 · 默认推荐）",
        "label_en": "GPT Realtime (Flagship Default)",
        "description": "旗舰原生实时语音模型，中英指令服从度、语气呼吸感与录 Demo 表现力最高",
        "recommended": True,
    },
    {
        "id": "gpt-realtime-mini",
        "label": "GPT Realtime Mini（轻量省钱备用）",
        "label_en": "GPT Realtime Mini (Budget Fallback)",
        "description": "轻量低价实时语音模型，费用更省，复杂语言锁服从度弱于旗舰版",
        "recommended": False,
    },
)

GEMINI_LIVE_MODEL_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "gemini-3.8-live",
        "label": "Gemini 3.8 Live（低延迟 · 推荐）",
        "label_en": "Gemini 3.8 Live (Low Latency Default)",
        "description": "原生实时音频到音频模型，支持打断与异步工具调用",
        "recommended": True,
    },
    {
        "id": "gemini-3.8-live-extended-thinking",
        "label": "Gemini 3.8 Live Extended Thinking（高推理）",
        "label_en": "Gemini 3.8 Live Extended Thinking",
        "description": "带后台深度推理的实时语音模型",
        "recommended": False,
    },
)

REALTIME_VOICE_CATALOG: tuple[dict[str, Any], ...] = (
    {"id": "marin", "label": "Marin · 干脆利落（默认推荐）", "label_en": "Marin (Crisp Default)", "gender": "female", "recommended": True},
    {"id": "shimmer", "label": "Shimmer · 灵动清亮", "label_en": "Shimmer (Bright)", "gender": "female", "recommended": False},
    {"id": "coral", "label": "Coral · 温暖俏皮", "label_en": "Coral (Warm & Playful)", "gender": "female", "recommended": False},
    {"id": "sage", "label": "Sage · 温柔知性", "label_en": "Sage (Calm & Mature)", "gender": "female", "recommended": False},
    {"id": "ballad", "label": "Ballad · 故事感", "label_en": "Ballad (Expressive)", "gender": "female", "recommended": False},
    {"id": "alloy", "label": "Alloy · 中性平衡", "label_en": "Alloy (Neutral)", "gender": "neutral", "recommended": False},
    {"id": "verse", "label": "Verse · 磁性男声", "label_en": "Verse (Male)", "gender": "male", "recommended": False},
    {"id": "cedar", "label": "Cedar · 沉稳男声", "label_en": "Cedar (Deep Male)", "gender": "male", "recommended": False},
)

GEMINI_VOICE_CATALOG: tuple[dict[str, Any], ...] = (
    {"id": "Kore", "label": "Kore · 干脆利落（默认推荐）", "label_en": "Kore (Crisp Default)", "gender": "female", "recommended": True},
    {"id": "Aoede", "label": "Aoede · 轻快灵动", "label_en": "Aoede (Breezy)", "gender": "female", "recommended": False},
    {"id": "Zephyr", "label": "Zephyr · 清亮元气", "label_en": "Zephyr (Bright)", "gender": "female", "recommended": False},
    {"id": "Leda", "label": "Leda · 甜美青春", "label_en": "Leda (Youthful)", "gender": "female", "recommended": False},
    {"id": "Sulafat", "label": "Sulafat · 温暖柔和", "label_en": "Sulafat (Warm)", "gender": "female", "recommended": False},
    {"id": "Puck", "label": "Puck · 轻快男声", "label_en": "Puck (Male)", "gender": "male", "recommended": False},
)

OPENAI_TTS_VOICE_CATALOG: tuple[dict[str, Any], ...] = REALTIME_VOICE_CATALOG
KOKORO_MANDARIN_FEMALE_RANGE: dict[str, int] = {"min": 3, "max": 57}
KOKORO_ID_TO_NAME: dict[int, str] = {57: "zf_099", 56: "zf_094", 44: "zf_077", 41: "zf_074", 49: "zf_085", 12: "zf_018"}
KOKORO_V1_1_CURATED_VOICES: tuple[dict[str, Any], ...] = (
    {"speaker_id": 57, "id": "zf_099", "speaker_name": "zf_099", "label": "绯夜 · 干练松弛（推荐）", "recommended": True},
    {"speaker_id": 44, "id": "zf_077", "speaker_name": "zf_077", "label": "星澄 · 清透元气", "recommended": False},
    {"speaker_id": 41, "id": "zf_074", "speaker_name": "zf_074", "label": "清羽 · 轻快俏皮", "recommended": False},
    {"speaker_id": 12, "id": "zf_018", "speaker_name": "zf_018", "label": "夜璃 · 温柔知性", "recommended": False},
)
LOCAL_TTS_ENGINE_CATALOG: tuple[dict[str, Any], ...] = (
    {"id": "kokoro_v1_1", "label": "Kokoro v1.1 (24 kHz 多音色 · 推荐)", "sample_rate": 24000, "recommended": True},
    {"id": "matcha", "label": "Matcha zh-en (16 kHz 轻量备用)", "sample_rate": 16000, "recommended": False},
)


def load_local_hardware_overlay() -> dict[str, Any]:
    """Read legacy gitignored hardware/cameras.local.json if present (fallback to cameras.example.json)."""
    for candidate in (LOCAL_CAMERAS_PATH, EXAMPLE_CAMERAS_PATH):
        if candidate.is_file():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
    return {}


def _find_hf_hub_snapshot(repo_id: str, required_any: tuple[str, ...]) -> Path | None:
    """Offline check for a locally cached Hugging Face Hub snapshot (never performs network I/O)."""
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")).expanduser()
    cache_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not cache_dir.is_dir():
        return None
    for snap in sorted(cache_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not snap.is_dir():
            continue
        if any((snap / name).is_file() for name in required_any):
            return snap
    return None


def check_policy_base_dependency(family: str, base_vlm_path: str | None = None) -> dict[str, Any]:
    """Family-aware offline base-backbone / tokenizer / processor availability check."""
    fam = (family or "smolvla").strip().lower()
    raw_base = (base_vlm_path or "").strip()

    if fam == "pi05":
        local_candidates: list[Path] = [POLICIES_DIR / "base" / "paligemma-3b-pt-224"]
        if raw_base and raw_base != "google/paligemma-3b-pt-224":
            cand = Path(raw_base).expanduser()
            local_candidates.insert(0, cand if cand.is_absolute() else (REPO_ROOT / cand))
        tok_files = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
        for lc in local_candidates:
            if lc.is_dir() and any((lc / f).is_file() for f in tok_files):
                return {
                    "ok": True,
                    "label_zh": "PaliGemma-3B 离线分词器 (π₀.₅)",
                    "current_value": lc.relative_to(REPO_ROOT).as_posix() if lc.is_relative_to(REPO_ROOT) else lc.name,
                    "fix_hint_zh": "",
                    "resolved_path": str(lc.resolve()),
                }
        hf_snap = _find_hf_hub_snapshot("google/paligemma-3b-pt-224", tok_files)
        if hf_snap is not None:
            return {
                "ok": True,
                "label_zh": "PaliGemma-3B 离线分词器 (π₀.₅)",
                "current_value": "HF 缓存就绪 (google/paligemma-3b-pt-224)",
                "fix_hint_zh": "",
                "resolved_path": str(hf_snap),
            }
        return {
            "ok": False,
            "label_zh": "PaliGemma-3B 离线分词器 (π₀.₅)",
            "current_value": "未检测到 google/paligemma-3b-pt-224 分词器缓存",
            "fix_hint_zh": "请缓存 google/paligemma-3b-pt-224 分词器至 HF 缓存或 policies/base/paligemma-3b-pt-224/。",
            "resolved_path": None,
        }

    if fam == "groot":
        local_candidates = [POLICIES_DIR / "base" / "cosmos-reason2-2b-processor"]
        if raw_base and "cosmos" in raw_base.lower():
            cand = Path(raw_base).expanduser()
            local_candidates.insert(0, cand if cand.is_absolute() else (REPO_ROOT / cand))
        proc_files = ("preprocessor_config.json", "tokenizer_config.json", "processor_config.json", "config.json")
        for lc in local_candidates:
            if lc.is_dir() and any((lc / f).is_file() for f in proc_files):
                return {
                    "ok": True,
                    "label_zh": "Cosmos-Reason2-2B 离线处理器 (GR00T N1.7)",
                    "current_value": lc.relative_to(REPO_ROOT).as_posix() if lc.is_relative_to(REPO_ROOT) else lc.name,
                    "fix_hint_zh": "",
                    "resolved_path": str(lc.resolve()),
                }
        hf_snap = _find_hf_hub_snapshot("nvidia/Cosmos-Reason2-2B", proc_files)
        if hf_snap is not None:
            return {
                "ok": True,
                "label_zh": "Cosmos-Reason2-2B 离线处理器 (GR00T N1.7)",
                "current_value": "HF 缓存就绪 (nvidia/Cosmos-Reason2-2B)",
                "fix_hint_zh": "",
                "resolved_path": str(hf_snap),
            }
        return {
            "ok": False,
            "label_zh": "Cosmos-Reason2-2B 离线处理器 (GR00T N1.7)",
            "current_value": "未检测到 policies/base/cosmos-reason2-2b-processor 或 HF 缓存",
            "fix_hint_zh": "请下载 nvidia/Cosmos-Reason2-2B 处理器文件至 policies/base/cosmos-reason2-2b-processor/ 或 HF 缓存。",
            "resolved_path": None,
        }

    # Default: smolvla -> local SmolVLM2-500M backbone
    smol_target = resolve_repo_path(raw_base) if raw_base else (POLICIES_DIR / "base" / "smolvlm2-500m")
    if smol_target.is_dir():
        disp = smol_target.relative_to(REPO_ROOT).as_posix() if smol_target.is_relative_to(REPO_ROOT) else smol_target.name
        return {
            "ok": True,
            "label_zh": "SmolVLM2-500M 离线底座",
            "current_value": disp,
            "fix_hint_zh": "",
            "resolved_path": str(smol_target),
        }
    return {
        "ok": False,
        "label_zh": "SmolVLM2-500M 离线底座",
        "current_value": raw_base or "policies/base/smolvlm2-500m",
        "fix_hint_zh": "未找到 SmolVLM2-500M 离线底座目录，请核对 config/config.yaml 中的 robot.base_vlm_path。",
        "resolved_path": None,
    }


def list_manifest_policies() -> list[dict[str, Any]]:
    """Scan policies/MANIFEST.json and report local readiness of every isolated policy slot."""
    if not POLICIES_MANIFEST_PATH.is_file():
        return []
    raw = json.loads(POLICIES_MANIFEST_PATH.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for entry in raw.get("policies", []):
        subdir = POLICIES_DIR / entry["local_subdir"]
        weights_file = subdir / entry.get("weights_file", "model.safetensors")
        ready = weights_file.is_file()
        family = str(entry.get("family") or "smolvla").lower()
        deps = entry.get("offline_base_deps") or []
        first_dep = str(deps[0]) if deps else None
        base_chk = check_policy_base_dependency(family, first_dep)
        est_vram = float(entry.get("estimated_vram_gb", entry.get("vram_estimate_gb", 2.5)))
        results.append(
            {
                **entry,
                "estimated_vram_gb": est_vram,
                "vram_estimate_gb": est_vram,
                "local_dir": f"policies/{entry['local_subdir']}",
                "weights_present": ready,
                "weights_size_mib": round(weights_file.stat().st_size / (1024 * 1024), 1) if ready else 0.0,
                "base_deps_ready": bool(base_chk["ok"]),
                "base_deps_detail": str(base_chk["current_value"]),
            }
        )
    return results


def get_manifest_policy(policy_id: str) -> dict[str, Any] | None:
    target = (policy_id or "").strip()
    if not target:
        return None
    for entry in list_manifest_policies():
        if entry["id"] == target:
            return entry
    return None


class StartupConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    auto_enter_on_pass: bool = Field(default=False)


class OllamaNativeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(default="http://127.0.0.1:11434")
    chat_model: str = Field(default="qwen3-vl:4b-instruct")
    vlm_model: str = Field(default="qwen3-vl:4b-instruct")
    num_gpu: int | Literal["auto"] = Field(default="auto")
    num_ctx: int = Field(default=8192, ge=2048, le=262144)
    auto_clamp_num_ctx: bool = Field(default=True)
    disable_thinking: bool = Field(default=True)
    keep_alive: str | int = Field(default="30m")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @field_validator("num_gpu", mode="before")
    @classmethod
    def _validate_num_gpu(cls, value: Any) -> int | Literal["auto"]:
        if isinstance(value, str):
            clean = value.strip().lower()
            if clean == "auto":
                return "auto"
            value = int(clean)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("num_gpu must be 'auto' or an integer in [-1, 999]")
        if not (-1 <= value <= 999):
            raise ValueError("num_gpu must be between -1 and 999")
        return value


System2Profile = Literal["local_first_hybrid", "local_offline", "cloud_api_edge", "remote_lan_vlm"]
SafetySupervisionLevel = Literal["relaxed", "balanced", "strict", "paranoid"]

SAFETY_LEVEL_PRESETS: dict[SafetySupervisionLevel, dict[str, Any]] = {
    "relaxed": {
        "level": "relaxed",
        "label_zh": "宽松 · 演示",
        "label_en": "Relaxed (Demo)",
        "desc_zh": "人手哨兵仅告警不打断；碰撞检测仅在主关节严重过载/过流时触发，适合流畅展示连续分拣",
        "hand_action": "warn_only",
        "hand_blob_ratio_threshold": 0.095,
        "hand_oversized_single_frame_ratio": 0.140,
        "hand_confirm_frames": 4,
        "hand_min_cr_motion": 154.0,
        "collision_load_pct": 90.0,
        "collision_current_ma": 1500.0,
        "collision_tracking_err_deg": 999.0,
        "collision_tracking_min_load_pct": 60.0,
        "collision_check_wrist_tracking": False,
        "wrong_sku_confirm_frames": 2,
        "vlm_stop_anomalies": ("COLLISION_OR_JAM", "WRONG_SKU_GRASPED"),
    },
    "balanced": {
        "level": "balanced",
        "label_zh": "平衡 · 推荐",
        "label_en": "Balanced (Default)",
        "desc_zh": "排除暖光机械臂与静态棕色零食干扰；真手入侵安全回绿垫松爪，主关节真实卡阻才硬锁",
        "hand_action": "pause_hold",
        "hand_blob_ratio_threshold": 0.055,
        "hand_oversized_single_frame_ratio": 0.095,
        "hand_confirm_frames": 3,
        "hand_min_cr_motion": 150.0,
        "collision_load_pct": 85.0,
        "collision_current_ma": 1400.0,
        "collision_tracking_err_deg": 38.0,
        "collision_tracking_min_load_pct": 35.0,
        "collision_check_wrist_tracking": False,
        "wrong_sku_confirm_frames": 2,
        "vlm_stop_anomalies": (
            "COLLISION_OR_JAM",
            "WRONG_SKU_GRASPED",
            "WRONG_BIN_HEADING",
            "HAND_INTRUSION",
            "DROPPED_OBJECT",
            "STALL_NO_PROGRESS",
        ),
    },
    "strict": {
        "level": "strict",
        "label_zh": "严格 · 护栏",
        "label_en": "Strict Guard",
        "desc_zh": "2 帧快速响应人手入侵并暂停回垫；更低主关节过载与滞后门槛",
        "hand_action": "pause_hold",
        "hand_blob_ratio_threshold": 0.045,
        "hand_oversized_single_frame_ratio": 0.080,
        "hand_confirm_frames": 2,
        "hand_min_cr_motion": 148.0,
        "collision_load_pct": 78.0,
        "collision_current_ma": 1250.0,
        "collision_tracking_err_deg": 30.0,
        "collision_tracking_min_load_pct": 25.0,
        "collision_check_wrist_tracking": False,
        "wrong_sku_confirm_frames": 1,
        "vlm_stop_anomalies": (
            "COLLISION_OR_JAM",
            "WRONG_SKU_GRASPED",
            "WRONG_BIN_HEADING",
            "HAND_INTRUSION",
            "DROPPED_OBJECT",
            "STALL_NO_PROGRESS",
        ),
    },
    "paranoid": {
        "level": "paranoid",
        "label_zh": "最高警觉 · 急停级",
        "label_en": "Paranoid (E-Stop)",
        "desc_zh": "人手入侵或严重异常立即硬件急停锁位；全 5 关节严格跟踪误差监控",
        "hand_action": "estop",
        "hand_blob_ratio_threshold": 0.038,
        "hand_oversized_single_frame_ratio": 0.070,
        "hand_confirm_frames": 2,
        "hand_min_cr_motion": 145.0,
        "collision_load_pct": 72.0,
        "collision_current_ma": 1100.0,
        "collision_tracking_err_deg": 25.0,
        "collision_tracking_min_load_pct": 15.0,
        "collision_check_wrist_tracking": True,
        "wrong_sku_confirm_frames": 1,
        "vlm_stop_anomalies": (
            "COLLISION_OR_JAM",
            "WRONG_SKU_GRASPED",
            "WRONG_BIN_HEADING",
            "HAND_INTRUSION",
            "DROPPED_OBJECT",
            "STALL_NO_PROGRESS",
        ),
    },
}


def get_safety_level_preset(level: str | None) -> dict[str, Any]:
    key = str(level or "balanced").strip().lower()
    if key in SAFETY_LEVEL_PRESETS:
        return dict(SAFETY_LEVEL_PRESETS[key])  # type: ignore[index]
    return dict(SAFETY_LEVEL_PRESETS["balanced"])


class System2Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: System2Profile = Field(default="local_first_hybrid")
    local_runtime: Literal["ollama", "openai_compat_local"] = Field(default="ollama")
    fast_provider: Literal["ollama", "openai", "deepseek", "gemini"] = Field(default="ollama")
    fast_model: str = Field(default="qwen3-vl:4b-instruct")
    fast_reasoning_effort: Literal["none", "low", "medium", "high"] = Field(default="none")
    cloud_fast_provider: Literal["openai", "deepseek", "gemini"] = Field(default="openai")
    cloud_fast_model: str = Field(default="gpt-5.4-mini")
    cloud_fast_reasoning_effort: Literal["none", "low", "medium", "high"] = Field(default="none")
    slow_provider: Literal["openai", "deepseek", "gemini", "ollama"] = Field(default="openai")
    slow_model: str = Field(default="gpt-6.2-astra")
    slow_reasoning_effort: Literal["none", "low", "medium", "high", "xhigh"] = Field(default="low")
    lan_vlm_base_url: str = Field(default="")
    lan_vlm_model: str = Field(default="qwen3-vl:4b-instruct")
    multimodal_react_direct_vision: bool = Field(default=True)
    sentinel_hz: float = Field(default=5.0, ge=1.0, le=15.0)
    vlm_supervise_active_hz: float = Field(default=1.0, ge=0.2, le=2.0)
    vlm_supervise_watch_hz: float = Field(default=0.5, ge=0.0, le=2.0)
    safety_level: SafetySupervisionLevel = Field(default="balanced")
    human_intrusion_action: Literal["pause_hold", "estop", "warn_only"] = Field(default="pause_hold")
    memory_mode: Literal["stateless_logs", "rolling_compact", "full_with_auto_compact"] = Field(
        default="stateless_logs"
    )
    context_compact_soft_ratio: float = Field(default=0.75, ge=0.4, le=0.95)
    context_compact_hard_ratio: float = Field(default=0.88, ge=0.5, le=0.98)
    context_keep_recent_messages: int = Field(default=4, ge=2, le=24)


class VlmConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: VlmBackendKind = Field(default="openai")
    openai_model: str = Field(default="gpt-6.2-astra")
    deepseek_model: str = Field(default="deepseek-flash")
    gemini_model: str = Field(default="gemini-3.8-flash")
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh"] = Field(default="low")
    detail: Literal["low", "auto", "high"] = Field(default="high")
    timeout_s: float = Field(default=45.0, ge=3.0, le=300.0)
    max_image_dim: int = Field(default=768, ge=384, le=1280)


class CameraMappingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tabletop_source: TabletopSource = Field(default="camera")
    user: str | None = Field(default="browser")
    main: str | None = Field(default="/dev/video6")
    top: str | None = Field(default="/dev/video4")
    wrist: str | None = Field(default="/dev/video2")
    wrist_rotate_180: bool = Field(default=True)
    mjpeg_fps: int = Field(default=15, ge=5, le=30)


class RobotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: RobotBackendKind = Field(default="lerobot-rollout")
    task_protocol: VlaTaskProtocol = Field(default="dual-snack-sorting-sort-v1")
    policy_id: str = Field(default="smolvla-sort-en3-96ep-v2")
    policy_family: PolicyFamily = Field(default="smolvla")
    checkpoint_path: str = Field(default="policies/smolvla/2026-11-30-smolvla-sort-en3-96ep-v2")
    base_vlm_path: str = Field(default="policies/base/smolvlm2-500m")
    vla_python_executable: str = Field(default="vla-runtime/.venv/bin/python")
    device: Literal["cuda", "cpu"] = Field(default="cuda")
    fps: int = Field(default=30, ge=5, le=60)
    follower_port: str = Field(default="")
    follower_id: str = Field(default="so101-follower")
    calibration_dir: str = Field(default="hardware/calibration/follower")
    profile_path: str = Field(default="hardware/profiles/so101-sort-en3.json")
    rollout_duration_s: float = Field(default=20.0, ge=3.0, le=60.0)
    stop_on_rest: bool = Field(default=True)
    n_action_steps: int = Field(default=30, ge=1, le=50)


class VramGuardrailConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    budget_gb: float = Field(default=12.0, ge=2.0, le=48.0)
    warn_threshold_gb: float = Field(default=10.5, ge=1.0, le=48.0)
    enforce_ollama_cpu_with_pi05: bool = Field(default=True)


class RecordingConfig(BaseModel):
    """Settings-controlled camera video recording + video-only rolling cap (structured logs are ALWAYS ON)."""

    model_config = ConfigDict(extra="forbid")

    video_enabled: bool = Field(default=True)
    render_composite: bool = Field(default=True)
    video_fps: int = Field(default=10, ge=2, le=30)
    video_max_runs: int = Field(default=20, ge=1, le=500)
    video_max_total_gb: float = Field(default=10.0, ge=0.5, le=500.0)
    record_audio: bool = Field(default=True)


class AppRuntimeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    startup: StartupConfig = Field(default_factory=StartupConfig)
    interaction_mode: InteractionMode = Field(default="voice")
    voice_tier: VoiceTier = Field(default="cloud_realtime")
    ai_provider: VlmBackendKind | None = Field(default=None)
    realtime_transport: RealtimeTransport = Field(default="auto")
    realtime_model: RealtimeModel = Field(default="gpt-realtime")
    realtime_voice: RealtimeVoice = Field(default="marin")
    realtime_transcribe_model: str = Field(default="gpt-4o-transcribe")
    openai_chat_model: str = Field(default="gpt-6.2-sol")
    openai_reasoning_effort: Literal["none", "low", "medium", "high", "xhigh"] = Field(default="low")
    gemini_live_model: GeminiLiveModel = Field(default="gemini-3.8-live")
    gemini_voice: GeminiVoice = Field(default="Kore")
    gemini_chat_model: str = Field(default="gemini-3.8-flash")
    gemini_tts_model: str = Field(default="gemini-3.8-flash-tts")
    hybrid_llm_provider: CloudLlmProvider = Field(default="deepseek")
    hybrid_llm_model: str = Field(default="deepseek-v4-pro")
    hybrid_tts_mode: Literal["local", "openai"] = Field(default="local")
    openai_tts_model: str = Field(default="gpt-4o-mini-tts")
    openai_tts_voice: str = Field(default="marin")
    local_tts_engine: LocalTtsEngine = Field(default="kokoro_v1_1")
    kokoro_speaker_id: int = Field(default=57, ge=0, le=102)
    tts_speed: float = Field(default=0.98, ge=0.80, le=1.20)
    tts_pitch_semitones: float = Field(default=0.0, ge=-3.0, le=3.0)
    kokoro_blend_speaker_id: int | None = Field(default=None, ge=3, le=57)
    kokoro_blend_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    speak_on_text: bool = Field(default=False)
    proactive_mode: ProactiveMode = Field(default="gentle")
    render_quality: RenderQuality = Field(default="cinema")
    realtime_session_warn_usd: float = Field(default=1.00, ge=0.0, le=500.0)
    realtime_session_max_usd: float = Field(default=2.50, ge=0.0, le=500.0)
    language: LanguageMode = Field(default="zh-CN")
    language_drift_policy: LanguageDriftPolicy = Field(default="soft")
    full_duplex: bool = Field(default=True)
    proxy_mode: ProxyMode = Field(default="auto")
    socks5_proxy_url: str = Field(default="socks5://127.0.0.1:1081")
    ollama: OllamaNativeConfig = Field(default_factory=OllamaNativeConfig)
    vlm: VlmConfig = Field(default_factory=VlmConfig)
    system2: System2Config = Field(default_factory=System2Config)
    cameras: CameraMappingConfig = Field(default_factory=CameraMappingConfig)
    robot: RobotConfig = Field(default_factory=RobotConfig)
    vram_guardrail: VramGuardrailConfig = Field(default_factory=VramGuardrailConfig)
    recording: RecordingConfig = Field(default_factory=RecordingConfig)

    @field_validator("realtime_voice", mode="before")
    @classmethod
    def _norm_rt_voice(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("gemini_voice", mode="before")
    @classmethod
    def _norm_gem_voice(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _GEMINI_VOICE_BY_LOWER.get(value.strip().lower(), value.strip())
        return value


def active_ai_provider_and_model(settings: AppRuntimeSettings) -> tuple[VlmBackendKind, str]:
    """Return the (provider, model) selected for System-2 text chat / ReAct planning.

    Respects explicit `settings.ai_provider` independently from `settings.voice_tier` so Voice Front-End
    and System-2 model selection stay completely orthogonal; falls back to legacy `voice_tier` mapping
    only when `ai_provider` is unset (`None`).
    """
    explicit = settings.ai_provider
    if explicit == "openai":
        return "openai", settings.openai_chat_model
    if explicit == "deepseek":
        return "deepseek", settings.hybrid_llm_model
    if explicit == "gemini":
        return "gemini", settings.gemini_chat_model
    if explicit == "ollama":
        return "ollama", settings.ollama.chat_model

    if settings.voice_tier == "cloud_realtime":
        return "openai", settings.openai_chat_model
    if settings.voice_tier == "hybrid_balanced":
        if settings.hybrid_llm_provider == "gemini":
            return "gemini", settings.gemini_chat_model
        if settings.hybrid_llm_provider == "openai":
            return "openai", settings.openai_chat_model
        return "deepseek", settings.hybrid_llm_model
    if settings.voice_tier == "gemini_live":
        return "gemini", settings.gemini_chat_model
    return "ollama", settings.ollama.chat_model


def active_vlm_provider_and_model(settings: AppRuntimeSettings) -> tuple[VlmBackendKind, str]:
    """Return the independent (provider, model) selected for TOP+WRIST dual-camera VLM inspection."""
    backend = settings.vlm.backend
    if backend == "openai":
        return "openai", settings.vlm.openai_model
    if backend == "deepseek":
        return "deepseek", settings.vlm.deepseek_model
    if backend == "gemini":
        return "gemini", settings.vlm.gemini_model
    return "ollama", settings.ollama.vlm_model


def active_voice_provider_and_model(settings: AppRuntimeSettings) -> tuple[str, str]:
    """Return the active (provider, model) selected for realtime voice interaction."""
    if settings.interaction_mode == "text":
        chat_prov, chat_mod = active_ai_provider_and_model(settings)
        return chat_prov, f"{chat_mod} (text-only)"
    if settings.voice_tier == "cloud_realtime":
        return "openai", settings.realtime_model
    if settings.voice_tier == "gemini_live":
        return "gemini", settings.gemini_live_model
    if settings.voice_tier == "hybrid_balanced":
        return "deepseek", f"{settings.hybrid_llm_model} + {settings.local_tts_engine}"
    return "ollama", f"{settings.ollama.chat_model} + {settings.local_tts_engine}"


def effective_ollama_num_gpu(settings: AppRuntimeSettings) -> tuple[int, bool]:
    raw = settings.ollama.num_gpu
    requested = -1 if raw == "auto" else int(raw)
    wants_gpu = requested != 0
    if (
        wants_gpu
        and settings.vram_guardrail.enforce_ollama_cpu_with_pi05
        and settings.robot.policy_family in ("pi05", "groot")
    ):
        return 0, True
    return requested, False


_GPU_TOTAL_VRAM_CACHE_LOCK = threading.Lock()
_GPU_TOTAL_VRAM_CACHE: tuple[float, float | None] | None = None


def _probe_cached_gpu_total_vram_gb() -> tuple[float | None, float | None]:
    """Cached 30 s nvidia-smi probe for total GPU VRAM (0 ms overhead on steady-state calls)."""
    global _GPU_TOTAL_VRAM_CACHE
    now = time.monotonic()
    with _GPU_TOTAL_VRAM_CACHE_LOCK:
        if _GPU_TOTAL_VRAM_CACHE is not None and (now - _GPU_TOTAL_VRAM_CACHE[0]) <= 30.0:
            return None, _GPU_TOTAL_VRAM_CACHE[1]
    total_gb: float | None = None
    try:
        import subprocess

        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=1.5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            total_gb = round(float(out.splitlines()[0].strip()) / 1024.0, 2)
    except Exception:
        total_gb = None
    with _GPU_TOTAL_VRAM_CACHE_LOCK:
        _GPU_TOTAL_VRAM_CACHE = (now, total_gb)
    return None, total_gb


def effective_ollama_num_ctx(
    settings: AppRuntimeSettings,
    *,
    model: str | None = None,
    vram_probe: Any | None = None,
    is_remote_lan: bool = False,
) -> tuple[int, bool, str]:
    """Compute policy-aware VRAM-safe Ollama `num_ctx`, allowing up to 262,144 (256K) on large GPUs/LAN.

    Co-resident math (FP16 KV cache):
    - Qwen3-VL-4B (36 layers, 8 KV heads, 128 dim): 144 KiB/token (~1.125 GiB at 8K, 2.25 GiB at 16K, 36.0 GiB at 256K).
    - Both ReAct planning (`openai_compat`) and dual-cam vision (`vlm_inspector`) call this helper so Ollama
      NEVER reloads/reallocates KV cache between steps.
    """
    requested = max(2048, min(262144, int(settings.ollama.num_ctx)))
    base_url_low = str(getattr(settings.ollama, "base_url", "") or "").strip().lower()
    is_loopback = (
        not base_url_low
        or "127.0.0.1" in base_url_low
        or "localhost" in base_url_low
        or "[::1]" in base_url_low
    )
    if is_remote_lan or not is_loopback or settings.system2.profile == "remote_lan_vlm":
        return requested, False, ""
    if not getattr(settings.ollama, "auto_clamp_num_ctx", True):
        return requested, False, ""
    eff_num_gpu, _ = effective_ollama_num_gpu(settings)
    if eff_num_gpu == 0:
        return requested, False, ""

    probe_fn = vram_probe or _probe_cached_gpu_total_vram_gb
    try:
        _free_gb, total_gb = probe_fn()
    except Exception:
        total_gb = None
    if total_gb is None or total_gb <= 0:
        return requested, False, ""

    low_model = (model or settings.ollama.chat_model or "").strip().lower()
    if "2b" in low_model:
        weights_gb, kv_kib_per_tok = 2.6, 96.0
    elif "8b" in low_model or "7b" in low_model:
        weights_gb, kv_kib_per_tok = 6.8, 192.0
    else:
        weights_gb, kv_kib_per_tok = 3.8, 144.0

    policy_family = str(getattr(settings.robot, "policy_family", "smolvla") or "smolvla").lower()
    vla_gb = {"smolvla": 2.5, "pi05": 8.0, "groot": 8.5}.get(policy_family, 2.5)
    margin_gb = 2.5 if policy_family in ("pi05", "groot") else 1.8
    avail_kv_gb = max(0.56, float(total_gb) - vla_gb - weights_gb - margin_gb)
    max_tokens_fit = int((avail_kv_gb * 1024.0 * 1024.0) / kv_kib_per_tok)

    safe_ctx = 4096
    for bucket in (262144, 131072, 65536, 32768, 16384, 8192, 4096):
        if max_tokens_fit >= bucket:
            safe_ctx = bucket
            break

    if requested <= safe_ctx:
        return requested, False, ""
    reason = f"vram_guard:{total_gb:.1f}GB+{policy_family}_clamped_{requested}->{safe_ctx}"
    return safe_ctx, True, reason


def resolve_repo_path(raw: str) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def resolve_executable_path(raw: str) -> Path:
    """Resolve a repo-relative executable path WITHOUT dereferencing its final symlink (PEP 405 venv safe)."""
    p = Path(raw).expanduser()
    joined = p if p.is_absolute() else (REPO_ROOT / p)
    return Path(os.path.normpath(str(joined)))


def _yaml_quote(val: str) -> str:
    escaped = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def render_commented_config_yaml(settings: AppRuntimeSettings) -> str:
    """Render `config/config.yaml` with complete self-explanatory comments."""
    provider, model = active_ai_provider_and_model(settings)
    vlm_provider, vlm_model = active_vlm_provider_and_model(settings)
    top_cam = settings.cameras.top or ""
    wrist_cam = settings.cameras.wrist or ""
    main_cam = settings.cameras.main or ""
    return (
        "# ==============================================================================\n"
        "# Alice Sorting Factory — 唯一运行参数配置文件 (config/config.yaml)\n"
        "#\n"
        "# 使用说明：\n"
        "#   1. 所有硬件端口、相机路径、策略权重、语音/对话模型与独立 VLM 视觉模型均在此配置。\n"
        "#   2. 启动门禁会自动校验本文件：全部连通显示 PASS 即可进入；若有异常显示\n"
        "#      SHALL NOT PASS 并列出未通过项，修改保存后点击网页「重新检查」立即生效。\n"
        "#   3. API Key 单独隔离管理（严禁写入本文件）：\n"
        "#      - 方式 A：在项目根 .api.key/ 下放入 openai.key / deepseek.key / gemini.key\n"
        "#      - 方式 B：点击网页「录入 API Key」，将直接注入系统环境变量并落盘至 .api.key/\n"
        "# ==============================================================================\n\n"
        "startup:\n"
        "  # 检查全部 PASS 后是否无需人工点击、自动上电接管串口并加载当前 VLA 策略进入主控台\n"
        f"  auto_enter_on_pass: {'true' if settings.startup.auto_enter_on_pass else 'false'}\n\n"
        "ai:\n"
        "  # System 2 文字对话与 ReAct 规划大脑（与下方 voice.voice_tier 语音前厅完全独立，可自由混搭）\n"
        "  # 可选值: openai | deepseek | gemini | ollama\n"
        f"  provider: {_yaml_quote(provider)}\n"
        "  # 常用模型: alice-sys2-qwen3vl-4b-instruct:v1 | qwen3-vl:4b-instruct | gpt-5.4-mini | gpt-5.4 | deepseek-flash | gemini-3.8-flash\n"
        f"  model: {_yaml_quote(model)}\n"
        "  # OpenAI 推理思考深度: gpt-6.2 最低为 low；gpt-5.4 / gpt-5.4-mini 推荐 none\n"
        f"  reasoning_effort: {_yaml_quote(settings.openai_reasoning_effort)}\n"
        f"  vlm_timeout_s: {float(settings.vlm.timeout_s)}\n"
        f"  ollama_base_url: {_yaml_quote(settings.ollama.base_url)}\n\n"
        "ollama:\n"
        "  # 本机 Ollama 原生多模态 VLM 运行参数（v2.0.0：推荐 -instruct 非思考标签 + num_gpu: auto）\n"
        f"  base_url: {_yaml_quote(settings.ollama.base_url)}\n"
        f"  chat_model: {_yaml_quote(settings.ollama.chat_model)}\n"
        f"  vlm_model: {_yaml_quote(settings.ollama.vlm_model)}\n"
        f"  num_gpu: {_yaml_quote('auto') if settings.ollama.num_gpu == 'auto' else int(settings.ollama.num_gpu)}  # auto (SmolVLA同卡安全) | 0 (纯CPU) | 99\n"
        f"  num_ctx: {int(settings.ollama.num_ctx)}  # 2048-262144（16GB同卡推荐 8192 兼顾 π₀.₅/GR00T；大显存/LAN 可设 65536-262144）\n"
        f"  auto_clamp_num_ctx: {'true' if settings.ollama.auto_clamp_num_ctx else 'false'}\n"
        f"  disable_thinking: {'true' if settings.ollama.disable_thinking else 'false'}\n"
        f"  keep_alive: {_yaml_quote(str(settings.ollama.keep_alive)) if isinstance(settings.ollama.keep_alive, str) else int(settings.ollama.keep_alive)}\n"
        f"  temperature: {float(settings.ollama.temperature)}\n\n"
        "system2:\n"
        "  # v2.0.1 四档部署画像路由、无跨轮记忆（按需查日志）与异步视觉监督参数\n"
        f"  profile: {_yaml_quote(settings.system2.profile)}\n"
        f"  local_runtime: {_yaml_quote(settings.system2.local_runtime)}\n"
        f"  fast_provider: {_yaml_quote(settings.system2.fast_provider)}\n"
        f"  fast_model: {_yaml_quote(settings.system2.fast_model)}\n"
        f"  fast_reasoning_effort: {_yaml_quote(settings.system2.fast_reasoning_effort)}\n"
        f"  cloud_fast_provider: {_yaml_quote(settings.system2.cloud_fast_provider)}\n"
        f"  cloud_fast_model: {_yaml_quote(settings.system2.cloud_fast_model)}\n"
        f"  cloud_fast_reasoning_effort: {_yaml_quote(settings.system2.cloud_fast_reasoning_effort)}\n"
        f"  slow_provider: {_yaml_quote(settings.system2.slow_provider)}\n"
        f"  slow_model: {_yaml_quote(settings.system2.slow_model)}\n"
        f"  slow_reasoning_effort: {_yaml_quote(settings.system2.slow_reasoning_effort)}\n"
        f"  lan_vlm_base_url: {_yaml_quote(settings.system2.lan_vlm_base_url)}\n"
        f"  lan_vlm_model: {_yaml_quote(settings.system2.lan_vlm_model)}\n"
        f"  multimodal_react_direct_vision: {'true' if settings.system2.multimodal_react_direct_vision else 'false'}\n"
        f"  sentinel_hz: {float(settings.system2.sentinel_hz)}\n"
        f"  vlm_supervise_active_hz: {float(settings.system2.vlm_supervise_active_hz)}\n"
        f"  vlm_supervise_watch_hz: {float(settings.system2.vlm_supervise_watch_hz)}\n"
        f"  safety_level: {_yaml_quote(settings.system2.safety_level)}  # relaxed | balanced | strict | paranoid\n"
        f"  human_intrusion_action: {_yaml_quote(settings.system2.human_intrusion_action)}\n"
        f"  memory_mode: {_yaml_quote(settings.system2.memory_mode)}  # stateless_logs | rolling_compact | full_with_auto_compact\n"
        f"  context_compact_soft_ratio: {float(settings.system2.context_compact_soft_ratio)}\n"
        f"  context_compact_hard_ratio: {float(settings.system2.context_compact_hard_ratio)}\n"
        f"  context_keep_recent_messages: {int(settings.system2.context_keep_recent_messages)}\n\n"
        "vlm:\n"
        "  # TOP+WRIST 双摄视觉理解模型（完全独立于语音前厅，可自由混搭）\n"
        "  # 可选值: openai | gemini | deepseek | ollama\n"
        f"  provider: {_yaml_quote(vlm_provider)}\n"
        "  # 常用 VLM: alice-sys2-qwen3vl-4b-instruct:v1 | qwen3-vl:4b-instruct | gpt-5.4-mini | deepseek-flash | gemini-3.8-flash\n"
        f"  model: {_yaml_quote(vlm_model)}\n"
        f"  reasoning_effort: {_yaml_quote(settings.vlm.reasoning_effort)}  # none | low | medium | high\n"
        f"  max_image_dim: {int(settings.vlm.max_image_dim)}  # 384-1280 (微调 4B 推荐 448)\n"
        f"  detail: {_yaml_quote(settings.vlm.detail)}  # low | auto | high\n"
        f"  timeout_s: {float(settings.vlm.timeout_s)}\n\n"
        "voice:\n"
        "  # 3D 交互与实时语音链路配置（独立于上方 vlm 段）\n"
        f"  interaction_mode: {_yaml_quote(settings.interaction_mode)}  # voice | text\n"
        f"  voice_tier: {_yaml_quote(settings.voice_tier)}  # cloud_realtime | gemini_live | hybrid_balanced | local_offline\n"
        f"  realtime_model: {_yaml_quote(settings.realtime_model)}\n"
        f"  realtime_voice: {_yaml_quote(settings.realtime_voice)}\n"
        f"  realtime_transport: {_yaml_quote(settings.realtime_transport)}  # auto | webrtc | ws_relay\n"
        f"  realtime_transcribe_model: {_yaml_quote(settings.realtime_transcribe_model)}\n"
        f"  gemini_live_model: {_yaml_quote(settings.gemini_live_model)}\n"
        f"  gemini_voice: {_yaml_quote(settings.gemini_voice)}\n"
        f"  local_tts_engine: {_yaml_quote(settings.local_tts_engine)}  # kokoro_v1_1 | matcha\n"
        f"  kokoro_speaker_id: {int(settings.kokoro_speaker_id)}\n"
        f"  tts_speed: {float(settings.tts_speed)}\n"
        f"  tts_pitch_semitones: {float(settings.tts_pitch_semitones)}\n"
        f"  full_duplex: {'true' if settings.full_duplex else 'false'}\n"
        f"  speak_on_text: {'true' if settings.speak_on_text else 'false'}\n"
        f"  proactive_mode: {_yaml_quote(settings.proactive_mode)}  # off | gentle | lively\n"
        f"  language: {_yaml_quote(settings.language)}  # zh-CN | en-US | auto\n"
        f"  language_drift_policy: {_yaml_quote(settings.language_drift_policy)}  # soft | hard\n"
        f"  realtime_session_warn_usd: {float(settings.realtime_session_warn_usd)}\n"
        f"  realtime_session_max_usd: {float(settings.realtime_session_max_usd)}\n\n"
        "robot:\n"
        "  # SO-101 从臂串口路径（推荐 /dev/serial/by-id/* 固定物理路径；命令: ls -l /dev/serial/by-id/）\n"
        f"  follower_port: {_yaml_quote(settings.robot.follower_port)}\n"
        f"  follower_id: {_yaml_quote(settings.robot.follower_id)}\n"
        f"  calibration_dir: {_yaml_quote(settings.robot.calibration_dir)}\n"
        f"  profile_path: {_yaml_quote(settings.robot.profile_path)}\n"
        f"  vla_python_executable: {_yaml_quote(settings.robot.vla_python_executable)}\n"
        f"  policy_id: {_yaml_quote(settings.robot.policy_id)}\n"
        f"  policy_family: {_yaml_quote(settings.robot.policy_family)}\n"
        f"  checkpoint_path: {_yaml_quote(settings.robot.checkpoint_path)}\n"
        f"  base_vlm_path: {_yaml_quote(settings.robot.base_vlm_path)}\n"
        f"  device: {_yaml_quote(settings.robot.device)}\n"
        f"  fps: {int(settings.robot.fps)}\n"
        f"  n_action_steps: {int(settings.robot.n_action_steps)}\n"
        f"  max_duration_s: {float(settings.robot.rollout_duration_s)}\n"
        f"  stop_on_rest: {'true' if settings.robot.stop_on_rest else 'false'}\n\n"
        "cameras:\n"
        "  # 三路实拍相机路径（命令: ls -l /dev/v4l/by-path/ 或 v4l2-ctl --list-devices）\n"
        f"  top: {_yaml_quote(top_cam)}\n"
        f"  wrist: {_yaml_quote(wrist_cam)}\n"
        f"  wrist_rotate_180: {'true' if settings.cameras.wrist_rotate_180 else 'false'}\n"
        f"  main: {_yaml_quote(main_cam)}\n"
        f"  mjpeg_fps: {int(settings.cameras.mjpeg_fps)}\n\n"
        "network:\n"
        f"  proxy_mode: {_yaml_quote(settings.proxy_mode)}\n"
        f"  socks5_proxy_url: {_yaml_quote(settings.socks5_proxy_url)}\n\n"
        "recording:\n"
        "  # 每次 Run 的结构化日志（timeline/ReAct/VLM原图/机械臂/语音）始终自动完整留档；此处控制三摄视频录像与滚动上限\n"
        f"  video_enabled: {'true' if settings.recording.video_enabled else 'false'}\n"
        f"  render_composite: {'true' if settings.recording.render_composite else 'false'}\n"
        f"  video_fps: {int(settings.recording.video_fps)}  # 2-30 (推荐 10)\n"
        f"  video_max_runs: {int(settings.recording.video_max_runs)}  # 超限时仅滚删最旧 MP4，完整日志永久保留\n"
        f"  video_max_total_gb: {float(settings.recording.video_max_total_gb)}\n"
        f"  record_audio: {'true' if settings.recording.record_audio else 'false'}\n"
    )


_ALLOWED_TOP_SECTIONS = {"startup", "ai", "vlm", "system2", "ollama", "voice", "robot", "cameras", "network", "recording"}
_ALLOWED_SECTION_KEYS: dict[str, set[str]] = {
    "startup": {"auto_enter_on_pass"},
    "ai": {"provider", "model", "reasoning_effort", "vlm_timeout_s", "ollama_base_url"},
    "vlm": {"provider", "model", "reasoning_effort", "max_image_dim", "detail", "timeout_s"},
    "system2": {
        "profile",
        "local_runtime",
        "fast_provider",
        "fast_model",
        "fast_reasoning_effort",
        "cloud_fast_provider",
        "cloud_fast_model",
        "cloud_fast_reasoning_effort",
        "slow_provider",
        "slow_model",
        "slow_reasoning_effort",
        "lan_vlm_base_url",
        "lan_vlm_model",
        "multimodal_react_direct_vision",
        "sentinel_hz",
        "vlm_supervise_active_hz",
        "vlm_supervise_watch_hz",
        "safety_level",
        "human_intrusion_action",
        "memory_mode",
        "context_compact_soft_ratio",
        "context_compact_hard_ratio",
        "context_keep_recent_messages",
    },
    "ollama": {
        "base_url",
        "chat_model",
        "vlm_model",
        "num_gpu",
        "num_ctx",
        "auto_clamp_num_ctx",
        "disable_thinking",
        "keep_alive",
        "temperature",
    },
    "voice": {
        "interaction_mode",
        "voice_tier",
        "realtime_model",
        "realtime_voice",
        "realtime_transport",
        "realtime_transcribe_model",
        "gemini_live_model",
        "gemini_voice",
        "local_tts_engine",
        "kokoro_speaker_id",
        "tts_speed",
        "tts_pitch_semitones",
        "full_duplex",
        "speak_on_text",
        "proactive_mode",
        "language",
        "language_drift_policy",
        "realtime_session_warn_usd",
        "realtime_session_max_usd",
    },
    "robot": {
        "follower_port",
        "follower_id",
        "calibration_dir",
        "profile_path",
        "vla_python_executable",
        "policy_id",
        "policy_family",
        "checkpoint_path",
        "base_vlm_path",
        "device",
        "fps",
        "n_action_steps",
        "max_duration_s",
        "stop_on_rest",
        "slice_timeout_s",
    },
    "cameras": {"top", "wrist", "wrist_rotate_180", "main", "mjpeg_fps"},
    "network": {"proxy_mode", "socks5_proxy_url"},
    "recording": {
        "video_enabled",
        "render_composite",
        "video_fps",
        "video_max_runs",
        "video_max_total_gb",
        "record_audio",
    },
}


def apply_config_yaml_to_settings(raw_text: str, base: AppRuntimeSettings) -> AppRuntimeSettings:
    """Parse and strictly validate `config/config.yaml` into an `AppRuntimeSettings` instance."""
    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML 语法错误：{exc}") from exc

    if parsed is None:
        raise ValueError("配置文件为空，请参考 config/config.example.yaml 填写参数。")
    if not isinstance(parsed, dict):
        raise ValueError("配置文件顶层必须是键值映射对象（startup / ai / vlm / voice / robot / cameras / network）。")

    unknown_top = set(parsed.keys()) - _ALLOWED_TOP_SECTIONS
    if unknown_top:
        bad = sorted(unknown_top)[0]
        raise ValueError(f"未知的顶层配置段 '{bad}'（仅支持 startup / ai / vlm / voice / robot / cameras / network）。")

    for sec, allowed in _ALLOWED_SECTION_KEYS.items():
        sec_val = parsed.get(sec)
        if sec_val is None:
            continue
        if not isinstance(sec_val, dict):
            raise ValueError(f"配置段 '{sec}' 必须是键值映射对象。")
        extra_keys = set(sec_val.keys()) - allowed
        if extra_keys:
            bad_k = sorted(extra_keys)[0]
            raise ValueError(f"未知的配置字段 '{sec}.{bad_k}'，请对照 config/config.example.yaml 检查拼写。")

    merged = base.model_dump(mode="json")

    startup_sec = parsed.get("startup") or {}
    if "auto_enter_on_pass" in startup_sec:
        if not isinstance(startup_sec["auto_enter_on_pass"], bool):
            raise ValueError("字段 'startup.auto_enter_on_pass' 必须为布尔值 true 或 false。")
        merged["startup"]["auto_enter_on_pass"] = startup_sec["auto_enter_on_pass"]

    ai_sec = parsed.get("ai") or {}
    voice_sec_peek = parsed.get("voice") or {}
    has_explicit_voice_tier = isinstance(voice_sec_peek, dict) and "voice_tier" in voice_sec_peek
    has_explicit_vlm = isinstance(parsed.get("vlm"), dict) and len(parsed.get("vlm") or {}) > 0
    cur_provider, cur_model = active_ai_provider_and_model(base)
    provider = str(ai_sec.get("provider", cur_provider)).strip().lower()
    if provider not in ("openai", "deepseek", "gemini", "ollama"):
        raise ValueError(f"字段 'ai.provider' 值 '{provider}' 无效（仅支持 openai | deepseek | gemini | ollama）。")
    model = str(ai_sec.get("model", cur_model)).strip()
    if not model:
        raise ValueError("字段 'ai.model' 不能为空。")

    if "provider" in ai_sec:
        merged["ai_provider"] = provider

    if provider == "openai":
        if not has_explicit_voice_tier:
            merged["voice_tier"] = "cloud_realtime"
        merged["openai_chat_model"] = model
        if not has_explicit_vlm:
            merged["vlm"]["backend"] = "openai"
            merged["vlm"]["openai_model"] = model
    elif provider == "deepseek":
        if not has_explicit_voice_tier:
            merged["voice_tier"] = "hybrid_balanced"
        merged["hybrid_llm_provider"] = "deepseek"
        merged["hybrid_llm_model"] = model
        if not has_explicit_vlm:
            merged["vlm"]["backend"] = "deepseek"
            merged["vlm"]["deepseek_model"] = model
    elif provider == "gemini":
        if not has_explicit_voice_tier:
            merged["voice_tier"] = "gemini_live"
        merged["gemini_chat_model"] = model
        if not has_explicit_vlm:
            merged["vlm"]["backend"] = "gemini"
            merged["vlm"]["gemini_model"] = model
    else:
        if not has_explicit_voice_tier:
            merged["voice_tier"] = "local_offline"
        merged["ollama"]["chat_model"] = model
        if not has_explicit_vlm:
            merged["ollama"]["vlm_model"] = model
            merged["vlm"]["backend"] = "ollama"

    if "reasoning_effort" in ai_sec:
        eff = str(ai_sec["reasoning_effort"]).strip().lower()
        if eff not in ("none", "low", "medium", "high", "xhigh"):
            raise ValueError("字段 'ai.reasoning_effort' 仅支持 none | low | medium | high | xhigh。")
        merged["openai_reasoning_effort"] = eff
        if not has_explicit_vlm:
            merged["vlm"]["reasoning_effort"] = eff
    if "vlm_timeout_s" in ai_sec:
        merged["vlm"]["timeout_s"] = ai_sec["vlm_timeout_s"]
    if "ollama_base_url" in ai_sec:
        merged["ollama"]["base_url"] = str(ai_sec["ollama_base_url"]).strip()

    # Dedicated independent `vlm:` section takes authoritative precedence over `ai:` / `voice:`
    vlm_sec = parsed.get("vlm") or {}
    if vlm_sec:
        cur_vlm_prov, cur_vlm_model = active_vlm_provider_and_model(base)
        vlm_prov = str(vlm_sec.get("provider", cur_vlm_prov)).strip().lower()
        if vlm_prov not in ("openai", "deepseek", "gemini", "ollama"):
            raise ValueError(f"字段 'vlm.provider' 值 '{vlm_prov}' 无效（仅支持 openai | deepseek | gemini | ollama）。")
        merged["vlm"]["backend"] = vlm_prov
        if "model" in vlm_sec and vlm_sec["model"] is not None:
            vlm_mod = str(vlm_sec["model"]).strip()
            if not vlm_mod:
                raise ValueError("字段 'vlm.model' 不能为空。")
            if vlm_prov == "openai":
                merged["vlm"]["openai_model"] = vlm_mod
            elif vlm_prov == "deepseek":
                merged["vlm"]["deepseek_model"] = vlm_mod
            elif vlm_prov == "gemini":
                merged["vlm"]["gemini_model"] = vlm_mod
            else:
                merged["ollama"]["vlm_model"] = vlm_mod
        if "reasoning_effort" in vlm_sec and vlm_sec["reasoning_effort"] is not None:
            veff = str(vlm_sec["reasoning_effort"]).strip().lower()
            if veff not in ("none", "low", "medium", "high", "xhigh"):
                raise ValueError("字段 'vlm.reasoning_effort' 仅支持 none | low | medium | high | xhigh。")
            merged["vlm"]["reasoning_effort"] = veff
        if "detail" in vlm_sec and vlm_sec["detail"] is not None:
            vdet = str(vlm_sec["detail"]).strip().lower()
            if vdet not in ("low", "auto", "high"):
                raise ValueError("字段 'vlm.detail' 仅支持 low | auto | high。")
            merged["vlm"]["detail"] = vdet
        if "max_image_dim" in vlm_sec and vlm_sec["max_image_dim"] is not None:
            merged["vlm"]["max_image_dim"] = vlm_sec["max_image_dim"]
        if "timeout_s" in vlm_sec and vlm_sec["timeout_s"] is not None:
            merged["vlm"]["timeout_s"] = vlm_sec["timeout_s"]

    voice_sec = parsed.get("voice") or {}
    if "voice_tier" in voice_sec:
        vt = str(voice_sec["voice_tier"]).strip()
        if vt not in ("cloud_realtime", "gemini_live", "hybrid_balanced", "local_offline"):
            raise ValueError(
                f"字段 'voice.voice_tier' 值 '{vt}' 无效（仅支持 cloud_realtime | gemini_live | hybrid_balanced | local_offline）。"
            )
        merged["voice_tier"] = vt
    for str_k in (
        "interaction_mode",
        "realtime_model",
        "realtime_voice",
        "realtime_transport",
        "realtime_transcribe_model",
        "gemini_live_model",
        "gemini_voice",
        "local_tts_engine",
        "proactive_mode",
        "language",
        "language_drift_policy",
    ):
        if str_k in voice_sec and voice_sec[str_k] is not None:
            merged[str_k] = str(voice_sec[str_k]).strip()
    for bool_k in ("full_duplex", "speak_on_text"):
        if bool_k in voice_sec and voice_sec[bool_k] is not None:
            if not isinstance(voice_sec[bool_k], bool):
                raise ValueError(f"字段 'voice.{bool_k}' 必须为布尔值 true 或 false。")
            merged[bool_k] = voice_sec[bool_k]
    for num_k in (
        "kokoro_speaker_id",
        "tts_speed",
        "tts_pitch_semitones",
        "realtime_session_warn_usd",
        "realtime_session_max_usd",
    ):
        if num_k in voice_sec and voice_sec[num_k] is not None:
            merged[num_k] = voice_sec[num_k]

    rob_sec = parsed.get("robot") or {}
    merged["robot"]["backend"] = "lerobot-rollout"
    for k in (
        "follower_port",
        "follower_id",
        "calibration_dir",
        "profile_path",
        "vla_python_executable",
        "policy_id",
        "policy_family",
        "checkpoint_path",
        "base_vlm_path",
        "device",
    ):
        if k in rob_sec:
            merged["robot"][k] = "" if rob_sec[k] is None else str(rob_sec[k]).strip()
    for int_k in ("fps", "n_action_steps"):
        if int_k in rob_sec:
            merged["robot"][int_k] = rob_sec[int_k]
    if "max_duration_s" in rob_sec:
        merged["robot"]["rollout_duration_s"] = rob_sec["max_duration_s"]
    elif "slice_timeout_s" in rob_sec:
        merged["robot"]["rollout_duration_s"] = rob_sec["slice_timeout_s"]
    if "stop_on_rest" in rob_sec:
        if not isinstance(rob_sec["stop_on_rest"], bool):
            raise ValueError("字段 'robot.stop_on_rest' 必须为布尔值 true 或 false。")
        merged["robot"]["stop_on_rest"] = rob_sec["stop_on_rest"]

    cam_sec = parsed.get("cameras") or {}
    merged["cameras"]["tabletop_source"] = "camera"
    for cam_k in ("top", "wrist", "main"):
        if cam_k in cam_sec:
            raw_cam = "" if cam_sec[cam_k] is None else str(cam_sec[cam_k]).strip()
            merged["cameras"][cam_k] = raw_cam if raw_cam else None
    if "wrist_rotate_180" in cam_sec:
        if not isinstance(cam_sec["wrist_rotate_180"], bool):
            raise ValueError("字段 'cameras.wrist_rotate_180' 必须为 true 或 false。")
        merged["cameras"]["wrist_rotate_180"] = cam_sec["wrist_rotate_180"]
    if "mjpeg_fps" in cam_sec:
        merged["cameras"]["mjpeg_fps"] = cam_sec["mjpeg_fps"]

    net_sec = parsed.get("network") or {}
    if "proxy_mode" in net_sec:
        merged["proxy_mode"] = str(net_sec["proxy_mode"]).strip().lower()
    if "socks5_proxy_url" in net_sec:
        merged["socks5_proxy_url"] = str(net_sec["socks5_proxy_url"]).strip()

    rec_sec = parsed.get("recording") or {}
    for rec_bool in ("video_enabled", "render_composite", "record_audio"):
        if rec_bool in rec_sec and rec_sec[rec_bool] is not None:
            if not isinstance(rec_sec[rec_bool], bool):
                raise ValueError(f"字段 'recording.{rec_bool}' 必须为 true 或 false。")
            merged["recording"][rec_bool] = rec_sec[rec_bool]
    for rec_num in ("video_fps", "video_max_runs", "video_max_total_gb"):
        if rec_num in rec_sec and rec_sec[rec_num] is not None:
            merged["recording"][rec_num] = rec_sec[rec_num]

    ol_sec = parsed.get("ollama") or {}
    for ol_k in (
        "base_url",
        "chat_model",
        "vlm_model",
        "num_gpu",
        "num_ctx",
        "auto_clamp_num_ctx",
        "disable_thinking",
        "keep_alive",
        "temperature",
    ):
        if ol_k in ol_sec and ol_sec[ol_k] is not None:
            merged["ollama"][ol_k] = ol_sec[ol_k]

    s2_sec = parsed.get("system2") or {}
    for s2_k in _ALLOWED_SECTION_KEYS["system2"]:
        if s2_k in s2_sec and s2_sec[s2_k] is not None:
            merged["system2"][s2_k] = s2_sec[s2_k]

    try:
        return AppRuntimeSettings.model_validate(merged)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", ()))
        msg = first.get("msg", str(exc))
        raise ValueError(f"参数范围或类型错误 ({loc})：{msg}") from exc


class SettingsStore:
    """Thread-safe runtime settings store backed by `config/config.yaml` as SSOT."""

    def __init__(self, path: Path | None = None, *, config_path: Path | None = None) -> None:
        self._uses_repo_default = path is None and config_path is None
        self._path = path or DEFAULT_SETTINGS_PATH
        if config_path is not None:
            self._config_path = config_path
        elif path is None:
            self._config_path = USER_CONFIG_PATH
        elif path.suffix.lower() in (".yaml", ".yml"):
            self._config_path = path
        else:
            self._config_path = path.parent / "config.yaml"

        self._lock = threading.Lock()
        self._last_config_mtime_ns: int | None = None
        self._config_error: str | None = None
        self._settings = self._load_initial()

    @property
    def config_path(self) -> Path:
        return self._config_path

    def config_display_path(self) -> str:
        try:
            return self._config_path.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return self._config_path.name

    def get_config_status(self) -> dict[str, Any]:
        with self._lock:
            exists = self._config_path.is_file()
            return {
                "config_file": self.config_display_path(),
                "exists": exists,
                "valid": exists and self._config_error is None,
                "error": self._config_error,
            }

    def _default_with_hardware_overlay(self) -> AppRuntimeSettings:
        overlay = load_local_hardware_overlay()
        cams_raw = overlay.get("cameras") or {}
        cam_cfg = CameraMappingConfig(
            tabletop_source="camera",
            user="browser",
            main=(cams_raw.get("main") or {}).get("index_or_path", "/dev/video6"),
            top=(cams_raw.get("top") or {}).get("index_or_path", "/dev/video4"),
            wrist=(cams_raw.get("wrist") or {}).get("index_or_path", "/dev/video2"),
            wrist_rotate_180=bool((cams_raw.get("wrist") or {}).get("rotation", 180) == 180),
        )
        robot_cfg = RobotConfig(
            backend="lerobot-rollout",
            follower_port=str(overlay.get("follower_port") or ""),
            follower_id=str(overlay.get("follower_id") or "so101-follower"),
        )
        return AppRuntimeSettings(cameras=cam_cfg, robot=robot_cfg)

    def _load_legacy_base(self) -> AppRuntimeSettings:
        base = self._default_with_hardware_overlay()
        if self._path.is_file():
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    rob = data.get("robot")
                    if isinstance(rob, dict):
                        rob["backend"] = "lerobot-rollout"
                        for legacy_k in (
                            "mock_step_delay_s",
                            "verify_after_each",
                            "max_retries",
                            "allow_direct_sort_without_vlm",
                            "block_on_foreign_objects",
                        ):
                            rob.pop(legacy_k, None)
                        # Backfill empty follower_port from hardware/cameras.local.json if available
                        if not str(rob.get("follower_port") or "").strip() and base.robot.follower_port:
                            rob["follower_port"] = base.robot.follower_port
                    cams = data.get("cameras")
                    if isinstance(cams, dict):
                        cams["tabletop_source"] = "camera"
                        overlay = load_local_hardware_overlay().get("cameras") or {}
                        for role, default_dev in (("top", "/dev/video4"), ("wrist", "/dev/video2"), ("main", "/dev/video6")):
                            ov_dev = (overlay.get(role) or {}).get("index_or_path")
                            if ov_dev and cams.get(role) in (None, "", default_dev):
                                cams[role] = ov_dev
                    # Migrate legacy v1.4.1 settings.local.json defaults that forced Ollama CPU-only or blind DeepSeek VLM
                    ol_legacy = data.get("ollama")
                    if isinstance(ol_legacy, dict):
                        if ol_legacy.get("num_gpu") == 0 and not (self._config_path.is_file() and "num_gpu:" in self._config_path.read_text(encoding="utf-8", errors="ignore")):
                            ol_legacy["num_gpu"] = "auto"
                        if ol_legacy.get("keep_alive") == "5m" and not (self._config_path.is_file() and "keep_alive:" in self._config_path.read_text(encoding="utf-8", errors="ignore")):
                            ol_legacy["keep_alive"] = "30m"
                    vlm_legacy = data.get("vlm")
                    if isinstance(vlm_legacy, dict) and vlm_legacy.get("deepseek_model") == "deepseek-v4-pro":
                        vlm_legacy["deepseek_model"] = "deepseek-flash"
                return AppRuntimeSettings.model_validate(data)
            except Exception:
                return base
        return base

    def _load_initial(self) -> AppRuntimeSettings:
        base = self._load_legacy_base()
        if self._config_path.is_file():
            try:
                st = self._config_path.stat()
                raw = self._config_path.read_text(encoding="utf-8")
                validated = apply_config_yaml_to_settings(raw, base)
                self._last_config_mtime_ns = st.st_mtime_ns
                self._config_error = None
                return validated
            except Exception as exc:
                self._config_error = str(exc)
                return base

        # Auto-bootstrap `config/config.yaml` losslessly on real repo startup
        if self._uses_repo_default:
            try:
                self._write_config_yaml_atomic(base)
                self._config_error = None
            except Exception as exc:
                self._config_error = f"无法初始化 {self.config_display_path()}：{exc}"
        return base

    def _maybe_reload_unlocked(self) -> None:
        if not self._config_path.is_file():
            if self._uses_repo_default and self._last_config_mtime_ns is not None:
                self._config_error = f"缺少配置文件 {self.config_display_path()}（可从 config/config.example.yaml 复制创建）。"
            return
        try:
            st = self._config_path.stat()
        except OSError:
            return
        if self._last_config_mtime_ns == st.st_mtime_ns:
            return
        try:
            raw = self._config_path.read_text(encoding="utf-8")
            validated = apply_config_yaml_to_settings(raw, self._settings)
            self._settings = validated
            self._last_config_mtime_ns = st.st_mtime_ns
            self._config_error = None
        except Exception as exc:
            self._last_config_mtime_ns = st.st_mtime_ns
            self._config_error = str(exc)

    def reload_from_config(self) -> tuple[AppRuntimeSettings, dict[str, Any]]:
        """Force re-read of `config/config.yaml` from disk and return `(settings, config_status)`."""
        with self._lock:
            self._last_config_mtime_ns = None
            if not self._config_path.is_file():
                if self._uses_repo_default:
                    self._config_error = (
                        f"未找到配置文件 {self.config_display_path()}，请复制 config/config.example.yaml 为 "
                        f"{self.config_display_path()} 并填写本机参数。"
                    )
                else:
                    self._config_error = None
            else:
                self._maybe_reload_unlocked()
            status = {
                "config_file": self.config_display_path(),
                "exists": self._config_path.is_file(),
                "valid": (not self._uses_repo_default and not self._config_path.is_file())
                or (self._config_path.is_file() and self._config_error is None),
                "error": self._config_error,
            }
            return self._settings.model_copy(deep=True), status

    def get(self) -> AppRuntimeSettings:
        with self._lock:
            self._maybe_reload_unlocked()
            return self._settings.model_copy(deep=True)

    def update(self, patch: dict[str, Any]) -> AppRuntimeSettings:
        with self._lock:
            self._maybe_reload_unlocked()
            merged = self._settings.model_dump(mode="json")
            for k, v in patch.items():
                if isinstance(v, dict) and isinstance(merged.get(k), dict):
                    merged[k] = {**merged[k], **v}
                else:
                    merged[k] = v
            if isinstance(patch.get("system2"), dict) and "safety_level" in patch["system2"] and "human_intrusion_action" not in patch["system2"]:
                preset = get_safety_level_preset(merged["system2"].get("safety_level"))
                merged["system2"]["human_intrusion_action"] = preset["hand_action"]
            validated = AppRuntimeSettings.model_validate(merged)
            self._save_atomic(validated)
            if self._config_path.is_file():
                self._write_config_yaml_atomic(validated)
                self._config_error = None
            self._settings = validated
            return validated.model_copy(deep=True)

    def replace(self, next_settings: AppRuntimeSettings) -> AppRuntimeSettings:
        with self._lock:
            self._save_atomic(next_settings)
            if self._config_path.is_file():
                self._write_config_yaml_atomic(next_settings)
                self._config_error = None
            self._settings = next_settings
            return next_settings.model_copy(deep=True)

    def _write_config_yaml_atomic(self, settings: AppRuntimeSettings) -> None:
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = render_commented_config_yaml(settings)
        fd, tmp = tempfile.mkstemp(dir=str(self._config_path.parent), prefix=".config.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp, self._config_path)
            self._last_config_mtime_ns = self._config_path.stat().st_mtime_ns
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def _save_atomic(self, settings: AppRuntimeSettings) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(settings.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
        fd, tmp = tempfile.mkstemp(dir=str(self._path.parent), prefix=".settings.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp, self._path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise


def _default_base_vlm_path_for_entry(entry: dict[str, Any]) -> str:
    family = str(entry.get("family") or "smolvla").lower()
    deps = entry.get("offline_base_deps") or []
    if deps:
        return str(deps[0])
    if family == "pi05":
        return "google/paligemma-3b-pt-224"
    if family == "groot":
        return "policies/base/cosmos-reason2-2b-processor"
    return "policies/base/smolvlm2-500m"


def select_policy_in_config(
    policy_id: str,
    *,
    store: SettingsStore | None = None,
    n_action_steps: int | None = None,
) -> tuple[AppRuntimeSettings, dict[str, Any]]:
    """Resolve `policy_id` from `policies/MANIFEST.json` and persist `robot.*` cleanly to `config/config.yaml`."""
    entry = get_manifest_policy(policy_id)
    if entry is None:
        available = [p["id"] for p in list_manifest_policies()]
        raise ValueError(f"Unknown policy_id {policy_id!r}; expected one of {available}")

    chunk_size = max(1, int(entry.get("chunk_size", 40 if entry["family"] == "groot" else 50)))
    rec_steps = int(entry.get("recommended_n_action_steps", 30))
    eff_steps = max(1, min(chunk_size, int(n_action_steps if n_action_steps is not None else rec_steps)))
    robot_patch: dict[str, Any] = {
        "policy_id": entry["id"],
        "policy_family": entry["family"],
        "checkpoint_path": f"policies/{entry['local_subdir']}",
        "base_vlm_path": _default_base_vlm_path_for_entry(entry),
        "n_action_steps": eff_steps,
    }
    target_store = store or SettingsStore()
    updated = target_store.update({"robot": robot_patch})
    # Ensure config.yaml is written even when store was initialized in an isolated temp dir without pre-existing yaml
    with target_store._lock:
        if not target_store._config_path.is_file():
            target_store._write_config_yaml_atomic(updated)
            target_store._config_error = None
    return updated, entry
