"""Industrial multi-backend System2ProviderRouter with Capability Matrix, Circuit Breaker, EWMA Latency & live VramGovernor.

Supports 4 first-class deployment profiles:
- `local_first_hybrid`: Local Ollama/llama-server small VLM for fast supervision & 1-hop ReAct, Cloud slow escalation & VRAM failover.
- `local_offline`: Air-gapped local Ollama VLM + CPU sentinel.
- `cloud_api_edge`: 0 GB local System-2 VRAM (weak GPU / edge host): 5 Hz CPU Sentinel + Cloud Fast API (default gpt-5.4-mini / deepseek-flash).
- `remote_lan_vlm`: Edge host calling LAN GPU Ollama / vLLM server.
"""
from __future__ import annotations

import logging
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import httpx

from app.infra.secrets import check_key_readiness
from app.infra.settings import AppRuntimeSettings

logger = logging.getLogger(__name__)

System2Role = Literal["fast_supervisor", "fast_react", "slow_escalation"]
CircuitState = Literal["closed", "open", "half_open"]


@dataclass(frozen=True)
class ModelCapability:
    provider: str
    model: str
    supports_vision: bool
    supports_tools: bool
    supports_no_think: bool
    est_vram_gb: float = 0.0
    is_local: bool = False
    max_context_tokens: int = 262_144


MODEL_CAPABILITY_TABLE: dict[str, ModelCapability] = {
    "ollama:qwen3-vl:2b-instruct": ModelCapability("ollama", "qwen3-vl:2b-instruct", True, True, True, est_vram_gb=2.6, is_local=True, max_context_tokens=262_144),
    "ollama:qwen3-vl:4b-instruct": ModelCapability("ollama", "qwen3-vl:4b-instruct", True, True, True, est_vram_gb=4.2, is_local=True, max_context_tokens=262_144),
    "ollama:qwen3-vl:8b-instruct": ModelCapability("ollama", "qwen3-vl:8b-instruct", True, True, True, est_vram_gb=7.4, is_local=True, max_context_tokens=262_144),
    "ollama:qwen3-vl:2b": ModelCapability("ollama", "qwen3-vl:2b", True, True, False, est_vram_gb=2.8, is_local=True, max_context_tokens=262_144),
    "ollama:qwen3-vl:4b": ModelCapability("ollama", "qwen3-vl:4b", True, True, False, est_vram_gb=4.2, is_local=True, max_context_tokens=262_144),
    "ollama:qwen3-vl:8b": ModelCapability("ollama", "qwen3-vl:8b", True, True, False, est_vram_gb=7.6, is_local=True, max_context_tokens=262_144),
    "ollama:alice-sys2-qwen3vl-4b-instruct:v1": ModelCapability("ollama", "alice-sys2-qwen3vl-4b-instruct:v1", True, True, True, est_vram_gb=4.2, is_local=True, max_context_tokens=262_144),
    "ollama:alice-qwen3-vl-4b-sys2:v1": ModelCapability("ollama", "alice-qwen3-vl-4b-sys2:v1", True, True, True, est_vram_gb=4.2, is_local=True, max_context_tokens=262_144),
    "ollama:alice-sys2-vlm:2b": ModelCapability("ollama", "alice-sys2-vlm:2b", True, True, True, est_vram_gb=2.8, is_local=True, max_context_tokens=262_144),
    "ollama:alice-sys2-vlm:4b": ModelCapability("ollama", "alice-sys2-vlm:4b", True, True, True, est_vram_gb=4.2, is_local=True, max_context_tokens=262_144),
    "ollama:qwen3:4b": ModelCapability("ollama", "qwen3:4b", False, True, True, est_vram_gb=3.0, is_local=True, max_context_tokens=40_960),
    "openai:gpt-5.4-mini": ModelCapability("openai", "gpt-5.4-mini", True, True, True, est_vram_gb=0.0, is_local=False, max_context_tokens=262_144),
    "openai:gpt-5.4": ModelCapability("openai", "gpt-5.4", True, True, True, est_vram_gb=0.0, is_local=False, max_context_tokens=262_144),
    "openai:gpt-4.1-mini": ModelCapability("openai", "gpt-4.1-mini", True, True, True, est_vram_gb=0.0, is_local=False, max_context_tokens=1_048_576),
    "openai:gpt-6.2-astra": ModelCapability("openai", "gpt-6.2-astra", True, True, False, est_vram_gb=0.0, is_local=False, max_context_tokens=262_144),
    "openai:gpt-6.2-sol": ModelCapability("openai", "gpt-6.2-sol", True, True, False, est_vram_gb=0.0, is_local=False, max_context_tokens=262_144),
    "deepseek:deepseek-flash": ModelCapability("deepseek", "deepseek-flash", True, True, True, est_vram_gb=0.0, is_local=False, max_context_tokens=131_072),
    "deepseek:deepseek-v4-pro": ModelCapability("deepseek", "deepseek-v4-pro", False, True, False, est_vram_gb=0.0, is_local=False, max_context_tokens=131_072),
    "gemini:gemini-3.8-flash": ModelCapability("gemini", "gemini-3.8-flash", True, True, True, est_vram_gb=0.0, is_local=False, max_context_tokens=1_048_576),
    "gemini:gemini-3.8-pro": ModelCapability("gemini", "gemini-3.8-pro", True, True, False, est_vram_gb=0.0, is_local=False, max_context_tokens=1_048_576),
}

POLICY_VRAM_GB: dict[str, float] = {
    "smolvla": 2.5,
    "pi05": 8.0,
    "groot": 8.5,
}


def lookup_model_capability(provider: str, model: str) -> ModelCapability:
    key = f"{provider.strip().lower()}:{model.strip().lower()}"
    if key in MODEL_CAPABILITY_TABLE:
        return MODEL_CAPABILITY_TABLE[key]
    low = model.strip().lower()
    prov = provider.strip().lower()
    if prov == "deepseek" and "v4-pro" in low:
        return ModelCapability(prov, model, supports_vision=False, supports_tools=True, supports_no_think=False)
    is_local = prov == "ollama"
    est_vram = 0.0
    if is_local:
        if "2b" in low:
            est_vram = 3.2
        elif "4b" in low:
            est_vram = 4.2
        elif "8b" in low or "7b" in low:
            est_vram = 8.2
        else:
            est_vram = 5.0
    vis = ("vl" in low) or ("vision" in low) or (prov in ("openai", "gemini")) or ("flash" in low)
    max_ctx = 1_048_576 if prov == "gemini" else (131_072 if prov == "deepseek" else 262_144)
    return ModelCapability(
        prov,
        model,
        supports_vision=vis,
        supports_tools=True,
        supports_no_think=not low.startswith("gpt-6"),
        est_vram_gb=est_vram,
        is_local=is_local,
        max_context_tokens=max_ctx,
    )


def query_nvidia_free_vram_gb() -> tuple[float | None, float | None]:
    """Query `(free_gb, total_gb)` from live nvidia-smi; returns `(None, None)` on CPU-only/edge hosts."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0]
        parts = [float(x.strip()) for x in first.split(",")[:2]]
        if len(parts) == 2:
            return round(parts[0] / 1024.0, 2), round(parts[1] / 1024.0, 2)
    except Exception:
        pass
    return None, None


_OLLAMA_PS_CACHE_LOCK = threading.Lock()
_OLLAMA_PS_CACHE: dict[str, tuple[float, set[str]]] = {}


def query_ollama_loaded_models(base_url: str, *, ttl_s: float = 2.0, timeout_s: float = 0.4) -> set[str]:
    """Query Ollama `/api/ps` (cached 2s, bypassing proxies) to detect models already resident in GPU VRAM."""
    base = (base_url or "http://127.0.0.1:11434").strip().rstrip("/")
    now = time.monotonic()
    with _OLLAMA_PS_CACHE_LOCK:
        cached = _OLLAMA_PS_CACHE.get(base)
        if cached is not None and (now - cached[0]) <= ttl_s:
            return set(cached[1])
    loaded: set[str] = set()
    try:
        resp = httpx.get(f"{base}/api/ps", timeout=timeout_s, trust_env=False)
        if resp.status_code == 200:
            body = resp.json()
            for item in body.get("models") or []:
                if not isinstance(item, dict):
                    continue
                size_vram = item.get("size_vram")
                # Only treat as VRAM-resident if size_vram is positive (or field omitted by older Ollama)
                if size_vram is not None and int(size_vram) <= 0:
                    continue
                for field_name in ("name", "model"):
                    val = str(item.get(field_name) or "").strip().lower()
                    if val:
                        loaded.add(val)
    except Exception:
        pass
    with _OLLAMA_PS_CACHE_LOCK:
        _OLLAMA_PS_CACHE[base] = (now, set(loaded))
    return loaded


def _is_model_loaded_in_ollama(target_model: str, loaded_models: set[str]) -> bool:
    if not loaded_models:
        return False
    norm = (target_model or "").strip().lower()
    if not norm:
        return False
    if norm in loaded_models:
        return True
    if ":" not in norm and f"{norm}:latest" in loaded_models:
        return True
    if norm.endswith(":latest") and norm[:-7] in loaded_models:
        return True
    return False


class VramGovernor:
    """Dynamic VRAM budget arbitrator preventing OOM when co-hosting local VLM with SmolVLA / Pi0.5 / GR00T."""

    def __init__(
        self,
        *,
        vram_probe: Callable[[], tuple[float | None, float | None]] = query_nvidia_free_vram_gb,
        safety_margin_gb: float = 1.2,
        resident_margin_gb: float = 0.8,
    ) -> None:
        self._vram_probe = vram_probe
        self._safety_margin_gb = float(safety_margin_gb)
        self._resident_margin_gb = float(resident_margin_gb)

    def can_fit_local_vlm(
        self,
        *,
        vlm_model: str,
        policy_family: str,
        vla_already_loaded: bool = False,
        vlm_already_loaded: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        cap = lookup_model_capability("ollama", vlm_model)
        vlm_need = 0.0 if vlm_already_loaded else cap.est_vram_gb
        vla_need = 0.0 if vla_already_loaded else POLICY_VRAM_GB.get(policy_family, 2.5)
        margin = self._resident_margin_gb if (vla_already_loaded and vlm_already_loaded) else self._safety_margin_gb
        needed_gb = round(vlm_need + vla_need + margin, 2)
        free_gb, total_gb = self._vram_probe()
        if free_gb is None:
            return False, {
                "fits": False,
                "reason": "no_cuda_gpu_detected",
                "free_gb": None,
                "total_gb": total_gb,
                "needed_gb": needed_gb,
                "vlm_est_gb": vlm_need,
                "vla_est_gb": vla_need,
                "vla_already_loaded": bool(vla_already_loaded),
                "vlm_already_loaded": bool(vlm_already_loaded),
            }
        fits = free_gb >= needed_gb
        return fits, {
            "fits": fits,
            "reason": "ok" if fits else f"insufficient_vram:free={free_gb:.2f}GB<needed={needed_gb:.2f}GB",
            "free_gb": free_gb,
            "total_gb": total_gb,
            "needed_gb": needed_gb,
            "vlm_est_gb": vlm_need,
            "vla_est_gb": vla_need,
            "vla_already_loaded": bool(vla_already_loaded),
            "vlm_already_loaded": bool(vlm_already_loaded),
        }


@dataclass
class _BreakerSlot:
    state: CircuitState = "closed"
    consecutive_failures: int = 0
    opened_at_mono: float = 0.0
    ewma_latency_ms: float | None = None
    last_error: str = ""
    success_count: int = 0
    failure_count: int = 0


@dataclass(frozen=True)
class RouteDecision:
    role: System2Role
    profile: str
    provider: str
    model: str
    reasoning_effort: str
    tier: str
    base_url: str | None = None
    degraded: bool = False
    degradation_reason: str = ""
    vram_report: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "profile": self.profile,
            "provider": self.provider,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "tier": self.tier,
            "base_url": self.base_url,
            "degraded": self.degraded,
            "degradation_reason": self.degradation_reason,
            "vram_report": dict(self.vram_report),
        }


class System2ProviderRouter:
    """Routes fast_supervisor / fast_react / slow_escalation with circuit breaker & VRAM arbitration."""

    def __init__(
        self,
        *,
        vram_governor: VramGovernor | None = None,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        key_ready_checker: Callable[[str], bool] | None = None,
        ollama_ps_probe: Callable[[str], set[str]] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._vram = vram_governor or VramGovernor()
        self._failure_threshold = max(1, int(failure_threshold))
        self._cooldown_s = max(1.0, float(cooldown_s))
        self._key_ready = key_ready_checker or (lambda prov: bool(check_key_readiness(prov).get("ready")))
        self._ollama_ps_probe = ollama_ps_probe or query_ollama_loaded_models
        self._breakers: dict[str, _BreakerSlot] = {}

    def _slot(self, key: str) -> _BreakerSlot:
        slot = self._breakers.get(key)
        if slot is None:
            slot = _BreakerSlot()
            self._breakers[key] = slot
        return slot

    def is_available(self, provider: str, model: str, *, now_mono: float | None = None) -> bool:
        key = f"{provider}:{model}"
        t = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            slot = self._slot(key)
            if slot.state == "open":
                if (t - slot.opened_at_mono) >= self._cooldown_s:
                    slot.state = "half_open"
                    return True
                return False
            return True

    def record_success(self, provider: str, model: str, latency_ms: float) -> None:
        key = f"{provider}:{model}"
        with self._lock:
            slot = self._slot(key)
            slot.state = "closed"
            slot.consecutive_failures = 0
            slot.last_error = ""
            slot.success_count += 1
            if slot.ewma_latency_ms is None:
                slot.ewma_latency_ms = round(float(latency_ms), 1)
            else:
                slot.ewma_latency_ms = round(0.7 * slot.ewma_latency_ms + 0.3 * float(latency_ms), 1)

    def record_failure(self, provider: str, model: str, error: str, *, now_mono: float | None = None) -> CircuitState:
        key = f"{provider}:{model}"
        t = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            slot = self._slot(key)
            slot.consecutive_failures += 1
            slot.failure_count += 1
            slot.last_error = str(error)[:200]
            if slot.state == "half_open" or slot.consecutive_failures >= self._failure_threshold:
                slot.state = "open"
                slot.opened_at_mono = t
            return slot.state

    def _ensure_vision_capable(self, provider: str, model: str) -> tuple[str, str, str]:
        cap = lookup_model_capability(provider, model)
        if cap.supports_vision:
            return provider, model, ""
        # Never route blind deepseek-v4-pro or text-only qwen3:4b to visual tasks!
        if provider == "deepseek":
            return "deepseek", "deepseek-flash", f"replaced_blind_model:{model}->deepseek-flash"
        if provider == "ollama":
            return "ollama", "qwen3-vl:4b-instruct", f"replaced_blind_model:{model}->qwen3-vl:4b-instruct"
        return provider, model, f"vision_warning:{model}"

    def resolve_route(
        self,
        role: System2Role,
        settings: AppRuntimeSettings,
        *,
        require_vision: bool = True,
        vla_already_loaded: bool = False,
        vlm_already_loaded: bool | None = None,
        now_mono: float | None = None,
    ) -> RouteDecision:
        s2 = settings.system2
        profile = s2.profile
        policy_family = settings.robot.policy_family

        # Slow escalation path
        if role == "slow_escalation":
            prov, mod = s2.slow_provider, s2.slow_model
            eff = s2.slow_reasoning_effort
            reason = ""
            if require_vision:
                prov, mod, reason = self._ensure_vision_capable(prov, mod)
            if prov != "ollama" and not self._key_ready(prov):
                return RouteDecision(
                    role=role,
                    profile=profile,
                    provider="ollama",
                    model=settings.ollama.vlm_model,
                    reasoning_effort="low",
                    tier="local_slow_fallback",
                    degraded=True,
                    degradation_reason=f"slow_key_missing:{prov}",
                )
            return RouteDecision(
                role=role,
                profile=profile,
                provider=prov,
                model=mod,
                reasoning_effort=eff,
                tier="cloud_slow" if prov != "ollama" else "local_slow",
                degraded=bool(reason),
                degradation_reason=reason,
            )

        # Remote LAN VLM profile (edge robot -> LAN GPU Ollama/vLLM)
        if profile == "remote_lan_vlm" and s2.lan_vlm_base_url.strip():
            lan_mod = s2.lan_vlm_model or "qwen3-vl:4b-instruct"
            if self.is_available("ollama_lan", lan_mod, now_mono=now_mono):
                return RouteDecision(
                    role=role,
                    profile=profile,
                    provider="ollama",
                    model=lan_mod,
                    reasoning_effort="none",
                    tier="remote_lan_vlm",
                    base_url=s2.lan_vlm_base_url.strip(),
                )

        # Cloud API Edge profile (0 GB local VRAM!)
        if profile == "cloud_api_edge":
            c_prov, c_mod = s2.cloud_fast_provider, s2.cloud_fast_model
            c_eff = s2.cloud_fast_reasoning_effort
            reason = ""
            if require_vision:
                c_prov, c_mod, reason = self._ensure_vision_capable(c_prov, c_mod)
            if not self.is_available(c_prov, c_mod, now_mono=now_mono):
                alt_prov = "deepseek" if c_prov != "deepseek" else "openai"
                alt_mod = "deepseek-flash" if alt_prov == "deepseek" else "gpt-5.4-mini"
                if self._key_ready(alt_prov) and self.is_available(alt_prov, alt_mod, now_mono=now_mono):
                    return RouteDecision(
                        role=role,
                        profile=profile,
                        provider=alt_prov,
                        model=alt_mod,
                        reasoning_effort="none",
                        tier="cloud_failover",
                        degraded=True,
                        degradation_reason=f"circuit_open:{c_prov}:{c_mod}->{alt_prov}:{alt_mod}",
                    )
            return RouteDecision(
                role=role,
                profile=profile,
                provider=c_prov,
                model=c_mod,
                reasoning_effort=c_eff,
                tier="cloud_fast",
                degraded=bool(reason),
                degradation_reason=reason,
            )

        # Local-first hybrid or local-offline
        local_mod = s2.fast_model if s2.fast_provider == "ollama" else settings.ollama.vlm_model
        if require_vision:
            _, local_mod, _ = self._ensure_vision_capable("ollama", local_mod)
        vlm_resident = (
            bool(vlm_already_loaded)
            if vlm_already_loaded is not None
            else _is_model_loaded_in_ollama(local_mod, self._ollama_ps_probe(settings.ollama.base_url))
        )
        fits, vram_rep = self._vram.can_fit_local_vlm(
            vlm_model=local_mod,
            policy_family=policy_family,
            vla_already_loaded=vla_already_loaded,
            vlm_already_loaded=vlm_resident,
        )
        local_ok = self.is_available("ollama", local_mod, now_mono=now_mono)

        if fits and local_ok:
            return RouteDecision(
                role=role,
                profile=profile,
                provider="ollama",
                model=local_mod,
                reasoning_effort="none",
                tier="local_vlm",
                base_url=settings.ollama.base_url,
                vram_report=vram_rep,
            )

        # Failover to Cloud Fast API in local_first_hybrid when VRAM squeezed (e.g. Pi0.5/GR00T) or Ollama breaker open
        if profile == "local_first_hybrid":
            c_prov, c_mod = s2.cloud_fast_provider, s2.cloud_fast_model
            if require_vision:
                c_prov, c_mod, _ = self._ensure_vision_capable(c_prov, c_mod)
            if self._key_ready(c_prov) and self.is_available(c_prov, c_mod, now_mono=now_mono):
                why = vram_rep.get("reason") if not fits else f"ollama_circuit_open:{local_mod}"
                return RouteDecision(
                    role=role,
                    profile=profile,
                    provider=c_prov,
                    model=c_mod,
                    reasoning_effort=s2.cloud_fast_reasoning_effort,
                    tier="cloud_fast_failover",
                    degraded=True,
                    degradation_reason=str(why),
                    vram_report=vram_rep,
                )

        # Air-gapped local_offline fallback (keeps CPU/Ollama honest without silently calling cloud)
        return RouteDecision(
            role=role,
            profile=profile,
            provider="ollama",
            model=local_mod,
            reasoning_effort="none",
            tier="local_vlm_degraded",
            base_url=settings.ollama.base_url,
            degraded=True,
            degradation_reason=str(vram_rep.get("reason") if not fits else "ollama_circuit_open"),
            vram_report=vram_rep,
        )

    def telemetry_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                k: {
                    "state": v.state,
                    "ewma_latency_ms": v.ewma_latency_ms,
                    "success_count": v.success_count,
                    "failure_count": v.failure_count,
                    "last_error": v.last_error,
                }
                for k, v in self._breakers.items()
            }
