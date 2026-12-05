"""Tier 2B Adaptive 0.5-1.0 Hz Visual Supervisor (0 Hz when quiet, 0.5 Hz watching, 1.0 Hz active motion).

Tracks per-(provider, model, tier) real measured Hz and emits structured supervision ticks for:
- Task completion detection (empty mat / pouch placed)
- Wrong-SKU grasped or wrong-bin heading
- Visual collision/entanglement confirmation
- Gripper-loaded confirmation from WRIST close-up
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

from factory_harness import AnomalyClass

SupervisorActivityMode = Literal["active_motion", "watching", "quiet"]


@dataclass(frozen=True)
class SupervisionTickResult:
    tick_id: str
    provider: str
    model: str
    tier: str
    configured_hz: float
    measured_rolling_hz: float
    instant_hz: float
    latency_ms: float
    status: Literal["ok", "anomaly", "task_done", "degraded"]
    anomaly_class: AnomalyClass = "none"
    gripper_loaded: bool | None = None
    gripped_sku: str | None = None
    recommended_stop: Literal["none", "collision_lock", "hold_and_release_mat", "hold_and_carry_to_mat"] = "none"
    world_version: int = 0
    frame_urls: dict[str, str] = field(default_factory=dict)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick_id": self.tick_id,
            "provider": self.provider,
            "model": self.model,
            "tier": self.tier,
            "configured_hz": round(self.configured_hz, 3),
            "measured_rolling_hz": round(self.measured_rolling_hz, 3),
            "instant_hz": round(self.instant_hz, 3),
            "latency_ms": round(self.latency_ms, 1),
            "status": self.status,
            "anomaly_class": self.anomaly_class,
            "gripper_loaded": self.gripper_loaded,
            "gripped_sku": self.gripped_sku,
            "recommended_stop": self.recommended_stop,
            "world_version": self.world_version,
            "frame_urls": dict(self.frame_urls),
            "summary": self.summary,
        }


class AdaptiveVisualRateController:
    """Deterministic 0.5-1.0 Hz adaptive rate gate (0 Hz when quiet -> zero GPU/API waste)."""

    def __init__(self, *, active_hz: float = 1.0, watch_hz: float = 0.5) -> None:
        self.active_hz = max(0.2, min(2.0, float(active_hz)))
        self.watch_hz = max(0.0, min(2.0, float(watch_hz)))
        self._last_tick_mono: float | None = None
        self._tick_history: dict[tuple[str, str, str], deque[tuple[float, float]]] = {}

    def target_hz_for_mode(self, mode: SupervisorActivityMode) -> float:
        if mode == "active_motion":
            return self.active_hz
        if mode == "watching":
            return self.watch_hz
        return 0.0

    def should_sample(self, mode: SupervisorActivityMode, *, now_mono: float | None = None) -> tuple[bool, float]:
        hz = self.target_hz_for_mode(mode)
        if hz <= 0.0:
            return False, 0.0
        now = time.monotonic() if now_mono is None else float(now_mono)
        interval_s = 1.0 / hz
        if self._last_tick_mono is None or (now - self._last_tick_mono) >= interval_s:
            return True, hz
        return False, hz

    def record_tick(
        self,
        *,
        provider: str,
        model: str,
        tier: str,
        latency_ms: float,
        now_mono: float | None = None,
    ) -> tuple[float, float]:
        """Record a completed VLM observation and return `(measured_rolling_hz, instant_hz)` for this model."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        self._last_tick_mono = now
        key = (str(provider), str(model), str(tier))
        hist = self._tick_history.setdefault(key, deque(maxlen=32))
        hist.append((now, float(latency_ms)))
        instant_hz = round(1000.0 / latency_ms, 3) if latency_ms > 0 else 0.0
        rolling_hz = instant_hz
        if len(hist) >= 2:
            span = hist[-1][0] - hist[0][0]
            if span > 0.05:
                rolling_hz = round((len(hist) - 1) / span, 3)
        return rolling_hz, instant_hz

    def per_model_stats(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for (prov, mod, tier), hist in self._tick_history.items():
            if not hist:
                continue
            lats = sorted(x[1] for x in hist)
            n = len(lats)
            p50 = lats[n // 2]
            p95 = lats[min(n - 1, int(round((n - 1) * 0.95)))]
            span = hist[-1][0] - hist[0][0] if n >= 2 else 0.0
            eff_hz = round((n - 1) / span, 3) if span > 0.05 else round(1000.0 / max(1.0, p50), 3)
            out_key = f"{prov}:{mod}:{tier}"
            out[out_key] = {
                "provider": prov,
                "model": mod,
                "tier": tier,
                "count": n,
                "effective_hz": eff_hz,
                "latency_p50_ms": round(p50, 1),
                "latency_p95_ms": round(p95, 1),
            }
        return out
