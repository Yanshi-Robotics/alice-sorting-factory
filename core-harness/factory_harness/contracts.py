"""Core contracts and typed snapshots for alice-sorting-factory System-2 harness."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

LanguageMode = Literal["zh-CN", "en-US", "auto"]
EffectiveLanguage = Literal["zh-CN", "en-US"]
LanguageDriftPolicy = Literal["soft", "hard"]
PromptTarget = Literal["openai_realtime", "gemini_live", "chat_sse", "chat_json"]
SkuSlotId = Literal["guoren", "nangua", "mahua"]
BinId = Literal["left", "middle", "right"]
RobotBackendKind = Literal["lerobot-rollout"]
PolicyFamily = Literal["smolvla", "pi05", "groot"]
VlaTaskProtocol = Literal["dual-snack-sorting-sort-v1", "dual-snack-sorting-v1"]
InventoryVerificationState = Literal["verified", "estimated_open_loop", "stale"]
VlaWorkerState = Literal[
    "disconnected",
    "preflight",
    "warming_up",
    "ready_holding",
    "running_sort",
    "returning_rest",
    "estop_latched",
    "fault",
]

SKU_IDS: tuple[SkuSlotId, ...] = ("guoren", "nangua", "mahua")
BIN_IDS: tuple[BinId, ...] = ("left", "middle", "right")
AUTO_SORT_PRIORITY: tuple[SkuSlotId, ...] = ("nangua", "guoren", "mahua")


@dataclass(frozen=True)
class LanguagePolicy:
    mode: LanguageMode = "zh-CN"
    drift_policy: LanguageDriftPolicy = "soft"


def resolve_effective_language(policy: LanguagePolicy) -> EffectiveLanguage:
    if policy.mode == "en-US":
        return "en-US"
    return "zh-CN"


@dataclass(frozen=True)
class StationInventorySnapshot:
    guoren: int = 0
    nangua: int = 0
    mahua: int = 0
    bin_left: int = 0
    bin_middle: int = 0
    bin_right: int = 0
    unknown_objects: tuple[str, ...] = ()
    source: Literal["unscanned", "vlm", "manual"] = "unscanned"
    verification_state: InventoryVerificationState = "stale"
    confidence: float = 0.0
    notes: str = ""
    observed_at_iso: str = ""

    def count_on_mat(self, sku_id: SkuSlotId) -> int:
        return int(getattr(self, sku_id))

    @property
    def total_on_mat(self) -> int:
        return self.guoren + self.nangua + self.mahua

    @property
    def total_sorted(self) -> int:
        return self.bin_left + self.bin_middle + self.bin_right

    def to_dict(self) -> dict[str, Any]:
        return {
            "guoren": self.guoren,
            "nangua": self.nangua,
            "mahua": self.mahua,
            "bin_left": self.bin_left,
            "bin_middle": self.bin_middle,
            "bin_right": self.bin_right,
            "unknown_objects": list(self.unknown_objects),
            "source": self.source,
            "verification_state": self.verification_state,
            "confidence": self.confidence,
            "notes": self.notes,
            "observed_at_iso": self.observed_at_iso,
        }


@dataclass(frozen=True)
class VlaCapabilities:
    policy_id: str = "smolvla-sort-en3-72ep-v1"
    policy_family: PolicyFamily = "smolvla"
    protocol_id: VlaTaskProtocol = "dual-snack-sorting-sort-v1"
    allowed_tasks: tuple[str, ...] = ()
    device: str = "cuda"
    vram_used_gb: float = 0.0
    rest_pose_deg: tuple[float, ...] = (0.9, -103.5, 93.9, 74.1, 14.3, 1.0)
    frame_relay_roles: tuple[str, ...] = ()


@dataclass(frozen=True)
class WorldSnapshot:
    inventory: StationInventorySnapshot = field(default_factory=StationInventorySnapshot)
    active_queue_count: int = 0
    robot_backend: RobotBackendKind = "lerobot-rollout"
    worker_state: VlaWorkerState = "disconnected"
    task_protocol: VlaTaskProtocol = "dual-snack-sorting-sort-v1"
    estop_latched: bool = False
    arm_in_rest_envelope: bool = True
    max_rest_delta_deg: float = 0.0
    arm_layer: str = "idle"
    joints_deg: dict[str, float] = field(default_factory=dict)
    vla_capabilities: VlaCapabilities | None = None


@dataclass(frozen=True)
class CompiledPromptBundle:
    target: PromptTarget
    language: EffectiveLanguage
    instructions: str
    tools: list[dict[str, Any]]
    asr_language: str
    asr_prompt: str
    fingerprint: str
