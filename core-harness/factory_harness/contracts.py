"""Core contracts and typed snapshots for alice-sorting-factory System-2 harness."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

LanguageMode = Literal["zh-CN", "en-US", "auto"]
EffectiveLanguage = Literal["zh-CN", "en-US"]
LanguageDriftPolicy = Literal["soft", "hard"]
PromptTarget = Literal["openai_realtime", "gemini_live", "chat_sse", "chat_json"]
SkuSlotId = str
BinId = str
RobotBackendKind = Literal["lerobot-rollout"]
PolicyFamily = Literal["smolvla", "pi05", "groot"]
VlaTaskProtocol = str
InventoryVerificationState = Literal["verified", "estimated_open_loop", "stale"]
MotionOutcome = Literal["none", "completed", "timeout", "failed", "cancelled"]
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

SKU_IDS: tuple[str, ...] = ("guoren", "nangua", "mahua")
BIN_IDS: tuple[str, ...] = ("left", "middle", "right")
AUTO_SORT_PRIORITY: tuple[str, ...] = ("nangua", "guoren", "mahua")


@dataclass(frozen=True)
class StationBinSpec:
    bin_id: str
    slot_code: str
    label_zh: str
    label_en: str
    short_zh: str = ""
    short_en: str = ""

    @property
    def schema_field(self) -> str:
        return f"bin_{self.bin_id}"


@dataclass(frozen=True)
class SkuConceptEntry:
    sku_id: str
    slot_code: str
    target_bin: str
    bin_label_zh: str
    bin_label_en: str
    display_name_zh: str
    display_name_en: str
    short_name_zh: str
    color_hex: str
    vlm_visual_cue: str
    vla_canonical_instruction: str
    aliases: tuple[str, ...]
    short_name_en: str = ""


@dataclass(frozen=True)
class StationProfileSpec:
    profile_id: str
    protocol_id: str
    bins: tuple[StationBinSpec, ...]
    skus: tuple[SkuConceptEntry, ...]

    @property
    def sku_ids(self) -> tuple[str, ...]:
        return tuple(s.sku_id for s in self.skus)

    @property
    def bin_ids(self) -> tuple[str, ...]:
        return tuple(b.bin_id for b in self.bins)

    @property
    def sku_map(self) -> dict[str, SkuConceptEntry]:
        return {s.sku_id: s for s in self.skus}

    @property
    def bin_map(self) -> dict[str, StationBinSpec]:
        return {b.bin_id: b for b in self.bins}

    @property
    def canonical_instructions(self) -> dict[str, str]:
        return {s.sku_id: s.vla_canonical_instruction for s in self.skus}

    @property
    def instruction_to_sku(self) -> dict[str, str]:
        return {s.vla_canonical_instruction: s.sku_id for s in self.skus}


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
    scan_id: str = ""
    stale_reason: str = ""
    extra_mat_counts: dict[str, int] = field(default_factory=dict)
    extra_bin_counts: dict[str, int] = field(default_factory=dict)

    @property
    def on_mat_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {
            "guoren": int(self.guoren),
            "nangua": int(self.nangua),
            "mahua": int(self.mahua),
        }
        for k, v in self.extra_mat_counts.items():
            counts[str(k)] = int(v)
        return counts

    @property
    def bin_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {
            "left": int(self.bin_left),
            "middle": int(self.bin_middle),
            "right": int(self.bin_right),
        }
        for k, v in self.extra_bin_counts.items():
            counts[str(k)] = int(v)
        return counts

    def count_on_mat(self, sku_id: str) -> int:
        if sku_id in ("guoren", "nangua", "mahua"):
            return int(getattr(self, sku_id))
        return int(self.extra_mat_counts.get(sku_id, 0))

    def count_in_bin(self, bin_id: str) -> int:
        legacy_attr = f"bin_{bin_id}"
        if hasattr(self, legacy_attr):
            return int(getattr(self, legacy_attr))
        return int(self.extra_bin_counts.get(bin_id, 0))

    @property
    def total_on_mat(self) -> int:
        extra = sum(int(v) for k, v in self.extra_mat_counts.items() if k not in ("guoren", "nangua", "mahua"))
        return self.guoren + self.nangua + self.mahua + extra

    @property
    def total_sorted(self) -> int:
        extra = sum(int(v) for k, v in self.extra_bin_counts.items() if k not in ("left", "middle", "right"))
        return self.bin_left + self.bin_middle + self.bin_right + extra

    def to_dict(self) -> dict[str, Any]:
        return {
            "guoren": self.guoren,
            "nangua": self.nangua,
            "mahua": self.mahua,
            "bin_left": self.bin_left,
            "bin_middle": self.bin_middle,
            "bin_right": self.bin_right,
            "on_mat_counts": self.on_mat_counts,
            "bin_counts": self.bin_counts,
            "unknown_objects": list(self.unknown_objects),
            "source": self.source,
            "verification_state": self.verification_state,
            "confidence": self.confidence,
            "notes": self.notes,
            "observed_at_iso": self.observed_at_iso,
            "scan_id": self.scan_id,
            "stale_reason": self.stale_reason,
        }


@dataclass(frozen=True)
class VlaCapabilities:
    policy_id: str = "smolvla-sort-en3-96ep-v2"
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
    last_motion_outcome: MotionOutcome = "none"
    inventory_age_s: float | None = None
    active_agent_task: str | None = None
    active_run_id: str | None = None
    orchestrator_vlm_label: str = ""


@dataclass(frozen=True)
class CompiledPromptBundle:
    target: PromptTarget
    language: EffectiveLanguage
    instructions: str
    tools: list[dict[str, Any]]
    asr_language: str
    asr_prompt: str
    fingerprint: str
