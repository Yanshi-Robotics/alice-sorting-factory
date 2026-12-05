"""Core contracts and typed snapshots for alice-sorting-factory System-2 harness."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LanguageMode = Literal["zh-CN", "en-US", "auto"]
EffectiveLanguage = Literal["zh-CN", "en-US"]
LanguageDriftPolicy = Literal["soft", "hard"]
MemoryMode = Literal["stateless_logs", "rolling_compact", "full_with_auto_compact"]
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
    world_version: int = 0
    occlusion_state: str = "clear"
    workspace_zone: str = "ZONE_REST"
    human_intrusion: bool = False
    collision_locked: bool = False
    collision_reason: str = ""
    recent_events: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class CompiledPromptBundle:
    target: PromptTarget
    language: EffectiveLanguage
    instructions: str
    tools: list[dict[str, Any]]
    asr_language: str
    asr_prompt: str
    fingerprint: str
    static_instructions: str = ""
    live_state_block: str = ""
    rule_reminder: str = ""


# ---------------------------------------------------------------------------
# Multi-Policy V2 Selection, Hot-Switching & Debug Direct Comparison Contracts
# ---------------------------------------------------------------------------

CompareSource = Literal["live_cameras", "v2_dev_sample", "inline"]


class PolicySelectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(..., min_length=1)
    n_action_steps: int | None = Field(default=None, ge=1, le=50)


class PolicySwitchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(..., min_length=1)
    n_action_steps: int | None = Field(default=None, ge=1, le=50)


class PolicySwitchResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool
    mode: Literal["config_updated", "hot_switched", "rejected", "error"]
    policy_id: str
    policy_family: PolicyFamily
    checkpoint_path: str = ""
    n_action_steps: int = 30
    chunk_size: int = 50
    vram_used_gb: float = 0.0
    load_time_s: float = 0.0
    inference_precision: str = ""
    torque_held: bool = False
    worker_state: str = "disconnected"
    error: str | None = None
    snapshot: dict[str, Any] | None = None


class PolicyCompareObservation(BaseModel):
    model_config = ConfigDict(extra="allow")

    source: CompareSource = "inline"
    task: str
    state_deg: list[float] = Field(default_factory=list)
    top_jpg_b64: str = ""
    wrist_jpg_b64: str = ""
    sample_idx: int | None = None
    episode_index: int | None = None
    progress: float | None = None
    gt_chunk: list[list[float]] | None = None


class PolicyCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_ids: list[str] = Field(
        default_factory=lambda: [
            "smolvla-sort-en3-96ep-v2",
            "pi05-sort-en3-96ep-v2",
            "groot-sort-en3-96ep-v2",
        ],
        min_length=1,
        max_length=6,
    )
    source: CompareSource = "live_cameras"
    task: str = "Put the brown macadamia snack into the left box."
    sample_idx: int = Field(default=0, ge=0)
    include_language_probe: bool = True
    seed: int = Field(default=42, ge=0)
    mock_mode: bool = False
    state_deg: list[float] | None = None
    top_jpg_b64: str | None = None
    wrist_jpg_b64: str | None = None


class PolicyCompareLanguageProbeResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    window: str = "[16:40]"
    head_window: str = "[0:15]"
    tail_pan_by_prompt: dict[str, float] = Field(default_factory=dict)
    head_pan_by_prompt: dict[str, float] = Field(default_factory=dict)
    pan_spread_deg: float = 0.0
    pan_monotonic_strict: bool = False
    pan_physical_left_gt_mid_gt_right: bool = False
    l1_lr_deg: float = 0.0
    pairwise_pan_tail_deg: dict[str, float] = Field(default_factory=dict)
    pairwise_l1_tail_deg: dict[str, float] = Field(default_factory=dict)
    language_gate_passed: bool = False


class PolicyCompareModelResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    policy_id: str
    label: str = ""
    policy_family: PolicyFamily
    ok: bool
    error: str | None = None
    load_ms: float = 0.0
    infer_ms: float = 0.0
    peak_vram_gib: float = 0.0
    chunk_horizon: int = 0
    inference_precision: str = ""
    t0: list[float] = Field(default_factory=list)
    h15_traj: list[list[float]] = Field(default_factory=list)
    h40_traj: list[list[float]] = Field(default_factory=list)
    language_probe: PolicyCompareLanguageProbeResult | None = None
    gt_metrics: dict[str, Any] | None = None
    offline_v2_metrics: dict[str, Any] | None = None


class PolicyComparePairwiseDelta(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_a: str
    model_b: str
    t0_mae_deg: float
    t0_arm5_mae_deg: float
    t0_per_joint_abs_diff: list[float] = Field(default_factory=list)
    h15_mae_deg: float
    h15_arm5_mae_deg: float
    h15_gripper_mae_pct: float = 0.0


class PolicyCompareResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool
    compare_id: str
    created_at_iso: str
    source: CompareSource
    task: str
    seed: int = 42
    sequential_16gb_mode: bool = True
    mock_mode: bool = False
    receipt_path: str | None = None
    observation: PolicyCompareObservation
    results: list[PolicyCompareModelResult] = Field(default_factory=list)
    pairwise_deltas: list[PolicyComparePairwiseDelta] = Field(default_factory=list)
    error: str | None = None
