"""Pure-Python System-2 WorldState contracts, SO-101 URDF polar FK, workspace zone classifier, and collision/jam detector."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

WorkspaceZone = Literal[
    "ZONE_REST",
    "ZONE_MAT",
    "ZONE_BIN_1",
    "ZONE_BIN_2",
    "ZONE_BIN_3",
    "ZONE_DIVIDER",
    "ZONE_UNKNOWN",
]
OcclusionState = Literal["clear", "arm_over_mat", "hand_intrusion", "camera_offline"]
AnomalyClass = Literal[
    "none",
    "COLLISION_OR_JAM",
    "HAND_INTRUSION",
    "WRONG_SKU_GRASPED",
    "WRONG_BIN_HEADING",
    "DROPPED_OBJECT",
    "STALL_NO_PROGRESS",
    "OPERATOR_CANCEL",
    # Backward-compatible lowercase aliases
    "collision_or_jam",
    "hand_intrusion",
    "wrong_sku",
    "wrong_bin_heading",
    "stall_timeout",
    "operator_cancel",
]


def normalize_anomaly_class(raw: str | None) -> str:
    """Normalize anomaly_class strings to canonical UPPERCASE enum ('none' stays 'none')."""
    clean = str(raw or "none").strip()
    if not clean or clean.lower() == "none":
        return "none"
    mapping = {
        "collision_or_jam": "COLLISION_OR_JAM",
        "hand_intrusion": "HAND_INTRUSION",
        "wrong_sku": "WRONG_SKU_GRASPED",
        "wrong_sku_grasped": "WRONG_SKU_GRASPED",
        "wrong_bin_heading": "WRONG_BIN_HEADING",
        "dropped_object": "DROPPED_OBJECT",
        "stall_timeout": "STALL_NO_PROGRESS",
        "stall_no_progress": "STALL_NO_PROGRESS",
        "operator_cancel": "OPERATOR_CANCEL",
    }
    return mapping.get(clean.lower(), clean.upper())
PickVerdict = Literal["verified_success", "still_on_mat", "wrong_bin", "indeterminate"]

DEFAULT_REST_POSE_DEG: dict[str, float] = {
    "shoulder_pan.pos": 0.9,
    "shoulder_lift.pos": -103.5,
    "elbow_flex.pos": 93.9,
    "wrist_flex.pos": 74.1,
    "wrist_roll.pos": 14.3,
    "gripper.pos": 1.0,
}

DEFAULT_WORKSPACE_ZONES: dict[str, Any] = {
    "rest_max_r_mm": 170.0,
    "mat_r_mm": (185.0, 315.0),
    "mat_pan_deg": (-28.0, 28.0),
    "mat_safe_drop_z_mm": 35.0,
    "bin_min_r_mm": 340.0,
    "bin_pan_bands_deg": {
        "left": (4.0, 22.0),
        "middle": (-11.0, 3.99),
        "right": (-30.0, -11.01),
    },
    "bin_wall_clearance_z_mm": 180.0,
}

# ---------------------------------------------------------------------------
# Exact pure-Python SO-101 URDF FK (so101_new_calib.urdf) — zero numpy dep.
# ---------------------------------------------------------------------------
_Mat4 = tuple[tuple[float, float, float, float], ...]


def _mm4(a: _Mat4, b: _Mat4) -> _Mat4:
    return tuple(
        tuple(
            a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c]
            for c in range(4)
        )
        for r in range(4)
    )


def _tf4(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> _Mat4:
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    # Rz(y) @ Ry(p) @ Rx(r)
    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr
    return (
        (r00, r01, r02, xyz[0]),
        (r10, r11, r12, xyz[1]),
        (r20, r21, r22, xyz[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


def _rot_z4(theta_rad: float) -> _Mat4:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return (
        (c, -s, 0.0, 0.0),
        (s, c, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


_SO101_T_BASE_SH = _tf4((0.0388353, 0.0, 0.0624), (math.pi, 0.0, -math.pi))
_SO101_T_SH_UP = _tf4((-0.0303992, -0.0182778, -0.0542), (-math.pi / 2.0, -math.pi / 2.0, 0.0))
_SO101_T_UP_LO = _tf4((-0.11257, -0.028, 0.0), (0.0, 0.0, math.pi / 2.0))
_SO101_T_LO_WR = _tf4((-0.1349, 0.0052, 0.0), (0.0, 0.0, -math.pi / 2.0))
_SO101_T_WR_GR = _tf4((0.0, -0.0611, 0.0181), (math.pi / 2.0, 0.0486795, math.pi))
_SO101_T_GR_TIP = _tf4((-0.0079, -0.000218121, -0.0981274), (0.0, math.pi, 0.0))
_SO101_BASE_BOTTOM_Z_M = -0.0024


def compute_so101_tip_mm(joints_deg: Mapping[str, float]) -> tuple[float, float]:
    """Return `(radius_mm, z_above_board_mm)` of `gripper_frame_link` from exact SO-101 URDF FK."""
    pan = math.radians(float(joints_deg.get("shoulder_pan.pos", DEFAULT_REST_POSE_DEG["shoulder_pan.pos"])))
    lift = math.radians(float(joints_deg.get("shoulder_lift.pos", DEFAULT_REST_POSE_DEG["shoulder_lift.pos"])))
    elbow = math.radians(float(joints_deg.get("elbow_flex.pos", DEFAULT_REST_POSE_DEG["elbow_flex.pos"])))
    wflex = math.radians(float(joints_deg.get("wrist_flex.pos", DEFAULT_REST_POSE_DEG["wrist_flex.pos"])))
    wroll = math.radians(float(joints_deg.get("wrist_roll.pos", DEFAULT_REST_POSE_DEG["wrist_roll.pos"])))
    t = _mm4(_SO101_T_BASE_SH, _rot_z4(pan))
    t = _mm4(_mm4(t, _SO101_T_SH_UP), _rot_z4(lift))
    t = _mm4(_mm4(t, _SO101_T_UP_LO), _rot_z4(elbow))
    t = _mm4(_mm4(t, _SO101_T_LO_WR), _rot_z4(wflex))
    t = _mm4(_mm4(t, _SO101_T_WR_GR), _rot_z4(wroll))
    t = _mm4(t, _SO101_T_GR_TIP)
    px, py, pz = t[0][3], t[1][3], t[2][3]
    return round(math.hypot(px, py) * 1000.0, 2), round((pz - _SO101_BASE_BOTTOM_Z_M) * 1000.0, 2)


def classify_so101_workspace_zone(
    joints_deg: Mapping[str, float],
    zone_cfg: Mapping[str, Any] | None = None,
) -> tuple[WorkspaceZone, float, float]:
    """Classify the SO-101 gripper tip into calibrated polar workspace zones."""
    cfg = zone_cfg or DEFAULT_WORKSPACE_ZONES
    r_mm, z_mm = compute_so101_tip_mm(joints_deg)
    pan_deg = float(joints_deg.get("shoulder_pan.pos", DEFAULT_REST_POSE_DEG["shoulder_pan.pos"]))

    rest_max_r = float(cfg.get("rest_max_r_mm", 170.0))
    if r_mm <= rest_max_r:
        return "ZONE_REST", r_mm, z_mm

    mat_r = cfg.get("mat_r_mm", (185.0, 315.0))
    mat_pan = cfg.get("mat_pan_deg", (-28.0, 28.0))
    if float(mat_r[0]) <= r_mm <= float(mat_r[1]) and float(mat_pan[0]) <= pan_deg <= float(mat_pan[1]):
        return "ZONE_MAT", r_mm, z_mm

    bin_min_r = float(cfg.get("bin_min_r_mm", 340.0))
    if r_mm >= bin_min_r:
        bands = cfg.get("bin_pan_bands_deg") or DEFAULT_WORKSPACE_ZONES["bin_pan_bands_deg"]
        left_b = bands.get("left", (4.0, 22.0))
        mid_b = bands.get("middle", (-11.0, 3.99))
        right_b = bands.get("right", (-30.0, -11.01))
        if float(left_b[0]) <= pan_deg <= float(left_b[1]):
            return "ZONE_BIN_1", r_mm, z_mm
        if float(mid_b[0]) <= pan_deg <= float(mid_b[1]):
            return "ZONE_BIN_2", r_mm, z_mm
        if float(right_b[0]) <= pan_deg <= float(right_b[1]):
            return "ZONE_BIN_3", r_mm, z_mm
        return "ZONE_DIVIDER", r_mm, z_mm

    if float(mat_r[1]) < r_mm < bin_min_r:
        return "ZONE_DIVIDER", r_mm, z_mm

    return "ZONE_UNKNOWN", r_mm, z_mm


ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
)

PRIMARY_ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
)


def detect_collision_or_jam(
    joints_deg: Mapping[str, float],
    *,
    commanded_deg: Mapping[str, float] | None = None,
    joint_loads_pct: Mapping[str, float] | None = None,
    joint_currents_ma: Mapping[str, float] | None = None,
    tracking_err_threshold_deg: float = 38.0,
    load_threshold_pct: float = 85.0,
    current_threshold_ma: float = 1400.0,
    tracking_err_min_load_pct: float = 35.0,
    check_wrist_tracking: bool = False,
) -> tuple[bool, str]:
    """Deterministic hardware-level collision / mechanical jam detector for arm joints 1..5.

    - Primary load-bearing joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`) guard tracking stalls.
    - Light wrist rotation (`wrist_roll`) fast flips with low motor load NEVER false-trigger L1 collision
      unless `check_wrist_tracking=True` (paranoid level) or motor load/current itself exceeds hard limits.
    """
    if joint_loads_pct:
        for j in ARM_JOINT_NAMES:
            val = abs(float(joint_loads_pct.get(j, 0.0)))
            if val >= load_threshold_pct:
                return True, f"arm_overload:{j}={val:.1f}%>=threshold({load_threshold_pct:.0f}%)"
    if joint_currents_ma:
        for j in ARM_JOINT_NAMES:
            val = abs(float(joint_currents_ma.get(j, 0.0)))
            if val >= current_threshold_ma:
                return True, f"arm_overcurrent:{j}={val:.0f}mA>=threshold({current_threshold_ma:.0f}mA)"
    if commanded_deg and tracking_err_threshold_deg < 360.0:
        checked_joints = ARM_JOINT_NAMES if check_wrist_tracking else PRIMARY_ARM_JOINT_NAMES
        has_load_telemetry = bool(joint_loads_pct)
        for j in checked_joints:
            if j in joints_deg and j in commanded_deg:
                err = abs(float(joints_deg[j]) - float(commanded_deg[j]))
                if err >= tracking_err_threshold_deg:
                    if has_load_telemetry:
                        j_load = abs(float((joint_loads_pct or {}).get(j, 0.0)))
                        if j_load < tracking_err_min_load_pct:
                            continue
                    return True, f"arm_tracking_stall:{j}_err={err:.1f}deg>=threshold({tracking_err_threshold_deg:.0f}deg)"
    return False, ""


@dataclass(frozen=True)
class WorldEvent:
    event_id: str
    seq: int
    world_version: int
    event_type: str
    severity: Literal["info", "warning", "critical"] = "info"
    anomaly_class: AnomalyClass = "none"
    timestamp_iso: str = ""
    t_mono: float = 0.0
    detail: str = ""
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "seq": self.seq,
            "world_version": self.world_version,
            "event_type": self.event_type,
            "severity": self.severity,
            "anomaly_class": self.anomaly_class,
            "timestamp_iso": self.timestamp_iso,
            "detail": self.detail,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class WorkspaceSentinelMetrics:
    mat_diff_score: float = 0.0
    mat_motion_energy: float = 0.0
    hand_skin_ratio: float = 0.0
    human_intrusion: bool = False
    occlusion_state: OcclusionState = "clear"
    stable_for_s: float = 0.0
    sentinel_hz: float = 0.0
    frame_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mat_diff_score": round(self.mat_diff_score, 4),
            "mat_motion_energy": round(self.mat_motion_energy, 4),
            "hand_skin_ratio": round(self.hand_skin_ratio, 4),
            "human_intrusion": self.human_intrusion,
            "occlusion_state": self.occlusion_state,
            "stable_for_s": round(self.stable_for_s, 2),
            "sentinel_hz": round(self.sentinel_hz, 2),
            "frame_latency_ms": round(self.frame_latency_ms, 2),
        }


@dataclass(frozen=True)
class PickVerificationDelta:
    expected_sku: str
    pre_mat_count: int
    post_mat_count: int
    pre_bin_count: int
    post_bin_count: int
    verdict: PickVerdict = "indeterminate"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_sku": self.expected_sku,
            "pre_mat_count": self.pre_mat_count,
            "post_mat_count": self.post_mat_count,
            "pre_bin_count": self.pre_bin_count,
            "post_bin_count": self.post_bin_count,
            "verdict": self.verdict,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ActiveSkillState:
    active: bool = False
    skill_id: str = ""
    sku_id: str | None = None
    phase: str = "idle"
    elapsed_s: float = 0.0
    excursion_deg: float = 0.0
    workspace_zone: WorkspaceZone = "ZONE_REST"
    tip_r_mm: float = 147.0
    tip_z_mm: float = 0.5
    gripper_loaded_est: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "skill_id": self.skill_id,
            "sku_id": self.sku_id,
            "phase": self.phase,
            "elapsed_s": round(self.elapsed_s, 2),
            "excursion_deg": round(self.excursion_deg, 2),
            "workspace_zone": self.workspace_zone,
            "tip_r_mm": round(self.tip_r_mm, 1),
            "tip_z_mm": round(self.tip_z_mm, 1),
            "gripper_loaded_est": self.gripper_loaded_est,
        }
