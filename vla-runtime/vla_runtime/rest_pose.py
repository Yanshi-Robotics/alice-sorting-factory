"""SO-101 joint constants, calibrated Rest envelope helpers, and optional PassiveRestWatcher."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping

JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)

DEFAULT_REST_POSE_DEG: dict[str, float] = {
    "shoulder_pan.pos": 0.9,
    "shoulder_lift.pos": -103.5,
    "elbow_flex.pos": 93.9,
    "wrist_flex.pos": 74.1,
    "wrist_roll.pos": 14.3,
    "gripper.pos": 1.0,
}


def load_rest_pose_from_profile(profile_path: Path | None) -> dict[str, float]:
    """Load calibrated REST joint angles from the station profile JSON if present."""
    if profile_path is None or not profile_path.is_file():
        return dict(DEFAULT_REST_POSE_DEG)
    try:
        raw = json.loads(profile_path.read_text(encoding="utf-8"))
        rp = raw.get("measured_rest_pose_deg") or {}
        return {k: float(rp.get(k, DEFAULT_REST_POSE_DEG[k])) for k in JOINT_NAMES}
    except Exception:
        return dict(DEFAULT_REST_POSE_DEG)


def load_rollout_defaults(profile_path: Path | None) -> tuple[float, bool]:
    """Return `(default_max_duration_s, stop_on_rest)` from profile JSON."""
    if profile_path is None or not profile_path.is_file():
        return 20.0, True
    try:
        raw = json.loads(profile_path.read_text(encoding="utf-8"))
        rollout = raw.get("rollout") or {}
        max_dur = float(rollout.get("default_max_duration_s", 20.0))
        stop_on_rest = bool(rollout.get("stop_on_rest", True))
        return max_dur, stop_on_rest
    except Exception:
        return 20.0, True


def is_in_rest_envelope(
    joints: Mapping[str, float],
    rest_pose: Mapping[str, float] = DEFAULT_REST_POSE_DEG,
) -> bool:
    """Return True when shoulder/elbow/wrist lie inside the calibrated Rest safety envelope."""
    lift_max = float(rest_pose.get("shoulder_lift.pos", DEFAULT_REST_POSE_DEG["shoulder_lift.pos"])) + 8.5
    elbow_min = float(rest_pose.get("elbow_flex.pos", DEFAULT_REST_POSE_DEG["elbow_flex.pos"])) - 8.9
    wrist_min = float(rest_pose.get("wrist_flex.pos", DEFAULT_REST_POSE_DEG["wrist_flex.pos"])) - 9.1
    return (
        float(joints.get("shoulder_lift.pos", DEFAULT_REST_POSE_DEG["shoulder_lift.pos"])) <= lift_max
        and float(joints.get("elbow_flex.pos", DEFAULT_REST_POSE_DEG["elbow_flex.pos"])) >= elbow_min
        and float(joints.get("wrist_flex.pos", DEFAULT_REST_POSE_DEG["wrist_flex.pos"])) >= wrist_min
    )


def max_arm_rest_delta_deg(
    joints: Mapping[str, float],
    rest_pose: Mapping[str, float] = DEFAULT_REST_POSE_DEG,
) -> float:
    """Return max absolute deviation (deg) across the 5 arm joints (excluding gripper) vs Rest."""
    return round(
        max(
            abs(float(joints.get(k, rest_pose[k])) - float(rest_pose[k]))
            for k in JOINT_NAMES[:-1]
        ),
        2,
    )


class PassiveRestWatcher:
    """Optional passive completion detector: stops ONLY after arm leaves Rest >20 deg and settles back in Rest.

    Never interrupts mid-air (zero grasp-attempt counting, zero non-rest stall heuristics).
    Set `enabled=False` for pure fixed-duration native LeRobot rollout.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        rest_pose: Mapping[str, float] = DEFAULT_REST_POSE_DEG,
        min_run_s: float = 4.5,
        min_excursion_deg: float = 20.0,
        max_vel_deg_s: float = 2.5,
        stable_hold_s: float = 0.6,
    ) -> None:
        self.enabled = bool(enabled)
        self._rest_pose = {k: float(rest_pose.get(k, DEFAULT_REST_POSE_DEG[k])) for k in JOINT_NAMES}
        self._min_run_s = float(min_run_s)
        self._min_excursion_deg = float(min_excursion_deg)
        self._max_vel_deg_s = float(max_vel_deg_s)
        self._stable_hold_s = float(stable_hold_s)
        self.reset()

    def reset(self) -> None:
        self._start_joints: dict[str, float] | None = None
        self._prev_joints: dict[str, float] | None = None
        self._prev_t: float | None = None
        self._max_excursion_deg: float = 0.0
        self._stable_since: float | None = None

    def update(self, elapsed_s: float, joints: Mapping[str, float]) -> bool:
        """Return True ONLY when the arm naturally completed a cycle and settled back in Rest."""
        if not self.enabled:
            return False

        cur = {k: float(joints.get(k, self._rest_pose[k])) for k in JOINT_NAMES}
        if self._start_joints is None:
            self._start_joints = cur
            self._prev_joints = cur
            self._prev_t = elapsed_s
            return False

        excursion = max(abs(cur[k] - self._start_joints[k]) for k in JOINT_NAMES[:-1])
        if excursion > self._max_excursion_deg:
            self._max_excursion_deg = excursion

        dt = max(1e-3, elapsed_s - (self._prev_t or 0.0))
        max_vel = max(abs(cur[k] - (self._prev_joints or cur)[k]) / dt for k in JOINT_NAMES[:-1])
        self._prev_joints = cur
        self._prev_t = elapsed_s

        if (
            elapsed_s >= self._min_run_s
            and self._max_excursion_deg >= self._min_excursion_deg
            and is_in_rest_envelope(cur, self._rest_pose)
            and math.isfinite(max_vel)
            and max_vel <= self._max_vel_deg_s
        ):
            if self._stable_since is None:
                self._stable_since = elapsed_s
            elif (elapsed_s - self._stable_since) >= self._stable_hold_s:
                return True
        else:
            self._stable_since = None
        return False
