"""SO-101 joint constants, calibrated Rest envelope helpers, and optional PassiveRestWatcher."""
from __future__ import annotations

from collections import deque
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


def is_in_return_rest_envelope(
    joints: Mapping[str, float],
    rest_pose: Mapping[str, float] = DEFAULT_REST_POSE_DEG,
    *,
    slack_deg: float = 5.0,
) -> bool:
    """Slightly relaxed Rest return envelope for passive rollout completion detection.

    Physical VLA policies often park 7-12 deg from nominal Rest while still fully folded back
    clear of the green mat (>80 deg away from any grasp/carry pose).
    """
    extra = max(0.0, float(slack_deg))
    lift_max = float(rest_pose.get("shoulder_lift.pos", DEFAULT_REST_POSE_DEG["shoulder_lift.pos"])) + 8.5 + extra
    elbow_min = float(rest_pose.get("elbow_flex.pos", DEFAULT_REST_POSE_DEG["elbow_flex.pos"])) - 8.9 - extra
    wrist_min = float(rest_pose.get("wrist_flex.pos", DEFAULT_REST_POSE_DEG["wrist_flex.pos"])) - 9.1 - extra
    return (
        float(joints.get("shoulder_lift.pos", DEFAULT_REST_POSE_DEG["shoulder_lift.pos"])) <= lift_max
        and float(joints.get("elbow_flex.pos", DEFAULT_REST_POSE_DEG["elbow_flex.pos"])) >= elbow_min
        and float(joints.get("wrist_flex.pos", DEFAULT_REST_POSE_DEG["wrist_flex.pos"])) >= wrist_min
    )


class PassiveRestWatcher:
    """Optional passive completion detector: stops ONLY after arm leaves Rest >20 deg and settles back in Rest.

    Never interrupts mid-air (zero grasp-attempt counting, zero non-rest stall heuristics).
    Uses a 0.20s windowed velocity baseline so 1-3 tick STS3215 encoder quantization jitter at 30 Hz
    cannot falsely reset stability and leak the current rollout into the next snack.
    Set `enabled=False` for pure fixed-duration native LeRobot rollout.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        rest_pose: Mapping[str, float] = DEFAULT_REST_POSE_DEG,
        min_run_s: float = 4.5,
        min_excursion_deg: float = 20.0,
        max_vel_deg_s: float = 6.0,
        vel_window_s: float = 0.20,
        stable_hold_s: float = 0.6,
        rest_slack_deg: float = 5.0,
    ) -> None:
        self.enabled = bool(enabled)
        self._rest_pose = {k: float(rest_pose.get(k, DEFAULT_REST_POSE_DEG[k])) for k in JOINT_NAMES}
        self._min_run_s = float(min_run_s)
        self._min_excursion_deg = float(min_excursion_deg)
        self._max_vel_deg_s = float(max_vel_deg_s)
        self._vel_window_s = max(0.05, float(vel_window_s))
        self._stable_hold_s = float(stable_hold_s)
        self._rest_slack_deg = max(0.0, float(rest_slack_deg))
        self.reset()

    def reset(self) -> None:
        self._start_joints: dict[str, float] | None = None
        self._history: deque[tuple[float, dict[str, float]]] = deque(maxlen=64)
        self._max_excursion_deg: float = 0.0
        self._stable_since: float | None = None
        self._entered_rest_after_excursion: bool = False
        self._min_rest_delta_after_excursion_deg: float | None = None
        self._peak_rest_hold_s: float = 0.0
        self._triggered: bool = False

    def diagnostics(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "max_excursion_deg": round(self._max_excursion_deg, 2),
            "entered_rest_after_excursion": self._entered_rest_after_excursion,
            "min_rest_delta_after_excursion_deg": (
                round(self._min_rest_delta_after_excursion_deg, 2)
                if self._min_rest_delta_after_excursion_deg is not None
                else None
            ),
            "peak_rest_hold_s": round(self._peak_rest_hold_s, 3),
            "stable_hold_target_s": self._stable_hold_s,
            "triggered": self._triggered,
        }

    def update(self, elapsed_s: float, joints: Mapping[str, float]) -> bool:
        """Return True ONLY when the arm naturally completed a cycle and settled back in Rest."""
        if not self.enabled:
            return False

        cur = {k: float(joints.get(k, self._rest_pose[k])) for k in JOINT_NAMES}
        if self._start_joints is None:
            self._start_joints = cur
            self._history.append((elapsed_s, cur))
            return False

        excursion = max(abs(cur[k] - self._start_joints[k]) for k in JOINT_NAMES[:-1])
        if excursion > self._max_excursion_deg:
            self._max_excursion_deg = excursion

        # Pick a reference sample at least `vel_window_s` ago (or oldest available if sparse)
        # so high-rate 30 Hz encoder quantization noise does not amplify into false velocity spikes.
        ref_t, ref_j = self._history[0]
        for ht, hj in reversed(self._history):
            ref_t, ref_j = ht, hj
            if (elapsed_s - ht) >= self._vel_window_s:
                break
        dt = max(1e-3, elapsed_s - ref_t)
        max_vel = max(abs(cur[k] - ref_j[k]) / dt for k in JOINT_NAMES[:-1])
        self._history.append((elapsed_s, cur))
        # Prune samples older than 1.5s to keep deque compact
        while len(self._history) > 2 and (elapsed_s - self._history[0][0]) > 1.5:
            self._history.popleft()

        in_return_rest = is_in_return_rest_envelope(cur, self._rest_pose, slack_deg=self._rest_slack_deg)
        if elapsed_s >= self._min_run_s and self._max_excursion_deg >= self._min_excursion_deg:
            rest_delta = max_arm_rest_delta_deg(cur, self._rest_pose)
            if self._min_rest_delta_after_excursion_deg is None or rest_delta < self._min_rest_delta_after_excursion_deg:
                self._min_rest_delta_after_excursion_deg = rest_delta
            if in_return_rest:
                self._entered_rest_after_excursion = True

        if (
            elapsed_s >= self._min_run_s
            and self._max_excursion_deg >= self._min_excursion_deg
            and in_return_rest
            and math.isfinite(max_vel)
            and max_vel <= self._max_vel_deg_s
        ):
            if self._stable_since is None:
                self._stable_since = elapsed_s
            else:
                held = elapsed_s - self._stable_since
                if held > self._peak_rest_hold_s:
                    self._peak_rest_hold_s = held
                if held >= self._stable_hold_s:
                    self._triggered = True
                    return True
        else:
            self._stable_since = None
        return False
