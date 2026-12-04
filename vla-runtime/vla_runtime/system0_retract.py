"""System 0: Minimal 3-waypoint anti-scrape Return-to-Rest controller (zero FK engine, closed-loop shoulder barrier).

Shares the live SO101HardwareDriver / SimulatedSortDriver handle with System 1 (VLA):
- Torque_Enable stays 1 continuously (0 ms torque drop).
- Waypoint 0 (optional release): if extended forward with closed gripper, open gently then close to rest gripper.
- Waypoint 1 (pan-locked lift & wrist tuck): raise to safe clearance (z=+207 mm forward or z>=+98 mm folded) with pan frozen.
- Waypoint 2 (hover over REST with wrist tucked UP at +25 deg, z=+98 mm): wait briefly for physical shoulder/elbow
  convergence (pure joint-angle arithmetic, zero URDF matrix engine) before lowering wrist, preventing servo-lag scrape.
- Waypoint 3 (soft wrist touchdown): lower wrist_flex from +25 deg to REST (+74.1 deg).
- Every tick responds in <35 ms to E-Stop, Cancel, new VLA task preemption, or shutdown.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

import numpy as np

from .frame_relay import SharedFrameRelay
from .rest_pose import DEFAULT_REST_POSE_DEG, JOINT_NAMES
from .so101_driver import RobotDriverProtocol

ReleaseMode = Literal["auto", "none", "open_and_lift", "carry_to_mat_and_release"]

DEFAULT_MAT_SAFE_DROP_POSE_DEG: dict[str, float] = {
    "shoulder_pan.pos": 0.0,
    "shoulder_lift.pos": -16.0,
    "elbow_flex.pos": 36.0,
    "wrist_flex.pos": 64.0,
    "wrist_roll.pos": 14.3,
    "gripper.pos": 62.0,
}


@dataclass(frozen=True)
class System0RetractConfig:
    rest_pose_deg: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_REST_POSE_DEG))
    mat_safe_drop_pose_deg: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MAT_SAFE_DROP_POSE_DEG))
    clearance_lift_deg: float = -35.0
    clearance_elbow_deg: float = 25.0
    tucked_wrist_flex_deg: float = 25.0
    folded_shoulder_lift_threshold_deg: float = -50.0
    control_hz: float = 30.0
    max_step_deg_per_tick: float = 1.2  # 36 deg/s at 30 Hz
    release_before_lift: bool = True
    release_gripper_open_deg: float = 62.0
    release_gripper_closed_threshold_deg: float = 35.0
    release_hold_ticks: int = 12
    near_rest_arm_tol_deg: float = 5.0
    goal_tol_deg: float = 1.5
    shoulder_settle_tol_deg: float = 4.0
    shoulder_abort_tol_deg: float = 6.0
    elbow_settle_tol_deg: float = 6.0
    settle_max_ticks: int = 30
    max_total_ticks: int = 720
    hand_wait_timeout_s: float = 8.0
    real_time_sleep: bool = True

    @classmethod
    def from_profile_json(
        cls,
        path: Path | None,
        *,
        control_hz: float = 30.0,
        real_time_sleep: bool = True,
    ) -> "System0RetractConfig":
        if path is None or not path.is_file():
            return cls(control_hz=control_hz, real_time_sleep=real_time_sleep)
        raw = json.loads(path.read_text(encoding="utf-8"))
        rp_raw = raw.get("measured_rest_pose_deg") or DEFAULT_REST_POSE_DEG
        rp = {k: float(rp_raw.get(k, DEFAULT_REST_POSE_DEG[k])) for k in JOINT_NAMES}
        ms_raw = raw.get("mat_safe_drop_pose_deg") or DEFAULT_MAT_SAFE_DROP_POSE_DEG
        ms = {k: float(ms_raw.get(k, DEFAULT_MAT_SAFE_DROP_POSE_DEG[k])) for k in JOINT_NAMES}
        r = raw.get("retract") or raw.get("system0_retract") or {}
        tucked = float(r.get("tucked_wrist_flex_deg", r.get("pre_rest_wrist_flex_deg", 25.0)))
        return cls(
            rest_pose_deg=rp,
            mat_safe_drop_pose_deg=ms,
            clearance_lift_deg=float(r.get("clearance_lift_deg", -35.0)),
            clearance_elbow_deg=float(r.get("clearance_elbow_deg", 25.0)),
            tucked_wrist_flex_deg=tucked,
            folded_shoulder_lift_threshold_deg=float(r.get("folded_shoulder_lift_threshold_deg", -50.0)),
            control_hz=float(control_hz),
            max_step_deg_per_tick=float(r.get("max_step_deg_per_tick", 1.2)),
            release_before_lift=bool(r.get("release_before_lift", True)),
            release_gripper_open_deg=float(r.get("release_gripper_open_deg", 62.0)),
            release_gripper_closed_threshold_deg=float(r.get("release_gripper_closed_threshold_deg", 35.0)),
            release_hold_ticks=int(r.get("release_hold_ticks", 12)),
            near_rest_arm_tol_deg=float(r.get("near_rest_arm_tol_deg", 5.0)),
            goal_tol_deg=float(r.get("goal_tol_deg", 1.5)),
            real_time_sleep=real_time_sleep,
        )


@dataclass
class System0RetractResult:
    reached_rest: bool
    reason: str
    phases_executed: list[str] = field(default_factory=list)
    ticks: int = 0
    elapsed_s: float = 0.0
    max_observed_step_deg: float = 0.0
    final_joints_deg: dict[str, float] = field(default_factory=dict)
    max_rest_error_deg: float = 0.0
    gripper_rest_error_deg: float = 0.0
    release_mode_executed: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return {
            "reached_rest": self.reached_rest,
            "reason": self.reason,
            "phases_executed": list(self.phases_executed),
            "ticks": self.ticks,
            "elapsed_s": self.elapsed_s,
            "max_observed_step_deg": self.max_observed_step_deg,
            "final_joints_deg": dict(self.final_joints_deg),
            "max_rest_error_deg": self.max_rest_error_deg,
            "gripper_rest_error_deg": self.gripper_rest_error_deg,
            "release_mode_executed": self.release_mode_executed,
        }


def _arm_max_diff(a: Mapping[str, float], b: Mapping[str, float], *, include_gripper: bool = False) -> float:
    keys = JOINT_NAMES if include_gripper else JOINT_NAMES[:-1]
    return max(abs(float(a[k]) - float(b[k])) for k in keys)


def _proportional_step(cur: Mapping[str, float], goal: Mapping[str, float], max_step: float) -> tuple[dict[str, float], float]:
    """Synchronized proportional interpolation so all joints arrive together and never desync into the board."""
    deltas = {k: float(goal[k]) - float(cur[k]) for k in JOINT_NAMES}
    peak = max(abs(d) for d in deltas.values())
    if peak <= 1e-9:
        return {k: float(cur[k]) for k in JOINT_NAMES}, 0.0
    lim = max(1e-6, float(max_step))
    scale = min(1.0, lim / peak)
    return {k: float(cur[k]) + deltas[k] * scale for k in JOINT_NAMES}, min(peak, lim)


class System0RetractController:
    """3-waypoint anti-scrape Return-to-Rest controller with 10-line closed-loop shoulder-settle barrier."""

    def __init__(self, cfg: System0RetractConfig | None = None) -> None:
        self.cfg = cfg or System0RetractConfig()

    def execute(
        self,
        driver: RobotDriverProtocol,
        *,
        estop_event: threading.Event | None = None,
        wakeup_event: threading.Event | None = None,
        estop_check_fn: Callable[[], bool] | None = None,
        abort_check_fn: Callable[[], bool] | None = None,
        preempt_check_fn: Callable[[], str | None] | None = None,
        relay: SharedFrameRelay | None = None,
        on_tick: Callable[[str, dict[str, float], int], None] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        release_mode: ReleaseMode = "auto",
        is_hand_present_fn: Callable[[], bool] | None = None,
        hand_wait_timeout_s: float | None = None,
    ) -> System0RetractResult:
        cfg = self.cfg
        dt = 1.0 / max(cfg.control_hz, 1.0)
        t0 = clock_fn()
        rest = dict(cfg.rest_pose_deg)
        mat_drop = dict(cfg.mat_safe_drop_pose_deg)
        tucked_wrist = min(rest["wrist_flex.pos"], cfg.tucked_wrist_flex_deg)
        eff_release_mode: ReleaseMode = (
            release_mode
            if release_mode in ("auto", "none", "open_and_lift", "carry_to_mat_and_release")
            else "auto"
        )
        eff_hand_timeout = float(cfg.hand_wait_timeout_s if hand_wait_timeout_s is None else hand_wait_timeout_s)

        obs0 = driver.get_observation()
        self._publish_relay(relay, obs0)
        q_present = {k: float(obs0.get(k, rest[k])) for k in JOINT_NAMES}
        q_cmd = dict(q_present)

        phases: list[str] = []
        ticks = 0
        max_step = 0.0
        preempt_reason: str | None = None

        def _check_preempt() -> bool:
            nonlocal preempt_reason
            if abort_check_fn is not None and abort_check_fn():
                preempt_reason = "shutdown_aborted"
                return True
            if (estop_check_fn is not None and estop_check_fn()) or (estop_event is not None and estop_event.is_set()):
                preempt_reason = "estop_preempted"
                driver.hold_current_position()
                return True
            if preempt_check_fn is not None:
                reason = preempt_check_fn()
                if reason:
                    preempt_reason = reason
                    if reason in ("estop_preempted", "cancelled"):
                        driver.hold_current_position()
                    return True
            return False

        def _read_present() -> dict[str, float]:
            nonlocal q_present
            try:
                obs = driver.get_observation()
                self._publish_relay(relay, obs)
                q_present = {k: float(obs.get(k, q_present[k])) for k in JOINT_NAMES}
            except Exception:
                pass
            return dict(q_present)

        def _sleep_rem(rem: float) -> None:
            if not cfg.real_time_sleep or rem <= 0:
                return
            gate = wakeup_event or estop_event
            if gate is not None:
                gate.wait(timeout=rem)
            else:
                time.sleep(rem)

        def _drive(phase: str, goal: Mapping[str, float], *, hold_ticks: int = 0, tol: float | None = None) -> bool:
            nonlocal q_cmd, ticks, max_step
            if not phases or phases[-1] != phase:
                phases.append(phase)
            eff_tol = cfg.goal_tol_deg if tol is None else float(tol)
            p_t0 = clock_fn()
            p_i = 0
            while ticks < cfg.max_total_ticks:
                if _check_preempt():
                    return False
                nxt, step = _proportional_step(q_cmd, goal, cfg.max_step_deg_per_tick)
                max_step = max(max_step, step)
                driver.send_action(nxt)
                q_cmd = nxt
                ticks += 1
                p_i += 1
                if relay is not None and ticks % 2 == 0:
                    _read_present()
                if on_tick is not None:
                    on_tick(phase, dict(q_cmd), ticks)
                if _arm_max_diff(q_cmd, goal, include_gripper=True) <= eff_tol:
                    break
                rem = (p_t0 + p_i * dt) - clock_fn()
                if rem > 0:
                    _sleep_rem(rem)
                else:
                    p_t0, p_i = clock_fn(), 0
            h_t0 = clock_fn()
            for hi in range(1, hold_ticks + 1):
                if ticks >= cfg.max_total_ticks or _check_preempt():
                    return False
                driver.send_action(q_cmd)
                ticks += 1
                if on_tick is not None:
                    on_tick(phase, dict(q_cmd), ticks)
                _sleep_rem((h_t0 + hi * dt) - clock_fn())
            return True

        def _wait_settle(phase: str, goal: Mapping[str, float], ready_fn: Callable[[Mapping[str, float]], bool], budget: int) -> tuple[bool, bool]:
            nonlocal ticks
            if _check_preempt():
                return False, False
            if ready_fn(_read_present()):
                return True, True
            s_t0 = clock_fn()
            for idx in range(1, max(1, budget) + 1):
                if ticks >= cfg.max_total_ticks or _check_preempt():
                    return False, False
                driver.send_action(goal)
                ticks += 1
                cur_p = _read_present()
                if on_tick is not None:
                    on_tick(phase, dict(cur_p), ticks)
                if ready_fn(cur_p):
                    return True, True
                _sleep_rem((s_t0 + idx * dt) - clock_fn())
            return True, ready_fn(_read_present())

        def _done(reached: bool, reason: str, q_end: Mapping[str, float]) -> System0RetractResult:
            return System0RetractResult(
                reached_rest=reached,
                reason=reason,
                phases_executed=list(phases),
                ticks=ticks,
                elapsed_s=round(clock_fn() - t0, 4),
                max_observed_step_deg=round(max_step, 4),
                final_joints_deg={k: round(float(q_end[k]), 3) for k in JOINT_NAMES},
                max_rest_error_deg=round(_arm_max_diff(q_end, rest, include_gripper=False), 3),
                gripper_rest_error_deg=round(abs(float(q_end["gripper.pos"]) - float(rest["gripper.pos"])), 3),
                release_mode_executed=eff_release_mode,
            )

        def _wait_hand_clear() -> tuple[bool, bool]:
            """Wait safely at clearance height until workspace hand clears (or timeout -> human help)."""
            nonlocal ticks
            if is_hand_present_fn is None or not is_hand_present_fn():
                return True, True
            if not phases or phases[-1] != "s1_wait_hand_clear":
                phases.append("s1_wait_hand_clear")
            w_t0 = clock_fn()
            wait_ticks = 0
            max_wait_ticks = max(1, int(round(eff_hand_timeout * max(cfg.control_hz, 1.0))))
            while ticks < cfg.max_total_ticks:
                if _check_preempt():
                    return False, False
                if not is_hand_present_fn():
                    return True, True
                elapsed_wait = clock_fn() - w_t0
                if elapsed_wait >= eff_hand_timeout or (not cfg.real_time_sleep and wait_ticks >= max_wait_ticks):
                    return True, False
                driver.send_action(q_cmd)
                ticks += 1
                wait_ticks += 1
                if on_tick is not None:
                    on_tick("s1_wait_hand_clear", dict(q_cmd), ticks)
                _sleep_rem((w_t0 + wait_ticks * dt) - clock_fn())
            return True, False

        away = _arm_max_diff(q_cmd, rest, include_gripper=False) > cfg.near_rest_arm_tol_deg
        is_forward = q_cmd["shoulder_lift.pos"] > cfg.folded_shoulder_lift_threshold_deg
        jaws_held_open_for_lift = False

        # Waypoint 0: Zone-aware Safe Release (v2.0.0 — zero re-grab during s2_lift!)
        if away and eff_release_mode == "carry_to_mat_and_release":
            # 1. Lift closed above bin walls (z ≈ +207 mm >= +180 mm) with pan frozen
            held_grip = float(q_cmd["gripper.pos"])
            carry_lift = {
                "shoulder_pan.pos": q_cmd["shoulder_pan.pos"],
                "shoulder_lift.pos": cfg.clearance_lift_deg,
                "elbow_flex.pos": cfg.clearance_elbow_deg,
                "wrist_flex.pos": tucked_wrist,
                "wrist_roll.pos": rest["wrist_roll.pos"],
                "gripper.pos": held_grip,
            }
            if not _drive("s1_carry_lift", carry_lift):
                return _done(False, preempt_reason or "preempted", _read_present())
            ok_run, _ = _wait_settle("s1_carry_lift", carry_lift, lambda p: p["wrist_flex.pos"] <= tucked_wrist + 10.0, 15)
            if not ok_run:
                return _done(False, preempt_reason or "preempted", _read_present())

            # 2. Pan safely to green mat center while staying high (z ≈ +207 mm) & keeping jaws closed
            mat_pan = mat_drop["shoulder_pan.pos"]
            if abs(q_cmd["shoulder_pan.pos"] - mat_pan) > cfg.goal_tol_deg:
                if not _drive("s1_carry_pan_mat", {**q_cmd, "shoulder_pan.pos": mat_pan}):
                    return _done(False, preempt_reason or "preempted", _read_present())

            # 3. Hand-clearance gate before descending onto the green mat
            ok_run, hand_clear = _wait_hand_clear()
            if not ok_run:
                return _done(False, preempt_reason or "preempted", _read_present())
            if not hand_clear:
                driver.hold_current_position()
                return _done(False, "hand_wait_timeout_human_help", _read_present())

            # 4. Lower gently to mat safe-drop height (z ≈ +34.5 mm) keeping jaws closed
            lower_pose = {**mat_drop, "gripper.pos": held_grip}
            if not _drive("s1_lower_to_mat", lower_pose):
                return _done(False, preempt_reason or "preempted", _read_present())

            # 5. Open jaws wide (62 deg) and hold 400 ms (12 ticks) — DO NOT close before s2_lift!
            open_target = max(float(q_cmd["gripper.pos"]), float(cfg.release_gripper_open_deg))
            if not _drive("s1_release", {**q_cmd, "gripper.pos": open_target}, hold_ticks=cfg.release_hold_ticks):
                return _done(False, preempt_reason or "preempted", _read_present())
            jaws_held_open_for_lift = True
            is_forward = True

        elif away and eff_release_mode == "open_and_lift":
            # Over green mat: wait if hand present, lower gently if very high, then open wide 62 deg & keep open during lift
            ok_run, hand_clear = _wait_hand_clear()
            if not ok_run:
                return _done(False, preempt_reason or "preempted", _read_present())
            if not hand_clear:
                driver.hold_current_position()
                return _done(False, "hand_wait_timeout_human_help", _read_present())
            if is_forward and q_cmd["shoulder_lift.pos"] < -28.0:
                lower_pose = {
                    **mat_drop,
                    "shoulder_pan.pos": q_cmd["shoulder_pan.pos"],
                    "gripper.pos": q_cmd["gripper.pos"],
                }
                if not _drive("s1_lower_to_mat", lower_pose):
                    return _done(False, preempt_reason or "preempted", _read_present())
            open_target = max(float(q_cmd["gripper.pos"]), float(cfg.release_gripper_open_deg))
            if not _drive("s1_release", {**q_cmd, "gripper.pos": open_target}, hold_ticks=cfg.release_hold_ticks):
                return _done(False, preempt_reason or "preempted", _read_present())
            jaws_held_open_for_lift = True

        elif away and eff_release_mode == "auto" and cfg.release_before_lift and is_forward and q_cmd["gripper.pos"] < cfg.release_gripper_closed_threshold_deg:
            # Auto safe release: open wide (62 deg) and hold 400 ms, KEEPING jaws open during s2_lift (fixes v1.4 re-grab!)
            open_target = max(float(q_cmd["gripper.pos"]), float(cfg.release_gripper_open_deg))
            if not _drive("s1_release", {**q_cmd, "gripper.pos": open_target}, hold_ticks=cfg.release_hold_ticks):
                return _done(False, preempt_reason or "preempted", _read_present())
            jaws_held_open_for_lift = True

        if away:
            pan_frozen = q_cmd["shoulder_pan.pos"]
            lift_gripper = (
                float(q_cmd["gripper.pos"])
                if (jaws_held_open_for_lift or eff_release_mode == "none")
                else float(rest["gripper.pos"])
            )
            # Waypoint 1: Pan-locked clearance lift + wrist tuck (z=+207 mm forward; z>=+98 mm folded)
            # When jaws just released a pouch, KEEP jaws wide open during lift & pan — close ONLY at wp2_hover!
            if is_forward:
                wp1 = {
                    "shoulder_pan.pos": pan_frozen,
                    "shoulder_lift.pos": cfg.clearance_lift_deg,
                    "elbow_flex.pos": cfg.clearance_elbow_deg,
                    "wrist_flex.pos": tucked_wrist,
                    "wrist_roll.pos": rest["wrist_roll.pos"],
                    "gripper.pos": lift_gripper,
                }
            else:
                wp1 = {
                    "shoulder_pan.pos": pan_frozen,
                    "shoulder_lift.pos": rest["shoulder_lift.pos"],
                    "elbow_flex.pos": min(q_cmd["elbow_flex.pos"], rest["elbow_flex.pos"]),
                    "wrist_flex.pos": min(q_cmd["wrist_flex.pos"], tucked_wrist),
                    "wrist_roll.pos": rest["wrist_roll.pos"],
                    "gripper.pos": lift_gripper,
                }
            if not _drive("s2_lift", wp1):
                return _done(False, preempt_reason or "preempted", _read_present())

            # Center pan only once wrist is tucked clear of bins/board
            if abs(q_cmd["shoulder_pan.pos"] - rest["shoulder_pan.pos"]) > cfg.goal_tol_deg:
                ok_run, _ = _wait_settle("s2_lift", wp1, lambda p: p["wrist_flex.pos"] <= tucked_wrist + 10.0, 15)
                if not ok_run:
                    return _done(False, preempt_reason or "preempted", _read_present())
                if not _drive("s3_center_pan", {**q_cmd, "shoulder_pan.pos": rest["shoulder_pan.pos"]}):
                    return _done(False, preempt_reason or "preempted", _read_present())

            # Waypoint 2: Fold to hover over REST with wrist_flex tucked UP (+98 mm above board)
            # Only now (clear of the mat and pouches) do we close gripper back to rest["gripper.pos"].
            wp2_hover = {**rest, "wrist_flex.pos": tucked_wrist}
            if _arm_max_diff(q_cmd, wp2_hover, include_gripper=True) > cfg.goal_tol_deg:
                if not _drive("s3_park_rest", wp2_hover):
                    return _done(False, preempt_reason or "preempted", _read_present())

            # Closed-loop shoulder-settle barrier (pure joint math, zero FK):
            # Never lower wrist_flex while shoulder_lift physically lags >6 deg (would scrape z < 0 mm).
            ok_run, settled = _wait_settle(
                "s3_park_rest",
                wp2_hover,
                lambda p: (
                    p["shoulder_lift.pos"] <= rest["shoulder_lift.pos"] + cfg.shoulder_settle_tol_deg
                    and abs(p["elbow_flex.pos"] - rest["elbow_flex.pos"]) <= cfg.elbow_settle_tol_deg
                ),
                cfg.settle_max_ticks,
            )
            if not ok_run:
                return _done(False, preempt_reason or "preempted", _read_present())
            cur_p = _read_present()
            if not settled and cur_p["shoulder_lift.pos"] > rest["shoulder_lift.pos"] + cfg.shoulder_abort_tol_deg:
                return _done(False, "shoulder_lag_hold", cur_p)

        # Waypoint 3: Soft vertical wrist touchdown onto REST_POSE
        if not _drive("s3_park_rest", rest, tol=min(cfg.goal_tol_deg, 0.5)):
            return _done(False, preempt_reason or "preempted", _read_present())
        arm_settle_tol = cfg.goal_tol_deg + 1.0
        ok_run, _ = _wait_settle(
            "s3_park_rest",
            rest,
            lambda p: _arm_max_diff(p, rest, include_gripper=False) <= arm_settle_tol,
            min(15, cfg.settle_max_ticks),
        )
        if not ok_run:
            return _done(False, preempt_reason or "preempted", _read_present())

        q_end = _read_present()
        reached = _arm_max_diff(q_end, rest, include_gripper=False) <= arm_settle_tol
        return _done(reached, "retracted_to_rest" if reached else "rest_settle_timeout", q_end)

    @staticmethod
    def _publish_relay(relay: SharedFrameRelay | None, obs: Mapping[str, Any]) -> None:
        if relay is None:
            return
        if "top" in obs and isinstance(obs["top"], np.ndarray):
            relay.publish_rgb("top", obs["top"])
        if "wrist" in obs and isinstance(obs["wrist"], np.ndarray):
            relay.publish_rgb("wrist", obs["wrist"])
