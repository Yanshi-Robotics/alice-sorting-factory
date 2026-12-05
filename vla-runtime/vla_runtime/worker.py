"""Minimal 4-state single-owner hardware actor for System-1 VLA (native passthrough) + System-0 Retract (vla-ipc-v2).

States: IDLE | VLA_RUN | GO_REST | ESTOP_HOLD
Physical minimal invariants:
1. `so101-control-actor` is the SOLE thread touching `RobotDriverProtocol` (zero serial races, 0 ms torque drop).
2. Async-signal-safe `SIGUSR1` self-pipe -> `hold_current_position()` in <35 ms (never disables torque mid-air).
3. Full bidirectional `<35 ms` preemption: any new `run_task`, `return_to_rest`, `cancel_task`, or `estop`
   cleanly interrupts an in-flight `VLA_RUN` or `GO_REST` with zero "Worker busy" lockouts.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import select
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .frame_relay import SharedFrameRelay
from .policy_loader import build_policy_observation, load_warm_policy, unload_policy
from .rest_pose import (
    DEFAULT_REST_POSE_DEG,
    JOINT_NAMES,
    PassiveRestWatcher,
    is_in_rest_envelope,
    load_rest_pose_from_profile,
    load_rollout_defaults,
    max_arm_rest_delta_deg,
)
from .so101_driver import RobotDriverProtocol, SO101HardwareDriver, SimulatedSortDriver
from .system0_retract import System0RetractConfig, System0RetractController, System0RetractResult

IPC_VERSION = "vla-ipc-v2"

DEFAULT_CANONICAL_SORT_TASKS: tuple[str, ...] = (
    "Put the brown macadamia snack into the left box.",
    "Put the pumpkin seed crisp into the middle box.",
    "Put the yellow twist snack into the right box.",
)
CANONICAL_SORT_TASKS: tuple[str, ...] = DEFAULT_CANONICAL_SORT_TASKS

_IPC_STDOUT = sys.stdout
_stdout_lock = threading.Lock()


def load_profile_protocol(profile_path: Path | None) -> tuple[str, tuple[str, ...]]:
    """Load `(protocol_id, allowed_tasks)` dynamically from any shared station profile JSON."""
    if profile_path is None or not profile_path.is_file():
        return "dual-snack-sorting-sort-v1", DEFAULT_CANONICAL_SORT_TASKS
    try:
        raw = json.loads(profile_path.read_text(encoding="utf-8"))
        proto = str(raw.get("protocol_id") or "dual-snack-sorting-sort-v1")
        ct = raw.get("canonical_tasks")
        if isinstance(ct, dict) and ct:
            tasks = tuple(
                str(entry["instruction"]).strip()
                for entry in ct.values()
                if isinstance(entry, dict) and str(entry.get("instruction") or "").strip()
            )
            if tasks:
                return proto, tasks
    except Exception:
        pass
    return "dual-snack-sorting-sort-v1", DEFAULT_CANONICAL_SORT_TASKS


def _emit(msg_type: str, **payload: Any) -> None:
    line = json.dumps({"ipc": IPC_VERSION, "type": msg_type, **payload}, ensure_ascii=False)
    with _stdout_lock:
        _IPC_STDOUT.write(line + "\n")
        _IPC_STDOUT.flush()


class WarmVlaWorker:
    """Single-owner hardware actor with 4 states (idle / vla_run / go_rest / estop_hold) and <35 ms hot-switch."""

    def __init__(
        self,
        *,
        driver: RobotDriverProtocol,
        policy_bundle: Any | None,
        rest_pose_deg: dict[str, float] | None = None,
        retract_cfg: System0RetractConfig | None = None,
        relay: SharedFrameRelay | None,
        policy_id: str,
        policy_family: str | None = None,
        checkpoint_path: str = "",
        base_vlm_dir: Path | None = None,
        device: str = "cuda",
        n_action_steps: int = 30,
        protocol_id: str = "dual-snack-sorting-sort-v1",
        allowed_tasks: tuple[str, ...] = DEFAULT_CANONICAL_SORT_TASKS,
        fps: int = 30,
        default_max_duration_s: float = 20.0,
        stop_on_rest: bool = True,
        sim_mode: bool = False,
        sim_duration_s: float = 0.36,
        retract_real_time: bool = True,
        emit_warmup_stages: bool = False,
        policy_loader_fn: Callable[..., Any] | None = None,
        policy_unloader_fn: Callable[[Any], None] | None = None,
    ) -> None:
        self._driver = driver
        self._bundle = policy_bundle
        self._rest_pose = dict(rest_pose_deg or DEFAULT_REST_POSE_DEG)
        self._relay = relay
        self._policy_id = policy_id
        self._policy_family = str(
            policy_family
            or (getattr(policy_bundle, "policy_family", None) if policy_bundle is not None else None)
            or "smolvla"
        )
        self._checkpoint_path = str(
            checkpoint_path
            or (getattr(policy_bundle, "checkpoint_dir", "") if policy_bundle is not None else "")
        )
        self._base_vlm_dir = base_vlm_dir
        self._device = str(device)
        self._n_action_steps = int(
            getattr(policy_bundle, "n_action_steps", n_action_steps)
            if policy_bundle is not None
            else n_action_steps
        )
        self._protocol_id = protocol_id
        self._allowed_tasks = tuple(allowed_tasks)
        self._fps = int(fps)
        self._default_max_duration_s = float(default_max_duration_s)
        self._stop_on_rest = bool(stop_on_rest)
        self._sim_mode = bool(sim_mode)
        self._sim_duration_s = float(sim_duration_s)
        self._emit_warmup_stages = bool(emit_warmup_stages)
        self._policy_loader_fn = policy_loader_fn
        self._policy_unloader_fn = policy_unloader_fn
        self._retract_cfg = retract_cfg or System0RetractConfig(
            rest_pose_deg=dict(self._rest_pose),
            control_hz=float(fps),
            real_time_sleep=retract_real_time,
        )
        self._retract_ctrl = System0RetractController(self._retract_cfg)

        # Leaf command mutex (pure memory state — NEVER held across hardware I/O)
        self._cmd_lock = threading.Lock()
        self._wakeup_event = threading.Event()
        self._estop_event = threading.Event()
        self._hold_ack_event = threading.Event()

        self._latest_joints_deg: dict[str, float] = dict(self._rest_pose)
        self._last_cmd_joints_deg: dict[str, float] = dict(self._rest_pose)
        self._pre_hold_cmd_gripper_deg: float | None = None
        self._pre_hold_present_gripper_deg: float | None = None
        self._pre_hold_gripper_stall_deg: float = 0.0
        self._hold_joint_loads: dict[str, dict[str, float]] = {}
        self._latest_in_rest: bool = True
        self._latest_rest_delta_deg: float = 0.0

        # Async-signal-safe SIGUSR1 / SIGTERM / SIGINT self-pipe
        self._sigusr1_flag: bool = False
        self._sigterm_flag: bool = False
        self._sig_r_fd, self._sig_w_fd = os.pipe()
        os.set_blocking(self._sig_r_fd, False)
        os.set_blocking(self._sig_w_fd, False)

        self._estop_latched: bool = False
        self._hand_present_flag: bool = False
        self._actor_hold_needed: bool = False
        self._emit_idle_estop_ack: bool = False
        self._cancel_requested: bool = False
        self._shutdown_requested: bool = False
        self._shutting_down_main: bool = False
        self._switching_policy: bool = False

        self._pending_task: dict[str, Any] | None = None
        self._retract_pending: bool = False
        self._retract_req_ids: list[str] = []
        self._retract_reason: str = "operator_return_to_rest"
        self._retract_release_mode: str = "auto"
        self._retract_requested_at: float = 0.0

        self._active_phase: str = "starting"  # starting | idle | vla_run | go_rest | estop_hold | stopped
        self._last_actor_tick_mono: float = time.monotonic()
        self._actor_ready_event = threading.Event()
        self._actor_connect_error: BaseException | None = None

        self._actor_thread: threading.Thread | None = None
        self._sig_bridge_thread: threading.Thread | None = None
        self._switch_thread: threading.Thread | None = None

    def handle_sigusr1(self, _signum: int, _frame: Any) -> None:
        self._sigusr1_flag = True
        with contextlib.suppress(OSError):
            os.write(self._sig_w_fd, b"\x01")

    def handle_shutdown_signal(self, _signum: int, _frame: Any) -> None:
        self._sigterm_flag = True
        with contextlib.suppress(OSError):
            os.write(self._sig_w_fd, b"\x02")
        if not self._shutting_down_main:
            raise KeyboardInterrupt

    def _absorb_signals(self) -> None:
        if self._sigterm_flag:
            self._sigterm_flag = False
            with contextlib.suppress(OSError):
                while os.read(self._sig_r_fd, 64):
                    pass
            with self._cmd_lock:
                self._shutdown_requested = True
                self._cancel_requested = True
            self._wakeup_event.set()
            return
        if not self._sigusr1_flag:
            return
        self._sigusr1_flag = False
        with contextlib.suppress(OSError):
            while os.read(self._sig_r_fd, 64):
                pass
        cancelled_task: dict[str, Any] | None = None
        cancelled_retract_ids: list[str] = []
        with self._cmd_lock:
            self._estop_latched = True
            self._actor_hold_needed = True
            self._cancel_requested = True
            self._estop_event.set()
            if self._active_phase not in ("vla_run", "go_rest"):
                self._emit_idle_estop_ack = True
            if self._pending_task is not None:
                cancelled_task = self._pending_task
                self._pending_task = None
            if self._retract_pending and self._active_phase != "go_rest":
                cancelled_retract_ids = list(self._retract_req_ids)
                self._retract_req_ids.clear()
                self._retract_pending = False
        self._wakeup_event.set()
        if cancelled_task is not None:
            _emit(
                "task_result",
                task_id=cancelled_task["task_id"],
                ok=False,
                cancelled=True,
                stop_reason="estop_latched",
                error="E-Stop latched",
            )
        for rid in cancelled_retract_ids:
            _emit(
                "retract_result",
                request_id=rid,
                ok=False,
                reached_rest=False,
                reason="estop_preempted",
                error="Preempted by SIGUSR1 E-Stop",
            )

    def _sig_wakeup_bridge_loop(self) -> None:
        while not self._shutdown_requested:
            try:
                readable, _, _ = select.select([self._sig_r_fd], [], [], 0.2)
            except (OSError, ValueError):
                break
            if readable or self._sigusr1_flag or self._sigterm_flag:
                self._absorb_signals()

    def _is_estop_fast(self) -> bool:
        if self._sigusr1_flag:
            self._absorb_signals()
        return self._estop_latched

    def _cross_thread_violations(self) -> int:
        return int(getattr(self._driver, "cross_thread_violation_count", 0))

    def _update_cached_joints(self, joints: dict[str, float]) -> tuple[bool, float]:
        clean = {k: round(float(joints.get(k, self._rest_pose[k])), 2) for k in JOINT_NAMES}
        in_rest = is_in_rest_envelope(clean, self._rest_pose)
        delta = max_arm_rest_delta_deg(clean, self._rest_pose)
        with self._cmd_lock:
            self._latest_joints_deg = clean
            self._latest_in_rest = in_rest
            self._latest_rest_delta_deg = delta
        return in_rest, delta

    def _snapshot_cached_pose(self) -> tuple[dict[str, float], bool, float]:
        with self._cmd_lock:
            return dict(self._latest_joints_deg), bool(self._latest_in_rest), float(self._latest_rest_delta_deg)

    def _latch_hold_evidence_and_hold(self) -> dict[str, float]:
        """Latch pre-hold gripper stall gap BEFORE Goal=Present wipes it out, then read STS3215 loads in HOLD."""
        with self._cmd_lock:
            cmd_g = float(self._last_cmd_joints_deg.get("gripper.pos", self._rest_pose["gripper.pos"]))
            pres_g = float(self._latest_joints_deg.get("gripper.pos", self._rest_pose["gripper.pos"]))
            stall = round(max(0.0, pres_g - cmd_g), 2)
            self._pre_hold_cmd_gripper_deg = round(cmd_g, 2)
            self._pre_hold_present_gripper_deg = round(pres_g, 2)
            self._pre_hold_gripper_stall_deg = stall
        held = self._driver.hold_current_position()
        loads: dict[str, dict[str, float]] = {}
        read_fn = getattr(self._driver, "read_joint_loads_and_currents", None)
        if callable(read_fn):
            with contextlib.suppress(Exception):
                loads = dict(read_fn() or {})
        with self._cmd_lock:
            self._hold_joint_loads = loads
        return held

    def _snapshot_hold_evidence(self) -> dict[str, Any]:
        with self._cmd_lock:
            return {
                "pre_hold_cmd_gripper_deg": self._pre_hold_cmd_gripper_deg,
                "pre_hold_present_gripper_deg": self._pre_hold_present_gripper_deg,
                "pre_hold_gripper_stall_deg": self._pre_hold_gripper_stall_deg,
                "hold_joint_loads": {k: dict(v) for k, v in self._hold_joint_loads.items()},
                "last_cmd_joints_deg": dict(self._last_cmd_joints_deg),
            }

    def _publish_obs_frames(self, obs: dict[str, Any]) -> None:
        if self._relay is None:
            return
        if "top" in obs and isinstance(obs["top"], np.ndarray):
            self._relay.publish_rgb("top", obs["top"])
        if "wrist" in obs and isinstance(obs["wrist"], np.ndarray):
            self._relay.publish_rgb("wrist", obs["wrist"])

    def _execute_actor_retract(
        self,
        *,
        primary_req_id: str,
        reason: str,
        release_mode: str = "auto",
        preempt_latency_ms: float | None = None,
    ) -> System0RetractResult:
        with self._cmd_lock:
            self._active_phase = "go_rest"
            self._cancel_requested = False
        _emit(
            "retract_started",
            request_id=primary_req_id,
            reason=reason,
            release_mode=release_mode,
            preempt_latency_ms=preempt_latency_ms,
        )
        t0 = time.monotonic()

        def _preempt_check() -> str | None:
            self._wakeup_event.clear()
            if self._shutdown_requested:
                return "shutdown_aborted"
            if self._is_estop_fast():
                return "estop_preempted"
            with self._cmd_lock:
                if self._cancel_requested:
                    return "cancelled"
                if self._pending_task is not None:
                    return "preempted_by_new_task"
            return None

        def _on_tick(phase_name: str, q_deg: dict[str, float], tick: int) -> None:
            self._last_actor_tick_mono = time.monotonic()
            in_rest, delta_deg = self._update_cached_joints(q_deg)
            if tick == 1 or tick % 3 == 0:
                _emit(
                    "telemetry",
                    task_id=primary_req_id,
                    mode="go_rest",
                    layer="system0_retract",
                    phase=phase_name,
                    retract_phase=phase_name,
                    joints_deg=q_deg,
                    in_rest_envelope=in_rest,
                    max_rest_delta_deg=delta_deg,
                    progress=round(min(0.99, tick / 180.0), 3),
                    hz=round(tick / max(1e-3, time.monotonic() - t0), 1),
                    estop_held=self._is_estop_fast(),
                )

        exc_err: str | None = None
        try:
            res = self._retract_ctrl.execute(
                self._driver,
                estop_event=self._estop_event,
                wakeup_event=self._wakeup_event,
                estop_check_fn=self._is_estop_fast,
                abort_check_fn=lambda: self._shutdown_requested,
                preempt_check_fn=_preempt_check,
                relay=self._relay,
                on_tick=_on_tick,
                release_mode=release_mode,  # type: ignore[arg-type]
                is_hand_present_fn=lambda: bool(self._hand_present_flag),
            )
        except Exception as exc:
            self._latch_hold_evidence_and_hold()
            exc_err = f"{type(exc).__name__}: {exc}"
            res = System0RetractResult(
                reached_rest=False,
                reason="retract_exception",
                phases_executed=[],
                ticks=0,
                elapsed_s=round(time.monotonic() - t0, 4),
            )

        with self._cmd_lock:
            coalesced_ids = list(self._retract_req_ids)
            self._retract_req_ids.clear()
            self._retract_pending = False
            self._cancel_requested = False
            if primary_req_id and primary_req_id not in coalesced_ids:
                coalesced_ids.insert(0, primary_req_id)
            if not coalesced_ids:
                coalesced_ids = [primary_req_id]
            self._active_phase = "estop_hold" if self._estop_latched else "idle"

        if res.reason == "estop_preempted" and not self._shutdown_requested:
            with self._cmd_lock:
                self._actor_hold_needed = False
                self._emit_idle_estop_ack = False
            _emit("estop_ack", task_id=primary_req_id, hold_position_confirmed=True)
            self._hold_ack_event.set()

        res_dict = res.to_dict()
        if isinstance(res_dict.get("final_joints_deg"), dict):
            in_rest_end, delta_end = self._update_cached_joints(res_dict["final_joints_deg"])
        else:
            _, in_rest_end, delta_end = self._snapshot_cached_pose()

        for rid in coalesced_ids:
            payload: dict[str, Any] = {
                "request_id": rid,
                "ok": res.reached_rest,
                "in_rest_envelope": bool(res.reached_rest or in_rest_end),
                "max_rest_delta_deg": delta_end,
                "trigger_reason": reason,
                "preempt_latency_ms": preempt_latency_ms,
                "cross_thread_violations": self._cross_thread_violations(),
                **res_dict,
            }
            if exc_err is not None:
                payload["error"] = exc_err
            _emit("retract_result", **payload)
        return res

    def _execute_actor_vla_task(
        self,
        *,
        task_id: str,
        task_str: str,
        max_duration_s: float,
        n_action_steps: int | None,
        stop_on_rest: bool,
    ) -> None:
        if task_str not in self._allowed_tasks:
            _emit("task_result", task_id=task_id, ok=False, error=f"Rejected non-canonical English task: {task_str!r}")
            return
        if self._is_estop_fast():
            _emit("task_result", task_id=task_id, ok=False, cancelled=True, stop_reason="estop_latched", error="E-Stop latched")
            return
        if not self._sim_mode and self._bundle is None:
            _emit(
                "task_result",
                task_id=task_id,
                ok=False,
                cancelled=False,
                stop_reason="no_policy_loaded",
                error="No VLA policy loaded; switch to a valid policy before running a task.",
            )
            return

        with self._cmd_lock:
            self._active_phase = "vla_run"
            self._cancel_requested = False

        eff_max_dur = max(0.15, min(60.0, float(max_duration_s)))
        watcher = PassiveRestWatcher(enabled=stop_on_rest, rest_pose=self._rest_pose)

        if self._bundle is not None:
            if n_action_steps is not None and hasattr(self._bundle.policy, "config"):
                self._bundle.policy.config.n_action_steps = max(1, min(self._bundle.chunk_size, int(n_action_steps)))
            self._bundle.policy.reset()
            for proc_obj in (self._bundle.preprocessor, self._bundle.postprocessor):
                reset_fn = getattr(proc_obj, "reset", None)
                if callable(reset_fn):
                    reset_fn()

        t0 = time.monotonic()
        pace_anchor = t0
        pace_steps = 0
        step_period = 1.0 / max(5.0, float(self._fps))
        steps = 0
        stop_reason = "timeout"
        ok = True
        cancelled = False
        error: str | None = None
        preempt_latency_ms: float | None = None

        try:
            while True:
                self._wakeup_event.clear()
                loop_t0 = time.monotonic()
                self._last_actor_tick_mono = loop_t0
                elapsed = loop_t0 - t0

                if self._is_estop_fast():
                    self._latch_hold_evidence_and_hold()
                    with self._cmd_lock:
                        self._actor_hold_needed = False
                        self._emit_idle_estop_ack = False
                    _emit("estop_ack", task_id=task_id, hold_position_confirmed=True)
                    self._hold_ack_event.set()
                    ok, cancelled, stop_reason, error = False, True, "estop_hold_position", "Interrupted by hold-position E-Stop"
                    break

                with self._cmd_lock:
                    shut_req = self._shutdown_requested
                    ret_pending = self._retract_pending
                    ret_req_at = self._retract_requested_at
                    cancel_req = self._cancel_requested
                    new_task_waiting = self._pending_task is not None

                if shut_req:
                    ok, cancelled, stop_reason, error = False, True, "shutdown", "Worker shutting down"
                    break
                if ret_pending:
                    preempt_latency_ms = round((time.monotonic() - ret_req_at) * 1000.0, 2)
                    ok, cancelled, stop_reason, error = False, True, "preempted_by_return_to_rest", "Preempted by Return-to-Rest"
                    break
                if new_task_waiting:
                    ok, cancelled, stop_reason, error = False, True, "preempted_by_new_task", "Preempted by new VLA task"
                    break
                if cancel_req:
                    self._latch_hold_evidence_and_hold()
                    ok, cancelled, stop_reason, error = False, True, "cancelled", "Cancelled by operator"
                    break

                obs = self._driver.get_observation()
                self._publish_obs_frames(obs)
                joints = {k: float(obs.get(k, self._rest_pose[k])) for k in JOINT_NAMES}
                cur_in_rest, cur_delta = self._update_cached_joints(joints)

                if self._sim_mode:
                    sim_full_dur = max(0.35, self._sim_duration_s)
                    if elapsed >= eff_max_dur:
                        self._latch_hold_evidence_and_hold()
                        ok = not stop_on_rest
                        stop_reason = "timeout"
                        break
                    u = min(1.0, elapsed / sim_full_dur)
                    cmd = dict(self._rest_pose)
                    if u < 0.5:
                        p = u / 0.5
                        cmd["shoulder_pan.pos"] = 24.0 * p
                        cmd["shoulder_lift.pos"] = self._rest_pose["shoulder_lift.pos"] + 90.0 * p
                        cmd["elbow_flex.pos"] = self._rest_pose["elbow_flex.pos"] - 80.0 * p
                        cmd["gripper.pos"] = 4.0
                    else:
                        r = (u - 0.5) / 0.5
                        cmd["shoulder_pan.pos"] = 24.0 * (1.0 - r)
                        cmd["shoulder_lift.pos"] = self._rest_pose["shoulder_lift.pos"] + 90.0 * (1.0 - r)
                        cmd["elbow_flex.pos"] = self._rest_pose["elbow_flex.pos"] - 80.0 * (1.0 - r)
                        cmd["gripper.pos"] = 1.0
                    self._driver.send_action(cmd)
                    with self._cmd_lock:
                        self._last_cmd_joints_deg = {k: round(float(cmd[k]), 2) for k in JOINT_NAMES}
                    cur_in_rest, cur_delta = self._update_cached_joints(cmd)
                    steps += 1
                    pace_steps += 1
                    if elapsed >= sim_full_dur:
                        self._update_cached_joints(self._rest_pose)
                        ok = True
                        stop_reason = "early_stop_rest" if stop_on_rest else "timeout"
                        break
                else:
                    import torch

                    assert self._bundle is not None
                    state_vec = np.array([joints[k] for k in JOINT_NAMES], dtype=np.float32)
                    batch = build_policy_observation(
                        state_vec,
                        obs["top"],
                        obs["wrist"],
                        task_str,
                        camera_remap=getattr(self._bundle, "camera_remap", None),
                    )
                    batch = self._bundle.preprocessor(batch)
                    use_bf16 = self._bundle.device == "cuda" and self._bundle.policy_family in ("pi05", "groot")
                    autocast_ctx = (
                        torch.autocast("cuda", dtype=torch.bfloat16)
                        if use_bf16
                        else contextlib.nullcontext()
                    )
                    with torch.inference_mode(), autocast_ctx:
                        action = self._bundle.policy.select_action(batch)
                    action = self._bundle.postprocessor(action)
                    action_np = action.squeeze(0).detach().cpu().float().numpy().tolist()

                    # Re-check E-Stop before dispatching post-inference command
                    if self._is_estop_fast():
                        self._latch_hold_evidence_and_hold()
                        with self._cmd_lock:
                            self._actor_hold_needed = False
                            self._emit_idle_estop_ack = False
                        _emit("estop_ack", task_id=task_id, hold_position_confirmed=True)
                        self._hold_ack_event.set()
                        ok, cancelled, stop_reason, error = False, True, "estop_hold_position", "Interrupted by hold-position E-Stop"
                        break

                    # Native LeRobot zero-clip passthrough
                    cmd = {JOINT_NAMES[i]: float(action_np[i]) for i in range(len(JOINT_NAMES))}
                    self._driver.send_action(cmd)
                    with self._cmd_lock:
                        self._last_cmd_joints_deg = {k: round(float(cmd[k]), 2) for k in JOINT_NAMES}
                    steps += 1
                    pace_steps += 1

                    # Check natural completion or timeout
                    if watcher.update(elapsed, joints):
                        self._latch_hold_evidence_and_hold()
                        ok, stop_reason = True, "early_stop_rest"
                        break
                    if elapsed >= eff_max_dur:
                        self._latch_hold_evidence_and_hold()
                        ok = not stop_on_rest
                        stop_reason = "timeout"
                        break

                if steps % 3 == 0:
                    avg_hz = round(steps / max(1e-3, time.monotonic() - t0), 1)
                    with self._cmd_lock:
                        cmd_snap = dict(self._last_cmd_joints_deg)
                    _emit(
                        "telemetry",
                        task_id=task_id,
                        mode="vla_run",
                        layer="system1_vla",
                        phase="vla_run",
                        retract_phase=None,
                        joints_deg=joints,
                        last_cmd_joints_deg=cmd_snap,
                        in_rest_envelope=cur_in_rest,
                        max_rest_delta_deg=cur_delta,
                        elapsed_s=round(elapsed, 2),
                        max_duration_s=eff_max_dur,
                        stop_on_rest=stop_on_rest,
                        progress=round(min(0.99, elapsed / max(0.5, eff_max_dur)), 3),
                        hz=avg_hz,
                        estop_held=self._is_estop_fast(),
                    )

                next_deadline = pace_anchor + pace_steps * step_period
                rem = next_deadline - time.monotonic()
                if rem > 0:
                    self._wakeup_event.wait(timeout=rem)
                else:
                    pace_anchor = time.monotonic()
                    pace_steps = 0
        except Exception as exc:
            self._latch_hold_evidence_and_hold()
            ok, cancelled, stop_reason, error = False, False, "runtime_exception", f"{type(exc).__name__}: {exc}"
        finally:
            with self._cmd_lock:
                self._cancel_requested = False
                self._active_phase = "estop_hold" if self._estop_latched else "idle"

        elapsed_total = max(1e-3, time.monotonic() - t0)
        final_joints, final_in_rest, final_delta = self._snapshot_cached_pose()
        hold_ev = self._snapshot_hold_evidence()
        _emit(
            "task_result",
            task_id=task_id,
            ok=ok,
            cancelled=cancelled,
            stop_reason=stop_reason,
            error=error,
            steps=steps,
            preempt_latency_ms=preempt_latency_ms,
            in_rest_envelope=final_in_rest,
            max_rest_delta_deg=final_delta,
            final_joints_deg=final_joints,
            stop_on_rest=stop_on_rest,
            duration_s=round(elapsed_total, 2),
            avg_hz=round(steps / elapsed_total, 1),
            rest_watcher=watcher.diagnostics(),
            cross_thread_violations=self._cross_thread_violations(),
            **hold_ev,
        )

    def _control_actor_loop(self) -> None:
        try:
            self._driver.connect()
            with contextlib.suppress(Exception):
                init_obs = self._driver.get_observation()
                self._update_cached_joints({k: float(init_obs.get(k, self._rest_pose[k])) for k in JOINT_NAMES})
        except BaseException as exc:
            self._actor_connect_error = exc
            self._actor_ready_event.set()
            return

        with self._cmd_lock:
            self._active_phase = "idle"
        self._last_actor_tick_mono = time.monotonic()
        self._actor_ready_event.set()
        last_preview_mono = 0.0

        try:
            while True:
                self._wakeup_event.clear()
                now = time.monotonic()
                self._last_actor_tick_mono = now
                self._absorb_signals()

                do_hold = False
                emit_ack = False
                do_retract = False
                ret_id = ""
                ret_reason = "operator_return_to_rest"
                ret_release_mode = "auto"
                ret_preempt_ms: float | None = None
                task_spec: dict[str, Any] | None = None
                shutting_down = False

                with self._cmd_lock:
                    shutting_down = self._shutdown_requested
                    if self._actor_hold_needed:
                        do_hold = True
                        emit_ack = self._emit_idle_estop_ack
                        self._actor_hold_needed = False
                        self._emit_idle_estop_ack = False
                    if not shutting_down and not self._estop_latched:
                        if self._retract_pending:
                            do_retract = True
                            ret_id = self._retract_req_ids[0] if self._retract_req_ids else f"ret-{int(now * 1000)}"
                            ret_reason = self._retract_reason
                            ret_release_mode = self._retract_release_mode
                            if self._retract_requested_at > 0:
                                ret_preempt_ms = round((now - self._retract_requested_at) * 1000.0, 2)
                        elif self._pending_task is not None:
                            task_spec = self._pending_task
                            self._pending_task = None
                    self._active_phase = "estop_hold" if self._estop_latched else "idle"

                if shutting_down:
                    break
                if do_hold:
                    with contextlib.suppress(Exception):
                        self._latch_hold_evidence_and_hold()
                    if emit_ack:
                        _emit("estop_ack", hold_position_confirmed=True)
                    self._hold_ack_event.set()
                if do_retract:
                    self._execute_actor_retract(
                        primary_req_id=ret_id,
                        reason=ret_reason,
                        release_mode=ret_release_mode,
                        preempt_latency_ms=ret_preempt_ms,
                    )
                    continue
                if task_spec is not None:
                    self._execute_actor_vla_task(
                        task_id=task_spec["task_id"],
                        task_str=task_spec["task_str"],
                        max_duration_s=task_spec["max_duration_s"],
                        n_action_steps=task_spec["n_action_steps"],
                        stop_on_rest=bool(task_spec.get("stop_on_rest", self._stop_on_rest)),
                    )
                    continue

                if (now - last_preview_mono) >= (0.08 if self._relay is not None else 0.4):
                    try:
                        obs = self._driver.get_observation()
                        self._update_cached_joints({k: float(obs.get(k, self._rest_pose[k])) for k in JOINT_NAMES})
                        self._publish_obs_frames(obs)
                    except Exception:
                        pass
                    last_preview_mono = time.monotonic()

                self._wakeup_event.wait(timeout=0.05 if self._relay is not None else 0.1)
        finally:
            with self._cmd_lock:
                self._active_phase = "stopped"
            with contextlib.suppress(Exception):
                self._driver.disconnect()

    def serve_forever(self) -> int:
        prev_wakeup_fd = -1
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGUSR1, self.handle_sigusr1)
            signal.signal(signal.SIGTERM, self.handle_shutdown_signal)
            signal.signal(signal.SIGINT, self.handle_shutdown_signal)
            with contextlib.suppress(ValueError, OSError):
                prev_wakeup_fd = signal.set_wakeup_fd(self._sig_w_fd, warn_on_full_buffer=False)

        self._sig_bridge_thread = threading.Thread(target=self._sig_wakeup_bridge_loop, name="vla-sig-bridge", daemon=True)
        self._sig_bridge_thread.start()

        self._actor_thread = threading.Thread(target=self._control_actor_loop, name="so101-control-actor", daemon=False)
        if self._emit_warmup_stages:
            _emit("warmup_stage", step=3, total=4, label="正在接管 SO-101 串口与 TOP/WRIST 双摄…")
        self._actor_thread.start()

        try:
            self._actor_ready_event.wait()
            if self._actor_connect_error is not None:
                raise self._actor_connect_error

            if self._emit_warmup_stages:
                _emit("warmup_stage", step=4, total=4, label="已读取实测关节角并锁住初始持位力矩")
            init_joints, init_in_rest, init_delta = self._snapshot_cached_pose()
            _emit(
                "hello",
                policy_id=self._policy_id,
                policy_family=self._policy_family,
                checkpoint_path=self._checkpoint_path,
                n_action_steps=self._n_action_steps,
                chunk_size=self._bundle.chunk_size if self._bundle else 50,
                protocol_id=self._protocol_id,
                allowed_tasks=list(self._allowed_tasks),
                device=self._bundle.device if self._bundle else "sim",
                vram_used_gb=self._bundle.vram_used_gb if self._bundle else 0.0,
                load_time_s=self._bundle.load_time_s if self._bundle else 0.0,
                rest_pose_deg=[self._rest_pose[k] for k in JOINT_NAMES],
                initial_joints_deg=init_joints,
                in_rest_envelope=init_in_rest,
                max_rest_delta_deg=init_delta,
                stop_on_rest=self._stop_on_rest,
                default_max_duration_s=self._default_max_duration_s,
                frame_relay_roles=["top", "wrist"] if self._relay else [],
                system0_retract_supported=True,
                switch_policy_supported=True,
                actor_model="single_owner_thread",
            )

            while not self._shutdown_requested:
                try:
                    raw_line = sys.stdin.readline()
                except InterruptedError:
                    self._absorb_signals()
                    if self._shutdown_requested:
                        break
                    continue
                if not raw_line:
                    break
                self._absorb_signals()
                if self._shutdown_requested:
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._handle_ipc_message(msg)
                if msg.get("type") == "shutdown":
                    break
        except KeyboardInterrupt:
            pass
        finally:
            self._shutting_down_main = True
            if threading.current_thread() is threading.main_thread():
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                    signal.signal(signal.SIGINT, signal.SIG_IGN)
            with self._cmd_lock:
                self._shutdown_requested = True
                self._cancel_requested = True
            self._wakeup_event.set()
            if self._actor_thread is not None and self._actor_thread.is_alive():
                self._actor_thread.join(timeout=4.0)
            if self._switch_thread is not None and self._switch_thread.is_alive():
                self._switch_thread.join(timeout=2.0)
            if self._sig_bridge_thread is not None and self._sig_bridge_thread.is_alive():
                self._sig_bridge_thread.join(timeout=0.5)
            if self._relay is not None:
                self._relay.close()
            if prev_wakeup_fd >= -1 and threading.current_thread() is threading.main_thread():
                with contextlib.suppress(ValueError, OSError):
                    signal.set_wakeup_fd(prev_wakeup_fd)
            for fd in (self._sig_r_fd, self._sig_w_fd):
                with contextlib.suppress(OSError):
                    os.close(fd)
        return 0

    def _handle_switch_policy(self, msg: dict[str, Any]) -> None:
        """Hot-switch VLA policy ONLY while IDLE (holds Goal=Present torque; NEVER disconnects robot)."""
        req_id = str(msg.get("request_id") or f"sw-{int(time.time() * 1000)}")
        req_policy_id = str(msg.get("policy_id") or "").strip()
        req_family = str(msg.get("policy_family") or "").strip().lower()
        req_ckpt = str(msg.get("checkpoint_path") or "").strip()
        req_base_vlm = str(msg.get("base_vlm_path") or "").strip()
        req_n_steps = msg.get("n_action_steps")
        req_allowed = msg.get("allowed_tasks")

        with self._cmd_lock:
            phase = self._active_phase
            estop = self._estop_latched
            busy_pending = (self._pending_task is not None) or self._retract_pending
            already_switching = self._switching_policy
            cur_policy_id = self._policy_id
            cur_family = self._policy_family
            if estop or phase != "idle" or busy_pending or already_switching:
                reason = (
                    "Policy switch already in progress"
                    if already_switching
                    else (
                        "Cannot switch policy while E-Stop is latched"
                        if estop
                        else f"Policy switch allowed ONLY in IDLE (current phase: {phase!r})"
                    )
                )
                reject = True
            else:
                self._switching_policy = True
                reject = False

        if reject:
            _emit(
                "switch_policy_result",
                request_id=req_id,
                ok=False,
                error=reason,
                actor_phase=phase,
                policy_id=cur_policy_id,
                policy_family=cur_family,
                policy_loaded=bool(self._bundle is not None or self._sim_mode),
                torque_held=True,
                cross_thread_violations=self._cross_thread_violations(),
            )
            return

        if not req_policy_id:
            with self._cmd_lock:
                self._switching_policy = False
            _emit(
                "switch_policy_result",
                request_id=req_id,
                ok=False,
                error="Missing policy_id in switch_policy request",
                actor_phase=self._active_phase,
                policy_id=cur_policy_id,
                policy_family=cur_family,
                policy_loaded=bool(self._bundle is not None or self._sim_mode),
                torque_held=True,
                cross_thread_violations=self._cross_thread_violations(),
            )
            return

        def _do_switch() -> None:
            loader = self._policy_loader_fn or load_warm_policy
            unloader = self._policy_unloader_fn or unload_policy
            old_bundle = self._bundle
            use_loader = (not self._sim_mode) or (self._policy_loader_fn is not None)
            try:
                if use_loader:
                    if not req_ckpt:
                        raise ValueError("Missing checkpoint_path for policy switch")
                    if old_bundle is not None:
                        self._bundle = None
                        unloader(old_bundle)
                    eff_base = Path(req_base_vlm) if req_base_vlm else self._base_vlm_dir
                    with contextlib.redirect_stdout(sys.stderr):
                        new_bundle = loader(
                            Path(req_ckpt),
                            base_vlm_dir=eff_base,
                            device=self._device,
                            n_action_steps=int(req_n_steps) if req_n_steps is not None else None,
                        )
                    eff_family = str(getattr(new_bundle, "policy_family", req_family or cur_family))
                    eff_n_steps = int(getattr(new_bundle, "n_action_steps", req_n_steps or self._n_action_steps))
                    eff_chunk = int(getattr(new_bundle, "chunk_size", 50))
                    eff_device = str(getattr(new_bundle, "device", self._device))
                    eff_vram = float(getattr(new_bundle, "vram_used_gb", 0.0))
                    eff_load_s = float(getattr(new_bundle, "load_time_s", 0.0))
                    eff_prec = str(getattr(new_bundle, "inference_precision", "fp32_expert"))
                    with self._cmd_lock:
                        self._bundle = new_bundle
                        self._policy_id = req_policy_id
                        self._policy_family = eff_family
                        self._checkpoint_path = req_ckpt
                        self._n_action_steps = eff_n_steps
                        if isinstance(req_allowed, list) and req_allowed:
                            self._allowed_tasks = tuple(str(t) for t in req_allowed if str(t).strip())
                        self._switching_policy = False
                        out_tasks = list(self._allowed_tasks)
                        out_phase = self._active_phase
                else:
                    # Pure --sim-driver mode (no GPU weights loaded): update policy metadata safely in IDLE
                    eff_family = req_family or (
                        "pi05" if "pi05" in req_policy_id else ("groot" if "groot" in req_policy_id else "smolvla")
                    )
                    eff_chunk = 40 if eff_family == "groot" else 50
                    eff_n_steps = max(1, min(eff_chunk, int(req_n_steps))) if req_n_steps is not None else 30
                    eff_device = "sim"
                    eff_vram = 0.0
                    eff_load_s = 0.0
                    eff_prec = {"smolvla": "fp32_expert", "pi05": "selective_bf16", "groot": "bf16_sdpa"}.get(
                        eff_family, "fp32_expert"
                    )
                    with self._cmd_lock:
                        self._policy_id = req_policy_id
                        self._policy_family = eff_family
                        if req_ckpt:
                            self._checkpoint_path = req_ckpt
                        self._n_action_steps = eff_n_steps
                        if isinstance(req_allowed, list) and req_allowed:
                            self._allowed_tasks = tuple(str(t) for t in req_allowed if str(t).strip())
                        self._switching_policy = False
                        out_tasks = list(self._allowed_tasks)
                        out_phase = self._active_phase

                _emit(
                    "switch_policy_result",
                    request_id=req_id,
                    ok=True,
                    policy_id=req_policy_id,
                    policy_family=eff_family,
                    checkpoint_path=self._checkpoint_path,
                    n_action_steps=eff_n_steps,
                    chunk_size=eff_chunk,
                    allowed_tasks=out_tasks,
                    device=eff_device,
                    vram_used_gb=eff_vram,
                    load_time_s=eff_load_s,
                    inference_precision=eff_prec,
                    actor_phase=out_phase,
                    policy_loaded=True,
                    torque_held=True,
                    cross_thread_violations=self._cross_thread_violations(),
                )
            except Exception as exc:
                with self._cmd_lock:
                    self._switching_policy = False
                    out_phase = self._active_phase
                    still_loaded = bool(self._bundle is not None or self._sim_mode)
                _emit(
                    "switch_policy_result",
                    request_id=req_id,
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                    actor_phase=out_phase,
                    policy_id=self._policy_id,
                    policy_family=self._policy_family,
                    policy_loaded=still_loaded,
                    torque_held=True,
                    cross_thread_violations=self._cross_thread_violations(),
                )

        self._switch_thread = threading.Thread(target=_do_switch, name="vla-policy-switcher", daemon=True)
        self._switch_thread.start()

    def _handle_ipc_message(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype == "ping":
            age_ms = round(max(0.0, (time.monotonic() - self._last_actor_tick_mono) * 1000.0), 1)
            cur_j, cur_in_rest, cur_delta = self._snapshot_cached_pose()
            _emit(
                "pong",
                ts=time.monotonic(),
                actor_tick_age_ms=age_ms,
                actor_phase=self._active_phase,
                policy_id=self._policy_id,
                policy_family=self._policy_family,
                switching_policy=self._switching_policy,
                joints_deg=cur_j,
                in_rest_envelope=cur_in_rest,
                max_rest_delta_deg=cur_delta,
                cross_thread_violations=self._cross_thread_violations(),
            )
        elif mtype == "switch_policy":
            self._handle_switch_policy(msg)
        elif mtype == "get_pose":
            cur_j, cur_in_rest, cur_delta = self._snapshot_cached_pose()
            hold_ev = self._snapshot_hold_evidence()
            _emit(
                "pose_status",
                request_id=str(msg.get("request_id") or ""),
                actor_phase=self._active_phase,
                joints_deg=cur_j,
                in_rest_envelope=cur_in_rest,
                max_rest_delta_deg=cur_delta,
                estop_latched=self._is_estop_fast(),
                **hold_ev,
            )
        elif mtype == "estop":
            cancelled_task: dict[str, Any] | None = None
            cancelled_retract_ids: list[str] = []
            self._hold_ack_event.clear()
            with self._cmd_lock:
                self._estop_latched = True
                self._estop_event.set()
                self._cancel_requested = True
                self._actor_hold_needed = True
                if self._active_phase not in ("vla_run", "go_rest"):
                    self._emit_idle_estop_ack = True
                if self._pending_task is not None:
                    cancelled_task = self._pending_task
                    self._pending_task = None
                if self._retract_pending and self._active_phase != "go_rest":
                    cancelled_retract_ids = list(self._retract_req_ids)
                    self._retract_req_ids.clear()
                    self._retract_pending = False
            self._wakeup_event.set()
            if cancelled_task is not None:
                _emit("task_result", task_id=cancelled_task["task_id"], ok=False, cancelled=True, stop_reason="estop_latched", error="E-Stop latched")
            for rid in cancelled_retract_ids:
                _emit("retract_result", request_id=rid, ok=False, reached_rest=False, reason="estop_preempted", error="E-Stop latched")
            self._hold_ack_event.wait(timeout=0.25)
        elif mtype == "reset_estop":
            with self._cmd_lock:
                self._sigusr1_flag = False
                self._estop_latched = False
                self._estop_event.clear()
                self._cancel_requested = False
            self._wakeup_event.set()
            _emit("estop_cleared", ok=True)
        elif mtype == "cancel_task":
            cancelled_task = None
            cancelled_retract_ids = []
            with self._cmd_lock:
                self._cancel_requested = True
                if self._pending_task is not None:
                    cancelled_task = self._pending_task
                    self._pending_task = None
                if self._retract_pending and self._active_phase != "go_rest":
                    cancelled_retract_ids = list(self._retract_req_ids)
                    self._retract_req_ids.clear()
                    self._retract_pending = False
            self._wakeup_event.set()
            if cancelled_task is not None:
                _emit("task_result", task_id=cancelled_task["task_id"], ok=False, cancelled=True, stop_reason="cancelled", error="Cancelled before start")
            for rid in cancelled_retract_ids:
                _emit("retract_result", request_id=rid, ok=False, reached_rest=False, reason="cancelled", error="Cancelled before start")
        elif mtype == "set_hand_present":
            with self._cmd_lock:
                self._hand_present_flag = bool(msg.get("hand_present", False))
            self._wakeup_event.set()
        elif mtype == "return_to_rest":
            req_id = str(msg.get("request_id") or f"retract-{int(time.time() * 1000)}")
            reason = str(msg.get("reason") or "operator_return_to_rest")
            req_release_mode = str(msg.get("release_mode") or "auto").strip().lower()
            if req_release_mode not in ("auto", "none", "open_and_lift", "carry_to_mat_and_release"):
                req_release_mode = "auto"
            if "hand_present" in msg:
                with self._cmd_lock:
                    self._hand_present_flag = bool(msg.get("hand_present", False))
            if self._switching_policy:
                _emit(
                    "retract_result",
                    request_id=req_id,
                    ok=False,
                    reached_rest=False,
                    reason="policy_switching",
                    trigger_reason=reason,
                    error="Policy switch in progress; wait until switch finishes",
                )
                return
            if self._is_estop_fast():
                _emit(
                    "retract_result",
                    request_id=req_id,
                    ok=False,
                    reached_rest=False,
                    reason="estop_latched",
                    trigger_reason=reason,
                    error="E-Stop latched; call reset_estop before Return-to-Rest",
                )
                return
            cancelled_pending: dict[str, Any] | None = None
            with self._cmd_lock:
                if req_id not in self._retract_req_ids:
                    self._retract_req_ids.append(req_id)
                if not self._retract_pending and self._active_phase != "go_rest":
                    self._retract_pending = True
                    self._retract_reason = reason
                    self._retract_release_mode = req_release_mode
                    self._retract_requested_at = time.monotonic()
                if self._pending_task is not None:
                    cancelled_pending = self._pending_task
                    self._pending_task = None
            self._wakeup_event.set()
            if cancelled_pending is not None:
                _emit(
                    "task_result",
                    task_id=cancelled_pending["task_id"],
                    ok=False,
                    cancelled=True,
                    stop_reason="preempted_by_return_to_rest",
                    error="Preempted before start by Return-to-Rest",
                )
        elif mtype == "run_task":
            tid = str(msg.get("task_id") or "")
            task_str = str(msg.get("task") or "")
            raw_dur = msg.get("max_duration_s") if msg.get("max_duration_s") is not None else msg.get("slice_timeout_s")
            max_dur = float(raw_dur if raw_dur is not None else self._default_max_duration_s)
            n_steps = msg.get("n_action_steps")
            stop_on_rest = bool(msg.get("stop_on_rest", self._stop_on_rest))
            if self._switching_policy:
                _emit("task_result", task_id=tid, ok=False, cancelled=True, stop_reason="policy_switching", error="Policy switch in progress")
                return
            if task_str not in self._allowed_tasks:
                _emit("task_result", task_id=tid, ok=False, error=f"Rejected non-canonical English task: {task_str!r}")
                return
            if self._is_estop_fast():
                _emit("task_result", task_id=tid, ok=False, cancelled=True, stop_reason="estop_latched", error="E-Stop latched")
                return
            replaced_pending: dict[str, Any] | None = None
            preempted_retract_ids: list[str] = []
            with self._cmd_lock:
                if self._pending_task is not None:
                    replaced_pending = self._pending_task
                if self._retract_pending and self._active_phase != "go_rest":
                    preempted_retract_ids = list(self._retract_req_ids)
                    self._retract_req_ids.clear()
                    self._retract_pending = False
                self._cancel_requested = False
                self._pending_task = {
                    "task_id": tid,
                    "task_str": task_str,
                    "max_duration_s": max_dur,
                    "n_action_steps": int(n_steps) if n_steps is not None else None,
                    "stop_on_rest": stop_on_rest,
                }
            self._wakeup_event.set()
            if replaced_pending is not None:
                _emit(
                    "task_result",
                    task_id=replaced_pending["task_id"],
                    ok=False,
                    cancelled=True,
                    stop_reason="preempted_by_new_task",
                    error="Preempted before start by newer VLA task",
                )
            for rid in preempted_retract_ids:
                _emit(
                    "retract_result",
                    request_id=rid,
                    ok=False,
                    reached_rest=False,
                    reason="preempted_by_new_task",
                    error="Preempted before start by new VLA task",
                )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--base-vlm", type=Path, default=None)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--policy-id", default="smolvla-sort-en3-96ep-v2")
    p.add_argument("--policy-family", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-action-steps", type=int, default=30)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--relay-dir", type=Path, default=None)
    p.add_argument("--sim-driver", action="store_true")
    p.add_argument("--cuda-sim-bus", action="store_true", help="Load real CUDA policy on virtual SO-101 bus (zero serial)")
    p.add_argument("--sim-duration-s", type=float, default=0.36)
    p.add_argument("--fast-retract", action="store_true", help="Disable real-time sleep in System 0 for CI tests")
    p.add_argument("--stop-on-rest", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--emit-warmup-stages", action="store_true")
    p.add_argument("--arm-hardware", action="store_true")
    p.add_argument("--follower-port", default="")
    p.add_argument("--follower-id", default="so101-follower")
    p.add_argument("--calibration-dir", type=Path, default=None)
    p.add_argument("--top-cam", default="")
    p.add_argument("--wrist-cam", default="")
    args = p.parse_args()

    if args.emit_warmup_stages:
        _emit("warmup_stage", step=1, total=4, label="校验工位配置与 Rest 安全包络…")
    rest_pose = load_rest_pose_from_profile(args.profile)
    default_max_dur, profile_stop_on_rest = load_rollout_defaults(args.profile)
    eff_stop_on_rest = profile_stop_on_rest if args.stop_on_rest is None else bool(args.stop_on_rest)
    retract_cfg = System0RetractConfig.from_profile_json(
        args.profile,
        control_hz=float(args.fps),
        real_time_sleep=not args.fast_retract,
    )
    protocol_id, allowed_tasks = load_profile_protocol(args.profile)
    relay = SharedFrameRelay(args.relay_dir) if args.relay_dir else None

    if args.sim_driver:
        driver: RobotDriverProtocol = SimulatedSortDriver(initial_joints_deg=rest_pose)
        bundle = None
        sim_mode = True
    elif args.cuda_sim_bus:
        if args.emit_warmup_stages:
            _emit("warmup_stage", step=2, total=4, label="正在加载 VLA 策略权重入显存…")
        from .policy_loader import load_warm_policy

        with contextlib.redirect_stdout(sys.stderr):
            bundle = load_warm_policy(
                args.checkpoint,
                base_vlm_dir=args.base_vlm,
                device=args.device,
                n_action_steps=args.n_action_steps,
            )
        driver = SimulatedSortDriver(
            initial_joints_deg=rest_pose,
            top_cam=args.top_cam or None,
            wrist_cam=args.wrist_cam or None,
            fps=args.fps,
        )
        sim_mode = False
    elif args.arm_hardware:
        if args.emit_warmup_stages:
            _emit("warmup_stage", step=2, total=4, label="正在加载 VLA 策略权重入 GPU 显存…")
        from .policy_loader import load_warm_policy

        with contextlib.redirect_stdout(sys.stderr):
            bundle = load_warm_policy(
                args.checkpoint,
                base_vlm_dir=args.base_vlm,
                device=args.device,
                n_action_steps=args.n_action_steps,
            )
        driver = SO101HardwareDriver(
            follower_port=args.follower_port,
            follower_id=args.follower_id,
            calibration_dir=args.calibration_dir or Path("hardware/calibration/follower"),
            top_cam=args.top_cam,
            wrist_cam=args.wrist_cam,
            fps=args.fps,
        )
        sim_mode = False
    else:
        raise SystemExit("Must pass --sim-driver, --cuda-sim-bus, or --arm-hardware")

    inferred_family = args.policy_family.strip().lower() or (
        bundle.policy_family
        if bundle is not None
        else ("pi05" if "pi05" in args.policy_id else ("groot" if "groot" in args.policy_id else "smolvla"))
    )
    with contextlib.redirect_stdout(sys.stderr):
        worker = WarmVlaWorker(
            driver=driver,
            policy_bundle=bundle,
            rest_pose_deg=rest_pose,
            retract_cfg=retract_cfg,
            relay=relay,
            policy_id=args.policy_id,
            policy_family=inferred_family,
            checkpoint_path=str(args.checkpoint),
            base_vlm_dir=args.base_vlm,
            device=args.device,
            n_action_steps=args.n_action_steps,
            protocol_id=protocol_id,
            allowed_tasks=allowed_tasks,
            fps=args.fps,
            default_max_duration_s=default_max_dur,
            stop_on_rest=eff_stop_on_rest,
            sim_mode=sim_mode,
            sim_duration_s=args.sim_duration_s,
            retract_real_time=not args.fast_retract,
            emit_warmup_stages=args.emit_warmup_stages,
        )
        return worker.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
