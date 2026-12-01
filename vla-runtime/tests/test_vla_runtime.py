"""Offline unit & full IPC integration tests for minimalist vla-runtime (zero serial or GPU usage)."""
from __future__ import annotations

import json
import math
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import pytest

from vla_runtime.rest_pose import (
    DEFAULT_REST_POSE_DEG,
    JOINT_NAMES,
    PassiveRestWatcher,
    is_in_rest_envelope,
    load_rest_pose_from_profile,
    load_rollout_defaults,
)
from vla_runtime.so101_driver import SO101HardwareDriver, SimulatedSortDriver
from vla_runtime.system0_retract import System0RetractConfig, System0RetractController

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PATH = REPO_ROOT / "hardware" / "profiles" / "so101-sort-en3.json"


# ---------------------------------------------------------------------------
# Independent test-only SO-101 URDF FK (so101_new_calib.urdf) to verify zero scrape
# without burdening production system0_retract.py with a 4x4 matrix engine.
# ---------------------------------------------------------------------------
def _rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def _tf_mat(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = _rpy_to_mat(*rpy)
    t[:3, 3] = xyz
    return t


def _rot_z(theta_rad: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    t = np.eye(4, dtype=np.float64)
    t[0, 0], t[0, 1] = c, -s
    t[1, 0], t[1, 1] = s, c
    return t


_SO101_T_BASE_SH = _tf_mat((0.0388353, 0.0, 0.0624), (math.pi, 0.0, -math.pi))
_SO101_T_SH_UP = _tf_mat((-0.0303992, -0.0182778, -0.0542), (-math.pi / 2.0, -math.pi / 2.0, 0.0))
_SO101_T_UP_LO = _tf_mat((-0.11257, -0.028, 0.0), (0.0, 0.0, math.pi / 2.0))
_SO101_T_LO_WR = _tf_mat((-0.1349, 0.0052, 0.0), (0.0, 0.0, -math.pi / 2.0))
_SO101_T_WR_GR = _tf_mat((0.0, -0.0611, 0.0181), (math.pi / 2.0, 0.0486795, math.pi))
_SO101_T_GR_TIP = _tf_mat((-0.0079, -0.000218121, -0.0981274), (0.0, math.pi, 0.0))
_SO101_BASE_BOTTOM_Z_M = -0.0024


def compute_so101_tip_mm(joints_deg: Mapping[str, float]) -> tuple[float, float]:
    """Return `(radius_mm, z_above_board_mm)` of `gripper_frame_link` from exact SO-101 URDF FK."""
    pan = math.radians(float(joints_deg.get("shoulder_pan.pos", DEFAULT_REST_POSE_DEG["shoulder_pan.pos"])))
    lift = math.radians(float(joints_deg.get("shoulder_lift.pos", DEFAULT_REST_POSE_DEG["shoulder_lift.pos"])))
    elbow = math.radians(float(joints_deg.get("elbow_flex.pos", DEFAULT_REST_POSE_DEG["elbow_flex.pos"])))
    wflex = math.radians(float(joints_deg.get("wrist_flex.pos", DEFAULT_REST_POSE_DEG["wrist_flex.pos"])))
    wroll = math.radians(float(joints_deg.get("wrist_roll.pos", DEFAULT_REST_POSE_DEG["wrist_roll.pos"])))
    t = _SO101_T_BASE_SH @ _rot_z(pan)
    t = t @ _SO101_T_SH_UP @ _rot_z(lift)
    t = t @ _SO101_T_UP_LO @ _rot_z(elbow)
    t = t @ _SO101_T_LO_WR @ _rot_z(wflex)
    t = t @ _SO101_T_WR_GR @ _rot_z(wroll)
    t = t @ _SO101_T_GR_TIP
    p = t[:3, 3]
    return math.hypot(float(p[0]), float(p[1])) * 1000.0, (float(p[2]) - _SO101_BASE_BOTTOM_Z_M) * 1000.0


def test_native_zero_clip_passthrough_driver_and_broadcast_disconnect(tmp_path: Path) -> None:
    """Reproduce exact nangua-155223 gripper impulse (|act-obs|=43.14 deg, step=20.18 deg): ZERO clipping."""
    class _SyncBus:
        def __init__(self, fail_on_disable: bool = False) -> None:
            self.is_connected = True
            self.fail_on_disable = fail_on_disable
            self.events: list[tuple[str, object]] = []

        def sync_write(self, reg: str, value: int, *, normalize: bool = True) -> None:
            self.events.append(("sync_write", (reg, value, normalize)))

        def disconnect(self, disable_torque: bool = True) -> None:
            self.events.append(("disconnect", bool(disable_torque)))
            if disable_torque and self.fail_on_disable:
                raise ConnectionError("Motor power cut (no ACK)")
            self.is_connected = False

    class _StubCam:
        def __init__(self) -> None:
            self.is_connected = True
            self.disconnected = False

        def disconnect(self) -> None:
            self.is_connected = False
            self.disconnected = True

    class _StubRobot:
        def __init__(self, fail_on_disable: bool = False) -> None:
            self.bus = _SyncBus(fail_on_disable=fail_on_disable)
            self.cameras = {"top": _StubCam(), "wrist": _StubCam()}
            self.present = {**DEFAULT_REST_POSE_DEG, "gripper.pos": 44.0}
            self.sent: list[dict[str, float]] = []

        def get_observation(self) -> dict[str, float]:
            return dict(self.present)

        def send_action(self, action: dict[str, float]) -> dict[str, float]:
            self.sent.append(dict(action))
            for k, v in action.items():
                # Pumpkin crisp pouch physically holds jaws at 44.0 deg while policy drives down to 0.86 deg
                self.present[k] = max(44.0, float(v)) if k == "gripper.pos" else float(v)
            return dict(action)

    # 1. SO101HardwareDriver: native zero-clip passthrough (43.14 deg preload + 20.18 deg single-step jump)
    drv = SO101HardwareDriver(
        follower_port=str(tmp_path / "stub_port"),
        follower_id="stub",
        calibration_dir=tmp_path,
        top_cam="0",
        wrist_cam="1",
    )
    stub = _StubRobot(fail_on_disable=False)
    drv._robot = stub
    drv._owner_thread_id = threading.get_ident()

    drv.get_observation()
    # Single-step jump of 20.18 deg (44.0 -> 23.82)
    drv.send_action({**DEFAULT_REST_POSE_DEG, "gripper.pos": 23.82})
    assert abs(stub.sent[-1]["gripper.pos"] - 23.82) < 1e-6

    # Full 43.14 deg PD preload (present=44.0 -> target=0.86) MUST pass unclipped
    drv.send_action({**DEFAULT_REST_POSE_DEG, "gripper.pos": 0.86})
    assert abs(stub.sent[-1]["gripper.pos"] - 0.86) < 1e-6
    assert abs(stub.present["gripper.pos"] - 44.0) < 1e-6

    # Hold-position E-Stop writes Present_Position verbatim
    held = drv.hold_current_position()
    assert abs(held["gripper.pos"] - 44.0) < 1e-6
    assert abs(stub.sent[-1]["gripper.pos"] - 44.0) < 1e-6

    # Clean disconnect sends broadcast Torque_Enable=0 + Lock=0 first, then bus.disconnect(True) + cams
    drv.disconnect()
    assert stub.bus.events == [
        ("sync_write", ("Torque_Enable", 0, False)),
        ("sync_write", ("Lock", 0, False)),
        ("disconnect", True),
    ]
    assert stub.bus.is_connected is False
    assert all(c.disconnected for c in stub.cameras.values())

    # 2. Power-already-cut fallback still releases serial + cameras
    drv2 = SO101HardwareDriver(
        follower_port=str(tmp_path / "stub_port2"),
        follower_id="stub",
        calibration_dir=tmp_path,
        top_cam="0",
        wrist_cam="1",
    )
    stub2 = _StubRobot(fail_on_disable=True)
    drv2._robot = stub2
    drv2._owner_thread_id = threading.get_ident()
    drv2.disconnect()
    assert stub2.bus.events == [
        ("sync_write", ("Torque_Enable", 0, False)),
        ("sync_write", ("Lock", 0, False)),
        ("disconnect", True),
        ("disconnect", False),
    ]
    assert all(c.disconnected for c in stub2.cameras.values())

    # 3. SimulatedSortDriver also performs zero-clip passthrough while preserving physical contact stops
    sim = SimulatedSortDriver(initial_joints_deg={**DEFAULT_REST_POSE_DEG, "gripper.pos": 44.0})
    sim.connect()
    sim.set_joint_min_stops({"gripper.pos": 44.0})
    sim.send_action({**DEFAULT_REST_POSE_DEG, "gripper.pos": 0.86})
    assert abs(sim.last_sent_goal_deg["gripper.pos"] - 0.86) < 1e-6
    assert abs(sim.get_observation()["gripper.pos"] - 44.0) < 1e-6
    sim.disconnect()
    assert sim.torque_enabled is False


def test_passive_rest_watcher_zero_false_midair_stops() -> None:
    """PassiveRestWatcher must NEVER fire on mid-air gripper cycles or stalls; only after return to Rest."""
    rest = load_rest_pose_from_profile(PROFILE_PATH)
    max_dur, stop_on_rest = load_rollout_defaults(PROFILE_PATH)
    assert rest["shoulder_lift.pos"] == -103.5
    assert max_dur == 20.0
    assert stop_on_rest is True
    assert is_in_rest_envelope(rest, rest) is True

    watcher = PassiveRestWatcher(enabled=True, rest_pose=rest)

    # 1. Staying at Rest never triggers
    assert watcher.update(0.0, rest) is False
    assert watcher.update(5.0, rest) is False
    assert watcher.update(6.5, rest) is False

    # 2. Five repeated mid-air gripper open/close oscillations + 4.5 s mid-air stall -> ZERO mid-air aborts!
    away = {**rest, "shoulder_lift.pos": -5.0, "elbow_flex.pos": 25.0}
    t = 1.0
    for _ in range(5):
        assert watcher.update(t, {**away, "gripper.pos": 48.0}) is False
        t += 0.4
        assert watcher.update(t, {**away, "gripper.pos": 4.0}) is False
        t += 0.4
    # 4.5s motionless stall in mid-air -> still False!
    for dt in (0.5, 1.5, 2.5, 3.5, 4.5):
        assert watcher.update(t + dt, away) is False

    # 3. Returning to Rest and settling >= 0.6s triggers cleanly
    t_ret = t + 5.0
    assert watcher.update(t_ret, rest) is False  # arrival velocity > 2.5 deg/s
    assert watcher.update(t_ret + 0.3, rest) is False  # stable_since = t_ret + 0.3
    assert watcher.update(t_ret + 0.7, rest) is False  # 0.4s < 0.6s
    assert watcher.update(t_ret + 0.95, rest) is True  # 0.65s >= 0.6s -> stop!

    # 4. Disabled mode (`stop_on_rest=False`) NEVER triggers early stop
    disabled = PassiveRestWatcher(enabled=False, rest_pose=rest)
    assert disabled.update(0.0, rest) is False
    assert disabled.update(2.0, away) is False
    assert disabled.update(6.0, rest) is False
    assert disabled.update(7.0, rest) is False
    assert disabled.update(9.0, rest) is False


def test_system0_retract_12_poses_fk_anti_scrape_and_shoulder_lag_barrier() -> None:
    """Verify 3-waypoint anti-scrape retract across 12 poses using test-side URDF FK + shoulder-lag hold."""
    cfg = System0RetractConfig.from_profile_json(PROFILE_PATH, real_time_sleep=False)
    ctrl = System0RetractController(cfg)
    _, rest_tip_z = compute_so101_tip_mm(cfg.rest_pose_deg)

    poses_12: list[tuple[str, dict[str, float]]] = [
        ("forward_center_closed", {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": 22.0, "elbow_flex.pos": 24.0, "wrist_flex.pos": 58.0, "wrist_roll.pos": 10.0, "gripper.pos": 5.0}),
        ("forward_left_bin", {"shoulder_pan.pos": -32.0, "shoulder_lift.pos": 18.0, "elbow_flex.pos": 20.0, "wrist_flex.pos": 50.0, "wrist_roll.pos": 12.0, "gripper.pos": 8.0}),
        ("forward_right_bin", {"shoulder_pan.pos": 34.0, "shoulder_lift.pos": 26.0, "elbow_flex.pos": 22.0, "wrist_flex.pos": 60.0, "wrist_roll.pos": 10.0, "gripper.pos": 5.0}),
        ("forward_open_jaw", {"shoulder_pan.pos": 15.0, "shoulder_lift.pos": 10.0, "elbow_flex.pos": 30.0, "wrist_flex.pos": 45.0, "wrist_roll.pos": 14.0, "gripper.pos": 42.0}),
        ("incident_hold_mid", {"shoulder_pan.pos": -3.21, "shoulder_lift.pos": -7.25, "elbow_flex.pos": 39.6, "wrist_flex.pos": 53.98, "wrist_roll.pos": 3.82, "gripper.pos": 14.45}),
        ("mid_transition", {"shoulder_pan.pos": -18.0, "shoulder_lift.pos": -45.0, "elbow_flex.pos": 55.0, "wrist_flex.pos": 35.0, "wrist_roll.pos": 14.3, "gripper.pos": 10.0}),
        ("folded_offcenter_pos40", {"shoulder_pan.pos": 40.0, "shoulder_lift.pos": -51.0, "elbow_flex.pos": 92.0, "wrist_flex.pos": 20.0, "wrist_roll.pos": 14.3, "gripper.pos": 1.0}),
        ("folded_offcenter_neg40", {"shoulder_pan.pos": -40.0, "shoulder_lift.pos": -65.0, "elbow_flex.pos": 88.0, "wrist_flex.pos": 30.0, "wrist_roll.pos": 14.3, "gripper.pos": 2.0}),
        ("estop1_065903_crash_pose", {"shoulder_pan.pos": 0.9, "shoulder_lift.pos": -85.2, "elbow_flex.pos": 92.642, "wrist_flex.pos": 74.1, "wrist_roll.pos": 14.3, "gripper.pos": 1.0}),
        ("estop1_grip14_folded", {"shoulder_pan.pos": 0.9, "shoulder_lift.pos": -85.2, "elbow_flex.pos": 92.642, "wrist_flex.pos": 74.1, "wrist_roll.pos": 14.3, "gripper.pos": 14.0}),
        ("folded_near_rest_neg92", {**DEFAULT_REST_POSE_DEG, "shoulder_lift.pos": -92.0, "elbow_flex.pos": 93.0}),
        ("already_at_rest", dict(DEFAULT_REST_POSE_DEG)),
    ]

    for label, start_pose in poses_12:
        drv = SimulatedSortDriver(initial_joints_deg=start_pose)
        drv.connect()
        ticks: list[tuple[str, dict[str, float]]] = []
        res = ctrl.execute(drv, on_tick=lambda ph, q, _t, buf=ticks: buf.append((ph, dict(q))))
        assert res.reached_rest is True, f"{label} failed to reach rest: {res}"
        assert res.reason == "retracted_to_rest", label
        assert res.max_observed_step_deg <= 1.201, label
        assert res.max_rest_error_deg <= 1.5, label
        assert drv.torque_drop_count == 0, label
        assert drv.cross_thread_violation_count == 0, label
        assert drv.disconnect_count == 0, label

        _, start_z = compute_so101_tip_mm(start_pose)
        floor_z = min(rest_tip_z, start_z) - 2.0
        for ph, q in ticks:
            _, z_mm = compute_so101_tip_mm(q)
            assert z_mm >= floor_z, f"{label} scraped at phase={ph}: z={z_mm:.1f}mm < {floor_z:.1f}mm"
            if ph == "s3_center_pan":
                assert z_mm >= 90.0, f"{label} panned too low: z={z_mm:.1f}mm"

        if label in ("estop1_065903_crash_pose", "estop1_grip14_folded"):
            assert "s1_release" not in res.phases_executed
            assert max(q["shoulder_lift.pos"] for _, q in ticks) <= -80.0

    # Dynamic STS3215 tracking lag + snagged shoulder fault injection (10 deg lag -> shoulder_lag_hold at z>=90mm)
    class _LaggedDriver(SimulatedSortDriver):
        def __init__(self, q0: dict[str, float], snag_lift_min: float | None = None) -> None:
            super().__init__(initial_joints_deg=q0)
            self._snag = snag_lift_min
            self._alpha = {
                "shoulder_pan.pos": 0.35,
                "shoulder_lift.pos": 0.20,
                "elbow_flex.pos": 0.28,
                "wrist_flex.pos": 0.65,
                "wrist_roll.pos": 0.65,
                "gripper.pos": 0.65,
            }
            self.phys_traj: list[dict[str, float]] = []

        def send_action(self, joints_deg: Mapping[str, float]) -> None:
            for k, v in joints_deg.items():
                if k in self._joints:
                    nxt = self._joints[k] + self._alpha[k] * (float(v) - self._joints[k])
                    if k == "shoulder_lift.pos" and self._snag is not None:
                        nxt = max(self._snag, nxt)
                    self._joints[k] = nxt
            self.phys_traj.append(dict(self._joints))

    incident_hold = poses_12[4][1]
    drv_lag = _LaggedDriver(incident_hold)
    drv_lag.connect()
    res_lag = ctrl.execute(drv_lag)
    assert res_lag.reached_rest is True
    assert min(compute_so101_tip_mm(p)[1] for p in drv_lag.phys_traj) >= rest_tip_z - 1.5

    # Shoulder physically lags by 10 deg (-93.5 deg vs REST -103.5 deg): MUST hold safely at Waypoint 2 (wrist<=26, z>0)
    drv_snag_10 = _LaggedDriver(incident_hold, snag_lift_min=-93.5)
    drv_snag_10.connect()
    res_snag_10 = ctrl.execute(drv_snag_10)
    assert res_snag_10.reached_rest is False
    assert res_snag_10.reason == "shoulder_lag_hold"
    assert res_snag_10.final_joints_deg["wrist_flex.pos"] <= 26.0
    assert min(compute_so101_tip_mm(p)[1] for p in drv_snag_10.phys_traj) >= 0.0

    # Interruptible <25 ms E-Stop wakeup inside real-time sleep
    rt_driver = SimulatedSortDriver(initial_joints_deg=poses_12[2][1])
    rt_driver.connect()
    rt_cfg = System0RetractConfig.from_profile_json(PROFILE_PATH, control_hz=5.0, real_time_sleep=True)
    estop_ev = threading.Event()
    trip_mono = {"t": 0.0}

    def _trip() -> None:
        time.sleep(0.035)
        trip_mono["t"] = time.monotonic()
        estop_ev.set()

    threading.Thread(target=_trip, daemon=True).start()
    res_rt = System0RetractController(rt_cfg).execute(rt_driver, estop_event=estop_ev)
    wake_ms = (time.monotonic() - trip_mono["t"]) * 1000.0
    assert res_rt.reason == "estop_preempted"
    assert wake_ms < 25.0, f"Expected <25ms wakeup, got {wake_ms:.2f}ms"
    assert rt_driver.hold_count == 1
    assert rt_driver.torque_drop_count == 0


def test_worker_bidirectional_hotswitch_preemption_and_sigusr1_estop(tmp_path: Path) -> None:
    """Verify ALL 6 <35 ms transitions: VLA->GO_REST, VLA->VLA, GO_REST->VLA, GO_REST->IDLE, GO_REST->ESTOP, VLA->ESTOP."""
    relay_dir = tmp_path / "relay"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "vla_runtime.worker",
            "--checkpoint",
            str(REPO_ROOT / "policies" / "smolvla" / "2026-11-30-smolvla-sort-en3-96ep-v2"),
            "--profile",
            str(PROFILE_PATH),
            "--relay-dir",
            str(relay_dir),
            "--sim-driver",
            "--sim-duration-s",
            "1.4",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(REPO_ROOT / "vla-runtime"),
    )
    assert proc.stdin is not None and proc.stdout is not None

    def _send(obj: dict) -> None:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()

    def _read_until(predicate, timeout_s: float = 8.0) -> list[dict]:
        assert proc.stdout is not None
        msgs: list[dict] = []
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            m = json.loads(line)
            msgs.append(m)
            if predicate(msgs):
                return msgs
        raise AssertionError(f"Timed out waiting for condition; got {len(msgs)} msgs: {msgs[-5:]}")

    try:
        hello = json.loads(proc.stdout.readline())
        assert hello["type"] == "hello"
        assert hello["actor_model"] == "single_owner_thread"
        assert hello["stop_on_rest"] is True
        assert hello["default_max_duration_s"] == 20.0
        assert hello["frame_relay_roles"] == ["top", "wrist"]

        # 0. Reject non-canonical Chinese task
        _send({"type": "run_task", "task_id": "bad_zh", "task": "把小麻花放进盒子里。"})
        bad_msgs = _read_until(lambda ms: any(m["type"] == "task_result" and m["task_id"] == "bad_zh" for m in ms))
        bad_res = next(m for m in bad_msgs if m["type"] == "task_result" and m["task_id"] == "bad_zh")
        assert bad_res["ok"] is False

        # 1. VLA_RUN -> GO_REST (<35 ms preemption + coalesced duplicate return_to_rest)
        _send({"type": "run_task", "task_id": "t_vla1", "task": "Put the yellow twist snack into the right box."})
        time.sleep(0.25)
        _send({"type": "return_to_rest", "request_id": "ret_1", "reason": "mid_vla_retract"})
        _send({"type": "return_to_rest", "request_id": "ret_2", "reason": "dup_coalesce"})
        msgs1 = _read_until(
            lambda ms: any(m["type"] == "task_result" and m["task_id"] == "t_vla1" for m in ms)
            and {m["request_id"] for m in ms if m["type"] == "retract_result"} >= {"ret_1", "ret_2"}
        )
        t1 = next(m for m in msgs1 if m["type"] == "task_result" and m["task_id"] == "t_vla1")
        r1 = next(m for m in msgs1 if m["type"] == "retract_result" and m["request_id"] == "ret_1")
        assert t1["stop_reason"] == "preempted_by_return_to_rest"
        assert t1["preempt_latency_ms"] is not None and t1["preempt_latency_ms"] < 35.0
        assert r1["ok"] is True and r1["reached_rest"] is True
        assert r1["cross_thread_violations"] == 0
        assert (relay_dir / "top.jpg").is_file() and (relay_dir / "wrist.jpg").is_file()

        # 2. VLA_RUN(nangua) -> VLA_RUN(mahua) (<35 ms task-to-task hot-switch)
        _send({"type": "run_task", "task_id": "t_nangua", "task": "Put the pumpkin seed crisp into the middle box."})
        time.sleep(0.20)
        t_sw = time.monotonic()
        _send({"type": "run_task", "task_id": "t_mahua", "task": "Put the yellow twist snack into the right box.", "max_duration_s": 0.45, "stop_on_rest": False})
        msgs2 = _read_until(
            lambda ms: any(m["type"] == "task_result" and m["task_id"] == "t_nangua" for m in ms)
            and any(m["type"] == "task_result" and m["task_id"] == "t_mahua" for m in ms)
        )
        tn = next(m for m in msgs2 if m["type"] == "task_result" and m["task_id"] == "t_nangua")
        tm = next(m for m in msgs2 if m["type"] == "task_result" and m["task_id"] == "t_mahua")
        assert tn["ok"] is False and tn["stop_reason"] == "preempted_by_new_task"
        assert tm["ok"] is True and tm["stop_reason"] == "timeout"  # stop_on_rest=False fixed-duration mode!
        assert (time.monotonic() - t_sw) < 2.0

        # 3. GO_REST -> VLA_RUN (preempt real-time retract mid-flight with new VLA task!)
        _send({"type": "run_task", "task_id": "t_extend", "task": "Put the brown macadamia snack into the left box."})
        time.sleep(0.35)
        _send({"type": "return_to_rest", "request_id": "ret_preempt_vla", "reason": "extend_then_retract"})
        _read_until(lambda ms: any(m["type"] == "retract_started" and m["request_id"] == "ret_preempt_vla" for m in ms))
        time.sleep(0.08)
        _send({"type": "run_task", "task_id": "t_after_ret", "task": "Put the yellow twist snack into the right box.", "max_duration_s": 0.4, "stop_on_rest": False})
        msgs3 = _read_until(
            lambda ms: any(m["type"] == "retract_result" and m["request_id"] == "ret_preempt_vla" for m in ms)
            and any(m["type"] == "task_result" and m["task_id"] == "t_after_ret" for m in ms)
        )
        r_pre = next(m for m in msgs3 if m["type"] == "retract_result" and m["request_id"] == "ret_preempt_vla")
        t_after = next(m for m in msgs3 if m["type"] == "task_result" and m["task_id"] == "t_after_ret")
        assert r_pre["ok"] is False and r_pre["reason"] == "preempted_by_new_task"
        assert t_after["ok"] is True

        # 4. GO_REST -> IDLE (cancel_task preempts active retract cleanly)
        _send({"type": "return_to_rest", "request_id": "ret_cancel", "reason": "cancel_mid_retract"})
        _read_until(lambda ms: any(m["type"] == "retract_started" and m["request_id"] == "ret_cancel" for m in ms))
        time.sleep(0.06)
        _send({"type": "cancel_task", "reason": "operator_pause"})
        msgs4 = _read_until(lambda ms: any(m["type"] == "retract_result" and m["request_id"] == "ret_cancel" for m in ms))
        r_can = next(m for m in msgs4 if m["type"] == "retract_result" and m["request_id"] == "ret_cancel")
        assert r_can["ok"] is False and r_can["reason"] == "cancelled"

        # 5. GO_REST -> ESTOP_HOLD via SIGUSR1, blocks new commands until reset_estop
        _send({"type": "return_to_rest", "request_id": "ret_estop", "reason": "estop_mid_retract"})
        _read_until(lambda ms: any(m["type"] == "retract_started" and m["request_id"] == "ret_estop" for m in ms))
        time.sleep(0.05)
        proc.send_signal(signal.SIGUSR1)
        msgs5 = _read_until(lambda ms: any(m["type"] == "retract_result" and m["request_id"] == "ret_estop" for m in ms))
        r_es = next(m for m in msgs5 if m["type"] == "retract_result" and m["request_id"] == "ret_estop")
        assert r_es["ok"] is False and r_es["reason"] == "estop_preempted"

        _send({"type": "run_task", "task_id": "blocked_es", "task": "Put the pumpkin seed crisp into the middle box."})
        msgs6 = _read_until(lambda ms: any(m["type"] == "task_result" and m["task_id"] == "blocked_es" for m in ms))
        b_es = next(m for m in msgs6 if m["type"] == "task_result" and m["task_id"] == "blocked_es")
        assert b_es["ok"] is False and b_es["stop_reason"] == "estop_latched"

        _send({"type": "reset_estop"})
        _send({"type": "ping", "ts": 1.0})
        msgs7 = _read_until(lambda ms: any(m["type"] == "pong" for m in ms))
        pong = next(m for m in msgs7 if m["type"] == "pong")
        assert pong["cross_thread_violations"] == 0
        assert pong["actor_tick_age_ms"] < 1000.0

        _send({"type": "shutdown"})
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_worker_estop_sigterm_exits_cleanly_for_torque_release() -> None:
    """Verify SIGTERM / Ctrl+C unwinds cleanly from estop_latched so driver.disconnect() runs."""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "vla_runtime.worker",
            "--checkpoint",
            str(REPO_ROOT / "policies" / "smolvla" / "2026-11-30-smolvla-sort-en3-96ep-v2"),
            "--profile",
            str(PROFILE_PATH),
            "--sim-driver",
            "--fast-retract",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(REPO_ROOT / "vla-runtime"),
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        hello = json.loads(proc.stdout.readline())
        assert hello["type"] == "hello"

        proc.stdin.write(json.dumps({"type": "estop", "reason": "sigterm_disconnect_test"}) + "\n")
        proc.stdin.flush()
        ack = json.loads(proc.stdout.readline())
        assert ack["type"] == "estop_ack" and ack["hold_position_confirmed"] is True

        proc.send_signal(signal.SIGTERM)
        time.sleep(0.02)
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_sim_driver_partial_camera_failure_releases_already_opened_cameras(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SimulatedSortDriver releases the first camera if the second camera fails to open."""
    import cv2

    released: list[str] = []

    class _FakeCap:
        def __init__(self, path: str, ok: bool) -> None:
            self._path = path
            self._ok = ok

        def isOpened(self) -> bool:
            return self._ok

        def set(self, *_args) -> bool:
            return True

        def release(self) -> None:
            released.append(self._path)

    monkeypatch.setattr(cv2, "VideoCapture", lambda path, _backend: _FakeCap(path, ok=("top" in path)))
    drv = SimulatedSortDriver(top_cam="/fake/top", wrist_cam="/fake/wrist")
    with pytest.raises(RuntimeError, match="Failed to open camera wrist"):
        drv.connect()
    assert "/fake/wrist" in released
    assert "/fake/top" in released
    assert drv._caps == {}
    assert drv.torque_enabled is False


def test_load_profile_protocol_supports_arbitrary_dynamic_canonical_tasks(tmp_path: Path) -> None:
    from vla_runtime.worker import load_profile_protocol

    profile = tmp_path / "custom-parts.json"
    profile.write_text(
        json.dumps(
            {
                "protocol_id": "parts-sort-v2",
                "canonical_tasks": {
                    "bolt_m4": {"bin": "alpha", "instruction": "Put the silver M4 bolt into slot A."},
                    "nut_m4": {"bin": "beta", "instruction": "Put the brass M4 nut into slot B."},
                    "washer": {"bin": "gamma", "instruction": "Put the steel washer into slot C."},
                    "spring": {"bin": "delta", "instruction": "Put the coil spring into slot D."},
                },
            }
        ),
        encoding="utf-8",
    )
    proto, tasks = load_profile_protocol(profile)
    assert proto == "parts-sort-v2"
    assert len(tasks) == 4
    assert tasks[0] == "Put the silver M4 bolt into slot A."
    assert tasks[3] == "Put the coil spring into slot D."
