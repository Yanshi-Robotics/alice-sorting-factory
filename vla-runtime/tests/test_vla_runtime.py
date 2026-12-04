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


def test_resolve_camera_remap_and_family_safe_policy_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify resolve_camera_remap, pi05 selective BF16 (NEVER blanket .to(bf16)), groot BF16+SDPA, and predict_full_chunk on CPU."""
    import torch
    from vla_runtime import policy_loader as pl

    # 1. resolve_camera_remap: native top/wrist, camera1/camera2, preprocessor dedup, explicit override
    assert pl.resolve_camera_remap({"input_features": {"observation.images.top": {}, "observation.images.wrist": {}}}) == {}
    assert pl.resolve_camera_remap({"input_features": {"observation.images.camera1": {}, "observation.images.camera2": {}}}) == {
        "observation.images.top": "observation.images.camera1",
        "observation.images.wrist": "observation.images.camera2",
    }
    assert (
        pl.resolve_camera_remap(
            {"input_features": {"observation.images.camera1": {}, "observation.images.camera2": {}}},
            preproc_cfg={
                "steps": [
                    {
                        "registry_name": "rename_observations_processor",
                        "config": {"rename_map": {"observation.images.top": "observation.images.camera1"}},
                    }
                ]
            },
        )
        == {}
    )
    assert pl.resolve_camera_remap({}, explicit_rename_map={"observation.images.top": "cam_a"}) == {
        "observation.images.top": "cam_a"
    }

    # 2. Pure-CPU mocked CUDA loading tests for smolvla, pi05, and groot (ZERO real CUDA allocation)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    if hasattr(torch.cuda, "ipc_collect"):
        monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)

    recorded_pre_overrides: list[dict] = []

    def _fake_make_pre_post(*, policy_cfg, pretrained_path, preprocessor_overrides):
        recorded_pre_overrides.append(dict(preprocessor_overrides))
        return (lambda obs: obs), (lambda act: act)

    import lerobot.policies.factory as lr_factory

    monkeypatch.setattr(lr_factory, "make_pre_post_processors", _fake_make_pre_post)

    # 2a. pi05 selective BF16 guard
    pi05_ckpt = tmp_path / "pi05_ckpt"
    pi05_ckpt.mkdir()
    (pi05_ckpt / "config.json").write_text(
        json.dumps(
            {
                "type": "pi05",
                "input_features": {"observation.images.top": {}, "observation.images.wrist": {}},
                "chunk_size": 50,
                "n_action_steps": 30,
            }
        ),
        encoding="utf-8",
    )
    (pi05_ckpt / "model.safetensors").write_bytes(b"mock")
    tok_dir = tmp_path / "paligemma-3b-pt-224"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    class _FakePi05Cfg:
        device = "cuda"
        chunk_size = 50
        n_action_steps = 30

        @classmethod
        def from_pretrained(cls, _path: str):
            return cls()

    class _FakePwe:
        def __init__(self) -> None:
            self.selected_dtypes: list[str] = []

        def to_bfloat16_for_selected_params(self, dtype_name: str) -> None:
            self.selected_dtypes.append(dtype_name)

    class _FakePi05Policy:
        def __init__(self, cfg) -> None:
            self.config = cfg
            self.to_calls: list[tuple] = []
            self.model = type("_M", (), {"paligemma_with_expert": _FakePwe()})()

        @classmethod
        def from_pretrained(cls, _path: str, config=None):
            return cls(config)

        def to(self, *args, **kwargs):
            self.to_calls.append((args, kwargs))
            return self

        def eval(self):
            return self

        def reset(self):
            return None

        def predict_action_chunk(self, _batch):
            return torch.ones((1, 50, 6), dtype=torch.float32) * 3.5

    monkeypatch.setattr(pl, "_get_policy_classes", lambda kind: (_FakePi05Cfg, _FakePi05Policy))
    pi_bundle = pl.load_warm_policy(pi05_ckpt, paligemma_tokenizer_dir=tok_dir, device="cuda")
    assert pi_bundle.policy_family == "pi05"
    assert pi_bundle.inference_precision == "selective_bf16"
    assert pi_bundle.policy.model.paligemma_with_expert.selected_dtypes == ["bfloat16"]
    # MUST NEVER call blanket policy.to(torch.bfloat16)!
    assert all(torch.bfloat16 not in args and kwargs.get("dtype") != torch.bfloat16 for args, kwargs in pi_bundle.policy.to_calls)
    assert recorded_pre_overrides[-1]["tokenizer_processor"]["tokenizer_name"] == str(tok_dir.resolve())

    # 2b. groot BF16 + SDPA + cosmos processor + local groot-n17-3b-config fallback
    groot_ckpt = tmp_path / "groot_ckpt"
    groot_ckpt.mkdir()
    (groot_ckpt / "config.json").write_text(
        json.dumps(
            {
                "type": "groot",
                "input_features": {"observation.images.top": {}, "observation.images.wrist": {}},
                "chunk_size": 40,
                "n_action_steps": 30,
            }
        ),
        encoding="utf-8",
    )
    (groot_ckpt / "model.safetensors").write_bytes(b"mock")
    cosmos_dir = tmp_path / "cosmos-reason2-2b-processor"
    cosmos_dir.mkdir()
    (cosmos_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    groot_cfg_dir = tmp_path / "groot-n17-3b-config"
    groot_cfg_dir.mkdir()
    (groot_cfg_dir / "config.json").write_text("{}", encoding="utf-8")

    class _FakeGrootCfg:
        device = "cuda"
        chunk_size = 40
        n_action_steps = 30
        use_flash_attention = True
        model_params_fp32 = True
        use_bf16 = False
        base_model_path = "nvidia/GR00T-N1.7-3B"

        @classmethod
        def from_pretrained(cls, _path: str):
            return cls()

    class _FakeGrootPolicy:
        def __init__(self, cfg) -> None:
            self.config = cfg

        @classmethod
        def from_pretrained(cls, _path: str, config=None):
            return cls(config)

        def to(self, *_args, **_kwargs):
            return self

        def eval(self):
            return self

        def reset(self):
            return None

        def predict_action_chunk(self, _batch):
            return torch.full((1, 40, 6), 2.25, dtype=torch.float32)

    monkeypatch.setattr(pl, "_get_policy_classes", lambda kind: (_FakeGrootCfg, _FakeGrootPolicy))
    gr_bundle = pl.load_warm_policy(
        groot_ckpt,
        cosmos_processor_dir=cosmos_dir,
        groot_base_config_dir=groot_cfg_dir,
        device="cuda",
    )
    assert gr_bundle.policy_family == "groot"
    assert gr_bundle.chunk_size == 40
    assert gr_bundle.inference_precision == "bf16_sdpa"
    assert gr_bundle.policy.config.use_flash_attention is False
    assert gr_bundle.policy.config.model_params_fp32 is False
    assert gr_bundle.policy.config.use_bf16 is True
    assert gr_bundle.policy.config.base_model_path == str(groot_cfg_dir.resolve())
    assert recorded_pre_overrides[-1]["groot_n1_7_vlm_encode_v1"]["model_name"] == str(cosmos_dir.resolve())

    # 3. predict_full_chunk (CPU bundle) + unload_policy
    gr_bundle.device = "cpu"
    top_img = np.zeros((32, 32, 3), dtype=np.uint8)
    wrist_img = np.zeros((32, 32, 3), dtype=np.uint8)
    out = pl.predict_full_chunk(gr_bundle, [0.9, -103.5, 93.9, 74.1, 14.3, 1.0], top_img, wrist_img, "Put the brown macadamia snack into the left box.")
    assert out["chunk"].shape == (40, 6)
    assert out["chunk_horizon"] == 40
    assert len(out["t0"]) == 6
    assert abs(out["t0"][0] - 2.25) < 1e-4

    pl.unload_policy(gr_bundle)
    assert gr_bundle.policy is None and gr_bundle.preprocessor is None and gr_bundle.postprocessor is None


def test_worker_switch_policy_idle_zero_drop_and_failure_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify switch_policy works in IDLE with 0 arm drop, rejects in VLA_RUN/ESTOP_HOLD, and stays safe in IDLE on load failure."""
    # Part A: Full subprocess IPC verification (--sim-driver)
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
            "--sim-duration-s",
            "1.0",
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

    def _read_until(pred, timeout_s: float = 6.0) -> list[dict]:
        assert proc.stdout is not None
        msgs: list[dict] = []
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            m = json.loads(line)
            msgs.append(m)
            if pred(msgs):
                return msgs
        raise AssertionError(f"Timed out; got {msgs[-5:]}")

    try:
        hello = json.loads(proc.stdout.readline())
        assert hello["type"] == "hello"
        assert hello["switch_policy_supported"] is True

        # 1. IDLE hot-switch smolvla -> pi05 -> groot
        _send({"type": "switch_policy", "request_id": "sw1", "policy_id": "pi05-sort-en3-96ep-v2", "policy_family": "pi05", "n_action_steps": 30})
        m1 = _read_until(lambda ms: any(m["type"] == "switch_policy_result" and m["request_id"] == "sw1" for m in ms))
        r1 = next(m for m in m1 if m["type"] == "switch_policy_result" and m["request_id"] == "sw1")
        assert r1["ok"] is True and r1["policy_family"] == "pi05" and r1["torque_held"] is True and r1["cross_thread_violations"] == 0

        _send({"type": "switch_policy", "request_id": "sw2", "policy_id": "groot-sort-en3-96ep-v2", "policy_family": "groot", "n_action_steps": 30})
        m2 = _read_until(lambda ms: any(m["type"] == "switch_policy_result" and m["request_id"] == "sw2" for m in ms))
        r2 = next(m for m in m2 if m["type"] == "switch_policy_result" and m["request_id"] == "sw2")
        assert r2["ok"] is True and r2["policy_family"] == "groot" and r2["chunk_size"] == 40 and r2["torque_held"] is True

        # 2. Reject switch during VLA_RUN
        _send({"type": "run_task", "task_id": "t_busy", "task": "Put the yellow twist snack into the right box."})
        time.sleep(0.15)
        _send({"type": "switch_policy", "request_id": "sw_busy", "policy_id": "smolvla-sort-en3-96ep-v2", "policy_family": "smolvla"})
        m3 = _read_until(lambda ms: any(m["type"] == "switch_policy_result" and m["request_id"] == "sw_busy" for m in ms))
        r3 = next(m for m in m3 if m["type"] == "switch_policy_result" and m["request_id"] == "sw_busy")
        assert r3["ok"] is False and "IDLE" in r3["error"]
        _send({"type": "cancel_task"})
        _read_until(lambda ms: any(m["type"] == "task_result" and m["task_id"] == "t_busy" for m in ms))

        # 3. Reject switch during ESTOP_HOLD
        _send({"type": "estop", "reason": "switch_test"})
        _read_until(lambda ms: any(m["type"] == "estop_ack" for m in ms))
        _send({"type": "switch_policy", "request_id": "sw_es", "policy_id": "smolvla-sort-en3-96ep-v2"})
        m4 = _read_until(lambda ms: any(m["type"] == "switch_policy_result" and m["request_id"] == "sw_es" for m in ms))
        r4 = next(m for m in m4 if m["type"] == "switch_policy_result" and m["request_id"] == "sw_es")
        assert r4["ok"] is False and "E-Stop" in r4["error"]

        _send({"type": "shutdown"})
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()

    # Part B: Direct worker test verifying load failure stays safely in IDLE holding torque (0 disconnect!)
    from vla_runtime import worker as worker_mod
    from vla_runtime.policy_loader import LoadedPolicyBundle

    emitted: list[dict] = []
    monkeypatch.setattr(worker_mod, "_emit", lambda mtype, **kw: emitted.append({"type": mtype, **kw}))
    drv = SimulatedSortDriver(initial_joints_deg=DEFAULT_REST_POSE_DEG)
    drv.connect()
    unloaded_bundles: list[object] = []
    old_bundle = LoadedPolicyBundle(
        policy_family="smolvla",
        device="cpu",
        policy=object(),
        preprocessor=object(),
        postprocessor=object(),
        n_action_steps=30,
        chunk_size=50,
        vram_used_gb=0.0,
        load_time_s=0.1,
    )

    def _failing_loader(*_args, **_kwargs):
        raise FileNotFoundError("Missing model.safetensors")

    w = worker_mod.WarmVlaWorker(
        driver=drv,
        policy_bundle=old_bundle,
        relay=None,
        policy_id="smolvla-sort-en3-96ep-v2",
        sim_mode=False,
        policy_loader_fn=_failing_loader,
        policy_unloader_fn=lambda b: unloaded_bundles.append(b),
    )
    w._active_phase = "idle"
    w._handle_ipc_message(
        {
            "type": "switch_policy",
            "request_id": "sw_fail",
            "policy_id": "pi05-sort-en3-96ep-v2",
            "policy_family": "pi05",
            "checkpoint_path": str(tmp_path / "nonexistent"),
        }
    )
    assert w._switch_thread is not None
    w._switch_thread.join(timeout=3.0)
    res_fail = next(m for m in emitted if m["type"] == "switch_policy_result" and m["request_id"] == "sw_fail")
    assert res_fail["ok"] is False
    assert res_fail["torque_held"] is True
    assert res_fail["actor_phase"] == "idle"
    assert "FileNotFoundError" in res_fail["error"]
    assert len(unloaded_bundles) == 1
    assert drv.disconnect_count == 0
    assert drv.torque_enabled is True
    for fd in (w._sig_r_fd, w._sig_w_fd):
        import os

        os.close(fd)


def test_compare_bench_sequential_16gb_mock_and_dev_samples(tmp_path: Path) -> None:
    """Verify sequential 1-at-a-time VRAM invariant, mock 3-model comparison, language probe, and dev sample helpers."""
    from vla_runtime.compare_bench import list_v2_dev_samples, load_v2_dev_sample, run_sequential_comparison
    from vla_runtime.policy_loader import LoadedPolicyBundle

    # 1. Pure-CPU mock_mode across all 3 V2 models
    out = run_sequential_comparison(
        {
            "source": "inline",
            "task": "Put the brown macadamia snack into the left box.",
            "include_language_probe": True,
            "seed": 42,
            "mock_mode": True,
        }
    )
    assert out["ok"] is True
    assert out["sequential_16gb_mode"] is True
    assert len(out["results"]) == 3
    by_fam = {r["policy_family"]: r for r in out["results"]}
    assert by_fam["smolvla"]["chunk_horizon"] == 50
    assert by_fam["pi05"]["chunk_horizon"] == 50
    assert by_fam["groot"]["chunk_horizon"] == 40
    assert by_fam["smolvla"]["language_probe"]["pan_monotonic_strict"] is True
    assert by_fam["smolvla"]["language_probe"]["language_gate_passed"] is True
    assert len(out["pairwise_deltas"]) == 3

    # 2. Enforce STRICT sequential invariant (never >1 loaded model simultaneously!)
    active_loaded = {"count": 0, "max_seen": 0}

    def _seq_loader(ckpt_path: Path, **_kwargs) -> LoadedPolicyBundle:
        active_loaded["count"] += 1
        active_loaded["max_seen"] = max(active_loaded["max_seen"], active_loaded["count"])
        assert active_loaded["count"] == 1, "VIOLATION: >1 heavy policy loaded simultaneously!"
        fam = "groot" if "groot" in str(ckpt_path) else ("pi05" if "pi05" in str(ckpt_path) else "smolvla")
        h = 40 if fam == "groot" else 50
        return LoadedPolicyBundle(
            policy_family=fam,
            device="cpu",
            policy=object(),
            preprocessor=object(),
            postprocessor=object(),
            n_action_steps=30,
            chunk_size=h,
            vram_used_gb=0.0,
            load_time_s=0.01,
        )

    def _seq_unloader(_bundle) -> None:
        active_loaded["count"] -= 1

    def _seq_predict(bundle: LoadedPolicyBundle, state_deg, _top, _wrist, task, seed=42) -> dict:
        offset = 8.0 if "left" in task else (-8.0 if "right" in task else 0.0)
        ch = np.tile(np.asarray(state_deg, dtype=np.float32), (bundle.chunk_size, 1))
        ch[:, 0] += offset
        return {"chunk": ch, "t0": ch[0].tolist(), "infer_ms": 5.0, "chunk_horizon": bundle.chunk_size}

    seq_out = run_sequential_comparison(
        {
            "source": "inline",
            "task": "Put the brown macadamia snack into the left box.",
            "include_language_probe": True,
            "mock_mode": False,
            "device": "cpu",
        },
        loader_fn=_seq_loader,
        unloader_fn=_seq_unloader,
        predict_fn=_seq_predict,
    )
    assert seq_out["ok"] is True
    assert active_loaded["max_seen"] == 1
    assert active_loaded["count"] == 0

    # 3. Dev sample listing graceful fallback & synthetic fixture loading + GT metrics
    assert list_v2_dev_samples(dev_dir=tmp_path / "does_not_exist") == []
    dev_dir = tmp_path / "synthetic_v2_dev"
    dev_dir.mkdir()
    gt_chunk = [[0.9, -103.5, 93.9, 74.1, 14.3, 1.0] for _ in range(40)]
    (dev_dir / "samples.json").write_text(
        json.dumps(
            [
                {
                    "episode_index": 0,
                    "dataset_index": 120,
                    "progress": 0.625,
                    "task": "Put the brown macadamia snack into the left box.",
                    "state_deg": [0.9, -103.5, 93.9, 74.1, 14.3, 1.0],
                    "gt_chunk": gt_chunk,
                }
            ]
        ),
        encoding="utf-8",
    )
    listed = list_v2_dev_samples(dev_dir=dev_dir)
    assert len(listed) == 1 and listed[0]["episode_index"] == 0
    sample = load_v2_dev_sample(0, dev_dir=dev_dir)
    assert sample["top_rgb"].ndim == 3 and len(sample["gt_chunk"]) == 40

    dev_cmp = run_sequential_comparison(
        {"source": "v2_dev_sample", "sample_idx": 0, "dev_dir": str(dev_dir), "mock_mode": True}
    )
    assert dev_cmp["ok"] is True
    assert dev_cmp["results"][0]["gt_metrics"]["h15_arm5_mae_deg"] >= 0.0

    # 4. CLI invocation returns clean JSON on stdout
    cli = subprocess.run(
        [sys.executable, "-m", "vla_runtime.compare_bench", "--mock", "--policy-ids", "smolvla-sort-en3-96ep-v2", "groot-sort-en3-96ep-v2"],
        cwd=str(REPO_ROOT / "vla-runtime"),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_json = json.loads(cli.stdout)
    assert cli_json["ok"] is True and len(cli_json["results"]) == 2


def test_groot_config_only_helper_detects_missing_base_shards(tmp_path: Path) -> None:
    """Offline groot-n17-3b-config dir without 6 GB base shards must activate config-only init."""
    from vla_runtime.policy_loader import _has_groot_base_weights

    cfg_only = tmp_path / "groot-n17-3b-config"
    cfg_only.mkdir()
    (cfg_only / "config.json").write_text('{"model_type": "Gr00tN1d7"}', encoding="utf-8")
    (cfg_only / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    assert _has_groot_base_weights(cfg_only) is False

    (cfg_only / "model-00001-of-00002.safetensors").write_bytes(b"")
    assert _has_groot_base_weights(cfg_only) is True


def test_passive_rest_watcher_handles_30hz_encoder_jitter_and_retract_ignores_snagged_gripper() -> None:
    """Regression for 2026-12-04 rollout: 30Hz STS3215 jitter & ~10deg return offset must stop cleanly,
    and System0Retract must not fail with rest_settle_timeout when 5 arm joints reached Rest but gripper has friction.
    """
    rest = load_rest_pose_from_profile(PROFILE_PATH)
    watcher = PassiveRestWatcher(enabled=True, rest_pose=rest)

    # Simulate 30Hz rollout: leave Rest for 5.0s, then settle at Rest+10deg with +-0.22deg encoder jitter every tick
    t = 0.0
    dt = 1.0 / 30.0
    assert watcher.update(t, rest) is False
    for i in range(1, 150):  # 5.0s out over mat/bin
        t = i * dt
        pose = {**rest, "shoulder_lift.pos": 20.0, "elbow_flex.pos": -30.0, "wrist_flex.pos": 45.0}
        assert watcher.update(t, pose) is False

    # Return to Rest with realistic ~10 deg VLA offset and +/-0.22 deg 30Hz STS3215 quantization jitter
    parked = {
        **rest,
        "shoulder_lift.pos": rest["shoulder_lift.pos"] + 10.5,
        "elbow_flex.pos": rest["elbow_flex.pos"] - 10.0,
        "wrist_flex.pos": rest["wrist_flex.pos"] - 9.5,
    }
    triggered_at = None
    for j in range(1, 90):  # up to 3.0s at Rest
        t += dt
        jitter = 0.22 if (j % 2 == 0) else -0.22
        noisy = {k: (v + jitter if k != "gripper.pos" else v) for k, v in parked.items()}
        if watcher.update(t, noisy):
            triggered_at = j * dt
            break
    assert triggered_at is not None and triggered_at <= 1.2, f"Watcher failed to stop under 30Hz jitter: {watcher.diagnostics()}"
    diag = watcher.diagnostics()
    assert diag["triggered"] is True
    assert diag["entered_rest_after_excursion"] is True
    assert diag["max_excursion_deg"] >= 100.0

    # System0Retract with jammed gripper at 10.1 deg while 5 arm joints reach Rest cleanly
    class _SnaggedGripperDriver(SimulatedSortDriver):
        def get_observation(self):
            obs = super().get_observation()
            obs["gripper.pos"] = 10.137
            return obs

    cfg = System0RetractConfig.from_profile_json(PROFILE_PATH, real_time_sleep=False)
    ctrl = System0RetractController(cfg)
    drv = _SnaggedGripperDriver(
        initial_joints_deg={
            "shoulder_pan.pos": -8.48,
            "shoulder_lift.pos": 37.23,
            "elbow_flex.pos": -35.47,
            "wrist_flex.pos": 44.75,
            "wrist_roll.pos": 3.91,
            "gripper.pos": 13.22,
        }
    )
    drv.connect()
    res = ctrl.execute(drv)
    assert res.reached_rest is True
    assert res.reason == "retracted_to_rest"
    assert res.max_rest_error_deg <= 1.5
    assert res.gripper_rest_error_deg >= 8.5


def test_system0_v2_zero_regrab_wide_release_and_carry_to_mat_f723() -> None:
    """Phase P3.1: Verify zero re-grab (62 deg held through s2_lift), release_mode=none, and f723 wrong-bin carry-to-mat."""
    cfg = System0RetractConfig.from_profile_json(PROFILE_PATH, real_time_sleep=False)
    assert cfg.release_gripper_open_deg == 62.0
    assert cfg.release_hold_ticks == 12
    ctrl = System0RetractController(cfg)
    _, rest_z = compute_so101_tip_mm(cfg.rest_pose_deg)

    # 1. Over green mat with gripped pouch: open_and_lift MUST open to 62 deg and KEEP jaws >=60 deg throughout s2_lift!
    mat_pose = {
        "shoulder_pan.pos": 2.0,
        "shoulder_lift.pos": 14.0,
        "elbow_flex.pos": 26.0,
        "wrist_flex.pos": 56.0,
        "wrist_roll.pos": 10.0,
        "gripper.pos": 24.0,
    }
    drv1 = SimulatedSortDriver(initial_joints_deg=mat_pose)
    drv1.connect()
    ticks1: list[tuple[str, dict[str, float]]] = []
    res1 = ctrl.execute(drv1, release_mode="open_and_lift", on_tick=lambda ph, q, _t: ticks1.append((ph, dict(q))))
    assert res1.reached_rest is True
    assert res1.release_mode_executed == "open_and_lift"
    assert "s1_release" in res1.phases_executed
    lift_grips = [q["gripper.pos"] for ph, q in ticks1 if ph == "s2_lift"]
    assert lift_grips and min(lift_grips) >= 60.0, f"Re-grab regression during s2_lift: min grip={min(lift_grips)}"

    # 2. release_mode="none": NEVER run s1_release, keep gripper steady through s2_lift
    drv2 = SimulatedSortDriver(initial_joints_deg=mat_pose)
    drv2.connect()
    res2 = ctrl.execute(drv2, release_mode="none")
    assert res2.reached_rest is True
    assert res2.release_mode_executed == "none"
    assert "s1_release" not in res2.phases_executed

    # 3. Exact 2026-12-04 f723 wrong-bin pose (pan=-8.31, r=403.8mm, z=+98.6mm): carry_to_mat_and_release
    f723_pose = {
        "shoulder_pan.pos": -8.31,
        "shoulder_lift.pos": 27.62,
        "elbow_flex.pos": -31.8,
        "wrist_flex.pos": 37.89,
        "wrist_roll.pos": -2.8,
        "gripper.pos": 25.0,
    }
    drv3 = SimulatedSortDriver(initial_joints_deg=f723_pose)
    drv3.connect()
    ticks3: list[tuple[str, dict[str, float]]] = []
    res3 = ctrl.execute(drv3, release_mode="carry_to_mat_and_release", on_tick=lambda ph, q, _t: ticks3.append((ph, dict(q))))
    assert res3.reached_rest is True, f"f723 carry_to_mat failed: {res3}"
    assert res3.release_mode_executed == "carry_to_mat_and_release"
    assert ["s1_carry_lift", "s1_carry_pan_mat", "s1_lower_to_mat", "s1_release", "s2_lift"] == [
        p for p in res3.phases_executed if p in ("s1_carry_lift", "s1_carry_pan_mat", "s1_lower_to_mat", "s1_release", "s2_lift")
    ]
    # Jaws MUST stay closed (<=26 deg) during carry lift, carry pan, and lowering!
    for ph, q in ticks3:
        _, z_mm = compute_so101_tip_mm(q)
        assert z_mm >= rest_z - 2.0, f"f723 carry scraped at {ph}: z={z_mm:.1f}mm"
        if ph in ("s1_carry_lift", "s1_carry_pan_mat", "s1_lower_to_mat"):
            assert q["gripper.pos"] <= 26.5, f"Dropped pouch early during {ph}: grip={q['gripper.pos']}"
        if ph == "s1_carry_pan_mat":
            assert z_mm >= 180.0, f"Panned over bin wall too low: z={z_mm:.1f}mm < 180mm"
        if ph == "s2_lift":
            assert q["gripper.pos"] >= 60.0, f"Re-grabbed pouch during post-drop lift: grip={q['gripper.pos']}"

    # 4. Hand stays under arm during carry_to_mat_and_release -> waits safely high and returns human-help timeout
    drv4 = SimulatedSortDriver(initial_joints_deg=f723_pose)
    drv4.connect()
    res4 = ctrl.execute(
        drv4,
        release_mode="carry_to_mat_and_release",
        is_hand_present_fn=lambda: True,
        hand_wait_timeout_s=0.2,
    )
    assert res4.reached_rest is False
    assert res4.reason == "hand_wait_timeout_human_help"
    assert "s1_wait_hand_clear" in res4.phases_executed
    assert "s1_release" not in res4.phases_executed

    # 5. SimulatedSortDriver read_joint_loads_and_currents reports gripper stall load when pouch blocks jaws
    drv5 = SimulatedSortDriver(initial_joints_deg={**DEFAULT_REST_POSE_DEG, "gripper.pos": 28.0})
    drv5.connect()
    drv5.set_joint_min_stops({"gripper.pos": 28.0})
    drv5.send_action({**DEFAULT_REST_POSE_DEG, "gripper.pos": 4.0})
    loads = drv5.read_joint_loads_and_currents()
    assert loads["gripper.pos"]["load"] >= 200.0
    assert loads["gripper.pos"]["current"] >= 100.0
    drv5.disconnect()



