"""SO-101 hardware driver (native zero-clip LeRobot 0.6.1 passthrough, single-owner guard, hold-position E-Stop) + SimDriver."""
from __future__ import annotations

import fcntl
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np

from .rest_pose import DEFAULT_REST_POSE_DEG, JOINT_NAMES


class RobotDriverProtocol(Protocol):
    def connect(self) -> None: ...
    def get_observation(self) -> dict[str, Any]: ...
    def send_action(self, joints_deg: Mapping[str, float]) -> None: ...
    def hold_current_position(self) -> dict[str, float]: ...
    def read_joint_loads_and_currents(self) -> dict[str, dict[str, float]]: ...
    def disconnect(self) -> None: ...


class PersistentSerialLock:
    """Exclusive flock guarding the SO-101 serial device against concurrent OS processes."""

    def __init__(self, port: str) -> None:
        safe = os.path.realpath(port).replace("/", "_")
        self._path = Path("/tmp") / f"so101_lock_{safe}.lock"
        self._fd: int | None = None

    def acquire(self) -> None:
        fd = os.open(str(self._path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise RuntimeError(f"SO-101 serial port already locked by another process ({self._path})") from exc
        self._fd = fd

    def release(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


class SO101HardwareDriver:
    """Native LeRobot 0.6.1 SOFollower wrapper: zero action clipping, single-thread owner guard, hold-position E-Stop."""

    def __init__(
        self,
        *,
        follower_port: str,
        follower_id: str,
        calibration_dir: Path,
        top_cam: str,
        wrist_cam: str,
        fps: int = 30,
    ) -> None:
        self._port = follower_port
        self._follower_id = follower_id
        self._calibration_dir = calibration_dir.resolve()
        self._top_cam = top_cam
        self._wrist_cam = wrist_cam
        self._fps = int(fps)
        self._lock = PersistentSerialLock(follower_port)
        self._io_lock = threading.Lock()
        self._owner_thread_id: int | None = None
        self.cross_thread_violation_count: int = 0
        self._robot: Any = None
        self._last_present_joints: dict[str, float] = dict(DEFAULT_REST_POSE_DEG)

    def _check_owner_thread(self) -> None:
        tid = threading.get_ident()
        if self._owner_thread_id is not None and tid != self._owner_thread_id:
            self.cross_thread_violation_count += 1

    def connect(self) -> None:
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

        with self._io_lock:
            self._owner_thread_id = threading.get_ident()
            self._lock.acquire()
            robot: Any = None
            try:
                cameras = {
                    "top": OpenCVCameraConfig(
                        index_or_path=self._top_cam,
                        width=640,
                        height=480,
                        fps=self._fps,
                        fourcc="MJPG",
                        rotation=0,
                    ),
                    "wrist": OpenCVCameraConfig(
                        index_or_path=self._wrist_cam,
                        width=640,
                        height=480,
                        fps=self._fps,
                        fourcc="MJPG",
                        rotation=180,
                    ),
                }
                # Native LeRobot 0.6.1 defaults: max_relative_target=None (full PD pinch torque) +
                # hardware gripper protection registers configured inside SOFollower.configure().
                cfg = SOFollowerRobotConfig(
                    id=self._follower_id,
                    port=self._port,
                    calibration_dir=self._calibration_dir,
                    use_degrees=True,
                    cameras=cameras,
                )
                id_name_map = {
                    "1": "shoulder_pan/肩部旋转",
                    "2": "shoulder_lift/肩部抬升",
                    "3": "elbow_flex/肘部弯曲",
                    "4": "wrist_flex/腕部俯仰",
                    "5": "wrist_roll/腕部旋转",
                    "6": "gripper/夹爪",
                }
                last_conn_err: Exception | None = None
                for attempt in range(2):
                    robot = SOFollower(cfg)
                    try:
                        robot.connect(calibrate=False)
                        last_conn_err = None
                        break
                    except ConnectionError as conn_err:
                        last_conn_err = conn_err
                        self._cleanup_robot_handles(robot)
                        robot = None
                        err_txt = str(conn_err)
                        is_transient_pkt = (
                            "There is no status packet" in err_txt
                            or "Incorrect status packet" in err_txt
                        )
                        if attempt == 0 and is_transient_pkt:
                            time.sleep(0.25)
                            continue
                        m = re.search(r"id_=(\d+)", err_txt)
                        joint_hint = ""
                        if m and m.group(1) in id_name_map:
                            joint_hint = (
                                f"（故障舵机：ID {m.group(1)} · {id_name_map[m.group(1)]}，"
                                "请检查该关节三线排线与 5V/12V 供电是否稳固）"
                            )
                        raise ConnectionError(f"{err_txt}{joint_hint}") from conn_err
                if last_conn_err is not None or robot is None:
                    raise last_conn_err or RuntimeError("SOFollower connect failed")
                self._robot = robot
                # Hold live Present_Position once on connect to prevent power-on jump before any task runs.
                self._hold_unlocked()
            except Exception:
                self._robot = None
                if robot is not None:
                    self._cleanup_robot_handles(robot)
                self._owner_thread_id = None
                self._lock.release()
                raise

    def _hold_unlocked(self) -> dict[str, float]:
        if self._robot is None:
            return dict(self._last_present_joints)
        obs = self._robot.get_observation()
        present = {k: float(obs[k]) for k in JOINT_NAMES if k in obs}
        if present:
            self._robot.send_action(present)
            self._last_present_joints = dict(present)
        return present

    def get_observation(self) -> dict[str, Any]:
        with self._io_lock:
            self._check_owner_thread()
            assert self._robot is not None
            obs = self._robot.get_observation()
            self._last_present_joints = {k: float(obs[k]) for k in JOINT_NAMES if k in obs}
            return obs

    def send_action(self, joints_deg: Mapping[str, float]) -> None:
        """Native zero-clip passthrough directly to `SOFollower.send_action`."""
        with self._io_lock:
            self._check_owner_thread()
            assert self._robot is not None
            cmd = {k: float(joints_deg[k]) for k in JOINT_NAMES if k in joints_deg}
            self._robot.send_action(cmd)

    def hold_current_position(self) -> dict[str, float]:
        """Hold-position E-Stop: NEVER disable torque mid-air; lock Goal = Present."""
        with self._io_lock:
            self._check_owner_thread()
            return self._hold_unlocked()

    def read_joint_loads_and_currents(self) -> dict[str, dict[str, float]]:
        """On-demand STS3215 Present_Load (reg 60) & Present_Current (reg 69) read in HOLD/IDLE only (~1 ms)."""
        with self._io_lock:
            self._check_owner_thread()
            robot = self._robot
            if robot is None:
                return {}
            bus = getattr(robot, "bus", None)
            if bus is None or not getattr(bus, "is_connected", False):
                return {}
            sync_read = getattr(bus, "sync_read", None)
            if not callable(sync_read):
                return {}
            loads: dict[str, Any] = {}
            currents: dict[str, Any] = {}
            try:
                loads = dict(sync_read("Present_Load", normalize=False) or {})
            except Exception:
                loads = {}
            try:
                currents = dict(sync_read("Present_Current", normalize=False) or {})
            except Exception:
                currents = {}
            out: dict[str, dict[str, float]] = {}
            for key in set(loads.keys()) | set(currents.keys()):
                jname = key if str(key).endswith(".pos") else f"{key}.pos"
                entry: dict[str, float] = {}
                if key in loads:
                    raw_l = int(loads[key])
                    # Feetech STS3215 sign-magnitude (bit 10 is direction, lower 10 bits magnitude 0..1000)
                    mag_l = (raw_l & 0x3FF) if raw_l > 1023 else abs(raw_l)
                    entry["load"] = round(float(mag_l), 2)
                if key in currents:
                    entry["current"] = round(float(abs(int(currents[key]))), 2)
                if entry:
                    out[jname] = entry
            return out

    @staticmethod
    def _cleanup_robot_handles(robot: Any) -> None:
        bus = getattr(robot, "bus", None)
        if bus is not None and getattr(bus, "is_connected", False):
            # Step 1: Broadcast sync_write (<1 ms) so all reachable powered motors release torque immediately.
            port_handler = getattr(bus, "port_handler", None)
            if port_handler is not None:
                try:
                    port_handler.clearPort()
                    port_handler.is_using = False
                except Exception:
                    pass
            sync_write_fn = getattr(bus, "sync_write", None)
            if callable(sync_write_fn):
                for reg in ("Torque_Enable", "Lock"):
                    try:
                        sync_write_fn(reg, 0, normalize=False)
                    except Exception:
                        pass
            # Step 2: Confirmed per-motor disable_torque + closePort, with unpowered fallback.
            try:
                bus.disconnect(disable_torque=True)
            except Exception:
                try:
                    bus.disconnect(disable_torque=False)
                except Exception:
                    pass
        cams = getattr(robot, "cameras", None) or {}
        for cam in cams.values():
            try:
                if getattr(cam, "is_connected", True):
                    cam.disconnect()
            except Exception:
                pass

    def disconnect(self) -> None:
        """Clean Ctrl+C equivalent teardown: disable motor torque and always release serial + cameras."""
        with self._io_lock:
            self._check_owner_thread()
            robot = self._robot
            self._robot = None
            try:
                if robot is not None:
                    self._cleanup_robot_handles(robot)
            finally:
                self._owner_thread_id = None
                self._lock.release()


class SimulatedSortDriver:
    """Zero-clip virtual SO-101 bus for offline CI, IPC hot-switch, and zero-serial GPU tests."""

    def __init__(
        self,
        *,
        initial_joints_deg: Mapping[str, float] | None = None,
        top_cam: str | None = None,
        wrist_cam: str | None = None,
        fps: int = 30,
    ) -> None:
        self._initial_joints: dict[str, float] = (
            dict(initial_joints_deg) if initial_joints_deg is not None else dict(DEFAULT_REST_POSE_DEG)
        )
        self._joints: dict[str, float] = dict(self._initial_joints)
        self._last_sent_goal: dict[str, float] = dict(self._initial_joints)
        self._joint_min_stops: dict[str, float] = {}
        self._sim_joint_loads: dict[str, dict[str, float]] = {}
        self._top_cam = top_cam
        self._wrist_cam = wrist_cam
        self._fps = int(fps)
        self._connected = False
        self._caps: dict[str, Any] = {}
        self._io_lock = threading.Lock()
        self._owner_thread_id: int | None = None

        # Invariant audit counters
        self.cross_thread_violation_count: int = 0
        self.torque_enabled: bool = False
        self.torque_drop_count: int = 0
        self.disconnect_count: int = 0
        self.configure_count: int = 0
        self.hold_count: int = 0
        self.max_observed_step_deg: float = 0.0

    def set_joint_min_stops(self, stops: Mapping[str, float]) -> None:
        """Optional physical contact stop (e.g., pouch stopping gripper or snagged shoulder) for tests."""
        with self._io_lock:
            self._joint_min_stops = {k: float(v) for k, v in stops.items()}

    def set_simulated_joint_loads(self, loads: Mapping[str, Mapping[str, float]]) -> None:
        """Optional simulated STS3215 Present_Load/Present_Current values for offline grip/jam tests."""
        with self._io_lock:
            self._sim_joint_loads = {
                str(k): {str(mk): float(mv) for mk, mv in v.items()} for k, v in loads.items()
            }

    def read_joint_loads_and_currents(self) -> dict[str, dict[str, float]]:
        with self._io_lock:
            self._check_owner_thread()
            if self._sim_joint_loads:
                return {k: dict(v) for k, v in self._sim_joint_loads.items()}
            # Default: derive realistic synthetic gripper load if physically stalled against a min_stop
            out: dict[str, dict[str, float]] = {}
            for k in JOINT_NAMES:
                stall = max(0.0, self._joints[k] - self._last_sent_goal[k])
                if k == "gripper.pos" and k in self._joint_min_stops and stall >= 4.0:
                    out[k] = {"load": round(min(600.0, 140.0 + stall * 10.0), 1), "current": round(min(450.0, 80.0 + stall * 6.0), 1)}
                else:
                    out[k] = {"load": 12.0, "current": 8.0}
            return out

    @property
    def last_sent_goal_deg(self) -> dict[str, float]:
        with self._io_lock:
            return dict(self._last_sent_goal)

    def _check_owner_thread(self) -> None:
        tid = threading.get_ident()
        if self._owner_thread_id is not None and tid != self._owner_thread_id:
            self.cross_thread_violation_count += 1

    def connect(self) -> None:
        with self._io_lock:
            self._owner_thread_id = threading.get_ident()
            self._connected = True
            self.torque_enabled = True
            self.configure_count += 1
            self._joints = dict(self._initial_joints)
            self._last_sent_goal = dict(self._initial_joints)
            if self._top_cam or self._wrist_cam:
                import cv2

                try:
                    for role, path, rot180 in (
                        ("top", self._top_cam, False),
                        ("wrist", self._wrist_cam, True),
                    ):
                        if not path:
                            continue
                        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
                        if not cap.isOpened():
                            cap.release()
                            raise RuntimeError(f"Failed to open camera {role} at {path}")
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        cap.set(cv2.CAP_PROP_FPS, self._fps)
                        self._caps[role] = (cap, rot180)
                except Exception:
                    for cap, _ in self._caps.values():
                        try:
                            cap.release()
                        except Exception:
                            pass
                    self._caps.clear()
                    self._connected = False
                    self.torque_enabled = False
                    self._owner_thread_id = None
                    raise

    def get_observation(self) -> dict[str, Any]:
        with self._io_lock:
            self._check_owner_thread()
            frames: dict[str, np.ndarray] = {}
            if self._caps:
                import cv2

                for role, (cap, rot180) in self._caps.items():
                    ok, bgr = cap.read()
                    if ok and bgr is not None:
                        if rot180:
                            bgr = cv2.rotate(bgr, cv2.ROTATE_180)
                        frames[role] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if "top" not in frames:
                top = np.zeros((480, 640, 3), dtype=np.uint8)
                top[:, :, 1] = 80
                frames["top"] = top
            if "wrist" not in frames:
                wrist = np.zeros((480, 640, 3), dtype=np.uint8)
                wrist[:, :, 0] = 60
                frames["wrist"] = wrist
            return {**self._joints, **frames}

    def send_action(self, joints_deg: Mapping[str, float]) -> None:
        with self._io_lock:
            self._check_owner_thread()
            if not self.torque_enabled:
                self.torque_drop_count += 1
            for k in JOINT_NAMES:
                if k in joints_deg:
                    target = float(joints_deg[k])
                    prev = self._joints[k]
                    self.max_observed_step_deg = max(self.max_observed_step_deg, abs(target - prev))
                    self._last_sent_goal[k] = target
                    min_stop = self._joint_min_stops.get(k)
                    self._joints[k] = max(min_stop, target) if min_stop is not None else target

    def hold_current_position(self) -> dict[str, float]:
        with self._io_lock:
            self._check_owner_thread()
            self.hold_count += 1
            self._last_sent_goal = dict(self._joints)
            return dict(self._joints)

    def disconnect(self) -> None:
        with self._io_lock:
            self._check_owner_thread()
            self._connected = False
            self.torque_enabled = False
            self.disconnect_count += 1
            self._owner_thread_id = None
            for cap, _ in self._caps.values():
                try:
                    cap.release()
                except Exception:
                    pass
            self._caps.clear()
