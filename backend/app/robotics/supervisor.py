"""Real-hardware VlaSupervisorManager for alice-sorting-factory (v1.1.0 · Zero-Mock Pure ReAct)."""
from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import json
import os
import select
import signal
import stat
import sys
import termios
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from factory_harness import (
    DEFAULT_SKU_REGISTRY,
    BinId,
    PolicyCompareRequest,
    PolicyCompareResponse,
    SkuSlotId,
    StationInventorySnapshot,
    VlaCapabilities,
    VlaWorkerState,
    decode_ipc_line,
    encode_ipc_message,
)

from app.core.debug_tracer import sanitize_for_debug_trace
from app.core.event_bus import EventBus
from app.infra.settings import (
    REPO_ROOT,
    SettingsStore,
    check_policy_base_dependency,
    get_manifest_policy,
    list_manifest_policies,
    load_local_hardware_overlay,
    resolve_executable_path,
    resolve_repo_path,
    select_policy_in_config,
)
from app.providers.vision.camera_hub import CameraHub, _query_v4l2_capture_capable


def _check_vla_venv_packages(vla_py: Path) -> tuple[bool, list[str]]:
    """Fast filesystem verification that vla_py is an executable venv containing torch & lerobot."""
    if not (vla_py.is_file() and os.access(vla_py, os.X_OK)):
        return False, ["python_executable"]
    venv_root = vla_py.parent.parent
    if not (venv_root / "pyvenv.cfg").is_file():
        return False, ["pyvenv.cfg"]
    site_dirs = list((venv_root / "lib").glob("python*/site-packages"))
    if not site_dirs:
        return False, ["site-packages"]
    missing: list[str] = []
    for pkg in ("torch", "lerobot"):
        if not any((sd / pkg).exists() for sd in site_dirs):
            missing.append(pkg)
    return len(missing) == 0, missing


MEASURED_REST_JOINTS_DEG: dict[str, float] = {
    "shoulder_pan.pos": 0.9,
    "shoulder_lift.pos": -103.5,
    "elbow_flex.pos": 93.9,
    "wrist_flex.pos": 74.1,
    "wrist_roll.pos": 14.3,
    "gripper.pos": 1.0,
}

PREFLIGHT_LABELS_ZH: dict[str, str] = {
    "vla_venv_ready": "VLA 独立环境 (torch + lerobot)",
    "weights_ready": "VLA 策略权重",
    "offline_base_vlm_ready": "VLA 离线基座依赖",
    "calibration_ready": "SO-101 从臂关节标定档",
    "profile_ready": "工位配置与 Rest 安全包络",
    "serial_port_ready": "SO-101 串口总线",
    "so101_servos_ready": "SO-101 6 舵机实时通信与供电",
    "top_camera_ready": "俯视相机 TOP",
    "wrist_camera_ready": "腕部相机 WRIST",
    "main_camera_ready": "第三视角主摄 MAIN",
}

SO101_SERVO_SPEC: tuple[tuple[int, str, str], ...] = (
    (1, "shoulder_pan", "肩部旋转"),
    (2, "shoulder_lift", "肩部抬升"),
    (3, "elbow_flex", "肘部弯曲"),
    (4, "wrist_flex", "腕部俯仰"),
    (5, "wrist_roll", "腕部旋转"),
    (6, "gripper", "夹爪"),
)


def probe_so101_servo_bus(
    serial_real: str,
    *,
    rounds: int = 3,
    min_voltage_v: float = 4.5,
    max_temp_c: int = 68,
) -> dict[str, Any]:
    """Strictly read-only passive 1 Mbps Feetech STS3215 telemetry probe across IDs 1..6.

    NEVER enables torque and NEVER writes any register (only READ 0x38..0x3F telemetry).
    Guarded by `S_ISCHR` so synthetic unit-test temp files pass without invoking termios.
    """
    try:
        st = os.stat(serial_real)
    except OSError as exc:
        return {
            "ok": False,
            "current_value": "串口不可访问",
            "fix_hint_zh": f"无法访问串口设备 ({exc})，请检查 USB 线连接与 config.yaml 的 robot.follower_port。",
            "missing_ids": [1, 2, 3, 4, 5, 6],
        }

    if not stat.S_ISCHR(st.st_mode):
        return {
            "ok": True,
            "skipped_synthetic": True,
            "current_value": "测试虚拟串口文件（跳过物理舵机探测）",
            "fix_hint_zh": "",
            "missing_ids": [],
        }

    if not os.access(serial_real, os.R_OK | os.W_OK):
        return {
            "ok": False,
            "current_value": "串口无读写权限",
            "fix_hint_zh": f"当前用户对 {serial_real} 缺少读写权限，请执行 sudo usermod -aG dialout $USER 并重新登录。",
            "missing_ids": [],
        }

    if not hasattr(termios, "B1000000"):
        return {
            "ok": True,
            "current_value": "系统 termios 未暴露 B1000000（跳过被动舵机探测）",
            "fix_hint_zh": "",
            "missing_ids": [],
        }

    lock_path = Path("/tmp") / f"so101_lock_{serial_real.replace('/', '_')}.lock"
    lfd: int | None = None
    try:
        lfd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(lfd)
            lfd = None
            return {
                "ok": False,
                "current_value": "串口已被其他进程独占锁定",
                "fix_hint_zh": "检测到另一进程正在持有 SO-101 串口锁，请先关闭其他遥操/控制脚本后再点重新检测。",
                "missing_ids": [],
            }

        fd = os.open(serial_real, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            attrs = termios.tcgetattr(fd)
            attrs[0] = 0
            attrs[1] = 0
            attrs[2] = (
                (attrs[2] & ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.CRTSCTS))
                | termios.CS8
                | termios.CREAD
                | termios.CLOCAL
            )
            attrs[3] = 0
            attrs[4] = termios.B1000000
            attrs[5] = termios.B1000000
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            termios.tcflush(fd, termios.TCIOFLUSH)

            def _txrx(pkt: bytes, expect_len: int, timeout_s: float = 0.045) -> bytes:
                termios.tcflush(fd, termios.TCIFLUSH)
                os.write(fd, pkt)
                buf = bytearray()
                deadline = time.monotonic() + timeout_s
                while len(buf) < expect_len:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    readable, _, _ = select.select([fd], [], [], rem)
                    if not readable:
                        break
                    chunk = os.read(fd, 64)
                    if chunk:
                        buf.extend(chunk)
                return bytes(buf)

            online_ids: list[int] = []
            missing_desc: list[str] = []
            flaky_desc: list[str] = []
            low_volt_desc: list[str] = []
            hw_err_desc: list[str] = []
            overheat_desc: list[str] = []
            min_v_seen: float | None = None
            max_t_seen: int = 0
            eff_rounds = max(1, int(rounds))

            for mid, jname, zh_name in SO101_SERVO_SPEC:
                ok_cnt = 0
                last_v: float | None = None
                last_t: int | None = None
                last_err: int = 0
                # READ 8 bytes starting at Present_Position (0x38..0x3F -> pos, speed, load, voltage, temp)
                chk = (~(mid + 0x04 + 0x02 + 0x38 + 0x08)) & 0xFF
                pkt = bytes([0xFF, 0xFF, mid, 0x04, 0x02, 0x38, 0x08, chk])
                for _ in range(eff_rounds):
                    resp = _txrx(pkt, 14, 0.045)
                    # Verify header (FF FF), motor ID, length (10), and checksum
                    if (
                        len(resp) >= 14
                        and resp[0] == 0xFF
                        and resp[1] == 0xFF
                        and resp[2] == mid
                        and resp[3] == 10
                    ):
                        calc_chk = (~sum(resp[2:13])) & 0xFF
                        if calc_chk == resp[13]:
                            ok_cnt += 1
                            last_err = int(resp[4])
                            last_v = round(int(resp[11]) / 10.0, 1)
                            last_t = int(resp[12])
                if ok_cnt == 0:
                    missing_desc.append(f"ID {mid} ({jname}/{zh_name})")
                else:
                    online_ids.append(mid)
                    if ok_cnt < eff_rounds:
                        flaky_desc.append(f"ID {mid} ({jname} 丢包 {eff_rounds - ok_cnt}/{eff_rounds})")
                    if last_v is not None:
                        min_v_seen = last_v if min_v_seen is None else min(min_v_seen, last_v)
                        if last_v < min_voltage_v:
                            low_volt_desc.append(f"ID {mid} ({last_v:.1f}V)")
                    if last_t is not None:
                        max_t_seen = max(max_t_seen, last_t)
                        if last_t >= max_temp_c:
                            overheat_desc.append(f"ID {mid} ({last_t}°C)")
                    if last_err != 0:
                        hw_err_desc.append(f"ID {mid} (err=0x{last_err:02x})")
        finally:
            os.close(fd)
    except OSError as exc:
        return {
            "ok": False,
            "current_value": f"串口打开或配置失败 ({type(exc).__name__})",
            "fix_hint_zh": f"无法通信 {serial_real}：{exc}。请重新插拔机械臂 USB 控制板并确认供电。",
            "missing_ids": [],
        }
    finally:
        if lfd is not None:
            with contextlib.suppress(Exception):
                fcntl.flock(lfd, fcntl.LOCK_UN)
            with contextlib.suppress(Exception):
                os.close(lfd)

    if len(missing_desc) == 6:
        return {
            "ok": False,
            "current_value": "0/6 舵机无响应（ID 1–6 全部超时）",
            "fix_hint_zh": "USB 串口板在线但 6 个舵机全部无回包 —— 请立即检查机械臂外接 5V/12V 电源开关是否打开、供电线是否插紧！",
            "online_ids": [],
        }
    if missing_desc:
        return {
            "ok": False,
            "current_value": f"{len(online_ids)}/6 舵机在线 · 离线：{'、'.join(missing_desc)}",
            "fix_hint_zh": f"检测到 {'、'.join(missing_desc)} 无响应，请检查该关节三线菊花链排线是否松脱或供电异常后再重新检测。",
            "online_ids": online_ids,
        }
    if low_volt_desc:
        return {
            "ok": False,
            "current_value": f"总线供电电压过低：{'、'.join(low_volt_desc)} (< {min_voltage_v:.1f}V)",
            "fix_hint_zh": "机械臂舵机外接电源未上电或电压严重跌落，请检查 5V/12V 电源适配器后再进入。",
            "online_ids": online_ids,
        }
    if hw_err_desc or overheat_desc:
        issues = hw_err_desc + overheat_desc
        return {
            "ok": False,
            "current_value": f"舵机保护告警：{'、'.join(issues)}",
            "fix_hint_zh": "检测到舵机过温或硬件故障位告警，请先断电冷却并检查机械限位是否卡滞。",
            "online_ids": online_ids,
        }
    if flaky_desc:
        return {
            "ok": False,
            "current_value": f"总线存在通信丢包：{'、'.join(flaky_desc)}",
            "fix_hint_zh": "1 Mbps 总线存在间歇丢包（易导致上电锁存 Lock 失败），请拔插紧固对应关节三线排线与供电线后再测。",
            "online_ids": online_ids,
        }

    v_str = f"{min_v_seen:.1f}V" if min_v_seen is not None else "--V"
    return {
        "ok": True,
        "current_value": f"6/6 舵机在线 (ID 1–6 · {v_str} · 最高 {max_t_seen}°C · 0 丢包)",
        "fix_hint_zh": "",
        "online_ids": online_ids,
        "min_voltage_v": min_v_seen,
        "max_temp_c": max_t_seen,
    }


def probe_v4l2_camera_live(dev_real: str, role: str) -> dict[str, Any]:
    """Verify a real Linux V4L2 camera device can capture MJPG frames (never accepts metadata nodes or dead streams)."""
    try:
        st = os.stat(dev_real)
    except OSError as exc:
        return {
            "ok": False,
            "current_value": f"{dev_real} 不可访问",
            "fix_hint_zh": f"无法访问相机设备 ({exc})，请检查 USB 线与 config.yaml 的 cameras.{role}。",
        }

    if not stat.S_ISCHR(st.st_mode):
        return {
            "ok": True,
            "skipped_synthetic": True,
            "current_value": f"{dev_real} (虚拟测试节点)",
            "fix_hint_zh": "",
        }

    if not _query_v4l2_capture_capable(dev_real):
        return {
            "ok": False,
            "current_value": f"{dev_real} 非视频采集口 (metadata 节点)",
            "fix_hint_zh": f"cameras.{role} 指向了 V4L2 元数据节点而非采集口，请改绑对应的 *-video-index0 路径。",
        }

    cap = cv2.VideoCapture(dev_real, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            return {
                "ok": False,
                "current_value": f"{dev_real} 无法打开（可能被占用）",
                "fix_hint_zh": f"相机 {role.upper()} 打开失败，请关闭占用它的其他软件（如浏览器/OBS/Cheese）或重新插拔 USB。",
            }
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640.0)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480.0)
        ok = False
        frame = None
        for _ in range(2):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                break
        if not ok or frame is None or frame.size == 0:
            return {
                "ok": False,
                "current_value": f"{dev_real} 取流超时/空帧",
                "fix_hint_zh": f"相机 {role.upper()} 已打开但未能读出有效图像帧，请检查 USB Hub 带宽或重新插拔该摄像头。",
            }
        h, w = frame.shape[:2]
        return {
            "ok": True,
            "current_value": f"{dev_real} · 实时取流正常 ({w}×{h})",
            "fix_hint_zh": "",
        }
    finally:
        cap.release()


def _validate_calibration_json(path: Path) -> tuple[bool, str, str]:
    if not path.is_file():
        return False, "标定档文件不存在", f"未找到标定档 {path.name}，请先完成 SO-101 从臂标定。"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False, "标定档格式非法", "标定档必须是 JSON 对象，请检查文件完整性。"
        expected = [jname for _, jname, _ in SO101_SERVO_SPEC]
        missing = [k for k in expected if k not in data]
        if missing:
            return False, f"缺少关节标定：{', '.join(missing)}", f"标定档缺少关节 {', '.join(missing)}，请重新标定 SO-101 从臂。"
        return True, f"{path.name} (6 关节标定完整)", ""
    except Exception as exc:
        return False, f"标定档 JSON 解析失败 ({type(exc).__name__})", f"请修复损坏的标定档：{exc}"


def _validate_profile_json(path: Path) -> tuple[bool, str, str]:
    if not path.is_file():
        return False, "工位配置档不存在", f"未找到工位配置档 {path.name}。"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False, "工位配置格式非法", "工位 profile JSON 结构异常。"
        return True, f"{path.name} (合法)", ""
    except Exception as exc:
        return False, f"工位配置 JSON 损坏 ({type(exc).__name__})", f"请检查 {path.name} 语法：{exc}"


def summarize_device_binding(raw_path: str | None) -> tuple[str, str | None, bool]:
    """Return `(safe_display_text, resolved_dev_node, exists_and_readable)` without leaking USB serials."""
    val = (raw_path or "").strip()
    if not val:
        return "未填写", None, False
    exists = os.path.exists(val)
    real = os.path.realpath(val) if exists else None
    readable = bool(exists and os.access(real or val, os.R_OK))
    tag = "by-id" if "/by-id/" in val else ("by-path" if "/by-path/" in val else "")
    if exists and real:
        disp = f"{real} ({tag} 固定绑定)" if tag else real
        return disp, real, readable
    short_raw = f"…/{os.path.basename(val)}" if ("/by-id/" in val or "/by-path/" in val) else val
    return f"{short_raw} (未找到设备)", None, False


def compute_arm_rest_envelope(joints: dict[str, float]) -> tuple[bool, float]:
    """Evaluate whether `joints` lies inside the calibrated SO-101 Rest safety envelope."""
    in_rest = (
        float(joints.get("shoulder_lift.pos", MEASURED_REST_JOINTS_DEG["shoulder_lift.pos"])) <= -95.0
        and float(joints.get("elbow_flex.pos", MEASURED_REST_JOINTS_DEG["elbow_flex.pos"])) >= 85.0
        and float(joints.get("wrist_flex.pos", MEASURED_REST_JOINTS_DEG["wrist_flex.pos"])) >= 65.0
    )
    arm_keys = list(MEASURED_REST_JOINTS_DEG.keys())[:-1]
    delta = round(
        max(abs(float(joints.get(k, MEASURED_REST_JOINTS_DEG[k])) - MEASURED_REST_JOINTS_DEG[k]) for k in arm_keys),
        2,
    )
    return in_rest, delta


@dataclass
class SortingQueueItem:
    id: str
    sku_id: SkuSlotId
    target_bin: BinId
    instruction: str
    label_zh: str
    sequence_index: int
    total_in_batch: int
    status: str = "sorting"  # sorting | completed | failed | cancelled
    attempt: int = 1
    verification_status: str = "pending"
    error_message: str | None = None
    hz: float | None = None
    duration_s: float | None = None
    stop_reason: str | None = None
    created_at_iso: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at_iso: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "sku_id": self.sku_id,
            "target_bin": self.target_bin,
            "instruction": self.instruction,
            "label_zh": self.label_zh,
            "sequence_index": self.sequence_index,
            "total_in_batch": self.total_in_batch,
            "status": self.status,
            "attempt": self.attempt,
            "verification_status": self.verification_status,
            "error_message": self.error_message,
            "hz": self.hz,
            "duration_s": self.duration_s,
            "stop_reason": self.stop_reason,
            "created_at_iso": self.created_at_iso,
            "completed_at_iso": self.completed_at_iso,
        }


def _read_shared_jpeg(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
        if not raw:
            return None
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


class VlaSupervisorManager:
    """Real-hardware supervisor coordinating System-2 ReAct atomic actions with warm-loaded System-1/0 vla-runtime."""

    def __init__(
        self,
        settings_store: SettingsStore,
        *,
        camera_hub: CameraHub,
        event_bus: EventBus | None = None,
        debug_tracer: Any | None = None,
        rollout_log_dir: Path | None = None,
        auto_disconnect_on_clients_gone: bool = True,
        client_disconnect_grace_s: float = 3.0,
    ) -> None:
        self._settings_store = settings_store
        self._camera_hub = camera_hub
        self.event_bus = event_bus or EventBus()
        self._debug_tracer = debug_tracer
        self._rollout_log_dir = rollout_log_dir
        self._auto_disconnect_on_clients_gone = bool(auto_disconnect_on_clients_gone)
        self._client_disconnect_grace_s = max(0.0, float(client_disconnect_grace_s))
        self._lock = asyncio.Lock()

        self.worker_state: VlaWorkerState = "disconnected"
        self.worker_error: str | None = None
        self.warmup_stage: dict[str, Any] | None = None
        self.vla_capabilities: VlaCapabilities | None = None
        self.estop_latched: bool = False
        self.estop_reason: str | None = None
        self.avatar_mood: str = "idle"
        self.inventory: StationInventorySnapshot = StationInventorySnapshot()
        self.last_pick_failed_out_of_rest: bool = False
        self.last_motion_outcome: str = "none"
        self.queue: list[SortingQueueItem] = []
        init_robot = settings_store.get().robot
        self.arm_pose: dict[str, Any] = {
            "mode": "idle",
            "layer": "idle",
            "phase": "rest",
            "retract_phase": None,
            "sim_phase": "idle",
            "target_sku": None,
            "target_bin": None,
            "grasped_sku": None,
            "gripper_open": 0.02,
            "progress": 0.0,
            "elapsed_s": 0.0,
            "max_duration_s": float(init_robot.rollout_duration_s),
            "stop_on_rest": bool(init_robot.stop_on_rest),
            "estop_held": False,
            "in_rest_envelope": True,
            "max_rest_delta_deg": 0.0,
            "joints_deg": dict(MEASURED_REST_JOINTS_DEG),
            "control_hz": 0.0,
        }

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=60)
        self._watchdog_task: asyncio.Task[None] | None = None
        self._client_disconnect_task: asyncio.Task[None] | None = None
        self._ui_client_count: int = 0
        self._hello_future: asyncio.Future[dict[str, Any]] | None = None
        self._task_futures: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._retract_futures: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._switch_policy_futures: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._switching_policy: bool = False
        self._active_op_id: str | None = None
        self._lifecycle_lock = asyncio.Lock()
        self._ipc_write_lock = asyncio.Lock()
        self._last_pong_ts: float = 0.0
        self._last_actor_tick_age_ms: float = 0.0
        self._intentional_shutdown: bool = False
        self._disconnecting: bool = False
        self._relay_dir: Path | None = None
        self._vlm_service: Any | None = None
        self._conversation_hub: Any | None = None
        self._run_recorder: Any | None = None
        self._world_state: Any | None = None
        self._telemetry_ts: deque[float] = deque(maxlen=60)
        self._last_vla_avg_hz: float = 0.0
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def is_hardware_connected(self) -> bool:
        """True only while a live hardware/sim worker session is active (never while disconnected/warming/tearing down)."""
        return not self._disconnecting and self.worker_state in (
            "ready_holding",
            "running_sort",
            "returning_rest",
            "estop_latched",
        )

    @property
    def ui_client_count(self) -> int:
        return self._ui_client_count

    def on_ui_client_connected(self, *, counts_as_active: bool = True) -> int:
        """Track active UI /ws/state control sessions; passive Gate tabs (`counts_as_active=False`) never hold a hardware lease."""
        if not counts_as_active:
            return self._ui_client_count
        self._ui_client_count += 1
        if self._client_disconnect_task is not None and not self._client_disconnect_task.done():
            self._client_disconnect_task.cancel()
            self._client_disconnect_task = None
        return self._ui_client_count

    def on_ui_client_disconnected(self, *, counts_as_active: bool = True) -> int:
        """When the last active UI session disconnects, schedule automatic channel & hardware teardown after grace window."""
        if not counts_as_active:
            return self._ui_client_count
        self._ui_client_count = max(0, self._ui_client_count - 1)
        if self._ui_client_count == 0 and self._auto_disconnect_on_clients_gone:
            if self.worker_state in ("warming_up", "ready_holding", "running_sort", "returning_rest", "estop_latched"):
                if self._client_disconnect_task is None or self._client_disconnect_task.done():
                    self._client_disconnect_task = asyncio.create_task(self._client_disconnect_release_loop())
            elif self._camera_hub.active_v4l2_devices() or self._camera_hub.active_channel_count() > 0:
                asyncio.create_task(
                    asyncio.to_thread(self._camera_hub.close_all_channels, "all_clients_disconnected")
                )
        return self._ui_client_count

    async def safe_disconnect_for_page_unload(self, reason: str = "page_unload") -> dict[str, Any]:
        """Unconditionally release cameras and safely park+disconnect SO-101 on page refresh/close (never cancelled by F5 reconnect)."""
        # Always close any lingering gateway camera streams (e.g. MAIN /dev/video*) immediately
        await asyncio.to_thread(self._camera_hub.close_all_channels, reason)

        if self.worker_state in ("disconnected", "fault"):
            return {"ok": True, "worker_state": self.worker_state, "snapshot": self.snapshot()}

        pose = self.get_arm_pose_status()
        if self.worker_state == "estop_latched" and not pose["in_rest_envelope"]:
            # Physical safety guardrail: NEVER cut torque on an elevated E-Stopped arm during page unload.
            if self._debug_tracer is not None:
                self._debug_tracer.record(
                    kind="ws_event",
                    title="Page Unload · E-Stop Elevated Hold Preserved",
                    direction="Gateway -> Safety Guard",
                    status="warning",
                    summary="网页刷新或关闭时机械臂处于悬空急停状态：已关闭 MAIN 相机通道并保持持位防坠落。",
                    payload={"reason": reason, "worker_state": self.worker_state, "in_rest_envelope": False},
                )
            return {
                "ok": False,
                "preserved_elevated_estop": True,
                "worker_state": self.worker_state,
                "snapshot": self.snapshot(),
            }

        # Park an elevated non-E-Stopped arm smoothly via System 0 BEFORE releasing motor torque
        if (
            self.worker_state in ("ready_holding", "running_sort", "returning_rest")
            and not self.estop_latched
            and not pose["in_rest_envelope"]
        ):
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    self.trigger_return_to_rest(reason=reason),
                    timeout=15.0,
                )
            if self.estop_latched and not self.get_arm_pose_status()["in_rest_envelope"]:
                return {
                    "ok": False,
                    "preserved_elevated_estop": True,
                    "worker_state": self.worker_state,
                    "snapshot": self.snapshot(),
                }

        return await self.disconnect_vla_worker(reason=reason)

    async def _client_disconnect_release_loop(self) -> None:
        """Wait a short grace window (so page reloads don't drop hardware), then close all occupied channels."""
        try:
            if self._client_disconnect_grace_s > 0:
                await asyncio.sleep(self._client_disconnect_grace_s)
            if self._ui_client_count > 0:
                return

            # Always close any lingering gateway camera streams (e.g. MAIN /dev/video*) immediately
            await asyncio.to_thread(self._camera_hub.close_all_channels, "all_clients_disconnected")

            if self.worker_state in ("disconnected", "fault"):
                return

            pose = self.get_arm_pose_status()
            if self.worker_state == "estop_latched" and not pose["in_rest_envelope"]:
                # Physical safety guardrail: NEVER silently cut torque on an elevated E-Stopped arm
                # without human confirmation. Non-worker cameras (MAIN) are already closed above.
                if self._debug_tracer is not None:
                    self._debug_tracer.record(
                        kind="ws_event",
                        title="Client Disconnect · E-Stop Elevated Hold Preserved",
                        direction="Gateway -> Safety Guard",
                        status="warning",
                        summary="所有前端已断开，但机械臂处于悬空急停持位状态：已关闭 MAIN 相机通道并保持持位防坠落。",
                        payload={"worker_state": self.worker_state, "in_rest_envelope": False},
                    )
                return

            # Park an elevated non-E-Stopped arm smoothly via System 0 before releasing motor torque
            if (
                self.worker_state in ("ready_holding", "running_sort", "returning_rest")
                and not self.estop_latched
                and not pose["in_rest_envelope"]
            ):
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        self.trigger_return_to_rest(reason="all_clients_disconnected"),
                        timeout=15.0,
                    )
                if self._ui_client_count > 0:
                    return
                if self.estop_latched and not self.get_arm_pose_status()["in_rest_envelope"]:
                    return

            if self._ui_client_count > 0:
                return

            await self.disconnect_vla_worker(reason="all_clients_disconnected")
        except asyncio.CancelledError:
            raise
        finally:
            if self._client_disconnect_task is asyncio.current_task():
                self._client_disconnect_task = None

    def set_conversation_hub(self, hub: Any) -> None:
        self._conversation_hub = hub

    def set_vlm_service(self, vlm: Any) -> None:
        self._vlm_service = vlm

    def set_run_recorder(self, recorder: Any | None) -> None:
        self._run_recorder = recorder

    def set_world_state(self, world_state: Any | None) -> None:
        self._world_state = world_state
        if world_state is not None and hasattr(world_state, "register_event_listener"):
            world_state.register_event_listener(self._on_world_event)

    def _on_world_event(self, evt: Any) -> None:
        """Forward hand intrusion state transitions from WorldStateEngine to vla-runtime System-0 IPC."""
        etype = str(getattr(evt, "event_type", "") or "")
        if etype not in ("HUMAN_INTRUSION_DETECTED", "HUMAN_CLEARED"):
            return
        hand_present = etype == "HUMAN_INTRUSION_DETECTED"
        if not self._proc or self._proc.returncode is not None:
            return
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.sync_hand_present_to_worker(hand_present))
        except RuntimeError:
            pass

    async def sync_hand_present_to_worker(self, hand_present: bool) -> bool:
        """Push workspace hand-intrusion flag to vla-runtime so System-0 Retract waits at clearance height."""
        if not self._proc or self._proc.returncode is not None:
            return False
        try:
            await self._send_ipc("set_hand_present", hand_present=bool(hand_present))
            return True
        except Exception:
            return False

    def get_runtime_rates(self) -> dict[str, Any]:
        now = time.monotonic()
        recent = [ts for ts in self._telemetry_ts if (now - ts) <= 2.5]
        tel_hz = 0.0
        if len(recent) >= 2:
            span = recent[-1] - recent[0]
            if span > 0.05:
                tel_hz = round((len(recent) - 1) / span, 2)
        settings = self._settings_store.get()
        cfg_fps = float(settings.robot.fps or 30)
        n_steps = max(1, int(settings.robot.n_action_steps or 30))
        return {
            "telemetry_hz": tel_hz,
            "vla_configured_hz": cfg_fps,
            "vla_chunk_replan_hz": round(cfg_fps / n_steps, 2),
            "vla_last_avg_hz": self._last_vla_avg_hz,
            "retract_hz": cfg_fps,
            "estop_signal_ms": 1.0,
            "preempt_budget_ms": 35.0,
            "camera_shm_hz": 15.0,
            "camera_ws_hz": float(settings.cameras.mjpeg_fps or 12),
            "recorder_video_hz": float(settings.recording.video_fps or 10),
        }

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        return self.event_bus.subscribe()

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self.event_bus.unsubscribe(q)

    async def broadcast(self, event: dict[str, Any]) -> None:
        await self.event_bus.publish(event)
        if self._debug_tracer is not None:
            etype = str(event.get("type") or "")
            if etype in (
                "item_updated",
                "item_completed",
                "retract_started",
                "retract_completed",
                "estop_latched",
                "estop_cleared",
                "collision_lock_cleared",
                "vla_worker_state",
            ):
                is_ipc = etype in ("retract_started", "retract_completed", "vla_worker_state", "item_completed")
                status = "error" if etype == "estop_latched" else ("warning" if etype == "retract_started" else "ok")
                compact_payload = {k: v for k, v in event.items() if k != "snapshot"}
                self._debug_tracer.record(
                    kind="vla_ipc" if is_ipc else "ws_event",
                    title=f"{'VLA IPC' if is_ipc else 'WS'} · {etype}",
                    direction="VlaSupervisor ↔ vla-runtime" if is_ipc else "Gateway → WS /ws/state",
                    status=status,
                    summary=str(
                        event.get("reason")
                        or event.get("worker_state")
                        or (event.get("item") or {}).get("label_zh")
                        or etype
                    ),
                    payload=compact_payload,
                )

    def get_arm_pose_status(self) -> dict[str, Any]:
        joints = dict(self.arm_pose.get("joints_deg") or MEASURED_REST_JOINTS_DEG)
        in_rest, max_delta = compute_arm_rest_envelope(joints)
        return {
            "ok": True,
            "worker_state": self.worker_state,
            "estop_latched": self.estop_latched,
            "layer": str(self.arm_pose.get("layer") or "idle"),
            "phase": str(self.arm_pose.get("phase") or "rest"),
            "in_rest_envelope": in_rest,
            "max_rest_delta_deg": max_delta,
            "joints_deg": joints,
        }

    def snapshot(self) -> dict[str, Any]:
        settings = self._settings_store.get()
        pose_now = self.get_arm_pose_status()
        arm_pose_out = {
            **self.arm_pose,
            "in_rest_envelope": pose_now["in_rest_envelope"],
            "max_rest_delta_deg": pose_now["max_rest_delta_deg"],
        }
        return {
            "backend": settings.robot.backend,
            "policy_id": settings.robot.policy_id,
            "policy_family": settings.robot.policy_family,
            "worker_state": self.worker_state,
            "worker_error": self.worker_error,
            "warmup_stage": self.warmup_stage,
            "estop_latched": self.estop_latched,
            "estop_reason": self.estop_reason,
            "collision_hard_locked": bool(self._world_state.collision_locked) if self._world_state is not None else False,
            "collision_reason": str(self._world_state.collision_reason or "") if self._world_state is not None else "",
            "world_state": self._world_state.snapshot_dict() if self._world_state is not None else None,
            "avatar_mood": self.avatar_mood,
            "arm_pose": arm_pose_out,
            "inventory": self.inventory.to_dict(),
            "queue": [i.to_dict() for i in self.queue[-24:]],
            "active_v4l2_devices": list(self._camera_hub.active_v4l2_devices()),
            "active_camera_channels": self._camera_hub.active_channel_count(),
            "connected_ui_clients": self._ui_client_count,
            "active_run_id": self._run_recorder.current_run_id if self._run_recorder is not None else None,
            "video_recording_active": bool(self._run_recorder.is_video_recording) if self._run_recorder is not None else False,
            "last_motion_outcome": self.last_motion_outcome,
            "vla_capabilities": (
                {
                    "policy_id": self.vla_capabilities.policy_id,
                    "policy_family": self.vla_capabilities.policy_family,
                    "protocol_id": self.vla_capabilities.protocol_id,
                    "allowed_tasks": list(self.vla_capabilities.allowed_tasks),
                    "device": self.vla_capabilities.device,
                    "vram_used_gb": self.vla_capabilities.vram_used_gb,
                    "rest_pose_deg": list(self.vla_capabilities.rest_pose_deg),
                    "frame_relay_roles": list(self.vla_capabilities.frame_relay_roles),
                }
                if self.vla_capabilities
                else None
            ),
        }

    def preflight(self, *, deep_probe: bool = True) -> dict[str, Any]:
        """Read-only deep hardware, 6-servo bus, live V4L2 camera, and model preflight driven by `config/config.yaml`."""
        settings = self._settings_store.get()
        cfg_file = self._settings_store.config_display_path()
        overlay = load_local_hardware_overlay()
        vla_py = resolve_executable_path(settings.robot.vla_python_executable)
        vla_venv_ok, vla_venv_missing = _check_vla_venv_packages(vla_py)
        cuda_ok = True
        cuda_hint = ""
        if settings.robot.device == "cuda" and not (
            os.path.exists("/dev/nvidia0") or os.path.exists("/dev/nvidiactl")
        ):
            cuda_ok = False
            cuda_hint = "config.yaml 配置了 robot.device=cuda，但未检测到 /dev/nvidia0 GPU 设备节点。"

        ckpt_dir = resolve_repo_path(settings.robot.checkpoint_path)
        weights_file = ckpt_dir / "model.safetensors"
        policy_family = str(settings.robot.policy_family or "smolvla").lower()
        family_display = {"smolvla": "SmolVLA", "pi05": "π₀.₅", "groot": "GR00T N1.7"}.get(
            policy_family, policy_family.upper()
        )
        base_dep = check_policy_base_dependency(policy_family, settings.robot.base_vlm_path)
        calib_file = resolve_repo_path(settings.robot.calibration_dir) / f"{settings.robot.follower_id}.json"
        profile_file = resolve_repo_path(settings.robot.profile_path)
        calib_ok, calib_val, calib_hint = _validate_calibration_json(calib_file)
        profile_ok, profile_val, profile_hint = _validate_profile_json(profile_file)

        follower_port = settings.robot.follower_port.strip() or str(overlay.get("follower_port") or "")
        top_cam = (settings.cameras.top or "").strip()
        wrist_cam = (settings.cameras.wrist or "").strip()
        main_cam = (settings.cameras.main or "").strip()

        serial_disp, serial_real, serial_ok = summarize_device_binding(follower_port)
        top_disp, top_real, top_ok = summarize_device_binding(top_cam)
        wrist_disp, wrist_real, wrist_ok = summarize_device_binding(wrist_cam)
        main_disp, main_real, main_ok = summarize_device_binding(main_cam)

        # Deep passive read-only SO-101 6-servo bus probe (NEVER collides with an active VLA worker)
        if not serial_ok or not serial_real:
            servo_probe: dict[str, Any] = {
                "ok": False,
                "current_value": "前置串口未就绪，无法探测 6 舵机",
                "fix_hint_zh": f"请先插好 SO-101 USB 串口并在 {cfg_file} 中核对 robot.follower_port。",
            }
        elif self.is_hardware_connected():
            servo_probe = {
                "ok": True,
                "current_value": "已由 VLA Worker 接管持位（6 舵机在线）",
                "fix_hint_zh": "",
            }
        elif deep_probe:
            servo_probe = probe_so101_servo_bus(serial_real, rounds=3)
        else:
            servo_probe = {
                "ok": True,
                "current_value": f"串口可读 ({serial_real})",
                "fix_hint_zh": "",
            }

        # Deep concurrent V4L2 live frame probes for cameras not already held by VLA worker / CameraHub
        active_devs = set(self._camera_hub.active_v4l2_devices())
        cam_probes: dict[str, dict[str, Any]] = {}
        cam_specs: list[tuple[str, str, str | None, bool]] = [
            ("top", top_disp, top_real, top_ok),
            ("wrist", wrist_disp, wrist_real, wrist_ok),
            ("main", main_disp, main_real, main_ok),
        ]
        to_probe: list[tuple[str, str]] = []
        for role, disp, real, path_ok in cam_specs:
            if role == "main" and not main_cam:
                cam_probes[role] = {"ok": True, "current_value": "未启用", "fix_hint_zh": ""}
            elif not path_ok or not real:
                cam_probes[role] = {
                    "ok": False,
                    "current_value": disp,
                    "fix_hint_zh": f"未找到 {role.upper()} 相机设备，请检查 USB 连接或在 {cfg_file} 中修改 cameras.{role}。",
                }
            elif (self.is_hardware_connected() and role in ("top", "wrist")) or (real in active_devs):
                cam_probes[role] = {
                    "ok": True,
                    "current_value": f"{disp} · 采集流在线",
                    "fix_hint_zh": "",
                }
            elif deep_probe:
                to_probe.append((role, real))
            else:
                cam_probes[role] = {"ok": True, "current_value": disp, "fix_hint_zh": ""}

        if to_probe:
            with ThreadPoolExecutor(max_workers=len(to_probe)) as pool:
                futs = {role: pool.submit(probe_v4l2_camera_live, real, role) for role, real in to_probe}
                for role, fut in futs.items():
                    try:
                        cam_probes[role] = fut.result(timeout=6.0)
                    except Exception as exc:
                        cam_probes[role] = {
                            "ok": False,
                            "current_value": f"相机 {role.upper()} 探测超时 ({type(exc).__name__})",
                            "fix_hint_zh": f"相机 {role.upper()} 取流探活超时，请重新插拔 USB 或检查设备占用。",
                        }

        checks = {
            "vla_venv_ready": bool(vla_venv_ok and cuda_ok),
            "weights_ready": weights_file.is_file(),
            "offline_base_vlm_ready": bool(base_dep["ok"]),
            "calibration_ready": calib_ok,
            "profile_ready": profile_ok,
            "serial_port_ready": serial_ok,
            "so101_servos_ready": bool(servo_probe.get("ok")),
            "top_camera_ready": bool(cam_probes["top"]["ok"]),
            "wrist_camera_ready": bool(cam_probes["wrist"]["ok"]),
            "main_camera_ready": bool(cam_probes["main"]["ok"]),
        }
        hard_required_list = [
            "vla_venv_ready",
            "weights_ready",
            "offline_base_vlm_ready",
            "calibration_ready",
            "profile_ready",
            "serial_port_ready",
            "so101_servos_ready",
            "top_camera_ready",
            "wrist_camera_ready",
        ]
        if main_cam:
            hard_required_list.append("main_camera_ready")
        hard_required = tuple(hard_required_list)

        # (label_zh, config_field, current_value, fix_hint_zh)
        item_meta: dict[str, tuple[str, str, str, str]] = {
            "vla_venv_ready": (
                PREFLIGHT_LABELS_ZH["vla_venv_ready"],
                "robot.vla_python_executable",
                f"{settings.robot.vla_python_executable} ({settings.robot.device.upper()})"
                if (vla_venv_ok and cuda_ok)
                else (cuda_hint or f"缺少依赖：{', '.join(vla_venv_missing)}"),
                cuda_hint
                or f"请运行 python3 scripts/setup_vla.py 修复 VLA 环境，或在 {cfg_file} 中核对 robot.vla_python_executable。",
            ),
            "weights_ready": (
                f"{family_display} 策略权重 ({settings.robot.policy_id})",
                "robot.checkpoint_path",
                settings.robot.checkpoint_path,
                f"未找到 {family_display} model.safetensors，请运行 python3 scripts/pull_policy.py --policy-id {settings.robot.policy_id} 或在 {cfg_file} 中核对 robot.checkpoint_path。",
            ),
            "offline_base_vlm_ready": (
                str(base_dep["label_zh"]),
                "robot.base_vlm_path",
                str(base_dep["current_value"]),
                str(base_dep["fix_hint_zh"]) or f"请在 {cfg_file} 中核对 robot.base_vlm_path。",
            ),
            "calibration_ready": (
                f"SO-101 从臂关节标定档 ({settings.robot.follower_id}.json)",
                "robot.calibration_dir",
                calib_val,
                calib_hint or f"请在 {cfg_file} 中核对 robot.calibration_dir。",
            ),
            "profile_ready": (
                PREFLIGHT_LABELS_ZH["profile_ready"],
                "robot.profile_path",
                profile_val,
                profile_hint or f"请在 {cfg_file} 中核对 robot.profile_path。",
            ),
            "serial_port_ready": (
                f"SO-101 串口总线 ({serial_disp})",
                "robot.follower_port",
                serial_disp,
                f"请检查 SO-101 USB 串口线连接并在 {cfg_file} 中核对 robot.follower_port。",
            ),
            "so101_servos_ready": (
                PREFLIGHT_LABELS_ZH["so101_servos_ready"],
                "robot.follower_port",
                str(servo_probe.get("current_value") or ""),
                str(servo_probe.get("fix_hint_zh") or "请检查机械臂外接供电开关与 6 舵机菊花链排线。"),
            ),
            "top_camera_ready": (
                f"俯视相机 TOP ({top_disp})",
                "cameras.top",
                str(cam_probes["top"].get("current_value") or top_disp),
                str(cam_probes["top"].get("fix_hint_zh") or f"请检查 TOP 相机连接并在 {cfg_file} 中修改 cameras.top。"),
            ),
            "wrist_camera_ready": (
                f"腕部相机 WRIST ({wrist_disp})",
                "cameras.wrist",
                str(cam_probes["wrist"].get("current_value") or wrist_disp),
                str(cam_probes["wrist"].get("fix_hint_zh") or f"请检查 WRIST 相机连接并在 {cfg_file} 中修改 cameras.wrist。"),
            ),
            "main_camera_ready": (
                f"第三视角主摄 MAIN ({main_disp if main_cam else '未启用·可选'})",
                "cameras.main",
                str(cam_probes["main"].get("current_value") or (main_disp if main_cam else "未启用")),
                str(cam_probes["main"].get("fix_hint_zh") or f"请检查 MAIN 相机连接或在 {cfg_file} 中置空 cameras.main。"),
            ),
        }

        missing = [k for k in hard_required if not checks[k]]
        missing_zh = [item_meta[k][0] for k in missing]
        checks_zh = [
            {
                "key": k,
                "label_zh": item_meta[k][0],
                "config_field": item_meta[k][1],
                "current_value": item_meta[k][2],
                "fix_hint_zh": item_meta[k][3],
                "ok": bool(val),
                "required": k in hard_required,
            }
            for k, val in checks.items()
        ]
        ready = len(missing) == 0
        return {
            "ok": True,
            "ready": ready,
            "missing": missing,
            "missing_zh": missing_zh,
            "vla_venv_missing": vla_venv_missing,
            "servo_probe": servo_probe,
            "checks": checks,
            "checks_zh": checks_zh,
            "resolved_devices": {
                "follower_port": serial_real,
                "top": top_real,
                "wrist": wrist_real,
                "main": main_real,
            },
            "worker_state": self.worker_state,
            "protocol": settings.robot.task_protocol,
            "policy_id": settings.robot.policy_id,
            "policy_family": settings.robot.policy_family,
            "policies": list_manifest_policies(),
            "summary": (
                f"硬件、6 舵机与实时取流检查全部 PASS（{settings.robot.policy_id}）。"
                if ready
                else f"存在未通过项：{'、'.join(missing_zh)}"
            ),
        }

    async def set_avatar_mood(self, mood: str) -> None:
        self.avatar_mood = mood
        await self.broadcast({"type": "avatar_mood", "mood": mood})

    async def set_inventory(self, inv: StationInventorySnapshot) -> None:
        async with self._lock:
            self.inventory = inv
            if inv.verification_state == "verified":
                self.last_pick_failed_out_of_rest = False
        await self.broadcast({"type": "inventory_updated", "inventory": inv.to_dict()})

    async def mark_inventory_stale(self, reason: str = "") -> None:
        """Invalidate cached visual verification after any physical pick or worker reconnect/disconnect."""
        async with self._lock:
            cur = self.inventory
            if cur.verification_state == "stale" and (not reason or reason in cur.notes):
                return
            note_suffix = f" ({reason})" if reason else ""
            self.inventory = StationInventorySnapshot(
                guoren=cur.guoren,
                nangua=cur.nangua,
                mahua=cur.mahua,
                bin_left=cur.bin_left,
                bin_middle=cur.bin_middle,
                bin_right=cur.bin_right,
                unknown_objects=cur.unknown_objects,
                source=cur.source,
                verification_state="stale",
                confidence=0.0,
                notes=f"需重新双摄扫描复检{note_suffix}".strip(),
                observed_at_iso=cur.observed_at_iso,
                scan_id=cur.scan_id,
                stale_reason=reason,
                extra_mat_counts=dict(cur.extra_mat_counts),
                extra_bin_counts=dict(cur.extra_bin_counts),
            )
            inv_dict = self.inventory.to_dict()
        await self.broadcast({"type": "inventory_updated", "inventory": inv_dict, "reason": reason})

    async def _set_worker_state(self, state: VlaWorkerState, error: str | None = None) -> None:
        safe_error = str(sanitize_for_debug_trace(error)) if error else None
        self.worker_state = state
        self.worker_error = safe_error
        await self.broadcast(
            {
                "type": "vla_worker_state",
                "worker_state": state,
                "worker_error": safe_error,
                "warmup_stage": self.warmup_stage,
                "snapshot": self.snapshot(),
            }
        )

    async def connect_vla_worker(
        self,
        *,
        dry_sim_worker: bool = False,
        sim_duration_s: float | None = None,
    ) -> dict[str, Any]:
        """Explicit operator-triggered warm-load connection to self-contained vla-runtime/.venv."""
        async with self._lifecycle_lock:
            if self.worker_state in ("warming_up", "ready_holding", "running_sort", "returning_rest", "estop_latched"):
                return {
                    "ok": True,
                    "already_connected": True,
                    "worker_state": self.worker_state,
                    "snapshot": self.snapshot(),
                }

            settings = self._settings_store.get()
            if not dry_sim_worker:
                pf = self.preflight()
                if not pf["ready"]:
                    return {"ok": False, "error": pf["summary"], "preflight": pf}

            # Clear any stale E-Stop latch before starting a fresh worker connection
            self._disconnecting = False
            self._intentional_shutdown = False
            self.estop_latched = False
            self.estop_reason = None
            self.arm_pose = {**self.arm_pose, "mode": "idle", "layer": "idle", "estop_held": False}
            self.warmup_stage = {"step": 1, "total": 4, "label": "正在释放相机预览句柄并启动 VLA 子进程…"}
            await self._set_worker_state("warming_up", None)
            if not dry_sim_worker:
                # Acquire exclusive V4L2 lease FIRST so background /ws/cameras can NEVER steal top/wrist mid-warmup!
                await asyncio.to_thread(self._camera_hub.acquire_vla_camera_lease)

            relay_dir = Path("/dev/shm") / f"alice_csf_relay_{os.getpid()}"
            relay_dir.mkdir(parents=True, exist_ok=True)
            self._relay_dir = relay_dir

            vla_py = resolve_executable_path(settings.robot.vla_python_executable)
            if dry_sim_worker and not vla_py.is_file():
                vla_py = Path(os.sys.executable)

            overlay = load_local_hardware_overlay()
            top_cam = (settings.cameras.top or "").strip()
            wrist_cam = (settings.cameras.wrist or "").strip()
            follower_port = settings.robot.follower_port.strip() or str(overlay.get("follower_port") or "")

            cmd = [
                str(vla_py),
                "-m",
                "vla_runtime.worker",
                "--checkpoint",
                str(resolve_repo_path(settings.robot.checkpoint_path)),
                "--profile",
                str(resolve_repo_path(settings.robot.profile_path)),
                "--device",
                settings.robot.device,
                "--n-action-steps",
                str(settings.robot.n_action_steps),
                "--relay-dir",
                str(relay_dir),
                "--policy-id",
                settings.robot.policy_id,
                "--policy-family",
                settings.robot.policy_family,
                "--stop-on-rest" if settings.robot.stop_on_rest else "--no-stop-on-rest",
                "--emit-warmup-stages",
            ]
            resolved_base_dep = check_policy_base_dependency(
                settings.robot.policy_family, settings.robot.base_vlm_path
            ).get("resolved_path")
            if resolved_base_dep:
                cmd.extend(["--base-vlm", str(resolved_base_dep)])
            elif settings.robot.base_vlm_path:
                cand_base = resolve_repo_path(settings.robot.base_vlm_path)
                if cand_base.is_dir():
                    cmd.extend(["--base-vlm", str(cand_base)])
            if dry_sim_worker:
                cmd.extend(["--sim-driver", "--fast-retract"])
                if sim_duration_s is not None:
                    cmd.extend(["--sim-duration-s", str(float(sim_duration_s))])
            else:
                cmd.extend(
                    [
                        "--arm-hardware",
                        "--follower-port",
                        follower_port,
                        "--follower-id",
                        settings.robot.follower_id,
                        "--calibration-dir",
                        str(resolve_repo_path(settings.robot.calibration_dir)),
                        "--top-cam",
                        str(top_cam),
                        "--wrist-cam",
                        str(wrist_cam),
                    ]
                )

            env = dict(os.environ)
            vla_src = str(REPO_ROOT / "vla-runtime")
            env["PYTHONPATH"] = vla_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"

            loop = asyncio.get_running_loop()
            self._hello_future = loop.create_future()
            self._stderr_tail.clear()
            self._last_actor_tick_age_ms = 0.0
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                )
                self._reader_task = asyncio.create_task(self._read_worker_stdout())
                self._stderr_task = asyncio.create_task(self._drain_worker_stderr())
                hello = await asyncio.wait_for(self._hello_future, timeout=60.0)
            except Exception as exc:
                was_intentional = self._intentional_shutdown
                await asyncio.sleep(0.08)
                stderr_tail = " | ".join(list(self._stderr_tail)[-4:])
                await self._disconnect_unlocked(
                    reason="warmup_cancelled" if was_intentional else f"warmup_failed: {exc}"
                )
                if was_intentional:
                    return {
                        "ok": False,
                        "cancelled": True,
                        "error": "连接已取消并释放全部串口与相机通道。",
                        "worker_state": self.worker_state,
                    }
                exc_txt = str(exc).strip()
                extra = f" ({stderr_tail[-240:]})" if (stderr_tail and stderr_tail[-80:] not in exc_txt) else ""
                raw_err_msg = f"真机串口或 {settings.robot.policy_family.upper()} 策略接管失败：{exc_txt or '子进程异常退出'}{extra}"
                err_msg = str(sanitize_for_debug_trace(raw_err_msg))
                await self._set_worker_state("fault", err_msg)
                return {"ok": False, "error": err_msg, "worker_state": self.worker_state}

            self.warmup_stage = None
            self.vla_capabilities = VlaCapabilities(
                policy_id=str(hello.get("policy_id", settings.robot.policy_id)),
                policy_family=hello.get("policy_family", settings.robot.policy_family),
                protocol_id=hello.get("protocol_id", "dual-snack-sorting-sort-v1"),
                allowed_tasks=tuple(hello.get("allowed_tasks") or ()),
                device=str(hello.get("device", settings.robot.device)),
                vram_used_gb=float(hello.get("vram_used_gb", 0.0)),
                rest_pose_deg=tuple(float(x) for x in (hello.get("rest_pose_deg") or MEASURED_REST_JOINTS_DEG.values())),
                frame_relay_roles=tuple(hello.get("frame_relay_roles") or ()),
            )
            if isinstance(hello.get("initial_joints_deg"), dict):
                in_r, d_deg = compute_arm_rest_envelope(hello["initial_joints_deg"])
                self.arm_pose = {
                    **self.arm_pose,
                    "joints_deg": dict(hello["initial_joints_deg"]),
                    "in_rest_envelope": bool(hello.get("in_rest_envelope", in_r)),
                    "max_rest_delta_deg": float(hello.get("max_rest_delta_deg", d_deg)),
                }

            # Register zero-EBUSY bypass camera relays (already_oriented=True prevents double 180 flip on wrist!)
            for role in self.vla_capabilities.frame_relay_roles:
                if role in ("top", "wrist"):
                    jpg_path = relay_dir / f"{role}.jpg"
                    await asyncio.to_thread(
                        self._camera_hub.register_bypass_provider,
                        role,  # type: ignore[arg-type]
                        lambda p=jpg_path: _read_shared_jpeg(p),
                        already_oriented=True,
                    )

            self._last_pong_ts = time.monotonic()
            self._intentional_shutdown = False
            self.last_pick_failed_out_of_rest = False
            self._watchdog_task = asyncio.create_task(self._heartbeat_loop())
            if not dry_sim_worker:
                self._settings_store.update({"robot": {"backend": "lerobot-rollout"}, "cameras": {"tabletop_source": "camera"}})
            await self.mark_inventory_stale("worker_connected")
            await self._set_worker_state("ready_holding", None)
            if self._run_recorder is not None:
                await asyncio.to_thread(
                    self._run_recorder.start_run,
                    trigger="hardware_connect" if not dry_sim_worker else "dry_sim_connect",
                    start_video=False if dry_sim_worker else None,
                )
            return {"ok": True, "worker_state": self.worker_state, "snapshot": self.snapshot()}

    async def disconnect_vla_worker(self, reason: str = "operator_disconnect") -> dict[str, Any]:
        # If connect_vla_worker is blocked inside _lifecycle_lock waiting for hello, abort warmup immediately
        # instead of hanging up to 60 s before releasing serial/camera/VRAM channels.
        if self.worker_state == "warming_up" and self._lifecycle_lock.locked():
            self._intentional_shutdown = True
            self._disconnecting = True
            if self._hello_future is not None and not self._hello_future.done():
                self._hello_future.set_exception(RuntimeError(f"disconnected_during_warmup:{reason}"))
            proc = self._proc
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(Exception):
                    proc.terminate()
        async with self._lifecycle_lock:
            return await self._disconnect_unlocked(reason=reason)

    async def _disconnect_unlocked(self, reason: str = "operator_disconnect") -> dict[str, Any]:
        self._intentional_shutdown = True
        self._disconnecting = True
        self.warmup_stage = None
        try:
            if (
                self._client_disconnect_task
                and not self._client_disconnect_task.done()
                and self._client_disconnect_task is not asyncio.current_task()
            ):
                self._client_disconnect_task.cancel()
                with contextlib.suppress(BaseException):
                    await self._client_disconnect_task
            if self._client_disconnect_task is not asyncio.current_task():
                self._client_disconnect_task = None

            if self._conversation_hub is not None:
                self._conversation_hub.cancel_all_turns()
            await self._cancel_pending(f"disconnected:{reason}")

            if self._watchdog_task and not self._watchdog_task.done() and self._watchdog_task is not asyncio.current_task():
                self._watchdog_task.cancel()
                with contextlib.suppress(BaseException):
                    await self._watchdog_task
            self._watchdog_task = None

            # Stop RunRecorder video capture cleanly BEFORE closing camera channels (zero V4L2/pipe race)
            if self._run_recorder is not None:
                await asyncio.to_thread(self._run_recorder.stop_run, reason=reason, wait_composite=False)

            # Close all active WS/MJPEG camera channels and gateway V4L2 handles (e.g. MAIN /dev/video*)
            # immediately so no channel can linger or re-open V4L2 during worker teardown.
            await asyncio.to_thread(self._camera_hub.close_all_channels, reason)

            # Stop the worker subprocess FIRST (releasing STS3215 torque + V4L2 top/wrist + CUDA VRAM)
            # BEFORE releasing V4L2 camera lease back to CameraHub to prevent EBUSY re-open races.
            if self._proc and self._proc.returncode is None:
                with contextlib.suppress(Exception):
                    await self._send_ipc("shutdown", reason=reason)
                    await asyncio.wait_for(self._proc.wait(), timeout=3.0)
                if self._proc.returncode is None:
                    self._proc.terminate()
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(self._proc.wait(), timeout=2.0)
                if self._proc.returncode is None:
                    self._proc.kill()
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(self._proc.wait(), timeout=1.0)
            self._proc = None

            for role in ("top", "wrist"):
                self._camera_hub.unregister_bypass_provider(role)  # type: ignore[arg-type]
            self._camera_hub.release_vla_camera_lease()
            # Final idempotent barrier: guarantee ZERO open camera channels or V4L2 fds after lease release
            await asyncio.to_thread(self._camera_hub.close_all_channels, reason)

            for task_attr in ("_reader_task", "_stderr_task"):
                t_obj: asyncio.Task[None] | None = getattr(self, task_attr)
                if t_obj and not t_obj.done() and t_obj is not asyncio.current_task():
                    t_obj.cancel()
                    with contextlib.suppress(BaseException):
                        await t_obj
                setattr(self, task_attr, None)

            for fut in list(self._task_futures.values()):
                if not fut.done():
                    fut.set_result({"ok": False, "cancelled": True, "error": f"Worker disconnected: {reason}"})
            self._task_futures.clear()
            for fut in list(self._retract_futures.values()):
                if not fut.done():
                    fut.set_result({"ok": False, "reached_rest": False, "reason": f"disconnected:{reason}"})
            self._retract_futures.clear()
            for fut in list(self._switch_policy_futures.values()):
                if not fut.done():
                    fut.set_result({"ok": False, "error": f"Worker disconnected: {reason}"})
            self._switch_policy_futures.clear()
            self._switching_policy = False
            self._active_op_id = None
            self.vla_capabilities = None

            if self._relay_dir and self._relay_dir.is_dir():
                for f in self._relay_dir.glob("*.jpg"):
                    with contextlib.suppress(OSError):
                        f.unlink()

            was_estop = self.estop_latched
            self.estop_latched = False
            self.estop_reason = None
            self.last_pick_failed_out_of_rest = False
            self.avatar_mood = "idle"
            await self.mark_inventory_stale(f"worker_disconnected:{reason}")
            self.arm_pose = {
                **self.arm_pose,
                "mode": "idle",
                "layer": "idle",
                "retract_phase": None,
                "sim_phase": "idle",
                "estop_held": False,
                "control_hz": 0.0,
            }
            if self.worker_state != "fault" or reason not in ("heartbeat_timeout", "actor_stalled"):
                await self._set_worker_state("disconnected", None)
            if was_estop:
                await self.broadcast(
                    {
                        "type": "estop_cleared",
                        "reason": reason,
                        "torque_released": True,
                        "snapshot": self.snapshot(),
                    }
                )
        finally:
            self._disconnecting = False
            self._intentional_shutdown = False
        return {
            "ok": True,
            "worker_state": self.worker_state,
            "estop_latched": False,
            "torque_released": True,
            "cameras_released": True,
            "active_v4l2_devices": list(self._camera_hub.active_v4l2_devices()),
            "snapshot": self.snapshot(),
        }

    async def _drain_worker_stderr(self) -> None:
        """Continuously drain vla-runtime stderr so Linux 64 KiB pipe buffer can NEVER fill and deadlock."""
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                raw_line = await proc.stderr.readline()
                if not raw_line:
                    break
                text = raw_line.decode("utf-8", errors="ignore").strip()
                if text:
                    self._stderr_tail.append(str(sanitize_for_debug_trace(text))[:240])
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def _send_ipc(self, msg_type: str, **payload: Any) -> None:
        async with self._ipc_write_lock:
            if not self._proc or not self._proc.stdin or self._proc.returncode is not None:
                raise RuntimeError("VLA worker process is not running")
            self._proc.stdin.write(encode_ipc_message(msg_type, **payload).encode("utf-8"))
            await self._proc.stdin.drain()

    async def _heartbeat_loop(self) -> None:
        while self._proc and self._proc.returncode is None:
            await asyncio.sleep(2.0)
            if not self._proc or self._proc.returncode is not None:
                break
            try:
                await self._send_ipc("ping", ts=time.monotonic())
            except Exception:
                break
            if self.worker_state != "warming_up" and not self._switching_policy:
                if (time.monotonic() - self._last_pong_ts) > 8.0:
                    await self._set_worker_state("fault", "VLA 推理子进程心跳超时，已自动停机保护。")
                    await self.disconnect_vla_worker(reason="heartbeat_timeout")
                    break
                if self._last_actor_tick_age_ms > 5000.0:
                    await self._set_worker_state(
                        "fault",
                        f"VLA 硬件控制线程响应停滞 ({round(self._last_actor_tick_age_ms)} ms)，已自动停机保护。",
                    )
                    await self.disconnect_vla_worker(reason="actor_stalled")
                    break

    async def _read_worker_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                raw_line = await self._proc.stdout.readline()
                if not raw_line:
                    break
                msg = decode_ipc_line(raw_line.decode("utf-8", errors="ignore"))
                if not msg:
                    continue
                mtype = msg.get("type")
                if mtype == "warmup_stage":
                    self.warmup_stage = {
                        "step": int(msg.get("step", 1)),
                        "total": int(msg.get("total", 4)),
                        "label": str(msg.get("label") or "正在初始化真机环境…"),
                    }
                    await self.broadcast({"type": "worker_warmup_stage", "warmup_stage": self.warmup_stage})
                elif mtype == "hello" and self._hello_future and not self._hello_future.done():
                    self._hello_future.set_result(msg)
                elif mtype == "pong":
                    self._last_pong_ts = time.monotonic()
                    if msg.get("actor_tick_age_ms") is not None:
                        self._last_actor_tick_age_ms = float(msg["actor_tick_age_ms"])
                    if isinstance(msg.get("joints_deg"), dict):
                        in_r, d_deg = compute_arm_rest_envelope(msg["joints_deg"])
                        self.arm_pose = {
                            **self.arm_pose,
                            "joints_deg": dict(msg["joints_deg"]),
                            "in_rest_envelope": bool(msg.get("in_rest_envelope", in_r)),
                            "max_rest_delta_deg": float(msg.get("max_rest_delta_deg", d_deg)),
                        }
                        if self._run_recorder is not None:
                            self._run_recorder.record_robot_telemetry(
                                worker_state=self.worker_state,
                                joints_deg=dict(msg["joints_deg"]),
                                max_rest_delta_deg=float(msg.get("max_rest_delta_deg", d_deg)),
                                in_rest=bool(msg.get("in_rest_envelope", in_r)),
                            )
                        if self._world_state is not None:
                            self._world_state.update_kinematics(
                                msg["joints_deg"],
                                in_rest=bool(msg.get("in_rest_envelope", in_r)),
                                worker_state=self.worker_state,
                            )
                elif mtype == "telemetry":
                    now_mono = time.monotonic()
                    self._telemetry_ts.append(now_mono)
                    layer = str(msg.get("layer") or "system1_vla")
                    mode = str(msg.get("mode") or ("go_rest" if layer == "system0_retract" else "vla_run"))
                    retract_phase = msg.get("retract_phase")
                    j_deg = msg.get("joints_deg") if isinstance(msg.get("joints_deg"), dict) else self.arm_pose["joints_deg"]
                    in_r, d_deg = compute_arm_rest_envelope(j_deg)
                    ctrl_hz = float(msg.get("hz", 0.0))
                    if layer == "system1_vla" and ctrl_hz > 0:
                        self._last_vla_avg_hz = round(ctrl_hz, 2)
                    self.arm_pose = {
                        **self.arm_pose,
                        "mode": "estop_hold" if msg.get("estop_held") else mode,
                        "layer": layer,
                        "phase": msg.get("phase", mode),
                        "retract_phase": retract_phase,
                        "sim_phase": "returning_rest" if layer == "system0_retract" else "sorting",
                        "joints_deg": dict(j_deg),
                        "in_rest_envelope": bool(msg.get("in_rest_envelope", in_r)),
                        "max_rest_delta_deg": float(msg.get("max_rest_delta_deg", d_deg)),
                        "elapsed_s": float(msg.get("elapsed_s", self.arm_pose.get("elapsed_s", 0.0))),
                        "max_duration_s": float(msg.get("max_duration_s", self.arm_pose.get("max_duration_s", 20.0))),
                        "stop_on_rest": bool(msg.get("stop_on_rest", self.arm_pose.get("stop_on_rest", True))),
                        "progress": float(msg.get("progress", 0.0)),
                        "control_hz": ctrl_hz,
                        "estop_held": bool(msg.get("estop_held", False)),
                    }
                    if self._run_recorder is not None:
                        self._run_recorder.record_robot_telemetry(
                            worker_state=self.worker_state,
                            joints_deg=dict(j_deg),
                            max_rest_delta_deg=float(msg.get("max_rest_delta_deg", d_deg)),
                            in_rest=bool(msg.get("in_rest_envelope", in_r)),
                        )
                    if self._world_state is not None:
                        cmd_deg = msg.get("last_cmd_joints_deg") or msg.get("commanded_deg")
                        self._world_state.update_kinematics(
                            j_deg,
                            in_rest=bool(msg.get("in_rest_envelope", in_r)),
                            worker_state=self.worker_state,
                            commanded_deg=cmd_deg if isinstance(cmd_deg, dict) else None,
                            joint_loads_pct=msg.get("joint_loads_pct") if isinstance(msg.get("joint_loads_pct"), dict) else None,
                            joint_currents_ma=msg.get("joint_currents_ma") if isinstance(msg.get("joint_currents_ma"), dict) else None,
                        )
                    await self.broadcast({"type": "arm_pose", "arm_pose": dict(self.arm_pose)})
                elif mtype == "retract_started":
                    req_id = str(msg.get("request_id") or "")
                    if self._active_op_id is None or self._active_op_id == req_id:
                        if not self.estop_latched and self.worker_state in ("ready_holding", "running_sort"):
                            await self._set_worker_state("returning_rest", None)
                        self.arm_pose = {
                            **self.arm_pose,
                            "mode": "go_rest",
                            "layer": "system0_retract",
                            "phase": "s1_release",
                            "retract_phase": "s1_release",
                        }
                    await self.broadcast({"type": "retract_started", **msg, "arm_pose": dict(self.arm_pose)})
                elif mtype == "retract_result":
                    req_id = str(msg.get("request_id") or "")
                    fut = self._retract_futures.pop(req_id, None)
                    if fut and not fut.done():
                        fut.set_result(msg)
                    is_current = self._active_op_id is None or self._active_op_id == req_id
                    if is_current:
                        self._active_op_id = None
                    if is_current and not self.estop_latched and self.worker_state == "returning_rest":
                        await self._set_worker_state("ready_holding", None)
                    j_end = msg.get("final_joints_deg") if isinstance(msg.get("final_joints_deg"), dict) else self.arm_pose["joints_deg"]
                    in_r, d_deg = compute_arm_rest_envelope(j_end)
                    reached_rest = bool(msg.get("reached_rest") or msg.get("in_rest_envelope", in_r))
                    if reached_rest:
                        self.last_pick_failed_out_of_rest = False
                        if self._world_state is not None:
                            self._world_state.update_kinematics(
                                j_end,
                                in_rest=True,
                                worker_state=self.worker_state,
                            )
                            self._world_state.emit_event(
                                event_type="ARM_RETURNED_REST",
                                detail="System-0 已安全归位至 Rest 停泊包络内",
                                severity="info",
                                payload={
                                    "request_id": req_id,
                                    "max_rest_delta_deg": float(msg.get("max_rest_delta_deg", d_deg)),
                                    "release_mode_executed": msg.get("release_mode_executed"),
                                    "trigger_reason": msg.get("trigger_reason"),
                                },
                            )
                    if is_current:
                        self.arm_pose = {
                            **self.arm_pose,
                            "mode": "estop_hold" if self.estop_latched else "idle",
                            "layer": "estop_lock" if self.estop_latched else "idle",
                            "phase": "rest" if msg.get("reached_rest") else self.arm_pose.get("phase", "rest"),
                            "retract_phase": None,
                            "joints_deg": dict(j_end),
                            "in_rest_envelope": bool(msg.get("in_rest_envelope", in_r)),
                            "max_rest_delta_deg": float(msg.get("max_rest_delta_deg", d_deg)),
                            "control_hz": 0.0,
                        }
                    await self.broadcast({"type": "retract_completed", **msg, "arm_pose": dict(self.arm_pose)})
                elif mtype == "task_result":
                    self._last_hold_evidence = {
                        "pre_hold_cmd_gripper_deg": msg.get("pre_hold_cmd_gripper_deg"),
                        "pre_hold_present_gripper_deg": msg.get("pre_hold_present_gripper_deg"),
                        "pre_hold_gripper_stall_deg": float(msg.get("pre_hold_gripper_stall_deg") or 0.0),
                        "hold_joint_loads": msg.get("hold_joint_loads") if isinstance(msg.get("hold_joint_loads"), dict) else {},
                        "last_cmd_joints_deg": msg.get("last_cmd_joints_deg") if isinstance(msg.get("last_cmd_joints_deg"), dict) else {},
                    }
                    tid = str(msg.get("task_id") or "")
                    fut = self._task_futures.pop(tid, None)
                    if fut and not fut.done():
                        fut.set_result(msg)
                elif mtype == "switch_policy_result":
                    req_id = str(msg.get("request_id") or "")
                    fut = self._switch_policy_futures.pop(req_id, None)
                    if fut and not fut.done():
                        fut.set_result(msg)
                elif mtype == "estop_ack":
                    self.arm_pose = {**self.arm_pose, "mode": "estop_hold", "layer": "estop_lock", "estop_held": True}
                    await self.broadcast({"type": "arm_pose", "arm_pose": dict(self.arm_pose)})
        finally:
            if self._hello_future and not self._hello_future.done():
                await asyncio.sleep(0.05)
                rc = self._proc.returncode if self._proc is not None else None
                tail = " | ".join(list(self._stderr_tail)[-4:])
                detail = tail[-300:] if tail else f"vla-runtime 子进程提前退出 (code={rc})"
                self._hello_future.set_exception(RuntimeError(detail))

        if not self._intentional_shutdown and self.worker_state in (
            "ready_holding",
            "running_sort",
            "returning_rest",
            "estop_latched",
        ):
            tail_hint = f"（{self._stderr_tail[-1]}）" if self._stderr_tail else ""
            if self._run_recorder is not None:
                await asyncio.to_thread(self._run_recorder.stop_run, reason="worker_fault", wait_composite=False)
            await self._set_worker_state("fault", f"VLA 推理子进程意外退出{tail_hint}，已暂停派单并自动关闭相机通道。")
            for role in ("top", "wrist"):
                self._camera_hub.unregister_bypass_provider(role)  # type: ignore[arg-type]
            await asyncio.to_thread(self._camera_hub.close_all_channels, "worker_fault")
            self._camera_hub.release_vla_camera_lease()
            await asyncio.to_thread(self._camera_hub.close_all_channels, "worker_fault")
            if self._relay_dir and self._relay_dir.is_dir():
                for f in self._relay_dir.glob("*.jpg"):
                    with contextlib.suppress(OSError):
                        f.unlink()

    async def execute_single_vla_pick(
        self,
        sku_id: SkuSlotId,
        *,
        max_duration_s: float | None = None,
        slice_timeout_s: float | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Execute ONE native 30 Hz LeRobot VLA rollout (supports <35 ms hot-switch from running_sort/returning_rest)."""
        if self.estop_latched:
            return {
                "ok": False,
                "estop_latched": True,
                "stop_reason": "estop_latched",
                "in_rest_envelope": self.get_arm_pose_status()["in_rest_envelope"],
                "reason": "持位急停已锁死，请先解除急停再执行抓取。",
            }

        if (
            self.worker_state not in ("ready_holding", "running_sort", "returning_rest")
            or self._proc is None
            or self._proc.returncode is not None
        ):
            return {
                "ok": False,
                "code": "worker_not_connected",
                "stop_reason": "worker_not_connected",
                "in_rest_envelope": self.get_arm_pose_status()["in_rest_envelope"],
                "reason": "SO-101 真机驱动与 VLA 进程尚未连接就绪，请先点击「PASS · 进入主控台」。",
            }

        settings = self._settings_store.get()
        entry = DEFAULT_SKU_REGISTRY[sku_id]
        raw_dur = max_duration_s if max_duration_s is not None else slice_timeout_s
        eff_dur = max(0.15, min(60.0, float(raw_dur if raw_dur is not None else settings.robot.rollout_duration_s)))
        stop_on_rest = bool(settings.robot.stop_on_rest)

        await self._cancel_pending(f"preempted_by_new_task:{sku_id}")

        item = SortingQueueItem(
            id=f"pick-{uuid.uuid4().hex[:8]}",
            sku_id=sku_id,
            target_bin=entry.target_bin,
            instruction=entry.vla_canonical_instruction,
            label_zh=f"{entry.short_name_zh} → {entry.bin_label_zh}",
            sequence_index=1,
            total_in_batch=1,
            status="sorting",
        )
        async with self._lock:
            self.queue.append(item)
            if len(self.queue) > 48:
                del self.queue[: len(self.queue) - 48]

        self._active_op_id = item.id
        self.arm_pose = {
            **self.arm_pose,
            "mode": "vla_run",
            "layer": "system1_vla",
            "phase": "vla_run",
            "retract_phase": None,
            "target_sku": sku_id,
            "target_bin": entry.target_bin,
            "elapsed_s": 0.0,
            "max_duration_s": eff_dur,
            "stop_on_rest": stop_on_rest,
        }
        await self.set_avatar_mood("sorting")
        await self._set_worker_state("running_sort", None)
        await self.broadcast({"type": "item_updated", "item": item.to_dict(), "snapshot": self.snapshot()})

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._task_futures[item.id] = fut
        t0 = time.monotonic()

        try:
            await self._send_ipc(
                "run_task",
                task_id=item.id,
                task=entry.vla_canonical_instruction,
                sku_id=sku_id,
                target_bin=entry.target_bin,
                max_duration_s=eff_dur,
                n_action_steps=settings.robot.n_action_steps,
                stop_on_rest=stop_on_rest,
            )
            res = await asyncio.wait_for(fut, timeout=eff_dur + 10.0)
        except Exception as exc:
            self._task_futures.pop(item.id, None)
            if self._active_op_id == item.id:
                self._active_op_id = None
                if not self.estop_latched and self.worker_state == "running_sort":
                    await self._set_worker_state("ready_holding", None)
            item.status = "failed"
            item.stop_reason = "ipc_error"
            item.error_message = f"VLA 通信异常：{exc}"
            item.duration_s = round(time.monotonic() - t0, 2)
            in_rest_now = bool(self.get_arm_pose_status().get("in_rest_envelope", True))
            self.last_pick_failed_out_of_rest = not in_rest_now
            await self.mark_inventory_stale("post_pick_ipc_error")
            await self.broadcast({"type": "item_updated", "item": item.to_dict(), "snapshot": self.snapshot()})
            return {
                "ok": False,
                "sku_id": sku_id,
                "target_bin": entry.target_bin,
                "stop_reason": "ipc_error",
                "in_rest_envelope": self.get_arm_pose_status()["in_rest_envelope"],
                "error": str(exc),
                "reason": f"VLA 任务通信异常：{exc}",
            }

        is_current = self._active_op_id == item.id
        if is_current:
            self._active_op_id = None
            if not self.estop_latched and self.worker_state == "running_sort":
                await self._set_worker_state("ready_holding", None)

        final_joints = (
            dict(res["final_joints_deg"])
            if isinstance(res.get("final_joints_deg"), dict)
            else dict(self.arm_pose.get("joints_deg") or MEASURED_REST_JOINTS_DEG)
        )
        in_rest, max_delta = compute_arm_rest_envelope(final_joints)
        in_rest = bool(res.get("in_rest_envelope", in_rest))
        max_delta = float(res.get("max_rest_delta_deg", max_delta))

        ok = bool(res.get("ok"))
        cancelled = bool(res.get("cancelled"))
        stop_reason = str(res.get("stop_reason") or ("early_stop_rest" if ok else "failed"))
        item.duration_s = float(res.get("duration_s") or round(time.monotonic() - t0, 2))
        item.hz = float(res.get("avg_hz") or 0.0)
        item.stop_reason = stop_reason
        item.status = "completed" if ok else ("cancelled" if cancelled else "failed")
        item.error_message = str(res.get("error")) if res.get("error") else None
        item.completed_at_iso = datetime.now(timezone.utc).isoformat()
        self.last_pick_failed_out_of_rest = (not ok) and (not in_rest)
        self.last_motion_outcome = (
            "completed" if ok else ("cancelled" if cancelled else ("timeout" if stop_reason == "timeout" else "failed"))
        )
        # Invalidate previous VLM verification after EVERY physical pick attempt so System-2 never trusts stale counts
        await self.mark_inventory_stale(f"post_pick:{sku_id}:{stop_reason}")

        if is_current:
            self.arm_pose = {
                **self.arm_pose,
                "mode": "estop_hold" if self.estop_latched else "idle",
                "layer": "estop_lock" if self.estop_latched else "idle",
                "phase": "rest" if in_rest else stop_reason,
                "retract_phase": None,
                "sim_phase": "celebrating" if ok else "idle",
                "target_sku": None,
                "target_bin": None,
                "grasped_sku": None,
                "elapsed_s": item.duration_s,
                "progress": 1.0 if ok else float(self.arm_pose.get("progress", 0.0)),
                "joints_deg": final_joints,
                "in_rest_envelope": in_rest,
                "max_rest_delta_deg": max_delta,
                "control_hz": 0.0,
            }
            await self.set_avatar_mood("celebrating" if ok else "idle")

        await asyncio.to_thread(
            self._append_rollout_log,
            item,
            outcome=item.status,
            final_joints_deg=final_joints,
        )
        await self.broadcast(
            {
                "type": "item_completed" if ok else "item_updated",
                "item": item.to_dict(),
                "batch_complete": True,
                "inventory": self.inventory.to_dict(),
                "arm_pose": dict(self.arm_pose),
                "snapshot": self.snapshot(),
            }
        )
        active_pol_id = (
            self.vla_capabilities.policy_id
            if self.vla_capabilities is not None and self.vla_capabilities.policy_id
            else settings.robot.policy_id
        )
        active_pol_family = (
            self.vla_capabilities.policy_family
            if self.vla_capabilities is not None and self.vla_capabilities.policy_family
            else settings.robot.policy_family
        )
        return {
            "ok": ok,
            "cancelled": cancelled,
            "pick_id": item.id,
            "policy_id": active_pol_id,
            "policy_family": active_pol_family,
            "sku_id": sku_id,
            "name_zh": entry.short_name_zh,
            "target_bin": entry.target_bin,
            "bin_label_zh": entry.bin_label_zh,
            "canonical_instruction": entry.vla_canonical_instruction,
            "max_duration_s": eff_dur,
            "stop_on_rest": stop_on_rest,
            "duration_s": item.duration_s,
            "stop_reason": stop_reason,
            "avg_hz": item.hz,
            "in_rest_envelope": in_rest,
            "max_rest_delta_deg": max_delta,
            "final_joints_deg": final_joints,
            "rest_watcher": res.get("rest_watcher"),
            "error": res.get("error"),
        }

    def _spawn_bg_task(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def dispatch_vla_pick_async(
        self,
        sku_id: SkuSlotId,
        *,
        max_duration_s: float | None = None,
        reason: str = "realtime_async_pick",
    ) -> dict[str, Any]:
        """Validate hardware preconditions and launch a non-blocking VLA pick so Realtime voice can confirm concurrently."""
        if self.estop_latched:
            return {
                "ok": False,
                "estop_latched": True,
                "sku_id": sku_id,
                "reason": "急停已触发（持位锁死），请先解除急停再派发分拣任务。",
            }
        if not self.is_hardware_connected():
            return {
                "ok": False,
                "code": "worker_not_connected",
                "sku_id": sku_id,
                "reason": "SO-101 真机尚未连接，请先在门禁连接真机后再开始分拣。",
            }
        entry = DEFAULT_SKU_REGISTRY[sku_id]
        self._spawn_bg_task(
            self.execute_single_vla_pick(
                sku_id,
                max_duration_s=max_duration_s,
                reason=reason,
            )
        )
        # Yield one event-loop turn so the IPC `run_task` packet starts dispatching immediately
        await asyncio.sleep(0)
        return {
            "ok": True,
            "started": True,
            "status": "dispatched_running",
            "sku_id": sku_id,
            "name_zh": entry.short_name_zh,
            "target_bin": entry.target_bin,
            "bin_label_zh": entry.bin_label_zh,
            "message": (
                f"已立即同步启动 SO-101 机械臂抓取「{entry.short_name_zh}」送往{entry.bin_label_zh}（机械臂正在并行运行中）。"
                "请立刻用 1 句自然口语确认开始分拣，不要说已经完成，也不要在本轮重复调用抓取；完成后系统会自动推送结果。"
            ),
        }

    async def dispatch_return_to_rest_async(
        self,
        *,
        reason: str = "realtime_async_return_to_rest",
    ) -> dict[str, Any]:
        """Launch non-blocking System-0 return-to-rest so Realtime voice can confirm concurrently."""
        if self.estop_latched:
            return {
                "ok": False,
                "estop_latched": True,
                "reason": "急停已触发（持位锁死），请先解除急停后再归位。",
            }
        if not self.is_hardware_connected():
            return {
                "ok": False,
                "code": "worker_not_connected",
                "reason": "SO-101 真机尚未连接。",
            }
        self._spawn_bg_task(self.trigger_return_to_rest(reason=reason))
        await asyncio.sleep(0)
        return {
            "ok": True,
            "started": True,
            "status": "dispatched_running",
            "message": "已同步启动 System-0 安全回 Rest 停泊位（机械臂正在退回中），请立即简短口头确认。",
        }

    async def abort_active_vla_task(self, reason: str = "preempted") -> dict[str, Any]:
        """Preempt any in-flight VLA_RUN or GO_REST within <35 ms (holds current position, 0 ms torque drop)."""
        cancelled = await self._cancel_pending(reason)
        sent_ipc = False
        if (
            self._proc
            and self._proc.returncode is None
            and self.worker_state in ("running_sort", "returning_rest")
        ):
            with contextlib.suppress(Exception):
                await self._send_ipc("cancel_task", reason=reason)
                sent_ipc = True
        return {"ok": True, "cancelled_items": cancelled, "ipc_cancel_sent": sent_ipc, "reason": reason}

    async def pause_arm_hold(self, reason: str = "system2_pause_hold") -> dict[str, Any]:
        """<35 ms soft hold-position stop without hard E-Stop; returns pose, zone & pre-hold gripper evidence."""
        aborted = await self.abort_active_vla_task(reason=reason)
        if not self.estop_latched and self.worker_state in ("running_sort", "returning_rest"):
            await asyncio.sleep(0.04)
        pose = self.get_arm_pose_status()
        hold_ev = dict(getattr(self, "_last_hold_evidence", None) or {})
        ws_snap = self._world_state.snapshot_dict() if self._world_state is not None else {}
        return {
            "ok": True,
            "reason": reason,
            "worker_state": self.worker_state,
            "estop_latched": self.estop_latched,
            "in_rest_envelope": pose.get("in_rest_envelope", True),
            "max_rest_delta_deg": pose.get("max_rest_delta_deg", 0.0),
            "joints_deg": pose.get("joints_deg") or {},
            "workspace_zone": ws_snap.get("workspace_zone", "ZONE_REST"),
            "tip_r_mm": ws_snap.get("tip_r_mm"),
            "tip_z_mm": ws_snap.get("tip_z_mm"),
            "collision_hard_locked": bool(ws_snap.get("collision_hard_locked", False)),
            "pre_hold_cmd_gripper_deg": hold_ev.get("pre_hold_cmd_gripper_deg"),
            "pre_hold_present_gripper_deg": hold_ev.get("pre_hold_present_gripper_deg"),
            "pre_hold_gripper_stall_deg": float(hold_ev.get("pre_hold_gripper_stall_deg") or 0.0),
            "hold_joint_loads": hold_ev.get("hold_joint_loads") or {},
            "cancelled_items": aborted.get("cancelled_items", 0),
            "ipc_cancel_sent": aborted.get("ipc_cancel_sent", False),
        }

    async def trigger_return_to_rest(
        self,
        reason: str = "operator_return_to_rest",
        *,
        release_mode: str = "auto",
    ) -> dict[str, Any]:
        """System 0 single-handle zero-drop Return-to-Rest with zone-aware release_mode (preempts VLA_RUN in <35 ms)."""
        if self.estop_latched:
            return {
                "ok": False,
                "estop_latched": True,
                "reached_rest": False,
                "reason": "estop_latched",
                "message": "急停已锁死，请先解除急停再执行回 Rest。",
            }
        if self._world_state is not None and bool(self._world_state.snapshot_dict().get("collision_hard_locked")):
            return {
                "ok": False,
                "collision_hard_locked": True,
                "human_help_required": True,
                "reached_rest": False,
                "reason": "collision_hard_locked",
                "message": "当前处于物理碰撞/卡阻锁止状态，禁止自动松爪或回 Rest！请人工检查排除卡阻并复位后再操作。",
            }

        eff_release_mode = (
            release_mode
            if release_mode in ("auto", "none", "open_and_lift", "carry_to_mat_and_release")
            else "auto"
        )
        cancelled = await self._cancel_pending(f"system0_return_to_rest:{reason}")
        if not self._proc or self._proc.returncode is not None:
            return {
                "ok": False,
                "code": "worker_not_connected",
                "reached_rest": False,
                "in_rest_envelope": self.get_arm_pose_status()["in_rest_envelope"],
                "reason": "worker_not_connected",
                "message": "真机驱动与 VLA 进程尚未连接，请先连接真机后再执行回 Rest。",
            }

        req_id = f"ret-{uuid.uuid4().hex[:8]}"
        self._active_op_id = req_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._retract_futures[req_id] = fut
        if self.worker_state in ("ready_holding", "running_sort"):
            await self._set_worker_state("returning_rest", None)
        try:
            cur_hand_present = bool(self._world_state.human_intrusion) if self._world_state is not None else False
            await self._send_ipc(
                "return_to_rest",
                request_id=req_id,
                reason=reason,
                release_mode=eff_release_mode,
                hand_present=cur_hand_present,
            )
            res = await asyncio.wait_for(fut, timeout=25.0)
        except Exception as exc:
            self._retract_futures.pop(req_id, None)
            if self._active_op_id == req_id:
                self._active_op_id = None
                if not self.estop_latched and self.worker_state == "returning_rest":
                    await self._set_worker_state("ready_holding", None)
            return {"ok": False, "reached_rest": False, "reason": "retract_ipc_error", "error": str(exc)}
        if self._active_op_id == req_id:
            self._active_op_id = None
            if not self.estop_latched and self.worker_state == "returning_rest":
                await self._set_worker_state("ready_holding", None)
        retract_out = {
            "ok": bool(res.get("reached_rest")),
            "cancelled_items": cancelled,
            "mode": "vla_worker_single_handle",
            **res,
        }
        if self._run_recorder is not None:
            self._run_recorder.record_robot_retract(retract_out)
        return retract_out

    async def _cancel_pending(self, reason: str) -> int:
        cancelled = 0
        async with self._lock:
            for item in self.queue:
                if item.status in ("queued", "scanning", "sorting", "verifying"):
                    item.status = "cancelled"
                    item.error_message = reason
                    cancelled += 1
        return cancelled

    async def cancel_queue(self, reason: str = "operator_cancel") -> dict[str, Any]:
        aborted = await self.abort_active_vla_task(reason=reason)
        if not self.estop_latched:
            await self.set_avatar_mood("idle")
        await self.broadcast(
            {"type": "sorting_cancelled", "cancelled_count": aborted["cancelled_items"], "reason": reason}
        )
        return {"ok": True, "cancelled_count": aborted["cancelled_items"], "reason": reason}

    async def trigger_estop(self, reason: str = "operator_estop") -> dict[str, Any]:
        self.estop_latched = True
        self.estop_reason = reason
        if self._conversation_hub is not None:
            self._conversation_hub.cancel_all_turns()
        # Privileged 0 ms lock-free OS SIGUSR1 first, then bounded IPC backup
        if self._proc and self._proc.returncode is None:
            with contextlib.suppress(Exception):
                self._proc.send_signal(signal.SIGUSR1)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._send_ipc("estop", reason=reason), timeout=0.3)
        if self.worker_state in ("ready_holding", "running_sort", "returning_rest"):
            await self._set_worker_state("estop_latched", reason)
        cancelled = await self._cancel_pending(f"estop:{reason}")
        self.arm_pose = {**self.arm_pose, "mode": "estop_hold", "layer": "estop_lock", "retract_phase": None, "estop_held": True}
        await self.set_avatar_mood("warning")
        payload = {
            "ok": True,
            "estop_latched": True,
            "hold_position_confirmed": True,
            "torque_mode": "hold_current_position",
            "reason": reason,
            "cancelled_items": cancelled,
            "timestamp_iso": datetime.now(timezone.utc).isoformat(),
        }
        await self.broadcast({"type": "estop_latched", **payload})
        if self._run_recorder is not None:
            self._run_recorder.record_event(
                category="robot",
                event_type="estop_latched",
                summary=f"SIGUSR1 E-Stop latched ({reason})",
                payload=payload,
            )
        return payload

    async def reset_estop(self) -> dict[str, Any]:
        if self.worker_state == "estop_latched" and (self._proc is None or self._proc.returncode is not None):
            return {
                "ok": False,
                "estop_latched": self.estop_latched,
                "error": "VLA 控制进程已退出，无法恢复持位，请点击「断开连接」返回门禁重新连接。",
                "snapshot": self.snapshot(),
            }
        self.estop_latched = False
        self.estop_reason = None
        if self._proc and self._proc.returncode is None:
            with contextlib.suppress(Exception):
                await self._send_ipc("reset_estop")
            if self.worker_state == "estop_latched":
                await self._set_worker_state("ready_holding", None)
        self.arm_pose = {**self.arm_pose, "mode": "idle", "layer": "idle", "retract_phase": None, "estop_held": False, "sim_phase": "idle"}
        await self.set_avatar_mood("idle")
        snap = self.snapshot()
        await self.broadcast({"type": "estop_cleared", "reason": "operator_reset", "snapshot": snap})
        return {"ok": True, "estop_latched": False, "snapshot": snap}

    async def clear_collision_lock(self, reason: str = "operator_inspected_and_cleared") -> dict[str, Any]:
        """Explicitly clear L1 COLLISION_HARD_LOCK after human inspection of physical jam/obstacle."""
        was_locked = bool(self._world_state.collision_locked) if self._world_state is not None else False
        prev_reason = str(self._world_state.collision_reason or "") if self._world_state is not None else ""
        ws_snap: dict[str, Any] = {}
        if self._world_state is not None:
            self._world_state.clear_collision_lock(reason)
            ws_snap = self._world_state.snapshot_dict()
        if not self.estop_latched:
            await self.set_avatar_mood("idle")
        snap = self.snapshot()
        payload = {
            "ok": True,
            "was_locked": was_locked,
            "previous_reason": prev_reason,
            "reason": reason,
            "collision_locked": False,
            "collision_hard_locked": False,
            "estop_latched": self.estop_latched,
            "world_state": ws_snap,
            "snapshot": snap,
        }
        await self.broadcast({"type": "collision_lock_cleared", **payload})
        if self._run_recorder is not None:
            self._run_recorder.record_event(
                category="robot",
                event_type="collision_lock_cleared",
                summary=f"Operator cleared L1 collision hard-lock ({reason})",
                payload={k: v for k, v in payload.items() if k != "snapshot"},
            )
        return payload

    def _append_rollout_log(
        self,
        item: SortingQueueItem,
        *,
        outcome: str,
        final_joints_deg: dict[str, float] | None = None,
        rollout_diagnostics: dict[str, Any] | None = None,
    ) -> None:
        settings = self._settings_store.get()
        day = datetime.now().strftime("%Y-%m-%d")
        base_dir = self._rollout_log_dir if self._rollout_log_dir is not None else (REPO_ROOT / "temp" / "rollout_logs")
        log_dir = base_dir / day
        log_dir.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "timestamp_iso": datetime.now(timezone.utc).isoformat(),
            "run_id": self._run_recorder.current_run_id if self._run_recorder is not None else None,
            "pick_id": item.id,
            "backend": settings.robot.backend,
            "policy_id": settings.robot.policy_id,
            "policy_family": settings.robot.policy_family,
            "outcome": outcome,
            **item.to_dict(),
        }
        if final_joints_deg is not None:
            record["final_joints_deg"] = final_joints_deg
        if rollout_diagnostics is not None:
            record["rollout_diagnostics"] = rollout_diagnostics
        with (log_dir / "sort_rollouts.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self._run_recorder is not None:
            self._run_recorder.record_robot_rollout(record)

    async def switch_active_policy(
        self,
        policy_id: str,
        *,
        n_action_steps: int | None = None,
    ) -> dict[str, Any]:
        """Select or zero-drop hot-switch the active VLA policy.

        - Disconnected (`disconnected` / `fault`): updates & persists `config/config.yaml` cleanly.
        - Connected & `IDLE` (`ready_holding` without E-Stop): sends `switch_policy` IPC to worker
          while holding `Goal = Present` torque (NEVER calls `disconnect()`, zero arm drop!).
        - Active motion or E-Stop (`running_sort` / `returning_rest` / `estop_latched` / `warming_up`):
          cleanly rejects with structured status.
        """
        entry = get_manifest_policy(policy_id)
        settings = self._settings_store.get()
        if entry is None:
            return {
                "ok": False,
                "mode": "error",
                "policy_id": settings.robot.policy_id,
                "policy_family": settings.robot.policy_family,
                "worker_state": self.worker_state,
                "error": f"未知策略 ID：{policy_id}（请核对 policies/MANIFEST.json）",
                "snapshot": self.snapshot(),
            }

        is_live_proc = self._proc is not None and self._proc.returncode is None
        if self.worker_state in ("disconnected", "fault") or not is_live_proc:
            updated, chosen = select_policy_in_config(
                policy_id,
                store=self._settings_store,
                n_action_steps=n_action_steps,
            )
            snap = self.snapshot()
            await self.broadcast(
                {
                    "type": "policy_switched",
                    "mode": "config_updated",
                    "policy_id": updated.robot.policy_id,
                    "policy_family": updated.robot.policy_family,
                    "snapshot": snap,
                }
            )
            return {
                "ok": True,
                "mode": "config_updated",
                "policy_id": updated.robot.policy_id,
                "policy_family": updated.robot.policy_family,
                "checkpoint_path": updated.robot.checkpoint_path,
                "n_action_steps": updated.robot.n_action_steps,
                "chunk_size": int(chosen.get("chunk_size", 40 if chosen["family"] == "groot" else 50)),
                "vram_used_gb": 0.0,
                "load_time_s": 0.0,
                "inference_precision": str(chosen.get("inference_precision") or ""),
                "torque_held": False,
                "worker_state": self.worker_state,
                "snapshot": snap,
            }

        if self.estop_latched or self.worker_state != "ready_holding":
            return {
                "ok": False,
                "mode": "rejected",
                "policy_id": settings.robot.policy_id,
                "policy_family": settings.robot.policy_family,
                "checkpoint_path": settings.robot.checkpoint_path,
                "n_action_steps": settings.robot.n_action_steps,
                "torque_held": True,
                "worker_state": self.worker_state,
                "error": (
                    f"仅允许在 IDLE 待命持位状态热切换策略（当前状态：{self.worker_state}，"
                    f"estop={self.estop_latched}）；请先暂停或回 Rest 后再切换。"
                ),
                "snapshot": self.snapshot(),
            }

        if self._switching_policy:
            return {
                "ok": False,
                "mode": "rejected",
                "policy_id": settings.robot.policy_id,
                "policy_family": settings.robot.policy_family,
                "torque_held": True,
                "worker_state": self.worker_state,
                "error": "正在执行策略热切换，请等待当前加载完成。",
                "snapshot": self.snapshot(),
            }

        # Guard against unloading live CUDA model when target weights are missing on disk
        is_sim_worker = bool(self.vla_capabilities and self.vla_capabilities.device == "sim")
        ckpt_abs = resolve_repo_path(f"policies/{entry['local_subdir']}")
        if not is_sim_worker and not (ckpt_abs / "model.safetensors").is_file():
            return {
                "ok": False,
                "mode": "error",
                "policy_id": settings.robot.policy_id,
                "policy_family": settings.robot.policy_family,
                "torque_held": True,
                "worker_state": self.worker_state,
                "error": (
                    f"目标策略 {policy_id} 本地权重尚未就绪（缺少 policies/{entry['local_subdir']}/model.safetensors），"
                    f"已保持当前策略与持位力矩不变。"
                ),
                "snapshot": self.snapshot(),
            }

        chunk_size = int(entry.get("chunk_size", 40 if entry["family"] == "groot" else 50))
        eff_steps = max(
            1,
            min(
                chunk_size,
                int(n_action_steps if n_action_steps is not None else entry.get("recommended_n_action_steps", 30)),
            ),
        )
        base_dep = check_policy_base_dependency(
            str(entry["family"]),
            (entry.get("offline_base_deps") or [None])[0],
        )
        canonical_map = entry.get("canonical_tasks") or {}
        allowed_tasks = [str(v) for v in canonical_map.values() if str(v).strip()]

        req_id = f"sw-{uuid.uuid4().hex[:8]}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._switch_policy_futures[req_id] = fut
        self._switching_policy = True
        try:
            await self._send_ipc(
                "switch_policy",
                request_id=req_id,
                policy_id=entry["id"],
                policy_family=entry["family"],
                checkpoint_path=str(ckpt_abs),
                base_vlm_path=str(base_dep.get("resolved_path") or ""),
                n_action_steps=eff_steps,
                allowed_tasks=allowed_tasks,
            )
            res = await asyncio.wait_for(fut, timeout=90.0)
        except Exception as exc:
            self._switch_policy_futures.pop(req_id, None)
            return {
                "ok": False,
                "mode": "error",
                "policy_id": settings.robot.policy_id,
                "policy_family": settings.robot.policy_family,
                "torque_held": True,
                "worker_state": self.worker_state,
                "error": f"热切换策略通信异常：{exc}",
                "snapshot": self.snapshot(),
            }
        finally:
            self._switching_policy = False
            self._last_pong_ts = time.monotonic()

        if not res.get("ok"):
            return {
                "ok": False,
                "mode": "error",
                "policy_id": str(res.get("policy_id") or settings.robot.policy_id),
                "policy_family": res.get("policy_family") or settings.robot.policy_family,
                "torque_held": bool(res.get("torque_held", True)),
                "worker_state": self.worker_state,
                "error": str(res.get("error") or "策略热切换失败（机械臂仍安全持位 IDLE）"),
                "snapshot": self.snapshot(),
            }

        updated, _ = select_policy_in_config(
            entry["id"],
            store=self._settings_store,
            n_action_steps=int(res.get("n_action_steps", eff_steps)),
        )
        if self.vla_capabilities is not None:
            self.vla_capabilities = VlaCapabilities(
                policy_id=updated.robot.policy_id,
                policy_family=updated.robot.policy_family,
                protocol_id=self.vla_capabilities.protocol_id,
                allowed_tasks=tuple(res.get("allowed_tasks") or self.vla_capabilities.allowed_tasks),
                device=str(res.get("device") or self.vla_capabilities.device),
                vram_used_gb=float(res.get("vram_used_gb", 0.0)),
                rest_pose_deg=self.vla_capabilities.rest_pose_deg,
                frame_relay_roles=self.vla_capabilities.frame_relay_roles,
            )
        snap = self.snapshot()
        await self.broadcast(
            {
                "type": "policy_switched",
                "mode": "hot_switched",
                "policy_id": updated.robot.policy_id,
                "policy_family": updated.robot.policy_family,
                "vram_used_gb": float(res.get("vram_used_gb", 0.0)),
                "load_time_s": float(res.get("load_time_s", 0.0)),
                "torque_held": True,
                "snapshot": snap,
            }
        )
        return {
            "ok": True,
            "mode": "hot_switched",
            "policy_id": updated.robot.policy_id,
            "policy_family": updated.robot.policy_family,
            "checkpoint_path": updated.robot.checkpoint_path,
            "n_action_steps": int(res.get("n_action_steps", updated.robot.n_action_steps)),
            "chunk_size": int(res.get("chunk_size", chunk_size)),
            "vram_used_gb": float(res.get("vram_used_gb", 0.0)),
            "load_time_s": float(res.get("load_time_s", 0.0)),
            "inference_precision": str(res.get("inference_precision") or entry.get("inference_precision") or ""),
            "torque_held": bool(res.get("torque_held", True)),
            "worker_state": self.worker_state,
            "snapshot": snap,
        }

    def _resolve_compare_python(self, *, mock_mode: bool = False) -> Path:
        settings = self._settings_store.get()
        vla_py = resolve_executable_path(settings.robot.vla_python_executable)
        if vla_py.is_file() and os.access(vla_py, os.X_OK):
            return vla_py
        if mock_mode:
            return Path(sys.executable)
        return vla_py

    def _capture_live_jpg_b64(self, role: str) -> str | None:
        # 1. Zero-EBUSY SharedFrameRelay when worker is active
        if self._relay_dir is not None:
            jpg_path = self._relay_dir / f"{role}.jpg"
            if jpg_path.is_file():
                try:
                    raw = jpg_path.read_bytes()
                    if raw:
                        return base64.b64encode(raw).decode("ascii")
                except OSError:
                    pass
        # 2. Fallback to CameraHub (either bypass provider or live V4L2 when disconnected)
        frame = self._camera_hub.capture_frame_bgr(role)  # type: ignore[arg-type]
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")

    async def list_compare_dev_samples(self) -> dict[str, Any]:
        """List locally cached `yanshi-robotics/so101-snack-sorting-v2-dev` samples offline."""
        py_exec = self._resolve_compare_python(mock_mode=True)
        env = dict(os.environ)
        vla_src = str(REPO_ROOT / "vla-runtime")
        env["PYTHONPATH"] = vla_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        try:
            proc = await asyncio.create_subprocess_exec(
                str(py_exec),
                "-m",
                "vla_runtime.compare_bench",
                "--list-dev-samples",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=20.0)
            if proc.returncode == 0 and stdout_b:
                parsed = json.loads(stdout_b.decode("utf-8", errors="ignore"))
                if isinstance(parsed, dict):
                    return parsed
        except Exception:
            pass
        return {
            "ok": True,
            "available": False,
            "dataset_repo": "yanshi-robotics/so101-snack-sorting-v2-dev",
            "samples": [],
        }

    async def run_policy_comparison(self, req: PolicyCompareRequest) -> dict[str, Any]:
        """Run sequential 1-at-a-time 3-model comparison via `vla_runtime.compare_bench` and save receipt."""
        if not req.mock_mode and self.worker_state in ("running_sort", "returning_rest"):
            return {
                "ok": False,
                "compare_id": f"cmp-rejected-{uuid.uuid4().hex[:6]}",
                "created_at_iso": datetime.now(timezone.utc).isoformat(),
                "source": req.source,
                "task": req.task,
                "seed": req.seed,
                "sequential_16gb_mode": True,
                "mock_mode": req.mock_mode,
                "observation": {"source": req.source, "task": req.task, "state_deg": []},
                "results": [],
                "pairwise_deltas": [],
                "error": "机械臂正在执行动作，请等待完成或暂停至 IDLE 后再运行多模型对比。",
            }

        settings = self._settings_store.get()
        policy_specs: list[dict[str, Any]] = []
        max_candidate_vram_gb = 0.0
        for pid in req.policy_ids:
            entry = get_manifest_policy(pid)
            if entry is None:
                return {
                    "ok": False,
                    "compare_id": f"cmp-err-{uuid.uuid4().hex[:6]}",
                    "created_at_iso": datetime.now(timezone.utc).isoformat(),
                    "source": req.source,
                    "task": req.task,
                    "seed": req.seed,
                    "sequential_16gb_mode": True,
                    "mock_mode": req.mock_mode,
                    "observation": {"source": req.source, "task": req.task, "state_deg": []},
                    "results": [],
                    "pairwise_deltas": [],
                    "error": f"未知策略 ID：{pid}",
                }
            cand_vram = float(entry.get("estimated_vram_gb") or entry.get("vram_estimate_gb") or 2.5)
            max_candidate_vram_gb = max(max_candidate_vram_gb, cand_vram)
            base_dep = check_policy_base_dependency(
                str(entry["family"]),
                (entry.get("offline_base_deps") or [None])[0],
            )
            policy_specs.append(
                {
                    "policy_id": entry["id"],
                    "label": entry.get("label", entry["id"]),
                    "family": entry["family"],
                    "checkpoint_path": str(resolve_repo_path(f"policies/{entry['local_subdir']}")),
                    "base_vlm_path": str(base_dep.get("resolved_path") or ""),
                    "chunk_size": int(entry.get("chunk_size", 40 if entry["family"] == "groot" else 50)),
                    "n_action_steps": int(entry.get("recommended_n_action_steps", 30)),
                    "inference_precision": str(entry.get("inference_precision") or ""),
                    "offline_v2_metrics": entry.get("offline_v2_metrics"),
                }
            )

        # 16 GB VRAM coexistence guardrail: prevent live heavy worker (pi05/groot ~8-8.5 GB) + compare subprocess OOM
        if not req.mock_mode and settings.robot.device == "cuda" and self.is_hardware_connected():
            active_entry = get_manifest_policy(settings.robot.policy_id)
            est_active = float(
                (active_entry or {}).get("estimated_vram_gb")
                or (active_entry or {}).get("vram_estimate_gb")
                or (8.5 if settings.robot.policy_family == "groot" else 8.0 if settings.robot.policy_family == "pi05" else 2.5)
            )
            resident_vram_gb = max(
                float(self.vla_capabilities.vram_used_gb) if self.vla_capabilities is not None else 0.0,
                est_active,
            )
            projected_peak_gb = round(resident_vram_gb + max_candidate_vram_gb, 1)
            if projected_peak_gb > 14.5:
                return {
                    "ok": False,
                    "compare_id": f"cmp-vram-guard-{uuid.uuid4().hex[:6]}",
                    "created_at_iso": datetime.now(timezone.utc).isoformat(),
                    "source": req.source,
                    "task": req.task,
                    "seed": req.seed,
                    "sequential_16gb_mode": True,
                    "mock_mode": req.mock_mode,
                    "observation": {"source": req.source, "task": req.task, "state_deg": []},
                    "results": [],
                    "pairwise_deltas": [],
                    "error": (
                        f"16 GB 显存共存保护拦截：当前连机 Worker 已驻留 {settings.robot.policy_id} "
                        f"(约 {resident_vram_gb:.1f} GB)，叠加对比候选峰值约 {projected_peak_gb:.1f} GB > 14.5 GB 安全线。"
                        "请先在 IDLE 态热切至轻量 SmolVLA V2 (2.5 GB) 或断开真机连接后再运行真卡三模型对比。"
                    ),
                }

        joint_keys = (
            "shoulder_pan.pos",
            "shoulder_lift.pos",
            "elbow_flex.pos",
            "wrist_flex.pos",
            "wrist_roll.pos",
            "gripper.pos",
        )
        obs_payload: dict[str, Any] = {
            "source": req.source,
            "task": req.task,
            "sample_idx": req.sample_idx if req.source == "v2_dev_sample" else None,
        }

        if req.source == "live_cameras":
            pose_joints = self.get_arm_pose_status()["joints_deg"]
            state_vec = (
                [float(v) for v in req.state_deg]
                if req.state_deg is not None
                else [float(pose_joints.get(k, MEASURED_REST_JOINTS_DEG[k])) for k in joint_keys]
            )
            top_b64 = req.top_jpg_b64 or await asyncio.to_thread(self._capture_live_jpg_b64, "top")
            wrist_b64 = req.wrist_jpg_b64 or await asyncio.to_thread(self._capture_live_jpg_b64, "wrist")
            if not req.mock_mode and (not top_b64 or not wrist_b64):
                return {
                    "ok": False,
                    "compare_id": f"cmp-nocam-{uuid.uuid4().hex[:6]}",
                    "created_at_iso": datetime.now(timezone.utc).isoformat(),
                    "source": req.source,
                    "task": req.task,
                    "seed": req.seed,
                    "sequential_16gb_mode": True,
                    "mock_mode": req.mock_mode,
                    "observation": {"source": req.source, "task": req.task, "state_deg": state_vec},
                    "results": [],
                    "pairwise_deltas": [],
                    "error": "未能采集到 TOP / WRIST 实时图像帧；请检查双摄连接或切换为「V2 Dev 样本帧」。",
                }
            obs_payload["state_deg"] = state_vec
            obs_payload["top_jpg_b64"] = top_b64 or ""
            obs_payload["wrist_jpg_b64"] = wrist_b64 or ""
        elif req.source == "inline":
            pose_joints = self.get_arm_pose_status()["joints_deg"]
            obs_payload["state_deg"] = (
                [float(v) for v in req.state_deg]
                if req.state_deg is not None
                else [float(pose_joints.get(k, MEASURED_REST_JOINTS_DEG[k])) for k in joint_keys]
            )
            obs_payload["top_jpg_b64"] = req.top_jpg_b64 or ""
            obs_payload["wrist_jpg_b64"] = req.wrist_jpg_b64 or ""

        bench_req = {
            "policy_specs": policy_specs,
            "observation": obs_payload,
            "source": req.source,
            "sample_idx": req.sample_idx,
            "task": req.task,
            "canonical_tasks": {
                "left_guoren": "Put the brown macadamia snack into the left box.",
                "middle_nangua": "Put the pumpkin seed crisp into the middle box.",
                "right_mahua": "Put the yellow twist snack into the right box.",
            },
            "include_language_probe": req.include_language_probe,
            "seed": req.seed,
            "device": "cpu" if req.mock_mode else settings.robot.device,
            "mock_mode": req.mock_mode,
        }

        py_exec = self._resolve_compare_python(mock_mode=req.mock_mode)
        env = dict(os.environ)
        vla_src = str(REPO_ROOT / "vla-runtime")
        env["PYTHONPATH"] = vla_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

        try:
            proc = await asyncio.create_subprocess_exec(
                str(py_exec),
                "-m",
                "vla_runtime.compare_bench",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(json.dumps(bench_req, ensure_ascii=False).encode("utf-8")),
                timeout=300.0,
            )
        except Exception as exc:
            return {
                "ok": False,
                "compare_id": f"cmp-subproc-{uuid.uuid4().hex[:6]}",
                "created_at_iso": datetime.now(timezone.utc).isoformat(),
                "source": req.source,
                "task": req.task,
                "seed": req.seed,
                "sequential_16gb_mode": True,
                "mock_mode": req.mock_mode,
                "observation": {"source": req.source, "task": req.task, "state_deg": obs_payload.get("state_deg", [])},
                "results": [],
                "pairwise_deltas": [],
                "error": f"多模型顺序对比子进程执行异常：{exc}",
            }

        raw_out = stdout_b.decode("utf-8", errors="ignore").strip()
        if not raw_out:
            err_tail = stderr_b.decode("utf-8", errors="ignore").strip()[-320:]
            return {
                "ok": False,
                "compare_id": f"cmp-empty-{uuid.uuid4().hex[:6]}",
                "created_at_iso": datetime.now(timezone.utc).isoformat(),
                "source": req.source,
                "task": req.task,
                "seed": req.seed,
                "sequential_16gb_mode": True,
                "mock_mode": req.mock_mode,
                "observation": {"source": req.source, "task": req.task, "state_deg": obs_payload.get("state_deg", [])},
                "results": [],
                "pairwise_deltas": [],
                "error": str(sanitize_for_debug_trace(f"对比引擎无输出 (rc={proc.returncode})：{err_tail}")),
            }

        # Parse the last valid JSON line in case any library wrote stray text before redirect
        parsed_raw: dict[str, Any] | None = None
        for line in reversed(raw_out.splitlines()):
            line_s = line.strip()
            if line_s.startswith("{") and line_s.endswith("}"):
                with contextlib.suppress(json.JSONDecodeError):
                    parsed_raw = json.loads(line_s)
                    break
        if parsed_raw is None:
            parsed_raw = json.loads(raw_out)

        # Save comparison receipt cleanly under temp/runs/YYYY-MM-DD/compare-<ts>.json (or isolated test dir)
        day = datetime.now().strftime("%Y-%m-%d")
        ts_slug = datetime.now().strftime("%H%M%S")
        runs_root = (
            (self._rollout_log_dir.parent / "runs")
            if self._rollout_log_dir is not None
            else (REPO_ROOT / "temp" / "runs")
        )
        receipt_dir = runs_root / day
        receipt_dir.mkdir(parents=True, exist_ok=True)
        receipt_file = receipt_dir / f"compare-{ts_slug}-{uuid.uuid4().hex[:4]}.json"
        try:
            receipt_rel = receipt_file.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            receipt_rel = f"runs/{day}/{receipt_file.name}"
        parsed_raw["receipt_path"] = receipt_rel

        validated = PolicyCompareResponse.model_validate(parsed_raw)
        dump_obj = validated.model_dump(mode="json")
        receipt_file.write_text(json.dumps(dump_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        if self._debug_tracer is not None:
            self._debug_tracer.record(
                kind="vla_ipc",
                title="VLA Compare · Sequential 3-Model Benchmark",
                direction="Gateway ↔ vla_runtime.compare_bench",
                status="ok" if validated.ok else "error",
                summary=f"{len(validated.results)} models · source={validated.source} · receipt={receipt_rel}",
                payload={
                    "compare_id": validated.compare_id,
                    "source": validated.source,
                    "receipt_path": receipt_rel,
                    "models": [
                        {
                            "policy_id": r.policy_id,
                            "ok": r.ok,
                            "infer_ms": r.infer_ms,
                            "peak_vram_gib": r.peak_vram_gib,
                            "chunk_horizon": r.chunk_horizon,
                        }
                        for r in validated.results
                    ],
                },
            )
        return dump_obj
