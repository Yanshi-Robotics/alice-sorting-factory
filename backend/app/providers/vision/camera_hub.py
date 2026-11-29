"""CameraHub: V4L2 discovery (by-path aware), native 4:3 MJPEG, zero-EBUSY bypass relay with double-rotation guard."""
from __future__ import annotations

import asyncio
import contextlib
import fcntl
import glob
import os
import struct
import threading
import time
from collections.abc import Callable
from typing import Any, Literal

import cv2
import numpy as np

from app.infra.settings import AppRuntimeSettings, SettingsStore

CameraRole = Literal["user", "main", "top", "wrist"]
VALID_ROLES: tuple[CameraRole, ...] = ("user", "main", "top", "wrist")
TABLETOP_ROLES: tuple[CameraRole, ...] = ("main", "top", "wrist")

PREFERRED_4_3_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (1280, 960),
    (800, 600),
    (640, 480),
)

VIDIOC_QUERYCAP = 0x80685600
VIDIOC_G_FMT = 0xC0D05604
VIDIOC_ENUM_FRAMESIZES = 0xC02C564A
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_VIDEO_CAPTURE_MPLANE = 0x00001000
V4L2_CAP_DEVICE_CAPS = 0x80000000
V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
V4L2_FRMSIZE_TYPE_DISCRETE = 1
V4L2_PIX_FMT_MJPEG = 0x47504A4D


def compute_aspect(width: int | None, height: int | None) -> float | None:
    if width and height and width > 0 and height > 0:
        return round(float(width) / float(height), 4)
    return None


def canonical_device_node(path: str | None) -> str | None:
    if not path or path == "browser":
        return path
    try:
        return os.path.realpath(path)
    except OSError:
        return path


def _query_v4l2_capture_capable(dev_path: str) -> bool:
    try:
        fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        buf = bytearray(104)
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf)
        capabilities, device_caps = struct.unpack_from("<II", buf, 84)
        eff = device_caps if (capabilities & V4L2_CAP_DEVICE_CAPS) else capabilities
        return bool(eff & (V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_VIDEO_CAPTURE_MPLANE))
    except OSError:
        return False
    finally:
        os.close(fd)


def _probe_v4l2_resolution(dev_path: str) -> tuple[int | None, int | None]:
    try:
        fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None, None
    try:
        supported_mjpeg: set[tuple[int, int]] = set()
        idx = 0
        while idx < 64:
            ebuf = bytearray(44)
            struct.pack_into("<II", ebuf, 0, idx, V4L2_PIX_FMT_MJPEG)
            try:
                fcntl.ioctl(fd, VIDIOC_ENUM_FRAMESIZES, ebuf)
            except OSError:
                break
            if struct.unpack_from("<I", ebuf, 8)[0] == V4L2_FRMSIZE_TYPE_DISCRETE:
                sw, sh = struct.unpack_from("<II", ebuf, 12)
                if sw > 0 and sh > 0:
                    supported_mjpeg.add((sw, sh))
            idx += 1
        for candidate in PREFERRED_4_3_RESOLUTIONS:
            if candidate in supported_mjpeg:
                return candidate
        fbuf = bytearray(208)
        struct.pack_into("<I", fbuf, 0, V4L2_BUF_TYPE_VIDEO_CAPTURE)
        try:
            fcntl.ioctl(fd, VIDIOC_G_FMT, fbuf)
            w, h = struct.unpack_from("<II", fbuf, 8)
            if w > 0 and h > 0:
                return int(w), int(h)
        except OSError:
            pass
        return None, None
    finally:
        os.close(fd)


def negotiate_v4l2_4_3_mjpeg(cap: Any) -> tuple[int | None, int | None, str]:
    mjpg_fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_FOURCC, mjpg_fourcc)
    chosen_w: int | None = None
    chosen_h: int | None = None
    for req_w, req_h in PREFERRED_4_3_RESOLUTIONS:
        cap.set(cv2.CAP_PROP_FOURCC, mjpg_fourcc)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(req_w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(req_h))
        act_w = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)))
        act_h = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)))
        if act_w == req_w and act_h == req_h:
            chosen_w, chosen_h = act_w, act_h
            break
    if chosen_w is None or chosen_h is None:
        act_w = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)))
        act_h = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)))
        if act_w > 0 and act_h > 0:
            chosen_w, chosen_h = act_w, act_h
    raw_fourcc = int(round(float(cap.get(cv2.CAP_PROP_FOURCC) or 0)))
    fourcc_str = "".join(chr((raw_fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
    return chosen_w, chosen_h, fourcc_str


def probe_v4l2_devices(
    *,
    include_metadata_nodes: bool = False,
    skip_devices: set[str] | None = None,
) -> list[dict[str, Any]]:
    by_path_reverse: dict[str, str] = {}
    for link in sorted(glob.glob("/dev/v4l/by-path/*-video-index0")):
        if "usbv2" in link:
            continue
        real = canonical_device_node(link)
        if real:
            by_path_reverse[real] = link

    devices: list[dict[str, Any]] = []
    for dev_path in sorted(glob.glob("/dev/video*")):
        if skip_devices and dev_path in skip_devices:
            continue
        name = os.path.basename(dev_path)
        sys_name_path = f"/sys/class/video4linux/{name}/name"
        label = name
        if os.path.isfile(sys_name_path):
            try:
                label = open(sys_name_path, encoding="utf-8", errors="ignore").read().strip() or name
            except OSError:
                pass
        readable = os.access(dev_path, os.R_OK)
        can_capture = _query_v4l2_capture_capable(dev_path) if readable else False
        if not can_capture and not include_metadata_nodes:
            continue
        w, h = _probe_v4l2_resolution(dev_path) if can_capture else (None, None)
        devices.append(
            {
                "device": dev_path,
                "by_path": by_path_reverse.get(dev_path),
                "label": label,
                "readable": readable,
                "can_capture": can_capture,
                "width": w,
                "height": h,
                "aspect": compute_aspect(w, h),
            }
        )
    return devices


def rotate_frame_180(frame: np.ndarray) -> np.ndarray:
    return cv2.rotate(frame, cv2.ROTATE_180)


def encode_jpeg(frame: np.ndarray, quality: int = 82) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode camera frame")
    return buf.tobytes()


class _SharedV4L2Stream:
    def __init__(
        self,
        device: str,
        *,
        idle_ttl_s: float = 4.0,
        initial_subscribers: int = 0,
        close_on_zero_subscribers: bool = True,
        on_closed: Callable[[str, "_SharedV4L2Stream"], None] | None = None,
        on_resolution: Callable[[str, int, int], None] | None = None,
        video_capture_factory: Callable[[str, int], Any] = cv2.VideoCapture,
    ) -> None:
        self.device = device
        self.idle_ttl_s = idle_ttl_s
        self._close_on_zero_subscribers = bool(close_on_zero_subscribers)
        self._on_closed = on_closed
        self._on_resolution = on_resolution
        self._video_capture_factory = video_capture_factory
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._subscribers = max(0, int(initial_subscribers))
        self._last_used = time.monotonic()
        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._open_failed = False
        self._closed = False
        self.width: int | None = None
        self.height: int | None = None
        self.fourcc = ""
        self._thread = threading.Thread(target=self._loop, name=f"v4l2-{os.path.basename(device)}", daemon=True)
        self._thread.start()

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_stopping(self) -> bool:
        return self._stop_event.is_set()

    def try_add_subscriber(self) -> bool:
        with self._cond:
            if self._closed or self._open_failed or self._stop_event.is_set():
                return False
            self._subscribers += 1
            self._last_used = time.monotonic()
            return True

    def add_subscriber(self) -> None:
        with self._cond:
            self._subscribers += 1
            self._last_used = time.monotonic()

    def remove_subscriber(self) -> bool:
        """Decrement subscriber count; immediately triggers stop when last subscriber leaves."""
        with self._cond:
            self._subscribers = max(0, self._subscribers - 1)
            self._last_used = time.monotonic()
            if self._subscribers == 0 and self._close_on_zero_subscribers:
                self._stop_event.set()
                self._cond.notify_all()
                return True
            return False

    def wait_closed(self, timeout_s: float = 2.0) -> None:
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=timeout_s)

    def get_latest(self, timeout_s: float = 3.0) -> np.ndarray | None:
        deadline = time.monotonic() + timeout_s
        with self._cond:
            self._last_used = time.monotonic()
            while (
                self._latest_frame is None
                and not self._open_failed
                and not self._closed
                and not self._stop_event.is_set()
            ):
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._cond.wait(timeout=rem)
            return None if self._latest_frame is None else self._latest_frame.copy()

    def wait_next_frame(self, last_seq: int, timeout_s: float = 2.0) -> tuple[int, np.ndarray | None]:
        deadline = time.monotonic() + timeout_s
        with self._cond:
            self._last_used = time.monotonic()
            while (
                self._frame_seq == last_seq
                and not self._open_failed
                and not self._closed
                and not self._stop_event.is_set()
            ):
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return self._frame_seq, (self._latest_frame.copy() if self._latest_frame is not None else None)
                self._cond.wait(timeout=rem)
            if self._closed or self._open_failed or self._stop_event.is_set() or self._latest_frame is None:
                return self._frame_seq, None
            return self._frame_seq, self._latest_frame.copy()

    def stop(self, join_timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        self.wait_closed(timeout_s=join_timeout_s)

    def _record_resolution(self, w: int | None, h: int | None) -> None:
        if w and h and w > 0 and h > 0:
            changed = (self.width != w) or (self.height != h)
            self.width, self.height = int(w), int(h)
            if changed and self._on_resolution is not None:
                self._on_resolution(self.device, self.width, self.height)

    def _loop(self) -> None:
        cap = self._video_capture_factory(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            with self._cond:
                self._open_failed = True
                self._closed = True
                self._cond.notify_all()
            if self._on_closed is not None:
                self._on_closed(self.device, self)
            return
        try:
            neg_w, neg_h, fourcc = negotiate_v4l2_4_3_mjpeg(cap)
            self.fourcc = fourcc
            self._record_resolution(neg_w, neg_h)
            fails = 0
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if ok and frame is not None:
                    fails = 0
                    if hasattr(frame, "shape") and len(frame.shape) >= 2:
                        self._record_resolution(int(frame.shape[1]), int(frame.shape[0]))
                    with self._cond:
                        self._latest_frame = frame
                        self._frame_seq += 1
                        self._cond.notify_all()
                else:
                    fails += 1
                    if fails >= 10:
                        break
                    self._stop_event.wait(0.02)
                with self._cond:
                    if self._stop_event.is_set():
                        break
                    if self._subscribers == 0 and (
                        self._close_on_zero_subscribers
                        or (time.monotonic() - self._last_used) >= self.idle_ttl_s
                    ):
                        break
        finally:
            cap.release()
            with self._cond:
                self._closed = True
                self._cond.notify_all()
            if self._on_closed is not None:
                self._on_closed(self.device, self)


class CameraHub:
    """Zero-EBUSY V4L2 camera hub supporting immediate release on disconnect and double-rotation-safe VLA bypass relay."""

    def __init__(
        self,
        settings_store: SettingsStore,
        *,
        idle_ttl_s: float = 4.0,
        close_on_zero_subscribers: bool = True,
        v4l2_access_guard: Callable[[CameraRole], bool] | None = None,
        video_capture_factory: Callable[[str, int], Any] = cv2.VideoCapture,
    ) -> None:
        self._settings_store = settings_store
        self._idle_ttl_s = idle_ttl_s
        self._close_on_zero_subscribers = bool(close_on_zero_subscribers)
        self._v4l2_access_guard = v4l2_access_guard
        self._video_capture_factory = video_capture_factory
        self._bypass_providers: dict[str, tuple[Callable[[], np.ndarray | None], bool]] = {}
        self._bypass_meta: dict[str, tuple[int, int]] = {}
        self._vla_exclusive_lease: bool = False
        self._bypass_lock = threading.Lock()
        self._device_meta: dict[str, tuple[int, int]] = {}
        self._pool_lock = threading.Lock()
        self._streams: dict[str, _SharedV4L2Stream] = {}
        self._channels_lock = threading.Lock()
        self._active_channels: dict[int, Callable[[str], None]] = {}
        self._channel_seq: int = 0

    def set_v4l2_access_guard(self, guard: Callable[[CameraRole], bool] | None) -> None:
        """Attach a predicate governing whether direct V4L2 device opens are permitted (e.g. only while connected)."""
        with self._bypass_lock:
            self._v4l2_access_guard = guard

    def is_v4l2_allowed(self, role: CameraRole) -> bool:
        with self._bypass_lock:
            guard = self._v4l2_access_guard
        if guard is None:
            return True
        try:
            return bool(guard(role))
        except Exception:
            return False

    def has_bypass_provider(self, role: CameraRole) -> bool:
        return self._get_bypass_entry(role) is not None

    def active_v4l2_devices(self) -> tuple[str, ...]:
        with self._pool_lock:
            return tuple(sorted(dev for dev, s in self._streams.items() if not s.is_closed))

    def active_channel_count(self) -> int:
        with self._channels_lock:
            return len(self._active_channels)

    def register_stream_channel(self, on_force_close: Callable[[str], None]) -> int:
        """Register an active WS/MJPEG streaming channel so disconnect closes it immediately."""
        with self._channels_lock:
            self._channel_seq += 1
            token = self._channel_seq
            self._active_channels[token] = on_force_close
            return token

    def unregister_stream_channel(self, token: int) -> None:
        with self._channels_lock:
            self._active_channels.pop(token, None)

    def close_all_channels(self, reason: str = "disconnected") -> int:
        """Immediately abort all active WS/MJPEG camera channels and release every open V4L2 device handle."""
        with self._channels_lock:
            callbacks = list(self._active_channels.values())
        for cb in callbacks:
            try:
                cb(reason)
            except Exception:
                pass
        self.close_all()
        return len(callbacks)

    def has_vla_camera_lease(self) -> bool:
        with self._bypass_lock:
            return self._vla_exclusive_lease

    def acquire_vla_camera_lease(self) -> int:
        """Atomically block gateway V4L2 re-grabs on TOP/WRIST and release active streams before vla-runtime connects."""
        with self._bypass_lock:
            self._vla_exclusive_lease = True
        return self.release_vla_cameras()

    def release_vla_camera_lease(self) -> None:
        """Release the exclusive TOP/WRIST camera lease when vla-runtime disconnects or fails warmup."""
        with self._bypass_lock:
            self._vla_exclusive_lease = False

    def _is_vla_leased_without_bypass(self, role: CameraRole) -> bool:
        if role not in ("top", "wrist"):
            return False
        with self._bypass_lock:
            return self._vla_exclusive_lease and (role not in self._bypass_providers)

    def bypass_roles(self) -> tuple[str, ...]:
        with self._bypass_lock:
            return tuple(sorted(self._bypass_providers.keys()))

    def _get_bypass_entry(self, role: CameraRole) -> tuple[Callable[[], np.ndarray | None], bool] | None:
        with self._bypass_lock:
            return self._bypass_providers.get(role)

    def _remove_closed_stream(self, device: str, stream: _SharedV4L2Stream) -> None:
        with self._pool_lock:
            if self._streams.get(device) is stream:
                self._streams.pop(device, None)

    def _on_stream_resolution(self, device: str, width: int, height: int) -> None:
        with self._pool_lock:
            self._device_meta[device] = (width, height)

    def _acquire_stream(self, device: str) -> _SharedV4L2Stream:
        """Atomically reuse a live stream or wait for any stopping handle to release V4L2 before reopening."""
        key = canonical_device_node(device) or device
        while True:
            to_wait: _SharedV4L2Stream | None = None
            with self._pool_lock:
                existing = self._streams.get(key)
                if existing is not None:
                    if existing.try_add_subscriber():
                        return existing
                    to_wait = existing
                else:
                    stream = _SharedV4L2Stream(
                        key,
                        idle_ttl_s=self._idle_ttl_s,
                        initial_subscribers=1,
                        close_on_zero_subscribers=self._close_on_zero_subscribers,
                        on_closed=self._remove_closed_stream,
                        on_resolution=self._on_stream_resolution,
                        video_capture_factory=self._video_capture_factory,
                    )
                    self._streams[key] = stream
                    return stream
            if to_wait is not None:
                to_wait.wait_closed(timeout_s=2.0)
                self._remove_closed_stream(key, to_wait)

    def _release_stream_subscriber(self, stream: _SharedV4L2Stream, *, wait: bool = True) -> None:
        triggered_stop = stream.remove_subscriber()
        if triggered_stop and wait:
            stream.wait_closed(timeout_s=2.0)
            self._remove_closed_stream(stream.device, stream)

    def _get_or_open_stream(self, device: str) -> _SharedV4L2Stream:
        return self._acquire_stream(device)

    def release_device(self, device: str) -> bool:
        key = canonical_device_node(device) or device
        with self._pool_lock:
            stream = self._streams.pop(key, None) or self._streams.pop(device, None)
        if stream is not None:
            stream.stop()
            return True
        return False

    def release_role(self, role: CameraRole) -> bool:
        settings = self._settings_store.get()
        mapped = getattr(settings.cameras, role, None)
        if mapped and mapped != "browser":
            return self.release_device(mapped)
        return False

    def release_vla_cameras(self) -> int:
        count = 0
        for role in ("top", "wrist"):
            if self.release_role(role):  # type: ignore[arg-type]
                count += 1
        return count

    def close_all(self) -> None:
        with self._pool_lock:
            streams = list(self._streams.values())
            self._streams.clear()
        for stream in streams:
            stream.stop()

    def register_bypass_provider(
        self,
        role: CameraRole,
        provider: Callable[[], np.ndarray | None],
        *,
        already_oriented: bool = False,
    ) -> None:
        """Attach a read-only frame relay from vla-runtime after releasing gateway's V4L2 handle.

        When `already_oriented=True`, skip gateway's extra `wrist_rotate_180` so frames
        already rotated by LeRobot's OpenCVCameraConfig are never flipped upside-down twice.
        """
        self.release_role(role)
        with self._bypass_lock:
            self._bypass_providers[role] = (provider, already_oriented)
            self._bypass_meta.pop(role, None)

    def unregister_bypass_provider(self, role: CameraRole) -> None:
        with self._bypass_lock:
            self._bypass_providers.pop(role, None)
            self._bypass_meta.pop(role, None)

    def _is_sim_blocked(self, role: CameraRole, settings: AppRuntimeSettings) -> bool:
        return (
            role in TABLETOP_ROLES
            and settings.cameras.tabletop_source == "simulation"
            and self._get_bypass_entry(role) is None
        )

    def list_cameras(self) -> dict[str, Any]:
        settings = self._settings_store.get()
        leased = self.has_vla_camera_lease()
        leased_nodes: set[str] = set()
        if leased:
            for r_name in ("top", "wrist"):
                c_node = canonical_device_node(getattr(settings.cameras, r_name, None))
                if c_node and c_node != "browser":
                    leased_nodes.add(c_node)
        detected = probe_v4l2_devices(skip_devices=leased_nodes if leased_nodes else None)
        detected_by_real = {d["device"]: d for d in detected if d.get("can_capture")}
        roles: dict[str, Any] = {}
        for role in VALID_ROLES:
            mapped = getattr(settings.cameras, role, None)
            bypass_entry = self._get_bypass_entry(role)
            if bypass_entry is not None:
                provider, already_oriented = bypass_entry
                with self._bypass_lock:
                    bw, bh = self._bypass_meta.get(role, (None, None))
                if bw is None or bh is None:
                    try:
                        sample = provider()
                        if sample is not None and hasattr(sample, "shape") and len(sample.shape) >= 2:
                            bh, bw = int(sample.shape[0]), int(sample.shape[1])
                            with self._bypass_lock:
                                self._bypass_meta[role] = (bw, bh)
                    except Exception:
                        bw, bh = None, None
                roles[role] = {
                    "role": role,
                    "source": mapped or "vla_worker_relay",
                    "resolved_device": canonical_device_node(mapped),
                    "mode": "bypass_readonly",
                    "online": True,
                    "already_oriented": already_oriented,
                    "rotate_180": role == "wrist" and settings.cameras.wrist_rotate_180 and not already_oriented,
                    "width": bw,
                    "height": bh,
                    "aspect": compute_aspect(bw, bh),
                }
            elif self._is_vla_leased_without_bypass(role):
                roles[role] = {
                    "role": role,
                    "source": mapped,
                    "resolved_device": canonical_device_node(mapped),
                    "mode": "vla_warming_exclusive",
                    "online": False,
                    "rotate_180": role == "wrist" and settings.cameras.wrist_rotate_180,
                    "width": None,
                    "height": None,
                    "aspect": None,
                }
            elif mapped == "browser":
                roles[role] = {
                    "role": role,
                    "source": "browser",
                    "mode": "browser_webrtc",
                    "online": True,
                    "rotate_180": False,
                    "width": None,
                    "height": None,
                    "aspect": None,
                }
            elif role in TABLETOP_ROLES and settings.cameras.tabletop_source == "simulation":
                roles[role] = {
                    "role": role,
                    "source": mapped,
                    "mode": "simulation",
                    "online": False,
                    "rotate_180": role == "wrist" and settings.cameras.wrist_rotate_180,
                    "width": None,
                    "height": None,
                    "aspect": None,
                }
            else:
                real = canonical_device_node(mapped)
                det = detected_by_real.get(real or "")
                online = bool(det and os.access(det["device"], os.R_OK))
                w = det["width"] if online and det else None
                h = det["height"] if online and det else None
                roles[role] = {
                    "role": role,
                    "source": mapped,
                    "resolved_device": real,
                    "mode": "v4l2" if mapped else "unassigned",
                    "online": online,
                    "rotate_180": role == "wrist" and settings.cameras.wrist_rotate_180,
                    "width": w,
                    "height": h,
                    "aspect": compute_aspect(w, h),
                }
        return {
            "ok": True,
            "tabletop_source": settings.cameras.tabletop_source,
            "mjpeg_fps": settings.cameras.mjpeg_fps,
            "v4l2_channels_enabled": self.is_v4l2_allowed("main"),
            "active_v4l2_devices": list(self.active_v4l2_devices()),
            "active_channels": self.active_channel_count(),
            "devices": detected,
            "roles": roles,
        }

    def capture_frame_bgr(self, role: CameraRole) -> np.ndarray | None:
        settings = self._settings_store.get()
        bypass_entry = self._get_bypass_entry(role)
        if bypass_entry is not None:
            provider, already_oriented = bypass_entry
            frame = provider()
            if frame is None:
                return None
            if hasattr(frame, "shape") and len(frame.shape) >= 2:
                with self._bypass_lock:
                    self._bypass_meta[role] = (int(frame.shape[1]), int(frame.shape[0]))
            if role == "wrist" and settings.cameras.wrist_rotate_180 and not already_oriented:
                return rotate_frame_180(frame)
            return frame

        if (
            not self.is_v4l2_allowed(role)
            or self._is_vla_leased_without_bypass(role)
            or self._is_sim_blocked(role, settings)
        ):
            return None

        source = getattr(settings.cameras, role, None)
        real = canonical_device_node(source)
        if not real or real == "browser":
            return None
        if self._video_capture_factory is cv2.VideoCapture and (
            not os.path.exists(real) or not _query_v4l2_capture_capable(real)
        ):
            return None
        stream = self._acquire_stream(real)
        try:
            frame = stream.get_latest(timeout_s=3.0)
        finally:
            self._release_stream_subscriber(stream, wait=True)
        if frame is None:
            return None
        if role == "wrist" and settings.cameras.wrist_rotate_180:
            frame = rotate_frame_180(frame)
        return frame

    def capture_jpeg(self, role: CameraRole, quality: int = 82) -> bytes | None:
        frame = self.capture_frame_bgr(role)
        return None if frame is None else encode_jpeg(frame, quality=quality)

    def _encode_bypass_jpeg_sync(self, role: CameraRole, quality: int) -> bytes | None:
        bypass_entry = self._get_bypass_entry(role)
        if bypass_entry is None:
            return None
        provider, already_oriented = bypass_entry
        frame = provider()
        if frame is None:
            return None
        if hasattr(frame, "shape") and len(frame.shape) >= 2:
            with self._bypass_lock:
                self._bypass_meta[role] = (int(frame.shape[1]), int(frame.shape[0]))
        if role == "wrist" and self._settings_store.get().cameras.wrist_rotate_180 and not already_oriented:
            frame = rotate_frame_180(frame)
        return encode_jpeg(frame, quality=quality)

    def _wait_and_encode_v4l2_sync(
        self, stream: _SharedV4L2Stream, last_seq: int, timeout_s: float, rotate_180: bool, quality: int
    ) -> tuple[int, bytes | None]:
        next_seq, frame = stream.wait_next_frame(last_seq, timeout_s)
        if frame is None:
            return next_seq, None
        if rotate_180:
            frame = rotate_frame_180(frame)
        return next_seq, encode_jpeg(frame, quality=quality)

    @staticmethod
    async def _sleep_abortable(delay_s: float, abort_event: asyncio.Event | None) -> None:
        if delay_s <= 0:
            return
        if abort_event is None:
            await asyncio.sleep(delay_s)
            return
        if abort_event.is_set():
            return
        try:
            await asyncio.wait_for(abort_event.wait(), timeout=delay_s)
        except asyncio.TimeoutError:
            pass

    async def iter_jpeg_frames(
        self,
        role: CameraRole,
        *,
        fps_override: int | None = None,
        quality: int = 80,
        abort_event: asyncio.Event | None = None,
    ):
        """Async generator yielding raw JPEG frames for multiplexed WS or MJPEG streaming.

        Offloads all OpenCV decode/rotate/encode work to worker threads so the asyncio event loop
        never stalls, strictly respects `_vla_exclusive_lease` + `v4l2_access_guard`, and immediately
        releases V4L2 handles the moment the last subscriber disconnects or hardware disconnects.
        """
        while abort_event is None or not abort_event.is_set():
            settings = self._settings_store.get()
            target_fps = fps_override if fps_override is not None else settings.cameras.mjpeg_fps
            fps = max(1, min(30, int(target_fps)))
            interval = 1.0 / fps

            if self._get_bypass_entry(role) is not None:
                while (
                    self._get_bypass_entry(role) is not None
                    and (abort_event is None or not abort_event.is_set())
                ):
                    t0 = time.monotonic()
                    jpg = await asyncio.to_thread(self._encode_bypass_jpeg_sync, role, quality)
                    if abort_event is not None and abort_event.is_set():
                        return
                    if jpg is not None:
                        yield jpg
                    await self._sleep_abortable(max(0.005, interval - (time.monotonic() - t0)), abort_event)
                continue

            if self._is_vla_leased_without_bypass(role):
                await self._sleep_abortable(0.08, abort_event)
                continue

            if not self.is_v4l2_allowed(role):
                return

            if self._is_sim_blocked(role, settings):
                await self._sleep_abortable(0.5, abort_event)
                continue

            source = getattr(settings.cameras, role, None)
            real = canonical_device_node(source)
            if not real or real == "browser":
                await self._sleep_abortable(0.5, abort_event)
                continue
            if self._video_capture_factory is cv2.VideoCapture and (
                not os.path.exists(real) or not _query_v4l2_capture_capable(real)
            ):
                await self._sleep_abortable(0.5, abort_event)
                continue

            stream = await asyncio.to_thread(self._acquire_stream, real)
            last_seq = 0
            try:
                while (
                    (abort_event is None or not abort_event.is_set())
                    and not stream.is_closed
                    and not stream.is_stopping
                    and self._get_bypass_entry(role) is None
                    and not self._is_vla_leased_without_bypass(role)
                    and self.is_v4l2_allowed(role)
                ):
                    cur_cfg = self._settings_store.get()
                    if self._is_sim_blocked(role, cur_cfg):
                        break
                    t0 = time.monotonic()
                    rot = role == "wrist" and cur_cfg.cameras.wrist_rotate_180
                    last_seq, jpg = await asyncio.to_thread(
                        self._wait_and_encode_v4l2_sync, stream, last_seq, 0.5, rot, quality
                    )
                    if abort_event is not None and abort_event.is_set():
                        break
                    if jpg is None:
                        if (
                            stream.is_closed
                            or stream.is_stopping
                            or self._is_vla_leased_without_bypass(role)
                            or not self.is_v4l2_allowed(role)
                        ):
                            break
                        continue
                    yield jpg
                    await self._sleep_abortable(max(0.005, interval - (time.monotonic() - t0)), abort_event)
            finally:
                triggered_stop = stream.remove_subscriber()
                if triggered_stop:
                    with contextlib.suppress(BaseException):
                        await asyncio.to_thread(stream.wait_closed, 2.0)
                    self._remove_closed_stream(stream.device, stream)
            if abort_event is not None and abort_event.is_set():
                return
            if not self.is_v4l2_allowed(role) and self._get_bypass_entry(role) is None:
                return
            await self._sleep_abortable(0.05, abort_event)

    async def mjpeg_generator(self, role: CameraRole, *, abort_event: asyncio.Event | None = None):
        settings = self._settings_store.get()
        fps = max(5, min(30, settings.cameras.mjpeg_fps))
        interval = 1.0 / fps

        if self._is_vla_leased_without_bypass(role):
            deadline = time.monotonic() + 15.0
            while (
                self._is_vla_leased_without_bypass(role)
                and time.monotonic() < deadline
                and (abort_event is None or not abort_event.is_set())
            ):
                await self._sleep_abortable(0.08, abort_event)

        if abort_event is not None and abort_event.is_set():
            return

        if self._get_bypass_entry(role) is not None:
            while (
                self._get_bypass_entry(role) is not None
                and (abort_event is None or not abort_event.is_set())
            ):
                t0 = time.monotonic()
                jpg = await asyncio.to_thread(self._encode_bypass_jpeg_sync, role, 82)
                if abort_event is not None and abort_event.is_set():
                    return
                if jpg is not None:
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
                await self._sleep_abortable(max(0.005, interval - (time.monotonic() - t0)), abort_event)
            return

        if (
            not self.is_v4l2_allowed(role)
            or self._is_vla_leased_without_bypass(role)
            or self._is_sim_blocked(role, settings)
        ):
            return
        source = getattr(settings.cameras, role, None)
        real = canonical_device_node(source)
        if not real or real == "browser":
            return
        if self._video_capture_factory is cv2.VideoCapture and (
            not os.path.exists(real) or not _query_v4l2_capture_capable(real)
        ):
            return

        stream = await asyncio.to_thread(self._acquire_stream, real)
        last_seq = 0
        try:
            while (
                (abort_event is None or not abort_event.is_set())
                and not stream.is_closed
                and not stream.is_stopping
                and self.is_v4l2_allowed(role)
            ):
                t0 = time.monotonic()
                rot = role == "wrist" and self._settings_store.get().cameras.wrist_rotate_180
                last_seq, jpg = await asyncio.to_thread(
                    self._wait_and_encode_v4l2_sync, stream, last_seq, 0.5, rot, 82
                )
                if abort_event is not None and abort_event.is_set():
                    break
                if jpg is None:
                    if stream.is_closed or stream.is_stopping or not self.is_v4l2_allowed(role):
                        break
                    continue
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    + jpg
                    + b"\r\n"
                )
                await self._sleep_abortable(max(0.005, interval - (time.monotonic() - t0)), abort_event)
        finally:
            triggered_stop = stream.remove_subscriber()
            if triggered_stop:
                with contextlib.suppress(BaseException):
                    await asyncio.to_thread(stream.wait_closed, 2.0)
                self._remove_closed_stream(stream.device, stream)
