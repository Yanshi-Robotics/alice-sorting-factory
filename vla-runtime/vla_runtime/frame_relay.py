"""Non-blocking atomic JPEG frame relay from vla-runtime cameras to gateway CameraHub (zero EBUSY)."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class SharedFrameRelay:
    """Writes downsampled preview JPEGs atomically on a background thread so 30Hz control never stalls."""

    def __init__(self, relay_dir: Path, *, max_hz: float = 15.0, jpeg_quality: int = 78) -> None:
        self._dir = relay_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._min_interval_s = 1.0 / max(1.0, float(max_hz))
        self._quality = int(jpeg_quality)
        self._lock = threading.Lock()
        self._pending: dict[str, np.ndarray] = {}
        self._last_written: dict[str, float] = {}
        self._stop = threading.Event()
        self._wakeup = threading.Event()
        self._thread = threading.Thread(target=self._writer_loop, name="vla-frame-relay", daemon=True)
        self._thread.start()

    def publish_rgb(self, role: str, rgb_frame: np.ndarray) -> None:
        now = time.monotonic()
        if (now - self._last_written.get(role, 0.0)) < self._min_interval_s:
            return
        with self._lock:
            self._pending[role] = rgb_frame.copy()
        self._wakeup.set()

    def _writer_loop(self) -> None:
        while not self._stop.is_set():
            self._wakeup.wait(timeout=0.1)
            self._wakeup.clear()
            with self._lock:
                batch = dict(self._pending)
                self._pending.clear()
            for role, rgb in batch.items():
                try:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 and rgb.shape[2] == 3 else rgb
                    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
                    if not ok:
                        continue
                    target = self._dir / f"{role}.jpg"
                    tmp = self._dir / f".{role}.{os.getpid()}.tmp"
                    tmp.write_bytes(buf.tobytes())
                    os.replace(tmp, target)
                    self._last_written[role] = time.monotonic()
                except Exception:
                    continue

    def close(self) -> None:
        self._stop.set()
        self._wakeup.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        for p in self._dir.glob("*.jpg"):
            try:
                p.unlink()
            except OSError:
                pass
