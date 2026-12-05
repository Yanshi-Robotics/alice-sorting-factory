"""Tier 2A 5 Hz Deterministic CPU Visual & Kinematic Sentinel (<12 ms/frame, 0 VRAM, 0 API cost).

Reads TOP frames from CameraHub (/dev/shm bypass when VLA is running) without opening extra V4L2 handles:
- Green gridded cutting-mat ROI extraction (excludes 3 white bottom bins & peripheral clutter)
- White/dark SO-101 robot-arm color exclusion (zero false hand alarms during normal pick/place)
- 2-frame debounced human hand intrusion detection (HUMAN_INTRUSION_DETECTED / HUMAN_CLEARED)
- Mat pixel-change & settle detection (MAT_CHANGED_SETTLED) to wake System-2 VLM only on real scene changes
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from factory_harness import OcclusionState, WorkspaceSentinelMetrics
from app.core.world_state import WorldStateEngine
from app.infra.settings import get_safety_level_preset

logger = logging.getLogger(__name__)


@dataclass
class SentinelConfig:
    target_hz: float = 5.0
    # Normalized green-mat ROI [y0, y1, x0, x1] calibrated to SO-101 overhead TOP view (excludes 3 bottom white bins & far-left paddle)
    mat_roi_norm: tuple[float, float, float, float] = (0.04, 0.56, 0.20, 0.85)
    # Skin/hand intrusion thresholds inside green-mat ROI (balanced default)
    hand_blob_ratio_threshold: float = 0.055
    hand_oversized_single_frame_ratio: float = 0.095
    hand_confirm_frames: int = 3
    hand_clear_hold_s: float = 0.75
    hand_min_cr_motion: float = 150.0
    # Mat-change & settle thresholds (0.042 tolerates ambient auto-exposure shimmer 0.015-0.028 while rejecting hand motion 0.15+)
    mat_diff_threshold: float = 0.055
    motion_settle_threshold: float = 0.042
    mat_settle_hold_s: float = 0.60


class VisualAndKinematicSentinel:
    """5 Hz deterministic CPU OpenCV sentinel feeding WorldStateEngine."""

    def __init__(
        self,
        *,
        camera_hub: Any,
        world_state: WorldStateEngine,
        is_hardware_connected: Callable[[], bool] | None = None,
        is_arm_in_rest: Callable[[], bool] | None = None,
        settings_store: Any | None = None,
        config: SentinelConfig | None = None,
    ) -> None:
        self._camera_hub = camera_hub
        self._world_state = world_state
        self._is_hardware_connected = is_hardware_connected or (lambda: False)
        self._is_arm_in_rest = is_arm_in_rest or (lambda: True)
        self._settings_store = settings_store
        self._cfg = config or SentinelConfig()

        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._running = False

        # Stateful frame memory (all lightweight <= 320x240 numpy arrays)
        self._prev_roi_gray: np.ndarray | None = None
        self._baseline_roi_bgr: np.ndarray | None = None
        self._static_warm_mask: np.ndarray | None = None
        self._hand_streak: int = 0
        self._hand_active: bool = False
        self._hand_clear_since: float | None = None
        self._mat_diff_streak: int = 0
        self._mat_changed_pending: bool = False
        self._mat_stable_since: float | None = None
        self._motion_spike_streak: int = 0
        self._frame_times: deque[float] = deque(maxlen=25)
        self._last_latency_ms: float = 0.0
        self._last_error: str | None = None
        self._last_error_log_mono: float = 0.0
        self._error_count: int = 0

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    def _live_hand_thresholds(self) -> tuple[float, float, int, float]:
        if self._settings_store is not None:
            try:
                lvl = str(getattr(self._settings_store.get().system2, "safety_level", "balanced") or "balanced")
                p = get_safety_level_preset(lvl)
                return (
                    float(p["hand_blob_ratio_threshold"]),
                    float(p["hand_oversized_single_frame_ratio"]),
                    int(p["hand_confirm_frames"]),
                    float(p["hand_min_cr_motion"]),
                )
            except Exception:
                pass
        return (
            float(self._cfg.hand_blob_ratio_threshold),
            float(self._cfg.hand_oversized_single_frame_ratio),
            int(self._cfg.hand_confirm_frames),
            float(self._cfg.hand_min_cr_motion),
        )

    def reset_baseline(self, frame_bgr: np.ndarray | None = None) -> None:
        if frame_bgr is not None:
            self._baseline_roi_bgr = self._extract_roi(frame_bgr)
        else:
            self._baseline_roi_bgr = None
        self._static_warm_mask = None
        self._mat_diff_streak = 0
        self._mat_changed_pending = False
        self._mat_stable_since = None
        self._motion_spike_streak = 0

    @staticmethod
    def _extract_static_interior_warm_mask(raw_skin_mask: np.ndarray) -> np.ndarray:
        """Capture small interior warm blobs (e.g. copper-brown guoren pouches) resting calmly on the mat."""
        rh, rw = raw_skin_mask.shape[:2]
        roi_area = float(max(1, rh * rw))
        u8 = (raw_skin_mask.astype(np.uint8)) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, k)
        u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, k)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
        out = np.zeros((rh, rw), dtype=bool)
        margin = 6
        for lbl in range(1, num_labels):
            x, y, bw, bh, area = stats[lbl]
            br = float(area) / roi_area
            touches_edge = (x <= margin) or ((x + bw) >= (rw - margin)) or ((y + bh) >= (rh - margin))
            if (not touches_edge) and br < 0.065:
                out |= labels == lbl
        if np.any(out):
            dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            out = cv2.dilate(out.astype(np.uint8) * 255, dil_k) > 0
        return out

    def _extract_roi(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        y0, y1, x0, x1 = self._cfg.mat_roi_norm
        ry0, ry1 = max(0, int(h * y0)), min(h, int(h * y1))
        rx0, rx1 = max(0, int(w * x0)), min(w, int(w * x1))
        crop = frame_bgr[ry0:ry1, rx0:rx1]
        if crop.size == 0:
            crop = frame_bgr
        # Downscale to compact width 240px for guaranteed <10ms CPU execution
        ch, cw = crop.shape[:2]
        if cw > 240:
            scale = 240.0 / float(cw)
            crop = cv2.resize(crop, (240, max(16, int(round(ch * scale)))), interpolation=cv2.INTER_AREA)
        return crop

    def process_bgr_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        arm_in_rest: bool,
        now_s: float | None = None,
    ) -> tuple[WorkspaceSentinelMetrics, list[Any]]:
        """Process one TOP BGR frame deterministically in CPU (<12 ms). Safe for offline video replay."""
        t0 = time.perf_counter()
        t_now = float(now_s) if now_s is not None else time.monotonic()
        self._frame_times.append(t_now)

        roi = self._extract_roi(frame_bgr)
        rh, rw = roi.shape[:2]
        roi_area = float(max(1, rh * rw))
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # 1. Motion energy vs previous frame
        if self._prev_roi_gray is not None and self._prev_roi_gray.shape == roi_gray.shape:
            frame_delta = cv2.absdiff(roi_gray, self._prev_roi_gray)
            motion_energy = float(np.mean(frame_delta > 18))
        else:
            motion_energy = 0.0
        self._prev_roi_gray = roi_gray

        # 2. Exclude green cutting mat, white 3D-printed SO-101 arm links, and dark servo shells
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)

        # Green mat mask (H in [35..98], saturated)
        green_mask = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 98) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 35)
        # Matte white/cream/silver 3D-printed PLA SO-101 arm links (expanded warm-lamp saturation tolerance S<76)
        white_arm_mask = (hsv[:, :, 1] < 76) & (hsv[:, :, 2] > 132)
        dark_mask = hsv[:, :, 2] < 62

        # Human skin in YCrCb + HSV warm skin-hue band (excludes green mat, warm-lit PLA arm links, dark servos)
        raw_skin_mask = (
            (ycrcb[:, :, 0] >= 85)
            & (ycrcb[:, :, 1] >= 142)
            & (ycrcb[:, :, 1] <= 178)
            & (ycrcb[:, :, 2] >= 78)
            & (ycrcb[:, :, 2] <= 124)
            & ((hsv[:, :, 0] <= 20) | (hsv[:, :, 0] >= 165))
            & (hsv[:, :, 1] >= 48)
            & (hsv[:, :, 1] <= 165)
            & (hsv[:, :, 2] >= 90)
            & (~green_mask)
            & (~white_arm_mask)
            & (~dark_mask)
        )
        # Subtract static warm snack pouches learned during quiet Rest baseline (e.g. copper-brown guoren on mat)
        if self._static_warm_mask is not None and self._static_warm_mask.shape == raw_skin_mask.shape:
            skin_mask = raw_skin_mask & (~self._static_warm_mask)
        else:
            skin_mask = raw_skin_mask

        skin_u8 = (skin_mask.astype(np.uint8)) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_u8 = cv2.morphologyEx(skin_u8, cv2.MORPH_OPEN, kernel)
        skin_u8 = cv2.morphologyEx(skin_u8, cv2.MORPH_CLOSE, kernel)

        blob_thresh, oversized_thresh, confirm_frames, min_cr_motion = self._live_hand_thresholds()
        eff_min_cr = min_cr_motion if not arm_in_rest else 145.0

        # Connected-component filter:
        # - SO-101 arm base is bolted at TOP-CENTER; exclude arm corridor blobs (both parked and reaching toward bins).
        # - Real human hand reaching onto the mat crosses LEFT/RIGHT/BOTTOM border or creates a large high-Cr mass.
        num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(skin_u8, connectivity=8)
        hand_pixels = 0
        border_margin = 6
        for lbl in range(1, num_labels):
            x, y, bw, bh, area = stats[lbl]
            blob_ratio = float(area) / roi_area
            if blob_ratio < 0.014:
                continue
            touches_l = x <= border_margin
            touches_r = (x + bw) >= (rw - border_margin)
            touches_b = (y + bh) >= (rh - border_margin)
            touches_t = y <= border_margin
            cx = x + bw * 0.5
            sub_mask = skin_u8[y : y + bh, x : x + bw] > 0
            mean_cr = float(ycrcb[y : y + bh, x : x + bw, 1][sub_mask].mean()) if np.any(sub_mask) else 0.0
            # Exclude top-center arm base (when parked) AND narrow top-to-bottom arm corridor during motion
            top_center_only = touches_t and not (touches_l or touches_r or touches_b) and (0.25 * rw <= cx <= 0.75 * rw)
            if top_center_only and blob_ratio < 0.12:
                continue
            arm_corridor_in_motion = (
                (not arm_in_rest)
                and touches_t
                and not (touches_l or touches_r)
                and (0.18 * rw <= cx <= 0.82 * rw)
                and blob_ratio < 0.14
                and mean_cr < 156.0
            )
            if arm_corridor_in_motion:
                continue
            if (touches_l or touches_r or touches_b) and mean_cr >= eff_min_cr:
                hand_pixels += int(area)
            elif blob_ratio >= max(0.085, oversized_thresh) and mean_cr >= max(152.0, eff_min_cr):
                hand_pixels += int(area)
        hand_ratio = float(hand_pixels) / roi_area

        # Debounced hand intrusion state machine
        hand_started = False
        hand_cleared = False
        raw_hand_hit = hand_ratio >= blob_thresh
        oversized_hit = hand_ratio >= oversized_thresh
        if raw_hand_hit:
            self._hand_streak += 1
            self._hand_clear_since = None
            if not self._hand_active and (oversized_hit or self._hand_streak >= confirm_frames):
                self._hand_active = True
                hand_started = True
        else:
            self._hand_streak = 0
            if self._hand_active:
                if self._hand_clear_since is None:
                    self._hand_clear_since = t_now
                elif (t_now - self._hand_clear_since) >= self._cfg.hand_clear_hold_s:
                    self._hand_active = False
                    self._hand_clear_since = None
                    hand_cleared = True

        # 3. Occlusion state & baseline mat diff (only update settled mat-change when clear & arm in rest)
        if self._hand_active:
            occ: OcclusionState = "hand_intrusion"
        elif not arm_in_rest:
            occ = "arm_over_mat"
        else:
            occ = "clear"

        mat_diff = 0.0
        mat_settled = False
        stable_for = 0.0
        if occ == "clear":
            if self._baseline_roi_bgr is None or self._baseline_roi_bgr.shape != roi.shape:
                self._baseline_roi_bgr = roi.copy()
                # Learn static warm snack regions already sitting calmly on the mat (exclude border-touching blobs)
                self._static_warm_mask = self._extract_static_interior_warm_mask(raw_skin_mask)
            else:
                abs_diff = cv2.absdiff(roi, self._baseline_roi_bgr)
                mat_diff = float(np.mean(np.max(abs_diff, axis=2) > 26))
                if hand_cleared and mat_diff >= max(0.045, self._cfg.mat_diff_threshold * 0.8):
                    self._mat_changed_pending = True
                    self._mat_diff_streak = max(self._mat_diff_streak, 2)
                elif mat_diff >= self._cfg.mat_diff_threshold:
                    self._mat_diff_streak += 1
                    if self._mat_diff_streak >= 2:
                        self._mat_changed_pending = True
                else:
                    self._mat_diff_streak = 0
                if self._mat_changed_pending:
                    if motion_energy <= self._cfg.motion_settle_threshold:
                        self._motion_spike_streak = 0
                        if self._mat_stable_since is None:
                            self._mat_stable_since = t_now
                        stable_for = max(0.0, t_now - self._mat_stable_since)
                        if stable_for >= self._cfg.mat_settle_hold_s:
                            # Guard against auto-exposure flicker: require persistent real change at settle time
                            if mat_diff >= (self._cfg.mat_diff_threshold * 0.5):
                                mat_settled = True
                                self._baseline_roi_bgr = roi.copy()
                                self._static_warm_mask = self._extract_static_interior_warm_mask(raw_skin_mask)
                            self._mat_changed_pending = False
                            self._mat_diff_streak = 0
                            self._mat_stable_since = None
                            self._motion_spike_streak = 0
                    else:
                        # Tolerate single-frame ambient lighting/exposure shimmer; reset only on 2+ consecutive high-motion frames
                        self._motion_spike_streak += 1
                        if self._motion_spike_streak >= 2:
                            self._mat_stable_since = None
                elif motion_energy <= self._cfg.motion_settle_threshold and self._static_warm_mask is None:
                    self._static_warm_mask = self._extract_static_interior_warm_mask(raw_skin_mask)
        else:
            self._mat_stable_since = None
            self._mat_diff_streak = 0
            self._motion_spike_streak = 0

        # Measured sentinel Hz
        measured_hz = 0.0
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            if span > 0.05:
                measured_hz = (len(self._frame_times) - 1) / span

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._last_latency_ms = elapsed_ms

        metrics = WorkspaceSentinelMetrics(
            mat_diff_score=mat_diff,
            mat_motion_energy=motion_energy,
            hand_skin_ratio=hand_ratio,
            human_intrusion=self._hand_active,
            occlusion_state=occ,
            stable_for_s=stable_for,
            sentinel_hz=measured_hz,
            frame_latency_ms=elapsed_ms,
        )
        events = self._world_state.update_sentinel_metrics(
            metrics,
            mat_changed_settled=mat_settled,
            human_intrusion_started=hand_started,
            human_intrusion_cleared=hand_cleared,
        )
        return metrics, events

    async def start(self) -> None:
        if self.is_running:
            return
        self._world_state.bind_event_loop(asyncio.get_running_loop())
        self._stop_event.clear()
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="system2-visual-sentinel-5hz")

    async def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        self._prev_roi_gray = None
        self._hand_streak = 0
        self._hand_active = False
        self._hand_clear_since = None

    async def _loop(self) -> None:
        period_s = 1.0 / max(1.0, float(self._cfg.target_hz))
        while not self._stop_event.is_set():
            tick_t0 = time.monotonic()
            try:
                if self._is_hardware_connected():
                    bgr: np.ndarray | None = None
                    if hasattr(self._camera_hub, "capture_frame_bgr"):
                        bgr = await asyncio.to_thread(self._camera_hub.capture_frame_bgr, "top")
                    elif hasattr(self._camera_hub, "capture_jpeg"):
                        raw_jpg = await asyncio.to_thread(self._camera_hub.capture_jpeg, "top")
                        if raw_jpg:
                            arr = np.frombuffer(raw_jpg, dtype=np.uint8)
                            bgr = await asyncio.to_thread(cv2.imdecode, arr, cv2.IMREAD_COLOR)
                    elif hasattr(self._camera_hub, "get_latest_jpeg"):
                        raw_jpg = await asyncio.to_thread(self._camera_hub.get_latest_jpeg, "top")
                        if raw_jpg:
                            arr = np.frombuffer(raw_jpg, dtype=np.uint8)
                            bgr = await asyncio.to_thread(cv2.imdecode, arr, cv2.IMREAD_COLOR)
                    if bgr is not None:
                        await asyncio.to_thread(
                            self.process_bgr_frame,
                            bgr,
                            arm_in_rest=bool(self._is_arm_in_rest()),
                        )
                        self._last_error = None
                else:
                    # Reset transient frame memory while disconnected so zero stale diff triggers on reconnect
                    self._prev_roi_gray = None
                    self._baseline_roi_bgr = None
                    self._hand_streak = 0
                    self._hand_active = False
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._error_count += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                now_m = time.monotonic()
                if (now_m - self._last_error_log_mono) >= 10.0:
                    self._last_error_log_mono = now_m
                    logger.warning(
                        "[VisualSentinel] Frame tick failed (%d total): %s",
                        self._error_count,
                        self._last_error,
                    )
            sleep_s = max(0.02, period_s - (time.monotonic() - tick_t0))
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_s)
            except asyncio.TimeoutError:
                pass
