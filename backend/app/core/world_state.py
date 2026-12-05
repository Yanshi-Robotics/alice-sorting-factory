"""Single-source-of-truth asynchronous WorldStateEngine with monotonic versioning, optimistic fencing, and event wakeups."""
from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from app.infra.settings import get_safety_level_preset
from factory_harness import (
    ActiveSkillState,
    AnomalyClass,
    OcclusionState,
    PickVerificationDelta,
    StationInventorySnapshot,
    WorkspaceSentinelMetrics,
    WorkspaceZone,
    WorldEvent,
    classify_so101_workspace_zone,
    detect_collision_or_jam,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _inv_sku_count(inv: StationInventorySnapshot, sku_id: str) -> int:
    if sku_id in ("guoren", "nangua", "mahua"):
        return int(getattr(inv, sku_id, 0))
    return int((inv.extra_mat_counts or {}).get(sku_id, 0))


def _inv_bin_count(inv: StationInventorySnapshot, bin_key: str) -> int:
    mapping = {"left": "bin_left", "middle": "bin_middle", "right": "bin_right"}
    if bin_key in mapping:
        return int(getattr(inv, mapping[bin_key], 0))
    return int((inv.extra_bin_counts or {}).get(bin_key, 0))


class WorldStateEngine:
    """Thread/asyncio-safe versioned spacetime state store for System-2."""

    def __init__(
        self,
        *,
        event_bus: Any | None = None,
        run_recorder: Any | None = None,
        settings_store: Any | None = None,
        zone_cfg: Mapping[str, Any] | None = None,
        event_ring_size: int = 48,
    ) -> None:
        self._lock = threading.RLock()
        self._event_bus = event_bus
        self._run_recorder = run_recorder
        self._settings_store = settings_store
        self._zone_cfg = dict(zone_cfg) if zone_cfg else None

        self._world_version: int = 1
        self._event_seq: int = 0
        self._inventory: StationInventorySnapshot = StationInventorySnapshot()
        self._inventory_observed_mono: float | None = None
        self._pre_pick_inventory: StationInventorySnapshot | None = None
        self._last_pick_delta: PickVerificationDelta | None = None

        self._sentinel: WorkspaceSentinelMetrics = WorkspaceSentinelMetrics()
        self._active_skill: ActiveSkillState = ActiveSkillState()
        self._joints_deg: dict[str, float] = {}
        self._workspace_zone: WorkspaceZone = "ZONE_REST"
        self._tip_r_mm: float = 147.0
        self._tip_z_mm: float = 0.5
        self._arm_in_rest: bool = True

        self._collision_locked: bool = False
        self._collision_reason: str = ""
        self._collision_consecutive: int = 0

        self._event_ring: deque[WorldEvent] = deque(maxlen=max(16, int(event_ring_size)))
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[WorldEvent], set[str] | None]] = []
        self._event_listeners: list[Callable[[WorldEvent], None]] = []
        self._event_loop: asyncio.AbstractEventLoop | None = None

    def bind_event_loop(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Bind the main asyncio event loop so worker-thread events publish cleanly to EventBus."""
        try:
            resolved = loop if loop is not None else asyncio.get_running_loop()
        except RuntimeError:
            return
        with self._lock:
            self._event_loop = resolved

    def register_event_listener(self, listener: Callable[[WorldEvent], None]) -> None:
        """Register a lightweight synchronous listener invoked on every emitted WorldEvent."""
        with self._lock:
            if listener not in self._event_listeners:
                self._event_listeners.append(listener)

    def set_run_recorder(self, recorder: Any | None) -> None:
        with self._lock:
            self._run_recorder = recorder

    @property
    def world_version(self) -> int:
        with self._lock:
            return self._world_version

    @property
    def collision_locked(self) -> bool:
        with self._lock:
            return self._collision_locked

    @property
    def collision_reason(self) -> str:
        with self._lock:
            return self._collision_reason

    @property
    def human_intrusion(self) -> bool:
        with self._lock:
            return self._sentinel.human_intrusion

    @property
    def workspace_zone(self) -> WorkspaceZone:
        with self._lock:
            return self._workspace_zone

    def inventory_age_s(self) -> float | None:
        with self._lock:
            if self._inventory_observed_mono is None:
                return None
            return round(max(0.0, time.monotonic() - self._inventory_observed_mono), 2)

    def _emit_event_unlocked(
        self,
        *,
        event_type: str,
        detail: str,
        severity: str = "info",
        anomaly_class: AnomalyClass = "none",
        payload: dict[str, Any] | None = None,
        bump_version: bool = True,
    ) -> WorldEvent:
        if bump_version:
            self._world_version += 1
        self._event_seq += 1
        evt = WorldEvent(
            event_id=f"we-{uuid.uuid4().hex[:8]}",
            seq=self._event_seq,
            world_version=self._world_version,
            event_type=event_type,
            severity=severity,  # type: ignore[arg-type]
            anomaly_class=anomaly_class,
            timestamp_iso=_utc_now_iso(),
            t_mono=time.monotonic(),
            detail=detail,
            payload=dict(payload or {}),
        )
        self._event_ring.append(evt)

        # Wake matching async waiters
        remaining: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[WorldEvent], set[str] | None]] = []
        for loop, fut, wanted in self._waiters:
            if fut.done():
                continue
            if wanted is None or event_type in wanted:
                loop.call_soon_threadsafe(lambda f=fut, e=evt: (not f.done()) and f.set_result(e))
            else:
                remaining.append((loop, fut, wanted))
        self._waiters = remaining

        if self._run_recorder is not None and hasattr(self._run_recorder, "record_world_event"):
            try:
                self._run_recorder.record_world_event(evt.to_dict())
            except Exception:
                pass
        for listener in list(self._event_listeners):
            try:
                listener(evt)
            except Exception:
                pass
        if self._event_bus is not None:
            ws_msg = {
                "type": "world_event",
                "event": evt.to_dict(),
                "world_version": self._world_version,
                "world_state": self.snapshot_dict(),
            }
            try:
                running_loop = asyncio.get_running_loop()
                self._event_loop = running_loop
                running_loop.create_task(self._event_bus.publish(ws_msg))
            except RuntimeError:
                target_loop = self._event_loop
                if target_loop is not None and not target_loop.is_closed():
                    pub_nowait = getattr(self._event_bus, "publish_nowait", None)
                    if callable(pub_nowait):
                        try:
                            target_loop.call_soon_threadsafe(pub_nowait, ws_msg)
                        except RuntimeError:
                            pass
                    else:
                        try:
                            asyncio.run_coroutine_threadsafe(self._event_bus.publish(ws_msg), target_loop)
                        except RuntimeError:
                            pass
        return evt

    def emit_event(
        self,
        *,
        event_type: str,
        detail: str,
        severity: str = "info",
        anomaly_class: AnomalyClass = "none",
        payload: dict[str, Any] | None = None,
        bump_version: bool = True,
    ) -> WorldEvent:
        with self._lock:
            return self._emit_event_unlocked(
                event_type=event_type,
                detail=detail,
                severity=severity,
                anomaly_class=anomaly_class,
                payload=payload,
                bump_version=bump_version,
            )

    def update_inventory(
        self,
        inventory: StationInventorySnapshot,
        *,
        expected_sku_for_delta: str | None = None,
        expected_bin_for_delta: str | None = None,
        model_label: str = "",
    ) -> tuple[int, PickVerificationDelta | None]:
        with self._lock:
            self._inventory = inventory
            self._inventory_observed_mono = time.monotonic()
            delta: PickVerificationDelta | None = None
            if expected_sku_for_delta and self._pre_pick_inventory is not None:
                pre_mat = _inv_sku_count(self._pre_pick_inventory, expected_sku_for_delta)
                post_mat = _inv_sku_count(inventory, expected_sku_for_delta)
                bin_key = expected_bin_for_delta or {"guoren": "left", "nangua": "middle", "mahua": "right"}.get(
                    expected_sku_for_delta, "left"
                )
                pre_bin = _inv_bin_count(self._pre_pick_inventory, bin_key)
                post_bin = _inv_bin_count(inventory, bin_key)
                if post_mat < pre_mat and post_bin > pre_bin:
                    verdict = "verified_success"
                    notes = f"{expected_sku_for_delta}: mat {pre_mat}->{post_mat}, bin_{bin_key} {pre_bin}->{post_bin}"
                elif post_mat < pre_mat and post_bin == pre_bin:
                    verdict = "wrong_bin"
                    notes = f"{expected_sku_for_delta} left mat ({pre_mat}->{post_mat}) but bin_{bin_key} unchanged ({pre_bin})"
                elif post_mat >= pre_mat:
                    verdict = "still_on_mat"
                    notes = f"{expected_sku_for_delta} still on mat ({pre_mat}->{post_mat})"
                else:
                    verdict = "indeterminate"
                    notes = f"{expected_sku_for_delta}: mat {pre_mat}->{post_mat}, bin_{bin_key} {pre_bin}->{post_bin}"
                delta = PickVerificationDelta(
                    expected_sku=expected_sku_for_delta,
                    pre_mat_count=pre_mat,
                    post_mat_count=post_mat,
                    pre_bin_count=pre_bin,
                    post_bin_count=post_bin,
                    verdict=verdict,  # type: ignore[arg-type]
                    notes=notes,
                )
                self._last_pick_delta = delta
                self._pre_pick_inventory = None
            self._emit_event_unlocked(
                event_type="VLM_VERIFIED_DELTA" if delta is not None else "VLM_INVENTORY_UPDATED",
                detail=delta.notes if delta else f"VLM verified inventory ({model_label or inventory.source})",
                payload={
                    "inventory": inventory.to_dict(),
                    "delta": delta.to_dict() if delta else None,
                    "model": model_label,
                },
            )
            return self._world_version, delta

    def snapshot_pre_pick(self) -> None:
        with self._lock:
            self._pre_pick_inventory = self._inventory

    def mark_inventory_stale(self, reason: str) -> int:
        with self._lock:
            self._inventory = self._inventory.with_stale(reason)
            self._world_version += 1
            return self._world_version

    def update_kinematics(
        self,
        joints_deg: Mapping[str, float],
        *,
        in_rest: bool,
        worker_state: str = "ready_holding",
        commanded_deg: Mapping[str, float] | None = None,
        joint_loads_pct: Mapping[str, float] | None = None,
        joint_currents_ma: Mapping[str, float] | None = None,
    ) -> WorldEvent | None:
        with self._lock:
            self._joints_deg = {k: float(v) for k, v in joints_deg.items()}
            self._arm_in_rest = bool(in_rest)
            prev_zone = self._workspace_zone
            zone, r_mm, z_mm = classify_so101_workspace_zone(self._joints_deg, self._zone_cfg)
            self._workspace_zone = zone
            self._tip_r_mm = r_mm
            self._tip_z_mm = z_mm
            if self._active_skill.active:
                self._active_skill = ActiveSkillState(
                    active=True,
                    skill_id=self._active_skill.skill_id,
                    sku_id=self._active_skill.sku_id,
                    phase=self._active_skill.phase,
                    elapsed_s=self._active_skill.elapsed_s,
                    excursion_deg=self._active_skill.excursion_deg,
                    workspace_zone=zone,
                    tip_r_mm=r_mm,
                    tip_z_mm=z_mm,
                    gripper_loaded_est=self._active_skill.gripper_loaded_est,
                )

            # Hardware collision / jam detection calibrated to active safety_level (2-tick debounce)
            safety_lvl = "balanced"
            if self._settings_store is not None:
                try:
                    safety_lvl = str(getattr(self._settings_store.get().system2, "safety_level", "balanced") or "balanced")
                except Exception:
                    safety_lvl = "balanced"
            sp = get_safety_level_preset(safety_lvl)
            is_col, col_reason = detect_collision_or_jam(
                self._joints_deg,
                commanded_deg=commanded_deg,
                joint_loads_pct=joint_loads_pct,
                joint_currents_ma=joint_currents_ma,
                tracking_err_threshold_deg=float(sp["collision_tracking_err_deg"]),
                load_threshold_pct=float(sp["collision_load_pct"]),
                current_threshold_ma=float(sp["collision_current_ma"]),
                tracking_err_min_load_pct=float(sp["collision_tracking_min_load_pct"]),
                check_wrist_tracking=bool(sp["collision_check_wrist_tracking"]),
            )
            if is_col and worker_state in ("running_sort", "returning_rest"):
                self._collision_consecutive += 1
                if self._collision_consecutive >= 2 and not self._collision_locked:
                    self._collision_locked = True
                    self._collision_reason = col_reason
                    return self._emit_event_unlocked(
                        event_type="COLLISION_OR_JAM_DETECTED",
                        detail=f"检测到机械撞击/卡阻（{col_reason}），一律原地锁死持位，需要人工协助 (Human Help)！",
                        severity="critical",
                        anomaly_class="COLLISION_OR_JAM",
                        payload={
                            "reason": col_reason,
                            "workspace_zone": zone,
                            "tip_r_mm": r_mm,
                            "tip_z_mm": z_mm,
                            "joints_deg": dict(self._joints_deg),
                        },
                    )
            else:
                self._collision_consecutive = 0

            if zone != prev_zone and worker_state in ("running_sort", "returning_rest"):
                return self._emit_event_unlocked(
                    event_type="WORKSPACE_ZONE_CHANGED",
                    detail=f"末端进入 {zone} (r={r_mm:.1f}mm, z={z_mm:.1f}mm)",
                    payload={"prev_zone": prev_zone, "zone": zone, "tip_r_mm": r_mm, "tip_z_mm": z_mm},
                    bump_version=False,
                )
            return None

    def trigger_collision_lock(self, reason: str, *, payload: dict[str, Any] | None = None) -> WorldEvent:
        """Explicitly engage L1 Collision Hard-Lock (never auto-release or auto-move; alert human help)."""
        with self._lock:
            self._collision_locked = True
            self._collision_reason = reason
            return self._emit_event_unlocked(
                event_type="COLLISION_OR_JAM_DETECTED",
                detail=f"撞击/障碍物异常锁死（{reason}）：机械臂已原地定住且绝不松爪，请人工协助排查。",
                severity="critical",
                anomaly_class="COLLISION_OR_JAM",
                payload={"reason": reason, "workspace_zone": self._workspace_zone, **(payload or {})},
            )

    def clear_collision_lock(self, reason: str = "operator_cleared") -> WorldEvent:
        with self._lock:
            self._collision_locked = False
            self._collision_reason = ""
            self._collision_consecutive = 0
            return self._emit_event_unlocked(
                event_type="COLLISION_LOCK_CLEARED",
                detail=f"人工已解除撞击锁死（{reason}）",
                severity="info",
                payload={"reason": reason},
            )

    def update_sentinel_metrics(
        self,
        metrics: WorkspaceSentinelMetrics,
        *,
        mat_changed_settled: bool = False,
        human_intrusion_started: bool = False,
        human_intrusion_cleared: bool = False,
    ) -> list[WorldEvent]:
        events: list[WorldEvent] = []
        with self._lock:
            self._sentinel = metrics
            if human_intrusion_started:
                events.append(
                    self._emit_event_unlocked(
                        event_type="HUMAN_INTRUSION_DETECTED",
                        detail=f"5 Hz 哨兵检测到人手进入绿垫工作区 (skin={metrics.hand_skin_ratio:.3f})",
                        severity="warning",
                        anomaly_class="HAND_INTRUSION",
                        payload=metrics.to_dict(),
                    )
                )
            if human_intrusion_cleared:
                events.append(
                    self._emit_event_unlocked(
                        event_type="HUMAN_CLEARED",
                        detail="人手已离开绿垫工作区且画面恢复稳定",
                        severity="info",
                        payload=metrics.to_dict(),
                    )
                )
            if mat_changed_settled:
                if self._inventory.verification_state == "verified":
                    self._inventory = self._inventory.with_stale("mat_changed_settled")
                events.append(
                    self._emit_event_unlocked(
                        event_type="MAT_CHANGED_SETTLED",
                        detail=f"绿垫台面变化已静止稳定 (diff={metrics.mat_diff_score:.3f}, stable={metrics.stable_for_s:.1f}s)",
                        severity="info",
                        payload=metrics.to_dict(),
                    )
                )
        return events

    def set_active_skill(self, skill: ActiveSkillState) -> None:
        with self._lock:
            self._active_skill = skill

    def check_world_version_fence(
        self,
        expected_world_version: int | None,
        *,
        max_obs_age_s: float | None = None,
    ) -> tuple[bool, str]:
        """Optimistic concurrency fence (G3) for physically mutating System-2 tools."""
        with self._lock:
            if self._collision_locked:
                return False, f"collision_locked:{self._collision_reason or 'human_help_required'}"
            safety_lvl = "balanced"
            if self._settings_store is not None:
                try:
                    safety_lvl = str(getattr(self._settings_store.get().system2, "safety_level", "balanced") or "balanced")
                except Exception:
                    safety_lvl = "balanced"
            if self._sentinel.human_intrusion and safety_lvl != "relaxed":
                return False, "human_intrusion_active"
            if expected_world_version is not None and int(expected_world_version) != self._world_version:
                return (
                    False,
                    f"stale_world_version:expected={expected_world_version},current={self._world_version}",
                )
            if max_obs_age_s is not None and self._inventory_observed_mono is not None:
                age = time.monotonic() - self._inventory_observed_mono
                if age > float(max_obs_age_s):
                    return False, f"stale_observation:age_s={age:.1f}>max={max_obs_age_s:.1f}"
            return True, "ok"

    async def wait_for_event(
        self,
        event_types: set[str] | None = None,
        *,
        timeout_s: float = 10.0,
        since_version: int | None = None,
    ) -> WorldEvent | None:
        """Non-polling async wait until a matching WorldEvent arrives or timeout elapses."""
        clamped_timeout = max(0.05, min(10.0, float(timeout_s)))
        loop = asyncio.get_running_loop()
        with self._lock:
            self._event_loop = loop
            if since_version is not None:
                for evt in reversed(self._event_ring):
                    if evt.world_version > since_version and (event_types is None or evt.event_type in event_types):
                        return evt
            fut: asyncio.Future[WorldEvent] = loop.create_future()
            self._waiters.append((loop, fut, set(event_types) if event_types else None))
        try:
            return await asyncio.wait_for(fut, timeout=clamped_timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            with self._lock:
                self._waiters = [w for w in self._waiters if w[1] is not fut]

    def recent_events(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._event_ring)[-max(1, int(limit)) :]
            return [e.to_dict() for e in items]

    def snapshot_dict(self) -> dict[str, Any]:
        with self._lock:
            age = (
                round(max(0.0, time.monotonic() - self._inventory_observed_mono), 2)
                if self._inventory_observed_mono is not None
                else None
            )
            occ: OcclusionState = self._sentinel.occlusion_state
            if not self._arm_in_rest and occ == "clear":
                occ = "arm_over_mat"
            cur_safety_lvl = "balanced"
            if self._settings_store is not None:
                try:
                    cur_safety_lvl = str(getattr(self._settings_store.get().system2, "safety_level", "balanced") or "balanced")
                except Exception:
                    cur_safety_lvl = "balanced"
            return {
                "world_version": self._world_version,
                "safety_level": cur_safety_lvl,
                "inventory_age_s": age,
                "inventory": self._inventory.to_dict(),
                "last_pick_delta": self._last_pick_delta.to_dict() if self._last_pick_delta else None,
                "occlusion_state": occ,
                "workspace_zone": self._workspace_zone,
                "tip_r_mm": self._tip_r_mm,
                "tip_z_mm": self._tip_z_mm,
                "joints_deg": dict(self._joints_deg),
                "in_rest_envelope": self._arm_in_rest,
                "human_intrusion": self._sentinel.human_intrusion,
                "hand_present": self._sentinel.human_intrusion,
                "collision_locked": self._collision_locked,
                "collision_hard_locked": self._collision_locked,
                "collision_reason": self._collision_reason,
                "sentinel": self._sentinel.to_dict(),
                "active_skill": self._active_skill.to_dict(),
                "recent_events": [e.to_dict() for e in list(self._event_ring)[-8:]],
            }
