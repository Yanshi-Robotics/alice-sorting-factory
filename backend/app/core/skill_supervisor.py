"""Non-blocking SkillSupervisor for Alice Sorting Factory v2.0.0.

Supervises System-1 (30 Hz native LeRobot VLA) concurrently from System-2 without adding
latency to the 30 Hz servo loop:
- 10 Hz kinematic & sentinel watchdog (WorldStateEngine SSOT)
- 0.5-1.0 Hz adaptive visual supervision tick hook (Tier 2B)
- L1 Collision/Jam hard-lock: NEVER auto-open jaws or auto-move; emit `human_help_required`
- L2 Non-collision anomaly (wrong SKU, hand intrusion, wrong-bin heading): <35 ms soft hold +
  3-signal gripper-loaded check (pre-hold stall gap, STS3215 Present_Load/Current, WRIST VLM) +
  zone-aware `release_mode` recommendation (`none` / `open_and_lift` / `carry_to_mat_and_release`).
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from factory_harness import ActiveSkillState, AnomalyClass, WorkspaceZone
from app.core.world_state import WorldStateEngine
from app.infra.settings import get_safety_level_preset
from app.providers.vision.adaptive_supervisor import (
    AdaptiveVisualRateController,
    SupervisionTickResult,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GripperLoadEstimate:
    loaded: bool
    confidence: float
    pre_hold_stall_deg: float
    load_raw: float | None
    current_raw: float | None
    vlm_gripper_loaded: bool | None
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "loaded": self.loaded,
            "confidence": round(self.confidence, 3),
            "pre_hold_stall_deg": round(self.pre_hold_stall_deg, 2),
            "load_raw": self.load_raw,
            "current_raw": self.current_raw,
            "vlm_gripper_loaded": self.vlm_gripper_loaded,
            "reasons": list(self.reasons),
        }


def estimate_gripper_loaded(
    *,
    pre_hold_stall_deg: float = 0.0,
    hold_joint_loads: dict[str, dict[str, float]] | None = None,
    vlm_gripper_loaded: bool | None = None,
    present_gripper_deg: float | None = None,
    stall_threshold_deg: float = 6.0,
    load_threshold: float = 180.0,
    current_threshold: float = 120.0,
) -> GripperLoadEstimate:
    """Fuse 3 orthogonal physical/visual signals to detect whether SO-101 jaws hold a snack pouch."""
    grip_info = (hold_joint_loads or {}).get("gripper.pos") or {}
    load_raw = float(grip_info["load"]) if "load" in grip_info and grip_info["load"] is not None else None
    current_raw = float(grip_info["current"]) if "current" in grip_info and grip_info["current"] is not None else None

    score = 0.0
    reasons: list[str] = []

    if pre_hold_stall_deg >= stall_threshold_deg:
        score += 0.55
        reasons.append(f"pre_hold_stall={pre_hold_stall_deg:.1f}deg>={stall_threshold_deg:.1f}deg")

    if (load_raw is not None and load_raw >= load_threshold) or (
        current_raw is not None and current_raw >= current_threshold
    ):
        score += 0.35
        reasons.append(f"sts3215_hold(load={load_raw},current={current_raw})")

    if vlm_gripper_loaded is True:
        score += 0.45
        reasons.append("wrist_vlm_confirmed_loaded")
    elif vlm_gripper_loaded is False:
        score -= 0.25
        reasons.append("wrist_vlm_empty")

    # Conservative fallback: if jaws are partially propped open (12..48 deg) with no negative VLM signal
    if score < 0.45 and vlm_gripper_loaded is None and present_gripper_deg is not None:
        if 14.0 <= present_gripper_deg <= 48.0 and pre_hold_stall_deg >= 3.5:
            score += 0.30
            reasons.append(f"mid_jaw_angle={present_gripper_deg:.1f}deg")

    loaded = score >= 0.45
    conf = max(0.05, min(0.99, abs(score) if loaded else (1.0 - max(0.0, score))))
    return GripperLoadEstimate(
        loaded=loaded,
        confidence=conf,
        pre_hold_stall_deg=float(pre_hold_stall_deg),
        load_raw=load_raw,
        current_raw=current_raw,
        vlm_gripper_loaded=vlm_gripper_loaded,
        reasons=tuple(reasons),
    )


def decide_safe_release_mode(
    *,
    anomaly_class: AnomalyClass,
    gripper_loaded: bool,
    workspace_zone: WorkspaceZone,
    hand_present: bool = False,
) -> tuple[str, str]:
    """Return `(recommended_action_or_release_mode, explanation_zh)` following L0/L1/L2 safety contract."""
    if anomaly_class == "COLLISION_OR_JAM":
        return (
            "collision_hard_lock",
            "检测到物理碰撞或机械卡阻（COLLISION_OR_JAM）：已原地锁止全部关节（绝不自动松爪或自动回位），请立即呼叫人工协助（human help）。",
        )
    if not gripper_loaded:
        return (
            "none",
            "夹爪空载（3 信号联合判定无夹持物料），可直接执行防刮板安全回 Rest（release_mode='none'）。",
        )
    if workspace_zone == "ZONE_MAT":
        if hand_present:
            return (
                "wait_hand_then_open_and_lift",
                "夹爪持物且位于绿垫上方，但检测到手部在工作区内：保持原地安全悬停等待手部离开，切勿盲目松爪。",
            )
        return (
            "open_and_lift",
            "夹爪持物且位于绿垫安全区（ZONE_MAT）：降低至安全高度后张开至 62° 保持 400 ms 并保持张开抬升回 Rest（零二次夹回）。",
        )
    return (
        "carry_to_mat_and_release",
        f"夹爪持物且位于非绿垫区（{workspace_zone}）：禁止在料仓上方直接丢落，先闭爪高抬至 z>=+180 mm 越过仓壁移回绿垫中心，再降高松爪回 Rest。",
    )


class SkillSupervisor:
    """Async concurrent System-2 supervisor watching a running System-1 VLA skill."""

    def __init__(
        self,
        *,
        robot_worker: Any,
        world_state: WorldStateEngine,
        settings_store: Any,
        adaptive_supervisor: AdaptiveVisualRateController | None = None,
        event_bus: Any | None = None,
        monitor_hz: float = 10.0,
    ) -> None:
        self._robot_worker = robot_worker
        self._world_state = world_state
        self._settings_store = settings_store
        self._adaptive = adaptive_supervisor or AdaptiveVisualRateController()
        self._event_bus = event_bus
        self._monitor_period_s = 1.0 / max(2.0, min(30.0, float(monitor_hz)))

    async def execute_supervised_pick(
        self,
        *,
        sku_id: str,
        target_bin: str,
        max_duration_s: float | None = None,
        reason: str = "",
        visual_supervise_fn: Callable[[dict[str, Any]], Awaitable[SupervisionTickResult | None]] | None = None,
        on_supervision_tick: Callable[[SupervisionTickResult], Awaitable[None]] | None = None,
        auto_safe_release_on_anomaly: bool = False,
    ) -> dict[str, Any]:
        """Run `execute_single_vla_pick` concurrently with 10 Hz safety watchdog & 0.5-1.0 Hz visual ticks."""
        skill_id = f"skill-{int(time.monotonic() * 1000)}"
        init_snap = self._world_state.snapshot_dict()
        self._world_state.set_active_skill(
            ActiveSkillState(
                active=True,
                skill_id=skill_id,
                sku_id=sku_id,
                phase="vla_run",
                workspace_zone=init_snap.get("workspace_zone") or "ZONE_REST",
                tip_r_mm=float(init_snap.get("tip_r_mm") or 0.0),
                tip_z_mm=float(init_snap.get("tip_z_mm") or 0.0),
            )
        )
        t0 = time.monotonic()
        supervision_ticks: list[dict[str, Any]] = []
        supervision_errors: list[str] = []
        triggered_anomaly: AnomalyClass = "none"
        supervision_action: str = "none"
        human_help_required: bool = False
        last_vlm_grip: bool | None = None
        wrong_sku_streak: int = 0
        hold_result: dict[str, Any] | None = None
        retract_result: dict[str, Any] | None = None
        gripper_est: GripperLoadEstimate | None = None
        recommended_release_mode: str = "none"
        safety_explanation: str = ""

        pick_task = asyncio.create_task(
            self._robot_worker.execute_single_vla_pick(
                sku_id,
                max_duration_s=max_duration_s,
                reason=reason,
            )
        )
        vlm_task: asyncio.Task[SupervisionTickResult | None] | None = None

        try:
            while not pick_task.done():
                settings = self._settings_store.get()
                snap = self._world_state.snapshot_dict()
                hand_present = bool(snap.get("hand_present"))
                collision_locked = bool(snap.get("collision_hard_locked"))

                # 1. L1 Collision / Jam Hard-Lock (highest non-E-Stop priority: NEVER release jaws!)
                if collision_locked:
                    triggered_anomaly = "COLLISION_OR_JAM"
                    supervision_action = "collision_hard_lock"
                    human_help_required = True
                    recommended_release_mode, safety_explanation = decide_safe_release_mode(
                        anomaly_class="COLLISION_OR_JAM",
                        gripper_loaded=True,
                        workspace_zone=snap.get("workspace_zone") or "ZONE_TRANSIT",
                        hand_present=hand_present,
                    )
                    if hasattr(self._robot_worker, "pause_arm_hold"):
                        hold_result = await self._robot_worker.pause_arm_hold(reason="collision_or_jam_hard_lock")
                    elif hasattr(self._robot_worker, "abort_active_vla_task"):
                        hold_result = await self._robot_worker.abort_active_vla_task(reason="collision_or_jam_hard_lock")
                    if self._event_bus is not None:
                        pub = getattr(self._event_bus, "publish_nowait", None)
                        if callable(pub):
                            pub(
                                {
                                    "type": "human_help_required",
                                    "anomaly_class": "COLLISION_OR_JAM",
                                    "skill_id": skill_id,
                                    "sku_id": sku_id,
                                    "workspace_zone": snap.get("workspace_zone"),
                                    "message": safety_explanation,
                                }
                            )
                    break

                # 2. Tier 2A Hand Intrusion during active motion (calibrated by system2.safety_level)
                s2_cfg = getattr(settings, "system2", None)
                safety_level = str(getattr(s2_cfg, "safety_level", "balanced") or "balanced")
                safety_preset = get_safety_level_preset(safety_level)
                if safety_level == "relaxed":
                    intrusion_policy = "warn_only"
                elif safety_level == "paranoid":
                    intrusion_policy = "estop"
                else:
                    intrusion_policy = str(getattr(s2_cfg, "human_intrusion_action", safety_preset["hand_action"]))
                if hand_present and intrusion_policy != "warn_only":
                    triggered_anomaly = "HAND_INTRUSION"
                    if intrusion_policy == "estop":
                        supervision_action = "estop_latched"
                        if hasattr(self._robot_worker, "trigger_estop"):
                            hold_result = await self._robot_worker.trigger_estop(reason="sentinel_hand_intrusion")
                    else:
                        supervision_action = "pause_hold_hand_intrusion"
                        if hasattr(self._robot_worker, "pause_arm_hold"):
                            hold_result = await self._robot_worker.pause_arm_hold(reason="sentinel_hand_intrusion")
                        elif hasattr(self._robot_worker, "abort_active_vla_task"):
                            hold_result = await self._robot_worker.abort_active_vla_task(reason="sentinel_hand_intrusion")
                    break

                # 3. Tier 2B Adaptive 0.5-1.0 Hz Visual Supervision tick — CONCURRENT non-blocking task
                #    so 10 Hz L1 collision & Tier 2A hand checks NEVER stall behind VLM HTTP latency!
                if vlm_task is not None and vlm_task.done():
                    tick_res: SupervisionTickResult | None = None
                    try:
                        tick_res = vlm_task.result()
                    except asyncio.CancelledError:
                        tick_res = None
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        supervision_errors.append(err_msg)
                        logger.warning("[SkillSupervisor] visual_supervise_fn failed: %s", err_msg)
                    finally:
                        vlm_task = None

                    if tick_res is not None:
                        self._adaptive.record_tick(
                            provider=tick_res.provider,
                            model=tick_res.model,
                            tier=tick_res.tier,
                            latency_ms=tick_res.latency_ms,
                        )
                        supervision_ticks.append(tick_res.to_dict())
                        if tick_res.gripper_loaded is not None:
                            last_vlm_grip = tick_res.gripper_loaded
                        if on_supervision_tick is not None:
                            try:
                                await on_supervision_tick(tick_res)
                            except Exception as cb_exc:
                                logger.warning("[SkillSupervisor] on_supervision_tick failed: %s", cb_exc)

                        anom_up = str(tick_res.anomaly_class or "none").strip()
                        anom_norm = "none" if anom_up.lower() == "none" else anom_up.upper()
                        if anom_norm == "COLLISION_OR_JAM":
                            self._world_state.trigger_collision_lock(
                                tick_res.summary or "vlm_confirmed_collision_or_jam",
                                payload=tick_res.to_dict(),
                            )
                            continue  # Next 10 Hz iteration immediately enforces hard-lock!

                        allowed_vlm_stops = set(safety_preset.get("vlm_stop_anomalies") or ())
                        if anom_norm == "WRONG_SKU_GRASPED":
                            wrong_sku_streak += 1
                        else:
                            wrong_sku_streak = 0

                        if anom_norm in allowed_vlm_stops and anom_norm != "COLLISION_OR_JAM":
                            if anom_norm == "WRONG_SKU_GRASPED":
                                needed_frames = max(1, int(safety_preset.get("wrong_sku_confirm_frames", 2)))
                                if wrong_sku_streak < needed_frames:
                                    logger.info(
                                        "[SkillSupervisor] Transient WRONG_SKU_GRASPED (%d/%d frames under %s) — awaiting confirmation",
                                        wrong_sku_streak,
                                        needed_frames,
                                        safety_level,
                                    )
                                    continue
                            triggered_anomaly = anom_norm  # type: ignore[assignment]
                            if safety_level == "paranoid" and anom_norm == "HAND_INTRUSION" and hasattr(self._robot_worker, "trigger_estop"):
                                supervision_action = "estop_latched"
                                hold_result = await self._robot_worker.trigger_estop(reason=f"vlm_anomaly:{anom_norm}")
                            else:
                                supervision_action = f"pause_hold_{anom_norm.lower()}"
                                if hasattr(self._robot_worker, "pause_arm_hold"):
                                    hold_result = await self._robot_worker.pause_arm_hold(
                                        reason=f"vlm_anomaly:{anom_norm}"
                                    )
                                elif hasattr(self._robot_worker, "abort_active_vla_task"):
                                    hold_result = await self._robot_worker.abort_active_vla_task(
                                        reason=f"vlm_anomaly:{anom_norm}"
                                    )
                            break

                if visual_supervise_fn is not None and vlm_task is None:
                    should_run, _target_hz = self._adaptive.should_sample("active_motion")
                    if should_run:
                        tick_ctx = {
                            "skill_id": skill_id,
                            "sku_id": sku_id,
                            "target_bin": target_bin,
                            "elapsed_s": round(time.monotonic() - t0, 2),
                            "world_version": int(snap.get("world_version") or 0),
                            "world_snapshot": snap,
                        }
                        vlm_task = asyncio.create_task(visual_supervise_fn(tick_ctx))

                wait_targets: list[Any] = [asyncio.shield(pick_task)]
                if vlm_task is not None and not vlm_task.done():
                    wait_targets.append(asyncio.shield(vlm_task))
                done_set, _ = await asyncio.wait(
                    wait_targets,
                    timeout=self._monitor_period_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                _ = done_set

            # Collect rollout result cleanly (bounded wait if preempted)
            try:
                raw_res = await asyncio.wait_for(pick_task, timeout=3.0)
            except asyncio.TimeoutError:
                pick_task.cancel()
                raw_res = {
                    "ok": False,
                    "sku_id": sku_id,
                    "target_bin": target_bin,
                    "stop_reason": supervision_action or "supervisor_preempted",
                    "in_rest_envelope": False,
                }
        finally:
            if vlm_task is not None and not vlm_task.done():
                vlm_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await vlm_task
            self._world_state.set_active_skill(
                ActiveSkillState(
                    active=False,
                    skill_id=skill_id,
                    sku_id=sku_id,
                    phase="completed" if triggered_anomaly == "none" else f"anomaly:{triggered_anomaly}",
                )
            )
            with contextlib.suppress(Exception):
                self._world_state.emit_event(
                    event_type="SKILL_FINISHED",
                    detail=f"Skill {sku_id} finished ({supervision_action if triggered_anomaly != 'none' else 'completed'})",
                    anomaly_class=triggered_anomaly,
                    payload={"skill_id": skill_id, "sku_id": sku_id, "anomaly_class": triggered_anomaly},
                    bump_version=False,
                )

        snap_after = self._world_state.snapshot_dict()
        zone_after: WorkspaceZone = snap_after.get("workspace_zone") or "ZONE_TRANSIT"

        # If interrupted by an anomaly, run 3-signal gripper-loaded check & zone-aware release decision
        if triggered_anomaly != "none":
            ev_src = hold_result if isinstance(hold_result, dict) else {}
            if not ev_src and isinstance(raw_res, dict):
                ev_src = raw_res
            pre_stall = float(
                ev_src.get("pre_hold_gripper_stall_deg")
                or (raw_res.get("pre_hold_gripper_stall_deg") if isinstance(raw_res, dict) else 0.0)
                or 0.0
            )
            hold_loads = ev_src.get("hold_joint_loads") or (
                raw_res.get("hold_joint_loads") if isinstance(raw_res, dict) else None
            )
            joints_after = snap_after.get("joints_deg") or {}
            pres_grip = float(joints_after["gripper.pos"]) if "gripper.pos" in joints_after else None
            gripper_est = estimate_gripper_loaded(
                pre_hold_stall_deg=pre_stall,
                hold_joint_loads=hold_loads if isinstance(hold_loads, dict) else None,
                vlm_gripper_loaded=last_vlm_grip,
                present_gripper_deg=pres_grip,
            )
            recommended_release_mode, safety_explanation = decide_safe_release_mode(
                anomaly_class=triggered_anomaly,
                gripper_loaded=gripper_est.loaded,
                workspace_zone=zone_after,
                hand_present=bool(snap_after.get("hand_present")),
            )

            if (
                auto_safe_release_on_anomaly
                and triggered_anomaly != "COLLISION_OR_JAM"
                and recommended_release_mode in ("none", "open_and_lift", "carry_to_mat_and_release")
                and hasattr(self._robot_worker, "trigger_return_to_rest")
            ):
                retract_result = await self._robot_worker.trigger_return_to_rest(
                    reason=f"supervised_safe_release:{triggered_anomaly}",
                    release_mode=recommended_release_mode,
                )

        enriched = dict(raw_res) if isinstance(raw_res, dict) else {"ok": False}
        enriched["supervision_ticks"] = supervision_ticks
        enriched["supervision_tick_count"] = len(supervision_ticks)
        if supervision_errors:
            enriched["supervision_errors"] = supervision_errors
        enriched["supervision_action"] = supervision_action
        enriched["anomaly_class"] = triggered_anomaly
        enriched["human_help_required"] = human_help_required
        enriched["workspace_zone_after"] = zone_after
        enriched["world_version_after"] = int(snap_after.get("world_version") or 0)
        if gripper_est is not None:
            enriched["gripper_estimate"] = gripper_est.to_dict()
            enriched["recommended_release_mode"] = recommended_release_mode
            enriched["safety_explanation"] = safety_explanation
        if retract_result is not None:
            enriched["auto_retract_result"] = retract_result
        if triggered_anomaly != "none":
            enriched["ok"] = False
            enriched["stop_reason"] = supervision_action
            if safety_explanation and not enriched.get("message"):
                enriched["message"] = safety_explanation
        return enriched
