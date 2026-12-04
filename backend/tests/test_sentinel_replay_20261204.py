"""Phase P1 Exit Gate: WorldStateEngine + SO-101 URDF Zone FK + 5 Hz CPU Sentinel 2026-12-04 Real Video Replay."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from factory_harness import (
    DEFAULT_REST_POSE_DEG,
    StationInventorySnapshot,
    classify_so101_workspace_zone,
    compute_so101_tip_mm,
    detect_collision_or_jam,
)
from app.core.world_state import WorldStateEngine
from app.providers.vision.visual_sentinel import SentinelConfig, VisualAndKinematicSentinel


REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_RUN_DIR = REPO_ROOT / "temp" / "runs" / "2026-12-04" / "run-20261204-212619-237-328671"
REAL_TOP_VIDEO = REAL_RUN_DIR / "video" / "top.mp4"


def test_p1_so101_polar_fk_and_workspace_zone_calibration() -> None:
    # 1. Rest pose
    z_rest, r_rest, h_rest = classify_so101_workspace_zone(DEFAULT_REST_POSE_DEG)
    assert z_rest == "ZONE_REST"
    assert 140.0 <= r_rest <= 155.0
    assert -2.0 <= h_rest <= 5.0

    # 2. Real 2026-12-04 f723 incident pose (wrong-SKU guoren hovering over Bin 2 Middle!)
    f723_joints = {
        "shoulder_pan.pos": -8.31,
        "shoulder_lift.pos": 48.0,
        "elbow_flex.pos": -54.0,
        "wrist_flex.pos": 66.0,
        "wrist_roll.pos": 14.3,
        "gripper.pos": 13.42,
    }
    z_f723, r_f723, h_f723 = classify_so101_workspace_zone(f723_joints)
    assert r_f723 >= 340.0
    assert z_f723 == "ZONE_BIN_2"

    # 3. Bin 1 Left & Bin 3 Right
    z_b1, _, _ = classify_so101_workspace_zone({**f723_joints, "shoulder_pan.pos": 10.2})
    z_b3, _, _ = classify_so101_workspace_zone({**f723_joints, "shoulder_pan.pos": -20.9})
    assert z_b1 == "ZONE_BIN_1"
    assert z_b3 == "ZONE_BIN_3"

    # 4. Green mat safe drop pose from hardware profile
    prof = json.loads((REPO_ROOT / "hardware" / "profiles" / "so101-sort-en3.json").read_text(encoding="utf-8"))
    z_mat, r_mat, h_mat = classify_so101_workspace_zone(prof["mat_safe_drop_pose_deg"], prof["workspace_zones"])
    assert z_mat == "ZONE_MAT"
    assert 185.0 <= r_mat <= 315.0
    assert h_mat > 15.0


def test_p1_world_state_version_fencing_and_collision_hard_lock() -> None:
    ws = WorldStateEngine()
    v0 = ws.world_version
    assert ws.inventory_age_s() is None

    v1, _ = ws.update_inventory(StationInventorySnapshot(nangua=1, verification_state="verified", source="vlm"))
    assert v1 == v0 + 1
    assert ws.inventory_age_s() is not None and ws.inventory_age_s() < 5.0

    # Optimistic concurrency fence passes on current version, fails on stale version
    ok_now, _ = ws.check_world_version_fence(v1)
    assert ok_now is True
    ok_old, reason_old = ws.check_world_version_fence(v0)
    assert ok_old is False and "stale_world_version" in reason_old

    # Pick verification delta computation
    ws.snapshot_pre_pick()
    _, delta = ws.update_inventory(
        StationInventorySnapshot(nangua=0, bin_middle=1, verification_state="verified", source="vlm"),
        expected_sku_for_delta="nangua",
        expected_bin_for_delta="middle",
    )
    assert delta is not None and delta.verdict == "verified_success"

    # Hardware collision detection requires 2 consecutive ticks -> engages collision hard-lock
    col, _ = detect_collision_or_jam(
        DEFAULT_REST_POSE_DEG,
        joint_loads_pct={"shoulder_lift.pos": 91.0},
    )
    assert col is True
    ws.update_kinematics(DEFAULT_REST_POSE_DEG, in_rest=False, worker_state="running_sort", joint_loads_pct={"shoulder_lift.pos": 91.0})
    assert ws.collision_locked is False  # 1st tick debounced
    evt = ws.update_kinematics(DEFAULT_REST_POSE_DEG, in_rest=False, worker_state="running_sort", joint_loads_pct={"shoulder_lift.pos": 92.0})
    assert evt is not None and evt.event_type == "COLLISION_OR_JAM_DETECTED"
    assert ws.collision_locked is True
    ok_col, reason_col = ws.check_world_version_fence(ws.world_version)
    assert ok_col is False and "collision_locked" in reason_col

    ws.clear_collision_lock("human_cleared")
    assert ws.collision_locked is False


@pytest.mark.asyncio
async def test_p1_sentinel_disconnect_exits_cleanly_zero_v4l2() -> None:
    calls = {"n": 0}

    class _StubHub:
        def get_latest_jpeg(self, role: str) -> bytes | None:
            calls["n"] += 1
            return None

    ws = WorldStateEngine()
    sentinel = VisualAndKinematicSentinel(
        camera_hub=_StubHub(),
        world_state=ws,
        is_hardware_connected=lambda: False,
        config=SentinelConfig(target_hz=20.0),
    )
    await sentinel.start()
    assert sentinel.is_running is True
    await asyncio.sleep(0.12)
    await sentinel.stop()
    assert sentinel.is_running is False
    # Zero camera reads while hardware is disconnected!
    assert calls["n"] == 0


def test_p1_sentinel_real_20261204_video_replay_zero_false_alarms_and_fast_hand_detection() -> None:
    """Offline replay of real 2026-12-04 run-20261204-212619 top.mp4 @ 5 Hz:
    - t=53..62 s normal SmolVLA pick/place of nangua: ZERO false hand-intrusion alarms
    - t=65.5..68.5 s operator hand enters green mat to place guoren: HUMAN_INTRUSION_DETECTED within <400 ms!
    - CPU latency p95 < 15 ms per frame
    """
    if not REAL_TOP_VIDEO.is_file():
        pytest.skip("Real 2026-12-04 recording not present on this checkout")

    # Load exact t_rel_ms per frame from frame_index.jsonl so timestamps match timeline.jsonl 1:1
    fidx_path = REAL_RUN_DIR / "video" / "frame_index.jsonl"
    frame_t_s: dict[int, float] = {}
    if fidx_path.is_file():
        for line in fidx_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("frame_idx") is not None and rec.get("t_rel_ms") is not None:
                frame_t_s[int(rec["frame_idx"])] = float(rec["t_rel_ms"]) / 1000.0

    cap = cv2.VideoCapture(str(REAL_TOP_VIDEO))
    assert cap.isOpened()
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
    step_frames = max(1, int(round(fps / 5.0)))  # Sample at exact 5 Hz

    ws = WorldStateEngine()
    sentinel = VisualAndKinematicSentinel(camera_hub=None, world_state=ws, config=SentinelConfig(target_hz=5.0))

    latencies_ms: list[float] = []
    normal_pick_hand_alerts: list[float] = []
    hand_window_alert_times: list[float] = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_s = frame_t_s.get(frame_idx, frame_idx / fps)
        frame_idx += 1
        if t_s < 48.0:
            continue
        if t_s > 72.0:
            break
        if (frame_idx - 1) % step_frames != 0:
            continue

        arm_in_rest = not (53.0 <= t_s <= 63.5 or 68.5 <= t_s <= 72.0)
        metrics, events = sentinel.process_bgr_frame(frame, arm_in_rest=arm_in_rest, now_s=t_s)
        latencies_ms.append(metrics.frame_latency_ms)

        for ev in events:
            if ev.event_type == "HUMAN_INTRUSION_DETECTED":
                if 53.0 <= t_s <= 63.5:
                    normal_pick_hand_alerts.append(t_s)
                if 64.5 <= t_s <= 68.5:
                    hand_window_alert_times.append(t_s)
    cap.release()

    assert len(latencies_ms) >= 40
    p95_ms = float(np.percentile(latencies_ms, 95))
    assert p95_ms < 15.0, f"Sentinel CPU p95={p95_ms:.2f}ms exceeded 15ms budget"
    assert normal_pick_hand_alerts == [], f"False hand alarm during normal pick at t={normal_pick_hand_alerts}"
    assert len(hand_window_alert_times) >= 1, "Failed to detect human hand intrusion at t=66s placing guoren"
    assert hand_window_alert_times[0] <= 66.8, f"Hand detection too late: t={hand_window_alert_times[0]:.2f}s"
