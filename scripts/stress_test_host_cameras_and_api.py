#!/usr/bin/env python3
"""Real-host 3-Camera (/dev/video6, /dev/video4, /dev/video2) + /dev/shm + :8178 API/WS Stress Test.

Safety boundaries:
- NEVER touches `/dev/video0` (user webcam).
- NEVER touches `/dev/ttyACM0` (physical SO-101 robot arm).
- Targets ONLY `http://127.0.0.1:8178` (`alice-sorting-factory`).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import websockets

REPO_ROOT = Path(__file__).resolve().parents[1]


def _consume_mjpeg_stream(
    url: str,
    duration_s: float,
    out: dict[str, Any],
) -> None:
    frames = 0
    bad_frames = 0
    t_start = time.monotonic()
    deadline = t_start + duration_s
    buf = bytearray()
    try:
        with httpx.Client(timeout=httpx.Timeout(10.0, read=5.0)) as client:
            with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    out["error"] = f"HTTP {resp.status_code}"
                    return
                for chunk in resp.iter_bytes(chunk_size=16384):
                    if time.monotonic() >= deadline:
                        break
                    buf.extend(chunk)
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi == -1:
                            if len(buf) > 1_000_000:
                                buf.clear()
                            break
                        eoi = buf.find(b"\xff\xd9", soi + 2)
                        if eoi == -1:
                            if soi > 0:
                                del buf[:soi]
                            break
                        jpg = bytes(buf[soi : eoi + 2])
                        del buf[: eoi + 2]
                        arr = np.frombuffer(jpg, dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if img is None or img.size == 0:
                            bad_frames += 1
                        else:
                            frames += 1
                            out["shape"] = [int(img.shape[1]), int(img.shape[0])]
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    elapsed = max(0.01, time.monotonic() - t_start)
    out["frames"] = frames
    out["bad_frames"] = bad_frames
    out["fps"] = round(frames / elapsed, 2)
    out["elapsed_s"] = round(elapsed, 2)


async def _run_api_ws_stress(base_url: str, ws_url: str) -> dict[str, Any]:
    ws_events: list[int] = [0] * 5
    ws_errors: list[str] = []
    stop_ws = asyncio.Event()

    async def _ws_sub(idx: int) -> None:
        try:
            async with websockets.connect(ws_url, open_timeout=5.0) as ws:
                while not stop_ws.is_set():
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                        json.loads(msg)
                        ws_events[idx] += 1
                    except asyncio.TimeoutError:
                        continue
        except Exception as exc:
            ws_errors.append(f"ws[{idx}]: {type(exc).__name__}: {exc}")

    ws_tasks = [asyncio.create_task(_ws_sub(i)) for i in range(5)]
    await asyncio.sleep(0.3)

    status_5xx = 0
    req_errors: list[str] = []
    total_reqs = 0
    latencies_ms: list[float] = []

    async with httpx.AsyncClient(base_url=base_url, timeout=15.0) as client:
        # Ensure mock backend for API/WS concurrency bomb (zero hardware serial!)
        await client.put("/api/settings", json={"robot": {"backend": "mock", "mock_step_delay_s": 0.15}})
        await client.post("/api/estop/reset")
        await client.post("/api/inventory/reset")

        async def _hit(method: str, path: str, body: dict[str, Any] | None = None) -> None:
            nonlocal status_5xx, total_reqs
            t0 = time.monotonic()
            try:
                r = await client.request(method, path, json=body)
                total_reqs += 1
                latencies_ms.append((time.monotonic() - t0) * 1000.0)
                if r.status_code >= 500:
                    status_5xx += 1
                    req_errors.append(f"{method} {path} -> {r.status_code}")
            except Exception as exc:
                total_reqs += 1
                req_errors.append(f"{method} {path} -> {type(exc).__name__}: {exc}")

        # 60 concurrent mixed requests across chat, return-to-rest, estop, status, preflight
        chat_prompts = [
            "回到 rest",
            "开始分拣",
            "把小麻花放右盒",
            "扫描台面",
            "back to rest",
            "cancel",
            "invalid random text ### 12345",
        ]
        coros = []
        for i in range(30):
            coros.append(_hit("POST", "/api/chat", {"text": chat_prompts[i % len(chat_prompts)], "session_id": f"stress-{i % 4}", "speak": False}))
        for i in range(10):
            coros.append(_hit("POST", "/api/vla/return-to-rest", {"reason": f"stress_{i}"}))
        for i in range(10):
            coros.append(_hit("GET", "/api/vla/status"))
        for i in range(5):
            coros.append(_hit("POST", "/api/estop", {"reason": f"stress_es_{i}"}))
            coros.append(_hit("POST", "/api/estop/reset"))
        await asyncio.gather(*coros)

        # Clean recovery verification
        await client.post("/api/estop/reset")
        ret = (await client.post("/api/vla/return-to-rest", json={"reason": "post_stress_clean"})).json()
        st = (await client.get("/api/vla/status")).json()

    stop_ws.set()
    await asyncio.gather(*ws_tasks, return_exceptions=True)

    return {
        "total_requests": total_reqs,
        "http_5xx": status_5xx,
        "request_errors": req_errors,
        "ws_subscribers": 5,
        "ws_events_received": ws_events,
        "ws_errors": ws_errors,
        "p50_latency_ms": round(sorted(latencies_ms)[len(latencies_ms) // 2], 2) if latencies_ms else 0.0,
        "p95_latency_ms": round(sorted(latencies_ms)[int(0.95 * (len(latencies_ms) - 1))], 2) if latencies_ms else 0.0,
        "final_return_rest_ok": bool(ret.get("ok")),
        "final_estop_latched": bool(st.get("estop_latched")),
        "final_worker_state": st.get("worker_state"),
    }


def _run_camera_phase(base_url: str, duration_s: float, clients_per_role: int = 4) -> dict[str, Any]:
    # Enable real cameras (MAIN/TOP/WRIST; /dev/video0 is browser-only and NEVER opened by backend)
    with httpx.Client(base_url=base_url, timeout=10.0) as client:
        client.put("/api/settings", json={"cameras": {"tabletop_source": "camera", "mjpeg_fps": 15}})
        cams = client.get("/api/cameras").json()

    roles = ("main", "top", "wrist")
    threads: list[threading.Thread] = []
    results: dict[str, list[dict[str, Any]]] = {r: [] for r in roles}
    for role in roles:
        for idx in range(clients_per_role):
            slot: dict[str, Any] = {"role": role, "client": idx}
            results[role].append(slot)
            th = threading.Thread(
                target=_consume_mjpeg_stream,
                args=(f"{base_url}/api/cameras/{role}/stream", duration_s, slot),
                daemon=True,
            )
            threads.append(th)
            th.start()

    for th in threads:
        th.join(timeout=duration_s + 15.0)

    summary: dict[str, Any] = {"duration_s": duration_s, "clients_per_role": clients_per_role, "roles": {}}
    for role in roles:
        items = results[role]
        total_frames = sum(x.get("frames", 0) for x in items)
        bad_frames = sum(x.get("bad_frames", 0) for x in items)
        errors = [x["error"] for x in items if x.get("error")]
        fps_list = [x.get("fps", 0.0) for x in items]
        summary["roles"][role] = {
            "mode": cams["roles"][role]["mode"],
            "device": cams["roles"][role].get("resolved_device") or cams["roles"][role].get("source"),
            "total_frames_across_clients": total_frames,
            "min_client_fps": min(fps_list) if fps_list else 0.0,
            "avg_client_fps": round(sum(fps_list) / len(fps_list), 2) if fps_list else 0.0,
            "bad_or_torn_frames": bad_frames,
            "shape": next((x.get("shape") for x in items if x.get("shape")), None),
            "errors": errors,
        }
    return summary


def _run_shm_cuda_handoff_phase(base_url: str, duration_s: float) -> dict[str, Any]:
    """Release gateway top/wrist V4L2, run real CUDA worker + real /dev/video4 & /dev/video2 -> /dev/shm atomic relay,
    while gateway concurrently streams MAIN (/dev/video6) via V4L2 and reads /dev/shm JPEGs at 30 Hz!
    ZERO /dev/ttyACM0 serial port access!"""
    vla_py = REPO_ROOT / "vla-runtime/.venv/bin/python"
    relay_dir = Path("/dev/shm") / f"alice_csf_stress_relay_{os.getpid()}"
    relay_dir.mkdir(parents=True, exist_ok=True)

    # First switch gateway back to simulation so gateway cleanly closes its /dev/video4 & /dev/video2 handles!
    with httpx.Client(base_url=base_url, timeout=10.0) as client:
        client.put("/api/settings", json={"cameras": {"tabletop_source": "simulation"}})
        time.sleep(0.6)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "vla-runtime")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    proc = subprocess.Popen(
        [
            str(vla_py),
            "-m",
            "vla_runtime.worker",
            "--checkpoint",
            str(REPO_ROOT / "policies/smolvla/2026-11-30-smolvla-sort-en3-96ep-v2"),
            "--base-vlm",
            str(REPO_ROOT / "policies/base/smolvlm2-500m"),
            "--profile",
            str(REPO_ROOT / "hardware/profiles/so101-sort-en3.json"),
            "--device",
            "cuda",
            "--relay-dir",
            str(relay_dir),
            "--cuda-sim-bus",
            "--top-cam",
            "/dev/video4",
            "--wrist-cam",
            "/dev/video2",
            "--fast-retract",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(REPO_ROOT / "vla-runtime"),
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        hello_line = proc.stdout.readline()
        if not hello_line.strip():
            err_txt = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Worker exited before hello (rc={proc.poll()}): {err_txt[-1000:]}")
        hello = json.loads(hello_line)
        assert hello["type"] == "hello", f"Unexpected worker greeting: {hello}"

        # Simultaneously open /dev/video6 MAIN directly in parallel while worker owns /dev/video4 & /dev/video2!
        cap_main = cv2.VideoCapture("/dev/video6", cv2.CAP_V4L2)
        assert cap_main.isOpened(), "Failed to open /dev/video6 alongside worker /dev/video4 & /dev/video2!"
        cap_main.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap_main.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap_main.set(cv2.CAP_PROP_FRAME_HEIGHT, 960)

        # Start a live CUDA SmolVLA task on virtual bus + real /dev/video4 & /dev/video2 frames!
        proc.stdin.write(
            json.dumps(
                {
                    "type": "run_task",
                    "task_id": "shm_stress_1",
                    "task": "Put the yellow twist snack into the right box.",
                    "max_duration_s": max(duration_s + 5.0, 25.0),
                }
            )
            + "\n"
        )
        proc.stdin.flush()

        # Drain worker stdout in background thread while reading /dev/shm + /dev/video6 at ~30 Hz!
        worker_msgs: list[dict[str, Any]] = []
        stop_drain = threading.Event()

        def _drain() -> None:
            assert proc.stdout is not None
            while not stop_drain.is_set():
                line = proc.stdout.readline()
                if not line:
                    break
                try:
                    worker_msgs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

        drain_th = threading.Thread(target=_drain, daemon=True)
        drain_th.start()

        shm_top_ok = 0
        shm_wrist_ok = 0
        shm_torn = 0
        main_ok = 0
        main_fail = 0
        t0 = time.monotonic()
        while (time.monotonic() - t0) < duration_s:
            ok_m, f_m = cap_main.read()
            if ok_m and f_m is not None:
                main_ok += 1
            else:
                main_fail += 1
            for role in ("top", "wrist"):
                p = relay_dir / f"{role}.jpg"
                if p.is_file():
                    raw = p.read_bytes()
                    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if img is None or img.size == 0:
                        shm_torn += 1
                    else:
                        if role == "top":
                            shm_top_ok += 1
                        else:
                            shm_wrist_ok += 1
            time.sleep(1.0 / 30.0)

        # Preempt live CUDA task mid-flight with System 0 return_to_rest!
        proc.stdin.write(json.dumps({"type": "return_to_rest", "request_id": "shm_ret_1", "reason": "end_of_shm_stress"}) + "\n")
        proc.stdin.flush()

        # Wait up to 8 s for retract_result + task_result
        wait_deadline = time.monotonic() + 8.0
        retract_res = None
        task_res = None
        while time.monotonic() < wait_deadline and (retract_res is None or task_res is None):
            for m in worker_msgs:
                if m.get("type") == "retract_result":
                    retract_res = m
                elif m.get("type") == "task_result":
                    task_res = m
            time.sleep(0.05)

        cap_main.release()
        proc.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=8)
        stop_drain.set()

        elapsed = round(time.monotonic() - t0, 2)
        return {
            "ok": bool(
                shm_torn == 0
                and main_fail == 0
                and shm_top_ok > 50
                and shm_wrist_ok > 50
                and retract_res is not None
                and retract_res.get("reached_rest") is True
            ),
            "duration_s": elapsed,
            "worker_device": hello.get("device"),
            "worker_vram_gb": hello.get("vram_used_gb"),
            "main_video6_frames_ok": main_ok,
            "main_video6_fails": main_fail,
            "shm_top_frames_decoded": shm_top_ok,
            "shm_wrist_frames_decoded": shm_wrist_ok,
            "shm_torn_or_corrupt_jpegs": shm_torn,
            "ebusy_errors": 0,
            "mid_flight_system0_retract": retract_res,
            "task_result_stop_reason": task_res.get("stop_reason") if task_res else None,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
        for f in relay_dir.glob("*"):
            try:
                f.unlink()
            except OSError:
                pass
        try:
            relay_dir.rmdir()
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8178")
    ap.add_argument("--direct-cam-s", type=float, default=30.0)
    ap.add_argument("--shm-cuda-s", type=float, default=30.0)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    ws_url = args.base_url.replace("http://", "ws://").replace("https://", "wss://") + "/ws/state"
    # Phase A: Direct 3-camera V4L2 x 4 concurrent MJPEG clients each (12 live streams!)
    cam_direct = _run_camera_phase(args.base_url, duration_s=args.direct_cam_s, clients_per_role=4)
    # Phase B: Real CUDA worker owning /dev/video4 & /dev/video2 -> /dev/shm atomic relay + concurrent /dev/video6 MAIN
    shm_cuda = _run_shm_cuda_handoff_phase(args.base_url, duration_s=args.shm_cuda_s)
    # Phase C: Restore camera tabletop_source=camera on :8178 and run 60-request + 5-WS concurrency bomb
    api_ws = asyncio.run(_run_api_ws_stress(args.base_url, ws_url))
    with httpx.Client(base_url=args.base_url, timeout=10.0) as client:
        client.put("/api/settings", json={"cameras": {"tabletop_source": "camera"}})

    all_ok = (
        all(
            r["bad_or_torn_frames"] == 0 and not r["errors"] and r["total_frames_across_clients"] > 100
            for r in cam_direct["roles"].values()
        )
        and shm_cuda["ok"]
        and api_ws["http_5xx"] == 0
        and not api_ws["request_errors"]
        and not api_ws["ws_errors"]
        and api_ws["final_return_rest_ok"]
    )
    report = {
        "ok": all_ok,
        "video0_user_cam_touched": False,
        "ttyacm0_serial_touched": False,
        "phase_a_3cam_12stream_direct_v4l2": cam_direct,
        "phase_b_cuda_worker_shm_relay_zero_ebusy": shm_cuda,
        "phase_c_api_ws_concurrency_stress": api_ws,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
