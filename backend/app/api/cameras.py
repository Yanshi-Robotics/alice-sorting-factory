"""CameraHub and VLM overhead station inspection FastAPI routes."""
from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response, StreamingResponse

from app.providers.vision.camera_hub import CameraHub, CameraRole
from app.providers.vision.vlm_inspector import (
    VlmInspectError,
    VlmInspectRequest,
    VlmInventoryService,
)

CAMERAS_LIST_TTL_S = 5.0
WS_CLOSE_HARDWARE_DISCONNECTED = 4000
ROLE_TO_BYTE: dict[CameraRole, int] = {"top": 0, "wrist": 1, "main": 2}
router = APIRouter(prefix="/api", tags=["cameras", "vlm"])
ws_router = APIRouter(tags=["cameras"])


@router.get("/cameras")
async def get_cameras(request: Request) -> dict[str, Any]:
    hub: CameraHub = request.app.state.camera_hub
    store = getattr(request.app.state, "settings_store", None)
    cam_sig = store.get().cameras.model_dump(mode="json") if store is not None else None
    bypass_sig = hub.bypass_roles()
    cache_key = (
        cam_sig,
        bypass_sig,
        hub.has_vla_camera_lease(),
        hub.is_v4l2_allowed("main"),
        hub.active_v4l2_devices(),
    )
    now = time.monotonic()
    cached = getattr(request.app.state, "_cameras_list_cache", None)
    if cached and cached.get("key") == cache_key and (now - float(cached.get("ts", 0.0))) < CAMERAS_LIST_TTL_S:
        return cached["value"]
    result = await asyncio.to_thread(hub.list_cameras)
    request.app.state._cameras_list_cache = {"key": cache_key, "ts": now, "value": result}
    return result


@router.get("/cameras/{role}/snapshot")
async def get_camera_snapshot(role: CameraRole, request: Request) -> Response:
    hub: CameraHub = request.app.state.camera_hub
    if not hub.has_bypass_provider(role) and not hub.is_v4l2_allowed(role):
        raise HTTPException(
            status_code=503,
            detail=f"Camera role '{role}' channel is closed while hardware is disconnected.",
        )
    jpg = await asyncio.to_thread(hub.capture_jpeg, role)
    if jpg is None:
        raise HTTPException(status_code=503, detail=f"Camera role '{role}' offline or in simulation mode.")
    return Response(content=jpg, media_type="image/jpeg")


@router.get("/cameras/{role}/stream")
async def get_camera_stream(role: CameraRole, request: Request) -> StreamingResponse:
    hub: CameraHub = request.app.state.camera_hub
    if not hub.has_bypass_provider(role) and not hub.is_v4l2_allowed(role):
        raise HTTPException(
            status_code=503,
            detail=f"Camera role '{role}' channel is closed while hardware is disconnected.",
        )
    cams = await asyncio.to_thread(hub.list_cameras)
    info = cams["roles"][role]
    if not info["online"] or info["mode"] in ("browser_webrtc", "simulation"):
        raise HTTPException(status_code=503, detail=f"Camera role '{role}' not streamable (mode={info['mode']}).")

    shutdown_ev: asyncio.Event | None = getattr(request.app.state, "shutdown_event", None)

    async def _guarded_mjpeg():
        loop = asyncio.get_running_loop()
        aborted = asyncio.Event()

        def _on_force_close(_reason: str) -> None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(aborted.set)

        token = hub.register_stream_channel(_on_force_close)
        try:
            async for chunk in hub.mjpeg_generator(role, abort_event=aborted):
                if (
                    aborted.is_set()
                    or (shutdown_ev is not None and shutdown_ev.is_set())
                    or await request.is_disconnected()
                ):
                    aborted.set()
                    break
                yield chunk
        finally:
            aborted.set()
            hub.unregister_stream_channel(token)

    return StreamingResponse(_guarded_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


@ws_router.websocket("/ws/cameras")
async def ws_cameras_multiplex(ws: WebSocket, roles: str = "top,wrist,main", fps: int = 12) -> None:
    """Multiplexed binary WebSocket delivering JPEG frames for top/wrist/main cameras.

    Avoids Chromium's 6-connection-per-origin HTTP/1.1 socket-pool exhaustion caused
    by multiple simultaneous MJPEG <img> streams alongside SSE (/api/chat/stream).

    Binary frame format:
      byte 0: role index (0=top, 1=wrist, 2=main)
      bytes 1..N: raw JPEG payload

    Automatically closes (code 4000) and releases all V4L2 handles whenever hardware disconnects
    or the client disconnects.
    """
    hub: CameraHub = ws.app.state.camera_hub
    shutdown_ev: asyncio.Event | None = getattr(ws.app.state, "shutdown_event", None)
    clamped_fps = max(1, min(20, int(fps)))
    requested: list[CameraRole] = []
    for raw in roles.split(","):
        r = raw.strip().lower()
        if r in ROLE_TO_BYTE and r not in requested:
            requested.append(r)  # type: ignore[arg-type]
    if not requested:
        requested = ["top", "wrist", "main"]

    await ws.accept()
    if not any(hub.has_bypass_provider(r) or hub.is_v4l2_allowed(r) for r in requested):
        with contextlib.suppress(Exception):
            await ws.close(code=WS_CLOSE_HARDWARE_DISCONNECTED, reason="hardware_disconnected")
        return

    latest: dict[int, bytes] = {}
    frame_ready = asyncio.Event()
    closed = asyncio.Event()
    force_close_reason: dict[str, str | None] = {"value": None}
    active_producers = {"count": len(requested)}
    loop = asyncio.get_running_loop()

    def _trigger_force_close(reason: str) -> None:
        force_close_reason["value"] = reason
        closed.set()
        frame_ready.set()

    def _on_hub_force_close(reason: str) -> None:
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_trigger_force_close, reason)

    channel_token = hub.register_stream_channel(_on_hub_force_close)

    async def _produce(role: CameraRole) -> None:
        role_idx = ROLE_TO_BYTE[role]
        try:
            async for jpg in hub.iter_jpeg_frames(
                role, fps_override=clamped_fps, quality=78, abort_event=closed
            ):
                if closed.is_set() or (shutdown_ev is not None and shutdown_ev.is_set()):
                    break
                latest[role_idx] = jpg
                frame_ready.set()
        except asyncio.CancelledError:
            raise
        except Exception:
            return
        finally:
            active_producers["count"] = max(0, active_producers["count"] - 1)
            if active_producers["count"] == 0 and not closed.is_set():
                if force_close_reason["value"] is None and not any(
                    hub.has_bypass_provider(r) or hub.is_v4l2_allowed(r) for r in requested
                ):
                    force_close_reason["value"] = "hardware_disconnected"
                closed.set()
                frame_ready.set()

    async def _watch_client() -> None:
        try:
            while not closed.is_set():
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            closed.set()
            frame_ready.set()

    tasks = [asyncio.create_task(_produce(role)) for role in requested]
    watcher = asyncio.create_task(_watch_client())
    try:
        while not closed.is_set() and not (shutdown_ev is not None and shutdown_ev.is_set()):
            try:
                await asyncio.wait_for(frame_ready.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            frame_ready.clear()
            if closed.is_set():
                break
            batch = list(latest.items())
            latest.clear()
            for role_idx, jpg in batch:
                try:
                    await ws.send_bytes(bytes((role_idx,)) + jpg)
                except (WebSocketDisconnect, RuntimeError):
                    closed.set()
                    break
    finally:
        closed.set()
        frame_ready.set()
        watcher.cancel()
        for t in tasks:
            t.cancel()
        with contextlib.suppress(BaseException):
            await asyncio.gather(watcher, *tasks, return_exceptions=True)
        hub.unregister_stream_channel(channel_token)
        if force_close_reason["value"] is not None:
            with contextlib.suppress(Exception):
                await ws.close(
                    code=WS_CLOSE_HARDWARE_DISCONNECTED,
                    reason=str(force_close_reason["value"])[:120],
                )


@router.post("/vlm/inspect")
async def post_vlm_inspect(payload: VlmInspectRequest, request: Request) -> dict[str, Any]:
    svc: VlmInventoryService = request.app.state.vlm_service
    try:
        inventory, meta = await svc.inspect(
            image_b64=payload.image_b64,
            backend_override=payload.backend_override,
            mode="inspect",
        )
    except VlmInspectError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    if payload.update_live_inventory and hasattr(request.app.state, "robot_worker"):
        await request.app.state.robot_worker.set_inventory(inventory)
    return {"ok": True, "inventory": inventory.to_dict(), "meta": meta}
