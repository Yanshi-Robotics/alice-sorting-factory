"""Composition root for alice-sorting-factory (:8178 unified single-process / :8179 dev HMR)."""
from __future__ import annotations

import asyncio
import json
import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from factory_harness import load_station_profile

from app.api.cameras import router as cameras_router, ws_router as cameras_ws_router
from app.api.routes import router as core_router
from app.api.vla import router as vla_router
from app.core.conversation_hub import UnifiedConversationHub
from app.core.debug_tracer import DebugTraceLedger
from app.core.event_bus import EventBus
from app.core.harness_runtime import FactoryHarnessRuntime, ProactiveHostEngine
from app.core.run_recorder import RunRecorder
from app.core.skill_supervisor import SkillSupervisor
from app.core.station_agent_bridge import StationAgentBridge
from app.core.tool_executor import ToolExecutor
from app.core.world_state import WorldStateEngine
from app.domains.factory.domain import register_factory_tools
from app.infra.settings import DEFAULT_MODELS_DIR, DEFAULT_SETTINGS_PATH, SettingsStore, resolve_repo_path
from app.providers.llm.openai_compat import OpenAICompatLLMProvider
from app.providers.speech.local_sherpa import LocalSpeechEngine
from app.providers.speech.openai_realtime import DEFAULT_REALTIME_MAX_SESSION_S, default_upstream_connector
from app.providers.system2_router import System2ProviderRouter
from app.providers.vision.adaptive_supervisor import AdaptiveVisualRateController
from app.providers.vision.camera_hub import CameraHub
from app.providers.vision.visual_sentinel import VisualAndKinematicSentinel
from app.providers.vision.vlm_inspector import VlmInventoryService
from app.robotics.supervisor import VlaSupervisorManager

__version__ = "2.0.1"
DEFAULT_FRONTEND_DIST_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"

mimetypes.add_type("model/gltf-binary", ".vrm")
mimetypes.add_type("model/gltf-binary", ".vrma")
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/javascript", ".mjs")


def _normalize_ui_mode(raw: str | None) -> Literal["3d-factory", "naive"]:
    val = (raw or "3d-factory").strip().lower()
    return "naive" if val == "naive" else "3d-factory"


def _render_spa_index(index_html: Path, default_ui_mode: Literal["3d-factory", "naive"]) -> HTMLResponse:
    raw = index_html.read_text(encoding="utf-8")
    boot_script = f"<script>window.__ALICE_BOOT_MODE__={json.dumps(default_ui_mode)};</script>"
    if "</head>" in raw:
        html = raw.replace("</head>", f"  {boot_script}\n  </head>", 1)
    else:
        html = f"{boot_script}\n{raw}"
    return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})


def _mount_frontend_spa(
    app: FastAPI,
    dist_dir: Path,
    default_ui_mode: Literal["3d-factory", "naive"] = "3d-factory",
) -> None:
    resolved_root = dist_dir.resolve()
    index_html = resolved_root / "index.html"
    if not index_html.is_file():
        return

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    async def serve_spa_root() -> HTMLResponse:
        return _render_spa_index(index_html, default_ui_mode)

    @app.api_route("/{full_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def serve_spa_asset(full_path: str) -> Any:
        if full_path.startswith(("api/", "ws/")) or full_path in ("api", "ws"):
            raise HTTPException(status_code=404, detail="Not Found")
        candidate = (resolved_root / full_path).resolve()
        try:
            candidate.relative_to(resolved_root)
        except ValueError:
            raise HTTPException(status_code=404, detail="Not Found") from None
        if candidate.is_file():
            media_type, _ = mimetypes.guess_type(str(candidate))
            return FileResponse(candidate, media_type=media_type)
        if "." in Path(full_path).name:
            raise HTTPException(status_code=404, detail="Asset not found")
        return _render_spa_index(index_html, default_ui_mode)


def create_app(
    *,
    settings_path: Path | None = None,
    models_dir: Path | None = None,
    runs_dir: Path | None = None,
    http_client_factory: Any = httpx.AsyncClient,
    realtime_upstream_connector: Any = default_upstream_connector,
    frontend_dist_dir: Path | None = None,
    serve_frontend: bool = True,
    client_disconnect_grace_s: float = 3.0,
    default_ui_mode: Literal["3d-factory", "naive"] | None = None,
) -> FastAPI:
    shutdown_event = asyncio.Event()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ws_engine: WorldStateEngine | None = getattr(_app.state, "world_state", None)
        if ws_engine is not None:
            ws_engine.bind_event_loop(asyncio.get_running_loop())
        sentinel: VisualAndKinematicSentinel | None = getattr(_app.state, "visual_sentinel", None)
        if sentinel is not None:
            await sentinel.start()
        yield
        shutdown_event.set()
        if sentinel is not None:
            await sentinel.stop()
        bridge: StationAgentBridge | None = getattr(_app.state, "station_bridge", None)
        if bridge is not None:
            await bridge.aclose()
        rec: RunRecorder | None = getattr(_app.state, "run_recorder", None)
        if rec is not None:
            await asyncio.to_thread(rec.stop_run, reason="gateway_shutdown", wait_composite=False)
        mgr: VlaSupervisorManager | None = getattr(_app.state, "robot_worker", None)
        if mgr is not None:
            await mgr.disconnect_vla_worker(reason="gateway_shutdown")
        cam_hub: CameraHub | None = getattr(_app.state, "camera_hub", None)
        if cam_hub is not None:
            await asyncio.to_thread(cam_hub.close_all_channels, "gateway_shutdown")

    app = FastAPI(
        title="Alice Sorting Factory — Unified Local Gateway",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8178",
            "http://localhost:8178",
            "http://127.0.0.1:8179",
            "http://localhost:8179",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    settings_store = SettingsStore(settings_path)
    init_settings = settings_store.get()
    station_profile = load_station_profile(resolve_repo_path(init_settings.robot.profile_path))
    resolved_models_dir = models_dir or DEFAULT_MODELS_DIR
    event_bus = EventBus()
    trace_persist_path = ((settings_path or DEFAULT_SETTINGS_PATH).parent) / "debug_traces.jsonl"
    debug_tracer = DebugTraceLedger(max_entries=1000, reload_limit=500, event_bus=event_bus, persist_path=trace_persist_path)
    camera_hub = CameraHub(settings_store)

    resolved_runs_dir = runs_dir or ((settings_path.parent / "runs") if settings_path is not None else None)
    run_recorder = RunRecorder(
        settings_store,
        camera_hub=camera_hub,
        runs_root=resolved_runs_dir,
        event_bus=event_bus,
    )
    world_state = WorldStateEngine(
        event_bus=event_bus,
        run_recorder=run_recorder,
        settings_store=settings_store,
    )
    harness = FactoryHarnessRuntime(
        station_profile=station_profile,
        run_recorder=run_recorder,
        world_state=world_state,
    )

    system2_router = System2ProviderRouter()
    vlm_service = VlmInventoryService(
        settings_store,
        camera_hub,
        client_factory=http_client_factory,
        debug_tracer=debug_tracer,
        run_recorder=run_recorder,
        station_profile=station_profile,
        system2_router=system2_router,
    )
    rollout_log_dir = (settings_path.parent / "rollout_logs") if settings_path is not None else None
    robot_worker = VlaSupervisorManager(
        settings_store,
        camera_hub=camera_hub,
        event_bus=event_bus,
        debug_tracer=debug_tracer,
        rollout_log_dir=rollout_log_dir,
        client_disconnect_grace_s=client_disconnect_grace_s,
    )
    robot_worker.set_run_recorder(run_recorder)
    robot_worker.set_world_state(world_state)
    visual_sentinel = VisualAndKinematicSentinel(
        camera_hub=camera_hub,
        world_state=world_state,
        is_hardware_connected=robot_worker.is_hardware_connected,
        is_arm_in_rest=lambda: bool(robot_worker.get_arm_pose_status().get("in_rest_envelope", True)),
        settings_store=settings_store,
    )
    camera_hub.set_v4l2_access_guard(lambda _role: robot_worker.is_hardware_connected())
    vlm_service.set_vla_loaded_checker(robot_worker.is_hardware_connected)
    robot_worker.set_vlm_service(vlm_service)
    speech_engine = LocalSpeechEngine(models_dir=resolved_models_dir)
    llm_provider = OpenAICompatLLMProvider(client_factory=http_client_factory)
    adaptive_supervisor = AdaptiveVisualRateController(
        active_hz=init_settings.system2.vlm_supervise_active_hz,
        watch_hz=init_settings.system2.vlm_supervise_watch_hz,
    )
    skill_supervisor = SkillSupervisor(
        robot_worker=robot_worker,
        world_state=world_state,
        settings_store=settings_store,
        adaptive_supervisor=adaptive_supervisor,
        event_bus=event_bus,
    )

    tool_executor = ToolExecutor(
        event_bus=event_bus,
        estop_checker=lambda: robot_worker.estop_latched,
        debug_tracer=debug_tracer,
        run_recorder=run_recorder,
    )
    conversation_hub = UnifiedConversationHub(
        settings_store=settings_store,
        tool_executor=tool_executor,
        llm_provider=llm_provider,
        robot_worker=robot_worker,
        harness=harness,
        debug_tracer=debug_tracer,
        run_recorder=run_recorder,
        world_state=world_state,
        adaptive_supervisor=adaptive_supervisor,
        camera_hub=camera_hub,
        event_bus=event_bus,
        system2_router=system2_router,
    )
    station_bridge = StationAgentBridge(
        settings_store=settings_store,
        conversation_hub=conversation_hub,
        robot_worker=robot_worker,
        event_bus=event_bus,
        debug_tracer=debug_tracer,
        run_recorder=run_recorder,
    )
    harness.set_station_bridge(station_bridge)
    register_factory_tools(
        tool_executor,
        {
            "robot_worker": robot_worker,
            "vlm_service": vlm_service,
            "settings_store": settings_store,
            "station_bridge": station_bridge,
            "station_profile": station_profile,
            "world_state": world_state,
            "skill_supervisor": skill_supervisor,
            "adaptive_supervisor": adaptive_supervisor,
            "system2_router": system2_router,
            "conversation_hub": conversation_hub,
            "run_recorder": run_recorder,
        },
    )
    robot_worker.set_conversation_hub(conversation_hub)
    proactive_host = ProactiveHostEngine(
        settings_store=settings_store,
        conversation_hub=conversation_hub,
        speech_engine=speech_engine,
        robot_worker=robot_worker,
        event_bus=event_bus,
    )

    resolved_ui_mode = _normalize_ui_mode(default_ui_mode or os.environ.get("ALICE_UI_MODE"))
    app.state.default_ui_mode = resolved_ui_mode
    app.state.shutdown_event = shutdown_event
    app.state.settings_store = settings_store
    app.state.station_profile = station_profile
    app.state.models_dir = resolved_models_dir
    app.state.harness = harness
    app.state.world_state = world_state
    app.state.visual_sentinel = visual_sentinel
    app.state.event_bus = event_bus
    app.state.debug_tracer = debug_tracer
    app.state.run_recorder = run_recorder
    app.state.camera_hub = camera_hub
    app.state.vlm_service = vlm_service
    app.state.robot_worker = robot_worker
    app.state.speech_engine = speech_engine
    app.state.llm_provider = llm_provider
    app.state.system2_router = system2_router
    app.state.adaptive_supervisor = adaptive_supervisor
    app.state.skill_supervisor = skill_supervisor
    app.state.tool_executor = tool_executor
    app.state.conversation_hub = conversation_hub
    app.state.station_bridge = station_bridge
    app.state.proactive_host = proactive_host
    app.state.http_client_factory = http_client_factory
    app.state.realtime_upstream_connector = realtime_upstream_connector
    app.state.realtime_session_update_timeout_s = 6.0
    app.state.realtime_max_session_s = DEFAULT_REALTIME_MAX_SESSION_S

    app.include_router(vla_router)
    app.include_router(cameras_router)
    app.include_router(cameras_ws_router)
    app.include_router(core_router)

    if serve_frontend:
        _mount_frontend_spa(app, frontend_dist_dir or DEFAULT_FRONTEND_DIST_DIR, default_ui_mode=resolved_ui_mode)
    return app


app = create_app()
