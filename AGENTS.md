# alice-sorting-factory — Coding Agent & Contributor Notes

```yaml
threejs_pipeline:
  orchestrator: S60
  style_cartridge: photoreal
  character_track: track_b_vrm_anime
  spatial_topology: single_interior
  interaction_physics: seat_and_walk
  lighting_modes: [dark_dramatic, night]
```

Standalone open-source 3D Physical-AI **Cyber Sorting Factory** application pairing a **Minimalist Embodied Harness** (**System 2**: voice/text dialogue + standard Tool-Calling + `TOP`/`WRIST` dual-camera VLM inspection + VRM 1.0 Cyber Dispatch Officer Alice) with a self-contained **System 1/0** SO-101 VLA runtime (`vla-runtime/`, native LeRobot `0.6.1` zero-clip passthrough for warm-loaded **SmolVLA**, **π₀.₅**, and **GR00T N1.7**).

## Strict Directory Separation

- `core-harness/` — Pure Python `factory_harness` package (SKU concept registry, dual-camera VLM prompt compiler, compact 4-tool prompt compiler, `vla-ipc-v2` helpers; zero network/hardware dependencies).
- `backend/` — Unified FastAPI gateway (`127.0.0.1:8178` via `make run`, or `:8179` under `make dev`) with isolated `backend/.venv`, thin multi-round Tool-Calling hub (`conversation_hub.py`), direct zero-LLM REST robot controls (`api/vla.py`), `CameraHub`, and `VlaSupervisorManager`.
- `vla-runtime/` — Self-contained System-1/0 robot runtime (`vla-runtime/.venv` with `lerobot==0.6.1`):
  - `so101_driver.py`: native zero-clip `SOFollower.send_action` passthrough (relies on native LeRobot hardware gripper protection registers, zero software `anti_whip` / slew clipping).
  - `rest_pose.py`: calibrated Rest envelope helpers and optional `PassiveRestWatcher` (`stop_on_rest: true`, never stops mid-air).
  - `system0_retract.py`: 3-waypoint anti-scrape Return-to-Rest with 10-line closed-loop shoulder-settle barrier (zero URDF matrix engine in production).
  - `worker.py`: 4-state single-owner hardware actor (`IDLE` / `VLA_RUN` / `GO_REST` / `ESTOP_HOLD`) with `<35 ms` bidirectional preemption and `<35 ms` `SIGUSR1` hold-position E-Stop.
- `policies/` — Strictly separated per-architecture local weight slots (`policies/base/`, `policies/smolvla/`, `policies/pi05/`, `policies/groot/`). Tracked `MANIFEST.json` + `scripts/pull_policy.py`; binary `.safetensors` weights are `.gitignore`d.
- `hardware/` — Camera templates (`cameras.example.json`), gitignored local overrides (`cameras.local.json`, `calibration/follower/*.json`), and station profile (`profiles/so101-sort-en3.json`).
- `frontend/` — Vite + React 19 + TypeScript + Three.js / R3F + `@pixiv/three-vrm` (`3D Factory Mode` Cyber Gate/Workshop + `PolicyCompareModal` & lazy-loaded zero-WebGL `Naive Mode` `EngineeringConsole`).
- `assets/` — CC0 industrial textures, attribution ledger, Alice concept references, and hard-surface accessories.
- `scripts/` — Setup, policy pull/SHA-256 verification, OSS hygiene audit, and Blender 5.2 asset/bake pipelines.
- `temp/` — Gitignored local secrets (`temp/local/.env.local`), local runtime config (`temp/local/settings.local.json`), rollout logs (`temp/rollout_logs/`), and build/test caches.

## Minimalist Engineering & Safety Invariants (v2.0.0)

1. **Zero hardware auto-motion & Dual Launch Modes (`3d-factory` default vs `naive`)**: Startup NEVER opens serial ports, enables motor torque, or runs rollouts. Real hardware activates ONLY after `POST /api/config/check` returns `PASS` and explicit operator click (`POST /api/vla/connect`). Default launch (`make run` / `make run-3d-factory` / `scripts/launch.py [3d-factory]`) boots **3D Factory Mode** (`alice-wasteland-v1.vrm`, left 3-screen control-room bay `tri-monitor-console-v1.glb`, 4-tier real-time voice, live System 2/1/0 ReAct & Hz floating HUD, Gate/Workshop 3-model VLA switching & Compare modal). Passing `naive` / `--mode naive` (`make run-naive` / `scripts/launch.py naive`) boots zero-WebGL **Naive Mode** (`EngineeringConsole`, strictly zero Three.js / R3F / VRM chunks loaded via `React.lazy`, full 3-model switching, Compare tab, live ReAct & Hz HUD, and multi-VLM session Hz breakdown). In-app bidirectional switching (`🧰 朴素模式` ↔ `🏭 3D Factory Mode`) keeps the live hardware session & torque intact.
2. **True Embodied System-2 Async Architecture (0.5–1.0 Hz VLM + 5 Hz CPU Sentinel)**:
   - `WorldStateEngine` (`core-harness` + `backend/app/core/world_state.py`) is the single source of truth (`world_version` fencing, exact SO-101 URDF FK zone classification `ZONE_REST`/`ZONE_MAT`/`ZONE_BIN_1..3`, 2-tick collision detection).
   - `VisualAndKinematicSentinel` runs at `5 Hz` on pure CPU (`0 VRAM`, `<15 ms` p95) watching green-mat changes, human hand intrusion (`<400 ms`), and joint-tracking errors.
   - `System2ProviderRouter` + `VramGovernor` + `AdaptiveVisualRateController` support 4 deployment profiles (`local_first_hybrid`, `local_offline`, `cloud_api_edge`, `remote_lan_vlm`) across local Ollama `-instruct` VLMs (`qwen3-vl:4b-instruct` / `2b-instruct` / `8b-instruct` — note default Ollama `qwen3-vl:4b` uses thinking mode) and Cloud Fast APIs (`gpt-5.4-mini`, `deepseek-flash`, `gemini-3.8-flash`), adapting visual supervision to `0.5–1.0 Hz` active/watching and `0 Hz` quiet.
   - `SkillSupervisor` (`10 Hz` watchdog + `0.5–1.0 Hz` VLM ticks) supervises non-blocking System-1 rollouts: **L1 Physical Collision/Jam (`COLLISION_OR_JAM`)** triggers hard lock + `human_help_required` (NEVER automatically opens jaws or moves); **L2 Non-Collision Anomaly** (`WRONG_SKU_GRASPED`, `HAND_INTRUSION`, `OUT_OF_BOUNDS`) stops arm in `<35 ms`, fuses 3 gripper-loaded signals (latched `pre_hold_stall` + STS3215 `Present_Load`/`Present_Current` + WRIST VLM), and executes zone-aware safe release (`open_and_lift` at `62°` over mat to prevent re-grab, `carry_to_mat_and_release` when loaded over a wrong bin, `none` when empty) before 3-waypoint Return-to-Rest.
   - All 6 ReAct tools (`get_world_state`, `inspect_sorting_station`, `execute_vla_pick_and_place`, `pause_arm_hold`, `return_arm_to_rest`, `wait_for_workspace_event`, plus `get_arm_pose_status`) stay single-purpose, with `parallel_tool_calls=False` and every VLM observation/supervision frame injected into the transparent chat thinking chain & per-session `RunRecorder`.
3. **Native LeRobot `0.6.1` zero-clip passthrough**: NEVER re-introduce software `Goal_Position - Present_Position` slew clipping, heuristic grasp-attempt counters, or hidden VLM callbacks inside the 30 Hz policy loop.
4. **3 Physical Minimal Invariants**:
   - **Single-owner `SOFollower` handle (0 ms torque drop)**: Mode/task transitions (`IDLE ↔ VLA_RUN ↔ GO_REST ↔ ESTOP_HOLD`) NEVER call `robot.disconnect()`.
   - **Hold-position E-Stop (`<1 ms` SIGUSR1 / `<35 ms` lock)**: `Esc` / red button / `"急停"` writes `Goal_Position = Present_Position` (NEVER disables torque or opens jaws mid-air).
   - **Zero V4L2 `EBUSY` & zero double rotation**: Gateway owns `main`; VLA Worker owns `top` + `wrist` and relays JPEG frames via `/dev/shm` with `already_oriented=True`.
5. **Direct deterministic controls bypass LLM**: UI buttons for direct single-SKU pick, `↩ 回 Rest`, `⏸ 暂停持位`, `🔍 扫描`, and `🛑 急停` call REST endpoints directly (`<35 ms`, zero LLM dependency).
6. **Canonical atomic English instructions (`dual-snack-sorting-sort-v1`)**:
   - `guoren` (`left` bin): `Put the brown macadamia snack into the left box.`
   - `nangua` (`middle` bin): `Put the pumpkin seed crisp into the middle box.`
   - `mahua` (`right` bin): `Put the yellow twist snack into the right box.`
7. **3D visual & framing fidelity (`S60–S67`)**: Zero crude primitive stand-ins, zero 2D glow orbs, zero `RoomEnvironment` in dark interiors, Cycles UV2 lightmap `0.000%` white clip, single-pass `AgX` + `?debug=0..7`, Track B VRM 1.0, `4:3`–`16:9` zero-crop framing, and Gate S1 pure-scene sign-off before character merge.
8. **OSS hygiene**: Zero plaintext API keys, private host paths, personal USB serials, or `>50 MB` blobs in tracked files. Always verify `make audit-oss` passes with `0 violations`.
9. **Dragon-Level Architecture Redline (INC-1130) — Unified VLM System-2 ReAct Only (NEVER Realtime Tool Hijack)**: System-2 multi-round ReAct orchestration AND `TOP`+`WRIST` visual inspection MUST ALWAYS be driven by the unified backend **VLM** (`UnifiedConversationHub` + `StationAgentBridge`). End-to-end audio models (`gpt-realtime`, `gemini-3.8-live`) are strictly thin conversational voice front-ends (ears/mouth/barge-in/banter/`<1 ms` E-Stop) and MUST NEVER directly receive physical robot or VLM tools — they may only call thin bridge tools (`dispatch_station_task`, `cancel_station_task`, `get_station_status`) plus silent `set_avatar_expression`. Proactive idle banter MUST ONLY activate when no user conversation/ReAct/robot task is active AND after `>= 5 s` of complete silence. Every run MUST archive complete correlated structured logs (`temp/runs/YYYY-MM-DD/run-.../`), while camera video recording is manually toggleable with rolling retention caps in Settings (pruning only oldest MP4s, never structured logs).
