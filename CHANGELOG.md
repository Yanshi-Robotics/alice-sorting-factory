# Changelog

All notable changes to **Alice Sorting Factory** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
For known non-blocking issues tracked for upcoming patch releases, see [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) ([简体中文](docs/i18n/zh/KNOWN_ISSUES.md)).

---

## [2.0.2] - 2026-12-06

### Added

- **3D Factory Mode Parity & Continuous Auto-Sorting Loop (`useAutoSortLoop`)**
  - Brought the full continuous Auto-Sort patrol loop (`5 Hz` CPU sentinel + `6 s` quiet dual-camera watch + clockwise rotating light-beam HUD frame) to **3D Factory Mode** (`CyberFactoryApp`), matching Naive Mode's operational parity.
  - Added a single compact Auto-Sort toggle pill (`🔄 循环分拣` / `⏹ 分拣中 #N` / `⏹ 值守中`) tucked inside the existing `FactorySubtitleBar` header next to `ContextMemoryPanel`, upgraded the existing Auto-Sort button inside `FactoryQuickControlDrawer` in-place, and rotated bilingual ghost prompt hints (`GHOST_PROMPT_HINTS_ZH/EN`).
- **Dual-Lane Concurrency: Independent Voice/Text Small Talk × Continuous Auto-Sort**
  - Isolated continuous Auto-Sort onto a dedicated session lane `${SESSION_ID}:autosort` (`stateless_history=true`), completely decoupled from the operator's voice/text chat session `${SESSION_ID}` so small talk runs concurrently without lock contention or aborting sorting.
  - Added immediate cross-lane preemption in `StationAgentBridge.dispatch_task()` and `cancel_task()` plus front-end physical tool classification (`isPhysicalRobotTool`) so explicit physical commands (`dispatch_station_task`, `cancel_station_task`, direct arm tools), E-Stop, collision hard-lock, or hardware disconnect cleanly halt Auto-Sort.
- **Zero-Clutter 3D Safety Switcher & Settings Parity**
  - Turned the existing `🛡` safety chip inside `SystemLoopMiniHud` into an interactive 4-level popover (`relaxed` / `balanced` / `strict` / `paranoid`) with zero extra top-bar buttons.
  - Exposed `system2.memory_mode`, `ollama.num_ctx` (`4K`–`256K`), and `ollama.auto_clamp_num_ctx` inside `FactorySettingsModal` (Section B) and refreshed live context state immediately on save.

### Fixed

- **3D Mode SSE `harness_step` Payload & Drawer Language Sync**: Fixed `CyberFactoryApp.handleSubmitChat` reading `ev.step` instead of `ev.step_data ?? ev.step` on streaming `harness_step` events, and passed live `isEn` into `FactoryQuickControlDrawer`'s `StepThoughtDetails`.
- **3D HUD Flicker & Voice Subtitle Protection**: Guarded `react_loop_state` in `CyberFactoryApp` so small-talk turns ending on `${SESSION_ID}` never reset the active Auto-Sort HUD border/stage, and prevented background patrol summaries from overwriting subtitles during active voice speech.
- **Settings Draft Cloning**: Included `system2` in `FactorySettingsModal.cloneSettings()` so memory/safety changes accurately set `isDirty`.

### Verification

- **Automated offline suite**: `142` passing CPU tests (`1` optional hardware skip) across all 4 layers (`core-harness` 13, `backend` 87 + 1 skip, `vla-runtime` 13, `frontend` Vitest 29), strict `tsc --noEmit` + Vite production build, and `make audit-oss` (`262` tracked files, `0` violations).

---

## [2.0.1] - 2026-12-05

### Added

- **Stateless-Log Markovian Memory Architecture (`system2.memory_mode = "stateless_logs"`) & `query_run_logs` Tool**
  - Made zero cross-turn LLM history (`stateless_logs`) the default memory policy: live ground truth comes directly from `WorldStateEngine` while historical events remain archived in `RunRecorder`, cutting cross-turn history tokens to `0` and permanently eliminating tool-stripped echo loops (`KI-20261205-01`).
  - Added read-only `<5 ms` ReAct tool **`query_run_logs`** (`recent_turns` / `rollouts` / `inspections` / `events` scopes with keyword filter and strict output size cap) strictly isolated to `allowed_scope="react"` (never exposed to `openai_realtime` / `gemini_live` voice front-ends, preserving `INC-1130`).
  - Added optional stateful modes (`rolling_compact`, `full_with_auto_compact`), deterministic poison-filtered compaction (`POST /api/conversation/{session_id}/compact`), and `GET /api/conversation/{session_id}/context` telemetry.
- **Static Prefix / Tail-State Prompt Split & 75% In-Turn Tool Pruning (`core-harness/factory_harness/context_manager.py`)**
  - Separated immutable `static_instructions` (`messages[0]`, maximizing Ollama/cloud KV prefix cache hit rate) from dynamic `live_state_block` and a compact 1-line `rule_reminder` injected at the tail of Round 1 and inside every compacted `role="tool"` observation.
  - Pruned UI/telemetry-only fields (`meta`, `supervision_ticks[]`, `frame_urls`, `saved_frames`, `raw_response_text`) from `role="tool"` JSON sent to the LLM (`>= 75%` reduction on 11-tick picks while preserving 100% full fidelity in `RunRecorder` and UI traces), plus automatic 75% soft-threshold folding of older tool rounds inside long multi-step turns.
- **256K Context Ceiling & Policy-Aware VRAM Guard (`effective_ollama_num_ctx`)**
  - Lifted `ollama.num_ctx` schema ceiling from `32,768` to **`262,144` (256K)** while raising local default to **`8,192`** with `auto_clamp_num_ctx: true` (`effective_ollama_num_ctx()` calculates FP16 KV cache budgets across `SmolVLA`, `π₀.₅`, and `GR00T N1.7` on `16 GB` GPUs while leaving LAN / large-VRAM servers unclamped).
  - Shared `effective_ollama_num_ctx()` between ReAct planning (`openai_compat.py`) and dual-camera vision (`vlm_inspector.py`) so Ollama never reallocates/reloads KV cache between steps.
- **Chat Context & Memory Inspector Panel (`ContextMemoryPanel`)**
  - Added a compact SVG ring occupancy trigger (`14×14px` + percentage + mode chip) and floating inspector popover inside both Naive Mode (`EngineeringConsole` chat header) and 3D Factory Mode (`FactorySubtitleBar`), showing 4-segment token composition (`System Prompt` / `Tool Schemas` / `Current Turn & Obs` / `Memory`), live VRAM guard status, memory mode switcher, archived log counts, tail-injected WorldState preview, and one-click `Compact` / `Refresh`.

### Fixed

- **`KI-20261205-01`**: Eliminated multi-turn local 4B Auto-Sort echo collapse via `stateless_logs` default, `stateless_history=True` on Auto-Sort patrols, `-80%` tool-JSON pruning, and poison-filtered deterministic compaction.
- **`KI-20261205-03`**: Added 2-frame consecutive confirmation for `WRONG_SKU_GRASPED` in `SkillSupervisor` under `balanced` / `relaxed` presets (`wrong_sku_confirm_frames: 2`), preventing single-frame warm-light glare aborts while preserving immediate 1-frame preemption for `HAND_INTRUSION` and `COLLISION_OR_JAM` (and 1-frame `WRONG_SKU_GRASPED` under `strict` / `paranoid`).
- **Ollama Streaming Token Accounting**: Extracted `prompt_eval_count` and `eval_count` from Ollama native `done: true` streaming chunks so the Context Inspector displays exact provider token counts when available.
- **Silent-Tool-Only ReAct Continuation**: Fixed `UnifiedConversationHub` terminating early with a generic fallback reply when a round emits only silent `set_avatar_expression` without text (`parallel_tool_calls=False`); now writes back the tool result and continues cleanly (bounded to 2 consecutive silent rounds).
- **OpenAI Responses API Stream Hardening**: Handled `response.function_call_arguments.done` (`item_id` or `call_id`) and `response.completed.response.output` fallback so tool calls and final text are never dropped when intermediate deltas are omitted.
- **Unknown-Tool Self-Correction**: `ToolExecutor` now returns active-scope `valid_tools` and records `guard/unknown_tool` events in `RunRecorder` whenever a model hallucinates an unregistered tool name.

### Verification

- **Automated offline suite**: `140/140` passing CPU tests (`core-harness` 13, `backend` 86 + 1 hardware skip, `vla-runtime` 13, `frontend` Vitest 28), strict `tsc --noEmit` + Vite production build (`2.43 s`), and `make audit-oss` (`261` tracked files, `0` violations).

---

## [2.0.0] - 2026-12-05

### Added

- **True Asynchronous Embodied System-2 Architecture**
  - `WorldStateEngine` persistent single source of truth (SSOT) with monotonic `world_version`, workspace-zone kinematics (`ZONE_REST`, `ZONE_MAT`, `ZONE_BIN_1..3`, `ZONE_TRANSIT`), inventory freshness tracking, and cross-thread safe WebSocket broadcasting.
  - Dual-rate continuous supervision: `5 Hz` deterministic CPU `VisualAndKinematicSentinel` (`0` VRAM, motion-settle + skin-ratio hand detection with flicker debounce) paired with `0.5–1.0 Hz` in-motion dual-camera (`TOP + WRIST`) VLM supervision (`SkillSupervisor` + `VlmStationInspector.supervise_in_motion()`).
  - Expanded ReAct toolset to **6 single-purpose atomic tools** (`get_world_state`, `get_arm_pose_status`, `inspect_sorting_station`, `execute_vla_pick_and_place` with `expected_world_version` CAS, `pause_arm_hold`, and `return_arm_to_rest`).
- **Four-Level Safety Supervision & Zone-Aware Safe Release (`System 0`)**
  - Live-switchable `system2.safety_level` presets (`relaxed`, `balanced`, `strict`, `paranoid`) calibrating hand-intrusion action, collision-lock thresholds, and calm idle placement handling (`🖐 Placing item` without freezing on human hand entry while the arm is idle at Rest).
  - Physical collision / jam hard-lock (`COLLISION_HARD_LOCK`) when tracking lag exceeds configured thresholds: freezes all joints in place, strictly prohibits automatic gripper release or automatic retract, and requires explicit operator clearance (`POST /api/safety/clear-collision-lock`).
  - Zone-aware safe release (`none` | `open_and_lift` | `carry_to_mat_and_release`) fusing 3 gripper-load signals (`pre_hold_stall` + `WRIST` VLM + trajectory inference) before 3-waypoint anti-scrape Return-to-Rest (`z = +98 mm` barrier).
  - **Real-hardware verified**: 6-stage `carry_to_mat_and_release` executed cleanly on physical SO-101 when interrupted loaded over `ZONE_BIN_1` (`0.04 ms` preempt latency, `8.553 s` trajectory, `1.836°` final Rest error, `0.164°` gripper error, `0` cross-thread violations).
- **Local Fine-Tuned 4B Ollama VLM × Four-Profile Hybrid Router**
  - Published Apache-2.0 fine-tuned 4B local VLM [`yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1`](https://huggingface.co/yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1) (`Q4_K_M` + `F16 mmproj`) alongside `scripts/bench_system2.py` (`Alice-Sys2-Bench v1.1`, 88 zero-leakage cases).
  - Four System-2 deployment profiles (`local_first_hybrid`, `local_offline`, `cloud_api_edge`, `remote_lan_vlm`) with Ollama `-instruct` renderer guards and `VramGovernor` resident `/api/ps` probing (avoiding false VRAM double-counting when `SmolVLA V2 ~2.5 GB` and local 4B `~4.2 GB` co-reside on a `16 GB` GPU).
  - **Desktop RTX 5070 Ti (`16 GB`) real-hardware measured throughput** co-resident with `SmolVLA V2`: dual-camera inventory inspection median `808.9 ms` (`~1.24 Hz`), in-motion supervision median `674.2 ms` (`~1.48 Hz`).
- **Continuous Auto Sorting Mode, 4-Row Frosted HUD & Disconnect Guard**
  - Continuous Auto Sorting Mode with quiet watch-loop inspection, live collapsible watch-log card in chat, and a clockwise rotating light-beam frame animation around the HUD while watching.
  - Redesigned frosted 4-row `SystemLoopMiniHud` (`S2 Brain`, `S2 Sentinel`, `S1 Action`, `S0 Guard`) anchored inside the `MAIN` feed (Naive Mode) and lower-left workshop overlay (3D Factory Mode), plus single-line visual analysis headers with nested content boxes and italic translucent ghost prompt hints.
  - Complete manual (`⏏ Disconnect` in both Naive and 3D Factory top bars) and passive disconnect protection (`2.2 s` grace period, red status pill, offline camera overlay, accessible `alertdialog` modal, and automatic reconnect recovery).
  - `RunRecorder` session-level timeline with inline `TOP`/`WRIST` thumbnails, full 3-view synchronized video recording, and per-model Hz segmentation across mid-session VLM switches.

### Fixed

- Resolved 25 end-to-end L0–L7 integration bugs uncovered in top-to-bottom system audit (including Ollama multi-round `tool_calls.function.arguments` serialization, `VlmInventoryService` JSON extraction, concurrent supervision locking, and orthogonal Voice vs System-2 decoupling).
- Fixed `VramGovernor` double-counting resident VRAM (`SmolVLA` + already-loaded Ollama model), which previously caused unnecessary failover to cloud models when `> 6 GB` VRAM remained free.
- Fixed `WorldStateEngine._emit_event_unlocked()` silently dropping cross-thread WebSocket broadcasts from `VisualAndKinematicSentinel`'s worker thread (`loop.call_soon_threadsafe`), and tuned `motion_settle_threshold` (`0.042` + 2-frame debounce) to prevent ambient-light shimmer resets.

### Verification

- **Automated offline suite**: `125/125` passing CPU tests across all 4 layers (`core-harness` 7, `backend` 80, `vla-runtime` 13, `frontend` Vitest 25), strict `tsc --noEmit` + Vite production build, and `make audit-oss` (`0` violations).
- **Physical SO-101 real-hardware validation**: Completed live closed-loop sorting smoke runs with `SmolVLA V2` (`27.1–28.3 Hz`, `4/4` picks completing with `early_stop_rest`, `1/1` unknown-object rejection) and live `carry_to_mat_and_release` safety preemption over `ZONE_BIN_1`. Structured 45-trial 3-model physical comparative benchmarking (`SmolVLA` vs `π₀.₅` vs `GR00T N1.7`) remains tracked separately.

---

## [1.4.1] - 2026-12-03

### Added

- Unified V2 three-model VLA manifest (`policies/MANIFEST.json`) with SHA-256 verification and `IDLE` zero-torque-drop hot-switching across **SmolVLA V2**, **π₀.₅ V2 Full-FT**, and **GR00T N1.7 V2**.
- Direct side-by-side 3-model comparison panel in both 3D Factory Mode and Naive Mode with sequential `16 GB` VRAM guard.

---

## [1.4.0] - 2026-11-30

### Added

- 3D Factory Mode (`3d-factory` default) with Wasteland Alice VRM 1.0, 3-screen `TOP`/`WRIST`/`MAIN` monitor bay, and bidirectional zero-torque-drop switching with zero-WebGL Naive Mode (`React.lazy` isolated).
- Strict thin voice front-end isolation (`allowed_scope="voice_front"`) for `gpt-realtime` and `gemini-3.8-live` alongside local CPU speech (`Silero VAD` + `SenseVoice` + `Kokoro v1.1`).
- `/dev/shm` exclusive V4L2 camera relay (`already_oriented=True`) and `0600` local `.api.key/` secret isolation.

---

## [1.3.0] - 2026-11-28

### Added

- Initial three-package decoupled architecture (`core-harness/`, `backend/`, `vla-runtime/`), single-owner `SOFollower` actor thread, `<1 ms` `SIGUSR1` hold-position E-Stop, and 3-waypoint anti-scrape Return-to-Rest (`system0_retract.py`).
