# Architecture & Safety Design (`v2.0.0`)

[English](architecture.md) · [简体中文](i18n/zh/architecture.md) · [← Back to README](../README.md) · [Known Issues](../KNOWN_ISSUES.md)

`Alice Sorting Factory v2.0.0` upgrades the agent harness from a synchronous serial ReAct relay to a **true asynchronous embodied System-2 / System-1 / System-0 architecture**: a persistent `WorldStateEngine` SSOT, a dual-rate continuous observer (`5 Hz` CPU `SentinelObserver` + `0.5–1.0 Hz` in-motion `VLM` visual supervisor), a genuine `6`-tool ReAct loop with `world_version` CAS, and deterministic **System-0** collision hard-lock & zone-aware release.

---

## 0. Hz, Sync/Async Control Loop & Call Topology

<div align="center">
  <img src="../assets/readme/diagrams/en/00-hz-sync-async-topology.svg" alt="Alice Sorting Factory v2.0.0 — System 2 / 1 / 0 Hz, Sync/Async Control Flow & Call Topology" width="960">
</div>

- **System 2 Continuous Perception & Supervision (`0.5–1.0 Hz` VLM + `5 Hz` CPU Sentinel, Asynchronous)**: Never goes blind while the arm moves. `SentinelObserver` (`5 Hz` CPU, `<3 ms`) tracks workspace motion and hand/foreign-object triggers; `VlmStationInspector.supervise_in_motion()` (`0.5–1.0 Hz`, `TOP + WRIST` only) verifies `gripper_loaded`, `gripped_sku`, `hand_present`, and `anomaly_class` continuously during active VLA rollouts.
- **System 2 ReAct Brain (`Event-Driven`, Asynchronous Supervisor)**: Reads `WorldStateEngine` (`<2 ms`) with monotonic `world_version`, dispatches `1` atomic tool at a time (`6` registered tools), streams every observation thumbnail, reasoning step, and per-model Hz metric into both chat and `RunRecorder`, and can preempt System 1 within `<35 ms`.
- **System 1 Cerebellum (`30 Hz` Native LeRobot `0.6.1`, Synchronous Zero-Clip Actor)**: Exclusively holds the `SOFollower` serial handle and executes native zero-clip action chunks across **SmolVLA V2**, **π₀.₅ V2**, and **GR00T N1.7 V2** without software slew clipping or hidden nested retries.
- **System 0 Safety Spine (`100–1000 Hz` Servo PID + `<1 ms` `SIGUSR1` + `<35 ms` Preemption)**: Deterministic physics safety layer enforcing hold-position E-Stop, physical collision/jam hard-lock, and zone-aware safe release.

---

## 4 Physical Safety & Architectural Invariants

1. **Thin Voice Front-End Isolation (`INC-1130`)** — End-to-end audio models (`gpt-realtime`, `gemini-3.8-live`) remain strictly confined to `allowed_scope="voice_front"` (listen, speak, barge-in, `>= 5 s` silence banter, `<1 ms` E-Stop, `set_avatar_expression`, and thin bridge tools `dispatch_station_task` / `cancel_station_task` / `get_station_status`). They **never** receive physical robot or VLM tools. All visual reasoning and multi-step ReAct belong solely to backend System 2.
2. **Single-Owner `SOFollower` Handle (`0 ms` Torque Drop)** — A single actor thread (`so101-control-actor`) exclusively owns the serial bus across `IDLE ↔ VLA_RUN ↔ GO_REST ↔ ESTOP_HOLD`. Switching tasks, pausing, or returning to Rest never calls `robot.disconnect()`, keeping `Torque_Enable = 1` continuous so the arm never drops onto the desk.
3. **Hold-Position E-Stop (`<1 ms`), Collision Hard-Lock & Zone-Aware Release** — Pressing `Esc`, clicking **E-Stop**, or speaking a stop keyword triggers an async-signal-safe `SIGUSR1` self-pipe (`Goal_Position = Present_Position`). When a **physical collision or jam** is detected (`shoulder_lift` / `elbow_flex` tracking lag `>= 12°` for `>= 400 ms`), System 0 engages **`COLLISION_HARD_LOCK`**: all joints hold position, **automatic gripper opening and automatic retract are strictly prohibited**, and human intervention is required. For **non-collision** anomalies (e.g., `WRONG_SKU_GRASPED`, `HAND_INTRUSION` after hand clears), System 0 fuses 3 signals (`pre_hold_stall` + `WRIST VLM` + `inferred_loaded`) and applies workspace-zone-aware release:
   - `ZONE_MAT` (no hand): `open_and_lift` (open to `62°`, settle `>= 0.25 s`, hold `62°` while lifting to `z = +98 mm` to Rest).
   - `ZONE_BIN_1..3` / `ZONE_TRANSIT` (loaded, no collision lock): `carry_to_mat_and_release` (keep jaws closed, lift to `z = +98 mm`, transit safely to `MAT_DROP_POSE`, open `62°`, then retract to Rest). **Real-hardware verified on physical SO-101 over `ZONE_BIN_1`**: `0.04 ms` actor preempt latency, `8.553 s` 6-stage trajectory, `1.836°` final Rest error (`0.164°` gripper error), `0` cross-thread violations.
   - `HAND_INTRUSION` (hand present): `pause_arm_hold` immediately during active motion (never drop items onto a human hand), while staying calm (`🖐 Placing item`) during idle placement at Rest so operators can load snacks without freezing the loop. Live-tunable via `system2.safety_level` (`relaxed` / `balanced` / `strict` / `paranoid`).
4. **Exclusive V4L2 Camera Ownership & Honest Vision Boundary** — `vla-runtime` exclusively holds `TOP` + `WRIST` V4L2 handles and relays upright JPEG frames via `/dev/shm` (`already_oriented=True`, zero `EBUSY` conflicts). System-2 VLM receives **only `TOP` + `WRIST`**; the optional third-person `MAIN` camera is strictly human-only.

---

## 1. Three-Layer Embodied Architecture Overview

<div align="center">
  <img src="../assets/readme/diagrams/en/01-three-layer-overview.svg" alt="Alice Sorting Factory v2.0.0 — Three-Layer Embodied Architecture Overview" width="960">
</div>

- **Entry Layer (3D Factory Mode & Naive Mode)**: Shares one FastAPI gateway, one `station-01` session ledger, live `SystemLoopMiniHud` (S2/S1/S0 state + live Hz + `world_version` + `WorkspaceZone` + collision/release badges), and one hardware lease. Bidirectional in-place switching (**`🧰 朴素模式`** ↔ **`🏭 3D Factory Mode`**) never disconnects SO-101 or drops torque.
- **System 2 (`core-harness/` + `backend/`)**: Houses `WorldStateEngine` (SSOT), `SentinelObserver` (`5 Hz` CPU), `System2ModelRouter` (supports **Local Ollama VLM** including fine-tuned `alice-sys2-qwen3vl-4b-instruct:v1` / stock `qwen3-vl:{2b,4b,8b}-instruct` alongside cloud APIs `deepseek-flash`, `openai`, `gemini`, with explicit per-profile failover), `SkillSupervisor` (non-blocking motion supervision), and `RunRecorder` (session-level timeline + VLM image thumbnails + per-model Hz breakdown).
- **System 1 (`vla-runtime/`)**: Isolated `.venv` running `30 Hz` native LeRobot `0.6.1` inference across **SmolVLA V2** (default), **π₀.₅ V2**, and **GR00T N1.7 V2** with zero-drop `IDLE` hot-switching, sequential `16 GB` VRAM comparison, and `PassiveRestWatcher` (`stop_on_rest: true`, sliding-window debounced).
- **System 0 (`vla-runtime/`)**: Deterministic `3`-waypoint anti-scrape Return-to-Rest (`z = +98 mm` shoulder-settle barrier), `pause_arm_hold` (`<35 ms`), zone-aware `release_and_retract`, `COLLISION_HARD_LOCK`, and `<1 ms` `SIGUSR1` hold-position E-Stop.

---

## 2. Closed-Loop ReAct State Machine & 6 Atomic Tools

<div align="center">
  <img src="../assets/readme/diagrams/en/02-react-state-machine.svg" alt="Alice Sorting Factory v2.0.0 — Closed-Loop ReAct State Machine and 6 Atomic Tools" width="960">
</div>

| Tool | Purpose | Safety & Freshness Guards |
|---|---|---|
| `get_world_state` | Read live `WorldStateEngine` SSOT (`<2 ms`): `world_version`, `WorkspaceZone`, inventory freshness, `hand_present`, `collision_lock`, `gripper_loaded`, and last pick delta | Always safe; read-only snapshot used for CAS and post-action verification. |
| `get_arm_pose_status` | Read-only 6-DOF joint angles, `in_rest_envelope`, and `max_rest_delta_deg` (`<2 ms`) | Always safe while connected; verifies clear `TOP` overhead field of view. |
| `inspect_sorting_station` | Explicit `TOP` + `WRIST` VLM inventory scan (green mat SKUs, 3 bins, `unknown_objects`) | Advances `world_version` and marks inventory `VLM-verified`; works with local Ollama or cloud VLM. |
| `execute_vla_pick_and_place` | Supervised native `30 Hz` VLA rollout for one whitelisted SKU (`20.0 s` cap) | Enforces `expected_world_version` CAS, `precondition_stale_inventory`, `precondition_target_absent`, `precondition_arm_out_of_rest`, and active `collision_lock` block; supervised asynchronously at `5 Hz` CPU + `0.5–1.0 Hz` VLM. |
| `pause_arm_hold` | Immediate `<35 ms` preemption into torque-held mid-air hover (`HOLD_PAUSED`) | Used during `HAND_INTRUSION` or mid-motion review without dropping gripped objects or releasing torque. |
| `return_arm_to_rest` | Zone-aware safe release (`none` \| `open_and_lift` \| `carry_to_mat_and_release`) + `3`-waypoint anti-scrape retract to Rest | **Hard-blocked while `collision_lock=true`** (requires human inspection); enforces `open_and_lift` only on `ZONE_MAT` with `hand_present=false`. |

---

## 3. Full Engineering Orchestration & Concurrency Graph

<div align="center">
  <img src="../assets/readme/diagrams/en/03-engineering-orchestration.svg" alt="Alice Sorting Factory v2.0.0 — Full Engineering Orchestration & Concurrency Graph" width="960">
</div>

Inside Naive Mode (**`🗺 Architecture`** tab), all four diagrams (`00`–`03`) are interactive — clicking any node inspects the live compiled `System Prompt`, current `WorldSnapshot`, tool JSON schemas, and source contract.

---

## Canonical 3-SKU Sorting Protocol (`dual-snack-sorting-sort-v1`)

System 2 and the zero-LLM direct REST endpoints validate every VLA dispatch against [`hardware/profiles/so101-sort-en3.json`](../hardware/profiles/so101-sort-en3.json):

| SKU ID | Item | Target Bin | Canonical English VLA Instruction |
|---|---|---|---|
| `guoren` | Macadamia Crisp (compact caramel-brown pouch) | `left` (Bin 1) | `Put the brown macadamia snack into the left box.` |
| `nangua` | Pumpkin Seed Crisp (slender white-and-orange pouch with green/black seed window) | `middle` (Bin 2) | `Put the pumpkin seed crisp into the middle box.` |
| `mahua` | Fried Dough Twist (square translucent pouch with pale butter-yellow crimped edges) | `right` (Bin 3) | `Put the yellow twist snack into the right box.` |

---

## Regenerating Standalone Architecture SVGs

After updating diagram layouts in [`scripts/generate_readme_diagrams.py`](../scripts/generate_readme_diagrams.py), regenerate all 8 standalone EN & ZH SVGs (`00`–`03`):

```bash
python3 scripts/generate_readme_diagrams.py
```
