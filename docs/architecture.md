# Architecture & Safety Design (`v1.4.1`)

[English](architecture.md) · [简体中文](i18n/zh/architecture.md) · [← Back to README](../README.md)

`Alice Sorting Factory` separates **System 2** (3D companion UX, decoupled Voice/Dialogue + `TOP`/`WRIST` Vision, and single-purpose tool calling) from **System 1 / System 0** (`vla-runtime/`, native LeRobot `0.6.1` zero-clip policy execution and deterministic hardware safety).

---

## 3 Physical Minimal Invariants

Running a bare `lerobot-record` loop executes only one fixed prompt and drops motor torque on exit. Conversely, inserting software slew clipping, heuristic grasp-attempt counters, or hidden nested VLM checks inside the policy loop degrades native VLA pinch force and causes false mid-air stops.

`Alice Sorting Factory` preserves **native LeRobot `0.6.1` zero-clip passthrough** while enforcing three non-negotiable physical invariants:

1. **Single-Owner `SOFollower` Handle (`0 ms` Torque Drop)** — A single actor thread (`so101-control-actor`) exclusively owns the serial bus across `IDLE ↔ VLA_RUN ↔ GO_REST ↔ ESTOP_HOLD`. Switching tasks or returning to Rest never calls `robot.disconnect()`, keeping `Torque_Enable = 1` continuous so the arm never drops onto the desk.
2. **Hold-Position E-Stop (`<1 ms` Signal Wakeup / `<35 ms` Lock)** — Pressing `Esc`, clicking **E-Stop**, or triggering a voice stop fires an async-signal-safe `SIGUSR1` self-pipe that immediately writes `Goal_Position = Present_Position`, locking the arm in place mid-air instead of cutting torque. Torque is released only on explicit **Disconnect** or `Ctrl+C` (`Torque_Enable = 0` + `Lock = 0`).
3. **Exclusive V4L2 Camera Ownership & Honest Vision Boundary** — `vla-runtime` exclusively holds `TOP` + `WRIST` V4L2 handles and atomically relays upright JPEG frames via `/dev/shm` (`already_oriented=True`, zero `EBUSY` conflicts, zero double-180° flip). System-2 VLM receives **only `TOP` + `WRIST`**; the optional third-person `MAIN` camera is strictly human-only.

---

## 1. Three-Layer Embodied Architecture Overview

<div align="center">
  <img src="../assets/readme/diagrams/en/01-three-layer-overview.svg" alt="Alice Sorting Factory v1.4.1 — Three-Layer Embodied Architecture Overview" width="960">
</div>

- **Entry Layer (3D Factory Mode & Naive Mode)**: Shares one FastAPI gateway, one `station-01` session ledger, and one live hardware lease. Boots into **3D Factory Mode** (`3d-factory`) by default or zero-WebGL **Naive Mode** (`naive`) when launched with `--mode naive` / `naive`. Switching in-place (**`🧰 朴素模式`** ↔ **`🏭 3D Factory Mode`**) never disconnects SO-101 or drops torque. Both modes provide full 3-model VLA switching and side-by-side comparison.
- **System 2 (`core-harness/` + `backend/`)**: Backend `vlm:` (`UnifiedConversationHub` + `StationAgentBridge`) is the **sole** owner of `TOP + WRIST` visual inspection and multi-step ReAct planning. End-to-end audio front-ends (`gpt-realtime`, `gemini-3.8-live`) are strictly confined to `allowed_scope="voice_front"` (`dispatch_station_task`, `cancel_station_task`, `get_station_status`, plus silent `set_avatar_expression`) and never receive physical robot or VLM tools. Every run archives correlated structured logs and VLM frames via `RunRecorder`.
- **System 1 (`vla-runtime/`)**: Self-contained isolated `.venv` running 30 Hz native LeRobot `0.6.1` inference across all three published Season 1 V2 models (**SmolVLA V2** default `fp32_expert`, **π₀.₅ V2** `selective_bf16`, **GR00T N1.7 V2** `bf16_sdpa`) with zero-drop `IDLE` hot-switching (`POST /api/vla/switch-policy`), sequential 16 GB VRAM side-by-side comparison (`vla_runtime.compare_bench`), and optional `PassiveRestWatcher` (`stop_on_rest: true`).
- **System 0 (`vla-runtime/`)**: Deterministic 3-waypoint anti-scrape Return-to-Rest with a closed-loop shoulder-settle barrier (`z = +98 mm`, lag `> 6°` holds cleanly as `shoulder_lag_hold`) and `<1 ms` `SIGUSR1` hold-position E-Stop.

---

## 2. Closed-Loop ReAct State Machine & 4 Atomic Tools

Each registered System-2 tool performs **one single-purpose job**, with explicit state guards preventing stale perception or blind retries:

<div align="center">
  <img src="../assets/readme/diagrams/en/02-react-state-machine.svg" alt="Alice Sorting Factory v1.4.1 — Closed-Loop ReAct State Machine and 4 Atomic Tools" width="960">
</div>

| Tool | Purpose | Safety & Freshness Guards |
|---|---|---|
| `get_arm_pose_status` | Read-only 6-DOF joint & Rest-envelope check (`<2 ms`) | Always safe while connected; tells System 2 whether the arm may occlude `TOP`. |
| `inspect_sorting_station` | Explicit `TOP` + `WRIST` VLM inventory scan (green mat SKUs, 3 bins, foreign objects) | Blocked while arm is actively moving (`arm_in_motion`); uses independent `vlm:` provider/model (`TOP: high`, `384–1280 px`). |
| `execute_vla_pick_and_place` | One native 30 Hz VLA rollout for a single whitelisted SKU (`20.0 s` cap) | Enforces `precondition_stale_inventory`, `precondition_target_absent`, and `precondition_arm_out_of_rest`; marks inventory `stale` after every completion or failure. |
| `return_arm_to_rest` | Preempts active motion (`<35 ms`) and runs 3-waypoint anti-scrape retract to Rest | Clears post-timeout out-of-Rest lockout upon reaching Rest; honors E-Stop lock. |

---

## 3. Full 16-Node Engineering Orchestration & Concurrency Graph

<div align="center">
  <img src="../assets/readme/diagrams/en/03-engineering-orchestration.svg" alt="Alice Sorting Factory v1.4.1 — Full 16-Node Engineering Orchestration Graph" width="960">
</div>

Inside Naive Mode (**`🗺 Architecture`** tab), these three diagrams are interactive — clicking any node opens the live compiled `System Prompt`, current `WorldSnapshot`, tool JSON schemas, and source contract.

---

## Canonical 3-SKU Sorting Protocol (`dual-snack-sorting-sort-v1`)

System 2 and the zero-LLM direct REST endpoints validate every VLA dispatch against [`hardware/profiles/so101-sort-en3.json`](../hardware/profiles/so101-sort-en3.json):

| SKU ID | Item | Target Bin | Canonical English VLA Instruction |
|---|---|---|---|
| `guoren` | Macadamia Crisp (brown pouch) | `left` (Bin 1) | `Put the brown macadamia snack into the left box.` |
| `nangua` | Pumpkin Seed Crisp (green/white pouch) | `middle` (Bin 2) | `Put the pumpkin seed crisp into the middle box.` |
| `mahua` | Fried Dough Twist (yellow pouch) | `right` (Bin 3) | `Put the yellow twist snack into the right box.` |

---

## Regenerating Standalone Architecture SVGs

After updating diagram layouts in [`scripts/generate_readme_diagrams.py`](../scripts/generate_readme_diagrams.py), regenerate all 6 standalone EN & ZH SVGs:

```bash
python3 scripts/generate_readme_diagrams.py
```
