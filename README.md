# Alice Sorting Factory Harness (`alice-sorting-factory`)

[![Version](https://img.shields.io/badge/version-v1.3.0-2563eb.svg)](#)
[![License](https://img.shields.io/badge/license-Apache--2.0-16a34a.svg)](LICENSE)
[![LeRobot](https://img.shields.io/badge/LeRobot-0.6.1%20Native%20Passthrough-059669.svg)](#architecture)

**Minimalist 3-Layer Embodied Agent Harness for Real-World SO-101 VLA Manipulation.**

`Alice Sorting Factory Harness` bridges the engineering gap between a trained Vision-Language-Action (VLA) checkpoint (`SmolVLA` / `π₀.₅` / `GR00T N1.7`) and a reliable, operator-safe physical desktop robot. It pairs a thin **System-2** VLM/LLM Tool-Calling brain (`TOP` + `WRIST` dual-camera perception, 4 single-purpose tools) with a self-contained **System-1 / System-0** hardware actor (`vla-runtime/`, native LeRobot `0.6.1` zero-clip passthrough, `<35 ms` zero-torque-drop hot-switching, 3-waypoint anti-scrape Return-to-Rest, and `<1 ms` `SIGUSR1` hold-position E-Stop).

> **中文简介**：面向 **SO-101 真机 VLA 分拣**的极简三层具身 Agent Harness（`v1.3.0`）。彻底去除过度开发的软件限幅、启发式抓空误判与冗长官僚状态机，只守住 **3 条物理最小不变量**（单句柄 0 ms 掉力矩切换、`<1 ms` 持位急停、零 V4L2 抢占双摄中继），同时提供**零 LLM 直控条**与**标准多轮 ReAct 对话**两条操控链路，以及可视化架构图与脱敏追踪调试台。

---

## Why Minimalist Harness? (3 Physical Minimal Invariants)

Running a raw `lerobot-record` loop only executes one fixed English prompt and drops motor torque on exit; on the other hand, over-engineering a harness with software slew clipping, heuristic retry counters, or hidden nested VLM callbacks degrades native VLA grip strength and causes mid-air false aborts.

`v1.3.0` strips everything down to **native LeRobot `0.6.1` passthrough** plus **3 non-negotiable physical invariants**:

1. **Single-Owner `SOFollower` Handle (`0 ms` Torque Drop)** — A single thread (`so101-control-actor`) exclusively owns the serial bus across `IDLE ↔ VLA_RUN ↔ GO_REST ↔ ESTOP_HOLD`. Switching tasks or returning to Rest **never** calls `robot.disconnect()`, keeping `Torque_Enable = 1` continuous so the arm never drops onto the desk.
2. **Hold-Position E-Stop (`<1 ms` Signal Wakeup / `<35 ms` Lock)** — Pressing `Esc`, clicking **🛑 急停**, or typing `"急停"` fires an async-signal-safe `SIGUSR1` self-pipe that immediately writes `Goal_Position = Present_Position` (locking the arm in place mid-air instead of disabling torque). Torque is disabled only on explicit **⏏ 断开连接** / `Ctrl+C` (broadcast `Torque_Enable=0` + `Lock=0`).
3. **Exclusive V4L2 Camera Ownership & Honest Vision** — `vla-runtime` exclusively owns `TOP` + `WRIST` cameras and atomically relays oriented JPEG frames via `/dev/shm` (`already_oriented=True`, zero `EBUSY`, zero double-180° flip). System-2 VLM sees **only `TOP` + `WRIST`**; the optional third-person `MAIN` camera is strictly human-only.

---

## Architecture

### 1. Three-Layer Embodied Overview (System 2 / System 1 / System 0)

```mermaid
flowchart TB
    subgraph ENTRY["External Entry · Web Console & Startup Gate (127.0.0.1:8178)"]
        UI["Alice Sorting Factory Harness UI<br/>Startup Config Gate + VLM Switcher<br/>Natural-Language Chat & Zero-LLM Direct Bar"]
    end

    subgraph S2["SYSTEM 2 · Cognitive Brain (core-harness + FastAPI Gateway)"]
        SNAP["WorldSnapshot<br/>6-DOF Joints · Rest Envelope · Inventory"]
        PROMPT["Minimal System Prompt Compiler<br/>TOP+WRIST Only · 4 Atomic Tools"]
        REACT["Standard Tool-Calling Loop (≤8 Rounds)<br/>OpenAI / DeepSeek / Gemini / Ollama"]
        GATE["ToolExecutor Gate<br/>Schema Validation · E-Stop Interlock · Exact call_id Dedup"]
        VLM["Dual-Camera VLM Inspector<br/>TOP + WRIST Only (MAIN Excluded)"]
        SNAP --> PROMPT --> REACT --> GATE
        GATE --> VLM --> REACT
    end

    subgraph S1["SYSTEM 1 · 30 Hz Cerebellum (vla-runtime/.venv · LeRobot 0.6.1)"]
        ACTOR["Single-Owner Hardware Actor<br/>so101-control-actor (0 Cross-Thread Races)"]
        PASS["Native SOFollower.send_action Passthrough<br/>Zero Software Slew Clip · Full PD Pinch Preload<br/>Hardware Gripper Protection Registers"]
        WATCH["PassiveRestWatcher (Optional stop_on_rest)<br/>Excursion ≥20° → Rest Settled 0.6s · Default 20s Cap<br/>Zero Grasp-Attempt / Mid-Air Stall Heuristics"]
        ACTOR --> PASS --> WATCH
    end

    subgraph S0["SYSTEM 0 · Deterministic Physical Safety Spine"]
        RETRACT["3-Waypoint Anti-Scrape Return-to-Rest<br/>Optional Release → Pan-Locked Lift (z≥98mm)<br/>→ Closed-Loop Shoulder-Settle Barrier → Soft Touchdown"]
        ESTOP["SIGUSR1 Lock-Free Hold-Position E-Stop<br/>Goal_Position = Present_Position (<35 ms)<br/>Broadcast Torque_Enable=0 on Explicit Disconnect"]
    end

    UI -->|"Natural Language (SSE)"| SNAP
    UI -->|"Zero-LLM Direct REST (<35 ms)<br/>Pick SKU / Return-to-Rest / Pause"| ACTOR
    UI -->|"Esc / E-Stop (<1 ms SIGUSR1)"| ESTOP
    GATE -->|"Canonical English Task"| ACTOR
    GATE -->|"return_arm_to_rest"| RETRACT
    ACTOR <-->|"<35 ms Bidirectional Preemption<br/>0 ms Torque Drop"| RETRACT
    ESTOP -->|"Instant Preempt"| ACTOR
    WATCH -.->|"Real Joints · stop_reason · Hz"| REACT
    RETRACT -.->|"reached_rest / shoulder_lag_hold"| REACT
```

### 2. Minimalist ReAct Loop & 4 Single-Purpose Tools

Each registered tool performs **one job** (no hidden `checkpoint_vlm` callbacks inside VLA execution, no 3-second semantic dedup swallowing repeated debug picks, and no hardcoded `X1–X7` exit bureaucracy):

```mermaid
flowchart TD
    IN["User Prompt / Action Template"] --> PRE{"Session Busy?"}
    PRE -->|Yes| CANCEL["Preempt <35 ms:<br/>cancel_turn + cancel_task (Hold Position)"] --> S1
    PRE -->|No| S1

    S1["S1 · REASON (System-2 LLM/VLM)<br/>Refreshes WorldSnapshot Every Round (≤8 Rounds)"]
    S1 -->|"No tool_calls"| DONE["Clean Natural Exit<br/>Stream Concise Operator Reply"]
    S1 -->|"function_call"| S2["S2 · ToolExecutor Gate<br/>Pydantic Schema + E-Stop Check + call_id Dedup"]

    S2 --> T1["T1 · get_arm_pose_status()<br/><2 ms read-only 6-DOF & Rest check"]
    S2 --> T2["T2 · inspect_sorting_station(reason?)<br/>TOP + WRIST VLM inventory & foreign objects"]
    S2 --> T3["T3 · execute_vla_pick_and_place(sku_id, max_duration_s=20)<br/>Native 30 Hz LeRobot VLA (zero clip, zero hidden VLM)"]
    S2 --> T4["T4 · return_arm_to_rest(reason?)<br/>3-waypoint anti-scrape retract + shoulder barrier"]

    T1 --> S4["S4 · OBSERVE<br/>Append Verbatim role='tool' Telemetry"]
    T2 --> S4
    T3 --> S4
    T4 --> S4
    S4 -->|"Next Round"| S1
```

### 3. Single-Owner 4-State Hardware Actor (`vla-runtime/vla_runtime/worker.py`)

```mermaid
stateDiagram-v2
    [*] --> IDLE : connect() + initial hold_current_position()
    IDLE --> VLA_RUN : run_task(canonical_en_task)
    IDLE --> GO_REST : return_to_rest
    VLA_RUN --> IDLE : early_stop_rest / timeout / cancel_task
    VLA_RUN --> VLA_RUN : run_task(new_sku) [<35 ms hot-switch]
    VLA_RUN --> GO_REST : return_to_rest [<35 ms preempt]
    GO_REST --> IDLE : retracted_to_rest / shoulder_lag_hold / cancel_task
    GO_REST --> VLA_RUN : run_task(sku) [<35 ms preempt]
    IDLE --> ESTOP_HOLD : SIGUSR1 / estop
    VLA_RUN --> ESTOP_HOLD : SIGUSR1 / estop [<35 ms lock]
    GO_REST --> ESTOP_HOLD : SIGUSR1 / estop [<35 ms lock]
    ESTOP_HOLD --> IDLE : reset_estop (operator confirmed)
    ESTOP_HOLD --> [*] : shutdown / SIGTERM (broadcast torque off)
    IDLE --> [*] : shutdown / SIGTERM (broadcast torque off)
```

---

## Canonical 3-SKU Sorting Protocol (`dual-snack-sorting-sort-v1`)

System 2 and the direct REST endpoints strictly validate all VLA dispatches against the canonical English instructions trained into the policy (`hardware/profiles/so101-sort-en3.json`):

| SKU ID | Item | Target Bin | Canonical English Instruction Sent to VLA |
|---|---|---|---|
| `guoren` | Macadamia Crisp (夏威夷果仁酥 · 棕色包装) | `left` (1 号左仓) | `Put the brown macadamia snack into the left box.` |
| `nangua` | Pumpkin Seed Crisp (南瓜仁酥 · 绿白包装) | `middle` (2 号中仓) | `Put the pumpkin seed crisp into the middle box.` |
| `mahua` | Yellow Twist Snack (小麻花 · 黄色包装) | `right` (3 号右仓) | `Put the yellow twist snack into the right box.` |

---

## Quick Start / 快速上手

### Prerequisites

- **OS**: Linux (tested on Ubuntu with V4L2 + `uv` / Python 3.11+ & Node.js 20+)
- **Hardware**: SO-101 follower arm (Feetech STS3215 serial bus), `TOP` overhead USB camera + `WRIST` mounted USB camera (640×480 MJPG), optional `MAIN` human-observer camera
- **GPU**: NVIDIA CUDA GPU recommended for 30 Hz local VLA inference (`SmolVLA` ~2.4 GB VRAM)

### 1. Install Isolated Environments

```bash
git clone https://github.com/Yanshi-Robotics/alice-sorting-factory.git
cd alice-sorting-factory

# 1. Install System-2 backend (.venv), core-harness, and frontend deps
make setup

# 2. Install isolated System-1 vla-runtime/.venv (LeRobot 0.6.1 + PyTorch)
make setup-vla
```

### 2. Pull or Import VLA Weights

Weights are intentionally excluded from Git and tracked via [`policies/MANIFEST.json`](policies/MANIFEST.json):

```bash
# Option A: Pull default SmolVLA checkpoint from Hugging Face & verify SHA-256
make pull-policy

# Option B: Import from an existing local checkpoint directory
python3 scripts/pull_policy.py --from-local /path/to/your/smolvla-checkpoint

# Verify local weights integrity
python3 scripts/pull_policy.py --verify-only
```

Place the offline VLM backbone (`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`) under `policies/base/smolvlm2-500m/` so warm-loading runs 100% offline with zero Hub stalls.

### 3. Configure Hardware & Models (`config/config.yaml`)

```bash
cp config/config.example.yaml config/config.yaml
```

Inspect your persistent Linux device paths so USB re-plugging never shifts ports:

```bash
ls -l /dev/serial/by-id/     # Copy into config/config.yaml -> robot.follower_port
ls -l /dev/v4l/by-path/      # Copy into config/config.yaml -> cameras.top / wrist / main
```

Also place your calibrated SO-101 follower JSON at `hardware/calibration/follower/so101-follower.json` (gitignored).

Key `config/config.yaml` parameters:

```yaml
startup:
  auto_enter_on_pass: false    # Keep false so startup NEVER auto-engages torque

ai:
  provider: "openai"           # openai | deepseek | gemini | ollama
  model: "gpt-6.2-sol"         # Also switchable directly in the UI Startup Gate
  reasoning_effort: "low"      # none (gpt-5.4) | low | medium | high

robot:
  follower_port: "/dev/serial/by-id/..."
  max_duration_s: 20.0         # Native VLA rollout cap (covers 14.07s max demo)
  stop_on_rest: true           # Set false for pure fixed-duration native rollout
```

### 4. Configure API Keys (Strictly Isolated from Git & `config.yaml`)

Choose **any one** method (keys are never written into `config/config.yaml` or returned by any HTTP API):

- **Web UI**: Click **🔑 录入 API Key** on the Startup Gate or top bar (writes `0600` files to gitignored `.api.key/` and injects into the running process).
- **Local files**: Save raw keys in `.api.key/openai.key`, `.api.key/deepseek.key`, or `.api.key/gemini.key`.
- **Environment variables**: Export `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, or `GEMINI_API_KEY`.
- **100% Local Offline**: Select `Ollama · qwen3-vl:8b` in the Startup Gate with `ollama serve` running locally.

### 5. Launch & Operate

```bash
# Build frontend & run unified single-process app on http://127.0.0.1:8178
make start

# Or launch directly if frontend/dist is already built
make run

# Developer HMR mode (backend :8179 + Vite :8178)
make dev
```

Open **`http://127.0.0.1:8178`**:

1. **Startup Gate (`PASS` / `SHALL NOT PASS`)**:
   - Switch between VLM/LLM models (`gpt-6.2-sol`, `gpt-6.2-astra`, `gpt-5.4`, `deepseek-v4-pro`, `deepseek-flash`, `gemini-3.8-flash`, `ollama qwen3-vl:8b`) right on the gate; changes auto-sync to `config/config.yaml` and re-probe live connectivity.
   - Hardware remains **completely disconnected** until you confirm the desk is clear and click **✅ PASS · 进入主控台**.
2. **Cockpit (`🏠 主控台`)**:
   - **Zero-LLM Direct Control Bar**: Click **🥜 直抓果仁 / 🎃 直抓南瓜 / 🥨 直抓麻花 / 🔍 双摄扫描 / ⏸ 暂停持位 / ↩ 回 Rest / 🛑 急停** to directly command the actor (`<35 ms` hot-switch, zero LLM latency).
   - **Natural-Language ReAct Chat**: Ask Alice to inspect the mat, sort specific snacks, or run a full multi-item sorting pass; expand `ReAct 闭环链` to inspect every tool call and reasoning summary.
   - **Emergency Stop (`Esc` / 🛑)**: Locks current joints in place mid-air and freezes chat until you choose **恢复** (resume) or **断开连接** (disable torque & release serial/cameras).
3. **Interactive Architecture (`🗺 Harness 架构`)**:
   - Three progressive interactive SVG diagrams (3-Tier Overview, Standalone ReAct State Machine & 4 Tools, Full 16-Node Engineering Orchestration) — click any node to inspect live `System Prompt`, `WorldSnapshot`, and Tool JSON Schemas.
4. **Trace Debugger (`📜 交互与追踪`)**:
   - Full redacted timeline of LLM turns, CoT, tool calls, VLM scans, and IPC transitions.

---

## Repository Structure

```text
alice-sorting-factory/
├── core-harness/       # Pure-Python System-2 package (SKU registry, VLM & Prompt compiler, IPC codec)
├── backend/            # FastAPI gateway (conversation_hub, tool_executor, CameraHub, VlaSupervisorManager)
├── vla-runtime/        # Self-contained System-1/0 SO-101 runtime (LeRobot 0.6.1 zero-clip driver, 3-wp retract, 4-state actor)
├── frontend/           # React 19 + TypeScript + Vite console (Alice Sorting Factory Harness + interactive SVGs)
├── config/             # config.example.yaml template (local config.yaml is gitignored)
├── hardware/           # Camera templates, station profile (so101-sort-en3.json), gitignored calibration slot
├── policies/           # Per-architecture weight slots (base/, smolvla/, pi05/, groot/) + MANIFEST.json
├── scripts/            # setup_vla.py, pull_policy.py, audit_oss_release.py, dev.py
└── Makefile            # Unified setup / build / run / test / audit-oss entrypoints
```

---

## Testing & Open-Source Hygiene

All 4 layers have automated offline test suites (zero serial or GPU required, rollout logs isolated to temp directories):

```bash
make test       # core-harness + backend + vla-runtime (incl. 12-pose URDF FK anti-scrape & <35 ms IPC hot-switch) + frontend
make build      # TypeScript check (tsc --noEmit) + Vite production build
make audit-oss  # Scan tracked/candidate files for secret leaks, host paths, USB serials, or >50 MB blobs
```

---

## Roadmap

- **v1.3.0 (Current · Phase 1 Harness)**: Minimalist 3-primitive architecture, native LeRobot `0.6.1` zero-clip passthrough, 3-waypoint anti-scrape Return-to-Rest with closed-loop shoulder barrier, `<35 ms` bidirectional hot-switch, zero-LLM direct control bar, Startup Gate VLM switcher, and interactive 3-diagram Harness inspector.
- **Next (Phase 2)**: Full 3D Cyber Sorting Control Bay (Three.js/R3F + VRM 1.0 Alice digital twin) and multi-tier real-time voice interaction.

---

## License & Attribution

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).  
Third-party CC0 textures, SO-101 URDF geometry provenance, and model attributions are documented in [`assets/licenses/ATTRIBUTION.md`](assets/licenses/ATTRIBUTION.md).
