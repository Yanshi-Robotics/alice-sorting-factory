<div align="center">

# Alice Sorting Factory Harness

**Minimalist 3-Layer Embodied Agent Harness for Real-World SO-101 VLA Manipulation**

[![Version](https://img.shields.io/badge/version-v1.4.0-2563eb?style=flat-square)](https://github.com/Yanshi-Robotics/alice-sorting-factory/releases/tag/v1.4.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-16a34a?style=flat-square)](LICENSE)
[![LeRobot](https://img.shields.io/badge/LeRobot-0.6.1%20Native%20Passthrough-059669?style=flat-square)](#architecture)
[![UI](https://img.shields.io/badge/UI-3D%20GUI%20%2B%202D%20Debug-7c3aed?style=flat-square)](#5-launch--operate)

<a href="README.md"><img src="https://img.shields.io/badge/Language-English-2f81f7?style=flat-square" alt="English"></a>
<a href="docs/i18n/zh/README.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-e67e22?style=flat-square" alt="简体中文"></a>

</div>

---

`Alice Sorting Factory Harness` bridges the engineering gap between a trained Vision-Language-Action (VLA) checkpoint (`SmolVLA` / `π₀.₅` / `GR00T N1.7`) and a reliable, operator-safe physical desktop robot. It pairs a thin **System-2** VLM/LLM Tool-Calling brain (`TOP` + `WRIST` dual-camera perception, 4 single-purpose atomic tools) with a self-contained **System-1 / System-0** hardware actor (`vla-runtime/`, native LeRobot `0.6.1` zero-clip passthrough, `<35 ms` zero-torque-drop hot-switching, 3-waypoint anti-scrape Return-to-Rest, and `<1 ms` `SIGUSR1` hold-position E-Stop).

## Why Minimalist Harness? (3 Physical Minimal Invariants)

Running a raw `lerobot-record` loop only executes one fixed English prompt and drops motor torque on exit. Conversely, over-engineering a harness with software slew clipping, heuristic grasp-attempt counters, or hidden nested VLM callbacks degrades native VLA pinch force and triggers mid-air false aborts.

`v1.3.1` strips everything down to **native LeRobot `0.6.1` passthrough** plus **3 non-negotiable physical invariants**:

1. **Single-Owner `SOFollower` Handle (`0 ms` Torque Drop)** — One thread (`so101-control-actor`) exclusively owns the serial bus across `IDLE ↔ VLA_RUN ↔ GO_REST ↔ ESTOP_HOLD`. Switching tasks or returning to Rest **never** calls `robot.disconnect()`, keeping `Torque_Enable = 1` continuous so the arm never drops onto the desk.
2. **Hold-Position E-Stop (`<1 ms` Signal Wakeup / `<35 ms` Lock)** — Pressing `Esc`, clicking **E-Stop**, or sending a stop command fires an async-signal-safe `SIGUSR1` self-pipe that immediately writes `Goal_Position = Present_Position` (locking the arm in place mid-air instead of disabling torque). Torque is released only on explicit **Disconnect** / `Ctrl+C` (broadcast `Torque_Enable=0` + `Lock=0`).
3. **Exclusive V4L2 Camera Ownership & Honest Vision** — `vla-runtime` exclusively owns `TOP` + `WRIST` cameras and atomically relays upright JPEG frames via `/dev/shm` (`already_oriented=True`, zero `EBUSY` races, zero double-180° flip). System-2 VLM sees **only `TOP` + `WRIST`**; the optional third-person `MAIN` camera is strictly human-only.

---

## Architecture

The web console (`🗺 Architecture` tab) renders these three progressive diagrams interactively — clicking any node opens its live compiled `System Prompt`, `WorldSnapshot`, Tool JSON Schemas, and source contract.

### 1. Three-Layer Embodied Architecture Overview (System 2 / System 1 / System 0)

<div align="center">
  <img src="assets/readme/diagrams/en/01-three-layer-overview.svg" alt="Alice Sorting Factory Harness v1.3.1 — Three-Layer Embodied Architecture Overview" width="960">
</div>

### 2. Minimalist ReAct Loop & 4 Single-Purpose Registered Tools

Each registered tool performs **one atomic job** — zero hidden `checkpoint_vlm` callbacks inside VLA execution, zero 3-second semantic dedup swallowing consecutive picks of the same SKU, and zero `X1–X7` exit bureaucracy:

<div align="center">
  <img src="assets/readme/diagrams/en/02-react-state-machine.svg" alt="Alice Sorting Factory Harness v1.3.1 — Minimalist ReAct Loop & 4 Single-Purpose Tools" width="960">
</div>

### 3. Full 16-Node Engineering Orchestration & Concurrency Safety Graph

<div align="center">
  <img src="assets/readme/diagrams/en/03-engineering-orchestration.svg" alt="Alice Sorting Factory Harness v1.3.1 — Full 16-Node Engineering Orchestration & Concurrency Safety Graph" width="960">
</div>

---

## Canonical 3-SKU Sorting Protocol (`dual-snack-sorting-sort-v1`)

System 2 and the Zero-LLM direct REST endpoints strictly validate all VLA dispatches against the canonical English instructions trained into the policy (`hardware/profiles/so101-sort-en3.json`):

| SKU ID | Item | Target Bin | Canonical English Instruction Sent to VLA |
|---|---|---|---|
| `guoren` | Macadamia Crisp (brown pouch) | `left` (Bin 1) | `Put the brown macadamia snack into the left box.` |
| `nangua` | Pumpkin Seed Crisp (green/white pouch) | `middle` (Bin 2) | `Put the pumpkin seed crisp into the middle box.` |
| `mahua` | Fried Dough Twist (yellow pouch) | `right` (Bin 3) | `Put the yellow twist snack into the right box.` |

---

## Quick Start

### Prerequisites

- **OS**: Linux (tested on Ubuntu with V4L2, Python 3.11+, `uv` optional, Node.js 20+)
- **Hardware**: SO-101 follower arm (Feetech STS3215 serial bus), `TOP` overhead USB camera + `WRIST` mounted USB camera (640×480 MJPG), optional third-person `MAIN` camera
- **GPU**: NVIDIA CUDA GPU recommended for 30 Hz local VLA inference (`SmolVLA` ~2.4 GB VRAM)

### 1. Install Isolated Environments

```bash
git clone https://github.com/Yanshi-Robotics/alice-sorting-factory.git
cd alice-sorting-factory

# 1. Install System-2 backend (.venv), core-harness, and frontend dependencies
make setup

# 2. Install isolated System-1 vla-runtime/.venv (LeRobot 0.6.1 + PyTorch)
make setup-vla
```

### 2. Pull or Import VLA Weights

Model weights are excluded from Git and tracked via [`policies/MANIFEST.json`](policies/MANIFEST.json):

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

Inspect persistent Linux device paths so USB re-plugging never shifts ports:

```bash
ls -l /dev/serial/by-id/     # Copy into config/config.yaml -> robot.follower_port
ls -l /dev/v4l/by-path/      # Copy into config/config.yaml -> cameras.top / wrist / main
```

Place your calibrated SO-101 follower JSON at `hardware/calibration/follower/so101-follower.json` (gitignored).

Key `config/config.yaml` parameters:

```yaml
startup:
  auto_enter_on_pass: false    # Keep false so startup NEVER auto-engages torque

ai:
  provider: "openai"           # Text dialogue & ReAct planner: openai | deepseek | gemini | ollama
  model: "gpt-6.2-sol"         # Also switchable live in the UI Gate, Settings & Debug Console
  reasoning_effort: "low"      # none (gpt-5.4) | low | medium | high

vlm:
  provider: "openai"           # Decoupled TOP+WRIST vision model (mix freely with any voice/LLM tier)
  model: "gpt-6.2-astra"       # e.g. gpt-6.2-astra | gpt-6.2-sol | gemini-3.8-flash | qwen3-vl:8b
  reasoning_effort: "low"
  max_image_dim: 768           # 384–1280 px (higher resolution improves 3-bin boundary accuracy)
  detail: "high"               # low | auto | high (TOP overhead frame detail)

voice:
  interaction_mode: "voice"    # voice | text
  voice_tier: "cloud_realtime" # cloud_realtime | gemini_live | hybrid_balanced | local_offline
  realtime_model: "gpt-realtime"
  realtime_voice: "marin"      # marin | shimmer | coral | sage | ballad | alloy | verse | cedar

robot:
  follower_port: "/dev/serial/by-id/..."
  max_duration_s: 20.0         # Native VLA rollout cap (covers 14.07s max human demo)
  stop_on_rest: true           # Set false for pure fixed-duration native rollout
```

### 4. Configure API Keys (Strictly Isolated from Git & `config.yaml`)

Choose **any one** method (keys are never written to `config/config.yaml` or returned over HTTP):

- **Web UI**: Click **🔑 Keys** on the Startup Gate or top bar (writes `0600` files to gitignored `.api.key/` and injects into the running process).
- **Local files**: Save raw keys in `.api.key/openai.key`, `.api.key/deepseek.key`, or `.api.key/gemini.key`.
- **Environment variables**: Export `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, or `GEMINI_API_KEY`.
- **100% Local Offline**: Select `Ollama · qwen3-vl:8b` on the Startup Gate with `ollama serve` running locally.

### 5. Launch & Operate (Unified 3D GUI + Built-in Maintenance / Debug View)

```bash
# Single unified entrypoint (opens the 3D Cyber Factory GUI on http://127.0.0.1:8178)
make start        # Build frontend + start unified server
make run          # Start immediately if frontend/dist is already built
make dev          # Developer HMR mode (backend :8179 + Vite :8178)

# Optional headless/CLI shortcut to boot directly into 2D Debug (zero Three.js chunks loaded)
python3 scripts/launch.py --mode debug   # or: make run-debug
```

Open **`http://127.0.0.1:8178`**:

1. **3D Cyber Gate Entrance (Decoupled Voice/Dialogue vs. TOP+WRIST VLM)**:
   - Wasteland Workwear Alice (`alice-wasteland-v1.vrm`) stands guard outside the rain-slick armored blast gate.
   - Select interaction mode (`Voice + Text` or `Text Only`), independently choose **Voice / Dialogue tier** (`OpenAI Realtime WebRTC/WS`, `Gemini 3.8 Live`, `DeepSeek + Local SenseVoice/Kokoro`, `Ollama 100% Offline`) and **TOP+WRIST Vision Model (`vlm:`)** (mix any provider/model freely, e.g., Gemini Live voice + OpenAI `gpt-6.2-astra` VLM or local `qwen3-vl:8b`), paste API keys inline or via **🔑 API Key Manager**, and pass dual-lane `POST /api/config/check` readiness checks before unlocking the blast gate and connecting SO-101.
2. **3D Sorting Workshop, Left 3-Screen Control-Room Bay & Hardened Closed-Loop ReAct**:
   - **Left 3-Screen Control-Room Rig**: Three directly visible live 3D displays — left stacked `TOP` (overhead) & `WRIST` (eye-in-hand) canted inward + right hero `MAIN` display — driven by multiplexed `/ws/cameras?roles=top,wrist,main&fps=12`. Click the rig anytime to enter `monitor_inspector` close-up with top floating camera/exit controls.
   - **Real-Time Voice + WASM Lip-Sync + Closed-Loop ReAct**: Full-duplex 4-tier speech with `wlipsync@1.3.1` 5-vowel visemes, 11 single-slot VRMA animations, optional local BlazeFace eye-gaze tracking, WebRTC/SSE tool-calling state machine with `stale` inventory rescan enforcement, post-timeout anti-ghost-pick guards, unified `tool_exec` tracing, Proactive Host Engine (auto-silenced while arm is busy) + 60s AFK waiting-outside power-saving guard, Pure Showcase Mode (`H`), and `<1 ms` voice/`Esc` E-Stop fast-path.
   - **Quick Control Drawer & Draft-Transaction Settings Center**: Zero-LLM direct single-SKU pick / scan / pause / return-rest / disconnect controls; Settings Center with explicit `Cancel`/`Save` draft transactions, independent Voice & VLM selectors, per-voice audition (`POST /api/voice/test`), Kokoro speed/volume sliders, live mic level meter, backend-authoritative 6-slot active pipeline + GPU VRAM telemetry, and webcam selector.
3. **Discreet Maintenance Switch (`🔧 维修`) ↔ 2D Debug Console (Shared Session & Traces)**:
   - Click the subtle bottom-left **`🔧 维修`** button anywhere in the 3D GUI to switch seamlessly in-place into the 2D Engineering Debug Console (with zero hardware disconnect / zero torque drop). Both views share the exact same backend channel, `station-01` conversation history (including mirrored WebRTC voice turns and SSE streaming text turns), and `DebugTraceLedger` (`📜 Traces`) + 3 interactive Harness architecture diagrams. Click **`🏭 Back to 3D GUI`** to return anytime.

---

## Repository Structure

```text
alice-sorting-factory/
├── core-harness/       # Pure-Python System-2 package (SKU registry, VLM & EN/ZH prompt compiler, IPC codec)
├── backend/            # FastAPI gateway (conversation_hub, tool_executor, CameraHub, VlaSupervisorManager)
├── vla-runtime/        # Self-contained System-1/0 SO-101 runtime (LeRobot 0.6.1 zero-clip driver, 3-wp retract, 4-state actor)
├── frontend/           # React 19 + TypeScript + Vite console (bilingual EN/ZH Harness UI + interactive SVGs)
├── assets/readme/      # Publication-grade standalone EN & ZH architecture SVGs
├── docs/i18n/zh/       # Simplified Chinese documentation
├── config/             # config.example.yaml template (local config.yaml is gitignored)
├── hardware/           # Camera templates, station profile (so101-sort-en3.json), gitignored calibration slot
├── policies/           # Per-architecture weight slots (base/, smolvla/, pi05/, groot/) + MANIFEST.json
├── scripts/            # setup_vla.py, pull_policy.py, generate_readme_diagrams.py, audit_oss_release.py, dev.py
└── Makefile            # Unified setup / build / run / test / audit-oss entrypoints
```

---

## Testing & Open-Source Hygiene

All 4 layers include automated offline test suites (zero serial or GPU required, rollout logs isolated to temp directories):

```bash
make test       # core-harness + backend + vla-runtime (incl. 12-pose URDF FK anti-scrape & <35 ms IPC hot-switch) + frontend
make build      # TypeScript check (tsc --noEmit) + Vite production build
make audit-oss  # Scan tracked/candidate files for secret leaks, host paths, USB serials, or >50 MB blobs
```

To regenerate the standalone EN & ZH README SVGs after editing diagram layouts:

```bash
python3 scripts/generate_readme_diagrams.py
```

---

## Roadmap

- **v1.4.0 (Current · Phase 2A 3D GUI, Decoupled VLM/Voice & Hardened ReAct)**: Full 3D Cyber Gate Entrance & Sorting Workshop (`cyber-gate-exterior-v2.glb`, `sorting-workshop-interior-v2.glb`), Wasteland Workwear Alice VRM 1.0 (`alice-wasteland-v1.vrm`) + 11 single-slot `.vrma` clips, Left 3-Screen Security Control-Room Bay (`tri-monitor-console-v1.glb` fed by `/ws/cameras`), decoupled `vlm:` vs. 4-tier real-time voice (`OpenAI Realtime` / `Gemini 3.8 Live` / `DeepSeek + SenseVoice/Kokoro` / `Ollama Offline`) + WASM `wLipSync`, hardened closed-loop ReAct (`stale` rescan, anti-ghost-pick, unified `tool_exec` traces, SSE streaming), draft-transaction Settings Center with per-voice audition & GPU VRAM telemetry, Pure Showcase Mode (`H`), and dual launch scripts (`make run-gui` vs. zero-WebGL `make run-debug`).
- **v1.3.1 (Phase 1 Harness)**: Minimalist 3-primitive architecture, native LeRobot `0.6.1` zero-clip passthrough, 3-waypoint anti-scrape Return-to-Rest with closed-loop shoulder barrier, `<35 ms` bidirectional hot-switch, zero-LLM direct control bar, bilingual **EN / 中文** console, and EN/ZH SVG architecture docs.

---

## License & Attribution

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).  
Third-party CC0 textures, SO-101 URDF geometry provenance, and model attributions are documented in [`assets/licenses/ATTRIBUTION.md`](assets/licenses/ATTRIBUTION.md).
