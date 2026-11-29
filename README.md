<div align="center">

# Alice Sorting Factory Harness

**Minimalist 3-Layer Embodied Agent Harness for Real-World SO-101 VLA Manipulation**

[![Version](https://img.shields.io/badge/version-v1.3.1-2563eb?style=flat-square)](https://github.com/Yanshi-Robotics/alice-sorting-factory/releases/tag/v1.3.1)
[![License](https://img.shields.io/badge/license-Apache--2.0-16a34a?style=flat-square)](LICENSE)
[![LeRobot](https://img.shields.io/badge/LeRobot-0.6.1%20Native%20Passthrough-059669?style=flat-square)](#architecture)
[![UI](https://img.shields.io/badge/Console-Bilingual%20EN%20%2F%20%E4%B8%AD%E6%96%87-7c3aed?style=flat-square)](#5-launch--operate)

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
  provider: "openai"           # openai | deepseek | gemini | ollama
  model: "gpt-6.2-sol"         # Also switchable live in the UI Startup Gate & Cockpit
  reasoning_effort: "low"      # none (gpt-5.4) | low | medium | high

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

### 5. Launch & Operate

```bash
# Build frontend & start unified single-process app on http://127.0.0.1:8178
make start

# Or launch directly if frontend/dist is already built
make run

# Developer HMR mode (backend :8179 + Vite :8178)
make dev
```

Open **`http://127.0.0.1:8178`**:

1. **Instant Bilingual Toggle (`🌐 EN / 中文`)**:
   - Available on both the Startup Gate and top bar. Switching languages updates the entire web console (Cockpit, Architecture diagrams, Traces) **and** syncs `PUT /api/settings` so the System-2 Prompt Compiler immediately switches between English and Simplified Chinese.
2. **Startup Gate (`PASS` / `SHALL NOT PASS`)**:
   - Switch VLM/LLM presets (`gpt-6.2-sol`, `gpt-6.2-astra`, `gpt-5.4`, `deepseek-v4-pro`, `deepseek-flash`, `gemini-3.8-flash`, `ollama qwen3-vl:8b`) directly on the gate; selections auto-sync to `config/config.yaml` and re-probe live connectivity.
   - Hardware remains **completely disconnected** until you verify the desk is clear and click **✅ PASS · Enter Cockpit**.
3. **Cockpit (`🏠 Cockpit`)**:
   - **Zero-LLM Direct Control Bar**: Click **Macad. / Pumpk. / Twist / Scan / Pause Hold / Return Rest / E-Stop** to command the actor directly (`<35 ms` hot-switch, zero LLM latency).
   - **Natural-Language ReAct Chat**: Ask Alice to scan the station, sort a specific SKU, or run a full multi-item sorting pass; expand `ReAct Chain` to inspect every tool payload and reasoning trace.
   - **Emergency Stop (`Esc` / E-Stop)**: Locks live joints mid-air and freezes chat until you choose **Resume** (keep torque) or **Disconnect** (broadcast `Torque_Enable=0` & release serial/cameras).
4. **Interactive Architecture (`🗺 Architecture`) & Trace Debugger (`📜 Traces`)**:
   - Click any diagram node to inspect live compiled prompts and contracts; inspect or export redacted JSONL interaction traces in the `Traces` tab.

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

- **v1.3.1 (Current · Phase 1 Harness)**: Minimalist 3-primitive architecture, native LeRobot `0.6.1` zero-clip passthrough, 3-waypoint anti-scrape Return-to-Rest with closed-loop shoulder barrier, `<35 ms` bidirectional hot-switch, zero-LLM direct control bar, Startup Gate VLM switcher, live bilingual **EN / 中文** console & System-2 prompt toggle, and publication-grade EN/ZH SVG architecture docs.
- **Next (Phase 2)**: Full 3D Cyber Sorting Control Bay (Three.js/R3F + VRM 1.0 Alice digital twin) and multi-tier real-time voice interaction.

---

## License & Attribution

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).  
Third-party CC0 textures, SO-101 URDF geometry provenance, and model attributions are documented in [`assets/licenses/ATTRIBUTION.md`](assets/licenses/ATTRIBUTION.md).
