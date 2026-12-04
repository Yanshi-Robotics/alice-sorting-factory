# Alice Sorting Factory

[![Release](https://img.shields.io/badge/Release-v1.4.1-2563eb?style=flat-square)](https://github.com/Yanshi-Robotics/alice-sorting-factory/releases/tag/v1.4.1) [![License](https://img.shields.io/badge/License-Apache--2.0-16a34a?style=flat-square)](LICENSE) [![LeRobot](https://img.shields.io/badge/LeRobot-0.6.1-059669?style=flat-square)](docs/architecture.md) [![UI](https://img.shields.io/badge/UI-3D%20Factory%20%2B%20Naive%20Mode-7c3aed?style=flat-square)](docs/configuration.md)

English · [简体中文](docs/i18n/zh/README.md)

**An open-source 3D Physical-AI sorting application and safety harness for the desktop SO-101 robot arm.** It pairs **3D Factory Mode** (`3d-factory`, default — Cyber Gate & Sorting Workshop, `Wasteland Alice` VRM 1.0, 4-tier real-time voice, live 3-screen camera bay, and 3-model VLA control/compare) and zero-WebGL **Naive Mode** (`naive` — lightweight engineering console & side-by-side benchmark bench) with decoupled **System 2** Vision (`vlm:`) + Voice/Dialogue tool calling and a self-contained **System 1 / System 0** LeRobot `0.6.1` hardware runtime (`vla-runtime/`).

**Scope & verification boundary**: Targets Linux (`x86_64`) with a physical SO-101 follower arm, `TOP` + `WRIST` USB cameras, and an NVIDIA CUDA GPU (`16 GB` RTX 5070 Ti verified for all 3 V2 models sequentially). Supports all three published Season 1 V2 policies in [`policies/MANIFEST.json`](policies/MANIFEST.json) with zero-drop `IDLE` hot-switching and direct side-by-side comparison: **SmolVLA V2** ([`yanshi-robotics/so101-smolvla-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v2) @ `v2.0.0-best-step-017500`, default, all offline gates pass), **π₀.₅ V2 Full-FT** ([`yanshi-robotics/so101-pi05-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-pi05-snack-sorting-v2) @ `v2.0.0-best-step-027000`), and **GR00T N1.7 V2** ([`yanshi-robotics/so101-groot-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-groot-snack-sorting-v2) @ `v2.0.0-best-step-012500`) — all offline-benchmarked on the shared 24-episode V2 dev split (`yanshi-robotics/so101-snack-sorting-v2-dev@v2.0.0`), pending physical robot rollout verification. Startup never opens serial ports or energizes motors; real hardware engages only after all required checks pass and the operator explicitly clicks connect.

[Quick Start](#quick-start) · [Models & Voice Tiers](#models--voice-tiers) · [Architecture](docs/architecture.md) · [Configuration & Hardware](docs/configuration.md) · [Safety & Limits](#safety--current-limits)

<div align="center">
  <img src="assets/readme/images/sorting-workshop-v140.jpg" alt="Alice Sorting Factory v1.4.1 3D Sorting Workshop showing Wasteland Alice, left 3-screen TOP/WRIST/MAIN camera bay, model status pill, and safety controls" width="960">
</div>

*3D Sorting Workshop standby preview (`?qaPreview=workshop`, zero hardware actuation) showing Wasteland Alice VRM 1.0, the left 3-screen `TOP`/`WRIST`/`MAIN` monitor bay, active voice + vision badges, and direct safety controls.*

<details>
<summary>3D Cyber Gate Entrance — Decoupled Voice &amp; VLM Readiness Panel</summary>
<div align="center">
  <img src="assets/readme/images/cyber-gate-v140.jpg" alt="Alice Sorting Factory v1.4.1 3D Cyber Gate Entrance with Wasteland Alice and decoupled Voice/Dialogue vs TOP+WRIST VLM readiness panel" width="960">
</div>
<p>Pre-entry Gate screen displaying independent Voice/Dialogue tier selection, independent <code>TOP+WRIST</code> VLM model selection, and live readiness checks before unlocking SO-101 hardware access.</p>
</details>

---

## What's in v1.4.1

- **Unified VLM System-2 ReAct + Thin Voice Front-End**: Backend `vlm:` (`UnifiedConversationHub` + `StationAgentBridge`) is the sole owner of `TOP + WRIST` visual inspection and multi-step ReAct orchestration across both 3D voice and 2D text modes. End-to-end audio models (`gpt-realtime`, `gemini-3.8-live`) stay strictly thin conversational front-ends (listening, speaking, barge-in, `>= 5 s` silence banter, `<1 ms` E-Stop, and thin bridge tools `dispatch_station_task` / `cancel_station_task` / `get_station_status`) and never directly invoke physical robot or VLM tools.
- **3D Factory Mode + Zero-WebGL Naive Mode**: Boots into **3D Factory Mode** by default (`make run` / `make run-3d-factory` / `python3 scripts/launch.py [3d-factory]`) with Wasteland Alice (`alice-wasteland-v1.vrm`), WASM `wLipSync`, and a live 3-screen camera rig (`TOP`, `WRIST`, `MAIN`), or launches directly into zero-WebGL **Naive Mode** (`make run-naive` / `python3 scripts/launch.py naive`). Operators can also switch bidirectionally in-place (**`🧰 朴素模式`** ↔ **`🏭 3D Factory Mode`**) over the shared `station-01` session without disconnecting SO-101 or dropping torque.
- **3-Model VLA Fleet, Zero-Drop Hot-Switch & Direct Compare (Both Modes)**: Switch between **SmolVLA V2**, **π₀.₅ V2**, and **GR00T N1.7 V2** pre-connect or live during `IDLE` hold (`0 ms` torque drop, zero `robot.disconnect()`) and launch sequential 16 GB VRAM side-by-side trajectory + counterfactual language comparisons directly from **both** **3D Factory Mode** (Gate Block 4, Top Bar VLA chip, Quick Control Drawer, Settings Center, and `⚖️ Compare` Modal) and **Naive Mode** (`Cockpit` + `⚖️ Compare` tab).
- **Hardened Precondition Guards & Per-Run Flight Recorder**: Enforces `precondition_stale_inventory`, `precondition_target_absent`, and `precondition_arm_out_of_rest` invariants before physical dispatch; archives complete correlated structured logs + VLM frames per run (`RunRecorder`, `temp/runs/YYYY-MM-DD/run-.../`) with toggleable rolling camera MP4 caps in Settings; includes draft-transaction Settings (`Cancel`/`Save`, per-voice audition, 6-slot active pipeline + GPU VRAM telemetry), SSE streaming chat with cancel, and Pure Showcase Mode (`H`).
- **3 Physical Minimal Invariants**: Single-owner `SOFollower` thread (`0 ms` torque-drop task switching), `<1 ms` `SIGUSR1` hold-position E-Stop (`Goal_Position = Present_Position`), and exclusive `/dev/shm` V4L2 camera relay (`TOP` + `WRIST` only for VLM; `MAIN` human-only).

---

## Architecture & Harness Orchestration

<div align="center">
  <img src="assets/readme/diagrams/en/01-three-layer-overview.svg" alt="Alice Sorting Factory v1.4.1 — Three-Layer Embodied Architecture Overview" width="960">
</div>

System 2 plans with 4 single-purpose atomic tools (`get_arm_pose_status`, `inspect_sorting_station`, `execute_vla_pick_and_place`, `return_arm_to_rest`), while System 1 runs native zero-clip 30 Hz LeRobot `0.6.1` inference and System 0 handles deterministic 3-waypoint anti-scrape Return-to-Rest and hold-position E-Stop.

<div align="center">
  <img src="assets/readme/diagrams/en/03-engineering-orchestration.svg" alt="Alice Sorting Factory v1.4.1 — Full 16-Node Harness Engineering Orchestration & Concurrency Safety Graph" width="960">
</div>

See [`docs/architecture.md`](docs/architecture.md) for the standalone ReAct state machine diagram (`02`) and full safety invariants (all three diagrams are also interactive inside the Naive Mode **`🗺 Architecture`** tab).

### Published V2 Three-Model VLA Fleet (Shared 24-Episode Dev Split, 192 Frames)

All three models are registered in [`policies/MANIFEST.json`](policies/MANIFEST.json) with SHA-256 verification and evaluated offline on [`yanshi-robotics/so101-snack-sorting-v2-dev@v2.0.0`](https://huggingface.co/datasets/yanshi-robotics/so101-snack-sorting-v2-dev) (physical robot rollout status: `[PENDING PHYSICAL ROLLOUT]`):

| Model | Public Release Repo & Tag | Precision / VRAM | H15 Arm5 MAE | t0 Overall MAE | DN Max | Language Pan Spread | Offline Gates |
|---|---|---|---|---|---|---|---|
| **SmolVLA V2** *(default)* | [`so101-smolvla-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v2) (`v2.0.0-best-step-017500`) | `fp32_expert` / `~2.5 GB` | `4.067°` | `2.592°` | `0.980×` | `17.002°` | **ALL PASS** |
| **π₀.₅ V2 Full-FT** | [`so101-pi05-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-pi05-snack-sorting-v2) (`v2.0.0-best-step-027000`) | `selective_bf16` / `~8.0 GB` | **`3.705°`** | **`2.309°`** | **`0.797×`** | `2.156°` | DN PASS · Lang FAIL |
| **GR00T N1.7 V2** | [`so101-groot-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-groot-snack-sorting-v2) (`v2.0.0-best-step-012500`) | `bf16_sdpa` / `~8.5 GB` | `5.561°` | `4.379°` | `1.530×` (`j4`) | `11.926°` | Lang PASS · DN FAIL |

### Sorting Task (`dual-snack-sorting-sort-v1`)

| SKU ID | Item | Target Bin | Canonical English VLA Instruction |
|---|---|---|---|
| `guoren` | Macadamia Crisp (brown pouch) | `left` (Bin 1) | `Put the brown macadamia snack into the left box.` |
| `nangua` | Pumpkin Seed Crisp (green/white pouch) | `middle` (Bin 2) | `Put the pumpkin seed crisp into the middle box.` |
| `mahua` | Fried Dough Twist (yellow pouch) | `right` (Bin 3) | `Put the yellow twist snack into the right box.` |

---

## Quick Start

**Prerequisites**: Linux (`V4L2`, Python `3.11+`, `uv` optional, Node.js `20+`), calibrated SO-101 follower arm with `TOP` + `WRIST` USB cameras (`640×480` MJPG; optional third-person `MAIN`), and an NVIDIA CUDA GPU (`SmolVLA` `~2.5 GB` VRAM; `π₀.₅` `~8.0 GB`; `GR00T N1.7` `~8.5 GB` — all three run sequentially on a single `16 GB` GPU).

### 1. Install Isolated Environments

```bash
git clone https://github.com/Yanshi-Robotics/alice-sorting-factory.git
cd alice-sorting-factory

make setup            # System-2 backend (.venv), core-harness, and frontend deps
make setup-vla        # Isolated System-1 vla-runtime/.venv (LeRobot 0.6.1 + PyTorch)
make download-models  # Optional: local CPU speech (Silero VAD + SenseVoice + Kokoro v1.1)
```

### 2. Pull or Import VLA Weights

```bash
make pull-policy                                                   # Default SmolVLA V2 (~2.5 GB VRAM)
python3 scripts/pull_policy.py --policy-id pi05-sort-en3-96ep-v2   # π₀.₅ V2 Full-FT (~8.0 GB VRAM)
python3 scripts/pull_policy.py --policy-id groot-sort-en3-96ep-v2  # GR00T N1.7 V2 (~8.5 GB VRAM)

# Or import from a local checkpoint directory:
python3 scripts/pull_policy.py --policy-id smolvla-sort-en3-96ep-v2 --from-local /path/to/checkpoint
```

See [`policies/README.md`](policies/README.md) for offline base dependencies (`policies/base/smolvlm2-500m/`, cached `google/paligemma-3b-pt-224`, and `policies/base/cosmos-reason2-2b-processor/`).

### 3. Configure Hardware & Keys

```bash
cp config/config.example.yaml config/config.yaml
ls -l /dev/serial/by-id/     # Fill robot.follower_port
ls -l /dev/v4l/by-path/      # Fill cameras.top / wrist / main
```

Place your follower calibration JSON at `hardware/calibration/follower/so101-follower.json`. Configure API keys directly on the 3D Gate (**🔑 Keys** → gitignored `.api.key/`, `0600`) or via environment variables (`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`). Full `config.yaml` reference and hardware walkthrough: [`docs/configuration.md`](docs/configuration.md).

### 4. Launch (`3d-factory` default vs `naive`)

```bash
make start                  # Build frontend & launch 3D Factory Mode (default) on http://127.0.0.1:8178
make run                    # Launch 3D Factory Mode immediately if frontend/dist is already built
make run-3d-factory         # Explicit 3D Factory Mode (same as: python3 scripts/launch.py 3d-factory)
make run-naive              # Launch zero-WebGL Naive Mode (same as: python3 scripts/launch.py naive)
make dev                    # Developer HMR in 3D Factory Mode (backend :8179 + Vite :8178)
make dev-naive              # Developer HMR in Naive Mode
```

`scripts/launch.py` and `scripts/dev.py` accept either positional mode (`3d-factory` | `naive`) or `--mode <mode>` (omitting it defaults to `3d-factory`).

---

## Models & Voice Tiers

Voice/Dialogue and `TOP + WRIST` Vision (`vlm:`) are **decoupled** — choose any row below for voice/chat and pair it with any supported VLM (`openai / gpt-6.2-astra` default, `gemini-3.8-flash`, `deepseek-v4-pro`, or local `ollama / qwen3-vl:8b`).

| Voice / Dialogue Tier | API Key / Runtime | Local Speech (`make download-models`) | Transport & Notes |
|---|---|---|---|
| **OpenAI Realtime** *(default)* | `OPENAI_API_KEY` | Not required | WebRTC direct audio with automatic WS relay failover (`gpt-realtime` / `gpt-realtime-mini`) |
| **Gemini 3.8 Live** | `GEMINI_API_KEY` | Not required | Native full-duplex `gemini-3.8-live` audio + tool calling |
| **DeepSeek + Local Speech** | `DEEPSEEK_API_KEY` | Voice mode only *(Text-Only needs none)* | Direct DeepSeek planner + local CPU `Silero VAD` / `SenseVoice` / `Kokoro v1.1` (`0 GB` VRAM) |
| **Ollama 100% Offline** | Local `ollama serve` | Voice mode only *(Text-Only needs none)* | Fully offline local LLM (e.g. `qwen3:4b`) + local CPU speech stack |

---

## Repository Layout

| Path | Role |
|---|---|
| `core-harness/` | Pure-Python System-2 package: SKU registry, EN/ZH prompt compiler, ASR/runtime guards, IPC codec |
| `backend/` | FastAPI gateway: `conversation_hub`, `tool_executor`, decoupled VLM/speech providers, `CameraHub`, VLA supervisor |
| `vla-runtime/` | Self-contained System-1/0 runtime: LeRobot `0.6.1` zero-clip actor, 3-waypoint retract, `SIGUSR1` E-Stop |
| `frontend/` | React 19 + TypeScript + Vite app: 3D Factory Mode (R3F + VRM 1.0 + `wLipSync` + 3-model Compare modal) & zero-WebGL Naive Mode |
| `config/` | [`config.example.yaml`](config/config.example.yaml) template (local `config.yaml` is gitignored) |
| `hardware/` | Station contract ([`so101-sort-en3.json`](hardware/profiles/so101-sort-en3.json)), camera template, gitignored calibration slot |
| `policies/` | Architecture-isolated weight slots (`base/`, `smolvla/`, `pi05/`, `groot/`) + [`MANIFEST.json`](policies/MANIFEST.json) |
| `assets/` | CC0 PBR textures, character [`PROVENANCE.json`](assets/character/PROVENANCE.json), [`ATTRIBUTION.md`](assets/licenses/ATTRIBUTION.md), README visuals & SVGs |
| `scripts/` | `launch.py`, `dev.py`, `setup_vla.py`, `pull_policy.py`, `download_models.py`, `audit_oss_release.py`, Blender asset pipelines |
| `docs/` | Deep-dive EN & ZH guides: [Architecture](docs/architecture.md), [Configuration & Operation](docs/configuration.md) |

---

## Testing & Open-Source Hygiene

All 4 layers run offline with zero robot hardware or GPU required (rollout logs isolate to temp directories):

```bash
make test       # core-harness + backend + vla-runtime + frontend (Vitest)
make build      # TypeScript strict check (tsc --noEmit) + Vite production build
make audit-oss  # Scan candidate files for secret leaks, host paths, USB serials, or >50 MB blobs
```

---

## Safety & Current Limits

| Area | Current Status (`v1.4.1`) | Boundary / Operator Requirement |
|---|---|---|
| **Offline Verification** | Automated CPU tests pass across all 4 layers + `tsc`/`vite build` + `audit-oss` (`0` violations) | Offline checks verify software, IPC, and retract kinematics; they do not substitute for physical calibration |
| **VLA Policies** | All 3 V2 checkpoints published & SHA-256 verified (`SmolVLA V2` ALL PASS default, `π₀.₅ V2` DN PASS / Lang FAIL, `GR00T N1.7 V2` Lang PASS / DN FAIL) | Offline 192-frame benchmark & 16 GB sequential CUDA inference verified; physical SO-101 robot rollout tests remain `[PENDING PHYSICAL ROLLOUT]` |
| **Physical Hardware** | Linux `x86_64` SO-101 + V4L2 cameras | Keep a physical power cutoff switch within reach; never disconnect `SOFollower` mid-air (disconnect releases torque) |

---

## License & Attribution

- **Source code & original diagrams**: Licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).
- **Avatar & third-party assets**: `alice-wasteland-v1.vrm` builds on pixiv's `VRM1_Constraint_Twist_Sample` under **VRM Public License 1.0** (`commercialUsage: corporation`, `allowModificationRedistribution`). Full CC0 texture, URDF, and model attributions are listed in [`assets/licenses/ATTRIBUTION.md`](assets/licenses/ATTRIBUTION.md) and [`assets/character/PROVENANCE.json`](assets/character/PROVENANCE.json).
