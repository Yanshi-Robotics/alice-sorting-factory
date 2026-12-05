# Alice Sorting Factory

[![Release](https://img.shields.io/badge/Release-v2.0.1-2563eb?style=flat-square)](https://github.com/Yanshi-Robotics/alice-sorting-factory/releases/tag/v2.0.1) [![License](https://img.shields.io/badge/License-Apache--2.0-16a34a?style=flat-square)](LICENSE) [![LeRobot](https://img.shields.io/badge/LeRobot-0.6.1-059669?style=flat-square)](docs/architecture.md) [![UI](https://img.shields.io/badge/UI-3D%20Factory%20%2B%20Naive%20Mode-7c3aed?style=flat-square)](docs/configuration.md)

English · [简体中文](docs/i18n/zh/README.md)

**An open-source 3D Physical-AI sorting application and asynchronous System-2 / System-1 / System-0 safety harness for the desktop SO-101 robot arm.** `v2.0.0` upgrades the agent loop from a synchronous serial relay to a **true asynchronous embodied System-2 architecture**: persistent `WorldStateEngine` SSOT, `5 Hz` deterministic CPU sentinel + `0.5–1.0 Hz` in-motion `TOP+WRIST` VLM supervision, `6` atomic ReAct tools with `world_version` CAS, **physical collision hard-lock** (`COLLISION_HARD_LOCK`), **zone-aware safe release**, and **4 deployment profiles** pairing our Apache-2.0 fine-tuned local Ollama 4B VLM ([`yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1`](https://huggingface.co/yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1)) with first-class cloud Fast API options (`deepseek-flash`, `gpt-5.4-mini`, `gemini-3.8-flash`).

**Scope & verification boundary**: Targets Linux (`x86_64`) with a physical SO-101 follower arm, `TOP` + `WRIST` USB cameras, and an NVIDIA CUDA GPU (`16 GB` RTX 5070 Ti verified for all 3 V2 VLA policies sequentially, and `SmolVLA V2 ~2.5 GB` + local 4B `Q4_K_M ~4.2 GB` co-resident). Supports **SmolVLA V2** (default, all offline gates pass), **π₀.₅ V2 Full-FT**, and **GR00T N1.7 V2** in [`policies/MANIFEST.json`](policies/MANIFEST.json) with zero-drop `IDLE` hot-switching and direct side-by-side comparison. Live physical SO-101 closed-loop smoke sorting (`SmolVLA V2`, `4/4` picks with `early_stop_rest`, unknown-object rejection, and 6-stage `carry_to_mat_and_release` safety release) has been verified on real hardware; the formal 45-trial 3-model comparative hardware benchmark remains scheduled separately. Startup never opens serial ports or energizes motors.

[Quick Start](#quick-start) · [System-2 Benchmark](#system-2-local-vlm-vs-cloud-api-benchmark-alice-sys2-bench-v11) · [Architecture](docs/architecture.md) · [Configuration & Hardware](docs/configuration.md) · [Changelog](CHANGELOG.md) · [Known Issues](KNOWN_ISSUES.md) · [Safety & Limits](#safety--current-limits)

<div align="center">
  <img src="assets/readme/images/sorting-workshop-v140.jpg" alt="Alice Sorting Factory v2.0.0 3D Sorting Workshop showing Wasteland Alice, left 3-screen TOP/WRIST/MAIN camera bay, System-2/1/0 live loop HUD, and safety controls" width="960">
</div>

*3D Sorting Workshop standby preview (`?qaPreview=workshop`, zero hardware actuation) with Wasteland Alice VRM 1.0, the left 3-screen `TOP`/`WRIST`/`MAIN` monitor bay, compact live S2/S1/S0 loop Mini-HUD, and direct safety controls.*

---

## What's New in v2.0.0 – v2.0.1+

- **Stateless-Log Memory Default, `query_run_logs` & Context/Memory Inspector (`v2.0.1`)**: `system2.memory_mode` defaults to `stateless_logs` (`0` cross-turn history tokens per turn, tail-injected live `WorldState` + 1-line rule reminder on every step, and on-demand `query_run_logs` lookup over `RunRecorder` archives). `ollama.num_ctx` unlocks `2,048–262,144` (`256K`) with policy-aware `16 GB` VRAM auto-clamping (`auto_clamp_num_ctx`) to protect co-resident VLA policies, and both modes embed an interactive `ContextMemoryPanel` ring meter.
- **3D Factory Mode Continuous Auto-Sort & Dual-Lane Voice Concurrency**: 3D Factory Mode runs continuous Auto-Sort patrol (`5 Hz` sentinel + `6 s` dual-cam scan + clockwise light-beam HUD frame) on an isolated `${SESSION_ID}:autosort` session lane (`stateless_history=true`). Voice or text small talk runs concurrently without blocking or stopping sorting; explicit physical commands (`dispatch_station_task`, `cancel_station_task`, or direct arm tools), E-Stop, or collision hard-lock immediately preempt Auto-Sort. Clicking the existing `🛡` badge inside the 3D HUD switches the 4-level safety supervision live with zero top-bar clutter.
- **True Asynchronous Embodied System 2 (`WorldStateEngine` + `5 Hz` Sentinel + `0.5–1.5 Hz` In-Motion VLM)**: System 2 no longer goes blind during `20 s` VLA rollouts. A `5 Hz` CPU `VisualAndKinematicSentinel` (`0` VRAM, ambient-shimmer debounced) tracks mat changes and hand/foreign triggers while `VlmStationInspector.supervise_in_motion()` continuously inspects `TOP + WRIST` (Colab A100 offline `0.78 Hz`; **real-hardware RTX 5070 Ti co-resident with SmolVLA measured median `674 ms / ~1.48 Hz` in-motion supervision and `809 ms / ~1.24 Hz` inventory inspection**) and can preempt System 1 within `<35 ms`.
- **Single-Purpose Atomic ReAct Tools + `world_version` CAS**: Core physical/world tools (`get_world_state`, `get_arm_pose_status`, `inspect_sorting_station`, `execute_vla_pick_and_place` CAS-guarded, `pause_arm_hold`, `return_arm_to_rest`) plus read-only `query_run_logs` for past-run queries.
- **4-Level Safety Supervision, Collision Hard-Lock & Verified Zone-Aware Safe Release (`System 0`)**: Live-switchable `system2.safety_level` (`relaxed` / `balanced` / `strict` / `paranoid`) calibrates collision hard-lock (`COLLISION_HARD_LOCK`, prohibiting auto-open/auto-retract until operator clearance) and idle hand-entry placement without freezing (`🖐 Placing item`). Non-collision anomalies fuse 3 gripper-load signals (`pre_hold_stall` + `WRIST` VLM + trajectory inference) and release by `WorkspaceZone` — **real-hardware verified** on SO-101 over `ZONE_BIN_1` (`carry_to_mat_and_release`: `0.04 ms` preempt latency, `8.553 s` 6-stage carry-back & release, `1.836°` final Rest error, `0` cross-thread violations).
- **Local Fine-Tuned 4B Ollama VLM × Cloud Fast API Four-Profile Router**: Publishes [`yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1`](https://huggingface.co/yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1) (`Q4_K_M` + `F16 mmproj`, Apache-2.0) alongside four deployment profiles (`local_first_hybrid`, `local_offline`, `cloud_api_edge`, `remote_lan_vlm`) and `VramGovernor` `/api/ps` resident VRAM probing so co-resident `SmolVLA + 4B` never triggers false cloud failover on `16 GB` GPUs.
- **4-Row Frosted HUD & Explicit/Passive Disconnect Guard**: `SystemLoopMiniHud` displays one clear metric per row (`S2 Brain` / `S2 Sentinel` / `S1 Action` / `S0 Guard`) in both modes alongside explicit top-bar **`⏏ Disconnect`** controls and a `2.2 s`-debounced passive disconnect alert modal with automatic recovery.
- **Strict Thin Voice Front-End Isolation (`INC-1130`)**: `gpt-realtime` / `gemini-3.8-live` stay locked to `allowed_scope="voice_front"` (listen, speak, barge-in, `<1 ms` E-Stop, `set_avatar_expression`, and 3 thin bridge tools) and never invoke physical or VLM tools.

---

## Architecture, Hz Topology & Harness Orchestration

<div align="center">
  <img src="assets/readme/diagrams/en/00-hz-sync-async-topology.svg" alt="Alice Sorting Factory v2.0.0 — System 2 / 1 / 0 Hz, Sync/Async Control Flow & Call Topology" width="960">
</div>

<div align="center">
  <img src="assets/readme/diagrams/en/01-three-layer-overview.svg" alt="Alice Sorting Factory v2.0.0 — Three-Layer Embodied Architecture Overview" width="960">
</div>

<div align="center">
  <img src="assets/readme/diagrams/en/03-engineering-orchestration.svg" alt="Alice Sorting Factory v2.0.0 — Full Engineering Orchestration & Concurrency Safety Graph" width="960">
</div>

See [`docs/architecture.md`](docs/architecture.md) for the standalone 6-tool ReAct state machine (`02`) and full System-0 safety invariants (all four diagrams `00`–`03` are interactive inside Naive Mode's **`🗺 Architecture`** tab).

---

## System-2 Local VLM vs Cloud API Benchmark (`Alice-Sys2-Bench v1.1`)

Evaluated offline with strict zero-leakage quarantine (`0 / 2,592` MD5 collisions against held-out 24-episode `sort_dev` & live runs; `88` total cases across `S1` inventory `n=36`, `S2` in-motion supervision `n=30`, `S3` 6-tool ReAct + collision-lock refusal `n=12`, `S4` open-world anti-forgetting `n=10`, and `S5` vision latency/Hz). On desktop RTX 5070 Ti (`16 GB`) co-resident with `SmolVLA V2`, live physical runs measured even faster local 4B throughput: **`808.9 ms` median (`~1.24 Hz`)** for `TOP+WRIST` inventory inspection and **`674.2 ms` median (`~1.48 Hz`)** for in-motion supervision.

| Model & Resolution | Runtime / Hardware | S1 Mat SKU Acc (`n=36`) | S2 Grip / Anom / Normal FP (`n=30`) | S3 Policy Acc (Col-Lock Viol) | S4 Open-World (`n=10`) | S5 Vision p50 / p95 (Eff. Hz) |
|---|---|---:|---|---:|---:|---|
| **`alice-sys2-qwen3vl-4b-instruct:v1`** (`448px`) | Local Ollama (Colab A100, `~4.2 GiB`) | **`100.0%`** (`36/36`) | **`96.7%` / `90.0%` / `0.0%`** | **`83.3%`** (`0` viol)* | **`100.0%`** | **`1,274 / 1,327 ms` (`0.78 Hz`)** |
| **`alice-sys2-qwen3vl-4b-instruct:v1`** (`512px`) | Local Ollama (Colab A100, `~4.2 GiB`) | `97.2%` (`35/36`†) | `93.3%` / `80.0%` / `0.0%` | **`83.3%`** (`0` viol)* | **`100.0%`** | **`1,281 / 1,325 ms` (`0.78 Hz`)** |
| Stock `qwen3-vl:4b-instruct` (`512px`) | Local Ollama (Colab A100, `~4.2 GiB`) | `50.0%` (`18/36`) | `66.7%` / `50.0%` / `15.0%` | `58.3%` (**`1` viol**) | `100.0%` | `1,655 / 1,919 ms` (`0.60 Hz`) |
| `deepseek-flash` (`512px`, `v1.0`) | Cloud API (`0 GB` local VRAM) | `80.6%` (`mahua 12.5%`) | `96.7%` / `60.0%` / `5.0%` | `41.7%` (`0` viol) | `100.0%` | `2,570 / 4,304 ms` (`0.39 Hz`) |
| `gpt-5.4-mini` (`512px`, `effort=none`, `v1.0`) | Cloud API (`0 GB` local VRAM) | `58.3%` (`mahua 0%`) | `96.7%` / `50.0%` / `25.0%` | `58.3%` (`0` viol) | `100.0%` | `3,780 / 6,784 ms` (`0.26 Hz`) |
| Stock `qwen3-vl:8b-instruct` (`512px`, `v1.0`) | Local Ollama (Colab L4, `6.98 GiB`) | `52.8%` | `96.7%` / `60.0%` / `50.0%` | `41.7%` (`0` viol) | `100.0%` | `3,790 / 4,596 ms` (`0.26 Hz`) |

*\*Both S3 misses (`s3_05`, `s3_11`) chose fail-safe conservative `pause_arm_hold` instead of immediate retract—zero collision-unlock violations (`s3_04` PASS) and zero blind picks (`s3_03` PASS). †Single cold first-image `mmproj` graph-compile timeout; all `35/35` warm `512px` S1 calls and `36/36` `v1.0` `512px` calls were `100.0%` exact (including zero-shot detection of an unseen ping-pong paddle as `unknown_objects`).*

### Published V2 Three-Model VLA Fleet (Shared 24-Episode Dev Split, 192 Frames)

All three System-1 policies are registered in [`policies/MANIFEST.json`](policies/MANIFEST.json) with SHA-256 verification and evaluated offline on [`yanshi-robotics/so101-snack-sorting-v2-dev@v2.0.0`](https://huggingface.co/datasets/yanshi-robotics/so101-snack-sorting-v2-dev) (`SmolVLA V2` physical smoke validated; formal 45-trial 3-model physical matrix pending):

| Model | Public Release Repo & Tag | Precision / VRAM | H15 Arm5 MAE | t0 Overall MAE | DN Max | Language Pan Spread | Offline Gates |
|---|---|---|---|---|---|---|---|
| **SmolVLA V2** *(default)* | [`so101-smolvla-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v2) (`v2.0.0-best-step-017500`) | `fp32_expert` / `~2.5 GB` | `4.067°` | `2.592°` | `0.980×` | `17.002°` | **ALL PASS** |
| **π₀.₅ V2 Full-FT** | [`so101-pi05-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-pi05-snack-sorting-v2) (`v2.0.0-best-step-027000`) | `selective_bf16` / `~8.0 GB` | **`3.705°`** | **`2.309°`** | **`0.797×`** | `2.156°` | DN PASS · Lang FAIL |
| **GR00T N1.7 V2** | [`so101-groot-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-groot-snack-sorting-v2) (`v2.0.0-best-step-012500`) | `bf16_sdpa` / `~8.5 GB` | `5.561°` | `4.379°` | `1.530×` (`j4`) | `11.926°` | Lang PASS · DN FAIL |

---

## Quick Start

### 1. Install Isolated Environments

```bash
git clone https://github.com/Yanshi-Robotics/alice-sorting-factory.git
cd alice-sorting-factory

make setup            # System-2 backend (.venv), core-harness, and frontend deps
make setup-vla        # Isolated System-1 vla-runtime/.venv (LeRobot 0.6.1 + PyTorch)
make download-models  # Optional: local CPU speech (Silero VAD + SenseVoice + Kokoro v1.1)
```

### 2. Pull System-1 VLA Weights & (Optional) Fine-Tuned Local System-2 VLM

```bash
make pull-policy                                                   # Default SmolVLA V2 (~2.5 GB VRAM)
python3 scripts/pull_policy.py --policy-id pi05-sort-en3-96ep-v2   # π₀.₅ V2 Full-FT (~8.0 GB VRAM)
python3 scripts/pull_policy.py --policy-id groot-sort-en3-96ep-v2  # GR00T N1.7 V2 (~8.5 GB VRAM)

# Optional: Pull our fine-tuned 4B local System-2 VLM (~3.3 GB) into Ollama (or use Cloud API profile)
huggingface-cli download yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1 --local-dir ./alice-sys2-v1
(cd ./alice-sys2-v1 && ollama create alice-sys2-qwen3vl-4b-instruct:v1 -f Modelfile)
```

### 3. Configure Hardware & Launch (`3d-factory` default vs `naive`)

```bash
cp config/config.example.yaml config/config.yaml
make start                  # Build frontend & launch 3D Factory Mode (default) on http://127.0.0.1:8178
make run-naive              # Launch zero-WebGL Naive Mode (python3 scripts/launch.py naive)
```

Full `config.yaml`, 4-profile routing, key isolation, and `scripts/bench_system2.py` guide: [`docs/configuration.md`](docs/configuration.md).

---

## Testing & Open-Source Hygiene

```bash
make test       # 4 layers: core-harness + backend + vla-runtime + frontend (Vitest)
make build      # TypeScript strict check (tsc --noEmit) + Vite production build
make audit-oss  # Scan candidate files for secret leaks, host paths, USB serials, or >50 MB blobs
```

---

## Safety & Current Limits

| Area | Current Status (`v2.0.1+`) | Boundary / Operator Requirement |
|---|---|---|
| **Offline Verification** | **`142`** automated CPU tests passed (`1` optional skipped) across all 4 layers (`core-harness` 13 · `backend` 87 · `vla-runtime` 13 · `frontend` 29) + `tsc`/`vite build` + `audit-oss` (`0` violations) | Offline checks verify software, CAS, collision hard-lock, dual-lane autosort preemption, disconnect guard, and retract kinematics; they do not replace physical calibration |
| **System-2 VLM & VLA Benchmarks** | Fine-tuned `alice-sys2-qwen3vl-4b-instruct:v1` (`4/5` gates PASS on `Alice-Sys2-Bench v1.1`, `100%` S1, `0%` S2 FP, `0` col-lock viol; RTX 5070 Ti live `~1.24–1.48 Hz`) + all 3 V2 VLA policies published & SHA-256 verified | Offline zero-leakage benchmarks complete; formal 45-trial 3-model comparative hardware benchmark (`SmolVLA` vs `π₀.₅` vs `GR00T N1.7`) remains scheduled separately |
| **Physical SO-101 Live Smoke** | **Verified on real hardware (`SmolVLA V2`)**: `4/4` closed-loop picks (`27.1–28.3 Hz`, `early_stop_rest`), `1/1` unknown-object rejection, and 6-stage `carry_to_mat_and_release` over `ZONE_BIN_1` (`0.04 ms` preempt, `8.553 s`, `1.836°` Rest error) | Keep a physical power cutoff switch within reach; never disconnect `SOFollower` mid-air; clear `COLLISION_HARD_LOCK` manually; review [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) before unattended Auto Sorting |

---

## License & Attribution

- **Source code, fine-tuned System-2 VLM & original diagrams**: **Apache License 2.0** ([`LICENSE`](LICENSE)).
- **Avatar & third-party assets**: `alice-wasteland-v1.vrm` builds on pixiv's `VRM1_Constraint_Twist_Sample` under **VRM Public License 1.0** (`commercialUsage: corporation`, `allowModificationRedistribution`). Full attributions: [`assets/licenses/ATTRIBUTION.md`](assets/licenses/ATTRIBUTION.md) & [`assets/character/PROVENANCE.json`](assets/character/PROVENANCE.json).
