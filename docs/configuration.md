# Configuration, Hardware Setup & Operation Guide (`v2.0.2`)

[English](configuration.md) · [简体中文](i18n/zh/configuration.md) · [← Back to README](../README.md)

This guide covers full `config/config.yaml` setup, persistent Linux hardware paths, API key isolation, **v2.0.1 System-2 local Ollama / Cloud API deployment profiles, 256K / VRAM-aware context & stateless-log memory**, VLA weight caching, 3-model hot-switching & direct comparison, and operating **3D Factory Mode** (`3d-factory`, default) & **Naive Mode** (`naive`).

---

## 1. Hardware Paths & SO-101 Calibration (Linux)

Copy the template config (local `config/config.yaml` is gitignored):

```bash
cp config/config.example.yaml config/config.yaml
```

Resolve persistent Linux device symlinks so USB re-plugging never shifts serial ports or camera indices:

```bash
ls -l /dev/serial/by-id/     # Set robot.follower_port
ls -l /dev/v4l/by-path/      # Set cameras.top / cameras.wrist / cameras.main
```

Place your calibrated SO-101 follower JSON at the gitignored slot:

```text
hardware/calibration/follower/so101-follower.json
```

---

## 2. Full `config/config.yaml` Reference (`v2.0.1`)

See [`config/config.example.yaml`](../config/config.example.yaml) for the complete commented template. Key sections:

```yaml
startup:
  auto_enter_on_pass: false         # Keep false so startup NEVER auto-engages motor torque

ai:
  provider: "openai"                # Text dialogue & ReAct planner: openai | deepseek | gemini | ollama
  model: "gpt-5.4-mini"             # Live-switchable in Gate, Settings & Naive Mode
  reasoning_effort: "none"          # none (gpt-5.4/mini fast path) | low | medium | high

ollama:
  base_url: "http://127.0.0.1:11434"
  chat_model: "qwen3-vl:4b-instruct" # Use -instruct tags (or fine-tuned alice-sys2-qwen3vl-4b-instruct:v1)
  vlm_model: "qwen3-vl:4b-instruct"
  num_gpu: "auto"                   # "auto" (co-resident with SmolVLA; auto-clamps CPU for π₀.₅/GR00T) | 0 | 99
  num_ctx: 8192                     # Valid range 2048..262144 (256K); 8192 safe default on 16 GB co-resident GPUs
  auto_clamp_num_ctx: true          # Policy-aware VRAM guard (clamps local 16 GB + π₀.₅/GR00T to 8192; LAN/48GB+ unclamped)
  disable_thinking: true
  keep_alive: "30m"

system2:
  profile: "local_first_hybrid"     # local_first_hybrid | local_offline | cloud_api_edge | remote_lan_vlm
  fast_provider: "ollama"
  fast_model: "qwen3-vl:4b-instruct"
  cloud_fast_provider: "openai"
  cloud_fast_model: "gpt-5.4-mini"
  cloud_fast_reasoning_effort: "none"
  slow_provider: "openai"
  slow_model: "gpt-6.2-astra"
  slow_reasoning_effort: "low"
  lan_vlm_base_url: ""
  lan_vlm_model: "qwen3-vl:4b-instruct"
  multimodal_react_direct_vision: true
  sentinel_hz: 5.0                  # Layer 2A deterministic CPU sentinel (0 VRAM)
  vlm_supervise_active_hz: 1.0      # Layer 2B in-motion VLM supervision target (0.5–1.0 Hz)
  vlm_supervise_watch_hz: 0.5       # Idle mat watch rate (adaptive backoff to 0 Hz when static)
  safety_level: "balanced"          # relaxed | balanced | strict | paranoid (live-switchable in topbar)
  human_intrusion_action: "pause_hold" # pause_hold | estop | warn_only
  memory_mode: "stateless_logs"     # stateless_logs (default, 0 cross-turn tokens + query_run_logs) | rolling_compact | full_with_auto_compact
  context_compact_soft_ratio: 0.75  # In-turn tool folding / stateful auto-compaction trigger (75%)
  context_compact_hard_ratio: 0.88  # Hard compaction ceiling (88%)
  context_keep_recent_messages: 4   # Recent messages retained after stateful compaction

vlm:
  provider: "openai"                # Independent TOP+WRIST vision model (openai | gemini | deepseek | ollama)
  model: "gpt-5.4-mini"             # e.g. alice-sys2-qwen3vl-4b-instruct:v1 | qwen3-vl:4b-instruct | deepseek-flash
  reasoning_effort: "none"
  max_image_dim: 512                # 384–1280 px (512px balances 0.5–1.0 Hz speed & boundary detail)
  detail: "low"                     # low | auto | high
  timeout_s: 45.0

voice:
  interaction_mode: "voice"         # voice | text
  voice_tier: "cloud_realtime"      # cloud_realtime | gemini_live | hybrid_balanced | local_offline
  realtime_model: "gpt-realtime"    # Thin voice front-end ONLY (INC-1130; never owns VLM/physical tools)
  realtime_voice: "marin"
  realtime_transport: "auto"        # auto | webrtc | ws_relay
  gemini_live_model: "gemini-3.8-live"
  gemini_voice: "Kore"
  local_tts_engine: "kokoro_v1_1"   # kokoro_v1_1 | matcha
  kokoro_speaker_id: 57             # 57=zf_099 | 44=zf_077 | 41=zf_074 | 12=zf_018
  language: "zh-CN"                 # zh-CN | en-US | auto

robot:
  follower_port: "/dev/serial/by-id/..."
  max_duration_s: 20.0              # Native VLA rollout timeout cap
  stop_on_rest: true                # Sliding-window debounced PassiveRestWatcher
```

### Four System-2 Deployment Profiles (`system2.profile`)

| Profile | Local GPU VRAM for S2 | Primary Fast VLM | Fallback / Escalation | Best For |
|---|---|---|---|---|
| `local_first_hybrid` *(default)* | `~4.2 GB` (`SmolVLA` co-resident on `16 GB` GPU) | Local Ollama `alice-sys2-qwen3vl-4b-instruct:v1` or `qwen3-vl:4b-instruct` | Auto-failover to Cloud Fast (`gpt-5.4-mini` / `deepseek-flash`) when Ollama is offline or `π₀.₅`/`GR00T` occupies VRAM | Desktop RTX `16 GB` workstations wanting `0.5–1.0 Hz` supervision + cloud resilience |
| `local_offline` | `~4.2 GB` (`0` network calls) | Local Ollama `-instruct` VLM + `5 Hz` CPU Sentinel | Local CPU only (no cloud fallback) | Air-gapped labs & zero-API-cost operation |
| `cloud_api_edge` | **`0 GB` VRAM** | Cloud Fast API (`deepseek-flash` / `gpt-5.4-mini` / `gemini-3.8-flash`) + `5 Hz` CPU Sentinel | Slow Cloud VLM (`gpt-6.2-astra`) on ambiguous anomalies | Edge hosts / weak GPUs (`8 GB` or CPU-only hosts running remote VLA) |
| `remote_lan_vlm` | `0 GB` local | LAN GPU Ollama / OpenAI-compatible VLM server (`lan_vlm_base_url`) | Optional Cloud Fast API | Multi-station classrooms sharing one LAN inference server |

> [!TIP]
> **Ollama `-instruct` Tag Rule**: Always pull `-instruct` tags (e.g. `ollama pull qwen3-vl:4b-instruct`) or import our fine-tuned `alice-sys2-qwen3vl-4b-instruct:v1` GGUF (`Modelfile` with `RENDERER qwen3-vl-instruct` / `PARSER qwen3-vl-instruct`). Avoid the default `qwen3-vl:4b` thinking tag, whose renderer consumes tokens in `message.thinking` and slows down `0.5–1.0 Hz` supervision.

---

## 3. API Keys (Strictly Isolated from Git & `config.yaml`)

API keys are never written to `config/config.yaml` and never returned over HTTP. Choose any one method:

- **Web UI (Gate or Top Bar)**: Paste inline on the Cyber Gate or click **🔑 Keys** — writes `0600` files under gitignored `.api.key/` and injects into the running process. Deleting an active Voice or VLM key is guarded by `?protect_active=true`.
- **Local key files**: Create raw single-line key files at `.api.key/openai.key`, `.api.key/deepseek.key`, or `.api.key/gemini.key`.
- **Environment variables**: Export `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, or `GEMINI_API_KEY`.
- **100% Local Offline**: Start `ollama serve` with `alice-sys2-qwen3vl-4b-instruct:v1` (or `qwen3-vl:4b-instruct`) and run `make download-models` if using offline voice.

---

## 4. Installing the Fine-Tuned Local System-2 VLM (`Ollama`) & Running `Alice-Sys2-Bench`

Pull the Apache-2.0 fine-tuned `Q4_K_M` GGUF + `F16` vision projector (`~3.3 GB` total) from Hugging Face (`yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1`) and register it into Ollama:

```bash
huggingface-cli download yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1 --local-dir ./alice-sys2-v1
cd ./alice-sys2-v1
ollama create alice-sys2-qwen3vl-4b-instruct:v1 -f Modelfile
ollama show alice-sys2-qwen3vl-4b-instruct:v1
```

Reproduce the zero-leakage **Alice-Sys2-Bench** (`S1` inventory, `S2` in-motion supervision, `S3` 6-tool ReAct + collision-lock refusal, `S4` anti-forgetting, `S5` latency/Hz) against any local Ollama or cloud API backend:

```bash
backend/.venv/bin/python scripts/bench_system2.py eval \
  --dataset-dir /path/to/alice-sys2-bench-v1.1 \
  --provider ollama \
  --model alice-sys2-qwen3vl-4b-instruct:v1 \
  --max-image-dim 512 \
  --out-dir temp/runs/bench_eval
```

---

## 5. VLA Weights, 3-Model Switching & Direct Comparison (Both Modes)

All three Season 1 V2 policies (**SmolVLA V2**, **π₀.₅ V2**, and **GR00T N1.7 V2**) are registered in [`policies/MANIFEST.json`](../policies/MANIFEST.json) with SHA-256 verification and family-aware preflight checks. Binary weights are excluded from Git:

```bash
# Option A: Download from Hugging Face & verify SHA-256
make pull-policy                                                   # SmolVLA V2 (default, ~2.5 GB VRAM)
python3 scripts/pull_policy.py --policy-id pi05-sort-en3-96ep-v2   # π₀.₅ V2 (~8.0 GB VRAM, selective_bf16)
python3 scripts/pull_policy.py --policy-id groot-sort-en3-96ep-v2  # GR00T N1.7 V2 (~8.5 GB VRAM, bf16_sdpa, chunk_size=40)

# Option B: Import from an existing local checkpoint directory
python3 scripts/pull_policy.py --policy-id pi05-sort-en3-96ep-v2 --from-local /path/to/your/checkpoint

# Verify local weights integrity without downloading
python3 scripts/pull_policy.py --policy-id smolvla-sort-en3-96ep-v2 --verify-only
```

### Selecting, Zero-Drop Hot-Switching & Direct 3-Model Comparison
- **While Disconnected / `IDLE` Hold**: Pick or hot-switch any V2 policy from **3D Factory Mode** (`Gate Block 4`, `TopFactoryBar` VLA chip, `🎛 Quick Control Drawer`, `⚙ Settings → Hardware`) or **Naive Mode** (`Cockpit` VLA switcher) with `0 ms` torque drop (`POST /api/vla/switch-policy`).
- **16 GB VRAM Coexistence Guard (`VramGovernor` + `/api/ps`)**: `VramGovernor` queries Ollama's `/api/ps` endpoint to avoid double-counting already-resident models (`0.8 GB` resident margin). When `SmolVLA (~2.5 GB)` is loaded, local Ollama `4B Q4_K_M (~4.2 GB)` co-resides comfortably on one `16 GB` GPU (`~6.7 GB` total). When `π₀.₅ (~8.0 GB)` or `GR00T (~8.5 GB)` is loaded, `System2ModelRouter` automatically clamps Ollama to CPU or fails over to Cloud Fast API to prevent OOM.

---

## 6. Operating 3D Factory Mode (`3d-factory`) & Naive Mode (`naive`)

### Launch Commands
- **Default (`3d-factory`)**: `make start` / `make run` / `python3 scripts/launch.py` (`http://127.0.0.1:8178`).
- **Naive Mode (`naive`)**: `make run-naive` / `python3 scripts/launch.py naive` (strictly zero Three.js / WebGL bundle via `React.lazy`).

### Context Window, VRAM Budget & Memory Modes (`v2.0.1`)

For `Qwen3-VL-4B` (`36` layers × `8` KV heads × `128` head dim × FP16 = `144 KiB/token`):

| `ollama.num_ctx` | FP16 KV Cache | 4B Total VRAM (`Q4_K_M` + mmproj) | Co-Residency on `16 GB` GPU (`SmolVLA` `2.5 GB` / `π₀.₅` `8.0 GB` / `GR00T` `8.5 GB`) |
|---|---|---|---|
| `8,192` *(default)* | `1.13 GiB` | `~4.2 GiB` | Safe with `SmolVLA` (`~6.7 GiB`), `π₀.₅` (`~12.2 GiB`), and `GR00T` (`~12.7 GiB`) |
| `16,384` | `2.25 GiB` | `~5.4 GiB` | Safe with `SmolVLA` (`~7.9 GiB`); auto-clamped to `8,192` when co-resident on GPU with `π₀.₅`/`GR00T` |
| `32,768` | `4.50 GiB` | `~7.6 GiB` | Safe with `SmolVLA` (`~10.1 GiB`); auto-clamped on `16 GB` with heavier VLA policies |
| `131,072` – `262,144` | `18.0 – 36.0 GiB` | `~21 – 39 GiB` | Supported for `48 GB+` servers, remote LAN Ollama (`remote_lan_vlm`), or cloud APIs (`128K–1M`) |

- **`system2.memory_mode`**:
  - `stateless_logs` *(default)*: Sends `0` cross-turn history tokens per request; live station state and a 1-line rule reminder are injected at the tail of every step, while full history stays archived in `RunRecorder` for on-demand `query_run_logs` lookup.
  - `rolling_compact`: Automatically folds each turn into a concise poison-filtered summary at turn completion.
  - `full_with_auto_compact`: Retains multi-turn chat history with automatic compaction at `75%` / `88%` occupancy and manual `POST /api/conversation/{session_id}/compact`.

### Context & Memory Inspector, 3D Dual-Lane Auto-Sort & Safety Guards
- **Chat Context & Memory Inspector (`ContextMemoryPanel`)**: Click the SVG ring meter in the chat header (Naive Mode) or subtitle bar (3D Factory Mode) to inspect 4-segment context usage (`System Prompt` / `Tool Schemas` / `Turn Obs` / `Memory`), live VRAM clamp status, archived `RunRecorder` log counts, tail-injected `WorldState`, switch `memory_mode` live, or trigger `Compact`. Both `system2.memory_mode` and `ollama.num_ctx` / `auto_clamp_num_ctx` are also editable inside 3D Factory Settings (`⚙ Settings → Voice & VLM`).
- **4-Level Live Safety Supervision (`system2.safety_level`)**: Switchable between `relaxed`, `balanced` (recommended default; calm `🖐 Placing item` while idle at Rest, `pause_hold` on active hand intrusion, and 2-frame confirmation on `WRONG_SKU_GRASPED`), `strict`, and `paranoid` — in the Naive Mode top bar or directly by clicking the `🛡` badge inside the 3D Factory Mode `SystemLoopMiniHud` (zero extra top-bar buttons).
- **Continuous Auto Sorting Mode & Dual-Lane Voice Small-Talk Concurrency**: Available in both Naive Mode (chat action bar) and 3D Factory Mode (compact `🔄 Auto-Sort` pill in the subtitle bar header and synced inside the Quick Control Drawer). In 3D Factory Mode, patrol cycles run on an isolated `${SESSION_ID}:autosort` session (`stateless_history=True`), decoupled from `${SESSION_ID}`:
  - Voice (`cloud_realtime`, `gemini_live`, `hybrid_balanced`) and text small talk run concurrently while Auto-Sort sorts or watches the mat; on `local_offline`, chat and Auto-Sort still use independent session locks without aborting sorting (though small talk briefly queues behind an active local Ollama VLM tick on one GPU).
  - Explicit physical commands (`dispatch_station_task`, `cancel_station_task`, or direct arm controls), E-Stop, collision hard-lock, or hardware disconnect immediately preempt and stop the Auto-Sort lane.
- **4-Row Frosted `SystemLoopMiniHud`**: Anchored inside the `MAIN` feed top-left (Naive Mode) and lower-left workshop overlay (3D Factory Mode), showing one clear metric per row (`S2 Brain`, `S2 Sentinel`, `S1 Action`, `S0 Guard`) alongside `world_version`, rotating clockwise light-beam border during Auto-Sort, active safety pill, and collision/release badges.
- **Explicit & Passive Disconnect Guard**: Click **`⏏ Disconnect`** in either mode's top bar to safely park and release hardware; if the backend or WebSocket drops unexpectedly (`> 2.2 s` grace), the UI switches to a red status pill, applies an offline camera overlay, opens an accessible `alertdialog` modal with one-click reconnect, and auto-recovers when the link returns.
- **Bidirectional In-Place Toggle (`🧰 Naive Mode` ↔ `🏭 3D Factory Mode`)**: Shares the exact same `station-01` session, `WorldStateEngine`, and hardware lease with `0 ms` torque drop.
