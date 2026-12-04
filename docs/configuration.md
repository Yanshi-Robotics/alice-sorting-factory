# Configuration, Hardware Setup & Operation Guide (`v1.4.1`)

[English](configuration.md) · [简体中文](i18n/zh/configuration.md) · [← Back to README](../README.md)

This guide covers full `config/config.yaml` setup, persistent Linux hardware paths, API key isolation, VLA weight caching, 3-model hot-switching & direct comparison, and operating **3D Factory Mode** (`3d-factory`, default) & **Naive Mode** (`naive`).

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

## 2. Full `config/config.yaml` Reference

See [`config/config.example.yaml`](../config/config.example.yaml) for the full commented template. Key sections:

```yaml
startup:
  auto_enter_on_pass: false         # Keep false so startup NEVER auto-engages motor torque

ai:
  provider: "openai"                # Text dialogue & ReAct planner: openai | deepseek | gemini | ollama
  model: "gpt-6.2-sol"              # Live-switchable in Gate, Settings & Naive Mode
  reasoning_effort: "low"           # none (gpt-5.4) | low | medium | high

vlm:
  provider: "openai"                # Independent TOP+WRIST vision model (mix freely with any voice/LLM tier)
  model: "gpt-6.2-astra"            # e.g. gpt-6.2-astra | gpt-6.2-sol | gemini-3.8-flash | qwen3-vl:8b
  reasoning_effort: "low"
  max_image_dim: 768                # 384–1280 px (higher resolution improves 3-bin boundary accuracy)
  detail: "high"                    # low | auto | high (TOP overhead frame detail)
  timeout_s: 45.0

voice:
  interaction_mode: "voice"         # voice | text
  voice_tier: "cloud_realtime"      # cloud_realtime | gemini_live | hybrid_balanced | local_offline
  realtime_model: "gpt-realtime"    # gpt-realtime | gpt-realtime-mini
  realtime_voice: "marin"           # marin | shimmer | coral | sage | ballad | alloy | verse | cedar
  realtime_transport: "auto"        # auto | webrtc | ws_relay
  gemini_live_model: "gemini-3.8-live"
  gemini_voice: "Kore"
  local_tts_engine: "kokoro_v1_1"   # kokoro_v1_1 | matcha
  kokoro_speaker_id: 57             # 57=zf_099 | 44=zf_077 | 41=zf_074 | 12=zf_018
  full_duplex: true
  speak_on_text: false
  proactive_mode: "gentle"          # off | gentle | lively
  language: "zh-CN"                 # zh-CN | en-US | auto
  language_drift_policy: "soft"     # soft | hard
  realtime_session_warn_usd: 1.0
  realtime_session_max_usd: 2.5

robot:
  follower_port: "/dev/serial/by-id/..."
  max_duration_s: 20.0              # Native VLA rollout timeout cap
  stop_on_rest: true                # Set false for pure fixed-duration rollout

recording:
  video_enabled: true               # Toggleable in Settings; structured logs always persist
  render_composite: true
  video_fps: 10
  video_max_runs: 20                # Rolling cap prunes oldest MP4s only (never structured logs)
  video_max_total_gb: 10.0
  record_audio: true
```

> [!NOTE]
> `vlm:` is completely independent from `voice:` and `ai:`. For example, you can run **Gemini 3.8 Live** or **DeepSeek + Local SenseVoice/Kokoro** for voice dialogue while routing `TOP + WRIST` vision inspection to **OpenAI `gpt-6.2-astra`** or local **Ollama `qwen3-vl:8b`**.

---

## 3. API Keys (Strictly Isolated from Git & `config.yaml`)

API keys are never written to `config/config.yaml` and never returned over HTTP. Choose any one method:

- **Web UI (Gate or Top Bar)**: Paste inline on the Cyber Gate or click **🔑 Keys** — writes `0600` files under gitignored `.api.key/` and injects into the running process. Deleting an active Voice or VLM key is guarded by `?protect_active=true`.
- **Local key files**: Create raw single-line key files at `.api.key/openai.key`, `.api.key/deepseek.key`, or `.api.key/gemini.key`.
- **Environment variables**: Export `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, or `GEMINI_API_KEY`.
- **100% Local Offline**: Start `ollama serve` with pulled models (e.g. `qwen3:4b` for dialogue and `qwen3-vl:8b` for vision) and run `make download-models` if using offline voice.

---

## 4. VLA Weights, 3-Model Switching & Direct Comparison (Both Modes)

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

### Offline Base Dependencies (Family-Aware Preflight)
- **SmolVLA**: `policies/base/smolvlm2-500m/` (`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`)
- **π₀.₅**: `google/paligemma-3b-pt-224` tokenizer in standard Hugging Face cache (or `policies/base/paligemma-3b-pt-224/`)
- **GR00T N1.7**: `policies/base/cosmos-reason2-2b-processor/` (or HF cache `nvidia/Cosmos-Reason2-2B`) and optional `policies/base/groot-n17-3b-config/` fallback when `HF_HUB_OFFLINE=1`.

### Selecting & Zero-Drop Hot-Switching Between Models (3D Factory Mode & Naive Mode)
- **While Disconnected**: Pick any V2 policy from **3D Cyber Gate Block 4**, **Settings Center → Hardware**, **Naive Mode Cockpit**, or `POST /api/vla/select-policy`. The gateway updates `robot.{policy_id,policy_family,checkpoint_path,base_vlm_path,n_action_steps}` atomically in `config/config.yaml`.
- **While Connected (`IDLE` Hold)**: Hot-switch directly from **3D Factory Mode** (`TopFactoryBar` VLA chip → Compare Modal, `🎛 Quick Control Drawer`, or `⚙ Settings → Hardware`) OR **Naive Mode** (`Cockpit` VLA switcher) via `POST /api/vla/switch-policy`. The worker unloads the active policy from GPU VRAM and loads the requested checkpoint while keeping `Goal = Present` torque held (`0 ms` torque drop, zero `robot.disconnect()`). Switching is safely rejected during `VLA_RUN`, `GO_REST`, or `ESTOP_HOLD`.

### Direct 3-Model Comparison (16 GB RTX 5070 Ti Sequential Bench)
Launch side-by-side comparison from **both** **3D Factory Mode** (Gate Block 4 **`⚖️ 三模型对比测试`**, Top Bar VLA chip, Quick Control Drawer, or Settings) and **Naive Mode** (**`⚖️ Compare`** tab, accessible even with zero robot hardware connected). It evaluates **SmolVLA V2**, **π₀.₅ V2**, and **GR00T N1.7 V2** on the exact same frozen `TOP + WRIST` frame and 6-joint state (from **Live Cameras** or a locally cached **24-episode V2 Dev Sample**):
- **16 GB VRAM Coexistence Guard**: Loads strictly **1 model at a time**, captures full-chunk trajectories (`0..15` / `0..40`) + optional 3-prompt counterfactual `shoulder_pan` language probe (`L / M / R`), runs `unload_policy()` (`gc.collect()` + `torch.cuda.empty_cache()`), and saves receipts under `temp/runs/YYYY-MM-DD/compare-*.json`. If a heavy policy (`π₀.₅ ~8.0 GB` or `GR00T ~8.5 GB`) is currently resident in the live connected worker, the backend blocks live non-mock CUDA comparison to prevent 16 GB OOM and guides you to hot-switch to `SmolVLA (~2.5 GB)` or disconnect first.
- **Standalone CUDA CLI (RTX 5070 Ti / 16 GB GPU)**:

```bash
# Run sequential 3-model CUDA comparison on a cached V2 dev sample frame
ALICE_V2_DEV_DATASET_DIR=/path/to/so101-snack-sorting-v2-dev \
vla-runtime/.venv/bin/python -m vla_runtime.compare_bench \
  --sample-idx 0 \
  --device cuda \
  --output-json temp/runs/compare_cli_cuda.json

# Pure-CPU dry preview (zero GPU allocation, zero weights required)
vla-runtime/.venv/bin/python -m vla_runtime.compare_bench --mock
```

---

## 5. Operating 3D Factory Mode (`3d-factory`) & Naive Mode (`naive`)

### Launch Parameters (Startup Selection)
- **Default (`3d-factory`)**: `make run` / `make start` / `python3 scripts/launch.py` (or explicitly `make run-3d-factory` / `python3 scripts/launch.py 3d-factory` / `python3 scripts/launch.py --mode 3d-factory`) boots straight into **3D Factory Mode**.
- **Naive Mode (`naive`)**: `make run-naive` / `make start-naive` / `python3 scripts/launch.py naive` / `python3 scripts/launch.py --mode naive` boots straight into zero-WebGL **Naive Mode** (strictly zero Three.js / R3F / VRM chunks loaded via `React.lazy`).

### 3D Cyber Gate Entrance (`http://127.0.0.1:8178`)
1. Choose **Voice + Text** or **Text Only** (Text Only skips microphone authorization and local speech model requirements).
2. Pick your **Voice / Dialogue tier** (`OpenAI Realtime`, `Gemini 3.8 Live`, `DeepSeek + Local Speech`, or `Ollama Offline`).
3. Independently pick your **TOP + WRIST VLM model** (`vlm:`).
4. Pick your active **System-1 VLA policy** (`SmolVLA V2` / `π₀.₅ V2` / `GR00T N1.7 V2`) or open **`⚖️ 三模型对比测试`** right from the Gate.
5. Verify all required dual-lane checks in `POST /api/config/check` return **PASS**, then click to unlock the armored blast gate and connect SO-101.

### 3D Sorting Workshop
- **Left 3-Screen Control-Room Bay**: Displays live multiplexed `TOP`, `WRIST`, and `MAIN` camera streams (`/ws/cameras?roles=top,wrist,main&fps=12`). Click the monitor rig or top bar **📺 三屏特写** to enter `monitor_inspector` close-up with top floating camera/exit controls.
- **Top Bar VLA Chip & Compare Modal**: Displays the active System-1 VLA policy (`🦾 SmolVLA / π₀.₅ / GR00T · ⚖️ 对比`) and opens the dark-themed 3-model switcher + side-by-side Compare modal directly inside 3D Factory Mode.
- **Voice, SSE Text & Safety Controls**: Full-duplex voice or Push-to-Talk (`PTT`), SSE streaming text input with cancel & tool-progress indicators, Pure Showcase Mode (`H`), 60 s AFK waiting-outside power-saving guard (auto-silenced while the arm is busy), and instant `<1 ms` voice/`Esc` hold-position E-Stop.
- **Quick Control Drawer (`🎛 车间直控`)**: Zero-LLM direct single-SKU pick, live 3-model VLA `IDLE` hot-switch + Compare shortcut, explicit dual-camera scan, pause/hold, Return-to-Rest, and explicit Disconnect (broadcast torque release).
- **Settings Center (`⚙ 设置`)**: Uses explicit `Cancel` / `Save` draft transactions with dirty-state protection; includes independent Voice & VLM selectors, live `IDLE` VLA hot-switching, per-voice audition (`POST /api/voice/test`), Kokoro speed/volume sliders, live mic level meter, backend-authoritative 6-slot active pipeline + GPU VRAM telemetry, and user webcam picker.

### In-Place Bidirectional Switch (`🧰 朴素模式` ↔ `🏭 3D Factory Mode`)
- Click the subtle bottom-left **`🧰 朴素模式`** button from either the Cyber Gate or Sorting Workshop to switch into **Naive Mode** **without disconnecting SO-101 or dropping torque**, and click **`🏭 3D Factory Mode`** in Naive Mode to return.
- Both views share the same `station-01` history (including WebRTC voice transcripts and SSE text turns), live VLA policy selection, `DebugTraceLedger` (`📜 Traces`), **`⚖️ Compare`**, and interactive architecture diagrams (`🗺 Architecture`).
- You can also override boot mode via URL query (`http://127.0.0.1:8178/?mode=naive` or `?mode=3d-factory`).
