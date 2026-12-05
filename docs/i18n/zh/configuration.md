# 配置、硬件接入与操作指南（`v2.0.1`）

[English](../../configuration.md) · [简体中文](configuration.md) · [← 返回首页](README.md)

本文档提供 `v2.0.1` 完整 `config/config.yaml` 配置参考、Linux 持久化硬件路径绑定、API 密钥隔离、**本地 Ollama / 云端 API 四档 System-2 部署画像、256K 上限与 16 GB 同卡显存精算、无记忆按需查日志模式**、微调本地小 VLM 导入与 `Alice-Sys2-Bench` 评测、三模型 VLA 权重管理，以及 **3D 工厂模式（`3d-factory`，默认）** 与 **朴素模式（`naive`）** 操作指南。

---

## 1. Linux 硬件设备路径与 SO-101 标定

先复制配置模板（本机 `config/config.yaml` 已加入 `.gitignore`）：

```bash
cp config/config.example.yaml config/config.yaml
```

查看稳定的 Linux 持久化设备软链接，防止 USB 重插导致串口或相机编号漂移：

```bash
ls -l /dev/serial/by-id/     # 填入 robot.follower_port
ls -l /dev/v4l/by-path/      # 填入 cameras.top / cameras.wrist / cameras.main
```

将标定好的 SO-101 从臂 JSON 放至本地隔离槽位（已 gitignore）：

```text
hardware/calibration/follower/so101-follower.json
```

---

## 2. `config/config.yaml` 核心参数参考（`v2.0.1`）

完整带注释模板见 [`config/config.example.yaml`](../../../config/config.example.yaml)，核心配置段如下：

```yaml
startup:
  auto_enter_on_pass: false         # 保持 false，确保启动阶段绝不自动上电接管力矩

ai:
  provider: "openai"                # 纯文字对话与 ReAct 规划：openai | deepseek | gemini | ollama
  model: "gpt-5.4-mini"             # 支持在闸门、设置中心与朴素模式实时热切
  reasoning_effort: "none"          # none (gpt-5.4/mini 低延迟) | low | medium | high

ollama:
  base_url: "http://127.0.0.1:11434"
  chat_model: "qwen3-vl:4b-instruct" # 推荐 -instruct 非思考标签或微调版 alice-sys2-qwen3vl-4b-instruct:v1
  vlm_model: "qwen3-vl:4b-instruct"
  num_gpu: "auto"                   # "auto" (与 SmolVLA 同卡安全；π₀.₅/GR00T 自动钳位 CPU) | 0 | 99
  num_ctx: 8192                     # 合法范围 2048..262144 (256K)；本机 16 GB 同卡默认 8192
  auto_clamp_num_ctx: true          # 策略感知显存护栏（16 GB 同卡跑 π₀.₅/GR00T 自动封顶 8192，大显存/局域网不钳位）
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
  sentinel_hz: 5.0                  # 2A 确定性 CPU 哨兵频率（0 VRAM）
  vlm_supervise_active_hz: 1.0      # 2B 机械臂运动中 VLM 监督目标频率（0.5–1.0 Hz）
  vlm_supervise_watch_hz: 0.5       # 绿垫待机监听频率（静止自动退避至 0 Hz）
  safety_level: "balanced"          # relaxed(宽松) | balanced(平衡推荐) | strict(严格) | paranoid(急停级)
  human_intrusion_action: "pause_hold" # pause_hold | estop | warn_only
  memory_mode: "stateless_logs"     # stateless_logs(默认: 0 跨轮记忆 + 按需查日志) | rolling_compact | full_with_auto_compact
  context_compact_soft_ratio: 0.75  # 75% 触发轮内工具折叠 / 有记忆模式自动摘要压缩
  context_compact_hard_ratio: 0.88  # 88% 强压缩护栏
  context_keep_recent_messages: 4   # 有记忆模式压缩后保留的最近消息数

vlm:
  provider: "openai"                # 独立 TOP+WRIST 视觉理解模型（openai | gemini | deepseek | ollama）
  model: "gpt-5.4-mini"             # 如 alice-sys2-qwen3vl-4b-instruct:v1 | qwen3-vl:4b-instruct | deepseek-flash
  reasoning_effort: "none"
  max_image_dim: 512                # 384–1280 像素（512px 兼顾 0.5–1.0 Hz 实时监督与清晰度）
  detail: "low"                     # low | auto | high
  timeout_s: 45.0

voice:
  interaction_mode: "voice"         # voice | text
  voice_tier: "cloud_realtime"      # cloud_realtime | gemini_live | hybrid_balanced | local_offline
  realtime_model: "gpt-realtime"    # 严守薄语音前端红线（INC-1130；永不接触 VLM/物理工具）
  realtime_voice: "marin"
  realtime_transport: "auto"        # auto | webrtc | ws_relay
  gemini_live_model: "gemini-3.8-live"
  gemini_voice: "Kore"
  local_tts_engine: "kokoro_v1_1"   # kokoro_v1_1 | matcha
  kokoro_speaker_id: 57             # 57=zf_099 绯夜 | 44=zf_077 星澄 | 41=zf_074 清羽 | 12=zf_018 夜璃
  language: "zh-CN"                 # zh-CN | en-US | auto

robot:
  follower_port: "/dev/serial/by-id/..."
  max_duration_s: 20.0              # 原生 VLA 单次超时上限
  stop_on_rest: true                # 滑动窗防抖 PassiveRestWatcher
```

### 四档 System-2 部署画像（`system2.profile`）

| 部署画像 | 本机 S2 显存 | 主力快速 VLM | 降级 / 升级兜底 | 适用场景 |
|---|---|---|---|---|
| `local_first_hybrid`（默认） | `~4.2 GB`（与 `SmolVLA` 同驻 `16 GB` 显卡） | 本机 Ollama `alice-sys2-qwen3vl-4b-instruct:v1` 或 `qwen3-vl:4b-instruct` | Ollama 离线或 `π₀.₅`/`GR00T` 占卡时自动切云端 Fast API（`gpt-5.4-mini` / `deepseek-flash`） | 桌面 RTX `16 GB` 工作站兼顾 `0.5–1.0 Hz` 监督与云端兜底 |
| `local_offline` | `~4.2 GB`（零外网请求） | 本机 Ollama `-instruct` VLM + `5 Hz` CPU 哨兵 | 纯本地（不发云端请求） | 纯离线实验室、零 API 费用场景 |
| `cloud_api_edge` | **`0 GB` 显存** | 云端 Fast API（`deepseek-flash` / `gpt-5.4-mini` / `gemini-3.8-flash`）+ `5 Hz` CPU 哨兵 | 复杂歧义升级至云端 Slow VLM（`gpt-6.2-astra`） | 边缘弱显卡 / 无独显主机（始终保留 API 方案） |
| `remote_lan_vlm` | 本机 `0 GB` | 局域网 GPU 服务器的 Ollama / OpenAI 兼容 VLM 端点（`lan_vlm_base_url`） | 可选云端 Fast API | 多工位教室共享单台局域网推理机 |

> [!TIP]
> **Ollama `-instruct` 标签避坑说明**：请务必使用 `-instruct` 标签（如 `ollama pull qwen3-vl:4b-instruct`）或导入我们微调的 `alice-sys2-qwen3vl-4b-instruct:v1`（`Modelfile` 显式声明 `RENDERER qwen3-vl-instruct` / `PARSER qwen3-vl-instruct`）。切勿使用默认的思考版 `qwen3-vl:4b`，其思考渲染器会在 `message.thinking` 中大量耗尽 token 并拖慢 `0.5–1.0 Hz` 实时监督。

---

## 3. API Key 管理（与 Git 和 `config.yaml` 严格隔离）

密钥绝不写入 `config/config.yaml`，HTTP 接口永不回传明文。任选以下一种方式：

- **网页界面（闸门或顶栏）**：在 3D 闸门卡片直接内联粘贴，或点 **🔑 密钥** 弹窗录入——写入已 gitignore 的 `0600` 文件 `.api.key/` 并注入当前进程；删除激活密钥受 `?protect_active=true` 保护。
- **本地密钥文件**：在 `.api.key/openai.key`、`.api.key/deepseek.key` 或 `.api.key/gemini.key` 保存单行纯密钥。
- **环境变量**：导出 `OPENAI_API_KEY`、`DEEPSEEK_API_KEY` 或 `GEMINI_API_KEY`。
- **100% 本地离线**：启动 `ollama serve` 并导入 `alice-sys2-qwen3vl-4b-instruct:v1`（或 `qwen3-vl:4b-instruct`）；若开启离线语音，另运行 `make download-models`。

---

## 4. 导入微调本地 System-2 VLM（Ollama）与复现 `Alice-Sys2-Bench`

从 Hugging Face（`yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1`）下载 Apache-2.0 协议的 `Q4_K_M` GGUF + `F16` 视觉投影器（共 `~3.3 GB`）并一键注册至本机 Ollama：

```bash
huggingface-cli download yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1 --local-dir ./alice-sys2-v1
cd ./alice-sys2-v1
ollama create alice-sys2-qwen3vl-4b-instruct:v1 -f Modelfile
ollama show alice-sys2-qwen3vl-4b-instruct:v1
```

在零泄露 **`Alice-Sys2-Bench`**（`S1` 盘点、`S2` 在途监督、`S3` 6 工具 ReAct 与碰撞拒解锁、`S4` 防遗忘、`S5` 延迟/Hz）上评测任意本地 Ollama 或云端 API 后端：

```bash
backend/.venv/bin/python scripts/bench_system2.py eval \
  --dataset-dir /path/to/alice-sys2-bench-v1.1 \
  --provider ollama \
  --model alice-sys2-qwen3vl-4b-instruct:v1 \
  --max-image-dim 512 \
  --out-dir temp/runs/bench_eval
```

---

## 5. VLA 权重、三模型热切与显存共存护栏

第一季 V2 全部三款策略模型（**SmolVLA V2**、**π₀.₅ V2**、**GR00T N1.7 V2**）均在 [`policies/MANIFEST.json`](../../../policies/MANIFEST.json) 完成 SHA-256 登记。二进制权重不入 Git：

```bash
make pull-policy                                                   # 默认 SmolVLA V2（~2.5 GB 显存）
python3 scripts/pull_policy.py --policy-id pi05-sort-en3-96ep-v2   # π₀.₅ V2（~8.0 GB 显存）
python3 scripts/pull_policy.py --policy-id groot-sort-en3-96ep-v2  # GR00T N1.7 V2（~8.5 GB 显存）
```

- **16 GB 显卡共存守卫（`VramGovernor` + `/api/ps` 探测）**：通过查询 Ollama `/api/ps` 准确识别已常驻显存的模型（预留 `0.8 GB` 余量），避免重复扣减显存导致误切云端。挂载 `SmolVLA (~2.5 GB)` 时，本机 Ollama `4B Q4_K_M (~4.2 GB)` 可同卡稳定并行（总计约 `~6.7 GB`）；热切至 `π₀.₅ (~8.0 GB)` 或 `GR00T (~8.5 GB)` 时，`System2ModelRouter` 自动将 Ollama 钳位至 CPU 或无感降级云端 Fast API，杜绝 16 GB OOM。

---

## 6. 3D 工厂模式（`3d-factory`）与朴素模式（`naive`）操作说明

### 启动命令
- **默认启动（`3d-factory`）**：`make start` / `make run` / `python3 scripts/launch.py`（`http://127.0.0.1:8178`）。
- **朴素模式（`naive`）**：`make run-naive` / `python3 scripts/launch.py naive`（通过 `React.lazy` 严格零加载 Three.js / WebGL）。

### 上下文窗口、16 GB 同卡显存精算与记忆模式（`v2.0.1`）

以 `Qwen3-VL-4B`（36 层 × 8 KV 头 × 128 维 × FP16 = `144 KiB/token`）实算：

| `ollama.num_ctx` | FP16 KV Cache | 4B 合计显存（`Q4_K_M` + 视觉投影） | `16 GB` 单卡共存余量（`SmolVLA` `2.5 GB` / `π₀.₅` `8.0 GB` / `GR00T` `8.5 GB`） |
|---|---|---|---|
| `8,192`（默认） | `1.13 GiB` | `~4.2 GiB` | 搭配 `SmolVLA`（`~6.7 GiB`）、`π₀.₅`（`~12.2 GiB`）与 `GR00T`（`~12.7 GiB`）均安全 |
| `16,384` | `2.25 GiB` | `~5.4 GiB` | 搭配 `SmolVLA` 安全（`~7.9 GiB`）；同卡跑 `π₀.₅`/`GR00T` 时护栏自动封顶 `8,192` |
| `32,768` | `4.50 GiB` | `~7.6 GiB` | 搭配 `SmolVLA` 安全（`~10.1 GiB`）；重策略自动受显存护栏保护 |
| `131,072` – `262,144` | `18.0 – 36.0 GiB` | `~21 – 39 GiB` | 面向 `48 GB+` 服务器、局域网 Ollama（`remote_lan_vlm`）或云端 API（`128K–1M`） |

- **`system2.memory_mode`**：
  - `stateless_logs`（默认）：跨轮记忆 `0 tokens`，每步末尾贴身注入实时 `WorldState` 与 1 句规则复核，历史统一留档在 `RunRecorder`，问及过去时按需调用 `query_run_logs` 检索；
  - `rolling_compact`：每轮结束后自动把本轮折叠进防毒化摘要；
  - `full_with_auto_compact`：保留多轮上下文，达 `75%` / `88%` 自动摘要压缩，并支持面板一键手动 `Compact`。

### Context & Memory 观测面板、3D 双通道循环分拣与安全增强
- **对话框 Context & Memory 观测面板（`ContextMemoryPanel`）**：点击朴素模式聊天顶栏或 3D 车间字幕栏中的环形进度徽标，即可查看四色分段占用（系统提示词、工具定义、本轮观测、跨轮记忆）、显存同卡护栏状态、归档日志条数与每步末尾实时工位状态，并支持实时切换记忆模式或手动触发压缩。3D 模式设置中心（`⚙ 设置 → 语音、音色与 VLM`）同步提供 `system2.memory_mode`、`ollama.num_ctx` 与 `auto_clamp_num_ctx` 配置项。
- **4 档实时安全监督（`system2.safety_level`）**：可在朴素模式顶栏，或直接点击 3D 模式左下角 `SystemLoopMiniHud` 标题栏的 `🛡` 徽标即时切换 `relaxed`、`balanced`（平衡推荐：Rest 待机放料提示 `🖐 放料中` 不假死，运动中遇人手立刻 `pause_hold`，`WRONG_SKU_GRASPED` 启用连续 2 帧防抖）、`strict` 与 `paranoid`，3D 顶栏不新增按钮。
- **持续循环分拣与语音闲聊双通道并行**：朴素模式（聊天动作条）与 3D 工厂模式（字幕栏顶部的紧凑 `🔄 循环分拣` 徽标与快捷抽屉内同步开关）均支持无人值守循环分拣与值守。3D 模式下循环分拣运行在独立会话通道 `${SESSION_ID}:autosort`（`stateless_history=True`），与主聊天会话 `${SESSION_ID}` 解耦：
  - 使用云端实时语音（`cloud_realtime` / `gemini_live`）、`hybrid_balanced` 或文字闲聊时，对话与分拣完全并行，不会阻塞或中止循环分拣；使用 `local_offline` 单卡本地 Ollama 时两者会话锁同样独立、不打断 30 Hz 分拣，仅闲聊推理会在同一 GPU 上短暂排队。
  - 一旦语音或文字下达明确的物理操控指令（`dispatch_station_task`、`cancel_station_task` 或直接控臂工具），或触发急停、碰撞硬锁、硬件断连，后端与前端会立刻抢占并停止循环分拣。
- **4 行毛玻璃 HUD（`SystemLoopMiniHud`）**：固定于朴素模式 `MAIN` 左上角与 3D 车间左下角，每行一个指标（`S2 大脑` / `S2 哨兵` / `S1 动作` / `S0 护栏`），开启循环分拣时自动点亮顺时针旋转光束边框，并展示 `world_version`、可交互安全等级与碰撞或释放状态。
- **主动与被动断连守卫**：双模式顶栏均提供 **`⏏ 断开`** 主动安全断连；若后端或 WebSocket 意外失联超过 `2.2 s`，顶栏切红、相机叠离线遮罩并弹出断连提示框，支持一键重连并在链路恢复后自动消隐。
- **原地双向切换（`🧰 朴素模式` ↔ `🏭 3D 工厂模式`）**：共享同一 `station-01` 会话、`WorldStateEngine` 与硬件句柄，全程不断连、不掉力矩。
