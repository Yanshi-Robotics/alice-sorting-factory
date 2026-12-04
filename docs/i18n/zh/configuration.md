# 配置、硬件接入与操作指南（`v1.4.1`）

[English](../../configuration.md) · [简体中文](configuration.md) · [← 返回首页](README.md)

本文档提供完整的 `config/config.yaml` 配置说明、Linux 持久化硬件路径绑定、API 密钥隔离、三模型 VLA 权重管理与同帧对比，以及 **3D 工厂模式（`3d-factory`，默认）** 与 **朴素模式（`naive`）** 操作说明。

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

## 2. `config/config.yaml` 核心参数参考

完整带注释模板见 [`config/config.example.yaml`](../../../config/config.example.yaml)，核心配置段如下：

```yaml
startup:
  auto_enter_on_pass: false         # 保持 false，确保启动阶段绝不自动上电接管力矩

ai:
  provider: "openai"                # 纯文字对话与 ReAct 规划：openai | deepseek | gemini | ollama
  model: "gpt-6.2-sol"              # 支持在闸门、设置中心与朴素模式实时热切
  reasoning_effort: "low"           # none (gpt-5.4) | low | medium | high

vlm:
  provider: "openai"                # 独立 TOP+WRIST 视觉理解模型（可与任意语音/对话模型自由混搭）
  model: "gpt-6.2-astra"            # 如 gpt-6.2-astra | gpt-6.2-sol | gemini-3.8-flash | qwen3-vl:8b
  reasoning_effort: "low"
  max_image_dim: 768                # 384–1280 像素（更高分辨率显著降低三仓边界计数抖动）
  detail: "high"                    # low | auto | high（TOP 俯视镜头解析精度）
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
  kokoro_speaker_id: 57             # 57=zf_099 绯夜 | 44=zf_077 星澄 | 41=zf_074 清羽 | 12=zf_018 夜璃
  full_duplex: true
  speak_on_text: false
  proactive_mode: "gentle"          # off | gentle | lively
  language: "zh-CN"                 # zh-CN | en-US | auto
  language_drift_policy: "soft"     # soft | hard
  realtime_session_warn_usd: 1.0
  realtime_session_max_usd: 2.5

robot:
  follower_port: "/dev/serial/by-id/..."
  max_duration_s: 20.0              # 原生 VLA 单次超时上限
  stop_on_rest: true                # 设为 false 可退化为纯固定时长裸跑

recording:
  video_enabled: true               # 可在设置中心手动开关；结构化日志始终完整留档
  render_composite: true
  video_fps: 10
  video_max_runs: 20                # 仅滚删最旧 MP4，永不删除结构化日志与 VLM 原图
  video_max_total_gb: 10.0
  record_audio: true
```

> [!NOTE]
> `vlm:` 与 `voice:` / `ai:` 完全独立。例如你可以用 **Gemini 3.8 Live** 或 **DeepSeek + 本地 SenseVoice/Kokoro** 负责语音交互，同时把 `TOP + WRIST` 视觉盘点交给 **OpenAI `gpt-6.2-astra`** 或本机 **Ollama `qwen3-vl:8b`**。

---

## 3. API Key 管理（与 Git 和 `config.yaml` 严格隔离）

密钥绝不写入 `config/config.yaml`，HTTP 接口永不回传明文。任选以下一种方式：

- **网页界面（闸门或顶栏）**：在 3D 闸门卡片直接内联粘贴，或点 **🔑 密钥** 弹窗录入——写入已 gitignore 的 `0600` 文件 `.api.key/` 并注入当前进程；删除当前激活的语音或 VLM 密钥时受 `?protect_active=true` 保护。
- **本地密钥文件**：在 `.api.key/openai.key`、`.api.key/deepseek.key` 或 `.api.key/gemini.key` 保存单行纯密钥。
- **环境变量**：导出 `OPENAI_API_KEY`、`DEEPSEEK_API_KEY` 或 `GEMINI_API_KEY`。
- **100% 本地离线**：启动 `ollama serve` 并拉取对话与视觉模型（如 `qwen3:4b` + `qwen3-vl:8b`）；若开启离线语音，另运行 `make download-models` 下载本地 CPU 语音模型。

---

## 4. VLA 权重、三模型热切与同帧直出对比（双模式平权）

第一季 V2 全部三款策略模型（**SmolVLA V2**、**π₀.₅ V2**、**GR00T N1.7 V2**）均在 [`policies/MANIFEST.json`](../../../policies/MANIFEST.json) 完成 SHA-256 登记与按架构隔离的离线底座预检。二进制权重不入 Git：

```bash
# 方式 A：从 Hugging Face 拉取并校验 SHA-256
make pull-policy                                                   # 默认 SmolVLA V2（~2.5 GB 显存）
python3 scripts/pull_policy.py --policy-id pi05-sort-en3-96ep-v2   # π₀.₅ V2（~8.0 GB 显存，selective_bf16）
python3 scripts/pull_policy.py --policy-id groot-sort-en3-96ep-v2  # GR00T N1.7 V2（~8.5 GB 显存，bf16_sdpa，chunk=40）

# 方式 B：从本机已有权重目录导入
python3 scripts/pull_policy.py --policy-id pi05-sort-en3-96ep-v2 --from-local /path/to/your/checkpoint

# 仅校验本机权重完整性（不联网下载）
python3 scripts/pull_policy.py --policy-id smolvla-sort-en3-96ep-v2 --verify-only
```

### 按家族区分的离线视觉底座 / 分词器依赖
- **SmolVLA**：`policies/base/smolvlm2-500m/`（`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`）
- **π₀.₅**：标准 Hugging Face 缓存中的 `google/paligemma-3b-pt-224` 分词器（或 `policies/base/paligemma-3b-pt-224/`）
- **GR00T N1.7**：`policies/base/cosmos-reason2-2b-processor/`（或 HF 缓存 `nvidia/Cosmos-Reason2-2B`），纯离线时可选配 `policies/base/groot-n17-3b-config/`。

### 三模型选型与零掉力矩热切（3D 工厂模式 & 朴素模式通用）
- **未连机预选**：可在 **3D 赛博闸门第 4 块**、**设置中心 → 硬件与 VLA**、**朴素模式驾驶舱** 或 `POST /api/vla/select-policy` 切换，网关将原子写回 `config/config.yaml` 中的 `robot.{policy_id,policy_family,checkpoint_path,base_vlm_path,n_action_steps}`。
- **已连机 `IDLE` 持位热切**：可在 **3D 工厂模式**（顶栏 VLA 胶囊 → 对比弹窗、`🎛 车间直控` 抽屉、`⚙ 设置 → 硬件`）或 **朴素模式**（驾驶舱 VLA 切换条）直接发起 `POST /api/vla/switch-policy`。底层在保持 `Goal = Present` 连续持位的同时卸载旧模型、加载新模型（`0 ms` 掉力矩、绝不调用 `robot.disconnect()`）；在 `VLA_RUN`、`GO_REST` 或 `ESTOP_HOLD` 期间自动拒绝切换以保安全。

### 同帧三模型直出对比（16 GB RTX 5070 Ti 按序显存安全）
在 **3D 工厂模式**（闸门第 4 块 **`⚖️ 三模型对比测试`**、顶栏 VLA 胶囊、车间直控抽屉或设置中心）与 **朴素模式**（**`⚖️ 三模型对比`** 页，零真机硬件亦可用）均可直接对比 **SmolVLA V2**、**π₀.₅ V2** 与 **GR00T N1.7 V2** 在同一冻结 `TOP + WRIST` 双摄帧与 6 关节态下的完整动作块与反事实语言响应（输入支持 **实时双摄** 或本地 **24-Episode V2 Dev 样本**）：
- **16 GB 显存共存护栏**：每次严格仅加载 **1 个模型**，跑完 `0..15` / `0..40` 动作块与可选三指令 `L / M / R` 反事实 `shoulder_pan` 探针后立即执行 `unload_policy()`（`gc.collect()` + `torch.cuda.empty_cache()`），并将结果落盘至 `temp/runs/YYYY-MM-DD/compare-*.json`。若已连机工位当前驻留大显存模型（`π₀.₅ ~8.0 GB` 或 `GR00T ~8.5 GB`），后端会自动拦截非 Mock CUDA 对比以防 16 GB OOM，提示先热切至 `SmolVLA (~2.5 GB)` 或断连后再跑。
- **独立 CUDA CLI（RTX 5070 Ti / 16 GB 显存）**：

```bash
# 基于本地 V2 Dev 样本按序运行三模型真实 CUDA 对比
ALICE_V2_DEV_DATASET_DIR=/path/to/so101-snack-sorting-v2-dev \
vla-runtime/.venv/bin/python -m vla_runtime.compare_bench \
  --sample-idx 0 \
  --device cuda \
  --output-json temp/runs/compare_cli_cuda.json

# 纯 CPU 演练模式（零 GPU 占用、无需权重）
vla-runtime/.venv/bin/python -m vla_runtime.compare_bench --mock
```

---

## 5. 3D 工厂模式（`3d-factory`）与朴素模式（`naive`）操作说明

### 启动参数选择
- **默认启动（`3d-factory`）**：`make run` / `make start` / `python3 scripts/launch.py`（或显式指定 `make run-3d-factory` / `python3 scripts/launch.py 3d-factory` / `python3 scripts/launch.py --mode 3d-factory`）默认直接进入 **3D 工厂模式**。
- **朴素模式（`naive`）**：`make run-naive` / `make start-naive` / `python3 scripts/launch.py naive` / `python3 scripts/launch.py --mode naive` 直接进入零 WebGL **朴素模式**（通过 `React.lazy` 严格零加载 Three.js / R3F / VRM 资源）。

### 3D 赛博入口闸门（`http://127.0.0.1:8178`）
1. 选择交互模式：**实时语音 + 文字** 或 **纯文字**（纯文字无需麦克风授权与本地语音模型下载）。
2. 选择 **语音与对话模型**（`OpenAI Realtime`、`Gemini 3.8 Live`、`DeepSeek + 本地声纹` 或 `Ollama 全离线`）。
3. 独立选择 **TOP + WRIST 视觉理解模型（`vlm:`）**。
4. 选择 **System-1 VLA 策略模型**（`SmolVLA V2` / `π₀.₅ V2` / `GR00T N1.7 V2`），或直接点击 **`⚖️ 三模型对比测试`** 离线评测。
5. 核对 `POST /api/config/check` 双通道就绪清单全部显示 **PASS** 后，点击解锁装甲闸门并连接 SO-101。

### 3D 分拣车间
- **左侧三屏安防监控台**：同框实时显示 `TOP`（俯视）、`WRIST`（腕部）与 `MAIN`（主视角）三路流（`/ws/cameras?roles=top,wrist,main&fps=12`）。点击屏幕或顶栏 **📺 三屏特写** 可切入 `monitor_inspector` 特写视角并通过顶部悬浮条退出。
- **顶栏 VLA 策略胶囊与对比弹窗**：实时展示当前激活的 System-1 模型（`🦾 SmolVLA / π₀.₅ / GR00T · ⚖️ 对比`），点击即可在 3D 工厂模式内原地打开三模型切换与同帧对比弹窗。
- **语音、SSE 文字与安全控制**：支持全双工语音与按住说话（`PTT`）、带取消按钮与工具进度指示的 SSE 流式文字输入、纯净展示模式（`H` 键）、60 秒离席自动退回闸门外节能守卫（机械臂作业时自动静默不打扰），以及 `<1 ms` 语音/`Esc` 持位急停。
- **车间直控抽屉（`🎛 车间直控`）**：提供零 LLM 单品直抓、已连机 `IDLE` 三模型热切与对比入口、显式双摄盘点、暂停持位、回 Rest 与显式断开卸力。
- **设置中心（`⚙ 设置`）**：采用显式 `取消` / `保存设置` 草稿事务与未保存提示，集成独立语音与 VLM 切换、已连机 `IDLE` VLA 实时热切、逐音色试听（`POST /api/voice/test`）、Kokoro 语速/音量滑块、实时麦克风电平条、后端权威 6 槽激活链路与 GPU 显存遥测，以及用户摄像头选择器。

### 原地双向切换（`🧰 朴素模式` ↔ `🏭 3D 工厂模式`）
- 在 3D 入口或 3D 车间点击左下角低调的 **`🧰 朴素模式`** 按钮，即可原地无缝切入 **朴素模式**（**不断开 SO-101、不掉力矩**）；在朴素模式顶栏点击 **`🏭 3D 工厂模式`** 可随时切回。
- 两侧共享同一 `station-01` 会话历史（含 WebRTC 语音转录与 SSE 文字轮次）、当前 VLA 策略选型、`DebugTraceLedger`（**`📜 交互与追踪`**）、**`⚖️ 三模型对比`** 与 3 张交互式架构图（**`🗺 Harness 架构`**）。
- 也可通过 URL 参数直接覆盖初始模式（`http://127.0.0.1:8178/?mode=naive` 或 `?mode=3d-factory`）。
