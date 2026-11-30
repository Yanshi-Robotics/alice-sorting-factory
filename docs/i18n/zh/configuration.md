# 配置、硬件接入与操作指南（`v1.4.1`）

[English](../../configuration.md) · [简体中文](configuration.md) · [← 返回首页](README.md)

本文档提供完整的 `config/config.yaml` 配置说明、Linux 持久化硬件路径绑定、API 密钥隔离、VLA 权重缓存，以及 3D 赛博车间 GUI 与 2D Debug 控制台操作说明。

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
  model: "gpt-6.2-sol"              # 支持在闸门、设置中心与 Debug 控制台实时热切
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

## 4. VLA 权重与离线视觉底座

策略权重不入 Git，统一通过 [`policies/MANIFEST.json`](../../../policies/MANIFEST.json) 管理与 SHA-256 校验：

```bash
# 方式 A：从 Hugging Face 拉取默认 SmolVLA 权重并校验 SHA-256
make pull-policy

# 方式 B：从本机已有权重目录导入
python3 scripts/pull_policy.py --from-local /path/to/your/smolvla-checkpoint

# 仅校验本机权重完整性（不联网下载）
python3 scripts/pull_policy.py --verify-only
```

建议将离线视觉底座（`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`）预置在 `policies/base/smolvlm2-500m/`，以实现 100% 离线零等待热加载。

---

## 5. 3D 赛博车间与 2D 调试台操作说明

### 3D 赛博入口闸门（`http://127.0.0.1:8178`）
1. 选择交互模式：**实时语音 + 文字** 或 **纯文字**（纯文字无需麦克风授权与本地语音模型下载）。
2. 选择 **语音与对话模型**（`OpenAI Realtime`、`Gemini 3.8 Live`、`DeepSeek + 本地声纹` 或 `Ollama 全离线`）。
3. 独立选择 **TOP + WRIST 视觉理解模型（`vlm:`）**。
4. 核对 `POST /api/config/check` 双通道就绪清单全部显示 **PASS** 后，点击解锁装甲闸门并连接 SO-101。

### 3D 分拣车间
- **左侧三屏安防监控台**：同框实时显示 `TOP`（俯视）、`WRIST`（腕部）与 `MAIN`（主视角）三路流（`/ws/cameras?roles=top,wrist,main&fps=12`）。点击屏幕或顶栏 **📺 三屏特写** 可切入 `monitor_inspector` 特写视角并通过顶部悬浮条退出。
- **语音、SSE 文字与安全控制**：支持全双工语音与按住说话（`PTT`）、带取消按钮与工具进度指示的 SSE 流式文字输入、纯净展示模式（`H` 键）、60 秒离席自动退回闸门外节能守卫（机械臂作业时自动静默不打扰），以及 `<1 ms` 语音/`Esc` 持位急停。
- **车间直控抽屉（`🎛 车间直控`）**：提供零 LLM 单品直抓、显式双摄盘点、暂停持位、回 Rest 与显式断开卸力。
- **设置中心（`⚙ 设置`）**：采用显式 `取消` / `保存设置` 草稿事务与未保存提示，集成独立语音与 VLM 切换、逐音色试听（`POST /api/voice/test`）、Kokoro 语速/音量滑块、实时麦克风电平条、后端权威 6 槽激活链路与 GPU 显存遥测，以及用户摄像头选择器。

### 原地切换「🔧 维修」↔ 2D Debug 控制台
- 在 3D 入口或 3D 车间点击左下角低调的 **`🔧 维修`** 按钮，即可原地无缝切入 2D 工程 Debug 控制台（**不断开 SO-101、不掉力矩**）。
- 两侧共享同一 `station-01` 会话历史（含 WebRTC 语音转录与 SSE 文字轮次）、`DebugTraceLedger`（**`📜 交互与追踪`**）与 3 张交互式架构图（**`🗺 Harness 架构`**）。
- 如需无 WebGL 启动纯 2D 调试台，可直接运行 `make run-debug`（或访问 `http://127.0.0.1:8178/?mode=debug`）。
