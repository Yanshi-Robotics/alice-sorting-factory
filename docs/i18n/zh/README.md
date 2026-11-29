<div align="center">

# Alice Sorting Factory Harness

**面向 SO-101 真机 VLA 分拣的极简三层具身 Agent Harness**

[![Version](https://img.shields.io/badge/version-v1.4.0-2563eb?style=flat-square)](https://github.com/Yanshi-Robotics/alice-sorting-factory/releases/tag/v1.4.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-16a34a?style=flat-square)](../../../LICENSE)
[![LeRobot](https://img.shields.io/badge/LeRobot-0.6.1%20%E5%8E%9F%E7%94%9F%E9%9B%B6%E9%99%90%E5%B9%85%E9%80%8F%E4%BC%A0-059669?style=flat-square)](#系统架构)
[![UI](https://img.shields.io/badge/%E7%95%8C%E9%9D%A2-3D%20GUI%20%2B%202D%20Debug-7c3aed?style=flat-square)](#5-启动与操作说明)

<a href="../../../README.md"><img src="https://img.shields.io/badge/Language-English-2f81f7?style=flat-square" alt="English"></a>
<a href="README.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-e67e22?style=flat-square" alt="简体中文"></a>

</div>

---

`Alice Sorting Factory Harness` 用于打通训练好的视觉-语言-动作（VLA）模型权重（`SmolVLA` / `π₀.₅` / `GR00T N1.7`）与安全可控的桌面真机机械臂之间的工程断层。系统由极薄的 **System 2** 视觉/大语言模型 Tool-Calling 大脑（仅使用 `TOP` + `WRIST` 双机器人视角、4 个单职责原子工具），搭配完全自包含的 **System 1 / System 0** 硬件执行层（`vla-runtime/`，原生 LeRobot `0.6.1` 零限幅透传、`<35 ms` 零掉力矩全向热切换、3 路点防刮板安全回 Rest，以及 `<1 ms` `SIGUSR1` 持位急停）组成。

## 为什么采用极简 Harness？（3 条物理最小不变量）

直接运行裸 `lerobot-record` 只能执行单条固定英文指令，且进程退出即卸力掉臂；而反过来在脚手架中堆砌软件角速度限幅、启发式抓空计数器或隐藏嵌套 VLM 回调，则会破坏原生 VLA 的夹紧力预载并在半空引发误杀中断。

`v1.3.1` 回归 **原生 LeRobot `0.6.1` 零限幅透传**，只严守 **3 条不可妥协的物理最小不变量**：

1. **单主控线程独占 `SOFollower` 句柄（`0 ms` 掉力矩切换）** — 全局唯一线程 `so101-control-actor` 在 `IDLE ↔ VLA_RUN ↔ GO_REST ↔ ESTOP_HOLD` 四态间独占串口总线。切换抓取任务或回 Rest **绝不**调用 `robot.disconnect()`，保持 `Torque_Enable = 1` 连续持位，杜绝机械臂砸桌。
2. **持位急停（`<1 ms` 异步信号唤醒 / `<35 ms` 锁死）** — 按下 `Esc`、点击 **🛑 急停** 或触发急停词时，通过异步信号安全的 `SIGUSR1` 自管道立刻写入 `Goal_Position = Present_Position`，在空中锁死当前姿态而不卸力。仅在操作员显式点击 **⏏ 断开连接** 或 `Ctrl+C` 时广播 `Torque_Enable=0` + `Lock=0` 彻底卸力。
3. **独占 V4L2 相机租约与诚实视觉边界** — `vla-runtime` 独占 `TOP` + `WRIST` 相机，通过 `/dev/shm` 原子中继已正立的 JPEG 帧给网关与 UI（`already_oriented=True`，零 `EBUSY` 冲突、零二次 180° 翻转）。System 2 VLM **严格只看 `TOP` + `WRIST`**，可选第三视角 `MAIN` 相机仅限人类观察与录屏。

---

## 系统架构

Web 控制台的 **`🗺 Harness 架构`** 标签页内置了以下三张从简到深的交互式架构图，点击任意节点即可实时查看当前编译的 `System Prompt`、`WorldSnapshot`、4 个工具的 JSON Schema 与源码契约。

### 1. 极简三层具身架构总览（System 2 / System 1 / System 0）

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/01-three-layer-overview.svg" alt="Alice Sorting Factory Harness v1.3.1 — 极简三层具身架构总览图" width="960">
</div>

### 2. 极简 ReAct 闭环状态机 & 4 大单职责注册工具调用全景图

每个注册工具严格遵循**单一职责**——彻底移除隐藏在 VLA 内部的 `checkpoint_vlm` 回调、移除导致连续抓同款物料被静默吞单的 3 秒语义去重窗，以及移除 `X1–X7` 官僚退出状态机：

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/02-react-state-machine.svg" alt="Alice Sorting Factory Harness v1.3.1 — 极简 ReAct 闭环状态机与 4 大单职责工具调用图" width="960">
</div>

### 3. 完整 16 节点 Harness 工程编排与并发安全架构图

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/03-engineering-orchestration.svg" alt="Alice Sorting Factory Harness v1.3.1 — 完整 16 节点 Harness 工程编排与并发安全架构图" width="960">
</div>

---

## 规范三物料分拣协议（`dual-snack-sorting-sort-v1`）

System 2 与零 LLM 直控接口统一根据 `hardware/profiles/so101-sort-en3.json` 校验下发给 VLA 的白名单规范英文指令：

| SKU ID | 物料名称 | 目标分拣仓 | 下发至 VLA 的规范英文指令 |
|---|---|---|---|
| `guoren` | 夏威夷果仁酥（棕色包装） | `left`（1 号左仓） | `Put the brown macadamia snack into the left box.` |
| `nangua` | 南瓜仁酥（绿白包装） | `middle`（2 号中仓） | `Put the pumpkin seed crisp into the middle box.` |
| `mahua` | 小麻花（黄色包装） | `right`（3 号右仓） | `Put the yellow twist snack into the right box.` |

---

## 快速上手

### 环境前提

- **操作系统**：Linux（已在 Ubuntu + V4L2 实机验证，Python 3.11+、可选 `uv`、Node.js 20+）
- **真机硬件**：SO-101 从臂（Feetech STS3215 串口总线）、`TOP` 俯视 USB 相机 + `WRIST` 腕部 USB 相机（640×480 MJPG），可选第三视角 `MAIN` 相机
- **显卡**：推荐 NVIDIA CUDA GPU 运行本地 30 Hz VLA 推理（`SmolVLA` 约占 2.4 GB 显存）

### 1. 安装隔离运行环境

```bash
git clone https://github.com/Yanshi-Robotics/alice-sorting-factory.git
cd alice-sorting-factory

# 1. 安装 System 2 后端 (.venv)、core-harness 与前端依赖
make setup

# 2. 安装独立的 System 1 vla-runtime/.venv（LeRobot 0.6.1 + PyTorch）
make setup-vla
```

### 2. 拉取或导入 VLA 权重

模型权重不提交进 Git，统一通过 [`policies/MANIFEST.json`](../../../policies/MANIFEST.json) 管理与校验：

```bash
# 方式 A：从 Hugging Face 拉取默认 SmolVLA 权重并校验 SHA-256
make pull-policy

# 方式 B：从本机已有权重目录导入
python3 scripts/pull_policy.py --from-local /path/to/your/smolvla-checkpoint

# 仅校验本机权重完整性
python3 scripts/pull_policy.py --verify-only
```

建议将离线视觉底座（`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`）预置在 `policies/base/smolvlm2-500m/`，以实现 100% 离线零等待热启动。

### 3. 配置硬件设备与模型参数（`config/config.yaml`）

```bash
cp config/config.example.yaml config/config.yaml
```

查看稳定的 Linux 持久化设备路径，防止 USB 重插导致端口漂移：

```bash
ls -l /dev/serial/by-id/     # 填入 config/config.yaml -> robot.follower_port
ls -l /dev/v4l/by-path/      # 填入 config/config.yaml -> cameras.top / wrist / main
```

同时将标定好的 SO-101 从臂标定文件放至 `hardware/calibration/follower/so101-follower.json`（已 gitignore）。

核心 `config/config.yaml` 参数示例：

```yaml
startup:
  auto_enter_on_pass: false    # 保持 false，确保启动阶段绝不自动上电接管力矩

ai:
  provider: "openai"           # 纯文字对话与 ReAct 规划：openai | deepseek | gemini | ollama
  model: "gpt-6.2-sol"         # 也可在 3D 闸门、设置中心与 Debug 控制台实时切换
  reasoning_effort: "low"      # none (gpt-5.4) | low | medium | high

vlm:
  provider: "openai"           # 独立 TOP+WRIST 视觉理解模型（可与任意语音/对话模型自由混搭）
  model: "gpt-6.2-astra"       # 如 gpt-6.2-astra | gpt-6.2-sol | gemini-3.8-flash | qwen3-vl:8b
  reasoning_effort: "low"
  max_image_dim: 768           # 384–1280 像素（更高分辨率显著降低三仓边界计数抖动）
  detail: "high"               # low | auto | high（TOP 俯视镜头解析精度）

voice:
  interaction_mode: "voice"    # voice | text
  voice_tier: "cloud_realtime" # cloud_realtime | gemini_live | hybrid_balanced | local_offline
  realtime_model: "gpt-realtime"
  realtime_voice: "marin"      # marin | shimmer | coral | sage | ballad | alloy | verse | cedar

robot:
  follower_port: "/dev/serial/by-id/..."
  max_duration_s: 20.0         # 原生 VLA 单次超时上限（覆盖 72 轨最大时长 14.07s）
  stop_on_rest: true           # 设为 false 可退化为纯固定时长原生裸跑
```

### 4. 配置 API Key（与 Git 和 `config.yaml` 严格隔离）

任选以下**一种**方式（密钥绝不写入 `config/config.yaml`，HTTP 接口永不回传明文）：

- **网页控制台**：点击启动门禁或顶栏的 **🔑 密钥 / Keys**（写入已 gitignore 的 `0600` 权限 `.api.key/` 文件并注入当前进程内存）。
- **本地密钥文件**：将纯密钥分别保存至 `.api.key/openai.key`、`.api.key/deepseek.key` 或 `.api.key/gemini.key`。
- **环境变量**：导出 `OPENAI_API_KEY`、`DEEPSEEK_API_KEY` 或 `GEMINI_API_KEY`。
- **100% 本地离线**：启动本地 `ollama serve` 并在启动门禁选择 `Ollama · qwen3-vl:8b`。

### 5. 启动与操作说明（统一 3D GUI 入口 + 内置低调维修 / Debug 视图）

```bash
# 统一单入口启动（默认打开 3D 赛博分拣工厂 GUI：http://127.0.0.1:8178）
make start        # 构建前端并启动统一服务
make run          # 若 frontend/dist 已构建，直接启动
make dev          # 开发者热更新模式（后端 :8179 + Vite :8178）

# 如需无 3D 渲染直接以纯 2D Debug 模式启动（命令行快捷参数）
python3 scripts/launch.py --mode debug   # 或：make run-debug
```

浏览器打开 **`http://127.0.0.1:8178`**：

1. **3D 赛博入口闸门（语音/对话模型与 TOP+WRIST 视觉模型完全独立解耦）**：
   - 身着废土工装服的 Alice（`alice-wasteland-v1.vrm`）驻守在雨夜装甲闸门前。
   - 右侧玻璃面板支持选择交互模式（语音 + 文字 / 纯文字），并分别独立配置 **语音/对话模型**（`OpenAI Realtime`、`Gemini 3.8 Live`、`DeepSeek + 本地 SenseVoice/Kokoro`、`Ollama 100% 离线`）与 **TOP+WRIST 视觉理解模型（`vlm:`）**（支持跨厂商自由混搭，例如 Gemini Live 语音 + OpenAI `gpt-6.2-astra` VLM 或本地 `qwen3-vl:8b`）；支持入口内联直填 API Key 与 **🔑 密钥管理**，并通过 `POST /api/config/check` 双通道就绪核验后解锁闸门并连接 SO-101。
2. **3D 分拣车间、左侧三屏安防监控台与加固 ReAct 闭环**：
   - **左侧三块直显监控屏**：左侧上下叠放 `TOP` 俯视 + `WRIST` 腕部（内倾 `+10°`）与右侧 `MAIN` 主屏同框常显，直连 `/ws/cameras?roles=top,wrist,main&fps=12` 多路复用二进制流；点击屏幕即可切换 `monitor_inspector` 特写并显示顶部悬浮监控退出/切角控制条。
   - **四档实时语音、WASM 唇形同步与闭环 ReAct 守卫**：集成 `wlipsync@1.3.1` 五元音口型、11 套单槽 `.vrma` 动画、可选本地 BlazeFace 视线追踪、WebRTC/SSE 完整工具调用状态机（抓取后库存自动标 `stale` 强制重盘点、超时未归位防盲重抓守卫、`tool_exec` 全链路追踪）、机械臂忙碌自动静音的主动陪聊引擎 + 60 秒离席退回闸门外节能守卫、纯展示模式（`H` 键），以及 `<1 ms` 语音 / `Esc` 急停快通道。
   - **车间直控抽屉与草稿事务设置中心**：内置零 LLM 单品直抓 / 双摄盘点 / 暂停持位 / 回 Rest / 安全断开；设置中心采用显式 `取消`/`保存设置` 草稿事务，支持独立切换语音与 VLM 模型、逐音色试听（`POST /api/voice/test`）、Kokoro 语速/音量滑块、实时麦克风电平条、后端权威 6 槽激活链路与 GPU 显存遥测，以及用户摄像头切换。
3. **左下角低调「🔧 维修」入口 ↔ 2D Debug 控制台（共享底层通道与全量记录）**：
   - 在 3D 入口或 3D 车间点击左下角低调的 **`🔧 维修`** 按钮，可原地无缝切入 2D 工程 Debug 控制台（不断开真机、不掉力矩）。两侧共享同一 `station-01` 会话与底层通道，3D 页面里的文字 SSE 流式对话、WebRTC 实时语音转录、工具调用与急停记录均可在 Debug 对话栏与 **`📜 交互与追踪`** 实时查看；点右上角 **`🏭 返回 3D 界面`** 即可无缝回到 3D 车间。

---

## 仓库目录结构

```text
alice-sorting-factory/
├── core-harness/       # 纯 Python System-2 核心包（SKU 注册表、双语 Prompt 编译器、VLM 解析、IPC 编解码）
├── backend/            # FastAPI 网关（conversation_hub、tool_executor、CameraHub、VlaSupervisorManager）
├── vla-runtime/        # 自包含 System-1/0 真机运行时（LeRobot 0.6.1 零限幅驱动、3 路点回位、4 态 Actor）
├── frontend/           # React 19 + TypeScript + Vite 控制台（中英双语 Harness 界面 + 3 张交互式 SVG 图）
├── assets/readme/      # 面向文档的中英双语出版级独立 SVG 架构图
├── docs/i18n/zh/       # 简体中文文档目录
├── config/             # config.example.yaml 配置模板（本地 config.yaml 已 gitignore）
├── hardware/           # 相机模板、工位契约（so101-sort-en3.json）、标定槽位（已 gitignore）
├── policies/           # 按模型架构隔离的权重槽位（base/、smolvla/、pi05/、groot/）与 MANIFEST.json
├── scripts/            # setup_vla.py、pull_policy.py、generate_readme_diagrams.py、audit_oss_release.py、dev.py
└── Makefile            # 统一安装 / 构建 / 运行 / 测试 / 开源脱敏审计入口
```

---

## 离线测试与开源脱敏检查

全部 4 层均配有零硬件/零 GPU 离线自动化测试（所有回放日志自动隔离到临时目录）：

```bash
make test       # core-harness + backend + vla-runtime（含 12 姿态 URDF 正运动学防刮板与 <35 ms 热切换压测）+ frontend
make build      # TypeScript 类型检查（tsc --noEmit）+ Vite 生产构建
make audit-oss  # 扫描跟踪与候选文件，阻断密钥、本机路径、USB 序列号与 >50 MB 二进制文件
```

如需在修改架构图后重新生成独立的中英双语 README SVG：

```bash
python3 scripts/generate_readme_diagrams.py
```

---

## 版本路线图

- **v1.4.0（当前版本 · Phase 2A 3D GUI、VLM/语音独立解耦与闭环 ReAct 加固）**：完整 3D 赛博入口闸门与分拣车间、废土工装服 Alice VRM 1.0（`alice-wasteland-v1.vrm`）与 11 套单槽 `.vrma` 动画、左侧三屏直显安防监控台（`tri-monitor-console-v1.glb` 直连 `/ws/cameras`）、独立 `vlm:` 视觉模型与四档实时语音（`OpenAI Realtime` / `Gemini 3.8 Live` / `DeepSeek + SenseVoice/Kokoro` / `Ollama 离线`）自由混搭 + WASM `wLipSync`、闭环 ReAct 防陈旧盘点与防盲重抓守卫 + SSE 流式对话、草稿事务设置中心（逐音色试听 + 6 槽链路与显存遥测）、纯展示模式（`H`），以及双模式启动脚本（`make run-gui` 与零 WebGL `make run-debug`）。
- **v1.3.1（Phase 1 Harness）**：极简 3 原语架构、原生 LeRobot `0.6.1` 零限幅透传、3 路点防刮板 + 肩轴收敛栅栏回 Rest、`<35 ms` 全向零掉臂热切换、零 LLM 直控条、中英双语控制台，以及出版级中英双语 SVG 架构文档。

---

## 开源协议与致谢

本项目基于 **Apache License 2.0** 协议开源（详见 [`LICENSE`](../../../LICENSE)）。  
第三方 CC0 材质、SO-101 URDF 几何来源与模型署名信息详见 [`assets/licenses/ATTRIBUTION.md`](../../../assets/licenses/ATTRIBUTION.md)。
