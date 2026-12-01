# Alice Sorting Factory

[![Release](https://img.shields.io/badge/Release-v1.4.1-2563eb?style=flat-square)](https://github.com/Yanshi-Robotics/alice-sorting-factory/releases/tag/v1.4.1) [![License](https://img.shields.io/badge/License-Apache--2.0-16a34a?style=flat-square)](../../../LICENSE) [![LeRobot](https://img.shields.io/badge/LeRobot-0.6.1-059669?style=flat-square)](architecture.md) [![UI](https://img.shields.io/badge/%E7%95%8C%E9%9D%A2-3D%20GUI%20%2B%202D%20Debug-7c3aed?style=flat-square)](configuration.md)

[English](../../../README.md) · 简体中文

**面向桌面 SO-101 真机机械臂的开源 3D 具身智能分拣应用与物理安全脚手架。** 系统将 3D 赛博入口闸门与分拣车间界面（废土工装 `Alice` VRM 1.0、四档实时语音、左侧三屏实况监控台与原地零 WebGL 2D 调试视图）、解耦的 **System 2** 视觉理解（`vlm:`）与语音/对话工具编排，以及完全自包含的 **System 1 / System 0** 原生 LeRobot `0.6.1` 真机运行时（`vla-runtime/`）整合为单命令本地应用。

**适用范围与验证边界**：面向 Linux（`x86_64`）+ SO-101 从臂 + `TOP`/`WRIST` 双 USB 相机 + NVIDIA CUDA 显卡。默认配置 `SmolVLA` V2 权重（[`yanshi-robotics/so101-smolvla-sort-en3-v2-96ep-20261130`](https://huggingface.co/yanshi-robotics/so101-smolvla-sort-en3-v2-96ep-20261130)，`best-step-017500`，离线全门禁通过、待真机实测验收），[`policies/MANIFEST.json`](../../../policies/MANIFEST.json) 中的 `π₀.₅` 与 `GR00T N1.7` 为预留架构槽位。服务启动阶段绝不打开串口或上电接管力矩，仅在全部必检项通过且操作员显式点击连接后才激活真机。

[快速开始](#快速开始) · [模型与语音组合](#模型与语音组合) · [系统架构](architecture.md) · [配置与硬件接入](configuration.md) · [物理安全与边界](#物理安全与当前边界)

<div align="center">
  <img src="../../../assets/readme/images/sorting-workshop-v140.jpg" alt="Alice Sorting Factory v1.4.1 3D 分拣车间界面：废土工装 Alice、左侧 TOP/WRIST/MAIN 三屏监控台、激活模型胶囊与安全控制栏" width="960">
</div>

*3D 分拣车间待机预览（`?qaPreview=workshop`，零硬件动作）：展示废土工装 Alice VRM 1.0、左侧 `TOP`/`WRIST`/`MAIN` 三屏安防监控台、顶部实时语音/视觉模型状态胶囊与直控安全按钮。*

<details>
<summary>3D 赛博入口闸门 — 独立解耦的语音与 VLM 就绪核验面板</summary>
<div align="center">
  <img src="../../../assets/readme/images/cyber-gate-v140.jpg" alt="Alice Sorting Factory v1.4.1 3D 赛博入口闸门：废土工装 Alice 与语音/对话、TOP+WRIST VLM 独立选择与安检面板" width="960">
</div>
<p>入场闸门视图：分别独立选择语音/对话方案与 <code>TOP+WRIST</code> 视觉理解模型，并实时展示双通道入场安检状态，全部必检项通过后才解锁闸门并连接 SO-101。</p>
</details>

---

## v1.4.1 核心特性

- **统一 VLM 承担 System 2 ReAct + 语音薄前端**：后端 `vlm:`（`UnifiedConversationHub` + `StationAgentBridge`）统一承担 3D 语音与 2D 文字全部模式的 `TOP + WRIST` 双摄视觉盘点与多步 ReAct 任务编排；端到端实时语音模型（`gpt-realtime`、`gemini-3.8-live`）严格作为低延迟语音薄前端（听讲、打断、`>= 5 s` 静默闲聊、`<1 ms` 急停，及仅限 `dispatch_station_task` / `cancel_station_task` / `get_station_status` 薄桥接），永不直接接触物理或 VLM 工具。
- **统一 3D 赛博车间 + 零 WebGL 2D 调试台**：默认启动 3D 闸门与车间（`make start` / `make run-gui`），内置废土工装 Alice（`alice-wasteland-v1.vrm`）、WASM `wLipSync` 口型与三屏实况监控台（`TOP`、`WRIST`、`MAIN`）；点左下角 **🔧 维修** 可不断连原地切换至 2D Debug 控制台（也可 `make run-debug` 纯 2D 启动）。
- **前置门禁加固与每轮全链路飞行记录仪**：执行前强制校验 `precondition_stale_inventory`、`precondition_target_absent` 与 `precondition_arm_out_of_rest` 不变量；`RunRecorder` 自动完整留档每轮结构化日志与 VLM 原图（`temp/runs/YYYY-MM-DD/run-.../`），三摄录像支持在设置中心手动开关与滚动容量上限；配套草稿事务设置中心（逐音色试听、6 槽激活链路与 GPU 显存遥测）、可中断 SSE 流式对话与纯净展示模式（`H` 键）。
- **3 条物理最小不变量**：单主控线程独占 `SOFollower` 句柄（`0 ms` 掉力矩切换）、`<1 ms` `SIGUSR1` 持位急停（`Goal_Position = Present_Position`），以及 `/dev/shm` 独占 V4L2 双摄中继（VLM 严守仅看 `TOP` + `WRIST`，`MAIN` 仅限人类观察）。

---

## 系统架构与 Harness 编排

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/01-three-layer-overview.svg" alt="Alice Sorting Factory v1.4.1 — 三层具身架构总览图" width="960">
</div>

System 2 通过 4 个单职责原子工具（`get_arm_pose_status`、`inspect_sorting_station`、`execute_vla_pick_and_place`、`return_arm_to_rest`）完成闭环决策，System 1 以原生零限幅 30 Hz 运行 LeRobot `0.6.1` 推理，System 0 负责确定性 3 路点防刮板回 Rest 与持位急停。

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/03-engineering-orchestration.svg" alt="Alice Sorting Factory v1.4.1 — 完整 16 节点 Harness 工程编排与并发安全架构图" width="960">
</div>

独立 ReAct 状态机（图 ②）与完整物理安全细则见 [`docs/i18n/zh/architecture.md`](architecture.md)（2D Debug 控制台 **`🗺 Harness 架构`** 页同样内置三张交互式架构图）。

### 分拣任务协议（`dual-snack-sorting-sort-v1`）

| SKU ID | 物料名称 | 目标分拣仓 | 下发至 VLA 的规范英文指令 |
|---|---|---|---|
| `guoren` | 夏威夷果仁酥（棕色包装） | `left`（1 号左仓） | `Put the brown macadamia snack into the left box.` |
| `nangua` | 南瓜仁酥（绿白包装） | `middle`（2 号中仓） | `Put the pumpkin seed crisp into the middle box.` |
| `mahua` | 小麻花（黄色包装） | `right`（3 号右仓） | `Put the yellow twist snack into the right box.` |

---

## 快速开始

**环境前提**：Linux（`V4L2`、Python `3.11+`、可选 `uv`、Node.js `20+`），已标定的 SO-101 从臂与 `TOP` + `WRIST` 双 USB 相机（`640×480` MJPG，可选第三视角 `MAIN`），以及 NVIDIA CUDA 显卡（`SmolVLA` 约占 `2.4 GB` 显存）。

### 1. 安装隔离运行环境

```bash
git clone https://github.com/Yanshi-Robotics/alice-sorting-factory.git
cd alice-sorting-factory

make setup            # 安装 System 2 后端 (.venv)、core-harness 与前端依赖
make setup-vla        # 安装独立的 System 1 vla-runtime/.venv（LeRobot 0.6.1 + PyTorch）
make download-models  # 可选：下载本地 CPU 离线语音模型（Silero VAD + SenseVoice + Kokoro v1.1）
```

### 2. 拉取或导入 VLA 权重

```bash
make pull-policy      # 从 Hugging Face 拉取默认 SmolVLA 权重并校验 SHA-256
# 或从本机已有权重目录导入：
python3 scripts/pull_policy.py --from-local /path/to/your/smolvla-checkpoint
```

将 `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` 预置到 `policies/base/smolvlm2-500m/` 可实现 100% 离线零等待热加载。

### 3. 配置硬件路径与密钥

```bash
cp config/config.example.yaml config/config.yaml
ls -l /dev/serial/by-id/     # 填入 robot.follower_port
ls -l /dev/v4l/by-path/      # 填入 cameras.top / wrist / main
```

将从臂标定文件放至 `hardware/calibration/follower/so101-follower.json`。API 密钥可直接在 3D 闸门面板录入（**🔑 密钥** → 已 gitignore 的 `0600` 文件 `.api.key/`），或通过环境变量（`OPENAI_API_KEY`、`DEEPSEEK_API_KEY`、`GEMINI_API_KEY`）注入。完整 `config.yaml` 参数与操作细则见 [`docs/i18n/zh/configuration.md`](configuration.md)。

### 4. 启动应用

```bash
make start        # 构建前端并启动 3D 赛博分拣工厂 GUI（http://127.0.0.1:8178）
make run          # 若 frontend/dist 已构建，直接启动
make run-debug    # 直接以零 WebGL 纯 2D Debug 控制台启动
make dev          # 开发者热更新模式（后端 :8179 + Vite :8178）
```

---

## 模型与语音组合

语音/对话链路与 `TOP + WRIST` 视觉理解（`vlm:`）**完全解耦**——下表任选一档负责听讲与对话规划，同时可自由搭配任意视觉模型（默认 `openai / gpt-6.2-astra`，可选 `gemini-3.8-flash`、`deepseek-v4-pro` 或本地 `ollama / qwen3-vl:8b`）。

| 语音 / 对话档位 | 密钥或本地服务 | 本地语音包（`make download-models`） | 传输链路与特点 |
|---|---|---|---|
| **OpenAI Realtime**（默认） | `OPENAI_API_KEY` | 无需下载 | WebRTC 音频直连，异常自动降级 WS 中继（`gpt-realtime` / `gpt-realtime-mini`） |
| **Gemini 3.8 Live** | `GEMINI_API_KEY` | 无需下载 | 原生全双工 `gemini-3.8-live` 实时音频与工具调用 |
| **DeepSeek + 本地声纹** | `DEEPSEEK_API_KEY` | 仅语音模式需要（纯文字无需下载） | 国内直连 DeepSeek 规划 + 本地 CPU `Silero VAD` / `SenseVoice` / `Kokoro v1.1`（`0 GB` 显存） |
| **Ollama 全离线** | 本地 `ollama serve` | 仅语音模式需要（纯文字无需下载） | 100% 离线本地大模型（如 `qwen3:4b`）+ 本地 CPU 语音栈 |

---

## 仓库结构

| 目录 | 职责说明 |
|---|---|
| `core-harness/` | 纯 Python System 2 核心包：SKU 注册表、中英 Prompt 编译器、ASR/运行时守卫、IPC 编解码 |
| `backend/` | FastAPI 网关：`conversation_hub`、`tool_executor`、解耦视觉/语音适配、`CameraHub`、VLA 守护 |
| `vla-runtime/` | 自包含 System 1/0 运行时：原生 LeRobot `0.6.1` 零限幅 Actor、3 路点回 Rest、`SIGUSR1` 急停 |
| `frontend/` | React 19 + TypeScript + Vite 前端：3D 闸门/车间（R3F + VRM 1.0 + `wLipSync`）与懒加载 2D 调试台 |
| `config/` | [`config.example.yaml`](../../../config/config.example.yaml) 配置模板（本机 `config.yaml` 已 gitignore） |
| `hardware/` | 工位协议（[`so101-sort-en3.json`](../../../hardware/profiles/so101-sort-en3.json)）、相机模板与已 gitignore 标定槽位 |
| `policies/` | 按模型架构隔离的权重槽位（`base/`、`smolvla/`、`pi05/`、`groot/`）与 [`MANIFEST.json`](../../../policies/MANIFEST.json) |
| `assets/` | CC0 PBR 贴图、角色溯源 [`PROVENANCE.json`](../../../assets/character/PROVENANCE.json)、[`ATTRIBUTION.md`](../../../assets/licenses/ATTRIBUTION.md)、README 实景图与 SVG |
| `scripts/` | `launch.py`、`dev.py`、`setup_vla.py`、`pull_policy.py`、`download_models.py`、`audit_oss_release.py` 与 Blender 资产管线 |
| `docs/` | 中英双语深度文档：[系统架构](architecture.md)、[配置与操作指南](configuration.md) |

---

## 测试与开源脱敏检查

全部 4 层测试均可在零硬件、零 GPU 环境下离线运行（测试回放日志自动隔离到临时目录）：

```bash
make test       # core-harness + backend + vla-runtime + frontend（Vitest）
make build      # TypeScript 严格类型检查（tsc --noEmit）+ Vite 生产构建
make audit-oss  # 扫描候选跟踪文件，阻断密钥、本机路径、USB 序列号与超 50 MB 文件
```

---

## 物理安全与当前边界

| 维度 | 当前状态（`v1.4.1`） | 边界与操作员须知 |
|---|---|---|
| **离线自动化验证** | 四层纯 CPU 单测 + 前端生产构建 + `audit-oss`（`0` 违规）全部通过 | 离线测试仅验证软件、IPC 与回位运动学逻辑，不替代真机标定与实测验收 |
| **VLA 策略权重** | 已切换默认 `SmolVLA` V2 权重（`yanshi-robotics/so101-smolvla-sort-en3-v2-96ep-20261130@best-step-017500`，离线全门禁通过，待真机实测验收） | `policies/MANIFEST.json` 中 `π₀.₅` 与 `GR00T N1.7` 为预留槽位，暂未发布对应权重 |
| **真机硬件运行** | Linux `x86_64` + SO-101 从臂 + V4L2 相机 | 真机运行时请在伸手可及处保留物理断电开关；切勿在机械臂悬空时断开 `SOFollower`（断连会释放力矩） |

---

## 开源协议与致谢

- **源代码与原创架构图**：基于 **Apache License 2.0** 协议开源（见 [`LICENSE`](../../../LICENSE)）。
- **角色模型与第三方资产**：`alice-wasteland-v1.vrm` 基于 pixiv `VRM1_Constraint_Twist_Sample` 遵循 **VRM Public License 1.0**（`commercialUsage: corporation`、`allowModificationRedistribution`）。完整 CC0 贴图、URDF 与模型署名详见 [`assets/licenses/ATTRIBUTION.md`](../../../assets/licenses/ATTRIBUTION.md) 与 [`assets/character/PROVENANCE.json`](../../../assets/character/PROVENANCE.json)。
