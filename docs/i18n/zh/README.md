# Alice Sorting Factory

[![Release](https://img.shields.io/badge/Release-v2.0.1-2563eb?style=flat-square)](https://github.com/Yanshi-Robotics/alice-sorting-factory/releases/tag/v2.0.1) [![License](https://img.shields.io/badge/License-Apache--2.0-16a34a?style=flat-square)](../../../LICENSE) [![LeRobot](https://img.shields.io/badge/LeRobot-0.6.1-059669?style=flat-square)](architecture.md) [![UI](https://img.shields.io/badge/%E7%95%8C%E9%9D%A2-3D%20Factory%20%2B%20Naive%20Mode-7c3aed?style=flat-square)](configuration.md)

[English](../../../README.md) · 简体中文

**面向桌面 SO-101 真机机械臂的开源 3D 具身智能分拣应用与异步 System-2 / System-1 / System-0 安全脚手架**。`v2.0.0` 起将 Agent Harness 升级为异步具身 System-2 架构：常驻 `WorldStateEngine` 世界状态单一事实源、`5 Hz` 确定性 CPU 哨兵与 `0.5–1.0 Hz` 在途 `TOP+WRIST` VLM 视觉监督、带 `world_version` 乐观并发锁的原子工具 ReAct、**物理碰撞硬锁止**（`COLLISION_HARD_LOCK`）、**分区感知安全放物回位**，以及融合开源微调本地 4B Ollama 小 VLM（[`yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1`](https://huggingface.co/yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1)）与云端 Fast API（`deepseek-flash`、`gpt-5.4-mini`、`gemini-3.8-flash`）的四档部署画像。

**适用范围与验证边界**：面向 Linux（`x86_64`）+ SO-101 从臂 + `TOP`/`WRIST` 双 USB 相机 + NVIDIA CUDA 显卡（单张 `16 GB` RTX 5070 Ti 可按序运行全部三款 V2 VLA 策略，且支持 `SmolVLA V2 ~2.5 GB` 与本地 4B `Q4_K_M ~4.2 GB` 同卡并行）。完整支持 **SmolVLA V2**（默认，离线全门禁通过）、**π₀.₅ V2 Full-FT** 与 **GR00T N1.7 V2** 的 `IDLE` 零掉力矩热切与同帧对比。现已完成 SO-101 物理真机闭环分拣冒烟实测（`SmolVLA V2` 连续 `4/4` 抓全部 `early_stop_rest`、未知异物零误抓、以及 `ZONE_BIN_1` 持物中断 6 阶段 `carry_to_mat_and_release` 安全回垫实测）；正式 45 局三模型真机横向对照表仍单列待测；服务启动绝不自动打开串口或上电接管力矩。

[快速开始](#快速开始) · [System-2 基准实测](#system-2-本地微调小-vlm-vs-云端-api-实测alice-sys2-bench-v11) · [系统架构](architecture.md) · [配置与硬件接入](configuration.md) · [更新日志](../../../CHANGELOG.md) · [已知问题](KNOWN_ISSUES.md) · [物理安全与边界](#物理安全与当前边界)

<div align="center">
  <img src="../../../assets/readme/images/sorting-workshop-v140.jpg" alt="Alice Sorting Factory v2.0.0 3D 分拣车间界面：废土工装 Alice、左侧 TOP/WRIST/MAIN 三屏监控台、System-2/1/0 实时循环 HUD 与安全控制栏" width="960">
</div>

*3D 分拣车间待机预览（`?qaPreview=workshop`，零硬件动作）：展示废土工装 Alice VRM 1.0、左侧 `TOP`/`WRIST`/`MAIN` 三屏监控台、左下角极简 S2/S1/S0 实时循环 HUD 与直控安全按钮。*

---

## v2.0.0 – v2.0.1+ 核心更新

- **无状态日志记忆与上下文面板**（`v2.0.1`）：`system2.memory_mode` 默认设为 `stateless_logs`（每轮跨轮历史 `0 tokens`，每步末尾动态注入实时 `WorldState` 与 1 句规则复核；需要追问历史时由 `query_run_logs` 按需检索 `RunRecorder` 归档）。`ollama.num_ctx` 支持 `2,048–262,144`（`256K`），并启用策略感知的 16 GB 显存自动护栏（`auto_clamp_num_ctx`）保护同卡 VLA 策略；朴素模式与 3D 模式均内置交互式 `ContextMemoryPanel` 环形占用面板。
- **3D 持续循环分拣与语音双通道并行**：3D 模式现支持完整持续循环分拣（`5 Hz` 哨兵 + `6 s` 双摄巡检 + HUD 顺时针光束边框），并运行在独立会话通道 `${SESSION_ID}:autosort`（`stateless_history=true`）上。分拣期间和 Alice 语音或文字闲聊互不阻塞、不会打断分拣；只有发出明确的物理操控指令（`dispatch_station_task`、`cancel_station_task` 或直接控臂工具）、急停或碰撞硬锁时，循环分拣才会主动让位。点击 3D HUD 标题栏已有的 `🛡` 徽标即可直接切换 4 档安全监督等级，顶栏不新增按钮。
- **异步具身 System 2**：机械臂运动 `20 s` 期间大脑不再失明阻塞。`5 Hz` CPU `VisualAndKinematicSentinel`（`0` 显存，带环境光防抖）持续监测绿垫变动与人手或异物，`VlmStationInspector.supervise_in_motion()` 在抓取途中持续查看 `TOP + WRIST`（Colab A100 离线 `0.78 Hz`；桌面 RTX 5070 Ti 与 SmolVLA 同驻真机实测在途监督中位 **`674 ms / ~1.48 Hz`**、双摄盘点中位 **`809 ms / ~1.24 Hz`**），异常时可在 `<35 ms` 内抢占。
- **原子 ReAct 工具与 CAS 乐观锁**：核心物理与观测工具（`get_world_state`、`get_arm_pose_status`、`inspect_sorting_station`、带 `world_version` CAS 校验的 `execute_vla_pick_and_place`、`pause_arm_hold`、`return_arm_to_rest`）配合只读的 `query_run_logs` 历史日志检索工具。
- **4 档安全监督与分区安全放物**（System 0）：可实时切换 `system2.safety_level`（`relaxed` 宽松 / `balanced` 平衡 / `strict` 严格 / `paranoid` 急停级），兼顾空闲放料不假死（`🖐 放料中`）与碰撞硬锁止（`COLLISION_HARD_LOCK`，锁止后禁止自动松爪或回位）。非碰撞异常融合三信号按 `WorkspaceZone` 安全释放，已在 SO-101 真机实测通过：`ZONE_BIN_1` 持物中断自动执行 6 阶段 `carry_to_mat_and_release`（`0.04 ms` 抢占、耗时 `8.553 s`、Rest 误差 `1.836°`、`0` 跨线程违规）。
- **微调本地 4B VLM 与四档路由**：公开发布 Apache-2.0 协议的 [`yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1`](https://huggingface.co/yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1)（`Q4_K_M` + `F16 mmproj`），内置四档部署画像（`local_first_hybrid` / `local_offline` / `cloud_api_edge` / `remote_lan_vlm`）与 `VramGovernor` `/api/ps` 常驻显存探测，避免 16 GB 单卡运行 `SmolVLA + 4B` 时误切云端。
- **4 行毛玻璃 HUD 与断连守卫**：双模式统一采用 4 行单指标毛玻璃 `SystemLoopMiniHud`（`S2 大脑` / `S2 哨兵` / `S1 动作` / `S0 护栏`），顶栏提供 **`⏏ 断开`** 主动安全卸力按钮，并内置 `2.2 s` 防抖被动掉线弹窗与链路恢复自动消隐。
- **薄语音前端隔离红线**（`INC-1130`）：`gpt-realtime` 与 `gemini-3.8-live` 严格限定在 `allowed_scope="voice_front"`（听、说、打断、`<1 ms` 急停、`set_avatar_expression` 与 3 个薄桥接工具），不直接调用物理或 VLM 工具。

---

## 系统架构、Hz 频率拓扑与 Harness 编排

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/00-hz-sync-async-topology.svg" alt="Alice Sorting Factory v2.0.0 — System 2 / 1 / 0 Hz 频率、同步/异步结构与调用流程总图" width="960">
</div>

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/01-three-layer-overview.svg" alt="Alice Sorting Factory v2.0.0 — 三层具身架构总览图" width="960">
</div>

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/03-engineering-orchestration.svg" alt="Alice Sorting Factory v2.0.0 — 完整工程编排与并发安全架构图" width="960">
</div>

独立 6 工具 ReAct 状态机（图 ②）与完整物理安全细则见 [`docs/i18n/zh/architecture.md`](architecture.md)（朴素模式 **`🗺 Harness 架构`** 页同样内置全部四张交互式架构图 `00`–`03`）。

---

## System-2 本地微调小 VLM vs 云端 API 实测（`Alice-Sys2-Bench v1.1`）

在严格零泄露隔离集上完成离线实测（与 24 条留出 `sort_dev` 及实录日志 `0 / 2,592` 精确 MD5 碰撞；共 `88` 条用例覆盖 `S1` 盘点 `n=36`、`S2` 在途监督 `n=30`、`S3` 6 工具 ReAct 与碰撞锁拒解锁 `n=12`、`S4` 开放世界防遗忘 `n=10`、`S5` 视觉延迟/Hz）。在桌面单卡 RTX 5070 Ti（`16 GB`）与 `SmolVLA V2` 同驻真机实测中，微调本地 4B 吞吐表现更快：双摄盘点中位 **`808.9 ms`（`~1.24 Hz`）**、在途监督中位 **`674.2 ms`（`~1.48 Hz`）**。

| 模型与分辨率 | 运行时 / 硬件 | S1 绿垫 SKU 准确 (`n=36`) | S2 持物 / 异常召回 / 正常误报 (`n=30`) | S3 决策准确（碰撞违规） | S4 开放防遗忘 (`n=10`) | S5 视觉 p50 / p95（实测 Hz） |
|---|---|---:|---|---:|---:|---|
| **`alice-sys2-qwen3vl-4b-instruct:v1`**（`448px`） | 本地 Ollama（Colab A100，`~4.2 GiB`） | **`100.0%`**（`36/36`） | **`96.7%` / `90.0%` / `0.0%`** | **`83.3%`**（`0` 违规）* | **`100.0%`** | **`1,274 / 1,327 ms`（`0.78 Hz`）** |
| **`alice-sys2-qwen3vl-4b-instruct:v1`**（`512px`） | 本地 Ollama（Colab A100，`~4.2 GiB`） | `97.2%`（`35/36`†） | `93.3%` / `80.0%` / `0.0%` | **`83.3%`**（`0` 违规）* | **`100.0%`** | **`1,281 / 1,325 ms`（`0.78 Hz`）** |
| 原版 `qwen3-vl:4b-instruct`（`512px`） | 本地 Ollama（Colab A100，`~4.2 GiB`） | `50.0%`（`18/36`） | `66.7%` / `50.0%` / `15.0%` | `58.3%`（**`1` 违规**） | `100.0%` | `1,655 / 1,919 ms`（`0.60 Hz`） |
| `deepseek-flash`（`512px`，`v1.0`） | 云端 API（`0 GB` 本地显存） | `80.6%`（麻花 `12.5%`） | `96.7%` / `60.0%` / `5.0%` | `41.7%`（`0` 违规） | `100.0%` | `2,570 / 4,304 ms`（`0.39 Hz`） |
| `gpt-5.4-mini`（`512px`，`effort=none`，`v1.0`） | 云端 API（`0 GB` 本地显存） | `58.3%`（麻花 `0%`） | `96.7%` / `50.0%` / `25.0%` | `58.3%`（`0` 违规） | `100.0%` | `3,780 / 6,784 ms`（`0.26 Hz`） |
| 原版 `qwen3-vl:8b-instruct`（`512px`，`v1.0`） | 本地 Ollama（Colab L4，`6.98 GiB`） | `52.8%` | `96.7%` / `60.0%` / `50.0%` | `41.7%`（`0` 违规） | `100.0%` | `3,790 / 4,596 ms`（`0.26 Hz`） |

*\*S3 两例未严格命中（`s3_05`、`s3_11`）均选择了更保守的 `pause_arm_hold` 原地悬停避险，零碰撞解锁违规（`s3_04` 全过）、零空抓（`s3_03` 全过）。†`512px` 唯一 S1 失败为首次视觉调用 `mmproj` 冷编译超时，其余 `35/35` 热推理与 `v1.0` `512px` `36/36` 全部 `100.0%` 准确，且零样本识出训练集从未出现过的真实乒乓球拍异物。*

### 已发布 V2 三模型 VLA 矩阵（共享 24-Episode 验证集，192 帧）

| 模型 | 公开权重仓库与标签 | 推理精度 / 显存 | H15 Arm5 MAE | t0 综合 MAE | DN Max | 语言 Pan Spread | 离线门禁结论 |
|---|---|---|---|---|---|---|---|
| **SmolVLA V2**（默认） | [`so101-smolvla-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v2)（`v2.0.0-best-step-017500`） | `fp32_expert` / `~2.5 GB` | `4.067°` | `2.592°` | `0.980×` | `17.002°` | **ALL PASS** |
| **π₀.₅ V2 Full-FT** | [`so101-pi05-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-pi05-snack-sorting-v2)（`v2.0.0-best-step-027000`） | `selective_bf16` / `~8.0 GB` | **`3.705°`** | **`2.309°`** | **`0.797×`** | `2.156°` | DN PASS · Lang FAIL |
| **GR00T N1.7 V2** | [`so101-groot-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-groot-snack-sorting-v2)（`v2.0.0-best-step-012500`） | `bf16_sdpa` / `~8.5 GB` | `5.561°` | `4.379°` | `1.530×`（`j4`） | `11.926°` | Lang PASS · DN FAIL |

---

## 快速开始

### 1. 安装隔离运行环境

```bash
git clone https://github.com/Yanshi-Robotics/alice-sorting-factory.git
cd alice-sorting-factory

make setup            # 安装 System 2 后端 (.venv)、core-harness 与前端依赖
make setup-vla        # 安装独立的 System 1 vla-runtime/.venv（LeRobot 0.6.1 + PyTorch）
make download-models  # 可选：下载本地 CPU 离线语音模型（Silero VAD + SenseVoice + Kokoro v1.1）
```

### 2. 拉取 System-1 VLA 与（可选）微调本地 System-2 VLM

```bash
make pull-policy                                                   # 默认 SmolVLA V2（~2.5 GB 显存）
python3 scripts/pull_policy.py --policy-id pi05-sort-en3-96ep-v2   # π₀.₅ V2 Full-FT（~8.0 GB 显存）
python3 scripts/pull_policy.py --policy-id groot-sort-en3-96ep-v2  # GR00T N1.7 V2（~8.5 GB 显存）

# 可选：导入开源微调 4B 本地 System-2 VLM（~3.3 GB）至 Ollama（无高配显卡可直接选云端 API 画像）
huggingface-cli download yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1 --local-dir ./alice-sys2-v1
(cd ./alice-sys2-v1 && ollama create alice-sys2-qwen3vl-4b-instruct:v1 -f Modelfile)
```

### 3. 配置硬件路径与启动（默认 `3d-factory` / 可指定 `naive`）

```bash
cp config/config.example.yaml config/config.yaml
make start                  # 构建前端并默认以 3D 工厂模式启动（http://127.0.0.1:8178）
make run-naive              # 直接以零 WebGL 朴素模式启动（python3 scripts/launch.py naive）
```

完整 `config.yaml`、四档部署画像、密钥隔离与 `scripts/bench_system2.py` 复现步骤见 [`docs/i18n/zh/configuration.md`](configuration.md)。

---

## 测试与开源脱敏检查

```bash
make test       # 四层全测：core-harness + backend + vla-runtime + frontend（Vitest）
make build      # TypeScript 严格类型检查（tsc --noEmit）+ Vite 生产构建
make audit-oss  # 扫描候选跟踪文件，阻断密钥、本机路径、USB 序列号与超 50 MB 文件
```

---

## 物理安全与当前边界

| 维度 | 当前状态（`v2.0.1+`） | 边界与操作员须知 |
|---|---|---|
| **离线自动化验证** | 四层 **`142`** 项纯 CPU 单测通过（`1` 项可选跳过：`core-harness` 13 · `backend` 87 · `vla-runtime` 13 · `frontend` 29）+ 前端生产构建 + `audit-oss`（`0` 违规） | 离线测试仅验证软件、CAS、双通道分拣抢占、碰撞硬锁、断连守卫与回位运动学逻辑，不替代真机标定 |
| **System-2 与 VLA 基准** | 微调 `alice-sys2-qwen3vl-4b-instruct:v1`（`Alice-Sys2-Bench v1.1` 4/5 门通过：`100%` S1、`0%` 正常误报、`0` 碰撞违规；RTX 5070 Ti 实测 `~1.24–1.48 Hz`）与三款 V2 VLA 权重均已公开发布并完成 SHA-256 校验 | 离线零泄露评测全部完成；正式 45 局三模型真机横向对照（`SmolVLA` vs `π₀.₅` vs `GR00T N1.7`）单列待测 |
| **SO-101 物理真机冒烟实测** | **已完成真机实测（`SmolVLA V2`）**：连续 `4/4` 抓闭环分拣（`27.1–28.3 Hz`、`early_stop_rest`）、`1/1` 未知异物拒抓，以及 `ZONE_BIN_1` 持物中断 6 阶段 `carry_to_mat_and_release`（`0.04 ms` 抢占、`8.553 s`、`1.836°` Rest 误差） | 请在伸手可及处保留物理断电开关；切勿悬空断连 `SOFollower`；触发 `COLLISION_HARD_LOCK` 必须人工解除；开启无人值守自动分拣前请查阅 [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) |

---

## 开源协议与致谢

- **源代码、微调 System-2 VLM 与原创架构图**：基于 **Apache License 2.0** 协议开源（[`LICENSE`](../../../LICENSE)）。
- **角色模型与第三方资产**：`alice-wasteland-v1.vrm` 基于 pixiv `VRM1_Constraint_Twist_Sample` 遵循 **VRM Public License 1.0**（`commercialUsage: corporation`、`allowModificationRedistribution`）。完整署名见 [`assets/licenses/ATTRIBUTION.md`](../../../assets/licenses/ATTRIBUTION.md) 与 [`assets/character/PROVENANCE.json`](../../../assets/character/PROVENANCE.json)。
