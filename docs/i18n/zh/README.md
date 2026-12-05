# Alice Sorting Factory

[![Release](https://img.shields.io/badge/Release-v2.0.0-2563eb?style=flat-square)](https://github.com/Yanshi-Robotics/alice-sorting-factory/releases/tag/v2.0.0) [![License](https://img.shields.io/badge/License-Apache--2.0-16a34a?style=flat-square)](../../../LICENSE) [![LeRobot](https://img.shields.io/badge/LeRobot-0.6.1-059669?style=flat-square)](architecture.md) [![UI](https://img.shields.io/badge/%E7%95%8C%E9%9D%A2-3D%20Factory%20%2B%20Naive%20Mode-7c3aed?style=flat-square)](configuration.md)

[English](../../../README.md) · 简体中文

**面向桌面 SO-101 真机机械臂的开源 3D 具身智能分拣应用与异步 System-2 / System-1 / System-0 安全脚手架。** `v2.0.0` 将 Agent Harness 从旧版「同步串行 ReAct 接力」升级为**真正的异步具身 System-2 架构**：常驻 `WorldStateEngine` 世界状态单一事实源、`5 Hz` 确定性 CPU 哨兵 + `0.5–1.0 Hz` 在途 `TOP+WRIST` VLM 视觉监督、带 `world_version` 乐观并发锁的 `6` 原子工具 ReAct、**物理碰撞硬锁止（`COLLISION_HARD_LOCK`）**、**分区感知安全放物回位**，以及融合开源微调本地 4B Ollama 小 VLM（[`yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1`](https://huggingface.co/yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1)）与云端 Fast API（`deepseek-flash`、`gpt-5.4-mini`、`gemini-3.8-flash`）的四档部署画像。

**适用范围与验证边界**：面向 Linux（`x86_64`）+ SO-101 从臂 + `TOP`/`WRIST` 双 USB 相机 + NVIDIA CUDA 显卡（单张 `16 GB` RTX 5070 Ti 可按序运行全部三款 V2 VLA 策略，且支持 `SmolVLA V2 ~2.5 GB` 与本地 4B `Q4_K_M ~4.2 GB` 同卡并行）。完整支持 **SmolVLA V2**（默认，离线全门禁通过）、**π₀.₅ V2 Full-FT** 与 **GR00T N1.7 V2** 的 `IDLE` 零掉力矩热切与同帧对比。下方 System-2 与 VLA 指标均为零泄露离线基准评测，真机闭环分拣处于 `[PENDING PHYSICAL ROLLOUT]` 待操作员现场验收阶段；服务启动绝不自动打开串口或上电接管力矩。

[快速开始](#快速开始) · [System-2 基准实测](#system-2-本地微调小-vlm-vs-云端-api-实测alice-sys2-bench-v11) · [系统架构](architecture.md) · [配置与硬件接入](configuration.md) · [物理安全与边界](#物理安全与当前边界)

<div align="center">
  <img src="../../../assets/readme/images/sorting-workshop-v140.jpg" alt="Alice Sorting Factory v2.0.0 3D 分拣车间界面：废土工装 Alice、左侧 TOP/WRIST/MAIN 三屏监控台、System-2/1/0 实时循环 HUD 与安全控制栏" width="960">
</div>

*3D 分拣车间待机预览（`?qaPreview=workshop`，零硬件动作）：展示废土工装 Alice VRM 1.0、左侧 `TOP`/`WRIST`/`MAIN` 三屏监控台、左下角极简 S2/S1/S0 实时循环 HUD 与直控安全按钮。*

---

## v2.0.0 重大架构升级

- **真正的异步具身 System 2（`WorldStateEngine` + `5 Hz` 哨兵 + `0.5–1.0 Hz` 在途 VLM 监督）**：彻底消除旧版“机械臂运动 20 秒期间大脑完全失明阻塞”的结构缺陷。`5 Hz` CPU `SentinelObserver`（`0` 显存）持续检测绿垫变动与手部/异物触发，`VlmStationInspector.supervise_in_motion()` 在抓取途中以 `0.5–1.0 Hz`（微调模型 Colab A100 实测 `0.78 Hz`）持续监控 `TOP + WRIST` 并可在 `<35 ms` 内抢占介入。
- **6 个单职责原子 ReAct 工具 + `world_version` 乐观锁（CAS）**：收口为 `get_world_state`、`get_arm_pose_status`、`inspect_sorting_station`、`execute_vla_pick_and_place`（强制 CAS 校验）、`pause_arm_hold`（`<35 ms` 持位悬停）与 `return_arm_to_rest`（分区安全放物回位）。
- **物理碰撞硬锁止与分区感知安全放物（System 0）**：当 `shoulder_lift` / `elbow_flex` 跟踪滞后 `>= 12°` 且持续 `>= 400 ms` 时强制进入 **`COLLISION_HARD_LOCK`**（原地锁死全部关节、严禁自动松爪与自动回位，须人工现场介入）。非碰撞异常融合三信号（`pre_hold_stall` + `WRIST` VLM + 轨迹推断）按 `WorkspaceZone` 安全释放：绿垫无人手执行 `open_and_lift`，料仓/过渡区持物执行 `carry_to_mat_and_release`（闭爪抬高带回绿垫再放），检测到人手闯入立即 `pause_arm_hold` 悬停避让。
- **开源微调本地 4B Ollama 小 VLM × 云端 Fast API 四档路由**：公开发布 Apache-2.0 协议的 [`yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1`](https://huggingface.co/yanshi-robotics/alice-sys2-qwen3vl-4b-instruct-v1)（`Q4_K_M` + `F16 mmproj`），同时内置四档部署画像（`local_first_hybrid` / `local_offline` / `cloud_api_edge` / `remote_lan_vlm`），无高配显卡或边缘部署永远保留云端 API 方案。
- **全透明 ReAct 对话流、分模型 Hz 复盘与极简循环 HUD**：聊天框直接内联展示每次 VLM 观测原图缩略图、判断理由与耗时；同一会话内切换不同 VLM 时 `RunRecorder` 自动按模型分段统计实测 Hz；3D 车间左下角与朴素模式顶栏均配备高度精炼的 `SystemLoopMiniHud`。
- **严守薄语音前端隔离红线（`INC-1130`）**：`gpt-realtime` / `gemini-3.8-live` 永久限定于 `allowed_scope="voice_front"`（听/说/打断/`<1 ms` 急停/`set_avatar_expression`/3 个薄桥接工具），绝不直接调用物理或 VLM 工具。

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

在严格零泄露隔离集上完成离线实测（与 24 条留出 `sort_dev` 及 `2026-12-04` 真机实录 `0 / 2,592` 精确 MD5 碰撞；共 `88` 条用例覆盖 `S1` 盘点 `n=36`、`S2` 在途监督 `n=30`、`S3` 6 工具 ReAct 与碰撞锁拒解锁 `n=12`、`S4` 开放世界防遗忘 `n=10`、`S5` 视觉延迟/Hz）。真机连续闭环分拣保持 `[PENDING PHYSICAL ROLLOUT]`。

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

| 维度 | 当前状态（`v2.0.0`） | 边界与操作员须知 |
|---|---|---|
| **离线自动化验证** | 四层 `109/109` 纯 CPU 单测 + 前端生产构建 + `audit-oss`（`0` 违规）全部通过 | 离线测试仅验证软件、CAS、碰撞硬锁与回位运动学逻辑，不替代真机标定与实测验收 |
| **System-2 VLM 与 VLA 权重** | 微调 `alice-sys2-qwen3vl-4b-instruct:v1`（`Alice-Sys2-Bench v1.1` 4/5 门通过：`100%` S1、`0%` 正常误报、`0` 碰撞违规、`0.78 Hz`）与三款 V2 VLA 权重均已公开发布并完成 SHA-256 校验 | 均已完成零泄露离线基准评测，真机连续闭环分拣保持 `[PENDING PHYSICAL ROLLOUT]` 待人工现场低速验收 |
| **真机硬件运行** | Linux `x86_64` + SO-101 从臂 + V4L2 相机 | 真机运行时请在伸手可及处保留物理断电开关；切勿悬空断连 `SOFollower`；触发 `COLLISION_HARD_LOCK` 必须人工排查解除 |

---

## 开源协议与致谢

- **源代码、微调 System-2 VLM 与原创架构图**：基于 **Apache License 2.0** 协议开源（[`LICENSE`](../../../LICENSE)）。
- **角色模型与第三方资产**：`alice-wasteland-v1.vrm` 基于 pixiv `VRM1_Constraint_Twist_Sample` 遵循 **VRM Public License 1.0**（`commercialUsage: corporation`、`allowModificationRedistribution`）。完整署名见 [`assets/licenses/ATTRIBUTION.md`](../../../assets/licenses/ATTRIBUTION.md) 与 [`assets/character/PROVENANCE.json`](../../../assets/character/PROVENANCE.json)。
