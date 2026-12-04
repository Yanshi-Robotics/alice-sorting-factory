# 系统架构与物理安全设计（`v1.4.1`）

[English](../../architecture.md) · [简体中文](architecture.md) · [← 返回首页](README.md)

`Alice Sorting Factory` 将 **System 2**（3D 交互界面、解耦的语音/对话与 `TOP`+`WRIST` 视觉理解、单职责工具编排）与 **System 1 / System 0**（`vla-runtime/`，原生 LeRobot `0.6.1` 零限幅策略执行与确定性物理安全层）清晰隔离。

---

## 3 条物理最小不变量

直接运行裸 `lerobot-record` 只能执行单条固定英文指令，且进程退出即卸力掉臂；反过来在控制循环中堆砌软件角速度限幅、启发式抓空计数器或隐藏嵌套 VLM 回调，则会破坏原生 VLA 的夹紧力预载并诱发半空误停。

`Alice Sorting Factory` 坚持 **原生 LeRobot `0.6.1` 零限幅透传**，只严守 3 条不可妥协的物理最小不变量：

1. **单主控线程独占 `SOFollower` 句柄（`0 ms` 掉力矩切换）** — 全局唯一线程 `so101-control-actor` 在 `IDLE ↔ VLA_RUN ↔ GO_REST ↔ ESTOP_HOLD` 四态间独占串口总线。切换抓取任务或回 Rest 绝不调用 `robot.disconnect()`，保持 `Torque_Enable = 1` 连续持位，杜绝机械臂砸桌。
2. **持位急停（`<1 ms` 异步信号唤醒 / `<35 ms` 锁死）** — 按下 `Esc`、点击 **🛑 急停** 或触发急停词时，通过异步信号安全的 `SIGUSR1` 自管道立刻写入 `Goal_Position = Present_Position`，在空中锁死当前姿态而不卸力。仅在操作员显式点击 **⏏ 断开连接** 或 `Ctrl+C` 时广播 `Torque_Enable = 0` + `Lock = 0` 彻底卸力。
3. **独占 V4L2 相机租约与诚实视觉边界** — `vla-runtime` 独占 `TOP` + `WRIST` 相机句柄，通过 `/dev/shm` 原子中继已正立的 JPEG 帧（`already_oriented=True`，零 `EBUSY` 冲突、零二次 180° 翻转）。System 2 VLM **严格只看 `TOP` + `WRIST`**，可选第三视角 `MAIN` 相机仅限人类观察与录屏。

---

## 1. 三层具身架构总览

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/01-three-layer-overview.svg" alt="Alice Sorting Factory v1.4.1 — 三层具身架构总览图" width="960">
</div>

- **交互入口层（3D 工厂模式 + 朴素模式）**：共享同一 FastAPI 网关、`station-01` 对话账本与真机句柄租约。默认以 **3D 工厂模式（`3d-factory`）** 启动，也可通过 `naive` / `--mode naive` 以零 WebGL **朴素模式**启动；应用内点击 **`🧰 朴素模式`** ↔ **`🏭 3D 工厂模式`** 原地双向切换绝不断开 SO-101 或释放力矩，且双模式均完整支持三模型 VLA 切换与同帧对比。
- **System 2（`core-harness/` + `backend/`）**：后端 `vlm:`（`UnifiedConversationHub` + `StationAgentBridge`）是 `TOP + WRIST` 双摄视觉盘点与多步 ReAct 编排的**唯一大脑**；端到端语音前端（`gpt-realtime`、`gemini-3.8-live`）严格隔离于 `allowed_scope="voice_front"`（仅开放 `dispatch_station_task`、`cancel_station_task`、`get_station_status` 与静默表情 `set_avatar_expression`），永不直接接触物理或 VLM 工具。每次运行由 `RunRecorder` 自动完整留档结构化日志与 VLM 原图。
- **System 1（`vla-runtime/`）**：独立 `.venv` 隔离运行原生 LeRobot `0.6.1` 30 Hz 推理，完整支持第一季 V2 全部三款公开模型（**SmolVLA V2** 默认 `fp32_expert`、**π₀.₅ V2** `selective_bf16`、**GR00T N1.7 V2** `bf16_sdpa`），支持 `IDLE` 持位零掉力矩热切（`POST /api/vla/switch-policy`）、16 GB 显存安全按序对比（`vla_runtime.compare_bench`），以及可选被动回位早停 `PassiveRestWatcher`（`stop_on_rest: true`）。
- **System 0（`vla-runtime/`）**：确定性 3 路点防刮板回 Rest（含 `z = +98 mm` 肩轴收敛滞后栅栏，滞后 `> 6°` 安全悬停为 `shoulder_lag_hold`）与 `<1 ms` `SIGUSR1` 持位急停。

---

## 2. 闭环 ReAct 状态机与 4 大单职责原子工具

每个注册工具严格执行**单一职责**，并由显式状态守卫防止陈旧盘点误判与超时盲目重抓：

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/02-react-state-machine.svg" alt="Alice Sorting Factory v1.4.1 — 闭环 ReAct 状态机与 4 大单职责工具调用图" width="960">
</div>

| 工具名 | 单一职责 | 安全与新鲜度守卫 |
|---|---|---|
| `get_arm_pose_status` | 只读 6 关节角与 Rest 包络自检（`<2 ms`） | 连机状态下随时可读，帮助 System 2 判断机械臂是否可能遮挡 `TOP` 镜头。 |
| `inspect_sorting_station` | 显式 `TOP` + `WRIST` 双摄 VLM 盘点（绿垫 3 料、三仓计数、异物） | 机械臂运动期间自动拦截（`arm_in_motion`）；独立调用 `vlm:` 通道（默认 `TOP: high`、`384–1280 px`）。 |
| `execute_vla_pick_and_place` | 针对单个白名单 SKU 执行一次原生 30 Hz VLA 抓放（上限 `20.0 s`） | 执行前强制校验 `precondition_stale_inventory`、`precondition_target_absent` 与 `precondition_arm_out_of_rest` 不变量；每次完成或失败后自动将库存标为 `stale`。 |
| `return_arm_to_rest` | 抢占当前动作（`<35 ms`）并执行 3 路点防刮板安全归位 | 归位完成后解除超时未归位锁；服从急停互锁。 |

---

## 3. 完整 16 节点工程编排与并发安全架构图

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/03-engineering-orchestration.svg" alt="Alice Sorting Factory v1.4.1 — 完整 16 节点工程编排与并发安全架构图" width="960">
</div>

在朴素模式的 **`🗺 Harness 架构`** 标签页中，以上三张图均支持交互式点击——点选任意节点即可实时查看当前编译的 `System Prompt`、`WorldSnapshot`、工具 JSON Schema 与源码契约。

---

## 规范三物料分拣协议（`dual-snack-sorting-sort-v1`）

System 2 与零 LLM 直控接口统一按 [`hardware/profiles/so101-sort-en3.json`](../../../hardware/profiles/so101-sort-en3.json) 校验下发给 VLA 的白名单规范英文指令：

| SKU ID | 物料名称 | 目标分拣仓 | 下发至 VLA 的规范英文指令 |
|---|---|---|---|
| `guoren` | 夏威夷果仁酥（棕色包装） | `left`（1 号左仓） | `Put the brown macadamia snack into the left box.` |
| `nangua` | 南瓜仁酥（绿白包装） | `middle`（2 号中仓） | `Put the pumpkin seed crisp into the middle box.` |
| `mahua` | 小麻花（黄色包装） | `right`（3 号右仓） | `Put the yellow twist snack into the right box.` |

---

## 重新生成独立 SVG 架构图

修改 [`scripts/generate_readme_diagrams.py`](../../../scripts/generate_readme_diagrams.py) 后，运行以下命令重新生成全部 6 张中英双语独立 SVG：

```bash
python3 scripts/generate_readme_diagrams.py
```
