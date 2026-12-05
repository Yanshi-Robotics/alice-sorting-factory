# 系统架构与物理安全设计（`v2.0.0`）

[English](../../architecture.md) · [简体中文](architecture.md) · [← 返回首页](README.md) · [已知问题](KNOWN_ISSUES.md)

`Alice Sorting Factory v2.0.0` 将 Agent Harness 从旧版「同步串行 ReAct 接力」彻底升级为**真正的异步具身 System-2 / System-1 / System-0 架构**：引入常驻内存世界状态单一事实源（`WorldStateEngine`）、双速持续视觉观察（`5 Hz` CPU 哨兵 + `0.5–1.0 Hz` 在途 VLM 视觉监督）、带 `world_version` 乐观并发锁的 `6` 原子工具 ReAct 闭环，以及确定性 **System-0** 物理碰撞硬锁止与分区感知安全放物回位。

---

## 0. Hz 频率分工、同步/异步控制流与调用拓扑

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/00-hz-sync-async-topology.svg" alt="Alice Sorting Factory v2.0.0 — System 2 / 1 / 0 Hz 频率、同步/异步结构与调用流程总图" width="960">
</div>

- **System 2 持续感知与在途监督（`0.5–1.0 Hz` VLM + `5 Hz` CPU 哨兵，异步非阻塞）**：机械臂运动期间不再“失明”。`SentinelObserver`（`5 Hz` CPU，`<3 ms`）实时追踪台面变化与手部/异物触发；`VlmStationInspector.supervise_in_motion()`（`0.5–1.0 Hz`，严守仅看 `TOP + WRIST`）在 VLA 抓放中途持续校验 `gripper_loaded`、`gripped_sku`、`hand_present` 与 `anomaly_class`。
- **System 2 ReAct 决策大脑（事件驱动，异步监督者）**：`<2 ms` 读取 `WorldStateEngine` 单调递增 `world_version`，每次按序派发 `1` 个原子工具（共 `6` 个注册工具），将每次观测原图缩略图、推理与按模型分段的实时 Hz 全透明推送至对话流与 `RunRecorder`，并在异常发生时 `<35 ms` 抢占 System 1。
- **System 1 小脑（`30 Hz` 原生 LeRobot `0.6.1`，同步零限幅 Actor）**：单线程独占 `SOFollower` 串口，原生零限幅运行 **SmolVLA V2**、**π₀.₅ V2** 与 **GR00T N1.7 V2** 动作块，严禁插入软件角速度限幅或隐藏嵌套重试。
- **System 0 物理安全脊髓（`100–1000 Hz` 舵机片上 PID + `<1 ms` `SIGUSR1` + `<35 ms` 抢占）**：硬实时兜底持位急停、物理碰撞/卡阻硬锁止与分区感知安全释放。

---

## 4 条物理安全与架构铁律

1. **实时语音薄前端隔离红线（`INC-1130`）** — 端到端语音模型（`gpt-realtime`、`gemini-3.8-live`）永久限制于 `allowed_scope="voice_front"`（仅负责听讲、打断、`>= 5 s` 静默闲聊、`<1 ms` 急停、`set_avatar_expression` 与 `dispatch_station_task` / `cancel_station_task` / `get_station_status` 薄桥接），**绝不直接调用物理机械臂或 VLM 工具**；全部视觉理解、世界状态维护与多步 ReAct 归属后端 System 2。
2. **单主控线程独占 `SOFollower` 句柄（`0 ms` 掉力矩切换）** — 全局唯一线程 `so101-control-actor` 在 `IDLE ↔ VLA_RUN ↔ GO_REST ↔ ESTOP_HOLD` 状态间独占串口。切换抓取任务、暂停悬停或回 Rest 绝不调用 `robot.disconnect()`，保持 `Torque_Enable = 1` 连续持位，杜绝机械臂砸桌。
3. **持位急停（`<1 ms`）、碰撞硬锁止与分区感知安全放物** — 按下 `Esc`、点击 **🛑 急停** 或触发急停词经异步信号安全的 `SIGUSR1` 自管道立刻写入 `Goal_Position = Present_Position`。当检测到**物理碰撞或卡阻**（`shoulder_lift` / `elbow_flex` 跟踪滞后 `>= 12°` 且持续 `>= 400 ms`）时，System 0 立刻进入 **`COLLISION_HARD_LOCK`**：原地锁死全部关节，**严禁自动松爪与自动回位**，必须等待人工现场介入排查。对**非碰撞异常**（如抓错 SKU、人手撤离后恢复），System 0 融合三信号（`pre_hold_stall` + `WRIST VLM` + `inferred_loaded`）按工作空间分区执行安全释放：
   - `ZONE_MAT`（绿垫上方且无人手）：`open_and_lift`（张开至 `62°` 稳停 `>= 0.25 s`，保持张开抬升至 `z = +98 mm` 回 Rest）。
   - `ZONE_BIN_1..3` / `ZONE_TRANSIT`（持物悬停在货盒或过渡区且无碰撞锁）：`carry_to_mat_and_release`（保持闭爪先抬升至 `z = +98 mm`，安全平移至 `MAT_DROP_POSE` 绿垫释放点再张开 `62°` 并回 Rest）。**已在 SO-101 物理真机 `ZONE_BIN_1` 上方实测验证**：单线程抢占 `0.04 ms`、6 阶段总耗时 `8.553 s`、归位最大关节误差 `1.836°`（夹爪 `0.164°`）、`0` 跨线程违规。
   - `HAND_INTRUSION`（检测到人手进入工作区）：运动中立即 `pause_arm_hold` 原地悬停避让（绝不向人手上方松爪落物），机械臂停在 Rest 空闲摆料时保持温和提示 `🖐 放料中` 不死锁；支持通过 `system2.safety_level`（`relaxed` / `balanced` / `strict` / `paranoid`）实时切换灵敏度。
4. **独占 V4L2 相机租约与诚实视觉边界** — `vla-runtime` 独占 `TOP` + `WRIST` 相机句柄，通过 `/dev/shm` 原子中继已正立的 JPEG 帧（`already_oriented=True`，零 `EBUSY` 冲突）。System 2 VLM **严格只看 `TOP` + `WRIST`**，可选第三视角 `MAIN` 仅限人类观察与录屏。

---

## 1. 三层具身架构总览

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/01-three-layer-overview.svg" alt="Alice Sorting Factory v2.0.0 — 三层具身架构总览图" width="960">
</div>

- **交互入口层（3D 工厂模式 + 朴素模式）**：共享同一 FastAPI 网关、`station-01` 对话账本、左下角/侧栏实时 **`SystemLoopMiniHud`**（展示 S2/S1/S0 运行态、实测 Hz、`world_version`、`WorkspaceZone` 与碰撞/放物徽章）与真机租约；双向原地切换（**`🧰 朴素模式`** ↔ **`🏭 3D 工厂模式`**）不断连、不掉力矩。
- **System 2（`core-harness/` + `backend/`）**：集成 `WorldStateEngine`（SSOT）、`SentinelObserver`（`5 Hz` CPU）、`System2ModelRouter`（原生支持**本地 Ollama VLM**——含专属微调 `alice-sys2-qwen3vl-4b-instruct:v1` 与原版 `qwen3-vl:{2b,4b,8b}-instruct`——以及云端 API `deepseek-flash`、`openai`、`gemini` 与显式策略故障转移）、`SkillSupervisor`（非阻塞在途监督）与 `RunRecorder`（按会话留存 VLM 观测原图缩略图与分模型 Hz 统计）。
- **System 1（`vla-runtime/`）**：独立 `.venv` 运行原生 LeRobot `0.6.1` `30 Hz` 推理，覆盖 **SmolVLA V2**（默认）、**π₀.₅ V2** 与 **GR00T N1.7 V2**，支持 `IDLE` 零掉力矩热切、16 GB 显存安全同帧对比与滑动窗防抖 `PassiveRestWatcher`。
- **System 0（`vla-runtime/`）**：确定性 `3` 路点防刮板回 Rest（`z = +98 mm` 肩轴收敛栅栏）、`<35 ms` `pause_arm_hold`、分区感知 `release_and_retract`、`COLLISION_HARD_LOCK` 与 `<1 ms` `SIGUSR1` 持位急停。

---

## 2. 闭环 ReAct 状态机与 6 大单职责原子工具

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/02-react-state-machine.svg" alt="Alice Sorting Factory v2.0.0 — 闭环 ReAct 状态机与 6 大单职责工具调用图" width="960">
</div>

| 工具名 | 单一职责 | 安全与新鲜度守卫 |
|---|---|---|
| `get_world_state` | 读取 `WorldStateEngine` SSOT 快照（`<2 ms`）：`world_version`、`WorkspaceZone`、库存新鲜度、`hand_present`、`collision_lock`、`gripper_loaded` 与上次抓放增量 | 全程只读安全，用于乐观并发校验（CAS）与抓后闭环核验。 |
| `get_arm_pose_status` | 只读 6 关节角、`in_rest_envelope` 与 `max_rest_delta_deg`（`<2 ms`） | 连机状态下随时可读，确认机械臂未遮挡 `TOP` 俯视镜头。 |
| `inspect_sorting_station` | 显式 `TOP` + `WRIST` 双摄 VLM 盘点（绿垫 3 料、三仓计数、`unknown_objects`） | 推进 `world_version` 并将库存标为 `VLM-verified`；支持本地 Ollama 与云端 VLM。 |
| `execute_vla_pick_and_place` | 针对单个白名单 SKU 启动受监督的原生 `30 Hz` VLA 抓放（上限 `20.0 s`） | 强制校验 `expected_world_version` CAS、`precondition_stale_inventory`、`precondition_target_absent`、`precondition_arm_out_of_rest` 与 `collision_lock`；全程由 `5 Hz` CPU + `0.5–1.0 Hz` VLM 异步在途监督。 |
| `pause_arm_hold` | `<35 ms` 抢占运动并保持力矩原地悬停（`HOLD_PAUSED`） | 用于 `HAND_INTRUSION` 人手闯入或在途复核，不卸力、不误丢夹持物品。 |
| `return_arm_to_rest` | 分区感知安全释放（`none` \| `open_and_lift` \| `carry_to_mat_and_release`）+ `3` 路点防刮板回 Rest | **`collision_lock=true` 时硬拦截**（必须人工解除）；仅允许在 `ZONE_MAT` 且 `hand_present=false` 时原地开爪。 |

---

## 3. 完整工程编排与并发安全架构图

<div align="center">
  <img src="../../../assets/readme/diagrams/zh/03-engineering-orchestration.svg" alt="Alice Sorting Factory v2.0.0 — 完整工程编排与并发安全架构图" width="960">
</div>

在朴素模式的 **`🗺 Harness 架构`** 标签页中，以上四张图（`00`–`03`）均支持交互式点击——点选任意节点即可实时查看当前编译的 `System Prompt`、`WorldSnapshot`、工具 JSON Schema 与源码契约。

---

## 规范三物料分拣协议（`dual-snack-sorting-sort-v1`）

System 2 与零 LLM 直控接口统一按 [`hardware/profiles/so101-sort-en3.json`](../../../hardware/profiles/so101-sort-en3.json) 校验下发给 VLA 的白名单规范英文指令：

| SKU ID | 物料名称与实拍辨识特征 | 目标分拣仓 | 下发至 VLA 的规范英文指令 |
|---|---|---|---|
| `guoren` | 夏威夷果仁酥（短小焦糖棕色包装） | `left`（1 号左仓） | `Put the brown macadamia snack into the left box.` |
| `nangua` | 南瓜仁酥（细长白橙边包装、中央透明窗见绿/黑籽仁） | `middle`（2 号中仓） | `Put the pumpkin seed crisp into the middle box.` |
| `mahua` | 小麻花（方形半透明包装、上下淡奶油黄色锯齿封边） | `right`（3 号右仓） | `Put the yellow twist snack into the right box.` |

---

## 重新生成独立 SVG 架构图

修改 [`scripts/generate_readme_diagrams.py`](../../../scripts/generate_readme_diagrams.py) 后，运行以下命令重新生成全部 8 张中英双语独立 SVG（`00`–`03`）：

```bash
python3 scripts/generate_readme_diagrams.py
```
