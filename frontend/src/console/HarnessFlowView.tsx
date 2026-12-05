import { useCallback, useEffect, useState } from 'react'

export interface HarnessInspectPayload {
  ok: boolean
  fingerprint: string
  target: string
  language: string
  system_prompt: string
  system_prompt_chars: number
  tools: Array<{
    name: string
    description: string
    parameters: Record<string, unknown>
    mutating: boolean
    requires_estop_clear: boolean
    silent: boolean
  }>
  world_snapshot: {
    robot_backend: string
    worker_state: string
    task_protocol: string
    estop_latched: boolean
    arm_in_rest_envelope?: boolean
    max_rest_delta_deg?: number
    arm_layer?: string
    active_queue_count: number
    inventory: Record<string, unknown>
  }
  canonical_tasks: Array<{
    sku_id: string
    name_zh: string
    bin: string
    bin_label_zh: string
    canonical_instruction: string
  }>
  safety_contracts: {
    version?: string
    architecture?: string
    actor_model?: string
    vla_passthrough?: string
    react_engine?: {
      max_rounds: number
      single_purpose_tools: number
    }
    rest_pose_deg: number[]
    retract_waypoints?: string[]
    max_step_deg_per_tick: number
    control_hz: number
    max_duration_s?: number
    stop_on_rest?: boolean
    estop_mode: string
    hot_switch?: string
  }
  active_api: {
    provider: string
    model: string
    api_mode: string
    endpoint: string
    reasoning_effort: string
    cot_source: string
  }
  vlm_api: {
    backend: string
    model: string
    camera_views?: string[]
    excluded_views?: string[]
  }
  camera_visibility?: {
    ai_visible: string[]
    human_only: string[]
    note: string
  }
  runtime_rates?: {
    voice_frontend?: { audio_sample_rate_hz: number; vision_hz: number; mode: string }
    system2_sentinel?: { configured_hz: number; measured_hz: number; joint_telemetry_hz: number; mode: string }
    system2_vlm?: {
      configured_hz_range: number[]
      measured_instant_hz: number
      last_latency_ms: number | null
      inspection_count: number
      mode: string
    }
    system2_react?: {
      max_rounds: number
      parallel_tool_calls: boolean
      active_sessions: number
      last_round_latency_ms: number | null
      mode: string
    }
    system1_vla?: { configured_hz: number; chunk_replan_hz: number; last_avg_hz: number; mode: string }
    system0_safety?: { estop_signal_ms: number; preempt_budget_ms: number; retract_hz: number; mode: string }
    observability?: { camera_shm_hz: number; camera_ws_hz: number; recorder_video_hz: number }
  }
  key_security_policy: {
    shared_with_phase2: boolean
    storage: string
    plaintext_never_returned: boolean
    trace_auto_redaction: boolean
  }
}

type LayerKind = 'entry' | 's2' | 'prompt' | 'llm' | 'tool' | 's1' | 's0' | 'infra'

interface FlowNodeSpec {
  id: string
  badge: string
  title: string
  layer: LayerKind
  layerLabel: string
  file: string
  summary: string
  inputs: string[]
  mechanics: string[]
  outputs: string[]
}

const FLOW_NODE_SPECS: FlowNodeSpec[] = [
  {
    id: 'api_entry',
    badge: '1',
    title: '3D 工厂模式 / 朴素模式对话 & 零 LLM 直控入口',
    layer: 'entry',
    layerLabel: '外部接入层 · 双模前端与 16/16 安检门禁',
    file: 'frontend/src/stage/CyberFactoryApp.tsx + frontend/src/console/EngineeringConsole.tsx',
    summary: '统一单端口 (:8178) 提供 3D 工厂模式（3d-factory，默认，实时语音 + 三屏监控台 + 废土 Alice + 三模型切换/对比）与零 WebGL 朴素模式（naive）双视图，支持 0 ms 不断力矩原地双向切换，且网页刷新/关闭时即刻安全归位并释放全部串口与三路相机。',
    inputs: [
      'GATE-01 16/16 安检门禁：实时语音/文字方案 + 麦克风授权 + TOP/WRIST/MAIN 三摄 + SO-101 6 舵机 + AI 链路',
      '零 LLM 直控 REST：POST /api/vla/sort · POST /api/vla/return-to-rest · POST /api/vla/cancel · POST /api/vlm/inspect',
      '实时语音 (WebRTC / Gemini Live / 本地 CPU) 与自然语言对话：POST /api/chat/stream · 特权急停：POST /api/estop (<1 ms)',
    ],
    mechanics: [
      '确定性操作不绕道大模型：点击 ↩ 回 Rest、⏸ 暂停持位或单品直抓直接走右侧快车道，并在 <35 ms 内热切换底层 Actor。',
      '三摄画面走单一二进制 WebSocket (/ws/cameras)；刷新或关闭页面触发 pagehide beacon + 安全归位断连，杜绝相机/串口占用残留。',
    ],
    outputs: ['急停 / 直控 REST → 右侧零 LLM 快车道 (<35 ms)', '自然语言 / 语音指令 → System 2 极简 ReAct 闭环'],
  },
  {
    id: 'intent_gate',
    badge: '2',
    title: '急停旁路 & 忙碌会话抢占分流',
    layer: 'entry',
    layerLabel: '外部接入层 · 极简路由边界',
    file: 'backend/app/core/conversation_hub.py + core-harness/factory_harness/sku_registry.py',
    summary: '彻底删除 170 行离线正则路由器与冗余意图正则：纯急停指令 <1 ms 零锁直达 SIGUSR1，忙碌会话先抢占取消再进入标准 Tool-Calling。',
    inputs: ['用户输入文本', '会话忙碌态与 E-Stop 锁存态'],
    mechanics: [
      'is_estop_intent / is_reset_estop_intent 绕开会话锁与 LLM，直接触发 SIGUSR1 持位急停。',
      '忙碌抢占前置（Preempt Before Entry）：上一轮仍在跑 VLA 或 LLM 流时，新消息先置位 cancel_event 并下发 cancel_task 原地持位（<35 ms），绝不卡死排队。',
      '未配置 API Key 时诚实返回 unavailable 并指引使用左侧直控按钮，绝不假装运动。',
    ],
    outputs: ['急停 / 直控 → 右侧零 LLM 总线', '常规对话 → System 2 标准 Tool-Calling 循环'],
  },
  {
    id: 'safety_fastpath',
    badge: '2A',
    title: '零 LLM 直控 & SIGUSR1 特权快车道 (<35 ms)',
    layer: 's0',
    layerLabel: '外部接入层 · 确定性硬件快车道',
    file: 'backend/app/api/vla.py + backend/app/robotics/supervisor.py + vla-runtime/vla_runtime/worker.py',
    summary: '点击 🛑急停 / Esc 直发 OS SIGUSR1 锁死原地；点击 ↩回Rest / ⏸暂停 / 直抓单品先取消活跃对话再直达单线程硬件 Actor（0 ms 掉力矩）。',
    inputs: ['🛑 急停 / Esc / "急停"', '↩ 回 Rest / ⏸ 暂停持位 / 🥜🎃🥨 直抓单品'],
    mechanics: [
      '急停：通过异步信号安全 os.pipe 唤醒 so101-control-actor 立即写 Goal_Position = Present_Position（绝不空中卸力）。',
      '热切换：VlaSupervisorManager 引入 _active_op_id 世代守卫，新任务抢占旧任务时，旧任务迟到回报绝不污染新任务 worker_state。',
    ],
    outputs: ['急停 → ESTOP_HOLD 原地锁死', '直控按钮 → IDLE / VLA_RUN / GO_REST 即时切换'],
  },
  {
    id: 'world_snapshot',
    badge: '3A',
    title: 'WorldSnapshot 实时真机采样',
    layer: 's2',
    layerLabel: 'System 2 · 每轮重采样实况快照',
    file: 'backend/app/core/harness_runtime.py + backend/app/robotics/supervisor.py',
    summary: '在 ReAct 每一轮 S1_REASON 开始前实时读取 6 关节角、arm_in_rest_envelope、真机进程态与双摄库存状态。',
    inputs: ['supervisor.get_arm_pose_status() 实测 6 关节与 Rest 包络偏差', 'supervisor.inventory 最新双摄盘点快照'],
    mechanics: [
      '纯血真机后端固定为 lerobot-rollout，未扫描前库存严格标记 stale（零模拟假数据）。',
      '实时计算 arm_in_rest_envelope（LIFT≤-95°, ELBOW≥85°, W_FLEX≥65°），偏离时在 Prompt 显式提示拍照前先回 Rest。',
    ],
    outputs: ['每轮动态刷新注入 3C System Prompt'],
  },
  {
    id: 'tools_schema',
    badge: '3B',
    title: '双域隔离工具契约（语音薄前端 3 桥接 + VLM ReAct 4 物理工具）',
    layer: 's2',
    layerLabel: 'System 2 · Profile 驱动工具与内核权限防火墙',
    file: 'core-harness/factory_harness/prompt_compiler.py + backend/app/domains/factory/domain.py',
    summary: '语音薄前端仅可见 3 个桥接工具（dispatch_station_task / cancel_station_task / get_station_status + 静默表情），严禁直触机械臂或视觉；4 大物理/视觉工具仅供统一 VLM System-2 ReAct 调用，参数与枚举全部从 Station Profile 动态编译。',
    inputs: ['build_voice_frontend_tool_definitions()', 'build_react_tool_definitions(profile)', 'hardware/profiles/*.json 单源工位 Profile'],
    mechanics: [
      '语音薄前端工具（scope="voice_front"）：dispatch_station_task / cancel_station_task / get_station_status，非阻塞转交后台 VLM ReAct。',
      'VLM System-2 工具（scope="react"）：T1 get_arm_pose_status / T2 inspect_sorting_station / T3 execute_vla_pick_and_place / T4 return_arm_to_rest。',
      'ToolExecutor 内核防火墙：若 voice_front 越权请求物理或 VLM 工具，直接拒绝返回 tool_scope_forbidden 并记入 RunRecorder。',
    ],
    outputs: ['语音薄前端 → StationAgentBridge → 统一 VLM ReAct 闭环'],
  },
  {
    id: 'system_prompt',
    badge: '3C',
    title: 'Profile 驱动双 Prompt 编译器（纯一般原则 · 零硬编码脚本）',
    layer: 'prompt',
    layerLabel: 'System 2 · Core-Harness Prompt 编译器',
    file: 'core-harness/factory_harness/prompt_compiler.py',
    summary: '彻底拆分两份严格隔离的 System Prompt：语音前端只管听/说/闲聊与桥接派发；VLM ReAct 仅含通用物理具身与证据原则，物料与料盒清单全部动态加载自 Profile。',
    inputs: ['3A WorldSnapshot（每轮实时刷新）', 'StationProfileSpec 动态物料/料盒契约', '语言双锁'],
    mechanics: [
      '严禁语音模型空口宣称看到物品或虚报动作进度；主动闲聊严格限制在无对话/无任务且完全静默 ≥5s 后触发。',
      'VLM ReAct 通用原则：先证据后行动、抓前须新鲜有效库存且数量>0、未回 Rest 遮挡镜头先归位、每步基于真实观测闭环收敛。',
    ],
    outputs: ['CompiledPromptBundle（instructions + scoped tools + SHA-256 指纹）'],
  },
  {
    id: 'llm_round1',
    badge: 'S1',
    title: 'ReAct S1 · REASON（唯一 System-2 VLM 多轮编排中枢）',
    layer: 'llm',
    layerLabel: 'ReAct 核心态 · 统一 VLM System-2 Agent (settings.vlm)',
    file: 'backend/app/core/conversation_hub.py + backend/app/core/station_agent_bridge.py',
    summary: '无论语音前端（dispatch_station_task）还是文字控制台，所有具身操作统一进入由 settings.vlm 驱动的标准 ReAct 多轮循环（上限 12 轮），结合每轮真实 role="tool" 观测自主决策与收敛。',
    inputs: ['每轮刷新的 Profile-driven System Prompt', '历史对话 + 累计 assistant(tool_calls) 与 role=tool 真实观测'],
    mechanics: [
      '唯一大脑：统一解析 settings.vlm（OpenAI / Gemini / DeepSeek / Ollama），确保语音与文字共享同等视觉理解与多步推理智力。',
      '非阻塞协同：语音前端派发后立即友好确认并保持双工对话；后台 VLM ReAct 完成后经 /ws/state 推送 station_agent_completed 由 Alice 忠实播报。',
    ],
    outputs: ['有 tool_call → 进入 S2 ToolExecutor', '无 tool_call → 经 station_agent_completed 收敛播报'],
  },
  {
    id: 'tool_executor',
    badge: 'S2',
    title: 'ReAct S2 · ToolExecutor 作用域防火墙与全量 RunRecorder',
    layer: 'tool',
    layerLabel: 'ReAct 派发态 · 安全闸门 & 每次运行全量录档',
    file: 'backend/app/core/tool_executor.py + backend/app/core/run_recorder.py',
    summary: '执行 Scope 防火墙、Pydantic 强校验、E-Stop 互锁、通用前提条件守卫（离位/过期库存/目标为0拒绝）与精确 call_id 去重，并实时写入关联 ID 的 RunRecorder 时间线。',
    inputs: ['VLM ReAct (scope="react") 或语音桥接 (scope="voice_front") 发出的 function_call'],
    mechanics: [
      '内核作用域防火墙：voice_front 仅允许调用桥接与静默表情工具，任何直接调用物理/视觉工具的尝试一律硬拦截。',
      '通用前提守卫：execute_vla_pick_and_place 自动校验 arm_in_rest_envelope、inventory 新鲜度及目标数量 > 0（纯状态检查，零任务特化硬编码）。',
      '全量 RunRecorder：每次运行自动落盘 timeline.jsonl、VLM 实发原图、ReAct 思考、SO-101 轨迹、语音转写/音频与可开关的三摄 MP4。',
    ],
    outputs: ['分发至对应作用域工具并同步写入 temp/runs/ 全量复盘档案'],
  },
  {
    id: 'vlm_planner',
    badge: 'T2',
    title: '注册工具 T2 · inspect_sorting_station（双摄 VLM + 原图留档）',
    layer: 's2',
    layerLabel: 'ReAct S3 工具 · 双机器人视角感知',
    file: 'backend/app/providers/vision/vlm_inspector.py + domains/factory/domain.py',
    summary: '仅抓取 TOP 俯视 + WRIST 腕部两路机器人实拍帧（严格排除人类观察用的 MAIN），按当前 Station Profile 动态生成 JSON Schema 盘点，并将实发 JPEG 原图逐帧存档至 vlm/frames/。',
    inputs: ['TOP (/dev/shm 原子帧或 V4L2) + WRIST (/dev/shm 原子帧, already_oriented=True 防双重翻转)'],
    mechanics: [
      '由统一 VLM System-2 显式调用或直控按钮触发；空垫时诚实返回全 0，严禁脑补或沿用过期记忆。',
      '自动附带 inspection_id、实发原图路径与 arm_in_rest_envelope 遮挡提示，方便在「运行录档复盘」逐帧核验。',
    ],
    outputs: ['结构化库存 JSON + inspection_id 回传 S4_OBSERVE 与 RunRecorder'],
  },
  {
    id: 'llm_round2',
    badge: 'S4',
    title: 'ReAct S4 · OBSERVE 真实观测回流与统一复盘',
    layer: 'llm',
    layerLabel: 'ReAct 观测态 & 终态收敛',
    file: 'backend/app/core/conversation_hub.py + backend/app/core/run_recorder.py',
    summary: '将 T1–T4 返回的真实关节角、耗时、stop_reason 与双摄库存原样封装为 role="tool" 送回 S1_REASON，并全量归档至 temp/runs/ 供视频/语音/VLM/ReAct 同步复盘。',
    inputs: ['T1–T4 返回的真实结构化字典（自动剥离前端内部表情元组）'],
    mechanics: [
      '清晰收敛路径：无 tool_call 正常结束、回 Rest 结束、达 12 轮上限收尾、新指令/暂停热抢占或 SIGUSR1 急停硬中断。',
      '每轮步骤耗时、工具明细、完整 CoT 与实发帧统一以 turn_id/task_id/inspection_id/pick_id 关联入库。',
    ],
    outputs: ['继续下一轮 S1_REASON，或输出最终核验结论经由 Alice 口语汇报'],
  },
  {
    id: 'vla_system1',
    badge: 'T3',
    title: 'System 1 · 三模型 VLA 原生 30Hz 零限幅透传 Actor',
    layer: 's1',
    layerLabel: 'System 1 · 注册工具 T3 与直控抓放执行器',
    file: 'vla-runtime/vla_runtime/so101_driver.py + vla-runtime/vla_runtime/worker.py',
    summary: '完全对齐 LeRobot 0.6.1 原生 SOFollower.send_action（max_relative_target=None），彻底删除 anti_whip 软件限幅，完整保留夹爪 PD 夹紧预载力。',
    inputs: ['白名单规范英文指令（Put the ... snack into the ... box.）', 'max_duration_s=20.0（覆盖实测 72 轨最大值 14.07s）'],
    mechanics: [
      '全进程唯一 so101-control-actor 线程独占 SOFollower 串口与 TOP/WRIST 双摄（cross_thread_violations == 0，0 ms 掉力矩）。',
      '移除全部软件 Goal-Present 限幅：依赖 SOFollower.configure() 写入的 STS3215 硬件夹爪保护寄存器（Max_Torque_Limit=500 / Protection_Current=250 / Overload_Torque=25），复现 nangua-155223 43.14° 夹爪脉冲零裁切。',
      '支持 4 态双向 <35 ms 热切换（IDLE ↔ VLA_RUN ↔ GO_REST ↔ ESTOP_HOLD），新 SKU 可直接无缝抢占旧任务。',
    ],
    outputs: ['task_result（duration_s, avg_hz, stop_reason, in_rest_envelope, final_joints_deg）'],
  },
  {
    id: 'early_stop_guard',
    badge: '8A',
    title: 'PassiveRestWatcher 可选被动回位早停 (stop_on_rest)',
    layer: 's1',
    layerLabel: 'System 1 · 零半空误杀收尾器',
    file: 'vla-runtime/vla_runtime/rest_pose.py + worker.py',
    summary: '彻底删除抓空次数计数器与 4s 非 Rest 停滞误杀！仅在机械臂离位 ≥20° 后自然回到 Rest 并静止 0.6s 时收尾，支持一键关闭退化为纯固定时长。',
    inputs: ['30Hz 实测 6 关节角', 'config.yaml: max_duration_s=20.0 · stop_on_rest=true/false'],
    mechanics: [
      '绝不在半空中断：无论夹爪开合多少次或在桌面上微调停顿多久，均持续原生运行。',
      '自然完成：离位摆幅 ≥20°、运行 ≥4.5s 后回到 Rest 包络且角速度 ≤2.5°/s 持续 ≥0.6s → early_stop_rest。',
      '一键裸跑：在 config.yaml 将 stop_on_rest 设为 false 即完全按 max_duration_s 原生固定时长运行。',
    ],
    outputs: ['正常回位早停 (early_stop_rest) 或满 20s 持位结束 (timeout)'],
  },
  {
    id: 'system0_retract',
    badge: 'T4',
    title: 'System 0 · 3 路点防刮板 + 肩轴收敛栅栏回 Rest',
    layer: 's0',
    layerLabel: 'System 0 · return_arm_to_rest & 直控回位执行器',
    file: 'vla-runtime/vla_runtime/system0_retract.py',
    summary: '删除生产侧 518 行 4×4 URDF 矩阵正运动学引擎，重写为清晰 3 路点比例插值 + 10 行闭环肩轴收敛栅栏，全程 z ≥ 98 mm 零刮板、0 ms 掉力矩。',
    inputs: ['直控「↩ 回 Rest」或 System 2 T4 工具 IPC', '当前实测关节角 q0'],
    mechanics: [
      '路点 0（可选轻放）：仅前伸且夹爪闭合 <25° 时原地张爪 38° → 收爪 1°（折叠靠底座时跳过，绝不顶板张爪）。',
      '路点 1（锁 pan 抬高收腕）：前伸抬至 lift=-35°, elbow=25°, wrist_flex=25°（z=207mm 越盒）；后半程原地收腕折叠（z≥98mm）。',
      '路点 2→3（闭环肩轴栅栏 + 软落腕）：在 wrist_flex=25° 悬停等待实测 shoulder_lift 到位（滞后 >6° 立即安全悬停返回 shoulder_lag_hold），确认收敛后再将 wrist_flex 轻柔降至 74.1° 落座 Rest。',
    ],
    outputs: ['reached_rest=True / shoulder_lag_hold · 每 tick <35 ms 响应急停/新任务/暂停抢占'],
  },
  {
    id: 'estop_hold',
    badge: '8C',
    title: 'SIGUSR1 无锁自管道持位急停 (<1 ms) & 断连卸力',
    layer: 's0',
    layerLabel: 'System 0 · 硬件级急停互锁',
    file: 'vla-runtime/vla_runtime/worker.py + so101_driver.py',
    summary: '异步信号安全自管道唤醒，任意时刻 <1 ms 打断 VLA 或回位并在单主控线程锁死当前关节角；显式断开连接时广播 Torque_Enable=0 / Lock=0 彻底卸力。',
    inputs: ['🛑 急停按钮 / Esc 键 / SIGUSR1 信号', '⏏ 断开连接 / SIGTERM / Ctrl+C'],
    mechanics: [
      '信号处理器零互斥锁重入，写 1 字节至非阻塞 os.pipe 瞬间唤醒控制循环执行 hold_current_position()。',
      '急停冻结右侧对话并锁死原地，提供「恢复」或「断开连接（卸力返门禁）」二选一。',
      '断开或全部网页标签关闭超宽限期后，先停子进程广播卸力再释放 V4L2 相机，杜绝串口/摄像头残留占用。',
    ],
    outputs: ['ESTOP_HOLD（原地持位不掉臂）或 DISCONNECTED（彻底卸力 + 释放串口/双摄）'],
  },
  {
    id: 'trace_ledger',
    badge: '10',
    title: 'DebugTraceLedger 脱敏追踪账本',
    layer: 'infra',
    layerLabel: '外部可观测性层',
    file: 'backend/app/core/debug_tracer.py',
    summary: '完整记录每次对话轮数、工具耗时、急停快车道、VLA IPC 切换与模型 CoT，自动脱敏密钥与私有路径；测试侧自动隔离 rollout_logs。',
    inputs: ['ConversationHub / ToolExecutor / VlmInventoryService / VlaSupervisorManager'],
    mechanics: [
      '200 条内存环缓 + JSONL 本地持久化重启自动回载最近 50 条。',
      '自动清洗 sk- / Bearer / 敏感键名与 /home/<user> 主机路径。',
    ],
    outputs: ['Tab 3「交互与追踪」全量时间轴与 JSON 导出'],
  },
  {
    id: 'api_key_vault',
    badge: '11',
    title: '共享风险隔离 API Key 管理系统',
    layer: 'infra',
    layerLabel: '外部安全基建（Phase 1 / 2 共用）',
    file: 'backend/app/infra/secrets.py + frontend/src/components/ApiKeyManagerModal.tsx',
    summary: '只读内存加载密钥并缓存各 provider 最优代理链路，接口永不回传明文，与 config/config.yaml 彻底解耦。',
    inputs: ['进程环境变量 / gitignored .api.key/*.key (0600) / 只读 ALICE_KEY_DIR'],
    mechanics: [
      '仅在外发 HTTP 请求瞬间读取内存凭据；GET /api/keys 只返回就绪布尔态。',
      '自动记忆 OpenAI SOCKS5 代理与 DeepSeek 直连路径，消除连接超时。',
    ],
    outputs: ['向启动门禁探针与 System 2 LLM / VLM 提供零泄漏认证'],
  },
]

const FLOW_NODE_EN_OVERRIDES: Record<
  string,
  Pick<FlowNodeSpec, 'title' | 'layerLabel' | 'summary' | 'inputs' | 'mechanics' | 'outputs'>
> = {
  api_entry: {
    title: 'Console & Zero-LLM Direct Hardware Shell (S0_ENTRY)',
    layerLabel: 'External Entry · Dual-Path Shell & Startup Gate',
    summary:
      'Dual-path control surface offering a Zero-LLM direct bar (Pick Macadamia/Pumpkin/Twist, Return-to-Rest, Pause Hold, Dual-Cam Scan, E-Stop) alongside natural-language chat and a Startup Gate VLM switcher synced to config.yaml.',
    inputs: [
      'Startup Gate: POST /api/config/check + PUT /api/settings + POST /api/vla/connect',
      'Zero-LLM Direct REST: /api/vla/sort · /api/vla/return-to-rest · /api/vla/cancel · /api/vlm/inspect',
      'Natural-language chat: POST /api/chat/stream (preempts busy turn) · Privileged E-Stop: POST /api/estop (<1 ms)',
    ],
    mechanics: [
      'Deterministic controls never wait for an LLM: Return-to-Rest, Pause Hold, and Direct SKU buttons hot-switch the hardware actor in <35 ms.',
      'All 3 cameras stream over one multiplexed binary WebSocket (/ws/cameras) and release every V4L2 handle immediately on disconnect (zero EBUSY leaks).',
    ],
    outputs: ['E-Stop / Direct REST → Zero-LLM Fast Bus (<35 ms)', 'Natural language → Minimalist ReAct S1_REASON'],
  },
  intent_gate: {
    title: 'E-Stop Bypass & Busy-Session Preemption',
    layerLabel: 'External Entry · Minimal Routing Boundary',
    summary:
      'Deleted the 170-line offline regex router and redundant intent parsers: pure E-Stop bypasses all locks straight to SIGUSR1 (<1 ms); busy turns preempt before entering standard Tool-Calling.',
    inputs: ['User chat message', 'Active turn state & E-Stop latch status'],
    mechanics: [
      'is_estop_intent / is_reset_estop_intent bypass session locks and LLM calls directly into SIGUSR1 hold-position lock.',
      'Preempt Before Entry: if a previous VLA rollout or LLM stream is active, sets cancel_event and issues cancel_task to hold pose in <35 ms.',
      'When no API key is configured, honestly returns unavailable and guides the operator to the Zero-LLM direct buttons.',
    ],
    outputs: ['E-Stop / Direct → Zero-LLM Fast Bus', 'Normal chat → System 2 standard Tool-Calling loop'],
  },
  safety_fastpath: {
    title: 'Zero-LLM Direct & SIGUSR1 Privileged Fast Bus (<35 ms)',
    layerLabel: 'External Entry · Deterministic Hardware Fast Bus',
    summary:
      'Clicking E-Stop or pressing Esc sends OS SIGUSR1 to freeze joints in place; Return-to-Rest, Pause Hold, and Direct SKU buttons cancel active turns and preempt the single-thread actor with 0 ms torque drop.',
    inputs: ['E-Stop button / Esc key / "stop"', 'Return-to-Rest / Pause Hold / Direct SKU pick buttons'],
    mechanics: [
      'E-Stop wakes so101-control-actor via an async-signal-safe os.pipe and writes Goal_Position = Present_Position (never drops torque mid-air).',
      'VlaSupervisorManager uses an _active_op_id generation guard so stale responses from preempted tasks never corrupt active worker_state.',
    ],
    outputs: ['E-Stop → ESTOP_HOLD locked in place', 'Direct buttons → instant IDLE / VLA_RUN / GO_REST switch'],
  },
  world_snapshot: {
    title: 'WorldSnapshot Live Hardware Sampler',
    layerLabel: 'System 2 · Per-Round Live Telemetry Snapshot',
    summary:
      'Samples real 6-DOF joint angles, arm_in_rest_envelope, worker_state, and dual-cam inventory before every S1_REASON round.',
    inputs: ['supervisor.get_arm_pose_status() live 6-DOF joints & Rest delta', 'supervisor.inventory latest dual-cam counts'],
    mechanics: [
      'Hardware backend is locked to lerobot-rollout; unscanned inventory stays honestly marked stale (zero fake simulation counts).',
      'Computes arm_in_rest_envelope live (LIFT <= -95°, ELBOW >= 85°, W_FLEX >= 65°) so System 2 knows if the arm may occlude TOP.',
    ],
    outputs: ['Injected fresh into 3C System Prompt every round'],
  },
  tools_schema: {
    title: '4 Single-Purpose Atomic Tool Contracts',
    layerLabel: 'System 2 · Single-Responsibility Tool Registry',
    summary:
      'Removed hidden checkpoint_vlm callbacks inside VLA calls; every tool performs one atomic responsibility and returns verbatim physical or vision observations.',
    inputs: ['build_localized_tool_definitions()', 'so101-sort-en3.json single-source SKU enum (guoren / nangua / mahua)'],
    mechanics: [
      'T1 get_arm_pose_status(): <2 ms read-only 6-DOF joint & Rest-envelope check.',
      'T2 inspect_sorting_station(reason?): TOP + WRIST dual-cam VLM inventory (MAIN strictly excluded).',
      'T3 execute_vla_pick_and_place(sku_id, max_duration_s=20.0): runs one native 30Hz zero-clip LeRobot VLA rollout and returns duration, Hz, stop_reason, and final joints.',
      'T4 return_arm_to_rest(reason?): preempts current motion and parks safely via 3-waypoint anti-scrape retract + shoulder barrier.',
    ],
    outputs: ['Registered in S1_REASON for open-ended multi-round Tool-Calling'],
  },
  system_prompt: {
    title: 'Minimal Compiled System Prompt (Core Artifact)',
    layerLabel: 'System 2 · Core-Harness Prompt Compiler',
    summary:
      'Stripped bureaucratic state rules down to a high-signal core covering Alice persona, 3-bin mapping, TOP+WRIST visibility boundary, real-tool honesty, and live station snapshot.',
    inputs: ['3A WorldSnapshot (refreshed every round)', '3B 4 single-purpose tool schemas', 'Synced EN / ZH language lock'],
    mechanics: [
      'Never fakes hardware actions: must invoke real tools and report strictly from tool return payloads.',
      'Calls inspect_sorting_station explicitly when verification is needed, and calls return_arm_to_rest first if arm_in_rest_envelope=False may occlude TOP.',
      'Zero 10s slicing, zero X1-X7 exit codes, zero hidden checkpoint_vlm coupling.',
    ],
    outputs: ['CompiledPromptBundle (full instructions + tools + SHA-256 fingerprint)'],
  },
  llm_round1: {
    title: 'ReAct S1 · REASON (Standard Multi-Round Tool-Calling Hub)',
    layerLabel: 'ReAct Core · System 2 VLM / LLM Agent',
    summary:
      'Textbook standard Tool-Calling loop (<=8 rounds): reasons over verbatim role="tool" physical/vision observations and converges naturally with zero forced retry caps.',
    inputs: ['Refreshed minimal System Prompt', 'Conversation history + cumulative assistant(tool_calls) and role=tool observations'],
    mechanics: [
      'Supports OpenAI /v1/responses, DeepSeek Chat Completions, Gemini, and local Ollama with live switching in Startup Gate & Cockpit.',
      'Deleted MAX_PICKS_PER_SKU_TURN=2 lockouts, X1-X7 bureaucracy, and forged posture_guardrail user injections.',
      'Stops emitting tool_calls once verified and streams a concise operator summary.',
    ],
    outputs: ['tool_calls emitted → S2 ToolExecutor', 'No tool_calls → clean natural convergence'],
  },
  tool_executor: {
    title: 'ReAct S2 · ToolExecutor Non-Blocking Safety Gate',
    layerLabel: 'ReAct Dispatch · Single Safety Execution Gate',
    summary:
      'Enforces Pydantic strict schema validation, E-Stop interlock, and exact call_id deduplication/coalescing; removed the 3-second semantic dedup window so consecutive picks of the same SKU are never swallowed.',
    inputs: ['function_call emitted by S1_REASON (T1 / T2 / T3 / T4)'],
    mechanics: [
      'Pydantic extra="forbid" validation; blocks T3/T4 motion unconditionally while estop_latched=True.',
      'Leaf-only lock guards nanosecond in-memory state so slow VLM/VLA calls never block read-only or safety operations.',
      'Exact call_id dedup preserves idempotency while allowing repeated picks with distinct call_ids.',
    ],
    outputs: ['Dispatches verified calls to S3 single-purpose tool handlers'],
  },
  vlm_planner: {
    title: 'Tool T2 · inspect_sorting_station (Dual-Cam VLM)',
    layerLabel: 'ReAct S3 Tool · Dual Robot-View Perception',
    summary:
      'Captures strictly TOP + WRIST robot views (human-only MAIN is never sent to AI) to count 3 SKUs on the green mat, 3 bins, and any foreign objects.',
    inputs: ['TOP (/dev/shm atomic frame or V4L2) + WRIST (/dev/shm atomic frame, already_oriented=True)'],
    mechanics: [
      'Triggered explicitly by System 2 Tool-Calling or the Direct Scan button — never nested invisibly inside VLA execution.',
      'Includes arm_in_rest_envelope and occlusion metadata so System 2 knows if it should park to Rest before re-scanning.',
    ],
    outputs: ['Structured inventory JSON fed back into S4_OBSERVE or cockpit strip'],
  },
  llm_round2: {
    title: 'ReAct S4 · OBSERVE Verbatim Loopback',
    layerLabel: 'ReAct Observation & Clean Exit Convergence',
    summary:
      'Appends verbatim T1-T4 observations (real joint angles, duration, stop_reason, VLM counts) as role="tool" back into S1_REASON with zero hidden mutation.',
    inputs: ['Real structured tool return dicts (UI mood tuple stripped cleanly)'],
    mechanics: [
      'Clean exits: natural completion (no tool_call), Rest parked, 20s/8-round cap, <35 ms hot-preemption, or SIGUSR1 E-Stop.',
      'Streams step latencies, tool cards, and full CoT to the chat UI and DebugTraceLedger.',
    ],
    outputs: ['Loops to next S1_REASON round or streams final operator summary'],
  },
  vla_system1: {
    title: 'System 1 · Native 30Hz Zero-Clip 3-Model VLA Actor',
    layerLabel: 'System 1 · Tool T3 & Direct Pick Executor',
    summary:
      'Matches native LeRobot 0.6.1 SOFollower.send_action (max_relative_target=None): deleted anti_whip software clipping so the gripper retains full STS3215 PD pinch preload.',
    inputs: ['Whitelisted canonical English prompt ("Put the ... snack into the ... box.")', 'max_duration_s=20.0 (covers 72-demo max 14.07s)'],
    mechanics: [
      'Single so101-control-actor thread exclusively owns SOFollower serial & TOP/WRIST cameras (0 cross-thread violations, 0 ms torque drop).',
      'Relies on native STS3215 gripper protection registers written by SOFollower.configure() (Max_Torque_Limit=500, Protection_Current=250, Overload_Torque=25) instead of software clipping.',
      '4-state bidirectional <35 ms hot-switching (IDLE ↔ VLA_RUN ↔ GO_REST ↔ ESTOP_HOLD).',
    ],
    outputs: ['task_result (duration_s, avg_hz, stop_reason, in_rest_envelope, final_joints_deg)'],
  },
  early_stop_guard: {
    title: 'PassiveRestWatcher Optional Auto-Finish (stop_on_rest)',
    layerLabel: 'System 1 · Zero Mid-Air False-Abort Watcher',
    summary:
      'Deleted the grasp-attempt counter and 4s non-Rest stall abort. Optionally finishes cleanly only after excursion >=20° and 0.6s stillness inside the Rest envelope.',
    inputs: ['30Hz measured 6-DOF joints', 'config.yaml: max_duration_s=20.0 · stop_on_rest=true/false'],
    mechanics: [
      'Never interrupts mid-air regardless of gripper micro-adjustments or pauses over the mat.',
      'Natural finish: excursion >=20°, elapsed >=4.5s, inside Rest envelope with joint speed <=2.5°/s for >=0.6s → early_stop_rest.',
      'Set stop_on_rest: false in config.yaml for pure fixed-duration native LeRobot rollout.',
    ],
    outputs: ['early_stop_rest on clean return or timeout at max_duration_s'],
  },
  system0_retract: {
    title: 'System 0 · 3-Waypoint Anti-Scrape + Shoulder-Settle Barrier',
    layerLabel: 'System 0 · return_arm_to_rest & Direct Retract',
    summary:
      'Replaced the 518-line URDF 4x4 FK engine with 3 geometrically verified waypoints + a 10-line closed-loop shoulder convergence barrier keeping z >= +98 mm with 0 ms torque drop.',
    inputs: ['Direct Return-to-Rest button or System 2 T4 IPC', 'Live measured 6-DOF pose q0'],
    mechanics: [
      'Waypoint 0 (opt. release): if extended with closed gripper (<25°), gently opens to 38° then closes to 1° (skipped when already folded near base).',
      'Waypoint 1 (pan-locked lift & tuck): lifts clear of bins (z=207 mm) when extended, or tucks wrist safely (z>=98 mm) when folded.',
      'Waypoint 2→3 (shoulder barrier + soft wrist park): holds wrist_flex=25° until measured shoulder_lift converges within 6° (else hovers safely as shoulder_lag_hold), then lowers wrist gently to Rest.',
    ],
    outputs: ['reached_rest=True / shoulder_lag_hold · <35 ms preemption every tick'],
  },
  estop_hold: {
    title: 'SIGUSR1 Lock-Free Hold-Position E-Stop (<1 ms) & Torque Release',
    layerLabel: 'System 0 · Hardware-Level Safety Interlock',
    summary:
      'Async-signal-safe os.pipe wakeup locks live Goal_Position = Present_Position in <1 ms without dropping torque mid-air; explicit Disconnect broadcasts Torque_Enable=0 and releases all V4L2 handles.',
    inputs: ['E-Stop button / Esc key / SIGUSR1 signal', 'Disconnect / SIGTERM / Ctrl+C'],
    mechanics: [
      'Signal handler acquires zero mutexes and writes 1 byte to a non-blocking os.pipe to wake the actor thread immediately.',
      'Freezes chat and offers explicit Resume (keep torque) or Disconnect (broadcast Torque_Enable=0 and return to Startup Gate).',
      'Closing all browser tabs triggers grace auto-park + torque release + V4L2 teardown.',
    ],
    outputs: ['ESTOP_HOLD (locked mid-air) or DISCONNECTED (torque off + devices freed)'],
  },
  trace_ledger: {
    title: 'DebugTraceLedger Redacted Audit Trail',
    layerLabel: 'External Observability Layer',
    summary:
      'Captures every turn, tool payload, E-Stop fastpath, VLA IPC event, and model CoT with automatic secret and host-path redaction; tests isolate logs from production JSONL.',
    inputs: ['ConversationHub / ToolExecutor / VlmInventoryService / VlaSupervisorManager'],
    mechanics: [
      '200-entry ring buffer + JSONL persistence reloading the latest 50 entries across restarts.',
      'Automatically redacts sk- keys, Bearer tokens, secret fields, and /home/<user> host paths.',
    ],
    outputs: ['Tab 3 "Traces" live timeline & sanitized JSON export'],
  },
  api_key_vault: {
    title: 'Shared Risk-Isolated API Key Vault',
    layerLabel: 'External Security Infrastructure (Phase 1 / 2 Shared)',
    summary:
      'Loads credentials into memory only from env vars or gitignored .api.key/*.key (0600), caches working proxy routes per provider, and never returns plaintext keys over HTTP.',
    inputs: ['Process env vars / gitignored .api.key/*.key (0600) / read-only ALICE_KEY_DIR'],
    mechanics: [
      'Credentials are read only at outbound request time; GET /api/keys returns readiness booleans only.',
      'Caches working proxy vs direct paths per provider to eliminate connection timeouts.',
    ],
    outputs: ['Zero-leak authentication for Startup Gate probes & System 2 LLM / VLM'],
  },
}

interface HarnessFlowViewProps {
  activeLayer: string
  isStreaming: boolean
  refreshKey?: string
  uiLang?: 'zh' | 'en'
}

export function HarnessFlowView({ activeLayer, isStreaming, refreshKey, uiLang = 'zh' }: HarnessFlowViewProps) {
  const isEn = uiLang === 'en'
  const [inspect, setInspect] = useState<HarnessInspectPayload | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [loadError, setLoadError] = useState<string>('')
  const [modalNodeId, setModalNodeId] = useState<string | null>(null)
  const [showDetailedGraph, setShowDetailedGraph] = useState<boolean>(true)
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({})
  const [modalExpandedTools, setModalExpandedTools] = useState<Record<string, boolean>>({})
  const [copiedPrompt, setCopiedPrompt] = useState<boolean>(false)

  const refresh = useCallback(async () => {
    setLoading(true)
    setLoadError('')
    try {
      const r = await fetch('/api/harness/inspect')
      if (!r.ok) {
        setLoadError(`加载 /api/harness/inspect 失败（HTTP ${r.status}）`)
      } else {
        setInspect((await r.json()) as HarnessInspectPayload)
      }
    } catch (err) {
      setLoadError(`无法连接后端：${String(err)}`)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh, refreshKey])

  useEffect(() => {
    if (!modalNodeId) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        setModalNodeId(null)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [modalNodeId])

  const modalNodeRaw = modalNodeId ? FLOW_NODE_SPECS.find((n) => n.id === modalNodeId) ?? null : null
  const modalNode: FlowNodeSpec | null = modalNodeRaw
    ? isEn && FLOW_NODE_EN_OVERRIDES[modalNodeRaw.id]
      ? { ...modalNodeRaw, ...FLOW_NODE_EN_OVERRIDES[modalNodeRaw.id] }
      : modalNodeRaw
    : null
  const modalNodeIdx = modalNode ? FLOW_NODE_SPECS.findIndex((n) => n.id === modalNode.id) : -1

  const isNodeLive = (id: string): boolean => {
    if (activeLayer === 'estop_lock' && (id === 'safety_fastpath' || id === 'estop_hold')) return true
    if (activeLayer === 'system0_retract' && id === 'system0_retract') return true
    if (activeLayer === 'system1_vla' && (id === 'vla_system1' || id === 'early_stop_guard')) return true
    if (isStreaming && (id === 'llm_round1' || id === 'llm_round2' || id === 'system_prompt')) return true
    return false
  }

  const copyPrompt = async () => {
    if (!inspect?.system_prompt) return
    try {
      await navigator.clipboard.writeText(inspect.system_prompt)
      setCopiedPrompt(true)
      setTimeout(() => setCopiedPrompt(false), 1500)
    } catch {
      /* ignore */
    }
  }

  const activeModelShort = inspect ? `${inspect.active_api.provider} · ${inspect.active_api.model}` : 'openai · gpt-6.2-sol'
  const activeVlmShort = inspect ? inspect.vlm_api.model : 'gpt-6.2-sol'
  const promptCharsLine = inspect
    ? isEn
      ? `${inspect.system_prompt_chars} chars · SHA ${inspect.fingerprint}`
      : `${inspect.system_prompt_chars} 字符 · 指纹 ${inspect.fingerprint}`
    : isEn
      ? 'Compiling live snapshot…'
      : '实时编译加载中…'
  const maxDurS = inspect?.safety_contracts.max_duration_s ?? 20
  const stopOnRestOn = inspect?.safety_contracts.stop_on_rest ?? true
  const maxRounds = inspect?.safety_contracts.react_engine?.max_rounds ?? 12
  const rtRates = inspect?.runtime_rates
  const s2VlmLastMs = rtRates?.system2_vlm?.last_latency_ms
  const s2VlmInstantHz = rtRates?.system2_vlm?.measured_instant_hz ?? 0
  const s2SentinelHz = rtRates?.system2_sentinel?.measured_hz || rtRates?.system2_sentinel?.configured_hz || 5.0
  const s2JointHz = rtRates?.system2_sentinel?.joint_telemetry_hz ?? 0
  const s1VlaLastHz = rtRates?.system1_vla?.last_avg_hz ?? 0
  const s1VlaCfgHz = rtRates?.system1_vla?.configured_hz ?? 30
  const s1ChunkHz = rtRates?.system1_vla?.chunk_replan_hz ?? 1.0
  const s2LiveRateTag = s2VlmLastMs
    ? `${s2VlmInstantHz.toFixed(2)} Hz · ${Math.round(s2VlmLastMs)}ms`
    : isEn
      ? '0.5–1.0 Hz adaptive'
      : '0.5–1.0 Hz 自适应'
  const snapLine1 = inspect
    ? `${inspect.world_snapshot.robot_backend} · ${inspect.world_snapshot.worker_state}`
    : isEn
      ? 'lerobot-rollout · live worker'
      : 'lerobot-rollout · 真机状态'
  const snapLine2 = inspect
    ? isEn
      ? `Rest:${inspect.world_snapshot.arm_in_rest_envelope !== false ? 'OK' : 'OUT'} · E-Stop:${inspect.world_snapshot.estop_latched ? 'LOCK' : 'OK'}`
      : `Rest:${inspect.world_snapshot.arm_in_rest_envelope !== false ? '在位' : '偏离'} · 急停:${inspect.world_snapshot.estop_latched ? 'LOCK' : 'OK'}`
    : isEn
      ? '6-DOF + Rest env + inventory'
      : '6 关节 + Rest 包络 + 双摄库存'

  const clickableProps = (targetNodeId: string, ariaLabel: string, live = false) => ({
    role: 'button' as const,
    tabIndex: 0,
    'data-node-id': targetNodeId,
    'aria-label': `${ariaLabel} — ${isEn ? 'Inspect details' : '点击查看详情'}`,
    className: `hd-clickable ${live ? 'live' : ''}`,
    onClick: (e: React.MouseEvent) => {
      e.stopPropagation()
      setModalNodeId(targetNodeId)
    },
    onKeyDown: (e: React.KeyboardEvent) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault()
        e.stopPropagation()
        setModalNodeId(targetNodeId)
      }
    },
  })

  return (
    <div className="eng-subpage eng-flow-page">
      <div className="eng-flow-container">
        <header className="eng-flow-hero">
          <div className="eng-flow-eyebrow">ALICE SORTING FACTORY v2.0.2 · 3D FACTORY MODE + NAIVE MODE + EMBODIED SYSTEM-2 REACT</div>
          <h2>
            {isEn
              ? 'Real-Time Hz & Sync/Async Topology, 3-Layer Embodied Architecture & ReAct Harness Map'
              : '零食分拣工厂 v2.0 · 实时 Hz / 同步异步结构总图、三层具身架构与真 ReAct 工程编排'}
          </h2>
          <p className="eng-flow-hero-desc">
            {isEn ? (
              <>
                Aligned with Season 1 EP17 / EP25 / EP26 course diagrams and running live on v2.0.2:{' '}
                <strong>⓪ Real-Time Hz, Call-Flow &amp; Sync/Async Topology</strong> →{' '}
                <strong>① Three-Layer Embodied Stack</strong> →{' '}
                <strong>② Genuine ReAct Tool Loop</strong> →{' '}
                <strong>③ Complete ①→⑥ Harness Orchestration Map</strong>. Click any card to inspect live prompts, schemas, and safety contracts.
              </>
            ) : (
              <>
                与课程 EP17 / EP25 / EP26 架构图谱保持同源并实时接入 v2.0.2 真机指标：<strong>⓪ 实时频率（Hz）· 调用流程 · 同步/异步边界总图</strong> →{' '}
                <strong>① 三层具身架构总览</strong> →{' '}
                <strong>② 真具身 ReAct 工具闭环与 3 个具象零食分拣调用</strong> →{' '}
                <strong>③ 完整 ①→⑥ Harness 工程编排总图</strong>。点击任意模块均可弹窗查看实时 Prompt、工具 Schema 与源码契约。
              </>
            )}
          </p>
          <div className="eng-flow-hero-pills">
            {inspect && (
              <span className="eng-pill neutral">
                {isEn ? `Prompt SHA: ${inspect.fingerprint}` : `Prompt 指纹: ${inspect.fingerprint}`}
              </span>
            )}
            {inspect && (
              <span className="eng-pill ok">
                {isEn ? 'System 2 Brain & VLM' : 'System 2 大脑 & VLM'}: {inspect.active_api.provider.toUpperCase()} · {inspect.active_api.model}
              </span>
            )}
            <span className="eng-pill ok">
              {isEn
                ? `VLA Passthrough: Zero-Clip · Cap ${maxDurS}s · Stop-on-Rest ${stopOnRestOn ? 'ON' : 'OFF'}`
                : `VLA 透传: 原生零限幅 · 上限 ${maxDurS}s · 回位早停 ${stopOnRestOn ? 'ON' : 'OFF'}`}
            </span>
            <span className="eng-pill neutral">
              {isEn ? 'Active Layer' : '当前活动层'}: {activeLayer}
              {isStreaming ? ' · REACT RUNNING' : ''}
            </span>
            <button type="button" className="eng-btn primary" disabled={loading} onClick={() => void refresh()}>
              {loading ? (isEn ? 'Refreshing…' : '刷新中…') : isEn ? 'Refresh Live Snapshot' : '刷新实时编译快照'}
            </button>
          </div>
        </header>

        {loadError && <div className="eng-modal-feedback err">{loadError}</div>}

        {/* ── DIAGRAM 0: Real-Time Hz, Call-Flow & Sync vs Async Structural Topology (Topmost) ── */}
        <section id="hz-sync-async-graph" className="eng-card eng-flow-graph-card">
          <div className="eng-card-hd">
            <span>
              {isEn
                ? '⓪ System 2 / 1 / 0 Real-Time Frequency (Hz), Call-Flow & Sync vs Async Boundary'
                : '⓪ System 2 / 1 / 0 实时频率（Hz）· 调用流程 · 同步/异步边界结构总图'}
            </span>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center', fontSize: 12 }}>
              <span className="eng-pill neutral">
                {isEn ? '━━ Sync Blocking' : '━━ 实线：同步阻塞'}
              </span>
              <span className="eng-pill ok">
                {isEn ? '╌╌ Async Event' : '╌╌ 虚线：异步事件'}
              </span>
              <span className="eng-pill warn">
                {isEn ? '══ Hard RT (<1ms/<35ms)' : '══ 红双线：硬实时 <1ms/<35ms'}
              </span>
            </div>
          </div>

          <div className="eng-flow-svg-wrap">
            <svg
              viewBox="0 0 1040 356"
              className="eng-flow-svg hd-svg"
              role="img"
              aria-label={
                isEn
                  ? 'System 2 1 0 Real-Time Hz Call Flow and Sync vs Async Topology'
                  : 'System 2 / 1 / 0 实时频率 Hz、调用流程与同步异步边界结构总图'
              }
            >
              <defs>
                <marker id="hzArrSync" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
                  <path d="M 0 1.2 L 9 5 L 0 8.8 z" style={{ fill: 'var(--hd-amber-stroke)' }} />
                </marker>
                <marker id="hzArrAsync" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
                  <path d="M 0 1.2 L 9 5 L 0 8.8 z" style={{ fill: 'var(--hd-teal-stroke)' }} />
                </marker>
                <marker id="hzArrRt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
                  <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#dc2626" />
                </marker>
              </defs>

              <rect x="2" y="2" width="1036" height="352" rx="14" style={{ fill: 'var(--hd-canvas-bg)', stroke: 'var(--hd-canvas-stroke)' }} strokeWidth="1.6" />

              {/* 4 Swimlanes */}
              <rect x="14" y="14" width="1012" height="66" rx="10" style={{ fill: 'var(--hd-indigo-bg)', stroke: 'var(--hd-indigo-stroke)' }} strokeWidth="1.3" />
              <text x="26" y="42" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-indigo-title)' }}>
                {isEn ? 'Thin Front' : '薄语音前厅'}
              </text>
              <text x="26" y="61" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>16/24 kHz · 0 Hz</text>

              <rect x="14" y="90" width="1012" height="106" rx="10" style={{ fill: 'var(--hd-teal-bg)', stroke: 'var(--hd-teal-stroke)' }} strokeWidth="1.5" />
              <text x="26" y="132" fontSize="13" fontWeight="800" style={{ fill: 'var(--hd-teal-title)' }}>System 2</text>
              <text x="26" y="151" fontSize="11.5" fontWeight="700" style={{ fill: 'var(--hd-text-body)' }}>
                {isEn ? 'True ReAct' : '真具身 ReAct'}
              </text>
              <text x="26" y="168" fontSize="11" style={{ fill: 'var(--hd-text-body)' }}>0.5–1.0 Hz + 5 Hz</text>

              <rect x="14" y="206" width="1012" height="64" rx="10" style={{ fill: 'var(--hd-green-bg)', stroke: 'var(--hd-green-stroke)' }} strokeWidth="1.4" />
              <text x="26" y="233" fontSize="13" fontWeight="800" style={{ fill: 'var(--hd-green-title)' }}>System 1</text>
              <text x="26" y="252" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>{s1VlaCfgHz} Hz VLA</text>

              <rect x="14" y="280" width="1012" height="64" rx="10" style={{ fill: 'var(--hd-amber-soft)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.5" />
              <text x="26" y="307" fontSize="13" fontWeight="800" style={{ fill: 'var(--hd-amber-title)' }}>System 0</text>
              <text x="26" y="326" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>&lt;1ms / &lt;35ms</text>

              {/* Hard RT E-Stop Bypass Corridor (Left red double-rail) */}
              <path d="M 192 47 L 154 47 L 154 312 L 188 312" fill="none" stroke="#dc2626" strokeWidth="4.4" strokeLinejoin="round" />
              <path d="M 192 47 L 154 47 L 154 312 L 188 312" fill="none" stroke="#ffffff" strokeWidth="1.6" strokeLinejoin="round" />
              <path d="M 192 47 L 154 47 L 154 312 L 188 312" fill="none" stroke="none" markerEnd="url(#hzArrRt)" />
              <rect x="129" y="182" width="50" height="20" rx="5" fill="#fef2f2" stroke="#dc2626" strokeWidth="1.3" />
              <text x="154" y="196" textAnchor="middle" fontSize="11.5" fontWeight="800" fill="#dc2626">&lt;1ms</text>

              {/* Lane 0 Nodes */}
              <g {...clickableProps('api_entry', isEn ? 'Thin Voice Front-End (INC-1130)' : '语音薄前厅 (INC-1130)', false)}>
                <rect x="192" y="22" width="246" height="50" rx="8" fill="#ffffff" style={{ stroke: 'var(--hd-indigo-stroke)' }} strokeWidth="1.4" />
                <text x="204" y="42" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'Voice Thin-Frontend (INC-1130)' : '语音薄前厅（严守 INC-1130）'}
                </text>
                <text x="204" y="61" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? '16/24 kHz Audio · 0 Hz Vision · 3 Bridge Tools' : '16/24 kHz 音频 · 0 Hz 视觉 · 禁物理工具'}
                </text>
              </g>

              <g {...clickableProps('llm_client', isEn ? 'Hybrid Local/Cloud Router' : '本地/云端混合路由器', false)}>
                <rect x="488" y="22" width="256" height="50" rx="8" fill="#ffffff" style={{ stroke: 'var(--hd-indigo-stroke)' }} strokeWidth="1.4" />
                <text x="500" y="42" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'System2ProviderRouter + VramGov' : '混合路由器 + VRAM 仲裁器'}
                </text>
                <text x="500" y="61" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {activeModelShort} · parallel=False
                </text>
              </g>

              <g {...clickableProps('run_recorder', isEn ? 'Observability & RunRecorder' : '双模 UI & Session 录档', false)}>
                <rect x="792" y="22" width="222" height="50" rx="8" fill="#ffffff" style={{ stroke: 'var(--hd-slate-stroke)' }} strokeWidth="1.4" />
                <text x="804" y="42" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? '3D / Naive UI & RunRecorder' : '3D / 朴素双模 & 飞参录档'}
                </text>
                <text x="804" y="61" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  WS {rtRates?.observability?.camera_ws_hz ?? 12}Hz · Rec {rtRates?.observability?.recorder_video_hz ?? 10}Hz
                </text>
              </g>

              {/* Lane 1 Nodes (System 2) */}
              <g {...clickableProps('vlm_inspect', isEn ? 'Tier 2A/2B Continuous WorldState' : 'Tier 2A/2B 连续世界状态引擎', isNodeLive('vlm_inspect'))}>
                <rect x="192" y="99" width="246" height="88" rx="8" fill="#ffffff" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="1.6" />
                <text x="204" y="119" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-teal-title)' }}>
                  {isEn ? '2A/2B · WorldStateEngine (SSOT)' : '2A/2B · 连续感知与世界状态机'}
                </text>
                <text x="204" y="138" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn
                    ? `2A Sentinel: ${s2SentinelHz} Hz CPU (0 VRAM) · J:${s2JointHz} Hz`
                    : `2A 哨兵: ${s2SentinelHz} Hz CPU (0显存) · 关节 ${s2JointHz} Hz`}
                </text>
                <text x="204" y="157" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? `2B VLM: ${s2LiveRateTag}` : `2B VLM: ${s2LiveRateTag}（静止 0Hz）`}
                </text>
                <text x="204" y="176" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? 'Mat diff · Hand <200ms · Zone FK · vN' : '绿垫差分 · 手闯入<200ms · 分区 FK'}
                </text>
              </g>

              <g {...clickableProps('react_loop', isEn ? 'System 2C Embodied ReAct Brain' : 'System 2C 真具身 ReAct 大脑', isStreaming)}>
                <rect x="488" y="99" width="256" height="88" rx="8" fill="#ffffff" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="1.8" />
                <text x="500" y="119" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-teal-title)' }}>
                  {isEn ? `2C · Embodied ReAct (≤${maxRounds}R, 1-Hop)` : `2C · 真具身 ReAct 大脑（≤${maxRounds} 轮）`}
                </text>
                <text x="500" y="138" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? 'Genuine Tool-Calling · NEVER Glue Code' : '多轮自主规划与异常复盘 · 严禁胶水脚本'}
                </text>
                <text x="500" y="157" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn
                    ? `Last round: ${rtRates?.system2_react?.last_round_latency_ms ? `${Math.round(rtRates.system2_react.last_round_latency_ms)} ms` : 'idle'} · Fast → Slow`
                    : `上次思考: ${rtRates?.system2_react?.last_round_latency_ms ? `${Math.round(rtRates.system2_react.last_round_latency_ms)} ms` : '空闲'} · 快慢分层`}
                </text>
                <text x="500" y="176" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? 'world_version fencing · Event-Interruptible' : '版本护栏防陈旧误发 · 异步事件唤醒'}
                </text>
              </g>

              <g {...clickableProps('safety_fastpath', isEn ? 'SkillSupervisor (10 Hz Async)' : 'SkillSupervisor 运动监督器', isNodeLive('safety_fastpath'))}>
                <rect x="792" y="99" width="222" height="88" rx="8" fill="#ffffff" style={{ stroke: 'var(--hd-blue-stroke)' }} strokeWidth="1.6" />
                <text x="804" y="119" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'SkillSupervisor (10 Hz Async)' : 'SkillSupervisor（10 Hz 异步）'}
                </text>
                <text x="804" y="138" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? 'Collision → Hard Lock + Human Help' : '撞击卡阻 → 原地锁死求助人工'}
                </text>
                <text x="804" y="157" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? 'Non-Collision → 3-Signal Grip Check' : '非撞击异常 → <35ms 停 + 三信号判持物'}
                </text>
                <text x="804" y="176" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? 'Mat release / Carry-to-mat release' : '绿垫松爪 / 错仓带回绿垫再放物'}
                </text>
              </g>

              {/* Lane 2 Nodes (System 1) */}
              <g {...clickableProps('camera_hub', isEn ? 'CameraHub /dev/shm 15 Hz' : 'CameraHub /dev/shm 15 Hz', false)}>
                <rect x="192" y="213" width="246" height="50" rx="8" fill="#ffffff" style={{ stroke: 'var(--hd-green-stroke)' }} strokeWidth="1.4" />
                <text x="204" y="233" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                  CameraHub · /dev/shm
                </text>
                <text x="204" y="252" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? '15 Hz Lock-Free TOP+WRIST (MAIN Excluded)' : '15 Hz 零拷贝 TOP+WRIST（MAIN 隔离）'}
                </text>
              </g>

              <g {...clickableProps('vla_worker', isEn ? 'System 1 VLA Worker 30 Hz' : 'System 1 VLA 小脑 30 Hz', isNodeLive('vla_worker'))}>
                <rect x="488" y="213" width="256" height="50" rx="8" fill="#ffffff" style={{ stroke: 'var(--hd-green-stroke)' }} strokeWidth="1.6" />
                <text x="500" y="233" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-green-title)' }}>
                  {isEn ? `System 1 · VLA (${s1VlaCfgHz} Hz / ${s1ChunkHz} Hz Chunk)` : `System 1 · VLA（${s1VlaCfgHz} Hz / ${s1ChunkHz} Hz 块）`}
                </text>
                <text x="500" y="252" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn
                    ? `Measured: ${s1VlaLastHz > 0 ? `${s1VlaLastHz} Hz` : 'idle'} · Zero-Clip Passthrough`
                    : `上次实测: ${s1VlaLastHz > 0 ? `${s1VlaLastHz} Hz` : '待机'} · 原生零限幅透传`}
                </text>
              </g>

              <g {...clickableProps('supervisor_ipc', isEn ? 'Worker IPC & Pre-Hold Latch' : 'Worker IPC 管道与预持位锁存', false)}>
                <rect x="792" y="213" width="222" height="50" rx="8" fill="#ffffff" style={{ stroke: 'var(--hd-green-stroke)' }} strokeWidth="1.4" />
                <text x="804" y="233" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'Worker IPC + PreHold Latch' : 'Worker IPC + 夹爪滞后锁存'}
                </text>
                <text x="804" y="252" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? '10 Hz moving / 0.5 Hz idle Telemetry' : '10 Hz 运动 / 0.5 Hz 空闲遥测落盘'}
                </text>
              </g>

              {/* Lane 3 Nodes (System 0) */}
              <g {...clickableProps('system0_retract', isEn ? 'System 0 ISO 10218 Spine' : 'System 0 硬实时安全脊髓', isNodeLive('system0_retract'))}>
                <rect x="192" y="287" width="380" height="50" rx="8" fill="#ffffff" stroke="#dc2626" strokeWidth="1.6" />
                <text x="204" y="307" fontSize="12.5" fontWeight="800" fill="#b91c1c">
                  {isEn ? 'System 0 · ISO 10218 Safety Spine & Safe Release' : 'System 0 · ISO 10218 硬实时安全脊髓与分区放物'}
                </text>
                <text x="204" y="326" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? 'E-Stop/Collision Lock (never opens) · Zone Release 62° → 3-WP Rest' : '急停/撞击锁死不松爪 · 绿垫/回垫 62° 放物防复夹 → 3 路点回 Rest'}
                </text>
              </g>

              <g {...clickableProps('vla_worker', isEn ? 'SO-101 Physical Bus / 3D Twin' : 'SO-101 物理串口 / 3D 数字孪生', false)}>
                <rect x="614" y="287" width="400" height="50" rx="8" fill="#ffffff" style={{ stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.5" />
                <text x="626" y="307" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'SO-101 Single-Owner Serial Actor / 3D Factory Twin' : 'SO-101 单线程独占串口 Actor / 3D 工厂数字孪生'}
                </text>
                <text x="626" y="326" fontSize="11.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? '30 Hz Native LeRobot 0.6.1 · SmolVLA / Pi0.5 / GR00T N1.7' : '30 Hz 原生 LeRobot 0.6.1 · SmolVLA / π₀.₅ / GR00T N1.7 三模型'}
                </text>
              </g>

              {/* Edges: Async (dashed teal), Sync (solid amber), Hard-RT (double red) */}
              <path d="M 438 47 L 485 47" fill="none" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" strokeDasharray="5 3.5" markerEnd="url(#hzArrAsync)" />
              <text x="462" y="40" textAnchor="middle" fontSize="11" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>
                {isEn ? 'Async' : '异步'}
              </text>

              <path d="M 616 72 L 616 96" fill="none" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" strokeDasharray="5 3.5" markerEnd="url(#hzArrAsync)" />
              <path d="M 315 213 L 315 190" fill="none" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" strokeDasharray="5 3.5" markerEnd="url(#hzArrAsync)" />
              <text x="346" y="203" textAnchor="middle" fontSize="11" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>5/1 Hz</text>

              <path d="M 438 238 L 485 238" fill="none" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" strokeDasharray="5 3.5" markerEnd="url(#hzArrAsync)" />
              <text x="462" y="231" textAnchor="middle" fontSize="11" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>15Hz</text>

              <path d="M 438 143 L 485 143" fill="none" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" strokeDasharray="5 3.5" markerEnd="url(#hzArrAsync)" />
              <text x="462" y="135" textAnchor="middle" fontSize="11" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>vN+帧</text>

              <path d="M 744 130 L 789 130" fill="none" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" strokeDasharray="5 3.5" markerEnd="url(#hzArrAsync)" />
              <text x="767" y="123" textAnchor="middle" fontSize="11" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>
                {isEn ? 'Call' : '派发'}
              </text>

              <path d="M 792 156 L 747 156" fill="none" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" strokeDasharray="5 3.5" markerEnd="url(#hzArrAsync)" />
              <text x="768" y="171" textAnchor="middle" fontSize="11" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>
                {isEn ? 'Wake' : '唤醒'}
              </text>

              <path d="M 903 99 L 903 75" fill="none" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" strokeDasharray="5 3.5" markerEnd="url(#hzArrAsync)" />
              <text x="935" y="90" textAnchor="middle" fontSize="11" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>Event</text>

              <path d="M 878 187 L 878 210" fill="none" stroke="#dc2626" strokeWidth="4.2" />
              <path d="M 878 187 L 878 210" fill="none" stroke="#ffffff" strokeWidth="1.5" />
              <path d="M 878 187 L 878 210" fill="none" stroke="none" markerEnd="url(#hzArrRt)" />
              <text x="844" y="203" textAnchor="middle" fontSize="11" fontWeight="800" fill="#dc2626">&lt;35ms</text>

              <path d="M 924 213 L 924 190" fill="none" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" strokeDasharray="5 3.5" markerEnd="url(#hzArrAsync)" />
              <text x="952" y="203" textAnchor="middle" fontSize="11" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>10Hz</text>

              <path d="M 792 238 L 747 238" fill="none" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" strokeDasharray="5 3.5" markerEnd="url(#hzArrAsync)" />

              <path d="M 656 263 L 656 284" fill="none" style={{ stroke: 'var(--hd-amber-stroke)' }} strokeWidth="2.2" markerEnd="url(#hzArrSync)" />
              <text x="688" y="277" textAnchor="middle" fontSize="11" fontWeight="800" style={{ fill: 'var(--hd-amber-title)' }}>30Hz 同步</text>

              <path d="M 572 312 L 611 312" fill="none" stroke="#dc2626" strokeWidth="4.2" />
              <path d="M 572 312 L 611 312" fill="none" stroke="#ffffff" strokeWidth="1.5" />
              <path d="M 572 312 L 611 312" fill="none" stroke="none" markerEnd="url(#hzArrRt)" />
            </svg>
          </div>
        </section>

        {/* ── DIAGRAM 1: Course-Aligned EP17 Fig 1 + EP26 3-Package Overview ── */}
        <section className="eng-card eng-flow-graph-card">
          <div className="eng-card-hd">
            <span>
              {isEn
                ? '① Three-Layer Embodied Architecture (System 2 / System 1 / System 0 & Full-Stack Package Boundary)'
                : '① 零食分拣工厂 · System 2 / System 1 / System 0 三层架构与全栈工程边界'}
            </span>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <a href="#react-fsm-graph" className="eng-mini-btn" style={{ textDecoration: 'none' }}>
                {isEn ? '↓ Jump to ② ReAct & Tools' : '↓ 跳至图 ② ReAct 与工具调用'}
              </a>
              <button type="button" className="eng-mini-btn active" onClick={() => setModalNodeId('system_prompt')}>
                {isEn
                  ? `★ Live System Prompt (${inspect?.system_prompt_chars ?? '—'} chars)`
                  : `★ 查看实时 System Prompt (${inspect?.system_prompt_chars ?? '—'} 字符)`}
              </button>
            </div>
          </div>

          <div className="eng-flow-svg-wrap">
            <svg
              viewBox="0 0 1040 748"
              className="eng-flow-svg course-arch hd-svg"
              role="img"
              aria-label={
                isEn
                  ? 'Alice Sorting Factory Three-Layer Embodied Architecture'
                  : '零食分拣工厂 System 2 / System 1 / System 0 三层具身架构图'
              }
            >
              <defs>
                <marker id="hdArrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                  <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-teal-stroke)' }} />
                </marker>
                <marker id="hdArrAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                  <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-amber-stroke)' }} />
                </marker>
                <marker id="hdArrSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                  <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-slate-stroke)' }} />
                </marker>
                <marker id="hdArrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                  <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-blue-stroke)' }} />
                </marker>
                <clipPath id="arch-snack-0"><rect x="74" y="317" width="28" height="28" rx="5" /></clipPath>
                <clipPath id="arch-snack-1"><rect x="74" y="351" width="28" height="28" rx="5" /></clipPath>
                <clipPath id="arch-snack-2"><rect x="74" y="385" width="28" height="28" rx="5" /></clipPath>
              </defs>

              <rect x="2" y="2" width="1036" height="744" rx="16" style={{ fill: 'var(--hd-canvas-bg)', stroke: 'var(--hd-canvas-stroke)' }} strokeWidth="1.8" />

              {/* Top Operator Input Bar */}
              <g {...clickableProps('api_entry', isEn ? 'Operator Input' : '操作员自然语言与实时语音输入', false)}>
                <rect x="60" y="22" width="632" height="66" rx="12" style={{ fill: 'var(--hd-indigo-bg)', stroke: 'var(--hd-indigo-stroke)' }} strokeWidth="2" />
                <text x="76" y="45" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-indigo-title)' }}>
                  {isEn ? 'Operator Input · 3D Factory Voice / Naive Mode Chat' : '操作员输入 · 3D 工厂语音 / 朴素模式对话'}
                </text>
                <text x="76" y="71" fontSize="15" fontWeight="700" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? '"Sort the yellow twist and pumpkin crisp into their bins"' : '“把绿垫上的小麻花和南瓜仁酥分拣归位”'}
                </text>
              </g>
              <g {...clickableProps('safety_fastpath', isEn ? 'Direct Control / E-Stop' : '按钮直控 / 急停', isNodeLive('safety_fastpath'))}>
                <rect x="540" y="34" width="138" height="40" rx="9" style={{ fill: 'var(--hd-amber-soft)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.8" />
                <text x="609" y="59" textAnchor="middle" fontSize="13.5" fontWeight="800" style={{ fill: 'var(--hd-amber-title)' }}>
                  {isEn ? 'Direct / E-Stop' : '按钮直控 / 急停'}
                </text>
              </g>
              <line x1="340" y1="88" x2="340" y2="114" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2.5" markerEnd="url(#hdArrTeal)" />

              {/* SYSTEM 2 Brain */}
              <g {...clickableProps('system_prompt', 'System 2 Brain & Live System Prompt', isNodeLive('system_prompt') || isStreaming)}>
                <rect x="60" y="118" width="632" height="136" rx="14" style={{ fill: 'var(--hd-teal-bg)', stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2.2" />
                <rect x="76" y="132" width="218" height="26" rx="6" style={{ fill: 'var(--hd-teal-pill)' }} />
                <text x="185" y="150" textAnchor="middle" fontSize="13" fontWeight="700" fill="#ffffff">
                  {isEn ? `SYSTEM 2 · ${s2LiveRateTag}` : `SYSTEM 2 · ${s2LiveRateTag}`}
                </text>
                <text x="308" y="151" fontSize="16.5" fontWeight="800" style={{ fill: 'var(--hd-teal-title)' }}>
                  {isEn ? 'Cognitive Planning & Dual-Cam Vision' : '认知规划与双摄视觉盘点'}
                </text>
                <text x="676" y="150" textAnchor="end" fontSize="12" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>
                  {isEn ? 'Inspect Prompt ↗' : '点击看全文 ↗'}
                </text>
                <text x="76" y="182" fontSize="14" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn
                    ? '• Counts green mat & 3 bins via TOP + WRIST only (MAIN is human-only)'
                    : '• 看 TOP + WRIST 双摄数清绿垫与三仓库存（第三视角 MAIN 仅限人眼观察）'}
                </text>
                <text x="76" y="206" fontSize="14" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn
                    ? `• Unified VLM ReAct (≤${maxRounds} rounds) runs 4 tools; Voice Front-End only dispatches tasks`
                    : `• 统一 VLM ReAct（≤${maxRounds} 轮）调度 4 工具；语音薄前端仅桥接派发、边聊边分拣`}
                </text>
                <rect x="76" y="218" width="598" height="24" rx="12" style={{ fill: 'var(--hd-teal-pill)' }} />
                <text x="375" y="234" textAnchor="middle" fontSize="12" fontWeight="700" fill="#ffffff">
                  {isEn
                    ? `★ Inspect Live Compiled System Prompt (${promptCharsLine})`
                    : `★ 查看实时编译 System Prompt（${promptCharsLine}）`}
                </text>
              </g>
              <line x1="340" y1="254" x2="340" y2="280" style={{ stroke: 'var(--hd-amber-stroke)' }} strokeWidth="2.5" markerEnd="url(#hdArrAmber)" />

              {/* System 2 -> System 1 Canonical Prompt Contract (3 real snack photos) */}
              <g {...clickableProps('tools_schema', isEn ? 'Canonical English VLA Prompts' : '3 条规范英文指令契约', false)}>
                <rect x="60" y="284" width="632" height="140" rx="12" style={{ fill: 'var(--hd-amber-bg)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="2" />
                <text x="76" y="307" fontSize="13.5" fontWeight="800" style={{ fill: 'var(--hd-amber-title)' }}>
                  {isEn
                    ? 'System 2 → System 1 Canonical English Prompt Contract (1-of-3 Whitelist)'
                    : 'System 2 → System 1 规范英文指令契约（3 选 1 白名单派发）'}
                </text>
                <text x="676" y="307" textAnchor="end" fontSize="11.5" fontWeight="700" style={{ fill: 'var(--hd-amber-title)' }}>
                  Schema ↗
                </text>

                <rect x="74" y="317" width="28" height="28" rx="5" fill="#ffffff" style={{ stroke: 'var(--hd-brown-stroke)' }} strokeWidth="1.2" />
                <image href="/images/snacks/guoren.webp" x="74" y="317" width="28" height="28" clipPath="url(#arch-snack-0)" preserveAspectRatio="xMidYMid slice" />
                <rect x="110" y="319" width="78" height="24" rx="6" style={{ fill: 'var(--hd-amber-soft)', stroke: 'var(--hd-brown-stroke)' }} strokeWidth="1.2" />
                <text x="149" y="336" textAnchor="middle" fontSize="12" fontWeight="700" style={{ fill: 'var(--hd-brown-title)' }}>
                  {isEn ? 'Bin 1 Left' : '1 号左仓'}
                </text>
                <text x="198" y="336" className="hd-mono" fontSize="12.5" fontWeight="600" style={{ fill: 'var(--hd-text-body)' }}>
                  &quot;Put the brown macadamia snack into the left box.&quot;
                </text>

                <rect x="74" y="351" width="28" height="28" rx="5" fill="#ffffff" style={{ stroke: 'var(--hd-green-stroke)' }} strokeWidth="1.2" />
                <image href="/images/snacks/nangua.webp" x="74" y="351" width="28" height="28" clipPath="url(#arch-snack-1)" preserveAspectRatio="xMidYMid slice" />
                <rect x="110" y="353" width="78" height="24" rx="6" style={{ fill: 'var(--hd-green-soft)', stroke: 'var(--hd-green-stroke)' }} strokeWidth="1.2" />
                <text x="149" y="370" textAnchor="middle" fontSize="12" fontWeight="700" style={{ fill: 'var(--hd-green-title)' }}>
                  {isEn ? 'Bin 2 Mid' : '2 号中仓'}
                </text>
                <text x="198" y="370" className="hd-mono" fontSize="12.5" fontWeight="600" style={{ fill: 'var(--hd-text-body)' }}>
                  &quot;Put the pumpkin seed crisp into the middle box.&quot;
                </text>

                <rect x="74" y="385" width="28" height="28" rx="5" fill="#ffffff" style={{ stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.2" />
                <image href="/images/snacks/mahua.webp" x="74" y="385" width="28" height="28" clipPath="url(#arch-snack-2)" preserveAspectRatio="xMidYMid slice" />
                <rect x="110" y="387" width="78" height="24" rx="6" style={{ fill: 'var(--hd-amber-soft)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.2" />
                <text x="149" y="404" textAnchor="middle" fontSize="12" fontWeight="700" style={{ fill: 'var(--hd-amber-title)' }}>
                  {isEn ? 'Bin 3 Right' : '3 号右仓'}
                </text>
                <text x="198" y="404" className="hd-mono" fontSize="12.5" fontWeight="600" style={{ fill: 'var(--hd-text-body)' }}>
                  &quot;Put the yellow twist snack into the right box.&quot;
                </text>
              </g>
              <line x1="340" y1="424" x2="340" y2="450" style={{ stroke: 'var(--hd-amber-stroke)' }} strokeWidth="2.5" markerEnd="url(#hdArrAmber)" />

              {/* SYSTEM 1 Cerebellum */}
              <g {...clickableProps('vla_system1', 'System 1 Native 30 Hz VLA', activeLayer === 'system1_vla')}>
                <rect x="60" y="454" width="632" height="118" rx="14" style={{ fill: 'var(--hd-orange-bg)', stroke: 'var(--hd-orange-stroke)' }} strokeWidth="2.2" />
                <rect x="76" y="468" width="196" height="26" rx="6" style={{ fill: 'var(--hd-orange-pill)' }} />
                <text x="174" y="486" textAnchor="middle" fontSize="13" fontWeight="700" fill="#ffffff">
                  {isEn ? 'SYSTEM 1 · 30 Hz VLA' : 'SYSTEM 1 小脑 · 30 Hz'}
                </text>
                <text x="284" y="487" fontSize="16" fontWeight="800" style={{ fill: 'var(--hd-orange-title)' }}>
                  {isEn ? 'Unified Snack-Sorting Skill Layer (Zero-Clip)' : '统一零食分拣技能层（原生零限幅透传）'}
                </text>
                <text x="676" y="486" textAnchor="end" fontSize="12" fontWeight="700" style={{ fill: 'var(--hd-orange-title)' }}>
                  {isEn ? 'Details ↗' : '详情 ↗'}
                </text>
                <text x="76" y="522" fontSize="14" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn
                    ? '• Consumes 1 English prompt + TOP/WRIST frames + 6 joints → continuous action chunks'
                    : '• 只吃 1 句英文指令 + TOP/WRIST 双摄 + 6 关节角，原生透传保留完整夹爪预载力'}
                </text>
                <text x="76" y="550" fontSize="14" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn
                    ? `• 3 V2 VLAs ready (SmolVLA / π₀.₅ / GR00T N1.7) · Cap ${maxDurS}s · Rest early-stop ${stopOnRestOn ? 'ON' : 'OFF'}`
                    : `• 3 款 V2 策略就绪（SmolVLA / π₀.₅ / GR00T N1.7）· 上限 ${maxDurS}s · 回位早停 ${stopOnRestOn ? 'ON' : 'OFF'}`}
                </text>
              </g>
              <line x1="340" y1="572" x2="340" y2="598" style={{ stroke: 'var(--hd-slate-stroke)' }} strokeWidth="2.5" markerEnd="url(#hdArrSlate)" />

              {/* SYSTEM 0 Spine */}
              <g {...clickableProps('system0_retract', 'System 0 Physical Safety Spine', activeLayer === 'system0_retract' || activeLayer === 'estop_lock')}>
                <rect x="60" y="602" width="632" height="122" rx="14" style={{ fill: 'var(--hd-slate-bg)', stroke: 'var(--hd-slate-stroke)' }} strokeWidth="2.2" />
                <rect x="76" y="616" width="268" height="26" rx="6" style={{ fill: 'var(--hd-slate-pill)' }} />
                <text x="210" y="634" textAnchor="middle" fontSize="12.5" fontWeight="700" fill="#ffffff">
                  {isEn ? 'SYSTEM 0 SPINE · <35 ms' : 'SYSTEM 0 脊髓 · 100–1000 Hz / <35 ms'}
                </text>
                <text x="356" y="635" fontSize="15.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'SO-101 Deterministic Safety & Servo Loop' : 'SO-101 确定性物理安全与伺服闭环'}
                </text>
                <text x="676" y="634" textAnchor="end" fontSize="12" fontWeight="700" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? 'Details ↗' : '详情 ↗'}
                </text>
                <text x="76" y="668" fontSize="14" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn
                    ? '• 3-WP anti-scrape retract + shoulder lag barrier · 0 ms torque-drop hot switching'
                    : '• 3 路点防刮板越盒回待机位 + 肩轴收敛栅栏；任务切换 0 ms 不断力矩防砸桌'}
                </text>
                <text x="76" y="695" fontSize="14" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn
                    ? '• <1 ms SIGUSR1 hold-position E-Stop · Instant safe park & V4L2 release on page reload/close'
                    : '• SIGUSR1 毫秒级原地持位急停；刷新或关闭网页即刻安全归位并释放串口与三摄'}
                </text>
              </g>

              {/* Left Feedback Loop */}
              <path d="M 60 664 L 26 664 L 26 184 L 56 184" fill="none" style={{ stroke: 'var(--hd-blue-stroke)' }} strokeWidth="2.2" strokeDasharray="6 4" markerEnd="url(#hdArrBlue)" />
              <line x1="60" y1="512" x2="26" y2="512" style={{ stroke: 'var(--hd-blue-stroke)' }} strokeWidth="2.2" strokeDasharray="6 4" />
              <g transform="translate(18, 430) rotate(-90)">
                <rect x="-78" y="-12" width="156" height="22" rx="6" style={{ fill: 'var(--hd-pill-blue)', stroke: 'var(--hd-blue-stroke)' }} strokeWidth="1.2" />
                <text x="0" y="4" textAnchor="middle" fontSize="12" fontWeight="700" style={{ fill: 'var(--hd-blue-title)' }}>
                  {isEn ? 'Live Joints + Dual Cam' : '真实关节 + 双摄回传'}
                </text>
              </g>

              {/* Right Zero-LLM Fast Lane */}
              <path d="M 678 54 L 714 54 L 714 664 L 696 664" fill="none" style={{ stroke: 'var(--hd-amber-stroke)' }} strokeWidth="2.6" markerEnd="url(#hdArrAmber)" />
              <line x1="714" y1="512" x2="696" y2="512" style={{ stroke: 'var(--hd-amber-stroke)' }} strokeWidth="2.6" markerEnd="url(#hdArrAmber)" />
              <g transform="translate(714, 360) rotate(90)">
                <rect x="-66" y="-11" width="132" height="22" rx="6" style={{ fill: 'var(--hd-pill-amber)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.2" />
                <text x="0" y="4" textAnchor="middle" fontSize="12" fontWeight="700" style={{ fill: 'var(--hd-amber-title)' }}>
                  {isEn ? 'Zero-LLM Fast Lane' : '零大模型快车道'}
                </text>
              </g>

              {/* Right Companion Cards (Aligned with EP26 Full-Stack 3-Package Architecture & Live Status) */}
              <g {...clickableProps('api_key_vault', isEn ? 'v2.0.2 3-Package Full-Stack Boundary' : 'v2.0.2 全栈三包架构边界', false)}>
                <rect x="738" y="118" width="276" height="306" rx="14" style={{ fill: 'var(--hd-slate-soft)', stroke: 'var(--hd-slate-border)' }} strokeWidth="1.8" strokeDasharray="6 4" />
                <text x="756" y="146" fontSize="14.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'v2.0.2 3-Package Full-Stack' : 'v2.0.2 全栈三包工程边界'}
                </text>
                <text x="756" y="178" fontSize="13.5" fontWeight="700" style={{ fill: 'var(--hd-indigo-title)' }}>
                  {isEn ? '1. frontend/ (:8178) Dual Mode' : '1. frontend/ (:8178) 双模前端'}
                </text>
                <text x="756" y="198" fontSize="12" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? '3D Factory ↔ Naive Mode (0ms switch)' : '3D 工厂模式 ↔ 朴素模式 0ms 不断臂'}
                </text>
                <text x="756" y="232" fontSize="13.5" fontWeight="700" style={{ fill: 'var(--hd-amber-title)' }}>
                  {isEn ? '2. core-harness/ (Pure Python)' : '2. core-harness/ (纯 Python 契约)'}
                </text>
                <text x="756" y="252" fontSize="12" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? 'Zero-Torch SSOT: 4 tools & SKU prompts' : '零 Torch 单一事实源，同时约束前后端'}
                </text>
                <text x="756" y="286" fontSize="13.5" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>
                  {isEn ? '3. backend/ (FastAPI Gateway)' : '3. backend/ (FastAPI 编排网关)'}
                </text>
                <text x="756" y="306" fontSize="12" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? '4-tier voice · Dual VLM · 16/16 Gate' : '4 档语音 · TOP+WRIST · 16/16 安检'}
                </text>
                <text x="756" y="340" fontSize="13.5" fontWeight="700" style={{ fill: 'var(--hd-red-title)' }}>
                  {isEn ? '4. vla-runtime/ (Isolated .venv)' : '4. vla-runtime/ (独立 .venv)'}
                </text>
                <text x="756" y="360" fontSize="12" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? 'Single serial owner + /dev/shm relay' : '单线程独占串口 + /dev/shm 零拷贝帧'}
                </text>
                <text x="756" y="398" className="hd-mono" fontSize="11.5" fontWeight="700" style={{ fill: 'var(--hd-teal-stroke)' }}>
                  {isEn ? 'Keys: .api.key (0600) isolated' : '密钥隔离: .api.key (0600) 不入库'}
                </text>
              </g>

              <g {...clickableProps('world_snapshot', isEn ? 'Live Telemetry & 16 GB VRAM Budget' : '实时工位实况与 16 GB 显存护栏', false)}>
                <rect x="738" y="454" width="276" height="270" rx="14" style={{ fill: 'var(--hd-slate-bg)', stroke: 'var(--hd-slate-stroke)' }} strokeWidth="1.8" strokeDasharray="6 4" />
                <text x="756" y="482" fontSize="14.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'Live Runtime & 16 GB VRAM' : '实时工位快照与 16 GB 显存'}
                </text>
                <text x="756" y="514" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'Active Brain & VLM' : '当前大脑与视觉模型'}
                </text>
                <text x="756" y="534" className="hd-mono" fontSize="11.8" style={{ fill: 'var(--hd-teal-title)' }}>
                  {activeModelShort}
                </text>
                <text x="756" y="553" className="hd-mono" fontSize="11.5" style={{ fill: 'var(--hd-text-muted)' }}>
                  VLM: {activeVlmShort}
                </text>
                <text x="756" y="586" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'Hardware & Safety State' : '真机运行态与安全包络'}
                </text>
                <text x="756" y="606" className="hd-mono" fontSize="11.8" style={{ fill: 'var(--hd-text-body)' }}>
                  {snapLine1}
                </text>
                <text x="756" y="626" className="hd-mono" fontSize="11.8" style={{ fill: 'var(--hd-text-body)' }}>
                  {snapLine2}
                </text>
                <text x="756" y="660" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'Single-GPU 16 GB Budget' : '单卡 16 GB 显存零冲突'}
                </text>
                <text x="756" y="680" fontSize="12" style={{ fill: 'var(--hd-green-title)' }}>
                  {isEn ? 'SmolVLA 2.5G · π₀.₅ 8.0G · GR00T 8.5G' : 'SmolVLA 2.5G · π₀.₅ 8.0G · GR00T 8.5G'}
                </text>
                <text x="756" y="700" fontSize="11.5" style={{ fill: 'var(--hd-text-subtle)' }}>
                  {isEn ? 'Ollama auto-clamps to CPU when VLA runs' : '高显存 VLA 启动时自动钳位防 OOM'}
                </text>
              </g>
            </svg>
          </div>
        </section>

        {/* ── DIAGRAM 2: Course-Aligned EP17 Fig 4 — ReAct Tool Loop & 3 Concrete VLA Snack Calls ── */}
        <section id="react-fsm-graph" className="eng-card eng-flow-graph-card">
          <div className="eng-card-hd">
            <span>
              {isEn
                ? '② Minimalist Agent Harness: 4-Step ReAct Tool Loop & 3 Concrete VLA Sorting Calls'
                : '② 极简 Agent Harness：ReAct 工具闭环与 4 大单职责工具（含 3 个具象零食 VLA 分拣调用）'}
            </span>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button type="button" className="eng-mini-btn" onClick={() => setModalNodeId('tools_schema')}>
                {isEn ? 'Inspect 4 Tool Schemas ↗' : '查看 4 工具 JSON Schema ↗'}
              </button>
              <a href="#detailed-engineering-graph" className="eng-mini-btn" style={{ textDecoration: 'none' }}>
                {isEn ? '↓ Jump to ③ ①→⑥ Engineering Map' : '↓ 跳至图 ③ 完整 ①→⑥ 工程编排总图'}
              </a>
            </div>
          </div>

          <div className="eng-flow-svg-wrap">
            <svg
              viewBox="0 0 1040 790"
              className="eng-flow-svg course-react hd-svg"
              role="img"
              aria-label={
                isEn
                  ? 'Minimalist Agent Harness ReAct Tool Loop and 3 VLA Sorting Calls'
                  : '极简 Agent Harness ReAct 工具闭环与 3 个 VLA 分拣调用图'
              }
            >
              <defs>
                <marker id="hdRTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                  <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-teal-stroke)' }} />
                </marker>
                <marker id="hdRSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                  <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-slate-stroke)' }} />
                </marker>
                <marker id="hdRIndigo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                  <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-indigo-stroke)' }} />
                </marker>
                <clipPath id="tool-snack-0"><rect x="412" y="286" width="92" height="92" rx="10" /></clipPath>
                <clipPath id="tool-snack-1"><rect x="412" y="410" width="92" height="92" rx="10" /></clipPath>
                <clipPath id="tool-snack-2"><rect x="412" y="534" width="92" height="92" rx="10" /></clipPath>
              </defs>

              <rect x="2" y="2" width="1036" height="786" rx="16" style={{ fill: 'var(--hd-canvas-bg)', stroke: 'var(--hd-canvas-stroke)' }} strokeWidth="1.8" />

              {/* Top 4-Step ReAct Strip */}
              <g {...clickableProps('llm_round1', isEn ? 'Read State & Think' : '读工位实况并思考', isStreaming)}>
                <rect x="32" y="24" width="224" height="96" rx="12" style={{ fill: 'var(--hd-teal-bg)', stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" />
                <text x="46" y="50" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-teal-title)' }}>
                  {isEn ? '① Read State & Think' : '① 读工位实况并思考'}
                </text>
                <text x="46" y="78" fontSize="13.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? 'Check pose, view & stock' : '看关节、是否挡镜与库存'}
                </text>
                <text x="46" y="102" fontSize="13" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? 'Pick the next single step' : '决定下一步该调哪个工具'}
                </text>
              </g>
              <line x1="256" y1="72" x2="278" y2="72" style={{ stroke: 'var(--hd-slate-stroke)' }} strokeWidth="2.4" markerEnd="url(#hdRSlate)" />

              <g {...clickableProps('tool_executor', isEn ? 'Safety & Schema Gate' : '安全校验闸门', false)}>
                <rect x="282" y="24" width="224" height="96" rx="12" style={{ fill: 'var(--hd-amber-soft)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="2" />
                <text x="296" y="50" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-amber-title)' }}>
                  {isEn ? '② Safety & Schema Gate' : '② 安全校验闸门'}
                </text>
                <text x="296" y="78" fontSize="13.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? 'Validate whitelisted args' : '校验参数是否在白名单'}
                </text>
                <text x="296" y="102" fontSize="13" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? 'Block if E-Stop is latched' : '急停锁存时直接拦截'}
                </text>
              </g>
              <line x1="506" y1="72" x2="528" y2="72" style={{ stroke: 'var(--hd-slate-stroke)' }} strokeWidth="2.4" markerEnd="url(#hdRSlate)" />

              <g {...clickableProps('tools_schema', isEn ? 'Run 1 Atomic Tool' : '执行单职责工具', false)}>
                <rect x="532" y="24" width="224" height="96" rx="12" style={{ fill: 'var(--hd-indigo-bg)', stroke: 'var(--hd-indigo-stroke)' }} strokeWidth="2" />
                <text x="546" y="50" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-indigo-title)' }}>
                  {isEn ? '③ Run 1 Atomic Tool' : '③ 执行单职责工具'}
                </text>
                <text x="546" y="78" fontSize="13.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? 'One clear job per call' : '每次调用只做一件事'}
                </text>
                <text x="546" y="102" fontSize="13" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? 'No hidden nested retries' : '不夹带隐藏二次盘点'}
                </text>
              </g>
              <line x1="756" y1="72" x2="778" y2="72" style={{ stroke: 'var(--hd-slate-stroke)' }} strokeWidth="2.4" markerEnd="url(#hdRSlate)" />

              <g {...clickableProps('llm_round2', isEn ? 'Real Result Return' : '真实结果回传', isStreaming)}>
                <rect x="782" y="24" width="224" height="96" rx="12" style={{ fill: 'var(--hd-teal-bg)', stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" />
                <text x="796" y="50" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-teal-title)' }}>
                  {isEn ? '④ Real Result Return' : '④ 真实结果回传'}
                </text>
                <text x="796" y="78" fontSize="13.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? 'Get real count or receipt' : '拿到库存或抓取真实回执'}
                </text>
                <text x="796" y="102" fontSize="13" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? 'Loop next item or finish' : '决定继续下包或结束汇报'}
                </text>
              </g>

              {/* Dashed Multi-Round Return Loop */}
              <path d="M 896 120 L 896 154 L 144 154 L 144 124" fill="none" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2.2" strokeDasharray="6 4" markerEnd="url(#hdRTeal)" />
              <rect x="190" y="141" width="408" height="24" rx="8" style={{ fill: 'var(--hd-pill-teal)', stroke: 'var(--hd-teal-stroke)' }} strokeWidth="1.2" />
              <text x="394" y="158" textAnchor="middle" fontSize="12.5" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>
                {isEn
                  ? `Multi-item orders loop to the next snack (≤${maxRounds} rounds · zero hidden traps)`
                  : `多包任务按序进入下一轮决策（上限 ${maxRounds} 轮 · 直至清单清空）`}
              </text>
              <line x1="644" y1="120" x2="644" y2="196" style={{ stroke: 'var(--hd-indigo-stroke)' }} strokeWidth="2.4" markerEnd="url(#hdRIndigo)" />

              {/* Left Column: 3 Supporting Single-Purpose Tools */}
              <g {...clickableProps('world_snapshot', 'get_arm_pose_status', false)}>
                <rect x="32" y="204" width="330" height="142" rx="14" style={{ fill: 'var(--hd-blue-bg)', stroke: 'var(--hd-blue-stroke)' }} strokeWidth="2" />
                <text x="48" y="232" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-blue-title)' }}>
                  {isEn ? 'Tool 1 · Check Pose' : '工具 1 · 查姿态'}
                </text>
                <text x="346" y="232" textAnchor="end" fontSize="11.5" fontWeight="700" style={{ fill: 'var(--hd-blue-title)' }}>
                  {isEn ? 'Details ↗' : '详情 ↗'}
                </text>
                <rect x="48" y="242" width="298" height="28" rx="6" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-blue-stroke)' }} strokeWidth="1" strokeOpacity="0.45" />
                <text x="58" y="261" className="hd-mono" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-text-strong)' }}>
                  get_arm_pose_status
                </text>
                <text x="48" y="296" fontSize="13.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? '• Reads all 6 live joint angles (<2 ms)' : '• 读取当前 6 个实测关节角度（<2 ms）'}
                </text>
                <text x="48" y="322" fontSize="13.5" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? '• Confirms parked pose (clear TOP view)' : '• 确认手臂是否在待机位，避免挡住顶视镜头'}
                </text>
              </g>

              <g {...clickableProps('vlm_planner', 'inspect_sorting_station', false)}>
                <rect x="32" y="362" width="330" height="142" rx="14" style={{ fill: 'var(--hd-purple-bg)', stroke: 'var(--hd-purple-stroke)' }} strokeWidth="2" />
                <text x="48" y="390" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-purple-title)' }}>
                  {isEn ? 'Tool 2 · Inspect Mat' : '工具 2 · 看台面'}
                </text>
                <text x="346" y="390" textAnchor="end" fontSize="11.5" fontWeight="700" style={{ fill: 'var(--hd-purple-title)' }}>
                  {isEn ? 'Details ↗' : '详情 ↗'}
                </text>
                <rect x="48" y="400" width="298" height="28" rx="6" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-purple-stroke)' }} strokeWidth="1" strokeOpacity="0.45" />
                <text x="58" y="419" className="hd-mono" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-text-strong)' }}>
                  inspect_sorting_station
                </text>
                <text x="48" y="454" fontSize="13.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? '• Grabs TOP + WRIST live frames only' : '• 拉取 TOP + WRIST 双摄实拍画面'}
                </text>
                <text x="48" y="480" fontSize="13.5" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? '• Counts snacks on mat & all 3 bins' : '• 数清绿垫与左、中、右三仓各有几包零食'}
                </text>
              </g>

              <g {...clickableProps('system0_retract', 'return_arm_to_rest', activeLayer === 'system0_retract')}>
                <rect x="32" y="520" width="330" height="142" rx="14" style={{ fill: 'var(--hd-slate-bg)', stroke: 'var(--hd-slate-stroke)' }} strokeWidth="2" />
                <text x="48" y="548" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                  {isEn ? 'Tool 3 · Safe Retract' : '工具 3 · 安全归位'}
                </text>
                <text x="346" y="548" textAnchor="end" fontSize="11.5" fontWeight="700" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? 'Details ↗' : '详情 ↗'}
                </text>
                <rect x="48" y="558" width="298" height="28" rx="6" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-slate-stroke)' }} strokeWidth="1" strokeOpacity="0.45" />
                <text x="58" y="577" className="hd-mono" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-text-strong)' }}>
                  return_arm_to_rest
                </text>
                <text x="48" y="612" fontSize="13.5" style={{ fill: 'var(--hd-text-body)' }}>
                  {isEn ? '• Lifts over white bin walls, then parks' : '• 先抬高越过白色盒壁再平稳落回待机位'}
                </text>
                <text x="48" y="638" fontSize="13.5" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? '• Clears TOP camera while holding torque' : '• 释放顶视视野，全程保持力矩不砸桌'}
                </text>
              </g>

              {/* Right Hero Panel: Tool 4 VLA Sorting Expanded into 3 Real Snack Route Cards */}
              <g {...clickableProps('vla_system1', 'execute_vla_pick_and_place', activeLayer === 'system1_vla')}>
                <rect x="384" y="204" width="624" height="458" rx="16" style={{ fill: 'var(--hd-amber-bg)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="2.4" />
                <text x="404" y="234" fontSize="15.5" fontWeight="800" style={{ fill: 'var(--hd-amber-title)' }}>
                  {isEn
                    ? 'Tool 4 · VLA Sorting: execute_vla_pick_and_place(sku_id)'
                    : '工具 4 · VLA 分拣执行：execute_vla_pick_and_place(sku_id)'}
                </text>
                <text x="404" y="258" fontSize="13" style={{ fill: 'var(--hd-amber-sub)' }}>
                  {isEn
                    ? 'Dispatches canonical profile prompt to System 1 (30 Hz VLA · orchestrated solely by VLM ReAct):'
                    : '从工位 Profile 派发规范英文指令给 System 1（30 Hz 原生 VLA · 仅由统一 VLM ReAct 调度）：'}
                </text>

                {/* Call 1: Macadamia -> Left Bin */}
                <rect x="400" y="276" width="592" height="112" rx="12" style={{ fill: 'var(--hd-brown-bg)', stroke: 'var(--hd-brown-stroke)' }} strokeWidth="2" />
                <rect x="412" y="286" width="92" height="92" rx="10" fill="#ffffff" style={{ stroke: 'var(--hd-brown-stroke)' }} strokeWidth="1.6" />
                <image href="/images/snacks/guoren.webp" x="412" y="286" width="92" height="92" clipPath="url(#tool-snack-0)" preserveAspectRatio="xMidYMid slice" />
                <text x="520" y="304" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-brown-title)' }}>
                  {isEn ? 'Call 1 · Macadamia Crisp (Brown)' : '调用 1 · 夏威夷果仁酥（棕包）'}
                </text>
                <rect x="836" y="286" width="142" height="28" rx="8" style={{ fill: 'var(--hd-brown-soft)', stroke: 'var(--hd-brown-stroke)' }} strokeWidth="1.4" />
                <text x="907" y="305" textAnchor="middle" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-brown-title)' }}>
                  {isEn ? '→ Bin 1 · left' : '→ 1 号左仓 left'}
                </text>
                <text x="520" y="330" className="hd-mono" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-text-body)' }}>
                  sku_id = &quot;guoren&quot;
                </text>
                <rect x="520" y="342" width="458" height="32" rx="7" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-brown-stroke)' }} strokeWidth="1.2" strokeOpacity="0.5" />
                <text x="532" y="363" className="hd-mono" fontSize="12.5" fontWeight="600" style={{ fill: 'var(--hd-text-strong)' }}>
                  &quot;Put the brown macadamia snack into the left box.&quot;
                </text>

                {/* Call 2: Pumpkin -> Middle Bin */}
                <rect x="400" y="400" width="592" height="112" rx="12" style={{ fill: 'var(--hd-green-bg)', stroke: 'var(--hd-green-stroke)' }} strokeWidth="2" />
                <rect x="412" y="410" width="92" height="92" rx="10" fill="#ffffff" style={{ stroke: 'var(--hd-green-stroke)' }} strokeWidth="1.6" />
                <image href="/images/snacks/nangua.webp" x="412" y="410" width="92" height="92" clipPath="url(#tool-snack-1)" preserveAspectRatio="xMidYMid slice" />
                <text x="520" y="428" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-green-title)' }}>
                  {isEn ? 'Call 2 · Pumpkin Crisp (Green/White)' : '调用 2 · 南瓜仁酥（绿白包）'}
                </text>
                <rect x="836" y="410" width="142" height="28" rx="8" style={{ fill: 'var(--hd-green-soft)', stroke: 'var(--hd-green-stroke)' }} strokeWidth="1.4" />
                <text x="907" y="429" textAnchor="middle" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-green-title)' }}>
                  {isEn ? '→ Bin 2 · middle' : '→ 2 号中仓 middle'}
                </text>
                <text x="520" y="454" className="hd-mono" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-text-body)' }}>
                  sku_id = &quot;nangua&quot;
                </text>
                <rect x="520" y="466" width="458" height="32" rx="7" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-green-stroke)' }} strokeWidth="1.2" strokeOpacity="0.5" />
                <text x="532" y="487" className="hd-mono" fontSize="12.5" fontWeight="600" style={{ fill: 'var(--hd-text-strong)' }}>
                  &quot;Put the pumpkin seed crisp into the middle box.&quot;
                </text>

                {/* Call 3: Yellow Twist -> Right Bin */}
                <rect x="400" y="524" width="592" height="112" rx="12" style={{ fill: 'var(--hd-amber-bg)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="2" />
                <rect x="412" y="534" width="92" height="92" rx="10" fill="#ffffff" style={{ stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.6" />
                <image href="/images/snacks/mahua.webp" x="412" y="534" width="92" height="92" clipPath="url(#tool-snack-2)" preserveAspectRatio="xMidYMid slice" />
                <text x="520" y="552" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-amber-title)' }}>
                  {isEn ? 'Call 3 · Yellow Twist (Mahua)' : '调用 3 · 小麻花（黄包）'}
                </text>
                <rect x="836" y="534" width="142" height="28" rx="8" style={{ fill: 'var(--hd-amber-soft)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.4" />
                <text x="907" y="553" textAnchor="middle" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-amber-title)' }}>
                  {isEn ? '→ Bin 3 · right' : '→ 3 号右仓 right'}
                </text>
                <text x="520" y="578" className="hd-mono" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-text-body)' }}>
                  sku_id = &quot;mahua&quot;
                </text>
                <rect x="520" y="590" width="458" height="32" rx="7" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.2" strokeOpacity="0.5" />
                <text x="532" y="611" className="hd-mono" fontSize="12.5" fontWeight="600" style={{ fill: 'var(--hd-text-strong)' }}>
                  &quot;Put the yellow twist snack into the right box.&quot;
                </text>
              </g>

              {/* Bottom 3 Outcomes */}
              <g {...clickableProps('llm_round2', isEn ? 'Outcome A · Sorting Complete' : '结局 A · 正常分拣完成', false)}>
                <rect x="32" y="688" width="312" height="76" rx="12" style={{ fill: 'var(--hd-green-bg)', stroke: 'var(--hd-green-stroke)' }} strokeWidth="1.8" />
                <text x="48" y="717" fontSize="14.5" fontWeight="800" style={{ fill: 'var(--hd-green-title)' }}>
                  {isEn ? 'Outcome A · Sorting Complete' : '结局 A · 正常分拣完成'}
                </text>
                <text x="48" y="743" fontSize="13" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? 'Queue done; Alice speaks factual report' : '清单清空，Alice 语音/文字汇报每包结果'}
                </text>
              </g>

              <g {...clickableProps('early_stop_guard', isEn ? 'Outcome B · Timeout / Safe Park' : '结局 B · 超时或未抓到停稳', false)}>
                <rect x="364" y="688" width="312" height="76" rx="12" style={{ fill: 'var(--hd-orange-bg)', stroke: 'var(--hd-orange-stroke)' }} strokeWidth="1.8" />
                <text x="380" y="717" fontSize="14.5" fontWeight="800" style={{ fill: 'var(--hd-orange-title)' }}>
                  {isEn ? 'Outcome B · Timeout / Safe Park' : '结局 B · 超时或未抓到停稳'}
                </text>
                <text x="380" y="743" fontSize="13" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? `Stops cleanly at ${maxDurS}s cap, parks & reports` : `满 ${maxDurS}s 结束当前 VLA，安全归位如实告知`}
                </text>
              </g>

              <g {...clickableProps('estop_hold', isEn ? 'Outcome C · E-Stop Hold Lock' : '结局 C · 急停原地锁死', activeLayer === 'estop_lock')}>
                <rect x="696" y="688" width="312" height="76" rx="12" style={{ fill: 'var(--hd-red-bg)', stroke: 'var(--hd-red-stroke)' }} strokeWidth="1.8" />
                <text x="712" y="717" fontSize="14.5" fontWeight="800" style={{ fill: 'var(--hd-red-title)' }}>
                  {isEn ? 'Outcome C · E-Stop Hold Lock' : '结局 C · 急停原地锁死'}
                </text>
                <text x="712" y="743" fontSize="13" style={{ fill: 'var(--hd-text-muted)' }}>
                  {isEn ? 'Freezes mid-air (<1 ms) until manual reset' : '毫秒级原地持位不砸桌，等待人工复位'}
                </text>
              </g>
            </svg>
          </div>
        </section>

        {/* ── DIAGRAM 3: Course-Aligned EP17 Fig 5 — Complete ①→⑥ Harness Engineering Orchestration Map ── */}
        <section id="detailed-engineering-graph" className="eng-card eng-flow-graph-card">
          <div className="eng-card-hd">
            <span>
              {isEn
                ? '③ Complete Harness Orchestration Map (Follow ①→⑥ Through One Sorting Run · Click any block)'
                : '③ 完整 Harness 工程编排总图（按 ①→⑥ 顺序走通一趟分拣 · 点击任意卡片看契约）'}
            </span>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button type="button" className="eng-mini-btn" onClick={() => setShowDetailedGraph((v) => !v)}>
                {showDetailedGraph ? (isEn ? 'Collapse Map' : '收起工程总图') : isEn ? 'Expand Map' : '展开工程总图'}
              </button>
              <button type="button" className="eng-mini-btn active" onClick={() => setModalNodeId('system_prompt')}>
                {isEn
                  ? `Inspect System Prompt (${inspect?.system_prompt_chars ?? '—'} chars)`
                  : `直接弹窗查看 System Prompt (${inspect?.system_prompt_chars ?? '—'} 字符)`}
              </button>
            </div>
          </div>

          {showDetailedGraph && (
            <>
              <div className="eng-flow-svg-wrap">
                <svg
                  viewBox="0 0 1040 856"
                  className="eng-flow-svg course-eng hd-svg"
                  role="img"
                  aria-label={
                    isEn
                      ? 'Complete Harness Orchestration Map Follow 1 to 6'
                      : '完整 Harness 工程编排总图（按 ①→⑥ 顺序走通一趟分拣）'
                  }
                >
                  <defs>
                    <marker id="hdETeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                      <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-teal-stroke)' }} />
                    </marker>
                    <marker id="hdEAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                      <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-amber-stroke)' }} />
                    </marker>
                    <marker id="hdESlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                      <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-slate-stroke)' }} />
                    </marker>
                    <marker id="hdEBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                      <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-blue-stroke)' }} />
                    </marker>
                    <marker id="hdEPurple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                      <path d="M 1 1 L 9 5 L 1 9 z" style={{ fill: 'var(--hd-purple-stroke)' }} />
                    </marker>
                  </defs>

                  <rect x="2" y="2" width="1036" height="852" rx="16" style={{ fill: 'var(--hd-canvas-bg)', stroke: 'var(--hd-canvas-stroke)' }} strokeWidth="1.8" />

                  {/* 4 Clean Swimlanes */}
                  <rect x="70" y="24" width="856" height="114" rx="14" style={{ fill: 'var(--hd-indigo-bg)', stroke: 'var(--hd-indigo-stroke)' }} strokeWidth="1.8" strokeOpacity="0.72" />
                  <text x="86" y="48" fontSize="13.5" fontWeight="800" style={{ fill: 'var(--hd-indigo-title)' }}>
                    {isEn ? 'Lane 1 · Operator Entry, 16/16 Gate & Dual-Path Routing' : '泳道 1 · 交互入口、16/16 门禁与双通道分流'}
                  </text>

                  <rect x="70" y="154" width="856" height="186" rx="14" style={{ fill: 'var(--hd-teal-bg)', stroke: 'var(--hd-teal-stroke)' }} strokeWidth="1.8" strokeOpacity="0.72" />
                  <text x="86" y="178" fontSize="13.5" fontWeight="800" style={{ fill: 'var(--hd-teal-title)' }}>
                    {isEn ? `Lane 2 · System 2 Brain & Dual-Cam Vision (≤${maxRounds} ReAct Rounds)` : `泳道 2 · System 2 大脑、并发语音与双摄盘点（≤${maxRounds} 轮）`}
                  </text>

                  <rect x="70" y="356" width="856" height="174" rx="14" style={{ fill: 'var(--hd-amber-bg)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.8" strokeOpacity="0.72" />
                  <text x="86" y="380" fontSize="13.5" fontWeight="800" style={{ fill: 'var(--hd-amber-title)' }}>
                    {isEn ? `Lane 3 · System 1 Native 30 Hz VLA Execution (Cap ${maxDurS}s)` : `泳道 3 · System 1 原生 30 Hz VLA 执行（上限 ${maxDurS}s）`}
                  </text>

                  <rect x="70" y="546" width="856" height="174" rx="14" style={{ fill: 'var(--hd-slate-bg)', stroke: 'var(--hd-slate-stroke)' }} strokeWidth="1.8" strokeOpacity="0.72" />
                  <text x="86" y="570" fontSize="13.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                    {isEn ? 'Lane 4 · System 0 Deterministic Safety Spine (<35 ms)' : '泳道 4 · System 0 确定性物理安全兜底（<35 ms）'}
                  </text>

                  {/* ① Entry Router */}
                  <g {...clickableProps('intent_gate', isEn ? 'Entry Router' : '入口分流', false)}>
                    <rect x="86" y="56" width="824" height="68" rx="10" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-indigo-stroke)' }} strokeWidth="2" />
                    <text x="104" y="82" fontSize="15.5" fontWeight="800" style={{ fill: 'var(--hd-indigo-title)' }}>
                      {isEn
                        ? '① Entry Router (3D Realtime Voice / Chat vs Zero-LLM Direct & E-Stop)'
                        : '① 入口分流（3D 工厂语音 / 朴素模式对话 vs 按钮直控 & 急停）'}
                    </text>
                    <text x="104" y="108" fontSize="13" style={{ fill: 'var(--hd-text-muted)' }}>
                      {isEn
                        ? 'Voice & chat enter System 2 below; direct pick, retract, or E-Stop take the right fast lane (<35 ms); page refresh/close auto-disconnects'
                        : '语音与对话进入下方 System 2；直抓、归位与急停直走右侧快车道（<35 ms）；刷新或关闭网页即刻安全断连返 Gate'}
                    </text>
                  </g>
                  <line x1="326" y1="124" x2="326" y2="186" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2.5" markerEnd="url(#hdETeal)" />

                  {/* ② Live Context Snapshot & Prompt */}
                  <g {...clickableProps('system_prompt', isEn ? 'Live Context & System Prompt' : '拼装实时上下文与 Prompt', isNodeLive('system_prompt'))}>
                    <rect x="86" y="190" width="260" height="132" rx="11" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" />
                    <text x="100" y="220" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-teal-title)' }}>
                      {isEn ? '② Live Context & Prompt' : '② 拼装实时上下文'}
                    </text>
                    <text x="100" y="250" fontSize="13" style={{ fill: 'var(--hd-text-body)' }}>
                      {isEn ? 'Injects 6 joints, Rest state &' : '把实测 6 关节角、在位状态'}
                    </text>
                    <text x="100" y="274" fontSize="13" style={{ fill: 'var(--hd-text-muted)' }}>
                      {isEn ? 'bin counts into live prompt' : '与三仓库存编译进实时提示词'}
                    </text>
                    <text x="100" y="304" className="hd-mono" fontSize="11.5" fontWeight="700" style={{ fill: 'var(--hd-teal-stroke)' }}>
                      ★ {inspect?.system_prompt_chars ?? '—'} {isEn ? 'chars · Click ↗' : '字符 · 点击全文 ↗'}
                    </text>
                  </g>

                  {/* ③ ReAct Brain & Safety Gate */}
                  <g {...clickableProps('tool_executor', isEn ? 'ReAct Brain & Tool Safety Gate' : '大脑决策与安全闸门', isStreaming)}>
                    <rect x="372" y="190" width="264" height="132" rx="11" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2" />
                    <text x="386" y="220" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-teal-title)' }}>
                      {isEn ? '③ ReAct Brain & Tool Gate' : '③ 大脑决策 & 安全闸门'}
                    </text>
                    <text x="386" y="250" fontSize="13" style={{ fill: 'var(--hd-text-body)' }}>
                      {isEn ? 'Picks next single-purpose tool' : '多轮 ReAct 挑选单职责工具'}
                    </text>
                    <text x="386" y="274" fontSize="13" style={{ fill: 'var(--hd-text-muted)' }}>
                      {isEn ? 'Validates schema, E-Stop & async' : '校验白名单、急停锁与并发派发'}
                    </text>
                    <text x="386" y="304" className="hd-mono" fontSize="11.5" fontWeight="700" style={{ fill: 'var(--hd-text-subtle)' }}>
                      {activeModelShort}
                    </text>
                  </g>

                  {/* ④ Dual-Cam Vision */}
                  <g {...clickableProps('vlm_planner', isEn ? 'Dual-Cam Vision Inspection' : '双摄视觉盘点', false)}>
                    <rect x="662" y="190" width="248" height="132" rx="11" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-purple-stroke)' }} strokeWidth="2" />
                    <text x="676" y="220" fontSize="15" fontWeight="800" style={{ fill: 'var(--hd-purple-title)' }}>
                      {isEn ? '④ Dual-Cam Inspect' : '④ 双摄视觉盘点（按需）'}
                    </text>
                    <text x="676" y="250" fontSize="13" style={{ fill: 'var(--hd-text-body)' }}>
                      {isEn ? 'Uses TOP + WRIST views only' : '仅看 TOP + WRIST 两路实拍'}
                    </text>
                    <text x="676" y="274" fontSize="13" style={{ fill: 'var(--hd-text-muted)' }}>
                      {isEn ? '3rd-person MAIN is human-only' : '第三视角 MAIN 仅限人眼观察'}
                    </text>
                    <text x="676" y="304" className="hd-mono" fontSize="11.5" fontWeight="700" style={{ fill: 'var(--hd-purple-title)' }}>
                      VLM: {activeVlmShort}
                    </text>
                  </g>

                  <line x1="346" y1="256" x2="368" y2="256" style={{ stroke: 'var(--hd-teal-stroke)' }} strokeWidth="2.4" markerEnd="url(#hdETeal)" />
                  <line x1="636" y1="244" x2="658" y2="244" style={{ stroke: 'var(--hd-purple-stroke)' }} strokeWidth="2.2" markerEnd="url(#hdEPurple)" />
                  <line x1="662" y1="270" x2="640" y2="270" style={{ stroke: 'var(--hd-purple-stroke)' }} strokeWidth="2.2" strokeDasharray="4 3" markerEnd="url(#hdEPurple)" />
                  <line x1="504" y1="322" x2="504" y2="386" style={{ stroke: 'var(--hd-amber-stroke)' }} strokeWidth="2.6" markerEnd="url(#hdEAmber)" />

                  {/* ⑤ Single-Owner 30 Hz Native VLA Runner */}
                  <rect x="86" y="390" width="824" height="126" rx="12" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="2.2" />
                  <text x="104" y="418" fontSize="15.5" fontWeight="800" style={{ fill: 'var(--hd-amber-title)' }}>
                    {isEn ? '⑤ Single-Owner 30 Hz Native VLA Runner' : '⑤ 单线程独占原生 30 Hz VLA 执行器'}
                  </text>
                  <g {...clickableProps('vla_system1', isEn ? 'Native VLA Zero-Clip Runner' : '原生 VLA 零限幅执行', activeLayer === 'system1_vla')}>
                    <rect x="104" y="432" width="494" height="70" rx="9" style={{ fill: 'var(--hd-amber-bg)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.4" />
                    <text x="118" y="458" fontSize="14" fontWeight="700" style={{ fill: 'var(--hd-amber-title)' }}>
                      {isEn ? 'Native VLA Dispatch (0 ms Torque-Drop Switch)' : '原生 VLA 零限幅执行（0 ms 不断力矩热切换）'}
                    </text>
                    <text x="118" y="484" fontSize="12.5" style={{ fill: 'var(--hd-text-muted)' }}>
                      {isEn
                        ? 'Single serial owner across all 3 sorting prompts (SmolVLA / π₀.₅ / GR00T)'
                        : '独占串口与双摄运行 3 条规范分拣指令之一（SmolVLA / π₀.₅ / GR00T）'}
                    </text>
                  </g>
                  <g {...clickableProps('early_stop_guard', isEn ? 'Auto Return-to-Rest Early Stop' : '自动回位早停监测', false)}>
                    <rect x="614" y="432" width="280" height="70" rx="9" style={{ fill: 'var(--hd-green-bg)', stroke: 'var(--hd-green-stroke)' }} strokeWidth="1.4" />
                    <text x="628" y="458" fontSize="14" fontWeight="700" style={{ fill: 'var(--hd-green-title)' }}>
                      {isEn ? `Rest Early Stop (${stopOnRestOn ? 'ON' : 'OFF'})` : `自动回位早停监测 (${stopOnRestOn ? 'ON' : 'OFF'})`}
                    </text>
                    <text x="628" y="484" fontSize="12.5" style={{ fill: 'var(--hd-text-muted)' }}>
                      {isEn ? 'Ends once arm settles steadily at Rest' : '放完零食并回到待机位停稳即收尾'}
                    </text>
                  </g>
                  <line x1="504" y1="516" x2="504" y2="576" style={{ stroke: 'var(--hd-slate-stroke)' }} strokeWidth="2.6" markerEnd="url(#hdESlate)" />

                  {/* ⑥ Zero-AI Safety Spine */}
                  <rect x="86" y="580" width="824" height="126" rx="12" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-slate-stroke)' }} strokeWidth="2.2" />
                  <text x="104" y="608" fontSize="15.5" fontWeight="800" style={{ fill: 'var(--hd-text-strong)' }}>
                    {isEn ? '⑥ Zero-AI Safety Spine (Hard Real-Time Fallback)' : '⑥ 零 AI 安全脊髓（硬实时物理兜底）'}
                  </text>
                  <g {...clickableProps('system0_retract', isEn ? '3-Waypoint Anti-Scrape Retract' : '三路点防刮板安全归位', activeLayer === 'system0_retract')}>
                    <rect x="104" y="622" width="388" height="70" rx="9" style={{ fill: 'var(--hd-slate-soft)', stroke: 'var(--hd-slate-border)' }} strokeWidth="1.4" />
                    <text x="118" y="648" fontSize="14" fontWeight="700" style={{ fill: 'var(--hd-text-strong)' }}>
                      {isEn ? '3-Waypoint Anti-Scrape Retract' : '三路点防刮板安全归位 + 肩轴栅栏'}
                    </text>
                    <text x="118" y="674" fontSize="12.5" style={{ fill: 'var(--hd-text-muted)' }}>
                      {isEn ? 'Lifts straight above white bins before parking' : '先原地抬高越过白色货盒，确认肩轴收敛再落回 Rest'}
                    </text>
                  </g>
                  <g {...clickableProps('estop_hold', isEn ? 'Hold-Position E-Stop Lock' : '毫秒级原地持位急停', activeLayer === 'estop_lock')}>
                    <rect x="508" y="622" width="386" height="70" rx="9" style={{ fill: 'var(--hd-red-bg)', stroke: 'var(--hd-red-stroke)' }} strokeWidth="1.6" />
                    <text x="522" y="648" fontSize="14" fontWeight="700" style={{ fill: 'var(--hd-red-title)' }}>
                      {isEn ? 'SIGUSR1 Hold-Position E-Stop (<1 ms)' : 'SIGUSR1 毫秒级原地持位急停 (<1 ms)'}
                    </text>
                    <text x="522" y="674" fontSize="12.5" style={{ fill: 'var(--hd-text-muted)' }}>
                      {isEn ? 'Locks mid-air; torque-off only on Disconnect / Unload' : '空中锁死防砸桌；断连或关页时安全归位并广播卸力'}
                    </text>
                  </g>

                  {/* Left Feedback Bus */}
                  <path d="M 86 644 L 34 644 L 34 256 L 82 256" fill="none" style={{ stroke: 'var(--hd-blue-stroke)' }} strokeWidth="2.4" strokeDasharray="6 4" markerEnd="url(#hdEBlue)" />
                  <line x1="86" y1="454" x2="34" y2="454" style={{ stroke: 'var(--hd-blue-stroke)' }} strokeWidth="2.4" strokeDasharray="6 4" />
                  <g transform="translate(26, 456) rotate(-90)">
                    <rect x="-108" y="-12" width="216" height="24" rx="7" style={{ fill: 'var(--hd-pill-blue)', stroke: 'var(--hd-blue-stroke)' }} strokeWidth="1.4" />
                    <text x="0" y="5" textAnchor="middle" fontSize="12.5" fontWeight="700" style={{ fill: 'var(--hd-blue-title)' }}>
                      {isEn ? 'Real Results & State Feedback' : '真实结果与状态回流'}
                    </text>
                  </g>

                  {/* Right Zero-LLM Fast Lane */}
                  <path d="M 910 90 L 976 90 L 976 644 L 914 644" fill="none" style={{ stroke: 'var(--hd-amber-stroke)' }} strokeWidth="3" markerEnd="url(#hdEAmber)" />
                  <line x1="976" y1="454" x2="914" y2="454" style={{ stroke: 'var(--hd-amber-stroke)' }} strokeWidth="3" markerEnd="url(#hdEAmber)" />
                  <g transform="translate(978, 356) rotate(90)">
                    <rect x="-118" y="-13" width="236" height="26" rx="7" style={{ fill: 'var(--hd-pill-amber)', stroke: 'var(--hd-amber-stroke)' }} strokeWidth="1.5" />
                    <text x="0" y="5" textAnchor="middle" fontSize="12.5" fontWeight="800" style={{ fill: 'var(--hd-amber-title)' }}>
                      {isEn ? 'Zero-LLM Fast Lane (Direct / E-Stop)' : '零大模型快车道（直抓 / 急停）'}
                    </text>
                  </g>

                  {/* Bottom Support Bar (2 Clickable Infra Cards + Version Strip) */}
                  <rect x="32" y="738" width="976" height="96" rx="12" style={{ fill: 'var(--hd-slate-soft)', stroke: 'var(--hd-canvas-stroke)' }} strokeWidth="1.5" />
                  <g {...clickableProps('trace_ledger', 'DebugTraceLedger', false)}>
                    <rect x="48" y="750" width="462" height="40" rx="8" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-slate-border)' }} strokeWidth="1.2" />
                    <text x="62" y="775" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-text-strong)' }}>
                      {isEn ? '📋 DebugTraceLedger · Redacted Audit Trail ↗' : '📋 DebugTraceLedger · 全链路脱敏交互日志追踪 ↗'}
                    </text>
                  </g>
                  <g {...clickableProps('api_key_vault', 'API Key Vault', false)}>
                    <rect x="530" y="750" width="462" height="40" rx="8" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-slate-border)' }} strokeWidth="1.2" />
                    <text x="544" y="775" fontSize="13" fontWeight="700" style={{ fill: 'var(--hd-text-strong)' }}>
                      {isEn ? '🔐 Isolated API Key Vault · .api.key (0600, Zero Git) ↗' : '🔐 本地 API 密钥隔离库 · .api.key (0600 绝不入库) ↗'}
                    </text>
                  </g>
                  <rect x="48" y="798" width="944" height="26" rx="6" style={{ fill: 'var(--hd-card-bg)', stroke: 'var(--hd-canvas-stroke)' }} strokeWidth="1" />
                  <text x="60" y="815" className="hd-mono" fontSize="12" fontWeight="700" style={{ fill: 'var(--hd-teal-title)' }}>
                    {isEn
                      ? 'Baseline: Alice Sorting Factory Harness v2.0.2 · 3D Factory Mode + Naive Mode + Embodied System-2 ReAct'
                      : '基线版本：Alice Sorting Factory Harness v2.0.2 · 3D 车间 + 实时语音 + 具身 System-2 ReAct'}
                  </text>
                </svg>
              </div>

              <div className="eng-flow-legend">
                <span className="eng-legend-item">
                  <i className="eng-legend-swatch sw-prompt" />{' '}
                  {isEn ? 'System 2 · Minimalist ReAct & ★ System Prompt' : 'System 2 · 极简 ReAct & ★ System Prompt'}
                </span>
                <span className="eng-legend-item">
                  <i className="eng-legend-swatch sw-s1" />{' '}
                  {isEn ? 'System 1 · Native 30Hz Zero-Clip VLA' : 'System 1 · 原生 30Hz 零限幅 VLA'}
                </span>
                <span className="eng-legend-item">
                  <i className="eng-legend-swatch sw-s0" />{' '}
                  {isEn ? 'System 0 · 3-WP Retract & SIGUSR1 E-Stop' : 'System 0 · 3 路点防刮板 & SIGUSR1 急停'}
                </span>
                <span className="eng-legend-item">
                  <i className="eng-legend-swatch sw-ext" />{' '}
                  {isEn ? 'External · 3D Factory / Naive Mode / Direct Bus / Key Vault' : '外围层 · 3D 工厂模式 / 朴素模式 / 直控总线 / 密钥库'}
                </span>
                <span className="eng-legend-item">
                  <i className="eng-legend-swatch sw-cycle" />{' '}
                  {isEn ? 'Dashed Multi-Round Observation Loop' : '虚线多轮真实观测回流'}
                </span>
              </div>
            </>
          )}
        </section>

        {/* Registered Tools Accordion */}
        <section className="eng-card">
          <div className="eng-card-hd">
            <span>
              {isEn
                ? `Registered Tools (${inspect?.tools.length ?? 5} total · 4 single-purpose physical/vision tools + 1 silent stage tool)`
                : `注册工具列表（${inspect?.tools.length ?? 5} 个 · 4 个单职责物理/视觉核心工具 + 1 个静默舞台工具）`}
            </span>
            <span className="eng-mono-muted">
              {isEn ? 'System 2 · ToolExecutor Non-Blocking Gate' : 'System 2 · ToolExecutor 非阻塞执行闸门'}
            </span>
          </div>
          <div className="eng-tools-accordion">
            {(inspect?.tools ?? []).map((t) => {
              const open = Boolean(expandedTools[t.name])
              return (
                <div key={t.name} className="eng-tool-spec-item">
                  <button
                    type="button"
                    className="eng-tool-spec-hd"
                    aria-expanded={open}
                    onClick={() => setExpandedTools((prev) => ({ ...prev, [t.name]: !prev[t.name] }))}
                  >
                    <div className="eng-tool-spec-left">
                      <strong>
                        {open ? '▾' : '▸'} {t.name}
                      </strong>
                      <span className="eng-tool-spec-desc">{t.description}</span>
                    </div>
                    <div className="eng-tool-spec-badges">
                      {t.mutating && <span className="eng-pill warn">mutating</span>}
                      {t.requires_estop_clear && <span className="eng-pill err">{isEn ? 'E-Stop Gate' : 'E-Stop 门禁'}</span>}
                      {t.silent && <span className="eng-pill neutral">silent</span>}
                    </div>
                  </button>
                  {open && <pre className="eng-code-block compact">{JSON.stringify(t.parameters, null, 2)}</pre>}
                </div>
              )
            })}
          </div>
        </section>

        {/* Canonical Contracts & Minimalist Physical Invariants */}
        <section className="eng-card">
          <div className="eng-card-hd">
            <span>
              {isEn
                ? 'Minimalist 3-Primitive Contracts · Canonical English VLA Prompts · System 0 Retract Parameters'
                : '极简 3 原语契约 · VLA 规范英文指令 · System 0 防刮板参数'}
            </span>
            <span className="eng-mono-muted">{inspect?.world_snapshot.task_protocol ?? 'dual-snack-sorting-sort-v1'}</span>
          </div>
          {inspect && (
            <div className="eng-contract-body">
              <div className="eng-kv-group">
                <h4>{isEn ? 'System 2 Brain & Dual Robot-View VLM' : 'System 2 大脑与双机器人视角 VLM'}</h4>
                <div className="eng-kv-row">
                  <span>{isEn ? 'Chat & Reasoning LLM' : '对话与推理 LLM'}</span>
                  <code>
                    {inspect.active_api.provider} / {inspect.active_api.model} ({inspect.active_api.api_mode} · effort={inspect.active_api.reasoning_effort})
                  </code>
                </div>
                <div className="eng-kv-row">
                  <span>{isEn ? 'Dual Robot-View VLM' : '双机器人视角 VLM'}</span>
                  <code>
                    {inspect.vlm_api.backend} / {inspect.vlm_api.model}
                    {isEn ? ' (TOP + WRIST only · no MAIN)' : '（仅 TOP + WRIST · 不含 MAIN）'}
                  </code>
                </div>
                <div className="eng-kv-row">
                  <span>{isEn ? 'ReAct & Passthrough' : 'ReAct 与原生透传'}</span>
                  <code>
                    ≤{maxRounds} {isEn ? 'rounds' : '轮'} · {inspect.safety_contracts.react_engine?.single_purpose_tools ?? 4}{' '}
                    {isEn ? 'atomic tools' : '个单职责工具'} · {isEn ? 'cap' : '上限'} {maxDurS}s · stop_on_rest={String(stopOnRestOn)}
                  </code>
                </div>
              </div>

              <div className="eng-kv-group">
                <h4>
                  {isEn
                    ? '3 Whitelisted Canonical English Prompts (System 2 → System 1)'
                    : '3 条白名单规范英文指令（System 2 → System 1）'}
                </h4>
                {inspect.canonical_tasks.map((task) => (
                  <div key={task.sku_id} className="eng-canonical-row">
                    <strong>
                      {isEn ? `${task.sku_id} (${task.bin})` : `${task.name_zh} (${task.bin_label_zh})`}
                    </strong>
                    <code>{task.canonical_instruction}</code>
                  </div>
                ))}
              </div>

              <div className="eng-kv-group">
                <h4>{isEn ? 'System 0 Zero-Drop Anti-Scrape Contract' : 'System 0 零掉臂防刮板契约'}</h4>
                <div className="eng-kv-row">
                  <span>{isEn ? 'Measured Rest Pose' : '实测 Rest Pose'}</span>
                  <code>[{inspect.safety_contracts.rest_pose_deg.join(', ')}]</code>
                </div>
                <div className="eng-kv-row">
                  <span>{isEn ? '3-Waypoint Path' : '3 路点轨迹'}</span>
                  <code>{(inspect.safety_contracts.retract_waypoints ?? []).join(' → ')}</code>
                </div>
                <div className="eng-kv-row">
                  <span>{isEn ? 'Slew / Control Rate' : '限速 / 控频'}</span>
                  <code>
                    ≤ {inspect.safety_contracts.max_step_deg_per_tick}°/tick @ {inspect.safety_contracts.control_hz} Hz
                  </code>
                </div>
                <div className="eng-kv-row">
                  <span>{isEn ? 'Hold-Position E-Stop' : '持位急停'}</span>
                  <code>{inspect.safety_contracts.estop_mode}</code>
                </div>
                {inspect.safety_contracts.hot_switch && (
                  <div className="eng-kv-row">
                    <span>{isEn ? 'Bidirectional Hot-Switch' : '双向热切换'}</span>
                    <code>{inspect.safety_contracts.hot_switch}</code>
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      </div>

      {/* Interactive Node & System Prompt Detail Modal */}
      {modalNode && (
        <div
          className="eng-modal-backdrop"
          role="presentation"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setModalNodeId(null)
          }}
        >
          <div
            className="eng-modal eng-node-modal"
            role="dialog"
            aria-modal="true"
            aria-label={`${modalNode.title}`}
          >
            <div className="eng-modal-hd">
              <div className="eng-node-modal-title-wrap">
                <span className={`eng-node-layer-pill layer-${modalNode.layer}`}>
                  {modalNode.badge} · {modalNode.layerLabel}
                </span>
                <h3>{modalNode.title}</h3>
              </div>
              <button
                type="button"
                className="eng-icon-btn"
                aria-label={isEn ? 'Close node details' : '关闭节点详情弹窗'}
                onClick={() => setModalNodeId(null)}
              >
                ✕
              </button>
            </div>

            <div className="eng-modal-body eng-node-modal-body">
              <div className="eng-node-meta-bar">
                <span>
                  {isEn ? 'Source:' : '代码入口：'} <code className="eng-code-chip">{modalNode.file}</code>
                </span>
                {isNodeLive(modalNode.id) && <span className="eng-pill ok">{isEn ? '● ACTIVE NOW' : '● 当前运行活跃'}</span>}
              </div>

              <p className="eng-node-modal-summary">{modalNode.summary}</p>

              {modalNode.id === 'system_prompt' && inspect && (
                <div className="eng-prompt-modal-panel">
                  <div className="eng-prompt-toolbar">
                    <div className="eng-prompt-badges">
                      <span className="eng-pill ok">
                        {inspect.system_prompt_chars} {isEn ? 'chars' : '字符'}
                      </span>
                      <span className="eng-pill neutral">
                        {isEn ? 'Language' : '语言锁'}: {inspect.language}
                      </span>
                      <span className="eng-pill neutral">
                        {isEn ? 'SHA' : '指纹'}: {inspect.fingerprint}
                      </span>
                      <span className="eng-pill neutral">
                        {isEn ? 'Target' : '目标'}: {inspect.target}
                      </span>
                    </div>
                    <div className="eng-prompt-actions">
                      <button type="button" className="eng-btn" disabled={loading} onClick={() => void refresh()}>
                        {loading ? (isEn ? 'Refreshing…' : '刷新中…') : isEn ? 'Resample' : '重新采样'}
                      </button>
                      <button type="button" className="eng-btn primary" onClick={() => void copyPrompt()}>
                        {copiedPrompt ? (isEn ? 'Copied ✓' : '已复制 ✓') : isEn ? 'Copy Full System Prompt' : '复制完整 System Prompt'}
                      </button>
                    </div>
                  </div>
                  <pre className="eng-code-block eng-prompt-modal-pre">{inspect.system_prompt}</pre>
                </div>
              )}

              {modalNode.id === 'tools_schema' && inspect && (
                <div className="eng-modal-tools-list">
                  <h4>
                    {isEn
                      ? `${inspect.tools.length} Tool Schemas Injected into System 2 (Click to expand)`
                      : `已注入模型的 ${inspect.tools.length} 个工具 Schema（点击展开）`}
                  </h4>
                  {inspect.tools.map((t) => {
                    const open = Boolean(modalExpandedTools[t.name])
                    return (
                      <div key={t.name} className="eng-tool-spec-item">
                        <button
                          type="button"
                          className="eng-tool-spec-hd"
                          aria-expanded={open}
                          onClick={() => setModalExpandedTools((prev) => ({ ...prev, [t.name]: !prev[t.name] }))}
                        >
                          <div className="eng-tool-spec-left">
                            <strong>
                              {open ? '▾' : '▸'} {t.name}
                            </strong>
                            <span className="eng-tool-spec-desc">{t.description}</span>
                          </div>
                          <div className="eng-tool-spec-badges">
                            {t.mutating && <span className="eng-pill warn">mutating</span>}
                            {t.requires_estop_clear && (
                              <span className="eng-pill err">{isEn ? 'E-Stop Gate' : 'E-Stop 门禁'}</span>
                            )}
                          </div>
                        </button>
                        {open && <pre className="eng-code-block compact">{JSON.stringify(t.parameters, null, 2)}</pre>}
                      </div>
                    )
                  })}
                </div>
              )}

              {inspect && modalNode.id === 'world_snapshot' && (
                <div className="eng-node-runtime-box">
                  <h4>{isEn ? 'Live WorldSnapshot JSON (Injected)' : '实时 WorldSnapshot JSON（当前注入值）'}</h4>
                  <pre className="eng-code-block compact">{JSON.stringify(inspect.world_snapshot, null, 2)}</pre>
                </div>
              )}

              <div className="eng-node-spec-sections">
                <div className="eng-node-spec-block">
                  <h4>{isEn ? 'Inputs' : '输入来源'}</h4>
                  <ul>
                    {modalNode.inputs.map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                </div>
                <div className="eng-node-spec-block">
                  <h4>{isEn ? 'Core Orchestration & Safety Contracts' : '核心编排逻辑与安全契约'}</h4>
                  <ul>
                    {modalNode.mechanics.map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                </div>
                <div className="eng-node-spec-block">
                  <h4>{isEn ? 'Outputs & Downstream Routing' : '输出与下游流向'}</h4>
                  <ul>
                    {modalNode.outputs.map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>

            <div className="eng-modal-ft eng-node-modal-ft">
              <div className="eng-node-modal-nav">
                <button
                  type="button"
                  className="eng-btn"
                  disabled={modalNodeIdx <= 0}
                  onClick={() => {
                    if (modalNodeIdx > 0) setModalNodeId(FLOW_NODE_SPECS[modalNodeIdx - 1].id)
                  }}
                >
                  {isEn ? '← Previous' : '← 上一节点'}
                </button>
                <button
                  type="button"
                  className="eng-btn"
                  disabled={modalNodeIdx < 0 || modalNodeIdx >= FLOW_NODE_SPECS.length - 1}
                  onClick={() => {
                    if (modalNodeIdx >= 0 && modalNodeIdx < FLOW_NODE_SPECS.length - 1) {
                      setModalNodeId(FLOW_NODE_SPECS[modalNodeIdx + 1].id)
                    }
                  }}
                >
                  {isEn ? 'Next →' : '下一节点 →'}
                </button>
                {modalNode.id !== 'system_prompt' && (
                  <button type="button" className="eng-btn" onClick={() => setModalNodeId('system_prompt')}>
                    {isEn ? '★ Jump to System Prompt' : '★ 跳转 System Prompt'}
                  </button>
                )}
              </div>
              <button type="button" className="eng-btn primary" onClick={() => setModalNodeId(null)}>
                {isEn ? 'Close (Esc)' : '关闭 (Esc)'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
