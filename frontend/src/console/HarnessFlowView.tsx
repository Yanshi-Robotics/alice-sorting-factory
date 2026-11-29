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
    title: 'Chatbot & 零 LLM 真机直控入口 (S0_ENTRY)',
    layer: 'entry',
    layerLabel: '外部接入层 · 双通道入口与启动门禁',
    file: 'frontend/src/console/EngineeringConsole.tsx + backend/app/api/vla.py',
    summary: '提供「零 LLM 真机直控条」（直抓果仁/南瓜/麻花、↩回Rest、⏸暂停持位、🔍双摄扫描、🛑急停）与自然语言对话框双入口，启动门禁支持切换 VLM/AI 模型并自动同步 config.yaml。',
    inputs: [
      'POST /api/config/check + PUT /api/settings + POST /api/vla/connect（支持切换 VLM 模型的启动门禁）',
      '零 LLM 直控 REST：POST /api/vla/sort · POST /api/vla/return-to-rest · POST /api/vla/cancel · POST /api/vlm/inspect',
      '自然语言对话：POST /api/chat/stream（自动抢占旧轮次） · 特权急停：POST /api/estop（<1 ms）',
    ],
    mechanics: [
      '确定性操作不再绕道大模型：点击 ↩ 回 Rest、⏸ 暂停持位或单品直抓直接调用 REST 并在 <35 ms 内热切换底层 Actor。',
      '三摄画面走单一二进制 WebSocket (/ws/cameras)，断连时立刻关闭全部通道与 V4L2 句柄（零 EBUSY 残留）。',
    ],
    outputs: ['急停 / 直控 REST → 右侧零 LLM 快车道 (<35 ms)', '自然语言指令 → 进入极简 ReAct S1_REASON'],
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
    title: '4 大单职责原子工具 Schema 契约',
    layer: 's2',
    layerLabel: 'System 2 · 注册工具说明书（严守单一职责）',
    file: 'core-harness/factory_harness/prompt_compiler.py + backend/app/domains/factory/domain.py',
    summary: '彻底移除隐藏 checkpoint_vlm 嵌套回调，每个工具只做一件事并如实返回物理/视觉观测。',
    inputs: ['build_localized_tool_definitions()', 'so101-sort-en3.json 单源 SKU 枚举（guoren / nangua / mahua）'],
    mechanics: [
      'T1 get_arm_pose_status()：<2 ms 只读读取 6 关节角与 in_rest_envelope。',
      'T2 inspect_sorting_station(reason?)：TOP+WRIST 双摄 VLM 盘点绿垫、三仓与未知异物（严禁 MAIN）。',
      'T3 execute_vla_pick_and_place(sku_id, max_duration_s=20.0)：跑一次原生 30Hz 零限幅 LeRobot VLA 并返回耗时、Hz、stop_reason 与最终关节角。',
      'T4 return_arm_to_rest(reason?)：抢占当前动作并通过 3 路点防刮板 + 肩轴收敛栅栏归位 Rest。',
    ],
    outputs: ['注入 ReAct S1_REASON 供模型自主多轮组合调用'],
  },
  {
    id: 'system_prompt',
    badge: '3C',
    title: '极简实时 System Prompt（核心产物）',
    layer: 'prompt',
    layerLabel: 'System 2 · Core-Harness Prompt 编译器',
    file: 'core-harness/factory_harness/prompt_compiler.py',
    summary: '砍掉冗长官僚条款后压缩至 ~500 字以内：聚焦 Alice 角色、三仓映射、TOP+WRIST 视角红线、真机实调原则与实时工位快照。',
    inputs: ['3A WorldSnapshot（每轮实时刷新）', '3B 4 大单职责原子工具契约', '语言双锁'],
    mechanics: [
      '严禁空口假装执行：必须调用真实工具并依据工具返回值汇报。',
      '看不清台面或抓放后需要确认结果时显式调用 inspect_sorting_station；机械臂偏离 Rest 可能遮挡 TOP 时先调 return_arm_to_rest。',
      '零 10s 切片 / X1–X7 / checkpoint_vlm 历史包袱，保持最高指令信噪比。',
    ],
    outputs: ['CompiledPromptBundle（完整 instructions + tools + SHA-256 指纹）'],
  },
  {
    id: 'llm_round1',
    badge: 'S1',
    title: 'ReAct S1 · REASON（标准多轮 Tool-Calling 中枢）',
    layer: 'llm',
    layerLabel: 'ReAct 核心态 · System 2 VLM/LLM Agent',
    file: 'backend/app/core/conversation_hub.py + providers/llm/openai_compat.py',
    summary: '教科书级标准 Tool-Calling 循环（上限 8 轮）：每轮结合上一轮真实物理/视觉 role="tool" 观测自主决策调用工具或自然收敛回复。',
    inputs: ['每轮刷新后的极简 System Prompt', '历史对话 + 本轮累计 assistant(tool_calls) 与 role=tool 真实观测'],
    mechanics: [
      '支持 OpenAI /v1/responses、DeepSeek Chat Completions、Gemini 与本机 Ollama，支持在门禁和控制台一键切换模型。',
      '彻底移除 MAX_PICKS_PER_SKU_TURN=2 硬拦截、X1–X7 状态机与伪造用户消息的 posture_guardrail。',
      '拿到真实观测确认完成后不再发 tool_call，直接流式输出简洁口语汇报。',
    ],
    outputs: ['有 tool_call → 进入 S2 ToolExecutor', '无 tool_call → 自然完成退出'],
  },
  {
    id: 'tool_executor',
    badge: 'S2',
    title: 'ReAct S2 · ToolExecutor 非阻塞安全闸门',
    layer: 'tool',
    layerLabel: 'ReAct 派发态 · 单一安全执行闸门',
    file: 'backend/app/core/tool_executor.py',
    summary: '保留 Pydantic/Schema 强校验、E-Stop 互锁门禁与精确 call_id 去重/并发合并；已彻底移除 3 秒语义去重窗口，避免连续抓同 SKU 被静默吞单。',
    inputs: ['S1_REASON 发出的 function_call（T1 / T2 / T3 / T4）'],
    mechanics: [
      'Pydantic extra="forbid" 严格校验；estop_latched=True 时无条件拦截 T3/T4 运动调用。',
      '叶锁仅覆盖纳秒级内存字典操作，慢速 VLM / VLA 期间绝不阻塞并行安全工具。',
      '同 call_id 精确去重；不同 call_id 连续调用同一 SKU 100% 放行。',
    ],
    outputs: ['分发至 S3 四大单职责工具处理器执行真实硬件/双摄动作'],
  },
  {
    id: 'vlm_planner',
    badge: 'T2',
    title: '注册工具 T2 · inspect_sorting_station（双摄 VLM）',
    layer: 's2',
    layerLabel: 'ReAct S3 工具 · 双机器人视角感知',
    file: 'backend/app/providers/vision/vlm_inspector.py + domains/factory/domain.py',
    summary: '仅抓取 TOP 俯视 + WRIST 腕部两路机器人实拍帧（严格排除人类观察用的 MAIN），结构化盘点绿垫 3 类零食、三仓计数与未知异物。',
    inputs: ['TOP (/dev/shm 原子帧或 V4L2) + WRIST (/dev/shm 原子帧, already_oriented=True 防双重翻转)'],
    mechanics: [
      '由 System 2 显式调用或操作员点击直控栏「🔍 双摄扫描」触发，不再暗中嵌套在 VLA 工具内部。',
      '自动附带 arm_in_rest_envelope 与遮挡提示，帮助 Agent 决定是否先回 Rest 再复检。',
    ],
    outputs: ['结构化库存 JSON 回传 S4_OBSERVE 或直控面板'],
  },
  {
    id: 'llm_round2',
    badge: 'S4',
    title: 'ReAct S4 · OBSERVE 真实观测回流',
    layer: 'llm',
    layerLabel: 'ReAct 观测态 & 终态收敛',
    file: 'backend/app/core/conversation_hub.py',
    summary: '将 T1–T4 返回的真实关节角、耗时、stop_reason 与双摄库存原样封装为 role="tool" 送回 S1_REASON，无任何隐藏状态改写。',
    inputs: ['T1–T4 返回的真实结构化字典（自动剥离前端内部表情元组）'],
    mechanics: [
      '清晰收敛路径：无 tool_call 正常结束、回 Rest 结束、达 8 轮上限收尾、新指令/暂停热抢占或 SIGUSR1 急停硬中断。',
      '每轮步骤耗时、工具明细与完整 CoT 实时推送前端气泡并持久化写入 DebugTraceLedger。',
    ],
    outputs: ['继续下一轮 S1_REASON，或输出最终口语汇报并干净退出循环'],
  },
  {
    id: 'vla_system1',
    badge: 'T3',
    title: 'System 1 · SmolVLA 原生 30Hz 零限幅透传 Actor',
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

interface HarnessFlowViewProps {
  activeLayer: string
  isStreaming: boolean
  refreshKey?: string
}

export function HarnessFlowView({ activeLayer, isStreaming, refreshKey }: HarnessFlowViewProps) {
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

  const modalNode = modalNodeId ? FLOW_NODE_SPECS.find((n) => n.id === modalNodeId) ?? null : null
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
  const promptCharsLine = inspect ? `${inspect.system_prompt_chars} 字符 · 指纹 ${inspect.fingerprint}` : '实时编译加载中…'
  const maxDurS = inspect?.safety_contracts.max_duration_s ?? 20
  const stopOnRestOn = inspect?.safety_contracts.stop_on_rest ?? true
  const maxRounds = inspect?.safety_contracts.react_engine?.max_rounds ?? 8
  const snapLine1 = inspect
    ? `${inspect.world_snapshot.robot_backend} · ${inspect.world_snapshot.worker_state}`
    : 'lerobot-rollout · 真机状态'
  const snapLine2 = inspect
    ? `Rest:${inspect.world_snapshot.arm_in_rest_envelope !== false ? '在位' : '偏离'} · 急停:${inspect.world_snapshot.estop_latched ? 'LOCK' : 'OK'}`
    : '6 关节 + Rest 包络 + 双摄库存'

  const renderEdgePill = (
    cx: number,
    cy: number,
    text: string,
    w: number,
    tone: 'main' | 's0' | 'prompt' | 'cycle' = 'main',
  ) => (
    <g className={`flow-edge-pill tone-${tone}`}>
      <rect x={cx - w / 2} y={cy - 10} width={w} height={20} rx={10} className="flow-edge-pill-bg" />
      <text x={cx} y={cy + 3.5} textAnchor="middle" className={`flow-edge-pill-text tone-${tone}`}>
        {text}
      </text>
    </g>
  )

  const renderLaneHeaderPill = (x: number, y: number, w: number, text: string, tone: 'ext' | 's2' | 's1' | 's0') => (
    <g className={`flow-lane-pill tone-${tone}`}>
      <rect x={x} y={y} width={w} height={24} rx={12} className="flow-lane-pill-bg" />
      <text x={x + 12} y={y + 16} className="flow-lane-pill-text">
        {text}
      </text>
    </g>
  )

  const renderCustomCard = (
    targetNodeId: string,
    x: number,
    y: number,
    w: number,
    h: number,
    badge: string,
    badgeW: number,
    hint: string,
    title: string,
    lines: string[],
    className: string,
    opts?: { compact?: boolean; hero?: boolean },
  ) => {
    const isHero = Boolean(opts?.hero)
    const isCompact = Boolean(opts?.compact)
    const titleY = isHero ? y + 48 : isCompact ? y + 39 : y + 45
    const firstLineY = isHero ? y + 70 : isCompact ? y + 55 : y + 64
    const lineGap = isCompact ? 15 : 18

    return (
      <g
        role="button"
        tabIndex={0}
        aria-label={`${title} — 点击查看详情`}
        className={`flow-node ${className}`}
        style={{ cursor: 'pointer' }}
        onClick={() => setModalNodeId(targetNodeId)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            setModalNodeId(targetNodeId)
          }
        }}
      >
        <rect x={x} y={y} width={w} height={h} rx={isHero ? 14 : 11} className="flow-node-box" />
        <rect x={x + 10} y={y + 8} width={badgeW} height={19} rx={9.5} className="flow-node-badge-bg" />
        <text x={x + 10 + badgeW / 2} y={y + 21} textAnchor="middle" className="flow-node-badge-text">
          {badge}
        </text>
        {hint && (
          <text x={x + w - 10} y={y + 21} textAnchor="end" className="flow-node-hint">
            {hint}
          </text>
        )}
        <text x={x + 11} y={titleY} className={`flow-node-title ${isHero ? 'hero' : ''}`}>
          {title}
        </text>
        {lines.map((ln, idx) => (
          <text key={idx} x={x + 11} y={firstLineY + idx * lineGap} className="flow-node-sub">
            {ln}
          </text>
        ))}
      </g>
    )
  }

  const renderSvgNode = (
    id: string,
    x: number,
    y: number,
    w: number,
    h: number,
    title: string,
    lines: string[],
    opts?: { heroPrompt?: boolean; compact?: boolean },
  ) => {
    const spec = FLOW_NODE_SPECS.find((n) => n.id === id)!
    const selected = modalNodeId === id
    const live = isNodeLive(id)
    const isHero = Boolean(opts?.heroPrompt)
    const isCompact = Boolean(opts?.compact)
    const badgeW = isHero ? 168 : spec.badge.length >= 2 ? 34 : 26
    const titleY = isHero ? y + 52 : isCompact ? y + 40 : y + 46
    const firstLineY = isHero ? y + 76 : isCompact ? y + 57 : y + 64
    const lineGap = isHero ? 20 : 17

    return (
      <g
        key={id}
        role="button"
        tabIndex={0}
        data-node-id={id}
        aria-label={`${title} — 点击弹窗查看详情`}
        className={`flow-node layer-${spec.layer} ${isHero ? 'is-hero-prompt' : ''} ${selected ? 'selected' : ''} ${live ? 'live' : ''}`}
        onClick={() => setModalNodeId(id)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            setModalNodeId(id)
          }
        }}
        style={{ cursor: 'pointer' }}
      >
        <rect x={x} y={y} width={w} height={h} rx={isHero ? 14 : 11} ry={isHero ? 14 : 11} className="flow-node-box" />
        <rect x={x + 11} y={y + 9} width={badgeW} height={19} rx={9.5} className="flow-node-badge-bg" />
        <text x={x + 11 + badgeW / 2} y={y + 22} textAnchor="middle" className="flow-node-badge-text">
          {isHero ? '★ 3C · LIVE SYSTEM PROMPT' : spec.badge}
        </text>
        <text x={x + w - 11} y={y + 22} textAnchor="end" className="flow-node-hint">
          {isHero ? '点击弹窗全文 ↗' : '详情 ↗'}
        </text>
        <text x={x + 12} y={titleY} className={`flow-node-title ${isHero ? 'hero' : ''}`}>
          {title}
        </text>
        {lines.map((ln, idx) => (
          <text key={idx} x={x + 12} y={firstLineY + idx * lineGap} className="flow-node-sub">
            {ln}
          </text>
        ))}
        {isHero && (
          <g>
            <rect x={x + 12} y={y + h - 36} width={w - 24} height={25} rx={12.5} className="flow-prompt-cta-bg" />
            <text x={x + w / 2} y={y + h - 19.5} textAnchor="middle" className="flow-prompt-cta-text">
              查看实时极简 System Prompt（{inspect?.system_prompt_chars ?? '—'} 字符 · 支持复制）
            </text>
          </g>
        )}
      </g>
    )
  }

  return (
    <div className="eng-subpage eng-flow-page">
      <div className="eng-flow-container">
        <header className="eng-flow-hero">
          <div className="eng-flow-eyebrow">ALICE SORTING FACTORY v1.3.0 · MINIMALIST 3-PRIMITIVE HARNESS × NATIVE LEROBOT 0.6.1</div>
          <h2>极简三层具身架构 + 独立 ReAct 闭环状态机全景图（原生零限幅版）</h2>
          <p className="eng-flow-hero-desc">
            按从简到深分三张图完整呈现重构后的极简体系：<strong>① 三层总览图</strong>（Chatbot/直控外壳 → System 2 极简 ReAct → System 1 原生零限幅 VLA → System 0 3 路点防刮板） →{' '}
            <strong>② 独立《ReAct 具身闭环状态机 &amp; 4 大单职责工具调用图》</strong>（去官僚化 ≤{maxRounds} 轮闭环 + 零隐式嵌套） →{' '}
            <strong>③ 完整 16 节点 Harness 工程与并发安全图</strong>。点击任意节点均可查看实时编译快照与源码契约。
          </p>
          <div className="eng-flow-hero-pills">
            {inspect && <span className="eng-pill neutral">Prompt 指纹: {inspect.fingerprint}</span>}
            {inspect && (
              <span className="eng-pill ok">
                System 2 大脑 &amp; VLM: {inspect.active_api.provider.toUpperCase()} · {inspect.active_api.model}
              </span>
            )}
            <span className="eng-pill ok">
              VLA 透传: 原生零限幅 · 上限 {maxDurS}s · 回位早停 {stopOnRestOn ? 'ON' : 'OFF'}
            </span>
            <span className="eng-pill neutral">
              当前活动层: {activeLayer}
              {isStreaming ? ' · REACT RUNNING' : ''}
            </span>
            <button type="button" className="eng-btn primary" disabled={loading} onClick={() => void refresh()}>
              {loading ? '刷新中…' : '刷新实时编译快照'}
            </button>
          </div>
        </header>

        {loadError && <div className="eng-modal-feedback err">{loadError}</div>}

        {/* ── DIAGRAM 1: 3-Tier Conceptual Overview (Updated for v1.3.0 Minimalist Native Passthrough) ── */}
        <section className="eng-card eng-flow-graph-card">
          <div className="eng-card-hd">
            <span>① 三层具身总览图（Chatbot &amp; 直控外壳 → System 2 极简 ReAct → System 1 原生 VLA → System 0 防刮板脊髓）</span>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <a href="#react-fsm-graph" className="eng-mini-btn" style={{ textDecoration: 'none' }}>
                ↓ 跳至图 ② ReAct 状态机专图
              </a>
              <button type="button" className="eng-mini-btn active" onClick={() => setModalNodeId('system_prompt')}>
                ★ 查看实时 System Prompt ({inspect?.system_prompt_chars ?? '—'} 字符)
              </button>
            </div>
          </div>

          <div className="eng-flow-svg-wrap">
            <svg
              viewBox="0 0 1120 336"
              className="eng-flow-svg simplified"
              role="img"
              aria-label="Chatbot 与 System 2 / System 1 / System 0 极简三层具身架构总览图"
            >
              <defs>
                <marker id="simArrowMain" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" className="flow-arrow-head" />
                </marker>
                <marker id="simArrowS0" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" className="flow-arrow-head-s0" />
                </marker>
                <marker id="simArrowCycle" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" className="flow-arrow-head-cycle" />
                </marker>
              </defs>

              <g className="flow-edges">
                <path
                  d="M 995 48 L 995 18 L 404 18 L 404 46"
                  className="flow-edge edge-cycle"
                  strokeDasharray="6 4"
                  markerEnd="url(#simArrowCycle)"
                />
                <path d="M 224 143 L 284 143" className="flow-edge" markerEnd="url(#simArrowMain)" />
                <path d="M 522 143 L 594 143" className="flow-edge" markerEnd="url(#simArrowMain)" />
                <path d="M 828 143 L 892 143" className="flow-edge edge-s0" markerEnd="url(#simArrowS0)" />
                <path
                  d="M 124 238 L 124 300 L 995 300 L 995 240"
                  className="flow-edge edge-s0"
                  markerEnd="url(#simArrowS0)"
                />
                <path
                  d="M 712 300 L 712 240"
                  className="flow-edge edge-s0"
                  markerEnd="url(#simArrowS0)"
                />
              </g>

              <g className="flow-edge-labels">
                {renderEdgePill(700, 18, '闭环观测：真实关节角 / 结束原因 / 双摄 VLM → System 2 决策下一轮或回 Rest', 406, 'cycle')}
                {renderEdgePill(255, 118, '自然语言', 62, 'main')}
                {renderEdgePill(559, 118, '原生透传', 64, 'prompt')}
                {renderEdgePill(861, 118, '3 路点回位', 68, 's0')}
                {renderEdgePill(455, 300, '🛑/⚡ 零 LLM 直通总线：急停 <1ms SIGUSR1 · 直抓 / ↩回Rest / ⏸暂停 <35ms 直达 Actor', 494, 's0')}
              </g>

              {renderCustomCard(
                'api_entry',
                24,
                48,
                200,
                190,
                'CHATBOT · 直控',
                108,
                '详情 ↗',
                '对话 & 零 LLM 直控壳',
                ['· 自由对话 + ⚡语义动作模板', '· 直抓单品 / ↩回Rest / ⏸暂停', '· 🛑 持位急停物理按钮 (Esc)', '门禁切 VLM 模型 + 9/9 体检'],
                'layer-entry',
              )}

              <g
                role="button"
                tabIndex={0}
                className={`flow-node layer-prompt is-hero-prompt ${isStreaming ? 'live' : ''}`}
                style={{ cursor: 'pointer' }}
                onClick={() => setModalNodeId('system_prompt')}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    setModalNodeId('system_prompt')
                  }
                }}
              >
                <rect x="286" y="48" width="236" height="190" rx="14" className="flow-node-box" />
                <rect x="300" y="62" width="142" height="20" rx="10" className="flow-node-badge-bg" />
                <text x="371" y="76" textAnchor="middle" className="flow-node-badge-text">
                  SYSTEM 2 · 极简ReAct
                </text>
                <text x="508" y="76" textAnchor="end" className="flow-node-hint">
                  Prompt ↗
                </text>
                <text x="300" y="106" className="flow-node-title hero">
                  Harness &amp; 视觉大脑
                </text>
                <text x="300" y="131" className="flow-node-sub">
                  · 标准 Tool-Calling（≤{maxRounds} 轮）
                </text>
                <text x="300" y="152" className="flow-node-sub">
                  · 4 原子单职责工具（无嵌套）
                </text>
                <text x="300" y="173" className="flow-node-sub">
                  · 仅 TOP+WRIST 视觉闭环
                </text>
                <rect x="300" y="198" width="208" height="26" rx="13" className="flow-prompt-cta-bg" />
                <text x="404" y="215" textAnchor="middle" className="flow-prompt-cta-text">
                  ★ 点击查看实时 Prompt ({inspect?.system_prompt_chars ?? '—'} 字)
                </text>
              </g>

              {renderCustomCard(
                'vla_system1',
                596,
                48,
                232,
                190,
                'SYSTEM 1 · 30 Hz',
                128,
                '详情 ↗',
                'SmolVLA 原生小脑',
                ['· 原生 LeRobot 0.6.1 零限幅透传', '· 完整夹爪 PD 预载 + 硬件保护', `· 上限 ${maxDurS}s · 被动回位早停 ${stopOnRestOn ? 'ON' : 'OFF'}`, '4 态单线程 Actor · 零半空误杀'],
                `layer-s1 ${activeLayer === 'system1_vla' ? 'live' : ''}`,
              )}

              {renderCustomCard(
                'system0_retract',
                894,
                48,
                202,
                190,
                'SYSTEM 0 · <35 ms',
                134,
                '详情 ↗',
                '物理安全兜底脊髓',
                ['· 零 AI / 零 URDF 矩阵依赖', '· 3 路点防刮板 + 肩轴收敛栅栏', '· SIGUSR1 原地持位急停锁', '全向热切换 · 0 ms 掉力矩'],
                `layer-s0 ${activeLayer === 'system0_retract' || activeLayer === 'estop_lock' ? 'live' : ''}`,
              )}
            </svg>
          </div>
        </section>

        {/* ── DIAGRAM 2 (RESTORED & OPTIMIZED): ReAct State Machine & 4 Single-Purpose Tools Invocation Graph ── */}
        <section id="react-fsm-graph" className="eng-card eng-flow-graph-card">
          <div className="eng-card-hd">
            <span>② 独立专图：《极简 ReAct 具身闭环状态机 &amp; 4 大单职责注册工具调用全景图》（v1.3.0 去官僚化版）</span>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button type="button" className="eng-mini-btn" onClick={() => setModalNodeId('tools_schema')}>
                查看 4 工具 JSON Schema ↗
              </button>
              <a href="#detailed-engineering-graph" className="eng-mini-btn" style={{ textDecoration: 'none' }}>
                ↓ 跳至图 ③ 16 节点完整工程图
              </a>
            </div>
          </div>

          <div className="eng-flow-svg-wrap">
            <svg
              viewBox="0 0 1160 900"
              className="eng-flow-svg react-fsm"
              role="img"
              aria-label="极简 ReAct 具身闭环状态机与 4 大单职责注册工具调用全景图"
            >
              <defs>
                <marker id="fsmArrowMain" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" className="flow-arrow-head" />
                </marker>
                <marker id="fsmArrowS0" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" className="flow-arrow-head-s0" />
                </marker>
                <marker id="fsmArrowCycle" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" className="flow-arrow-head-cycle" />
                </marker>
                <marker id="fsmArrowPrompt" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" className="flow-arrow-head-prompt" />
                </marker>
              </defs>

              {/* 3 Band Containers: S0 Entry -> ReAct Core Loop -> Exit Band */}
              <g className="flow-lanes">
                <rect x="52" y="16" width="1056" height="118" rx="14" className="flow-lane lane-external" strokeDasharray="6 4" />
                <rect x="52" y="166" width="1056" height="556" rx="16" className="flow-lane lane-core-s2" />
                <rect x="52" y="746" width="1056" height="142" rx="14" className="flow-lane lane-external" strokeDasharray="6 4" />
              </g>

              {/* Zero-Crossing Orthogonal State Transition Edges */}
              <g className="flow-edges">
                {/* S0 Entry Chain: E1 -> E2 -> E3 -> S1_REASON */}
                <path d="M 384 89 L 424 89" className="flow-edge" markerEnd="url(#fsmArrowMain)" />
                <path d="M 752 89 L 792 89" className="flow-edge" markerEnd="url(#fsmArrowMain)" />
                <path d="M 943 122 L 943 150 L 580 150 L 580 206" className="flow-edge edge-prompt" markerEnd="url(#fsmArrowPrompt)" />

                {/* Right Privileged E-Stop & Direct Bypass Bus (x=1136): Any State -> Hard Interrupt / Direct Hold */}
                <path d="M 1092 89 L 1136 89 L 1136 836 L 1093 836" className="flow-edge edge-s0" markerEnd="url(#fsmArrowS0)" />

                {/* S1_REASON -> S2_DISPATCH (tool_call) */}
                <path d="M 580 326 L 580 356" className="flow-edge edge-prompt" markerEnd="url(#fsmArrowPrompt)" />

                {/* S1_REASON -> Exit Convergence Bus (x=1084 -> y=784 -> 4 Exits) */}
                <path d="M 970 267 L 1084 267 L 1084 784 L 165 784 L 165 798" className="flow-edge" markerEnd="url(#fsmArrowMain)" />
                <path d="M 372 784 L 372 798" className="flow-edge edge-s0" markerEnd="url(#fsmArrowS0)" />
                <path d="M 579 784 L 579 798" className="flow-edge" markerEnd="url(#fsmArrowMain)" />
                <path d="M 786 784 L 786 798" className="flow-edge edge-s0" markerEnd="url(#fsmArrowS0)" />

                {/* S2_DISPATCH -> S3 4 Registered Tools Fan-Out (y=446) */}
                <path d="M 580 430 L 580 446" className="flow-edge" />
                <path d="M 187 446 L 949 446" className="flow-edge" />
                <path d="M 187 446 L 187 462" className="flow-edge" markerEnd="url(#fsmArrowMain)" />
                <path d="M 441 446 L 441 462" className="flow-edge" markerEnd="url(#fsmArrowMain)" />
                <path d="M 695 446 L 695 462" className="flow-edge" markerEnd="url(#fsmArrowMain)" />
                <path d="M 949 446 L 949 462" className="flow-edge edge-s0" markerEnd="url(#fsmArrowS0)" />

                {/* S3 4 Registered Tools -> S4_OBSERVE Fan-In (y=626) */}
                <path d="M 187 612 L 187 626" className="flow-edge" />
                <path d="M 441 612 L 441 626" className="flow-edge" />
                <path d="M 695 612 L 695 626" className="flow-edge" />
                <path d="M 949 612 L 949 626" className="flow-edge" />
                <path d="M 187 626 L 949 626" className="flow-edge" />
                <path d="M 580 626 L 580 638" className="flow-edge edge-cycle" markerEnd="url(#fsmArrowCycle)" />

                {/* Left Multi-Round ReAct Loop Bus (x=26): S4_OBSERVE -> S1_REASON */}
                <path
                  d="M 190 675 L 26 675 L 26 267 L 188 267"
                  className="flow-edge edge-cycle"
                  strokeDasharray="6 4"
                  markerEnd="url(#fsmArrowCycle)"
                />
              </g>

              {/* Band Header Pills */}
              <g className="flow-lane-headers">
                {renderLaneHeaderPill(66, 24, 438, 'ENTRY GATES · S0 双通道分流（自然语言入环 · 直控/急停旁路）', 'ext')}
                {renderLaneHeaderPill(66, 174, 496, `REACT CORE LOOP · 极简标准 Tool-Calling（上限 ${maxRounds} 轮 · 零隐藏拦截）`, 's2')}
                {renderLaneHeaderPill(66, 754, 468, 'EXIT STATES · 清晰终态收敛与 <35ms 热抢占 / 急停出口', 'ext')}
              </g>

              {/* Transition Condition Pills */}
              <g className="flow-edge-labels">
                {renderEdgePill(748, 150, '自然语言进入循环（无 Key 直接诚实提示用直控）', 284, 'prompt')}
                {renderEdgePill(1038, 150, '🛑 急停旁路 <1ms', 124, 's0')}
                {renderEdgePill(580, 342, '发出 function_call', 132, 'prompt')}
                {renderEdgePill(1036, 242, '收敛退出', 78, 'main')}
                {renderEdgePill(108, 244, 'round + 1 继续推理', 138, 'cycle')}
                {renderEdgePill(968, 734, '无 tool_call / 满轮 / 抢占 → 退出', 214, 'main')}
              </g>

              {/* Band 1: S0 Entry Nodes */}
              {renderCustomCard(
                'api_entry',
                68,
                56,
                316,
                66,
                'ENTRY · 双通道',
                96,
                '详情 ↗',
                '对话输入 vs 零 LLM 直控条',
                ['对话/模板入 ReAct · 按钮直控/回Rest走 REST'],
                'layer-entry',
                { compact: true },
              )}
              {renderCustomCard(
                'intent_gate',
                426,
                56,
                326,
                66,
                'S0 · PREEMPT',
                104,
                '详情 ↗',
                '忙碌会话抢占前置 (<35 ms)',
                ['会话忙碌先 cancel_turn + cancel_task 原地持位'],
                'layer-s0',
                { compact: true },
              )}
              {renderCustomCard(
                'world_snapshot',
                794,
                56,
                298,
                66,
                'S0 · INIT',
                84,
                '详情 ↗',
                '编译极简 Prompt & 实时快照',
                ['采样 6 关节+Rest包络 · round=1 · 零隐式预算锁'],
                'layer-s2',
                { compact: true },
              )}

              {/* Band 2: S1_REASON Hero Node */}
              {renderCustomCard(
                'llm_round1',
                190,
                208,
                780,
                118,
                '★ S1 · REASON (System 2 VLM / LLM 决策中枢)',
                286,
                '点击看详情 ↗',
                `态势推理与单职责工具编排（${activeModelShort} · 每轮头部刷新 WorldSnapshot）`,
                [
                  '① 视觉先判遮挡：若 arm_in_rest_envelope=False 可能挡 TOP → 先调 T4 回 Rest，再显式调 T2 双摄盘点',
                  `② 原生 VLA 抓放：调 T3 跑原生 30Hz 零限幅 LeRobot（默认 ${maxDurS}s）；结束后按需显式调 T2 复检或 T4 归位`,
                  '③ 简洁收敛退出：移除 X1–X7 官僚状态机与重试硬封顶，确认结果后不再发 tool_call 直接口语汇报',
                ],
                `layer-prompt is-hero-prompt ${isStreaming ? 'live' : ''}`,
                { hero: true },
              )}

              {/* Band 2: S2_DISPATCH Gate */}
              {renderCustomCard(
                'tool_executor',
                250,
                358,
                660,
                72,
                'S2 · DISPATCH GATE',
                142,
                '详情 ↗',
                'ToolExecutor 非阻塞安全闸门（Schema 校验 + E-Stop 互锁 + 精确 call_id 去重）',
                ['已移除 3s 语义去重窗（连续抓同 SKU 不吞单） · 急停锁死拦截运动 · 非阻塞叶锁'],
                'layer-tool',
                { compact: true },
              )}

              {/* Band 2: S3_ACT — 4 Single-Purpose Registered Tools Cards */}
              {renderCustomCard(
                'world_snapshot',
                68,
                464,
                238,
                148,
                'TOOL 1 · 姿态感知',
                122,
                'Schema ↗',
                'get_arm_pose_status',
                [
                  '职责：只读自检当前姿态',
                  '参数：{ }（无参 · <2 ms）',
                  '执行：读取 6 关节与包络',
                  '观测：in_rest_envelope, 误差°',
                ],
                'layer-s2',
              )}
              {renderCustomCard(
                'vlm_planner',
                322,
                464,
                238,
                148,
                'TOOL 2 · 双摄视觉',
                122,
                'Schema ↗',
                'inspect_sorting_station',
                [
                  '职责：显式扫台 / 抓后复检',
                  '参数：{ reason? }',
                  '执行：TOP+WRIST 双摄盘点',
                  '观测：绿垫3料 + 三仓 + 异物',
                ],
                'layer-s2',
              )}
              {renderCustomCard(
                'vla_system1',
                576,
                464,
                238,
                148,
                'TOOL 3 · 原生 VLA',
                122,
                'Schema ↗',
                'execute_vla_pick_and_place',
                [
                  '职责：只跑一次原生 30Hz VLA',
                  `参数：{ sku_id, ${maxDurS}s }`,
                  '执行：零限幅透传（无隐藏VLM）',
                  '观测：耗时/Hz/stop_reason/关节',
                ],
                `layer-s1 ${activeLayer === 'system1_vla' ? 'live' : ''}`,
              )}
              {renderCustomCard(
                'system0_retract',
                830,
                464,
                238,
                148,
                'TOOL 4 · 3 路点归位',
                126,
                'Schema ↗',
                'return_arm_to_rest',
                [
                  '职责：抢占并安全归位 Rest',
                  '参数：{ reason? }',
                  '执行：3 路点防刮板+肩轴栅栏',
                  '观测：reached_rest / lag_hold',
                ],
                `layer-s0 ${activeLayer === 'system0_retract' ? 'live' : ''}`,
              )}

              {/* Band 2: S4_OBSERVE Bus */}
              {renderCustomCard(
                'llm_round2',
                190,
                640,
                780,
                70,
                'S4 · OBSERVE',
                110,
                '详情 ↗',
                '单职责真实观测封装回流（追加 role="tool" / function_call_output · 无隐式 VLM 嵌套）',
                ['严禁空口猜测：将实测关节角、stop_reason 与显式双摄盘点 JSON 送回左侧闭环总线进入下一轮 S1_REASON'],
                'layer-tool',
                { compact: true },
              )}

              {/* Band 3: 5 Clean Exit Outcomes */}
              {renderCustomCard(
                'llm_round2',
                68,
                800,
                195,
                76,
                'DONE · 自然完成',
                104,
                '',
                '目标达成正常收敛',
                ['无 tool_call 结束循环', '输出简洁口语结果汇报'],
                'layer-exit-ok',
                { compact: true },
              )}
              {renderCustomCard(
                'system0_retract',
                275,
                800,
                195,
                76,
                'REST · 安全归位',
                104,
                '',
                '3 路点回 Rest 完成',
                ['T4 或直控 ↩回Rest 达成', '停泊 Rest 或肩滞后悬停'],
                'layer-exit-warn',
                { compact: true },
              )}
              {renderCustomCard(
                'early_stop_guard',
                482,
                800,
                195,
                76,
                'CAP · 超时 / 满轮',
                112,
                '',
                `满 ${maxDurS}s 或满 ${maxRounds} 轮`,
                ['原生持位返回真实关节角', '不强行半空截停或注入'],
                'layer-entry',
                { compact: true },
              )}
              {renderCustomCard(
                'safety_fastpath',
                689,
                800,
                195,
                76,
                'HOT · 热切 / 暂停',
                110,
                '',
                '<35ms 抢占切任务',
                ['直控换 SKU / ⏸ 暂停持位', '世代守卫杜绝状态污染'],
                'layer-exit-warn',
                { compact: true },
              )}
              {renderCustomCard(
                'estop_hold',
                896,
                800,
                195,
                76,
                'E-STOP · 硬中断',
                104,
                '',
                'SIGUSR1 持位急停',
                ['Esc / 🛑急停 (<1 ms)', '原地锁死 · 冻结对话'],
                'layer-exit-err',
                { compact: true },
              )}
            </svg>
          </div>
        </section>

        {/* ── DIAGRAM 3: Restored & v1.3.0-Aligned Full 16-Node Engineering Orchestration Graph ── */}
        <section id="detailed-engineering-graph" className="eng-card eng-flow-graph-card">
          <div className="eng-card-hd">
            <span>③ 完整 16 节点 Harness 工程编排与并发安全架构图（v1.3.0 原生透传实态 · 点击任意节点弹窗查看契约）</span>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button type="button" className="eng-mini-btn" onClick={() => setShowDetailedGraph((v) => !v)}>
                {showDetailedGraph ? '收起完整工程图' : '展开完整工程图'}
              </button>
              <button type="button" className="eng-mini-btn active" onClick={() => setModalNodeId('system_prompt')}>
                直接弹窗查看 System Prompt ({inspect?.system_prompt_chars ?? '—'} 字符)
              </button>
            </div>
          </div>

          {showDetailedGraph && (
            <>
              <div className="eng-flow-svg-wrap">
                <svg viewBox="0 0 1160 1196" className="eng-flow-svg detailed" role="img" aria-label="System 2/1/0 三层核心编排架构图">
                  <defs>
                    <marker id="arrowMain" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                      <path d="M 0 1 L 10 5 L 0 9 z" className="flow-arrow-head" />
                    </marker>
                    <marker id="arrowS0" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                      <path d="M 0 1 L 10 5 L 0 9 z" className="flow-arrow-head-s0" />
                    </marker>
                    <marker id="arrowCycle" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                      <path d="M 0 1 L 10 5 L 0 9 z" className="flow-arrow-head-cycle" />
                    </marker>
                    <marker id="arrowPrompt" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                      <path d="M 0 1 L 10 5 L 0 9 z" className="flow-arrow-head-prompt" />
                    </marker>
                  </defs>

                  <g className="flow-lanes">
                    <rect x="44" y="10" width="1064" height="144" rx="14" className="flow-lane lane-external" strokeDasharray="6 4" />
                    <rect x="44" y="186" width="1064" height="430" rx="16" className="flow-lane lane-core-s2" />
                    <rect x="44" y="654" width="1064" height="172" rx="16" className="flow-lane lane-core-s1" />
                    <rect x="44" y="862" width="1064" height="164" rx="16" className="flow-lane lane-core-s0" />
                    <rect x="44" y="1064" width="1064" height="120" rx="14" className="flow-lane lane-external" strokeDasharray="6 4" />
                  </g>

                  <g className="flow-edges">
                    <path d="M 358 95 L 400 95" className="flow-edge" markerEnd="url(#arrowMain)" />
                    <path d="M 702 95 L 776 95" className="flow-edge edge-s0" markerEnd="url(#arrowS0)" />
                    <path d="M 1090 95 L 1134 95 L 1134 959 L 1092 959" className="flow-edge edge-s0" markerEnd="url(#arrowS0)" />
                    <path d="M 1134 755 L 1092 755" className="flow-edge edge-s0" markerEnd="url(#arrowS0)" />
                    <path d="M 1090 543 L 1134 543" className="flow-edge edge-s0" />
                    <path d="M 560 140 L 560 242" className="flow-edge edge-prompt" markerEnd="url(#arrowPrompt)" />
                    <path d="M 560 231 L 194 231 L 194 242" className="flow-edge" markerEnd="url(#arrowMain)" />
                    <path d="M 332 290 L 372 290" className="flow-edge edge-prompt" markerEnd="url(#arrowPrompt)" />
                    <path d="M 332 394 L 372 394" className="flow-edge edge-prompt" markerEnd="url(#arrowPrompt)" />
                    <path d="M 734 342 L 770 342" className="flow-edge edge-prompt" markerEnd="url(#arrowPrompt)" />
                    <path d="M 930 440 L 930 484" className="flow-edge" markerEnd="url(#arrowMain)" />
                    <path d="M 812 486 L 812 463 L 204 463 L 204 484" className="flow-edge edge-prompt" markerEnd="url(#arrowPrompt)" />
                    <path d="M 772 543 L 736 543" className="flow-edge" markerEnd="url(#arrowMain)" />
                    <path d="M 560 600 L 560 690 L 296 690 L 296 698" className="flow-edge" markerEnd="url(#arrowMain)" />
                    <path d="M 542 755 L 590 755" className="flow-edge" markerEnd="url(#arrowMain)" />
                    <path d="M 841 810 L 841 904" className="flow-edge edge-s0" markerEnd="url(#arrowS0)" />
                    <path d="M 592 959 L 544 959" className="flow-edge edge-s0" markerEnd="url(#arrowS0)" markerStart="url(#arrowS0)" />
                    <path
                      d="M 841 1012 L 841 1045 L 20 1045 L 20 634 L 472 634 L 472 602"
                      className="flow-edge edge-cycle"
                      strokeDasharray="6 4"
                      markerEnd="url(#arrowCycle)"
                    />
                  </g>

                  <g className="flow-lane-headers">
                    {renderLaneHeaderPill(58, 18, 436, '外部接入与直控/抢占路由 · Outside Core Layers（Chatbot & REST）', 'ext')}
                    {renderLaneHeaderPill(58, 195, 488, `SYSTEM 2 · 极简认知规划与标准 Tool-Calling（≤${maxRounds} 轮 · VLM）`, 's2')}
                    {renderLaneHeaderPill(58, 663, 476, `SYSTEM 1 · 30Hz 原生零限幅透传小脑（LeRobot 0.6.1 · 上限 ${maxDurS}s）`, 's1')}
                    {renderLaneHeaderPill(58, 871, 476, 'SYSTEM 0 · 物理安全零掉臂兜底层（3 路点防刮板 · SIGUSR1 急停）', 's0')}
                    {renderLaneHeaderPill(58, 1072, 376, '外部可观测性与安全基建 · Outside Core Layers', 'ext')}
                  </g>

                  <g className="flow-edge-labels">
                    {renderEdgePill(740, 72, '直控/急停', 70, 's0')}
                    {renderEdgePill(560, 170, '自然语言入 ReAct', 124, 'prompt')}
                    {renderEdgePill(1022, 170, '零 LLM 直达总线 <35ms → S1/S0', 206, 's0')}
                    {renderEdgePill(930, 463, 'tool_calls', 78, 'main')}
                    {renderEdgePill(495, 463, 'role=tool 真实观测回流下一轮 REASON', 240, 'prompt')}
                    {renderEdgePill(560, 634, '原生 30Hz 规范英文指令', 162, 'main')}
                    {renderEdgePill(246, 634, '显式双摄 VLM 复检回路', 176, 'cycle')}
                    {renderEdgePill(841, 844, '双向 <35ms 热切 ↔ System 0 回 Rest', 236, 's0')}
                    {renderEdgePill(445, 1045, '闭环 Cycle：System 1/0 真实关节与结束原因 → System 2 显式复检或下一轮决策', 476, 'cycle')}
                  </g>

                  {renderSvgNode('api_entry', 60, 50, 298, 90, 'Chatbot & 零 LLM 直控外壳', [
                    '直抓单品 / ↩回Rest / ⏸暂停 / 🔍扫描',
                    '门禁切换 VLM 模型 + 9/9 真机启动检查',
                  ])}
                  {renderSvgNode('intent_gate', 402, 50, 300, 90, '急停旁路 & 忙碌抢占分流', [
                    '纯急停 <1ms 穿透 · 忙碌先 cancel_task',
                    '已删除离线正则路由器（缺 Key 诚实提示）',
                  ])}
                  {renderSvgNode('safety_fastpath', 778, 50, 312, 90, '零 LLM 直控 & SIGUSR1 快车道', [
                    '🛑 急停 <1ms SIGUSR1 锁死原地',
                    '↩回Rest / ⏸暂停 / 换SKU <35ms 热切',
                  ])}

                  {renderSvgNode('world_snapshot', 60, 244, 272, 92, 'WorldSnapshot 实时真机采样', [snapLine1, snapLine2])}
                  {renderSvgNode('tools_schema', 60, 348, 272, 92, '4 大单职责原子工具 Schema', [
                    'get_pose / inspect_station',
                    `vla_pick(${maxDurS}s) / return_rest`,
                  ])}
                  {renderSvgNode(
                    'system_prompt',
                    374,
                    244,
                    360,
                    196,
                    '极简实时 System Prompt',
                    [
                      promptCharsLine,
                      '每轮重采样 6 关节与 Rest 包络实况',
                      '单职责工具调用 · 零 X1–X7 官僚条款',
                      '仅 TOP+WRIST 可见（MAIN 严格隔离）',
                    ],
                    { heroPrompt: true },
                  )}
                  {renderSvgNode('llm_round1', 772, 244, 318, 196, 'ReAct S1 · REASON 多轮中枢', [
                    activeModelShort,
                    `协议: ${inspect?.active_api.api_mode ?? 'responses'} · 思考: ${inspect?.active_api.reasoning_effort ?? 'low'}`,
                    `标准 Tool-Calling · 上限 ${maxRounds} 轮`,
                    '拍照前自检 Rest 包络防遮挡镜头',
                    '无隐藏重试锁 / 无伪造用户护栏注入',
                  ])}

                  {renderSvgNode('llm_round2', 60, 486, 294, 114, 'S4 观测回流 & 自然收敛', [
                    '原样封装 role=tool 真实物理/视觉结果',
                    '支持自由多轮组合，无 tool_call 即结束',
                    '完整步骤与 CoT 写入 DebugTraceLedger',
                  ])}
                  {renderSvgNode('vlm_planner', 384, 486, 350, 114, 'T2 双摄 VLM 盘点（显式单职责）', [
                    `VLM: ${activeVlmShort} · 仅 TOP+WRIST`,
                    '由 S2 显式调用或直控按钮触发（无隐式嵌套）',
                    '自排除机械臂本体 · 返回绿垫/三仓/异物',
                  ])}
                  {renderSvgNode('tool_executor', 772, 486, 318, 114, 'S2 ToolExecutor 非阻塞闸门', [
                    'Pydantic 强校验 · E-Stop 互锁门禁',
                    '精确 call_id 去重与并发合并',
                    '已删除 3s 语义去重窗（连抓同料不吞单）',
                  ])}

                  {renderSvgNode('vla_system1', 60, 700, 482, 110, 'System 1 · 原生 30Hz 零限幅单主控 Actor', [
                    '直通 SOFollower.send_action（零 anti_whip 限幅，完整夹紧预载）',
                    '依赖原生夹爪硬件保护寄存器 · 4 态单线程 Actor（0 跨线程违例）',
                    '_active_op_id 世代守卫防热切竞态 · 持续排空 stderr 防死锁',
                  ])}
                  {renderSvgNode('early_stop_guard', 592, 700, 498, 110, 'PassiveRestWatcher 被动回位早停（零误杀）', [
                    '彻底删除抓空计数器与 4s 非 Rest 停滞拦截，永不半空误停',
                    `stop_on_rest=${stopOnRestOn ? 'true' : 'false'}：离位 ≥20° 后回 Rest 静止 0.6s 才收尾`,
                    `默认超时上限 ${maxDurS}s（覆盖 72 轨最大 14.07s），可一键纯固定时长裸跑`,
                  ])}

                  {renderSvgNode('estop_hold', 60, 906, 482, 106, 'SIGUSR1 无锁自管道持位急停 & 断连卸力', [
                    '异步信号安全 pipe 唤醒（<1 ms）· 写入 Goal=Present 原地锁死',
                    '急停冻结对话提供「恢复 / 断开卸力」；断连广播 Torque_Enable=0',
                    '所有网页标签关闭超宽限期后自动归位/卸力并释放全部 V4L2 句柄',
                  ])}
                  {renderSvgNode('system0_retract', 592, 906, 498, 106, 'System 0 · 3 路点防刮板 + 肩轴收敛栅栏', [
                    '删除 518 行 URDF 矩阵引擎：可选轻放 → 锁 pan 抬高收腕 → 悬停 → 落腕',
                    '路点 2 (z=+98mm) 闭环等肩轴物理收敛，滞后 >6° 安全悬停 shoulder_lag_hold',
                    '每 tick 1.2° @ 30Hz · <35 ms 随时响应急停/新任务/暂停热切换',
                  ])}

                  {renderSvgNode(
                    'trace_ledger',
                    60,
                    1102,
                    498,
                    68,
                    'DebugTraceLedger 脱敏追踪账本（测试日志隔离）',
                    ['记录工具链、急停快车道与 CoT · JSONL 回载 · 自动脱敏路径与密钥'],
                    { compact: true },
                  )}
                  {renderSvgNode(
                    'api_key_vault',
                    592,
                    1102,
                    498,
                    68,
                    '共享风险隔离 API Key 管理系统（Phase 1 / 2 共用）',
                    ['只读内存加载 (.api.key 0600) · 代理链路缓存 · 门禁实时探活'],
                    { compact: true },
                  )}
                </svg>
              </div>

              <div className="eng-flow-legend">
                <span className="eng-legend-item">
                  <i className="eng-legend-swatch sw-prompt" /> System 2 · 极简 ReAct &amp; ★ System Prompt
                </span>
                <span className="eng-legend-item">
                  <i className="eng-legend-swatch sw-s1" /> System 1 · 原生 30Hz 零限幅 VLA
                </span>
                <span className="eng-legend-item">
                  <i className="eng-legend-swatch sw-s0" /> System 0 · 3 路点防刮板 &amp; SIGUSR1 急停
                </span>
                <span className="eng-legend-item">
                  <i className="eng-legend-swatch sw-ext" /> 外围层 · 零 LLM 直控 / 追踪 / 密钥库
                </span>
                <span className="eng-legend-item">
                  <i className="eng-legend-swatch sw-cycle" /> 虚线多轮观测回路
                </span>
              </div>
            </>
          )}
        </section>

        {/* Registered Tools Accordion */}
        <section className="eng-card">
          <div className="eng-card-hd">
            <span>注册工具列表（{inspect?.tools.length ?? 5} 个 · 4 个单职责物理/视觉核心工具 + 1 个静默舞台工具）</span>
            <span className="eng-mono-muted">System 2 · ToolExecutor 非阻塞执行闸门</span>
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
                      {t.requires_estop_clear && <span className="eng-pill err">E-Stop 门禁</span>}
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
            <span>极简 3 原语契约 · VLA 规范英文指令 · System 0 防刮板参数</span>
            <span className="eng-mono-muted">{inspect?.world_snapshot.task_protocol ?? 'dual-snack-sorting-sort-v1'}</span>
          </div>
          {inspect && (
            <div className="eng-contract-body">
              <div className="eng-kv-group">
                <h4>System 2 大脑与双机器人视角 VLM</h4>
                <div className="eng-kv-row">
                  <span>对话与推理 LLM</span>
                  <code>
                    {inspect.active_api.provider} / {inspect.active_api.model} ({inspect.active_api.api_mode} · effort={inspect.active_api.reasoning_effort})
                  </code>
                </div>
                <div className="eng-kv-row">
                  <span>双机器人视角 VLM</span>
                  <code>
                    {inspect.vlm_api.backend} / {inspect.vlm_api.model}（仅 TOP + WRIST · 不含 MAIN）
                  </code>
                </div>
                <div className="eng-kv-row">
                  <span>ReAct 与原生透传</span>
                  <code>
                    ≤{maxRounds} 轮 · {inspect.safety_contracts.react_engine?.single_purpose_tools ?? 4} 个单职责工具 · 上限 {maxDurS}s · stop_on_rest={String(stopOnRestOn)}
                  </code>
                </div>
              </div>

              <div className="eng-kv-group">
                <h4>3 条白名单规范英文指令（System 2 → System 1）</h4>
                {inspect.canonical_tasks.map((task) => (
                  <div key={task.sku_id} className="eng-canonical-row">
                    <strong>
                      {task.name_zh} ({task.bin_label_zh})
                    </strong>
                    <code>{task.canonical_instruction}</code>
                  </div>
                ))}
              </div>

              <div className="eng-kv-group">
                <h4>System 0 零掉臂防刮板契约</h4>
                <div className="eng-kv-row">
                  <span>实测 Rest Pose</span>
                  <code>[{inspect.safety_contracts.rest_pose_deg.join(', ')}]</code>
                </div>
                <div className="eng-kv-row">
                  <span>3 路点轨迹</span>
                  <code>{(inspect.safety_contracts.retract_waypoints ?? []).join(' → ')}</code>
                </div>
                <div className="eng-kv-row">
                  <span>限速 / 控频</span>
                  <code>
                    ≤ {inspect.safety_contracts.max_step_deg_per_tick}°/tick @ {inspect.safety_contracts.control_hz} Hz
                  </code>
                </div>
                <div className="eng-kv-row">
                  <span>持位急停</span>
                  <code>{inspect.safety_contracts.estop_mode}</code>
                </div>
                {inspect.safety_contracts.hot_switch && (
                  <div className="eng-kv-row">
                    <span>双向热切换</span>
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
            aria-label={`${modalNode.title} 详情`}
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
                aria-label="关闭节点详情弹窗"
                onClick={() => setModalNodeId(null)}
              >
                ✕
              </button>
            </div>

            <div className="eng-modal-body eng-node-modal-body">
              <div className="eng-node-meta-bar">
                <span>
                  代码入口：<code className="eng-code-chip">{modalNode.file}</code>
                </span>
                {isNodeLive(modalNode.id) && <span className="eng-pill ok">● 当前运行活跃</span>}
              </div>

              <p className="eng-node-modal-summary">{modalNode.summary}</p>

              {modalNode.id === 'system_prompt' && inspect && (
                <div className="eng-prompt-modal-panel">
                  <div className="eng-prompt-toolbar">
                    <div className="eng-prompt-badges">
                      <span className="eng-pill ok">{inspect.system_prompt_chars} 字符</span>
                      <span className="eng-pill neutral">语言锁: {inspect.language}</span>
                      <span className="eng-pill neutral">指纹: {inspect.fingerprint}</span>
                      <span className="eng-pill neutral">目标: {inspect.target}</span>
                    </div>
                    <div className="eng-prompt-actions">
                      <button type="button" className="eng-btn" disabled={loading} onClick={() => void refresh()}>
                        {loading ? '刷新中…' : '重新采样'}
                      </button>
                      <button type="button" className="eng-btn primary" onClick={() => void copyPrompt()}>
                        {copiedPrompt ? '已复制 ✓' : '复制完整 System Prompt'}
                      </button>
                    </div>
                  </div>
                  <pre className="eng-code-block eng-prompt-modal-pre">{inspect.system_prompt}</pre>
                </div>
              )}

              {modalNode.id === 'tools_schema' && inspect && (
                <div className="eng-modal-tools-list">
                  <h4>已注入模型的 {inspect.tools.length} 个工具 Schema（点击展开）</h4>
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
                            {t.requires_estop_clear && <span className="eng-pill err">E-Stop 门禁</span>}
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
                  <h4>实时 WorldSnapshot JSON（当前注入值）</h4>
                  <pre className="eng-code-block compact">{JSON.stringify(inspect.world_snapshot, null, 2)}</pre>
                </div>
              )}

              <div className="eng-node-spec-sections">
                <div className="eng-node-spec-block">
                  <h4>输入来源</h4>
                  <ul>
                    {modalNode.inputs.map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                </div>
                <div className="eng-node-spec-block">
                  <h4>核心编排逻辑与安全契约</h4>
                  <ul>
                    {modalNode.mechanics.map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                </div>
                <div className="eng-node-spec-block">
                  <h4>输出与下游流向</h4>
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
                  ← 上一节点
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
                  下一节点 →
                </button>
                {modalNode.id !== 'system_prompt' && (
                  <button type="button" className="eng-btn" onClick={() => setModalNodeId('system_prompt')}>
                    ★ 跳转 System Prompt
                  </button>
                )}
              </div>
              <button type="button" className="eng-btn primary" onClick={() => setModalNodeId(null)}>
                关闭 (Esc)
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
