import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { EngineeringConsole } from './console/EngineeringConsole'
import { CyberFactoryStage } from './stage/CyberFactoryStage'
import {
  SKU_META,
  type ArmPoseState,
  type ChatBubble,
  type FactoryCameraMode,
  type FactoryDebugMode,
  type LanguageMode,
  type RobotBackendKind,
  type SkuSlotId,
  type StationInventory,
  type StationSnapshot,
  type VlaPreflightResponse,
} from './types/factory'

const DEFAULT_INVENTORY: StationInventory = {
  guoren: 0,
  nangua: 0,
  mahua: 0,
  bin_left: 0,
  bin_middle: 0,
  bin_right: 0,
  unknown_objects: [],
  source: 'unscanned',
  confidence: 1,
  notes: '',
  observed_at_iso: '',
}

const DEFAULT_ARM_POSE: ArmPoseState = {
  phase: 'rest',
  sim_phase: 'idle',
  target_sku: null,
  target_bin: null,
  grasped_sku: null,
  gripper_open: 0.02,
  progress: 0,
  estop_held: false,
  joints_deg: {
    'shoulder_pan.pos': 0.9,
    'shoulder_lift.pos': -103.5,
    'elbow_flex.pos': 93.9,
    'wrist_flex.pos': 74.1,
    'wrist_roll.pos': 14.3,
    'gripper.pos': 1.0,
  },
  control_hz: 0,
}

function readUrlBootParams(): {
  show3DStage: boolean
  gateS1: boolean
  cam: FactoryCameraMode | null
  debug: FactoryDebugMode
} {
  const params = new URLSearchParams(window.location.search)
  const mode = params.get('mode')
  const gateS1 = params.get('gate') === 's1'
  // Permanent separation: ?mode=debug / ?mode=console (and Phase 1 default) open Alice Sorting Factory Debug Dashboard;
  // ?mode=3d / ?gate=s1 open the Phase 2 3D interactive stage untouched.
  const explicitDebug = mode === 'debug' || mode === 'console'
  const show3DStage = !explicitDebug && (gateS1 || mode === '3d')
  const rawCam = params.get('cam') as FactoryCameraMode | null
  const validCams: FactoryCameraMode[] = [
    'gate_s1',
    'airlock_entrance',
    'console_seated',
    'telemetry_wall',
    'bench_closeup',
    'steep_lookdown',
  ]
  const cam = rawCam && validCams.includes(rawCam) ? rawCam : null
  const rawDbg = Number(params.get('debug') ?? '0')
  const debug = (Number.isInteger(rawDbg) && rawDbg >= 0 && rawDbg <= 7 ? rawDbg : 0) as FactoryDebugMode
  return { show3DStage, gateS1, cam, debug }
}

export default function App() {
  const boot = useMemo(() => readUrlBootParams(), [])
  if (!boot.show3DStage) {
    return <EngineeringConsole />
  }
  return <CyberFactoryStageApp boot={boot} />
}

function CyberFactoryStageApp({
  boot,
}: {
  boot: { show3DStage: boolean; gateS1: boolean; cam: FactoryCameraMode | null; debug: FactoryDebugMode }
}) {
  const [entered, setEntered] = useState<boolean>(boot.gateS1)
  const [cameraMode, setCameraMode] = useState<FactoryCameraMode>(
    boot.cam ?? (boot.gateS1 ? 'gate_s1' : 'airlock_entrance'),
  )
  const [debugMode] = useState<FactoryDebugMode>(boot.debug)
  const [language, setLanguage] = useState<LanguageMode>('zh-CN')
  const [snapshot, setSnapshot] = useState<StationSnapshot>({
    backend: 'lerobot-rollout',
    policy_id: 'smolvla-sort-en3-72ep-v1',
    policy_family: 'smolvla',
    worker_state: 'disconnected',
    worker_error: null,
    estop_latched: false,
    estop_reason: null,
    avatar_mood: 'idle',
    arm_pose: DEFAULT_ARM_POSE,
    inventory: DEFAULT_INVENTORY,
    queue: [],
  })
  const [preflight, setPreflight] = useState<VlaPreflightResponse | null>(null)
  const [drawerOpen, setDrawerOpen] = useState<boolean>(false)
  const [wallOpen, setWallOpen] = useState<boolean>(false)
  const [tabletopSource, setTabletopSource] = useState<'simulation' | 'camera'>('simulation')
  const [chatInput, setChatInput] = useState('')
  const [subtitleText, setSubtitleText] = useState('')
  const [messages, setMessages] = useState<ChatBubble[]>([])
  const [statusNotice, setStatusNotice] = useState<string | null>(null)
  const [busyAction, setBusyAction] = useState<string | null>(null)
  const greetedRef = useRef(false)

  const refreshPreflight = useCallback(async () => {
    try {
      const r = await fetch('/api/vla/preflight')
      if (r.ok) setPreflight((await r.json()) as VlaPreflightResponse)
    } catch {
      /* offline preview */
    }
  }, [])

  // Subscribe to /ws/state for live joint telemetry, queue, worker state, and inventory
  useEffect(() => {
    void refreshPreflight()
    let ws: WebSocket | null = null
    let closed = false
    const connectWs = () => {
      if (closed) return
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      ws = new WebSocket(`${proto}//${window.location.host}/ws/state`)
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data)
          if (msg.type === 'snapshot') {
            setSnapshot((prev) => ({ ...prev, ...msg }))
          } else if (msg.snapshot) {
            setSnapshot((prev) => ({ ...prev, ...msg.snapshot }))
          } else if (msg.type === 'arm_pose' && msg.arm_pose) {
            setSnapshot((prev) => ({ ...prev, arm_pose: msg.arm_pose }))
          } else if (msg.type === 'inventory_updated' && msg.inventory) {
            setSnapshot((prev) => ({ ...prev, inventory: msg.inventory }))
          } else if (msg.type === 'estop_latched') {
            setSnapshot((prev) => ({ ...prev, estop_latched: true, estop_reason: msg.reason ?? 'E-Stop' }))
          } else if (msg.type === 'estop_cleared') {
            setSnapshot((prev) => ({ ...prev, estop_latched: false, estop_reason: null }))
          }
        } catch {
          /* ignore */
        }
      }
      ws.onclose = () => {
        if (!closed) setTimeout(connectWs, 1500)
      }
    }
    connectWs()
    return () => {
      closed = true
      ws?.close()
    }
  }, [refreshPreflight])

  // Global Esc shortcut -> instant <100ms hold-position E-Stop
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        void fetch('/api/estop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reason: 'keyboard_esc' }),
        })
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  const triggerOpeningGreeting = useCallback(async () => {
    if (greetedRef.current) return
    greetedRef.current = true
    try {
      const r = await fetch('/api/proactive/trigger', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: 'station-01', trigger: 'greeting', speak: false }),
      })
      if (r.ok) {
        const data = await r.json()
        if (data.text) {
          setSubtitleText(data.text)
          setMessages((prev) => [
            ...prev,
            { id: `greet-${Date.now()}`, role: 'alice', text: data.text, timestampIso: new Date().toISOString() },
          ])
        }
      }
    } catch {
      const fallback =
        '欢迎来到我的赛博分拣工厂！我是 Alice，我可以帮你用视觉识别工作台上的物品，并指挥机械臂把它们精准分拣归位——把东西放到绿垫上，随时对我说“开始分拣”就行啦！'
      setSubtitleText(fallback)
    }
  }, [])

  const handleEnterFactory = async () => {
    setEntered(true)
    setCameraMode('console_seated')
    await triggerOpeningGreeting()
  }

  const handleToggleLanguage = async () => {
    const next: LanguageMode = language === 'zh-CN' ? 'en-US' : 'zh-CN'
    setLanguage(next)
    await fetch('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ language: next }),
    })
  }

  const handleSwitchBackend = async (backend: RobotBackendKind) => {
    await fetch('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ robot: { backend } }),
    })
    setSnapshot((prev) => ({ ...prev, backend }))
    await refreshPreflight()
  }

  const handleConnectVla = async () => {
    setBusyAction('connect')
    setStatusNotice(null)
    try {
      const r = await fetch('/api/vla/connect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dry_sim_worker: false }),
      })
      const data = await r.json()
      if (!data.ok) {
        setStatusNotice(data.error ?? '真机连接失败')
      } else {
        setStatusNotice('SmolVLA 已常驻热加载并持位待命（<200 ms 响应）')
        setTabletopSource('camera')
      }
    } finally {
      setBusyAction(null)
      await refreshPreflight()
    }
  }

  const handleDisconnectVla = async () => {
    setBusyAction('disconnect')
    try {
      await fetch('/api/vla/disconnect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason: 'operator_disconnect' }),
      })
      setStatusNotice('已安全断开真机并释放串口与相机')
    } finally {
      setBusyAction(null)
      await refreshPreflight()
    }
  }

  const handleAutoSort = async () => {
    setBusyAction('auto_sort')
    setStatusNotice(null)
    try {
      const r = await fetch('/api/vla/auto-sort', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: 'station-01' }),
      })
      const data = await r.json()
      setStatusNotice(data.reason ?? (data.ok ? '已启动全自动分拣队列' : '无法启动分拣'))
    } finally {
      setBusyAction(null)
    }
  }

  const handleSortSku = async (skuId: SkuSlotId) => {
    setBusyAction(skuId)
    setStatusNotice(null)
    try {
      const r = await fetch('/api/vla/sort', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: 'station-01', items: [{ sku_id: skuId, quantity: 1 }] }),
      })
      const data = await r.json()
      setStatusNotice(data.reason ?? (data.ok ? `已下发 ${SKU_META[skuId].nameZh} 分拣指令` : '派发失败'))
    } finally {
      setBusyAction(null)
    }
  }

  const handleVlmInspect = async () => {
    setBusyAction('vlm')
    setStatusNotice(null)
    try {
      const r = await fetch('/api/vlm/inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ update_live_inventory: true }),
      })
      const data = await r.json()
      if (!r.ok) setStatusNotice(data.detail ?? 'VLM 盘点失败')
      else setStatusNotice(`VLM 识别完成（耗时 ${data.meta?.latency_ms ?? 0} ms）`)
    } finally {
      setBusyAction(null)
    }
  }

  const handleSendChat = async (e: React.FormEvent) => {
    e.preventDefault()
    const text = chatInput.trim()
    if (!text) return
    setChatInput('')
    setMessages((prev) => [
      ...prev,
      { id: `u-${Date.now()}`, role: 'operator', text, timestampIso: new Date().toISOString() },
    ])
    const r = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, session_id: 'station-01', speak: false }),
    })
    if (r.ok) {
      const data = await r.json()
      if (data.reply) {
        setSubtitleText(data.reply)
        setMessages((prev) => [
          ...prev,
          { id: `a-${Date.now()}`, role: 'alice', text: data.reply, timestampIso: new Date().toISOString() },
        ])
      }
    }
  }

  const toggleWall = () => {
    const next = !wallOpen
    setWallOpen(next)
    setCameraMode(next ? 'telemetry_wall' : 'console_seated')
  }

  const workerPillLabel = (() => {
    if (snapshot.estop_latched) return '持位急停锁死'
    switch (snapshot.worker_state) {
      case 'warming_up':
        return 'SmolVLA 预热中…'
      case 'ready_holding':
        return 'SmolVLA 就绪 · 持位待命'
      case 'running_sort':
        return `分拣运行中 ${snapshot.arm_pose.control_hz.toFixed(1)} Hz`
      case 'fault':
        return '真机故障'
      default:
        return '真机未连接'
    }
  })()

  return (
    <div className="factory-root">
      <CyberFactoryStage
        cameraMode={cameraMode}
        debugMode={debugMode}
        renderQuality="cinema"
        gateS1Mode={boot.gateS1}
        armPose={snapshot.arm_pose}
        inventory={snapshot.inventory}
        onClickMonitor={() => {
          if (entered && !boot.gateS1) toggleWall()
        }}
      />

      {/* Gate S1 pure-scene inspection badge only (unobstructed full 3D canvas for visual QA) */}
      {boot.gateS1 && (
        <div className="gate-s1-badge">
          GATE S1 PURE SCENE · CAM={cameraMode} · DEBUG={debugMode}
        </div>
      )}

      {/* First-time right-docked Airlock Entrance Card (left side exposes ALICE SORTING FACTORY lightbox) */}
      {!entered && !boot.gateS1 && (
        <aside className="airlock-entry-card" aria-label="进入 Alice 赛博分拣工厂">
          <div className="card-eyebrow">STATION-01 // CYBER SORTING BAY</div>
          <h1>Alice 赛博分拣工厂</h1>
          <p className="card-lead">
            System-2 视觉识别规划 × 仓内自包含 SmolVLA 30Hz 闭环分拣系统。三路实时视角就绪，随时待命。
          </p>
          <div className="entry-check-grid">
            <span>SmolVLA 权重：{preflight?.checks.weights_ready ? '已就绪 (865 MiB)' : '待导入'}</span>
            <span>主摄 MAIN：{preflight?.checks.main_camera_ready ? '在线 (/dev/video6)' : '仿真模式'}</span>
            <span>俯视 TOP：{preflight?.checks.top_camera_ready ? '在线 (/dev/video4)' : '仿真模式'}</span>
            <span>腕部 WRIST：{preflight?.checks.wrist_camera_ready ? '在线 (/dev/video2)' : '仿真模式'}</span>
          </div>
          <button type="button" className="primary-cyber-btn" onClick={handleEnterFactory}>
            开启气闸 · 进入总控台
          </button>
        </aside>
      )}

      {/* Main Console HUD (active after entering bay, hidden during Gate S1 pure-scene QA) */}
      {entered && !boot.gateS1 && (
        <>
          <header className="top-cyber-bar">
            <div className="top-left-group">
              <span className="brand-chip">STATION-01 // ALICE SORTING FACTORY</span>
              <span className={`vla-pill state-${snapshot.estop_latched ? 'estop' : snapshot.worker_state}`}>
                {workerPillLabel}
              </span>
            </div>

            <div className="top-right-group">
              <button
                type="button"
                className="estop-cyber-btn"
                onClick={() =>
                  void fetch(snapshot.estop_latched ? '/api/estop/reset' : '/api/estop', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ reason: 'top_bar_button' }),
                  })
                }
              >
                {snapshot.estop_latched ? '解除急停' : '急停 (Esc)'}
              </button>
              <button type="button" className="ghost-cyber-btn" onClick={handleToggleLanguage}>
                {language === 'zh-CN' ? '中文 · 锁' : 'EN · LOCK'}
              </button>
              <button type="button" className={`ghost-cyber-btn ${wallOpen ? 'active' : ''}`} onClick={toggleWall}>
                {wallOpen ? '返回总控台' : '三屏监控墙'}
              </button>
              <button type="button" className={`ghost-cyber-btn ${drawerOpen ? 'active' : ''}`} onClick={() => setDrawerOpen((v) => !v)}>
                分拣与真机控制
              </button>
            </div>
          </header>

          {/* 3-Screen Industrial Telemetry Wall (Left: TOP + WRIST; Center Large: MAIN /dev/video6; Right: unobstructed for Alice) */}
          {wallOpen && (
            <section className="telemetry-wall-overlay" aria-label="三联工业监控墙">
              <div className="wall-left-col">
                <div className="cam-card">
                  <div className="cam-header">TOP · 俯视视角 (VLM + VLA)</div>
                  {tabletopSource === 'camera' ? (
                    <img src="/api/cameras/top/stream" alt="TOP overhead feed" className="cam-feed" />
                  ) : (
                    <div className="cam-sim-placeholder">3D 仿真俯视同步中 · 切真实相机可直出 /dev/video4</div>
                  )}
                </div>
                <div className="cam-card">
                  <div className="cam-header">WRIST · 腕部视角 (rot=180 防双翻)</div>
                  {tabletopSource === 'camera' ? (
                    <img src="/api/cameras/wrist/stream" alt="WRIST close-up feed" className="cam-feed" />
                  ) : (
                    <div className="cam-sim-placeholder">3D 仿真腕部同步中 · 切真实相机可直出 /dev/video2</div>
                  )}
                </div>
              </div>
              <div className="wall-center-main">
                <div className="cam-card cam-card-main">
                  <div className="cam-header">
                    <span>MAIN · 第三视角主屏 (/dev/video6 独立 USB 根口)</span>
                    <button
                      type="button"
                      className="mini-toggle-btn"
                      onClick={async () => {
                        const next = tabletopSource === 'camera' ? 'simulation' : 'camera'
                        setTabletopSource(next)
                        await fetch('/api/settings', {
                          method: 'PUT',
                          headers: { 'Content-Type': 'application/json' },
                          body: JSON.stringify({ cameras: { tabletop_source: next } }),
                        })
                      }}
                    >
                      {tabletopSource === 'camera' ? '切回 3D 孪生' : '开启三路真实相机'}
                    </button>
                  </div>
                  {tabletopSource === 'camera' ? (
                    <img src="/api/cameras/main/stream" alt="MAIN third-person feed" className="cam-feed" />
                  ) : (
                    <div className="cam-sim-placeholder main-placeholder">
                      点击右上角「开启三路真实相机」即可同时实时显示 MAIN(/dev/video6) + TOP(/dev/video4) + WRIST(/dev/video2)
                    </div>
                  )}
                </div>
              </div>
            </section>
          )}

          {/* Dispatch & Real-Robot VLA Control Drawer */}
          {drawerOpen && (
            <aside className="dispatch-drawer" aria-label="分拣与真机控制抽屉">
              <div className="drawer-section">
                <div className="drawer-title-row">
                  <strong>真机执行模式与常驻热加载 VLA</strong>
                  <div className="seg-pair">
                    <button
                      type="button"
                      className="seg-mini active"
                      onClick={() => void handleSwitchBackend('lerobot-rollout')}
                    >
                      LeRobot 真机 (SO-101)
                    </button>
                  </div>
                </div>
                <p className="drawer-hint">{preflight?.summary ?? '正在检测仓内自包含策略与硬件…'}</p>
                {snapshot.backend === 'lerobot-rollout' && (
                  <div className="vla-connect-row">
                    {snapshot.worker_state === 'disconnected' || snapshot.worker_state === 'fault' ? (
                      <button
                        type="button"
                        className="primary-cyber-btn compact"
                        disabled={busyAction !== null}
                        onClick={handleConnectVla}
                      >
                        {busyAction === 'connect' ? '正在预热加载 SmolVLA…' : '连接真机并预热 SmolVLA（持位待命）'}
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="danger-outline-btn"
                        disabled={busyAction !== null}
                        onClick={handleDisconnectVla}
                      >
                        断开真机并释放串口/相机
                      </button>
                    )}
                  </div>
                )}
              </div>

              <div className="drawer-section">
                <div className="drawer-title-row">
                  <strong>绿垫待分拣 / 三格仓位实态</strong>
                  <button type="button" className="mini-toggle-btn" disabled={busyAction !== null} onClick={handleVlmInspect}>
                    VLM 视觉扫描
                  </button>
                </div>
                <div className="bin-grid-3">
                  {(['guoren', 'nangua', 'mahua'] as const).map((sku) => {
                    const meta = SKU_META[sku]
                    const binCount =
                      sku === 'guoren'
                        ? snapshot.inventory.bin_left
                        : sku === 'nangua'
                          ? snapshot.inventory.bin_middle
                          : snapshot.inventory.bin_right
                    return (
                      <button
                        key={sku}
                        type="button"
                        className="sku-sort-card"
                        style={{ borderColor: meta.color }}
                        disabled={busyAction !== null}
                        onClick={() => void handleSortSku(sku)}
                      >
                        <span className="sku-code" style={{ color: meta.color }}>{meta.slotCode}</span>
                        <strong>{meta.nameZh}</strong>
                        <small>垫上 {snapshot.inventory[sku]} · 仓内 {binCount}</small>
                      </button>
                    )
                  })}
                </div>
                {snapshot.inventory.unknown_objects.length > 0 && (
                  <div className="foreign-alert">
                    未知异物告警（已拦截不抓取）：{snapshot.inventory.unknown_objects.join('、')}
                  </div>
                )}
                <button
                  type="button"
                  className="primary-cyber-btn compact"
                  disabled={busyAction !== null}
                  onClick={handleAutoSort}
                >
                  开始全自动分拣（VLM 识别 → 英文 VLA 归位）
                </button>
                {statusNotice && <p className="status-notice">{statusNotice}</p>}
              </div>

              <div className="drawer-section">
                <strong>原子分拣队列（{snapshot.queue.length}）</strong>
                <ul className="queue-list">
                  {snapshot.queue.slice(-6).reverse().map((q) => (
                    <li key={q.id} className={`q-row status-${q.status}`}>
                      <span>{q.label_zh}</span>
                      <span className="q-badge">{q.status}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </aside>
          )}

          {/* Bottom Subtitle & Command Bar */}
          <footer className="bottom-subtitle-hud">
            <div className="alice-caption">
              <span className="alice-tag">● ALICE · 赛博分拣总控官</span>
              <p>{subtitleText || '点击上方按钮或直接输入「开始分拣」「把小麻花归到右盒」开始调度。'}</p>
            </div>
            <form className="command-input-row" onSubmit={handleSendChat}>
              <input
                type="text"
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder="输入指令：例如「开始分拣」「扫描一下工作台」「把小麻花归到右盒」…"
              />
              <button type="submit" className="send-cyber-btn">发送</button>
            </form>
          </footer>
        </>
      )}
    </div>
  )
}
