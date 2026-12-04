import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  SKU_META,
  type CompareSource,
  type ManifestPolicyInfo,
  type PolicyCompareDevSample,
  type PolicyCompareDevSamplesResponse,
  type PolicyCompareModelResult,
  type PolicyCompareResponse,
  type PolicyFamily,
} from '../types/factory'

export const COMPARE_JOINT_META: ReadonlyArray<{ idx: number; key: string; short: string; unit: string }> = [
  { idx: 0, key: 'shoulder_pan', short: 'PAN', unit: '°' },
  { idx: 1, key: 'shoulder_lift', short: 'LIFT', unit: '°' },
  { idx: 2, key: 'elbow_flex', short: 'ELBOW', unit: '°' },
  { idx: 3, key: 'wrist_flex', short: 'W_FLEX', unit: '°' },
  { idx: 4, key: 'wrist_roll', short: 'W_ROLL', unit: '°' },
  { idx: 5, key: 'gripper', short: 'GRIP', unit: '%' },
]

export const POLICY_FAMILY_COLORS: Record<PolicyFamily, string> = {
  smolvla: '#10b981',
  pi05: '#6366f1',
  groot: '#f59e0b',
}

export const POLICY_SHORT_LABELS: Record<PolicyFamily, string> = {
  smolvla: 'SmolVLA V2',
  pi05: 'π₀.₅ V2 (2.83B)',
  groot: 'GR00T N1.7 V2 (3B)',
}

export function getPolicyColor(family: PolicyFamily): string {
  return POLICY_FAMILY_COLORS[family] ?? '#38bdf8'
}

export function getPolicyShortName(policy: Pick<ManifestPolicyInfo, 'family' | 'id'>): string {
  return POLICY_SHORT_LABELS[policy.family] ?? policy.id
}

export function getPolicyGateBadge(
  policy: Pick<ManifestPolicyInfo, 'offline_v2_metrics'>,
  isEn: boolean,
): { tone: 'pass' | 'warn'; text: string; title: string } {
  const m = policy.offline_v2_metrics
  if (!m) {
    return {
      tone: 'warn',
      text: isEn ? 'Offline: Unaudited' : '离线未评测',
      title: isEn
        ? 'No offline benchmark metrics recorded for this checkpoint.'
        : '该权重暂无离线基准评测记录。',
    }
  }
  if (m.all_gates_passed) {
    return {
      tone: 'pass',
      text: isEn ? 'Offline: ALL PASS' : '离线全过',
      title: isEn
        ? `Offline 192-frame eval passed all gates (H15 ${m.h15_arm5_mae_deg}°, Δpan ${m.pan_spread_deg}°); not a startup check. Runtime availability depends on local weight readiness.`
        : `离线 192 帧评测全门禁通过（H15 ${m.h15_arm5_mae_deg}°、反事实语言转向 Δpan ${m.pan_spread_deg}°），非启动报错；本地权重就绪即可切换测试。`,
    }
  }
  if (!m.language_gate_passed && m.do_nothing_gate_passed) {
    return {
      tone: 'warn',
      text: isEn ? 'Offline: Lang Fail' : '离线: 语言未过',
      title: isEn
        ? `Offline 192-frame eval notice (non-blocking): counterfactual language pan spread ${m.pan_spread_deg}° < 3.0° threshold (Do-Nothing gate passed). Selectable for testing whenever local weights are present.`
        : `离线 192 帧评测提示（非启动报错）：反事实语言转向 Δpan ${m.pan_spread_deg}° < 3.0° 阈值（Do-Nothing 门禁通过）。本地权重就绪即可正常切换测试。`,
    }
  }
  if (m.language_gate_passed && !m.do_nothing_gate_passed) {
    return {
      tone: 'warn',
      text: isEn ? 'Offline: DN Fail' : '离线: DN 未过',
      title: isEn
        ? `Offline 192-frame eval notice (non-blocking): Do-Nothing ratio > 1.0× on at least one joint (language gate passed, Δpan ${m.pan_spread_deg}°). Selectable for testing whenever local weights are present.`
        : `离线 192 帧评测提示（非启动报错）：至少一个关节的 Do-Nothing 比值 > 1.0× 阈值（语言门禁通过，Δpan ${m.pan_spread_deg}°）。本地权重就绪即可正常切换测试。`,
    }
  }
  return {
    tone: 'warn',
    text: isEn ? 'Offline: Gate Fail' : '离线: 门禁未过',
    title: isEn
      ? 'Offline 192-frame eval did not pass all gates (non-blocking). Still selectable for testing whenever local weights are present.'
      : '离线 192 帧评测未通过全门禁（非启动报错）。本地权重就绪仍可切换测试。',
  }
}

export function sliceTrajectoryForHorizon(
  result: Pick<PolicyCompareModelResult, 'h15_traj' | 'h40_traj'>,
  horizon: 15 | 40,
): number[][] {
  const src = horizon === 40 && result.h40_traj.length > 0 ? result.h40_traj : result.h15_traj
  return src.slice(0, horizon)
}

export function computeJointBounds(
  seriesList: ReadonlyArray<ReadonlyArray<number>>,
  initVal?: number,
): { min: number; max: number } {
  let lo = Number.POSITIVE_INFINITY
  let hi = Number.NEGATIVE_INFINITY
  for (const s of seriesList) {
    for (const v of s) {
      if (Number.isFinite(v)) {
        if (v < lo) lo = v
        if (v > hi) hi = v
      }
    }
  }
  if (typeof initVal === 'number' && Number.isFinite(initVal)) {
    lo = Math.min(lo, initVal)
    hi = Math.max(hi, initVal)
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    return { min: -10, max: 10 }
  }
  const span = Math.max(4, hi - lo)
  const pad = span * 0.12
  return { min: lo - pad, max: hi + pad }
}

const CANONICAL_PROMPT_OPTIONS: ReadonlyArray<{ key: 'guoren' | 'nangua' | 'mahua'; zh: string; en: string; prompt: string }> = [
  {
    key: 'guoren',
    zh: '左仓 · 夏威夷果仁酥 (Macadamia → Left)',
    en: 'Left Box · Brown Macadamia Snack',
    prompt: SKU_META.guoren.instructionEn,
  },
  {
    key: 'nangua',
    zh: '中仓 · 南瓜仁酥 (Pumpkin Crisp → Middle)',
    en: 'Middle Box · Pumpkin Seed Crisp',
    prompt: SKU_META.nangua.instructionEn,
  },
  {
    key: 'mahua',
    zh: '右仓 · 小麻花 (Yellow Twist → Right)',
    en: 'Right Box · Yellow Twist Snack',
    prompt: SKU_META.mahua.instructionEn,
  },
]

export interface PolicyCompareViewProps {
  policies: ManifestPolicyInfo[]
  isRealConnected: boolean
  uiLang: 'zh' | 'en'
}

export function PolicyCompareView({ policies, isRealConnected, uiLang }: PolicyCompareViewProps) {
  const isEn = uiLang === 'en'
  const [source, setSource] = useState<CompareSource>(isRealConnected ? 'live_cameras' : 'v2_dev_sample')
  const [task, setTask] = useState<string>(CANONICAL_PROMPT_OPTIONS[0].prompt)
  const [selectedIds, setSelectedIds] = useState<string[]>(() =>
    policies.length > 0
      ? policies.map((p) => p.id)
      : ['smolvla-sort-en3-96ep-v2', 'pi05-sort-en3-96ep-v2', 'groot-sort-en3-96ep-v2'],
  )
  const [includeProbe, setIncludeProbe] = useState<boolean>(true)
  const [mockMode, setMockMode] = useState<boolean>(false)
  const [seed, setSeed] = useState<number>(42)
  const [horizonView, setHorizonView] = useState<15 | 40>(15)

  const [devSamples, setDevSamples] = useState<PolicyCompareDevSample[]>([])
  const [devSamplesLoaded, setDevSamplesLoaded] = useState<boolean>(false)
  const [sampleIdx, setSampleIdx] = useState<number>(0)

  const [running, setRunning] = useState<boolean>(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [result, setResult] = useState<PolicyCompareResponse | null>(null)

  useEffect(() => {
    if (policies.length > 0 && selectedIds.length === 0) {
      setSelectedIds(policies.map((p) => p.id))
    }
  }, [policies, selectedIds.length])

  const loadDevSamples = useCallback(async () => {
    try {
      const r = await fetch('/api/vla/compare/dev-samples')
      if (r.ok) {
        const d = (await r.json()) as PolicyCompareDevSamplesResponse
        setDevSamples(Array.isArray(d.samples) ? d.samples : [])
      }
    } catch {
      setDevSamples([])
    } finally {
      setDevSamplesLoaded(true)
    }
  }, [])

  useEffect(() => {
    void loadDevSamples()
  }, [loadDevSamples])

  const togglePolicy = (id: string) => {
    setSelectedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
  }

  const runCompare = async () => {
    if (selectedIds.length === 0) {
      setErrorMsg(isEn ? 'Select at least one VLA policy to compare.' : '请至少勾选 1 个 VLA 策略模型。')
      return
    }
    setRunning(true)
    setErrorMsg(null)
    try {
      const r = await fetch('/api/vla/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          policy_ids: selectedIds,
          source,
          task,
          sample_idx: sampleIdx,
          include_language_probe: includeProbe,
          seed,
          mock_mode: mockMode,
        }),
      })
      const data = (await r.json()) as PolicyCompareResponse
      setResult(data)
      if (!data.ok) {
        setErrorMsg(data.error || (isEn ? 'Comparison failed.' : '多模型对比未返回有效结果。'))
      }
    } catch (err) {
      setErrorMsg(`${isEn ? 'Request failed: ' : '请求失败：'}${String(err)}`)
    } finally {
      setRunning(false)
    }
  }

  const okResults = useMemo(() => (result?.results ?? []).filter((r) => r.ok), [result])
  const probeResults = useMemo(
    () => okResults.filter((r) => r.language_probe != null),
    [okResults],
  )

  return (
    <div className="cmp-root">
      {/* Top Control & 16 GB Sequential Safety Bar */}
      <section className="eng-panel cmp-controls-panel" aria-label={isEn ? '3-Model Direct Comparison Controls' : '三模型直出对比控制台'}>
        <div className="cmp-header-row">
          <div>
            <h2 className="cmp-title">
              {isEn
                ? '⚖️ VLA 3-Model Direct Comparison (SmolVLA V2 · π₀.₅ V2 · GR00T N1.7 V2)'
                : '⚖️ VLA 三模型直出对比（SmolVLA V2 · π₀.₅ V2 · GR00T N1.7 V2）'}
            </h2>
            <p className="cmp-subtitle">
              {isEn
                ? 'Freeze ONE identical TOP+WRIST observation & 6-joint pose, run selected policies sequentially, and compare action chunks + counterfactual language steering side by side.'
                : '冻结同一帧 TOP+WRIST 双摄画面与 6 轴关节角，按序推理所选策略，同屏对比动作块轨迹、逐关节偏差与反事实语言响应。'}
            </p>
          </div>
          <span className="cmp-seq-badge" title={isEn ? 'Never loads two heavy VLA models into GPU VRAM simultaneously' : '绝不并行加载两个重型策略，防止 16 GB 显存 OOM'}>
            {isEn
              ? '⚡ 16 GB Sequential Mode: loads 1 model at a time'
              : '⚡ 16 GB 顺序模式：每次仅驻留 1 个模型（卸载清空显存后切换）'}
          </span>
        </div>

        <div className="cmp-form-grid">
          {/* Source Picker */}
          <div className="cmp-field-box">
            <div className="cmp-field-label">{isEn ? '1. Frozen Observation Source' : '1. 冻结输入帧来源'}</div>
            <div className="cmp-radio-row">
              <button
                type="button"
                className={`eng-mini-btn ${source === 'live_cameras' ? 'active' : ''}`}
                onClick={() => setSource('live_cameras')}
              >
                {isEn ? '📷 Live Cameras + Robot Pose' : '📷 实时双摄 + 机械臂姿态'}
              </button>
              <button
                type="button"
                className={`eng-mini-btn ${source === 'v2_dev_sample' ? 'active' : ''}`}
                onClick={() => setSource('v2_dev_sample')}
              >
                {isEn ? '📦 V2 Dev Sample Frame' : '📦 V2 Dev 离线样本帧'}
              </button>
            </div>
            {source === 'v2_dev_sample' && (
              <div className="cmp-dev-row">
                {devSamples.length > 0 ? (
                  <select
                    className="cmp-select"
                    value={sampleIdx}
                    onChange={(e) => {
                      const idx = Number.parseInt(e.target.value, 10)
                      setSampleIdx(idx)
                      const found = devSamples.find((s) => s.sample_idx === idx)
                      if (found?.task) setTask(found.task)
                    }}
                  >
                    {devSamples.map((s) => (
                      <option key={s.sample_idx} value={s.sample_idx}>
                        {s.label}
                      </option>
                    ))}
                  </select>
                ) : (
                  <span className="cmp-muted-note">
                    {devSamplesLoaded
                      ? isEn
                        ? 'No local cache for yanshi-robotics/so101-snack-sorting-v2-dev (set ALICE_V2_DEV_DATASET_DIR or enable CPU Mock Preview).'
                        : '本机尚未缓存 so101-snack-sorting-v2-dev（可设置 ALICE_V2_DEV_DATASET_DIR，或勾选下方 CPU Mock 预览）。'
                      : isEn
                        ? 'Scanning local V2 dev cache…'
                        : '正在扫描本机 V2 Dev 缓存…'}
                  </span>
                )}
              </div>
            )}
          </div>

          {/* Task Prompt Selector */}
          <div className="cmp-field-box">
            <div className="cmp-field-label">{isEn ? '2. Canonical English Task Prompt' : '2. 标准英文分拣指令'}</div>
            <select className="cmp-select" value={task} onChange={(e) => setTask(e.target.value)}>
              {CANONICAL_PROMPT_OPTIONS.map((opt) => (
                <option key={opt.key} value={opt.prompt}>
                  {isEn ? opt.en : opt.zh}
                </option>
              ))}
            </select>
            <code className="cmp-prompt-preview">{task}</code>
          </div>

          {/* Options & Run CTA */}
          <div className="cmp-field-box">
            <div className="cmp-field-label">{isEn ? '3. Probe & Execution Options' : '3. 反事实探针与运行选项'}</div>
            <label className="cmp-check-row">
              <input
                type="checkbox"
                checked={includeProbe}
                onChange={(e) => setIncludeProbe(e.target.checked)}
              />
              <span>
                {isEn
                  ? 'Include 3-Prompt Counterfactual Language Probe (L / M / R)'
                  : '包含 3 句反事实语言探针（同一画面切换左/中/右指令）'}
              </span>
            </label>
            <div className="cmp-inline-opts">
              <label className="cmp-check-row">
                <input
                  type="checkbox"
                  checked={mockMode}
                  onChange={(e) => setMockMode(e.target.checked)}
                />
                <span>{isEn ? 'CPU Mock Preview (0 GB VRAM)' : 'CPU 仿真预览（不占 GPU）'}</span>
              </label>
              <label className="cmp-seed-wrap">
                <span>Seed</span>
                <input
                  type="number"
                  min={0}
                  max={99999}
                  value={seed}
                  onChange={(e) => setSeed(Math.max(0, Number.parseInt(e.target.value, 10) || 42))}
                  className="cmp-seed-input"
                />
              </label>
            </div>
          </div>
        </div>

        {/* 3 Model Checkboxes + Run Button */}
        <div className="cmp-model-pick-row">
          <div className="cmp-model-toggles">
            {policies.map((p) => {
              const checked = selectedIds.includes(p.id)
              const gate = getPolicyGateBadge(p, isEn)
              const color = getPolicyColor(p.family)
              return (
                <label
                  key={p.id}
                  className={`cmp-model-chip ${checked ? 'selected' : ''}`}
                  style={{ borderColor: checked ? color : undefined }}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => togglePolicy(p.id)}
                  />
                  <span className="cmp-model-dot" style={{ background: color }} />
                  <div className="cmp-model-chip-body">
                    <div className="cmp-model-chip-top">
                      <strong>{getPolicyShortName(p)}</strong>
                      <span className={`cmp-ready-pill ${p.weights_present ? 'ok' : 'miss'}`}>
                        {p.weights_present ? (isEn ? '● Local' : '● 本地就绪') : isEn ? '○ Pull' : '○ 待拉取'}
                      </span>
                      <span className="cmp-vram-pill">{(p.estimated_vram_gb ?? p.vram_estimate_gb).toFixed(1)} GB</span>
                      <span className={`cmp-gate-pill ${gate.tone}`} title={gate.title}>{gate.text}</span>
                    </div>
                    <div className="cmp-model-chip-meta">
                      <span>{p.inference_precision || 'fp32'}</span>
                      <span>· H={p.chunk_size ?? 50}</span>
                      {p.offline_v2_metrics && (
                        <span>
                          · H15 {p.offline_v2_metrics.h15_arm5_mae_deg}° · Δpan {p.offline_v2_metrics.pan_spread_deg}°
                        </span>
                      )}
                    </div>
                  </div>
                </label>
              )
            })}
          </div>

          <button
            type="button"
            className="cmp-run-btn"
            disabled={running || selectedIds.length === 0}
            onClick={() => void runCompare()}
          >
            {running
              ? isEn
                ? '⏳ Running Sequential Compare…'
                : '⏳ 顺序推理对比中…'
              : isEn
                ? '▶ Run Sequential Compare'
                : '▶ 运行顺序对比'}
          </button>
        </div>

        {errorMsg && <div className="cmp-error-banner" role="alert">⚠ {errorMsg}</div>}
      </section>

      {/* Results Display */}
      {result && (
        <>
          {/* Frozen Input Snapshot */}
          <section className="eng-panel cmp-obs-panel">
            <div className="cmp-section-hd">
              <strong>{isEn ? 'Frozen Input Observation' : '冻结输入观测帧'}</strong>
              <span className="cmp-muted-note">
                ID: <code>{result.compare_id}</code> · {result.source}
                {result.mock_mode ? ' · CPU MOCK' : ''}
                {result.receipt_path ? (
                  <>
                    {' '}
                    · {isEn ? 'Receipt:' : '回执：'} <code>{result.receipt_path}</code>
                  </>
                ) : null}
              </span>
            </div>
            <div className="cmp-obs-grid">
              <div className="cmp-thumb-card">
                <span className="cmp-thumb-tag">TOP · Overhead</span>
                {result.observation.top_jpg_b64 ? (
                  <img
                    src={`data:image/jpeg;base64,${result.observation.top_jpg_b64}`}
                    alt="Frozen TOP frame"
                    className="cmp-thumb-img"
                  />
                ) : (
                  <div className="cmp-thumb-empty">No TOP frame</div>
                )}
              </div>
              <div className="cmp-thumb-card">
                <span className="cmp-thumb-tag">WRIST · Gripper</span>
                {result.observation.wrist_jpg_b64 ? (
                  <img
                    src={`data:image/jpeg;base64,${result.observation.wrist_jpg_b64}`}
                    alt="Frozen WRIST frame"
                    className="cmp-thumb-img"
                  />
                ) : (
                  <div className="cmp-thumb-empty">No WRIST frame</div>
                )}
              </div>
              <div className="cmp-state-card">
                <div className="cmp-state-title">
                  {isEn ? 'Initial 6-Joint State & Task Prompt' : '初始 6 轴实测关节角与输入指令'}
                </div>
                <code className="cmp-prompt-preview">{result.observation.task}</code>
                <div className="cmp-pose-grid">
                  {COMPARE_JOINT_META.map((j) => (
                    <div key={j.key} className="cmp-pose-cell">
                      <span>{j.short}</span>
                      <strong>
                        {(result.observation.state_deg?.[j.idx] ?? 0).toFixed(2)}
                        {j.unit}
                      </strong>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </section>

          {/* 3 Side-by-Side Model Summary Cards */}
          <section className="cmp-summary-grid" aria-label={isEn ? 'Model summary cards' : '模型结果汇总卡片'}>
            {result.results.map((mr) => {
              const color = getPolicyColor(mr.policy_family)
              const offline = mr.offline_v2_metrics
              const gate = getPolicyGateBadge({ offline_v2_metrics: offline }, isEn)
              return (
                <div key={mr.policy_id} className="eng-panel cmp-model-card" style={{ borderTopColor: color }}>
                  <div className="cmp-model-card-hd">
                    <div>
                      <strong style={{ color }}>{POLICY_SHORT_LABELS[mr.policy_family] ?? mr.policy_id}</strong>
                      <div className="cmp-card-id">{mr.policy_id}</div>
                    </div>
                    <span className={`cmp-gate-pill ${mr.ok ? gate.tone : 'fail'}`} title={mr.ok ? gate.title : (mr.error || undefined)}>
                      {mr.ok ? gate.text : isEn ? 'LOAD ERR' : '加载失败'}
                    </span>
                  </div>

                  {!mr.ok ? (
                    <div className="cmp-card-err">{mr.error || 'Unknown error'}</div>
                  ) : (
                    <>
                      <div className="cmp-kpi-grid">
                        <div className="cmp-kpi">
                          <span>{isEn ? 'Infer Latency' : '单次推理耗时'}</span>
                          <strong>{mr.infer_ms.toFixed(1)} ms</strong>
                        </div>
                        <div className="cmp-kpi">
                          <span>{isEn ? 'Cold Load' : '冷加载耗时'}</span>
                          <strong>{(mr.load_ms / 1000).toFixed(2)} s</strong>
                        </div>
                        <div className="cmp-kpi">
                          <span>{isEn ? 'Peak VRAM' : '峰值显存'}</span>
                          <strong>{mr.peak_vram_gib.toFixed(2)} GiB</strong>
                        </div>
                        <div className="cmp-kpi">
                          <span>{isEn ? 'Chunk Horizon' : '动作块长度'}</span>
                          <strong>
                            H={mr.chunk_horizon} · {mr.inference_precision || 'fp32'}
                          </strong>
                        </div>
                      </div>
                      {mr.gt_metrics && (
                        <div className="cmp-gt-strip">
                          <span>
                            GT t0: <b>{mr.gt_metrics.t0_mae_deg?.toFixed(2)}°</b>
                          </span>
                          <span>
                            GT H15 arm5: <b>{mr.gt_metrics.h15_arm5_mae_deg?.toFixed(2)}°</b>
                          </span>
                          {mr.gt_metrics.h40_arm5_mae_deg !== undefined && (
                            <span>
                              GT H40: <b>{mr.gt_metrics.h40_arm5_mae_deg.toFixed(2)}°</b>
                            </span>
                          )}
                        </div>
                      )}
                    </>
                  )}

                  {offline && (
                    <div className="cmp-offline-box">
                      <div className="cmp-offline-hd">
                        <span>{isEn ? 'Offline V2 Dev (24ep · 192 frames)' : '离线 V2 Dev 基准（24ep · 192 帧）'}</span>
                        <span className="cmp-phys-tag">[PENDING PHYSICAL ROLLOUT]</span>
                      </div>
                      <div className="cmp-offline-metrics">
                        <span>H15 arm5: <b>{offline.h15_arm5_mae_deg}°</b></span>
                        <span>t0 all: <b>{offline.t0_overall_mae_deg}°</b></span>
                        <span>Δpan: <b>{offline.pan_spread_deg}°</b></span>
                        <span>DN: <b>{offline.do_nothing_gate_passed ? 'PASS' : 'FAIL'}</b></span>
                        <span>Lang: <b>{offline.language_gate_passed ? 'PASS' : 'FAIL'}</b></span>
                      </div>
                    </div>
                  )}
                </div>
              )
            })}
          </section>

          {/* 6-Joint Trajectory Overlay SVG (0..15 / 0..40) */}
          {okResults.length > 0 && (
            <section className="eng-panel cmp-traj-panel">
              <div className="cmp-section-hd">
                <strong>
                  {isEn
                    ? `6-Joint Predicted Action Chunk Overlay (0..${horizonView} steps)`
                    : `6 轴预测动作块轨迹叠图（0..${horizonView} 步）`}
                </strong>
                <div className="cmp-horizon-controls">
                  <div className="cmp-legend-row">
                    {okResults.map((mr) => (
                      <span key={mr.policy_id} className="cmp-legend-item">
                        <i style={{ background: getPolicyColor(mr.policy_family) }} />
                        {POLICY_SHORT_LABELS[mr.policy_family] ?? mr.policy_id} (H={mr.chunk_horizon})
                      </span>
                    ))}
                    {result.observation.gt_chunk && (
                      <span className="cmp-legend-item">
                        <i className="dashed" /> GT
                      </span>
                    )}
                  </div>
                  <div className="cmp-seg-group">
                    <button
                      type="button"
                      className={`eng-mini-btn ${horizonView === 15 ? 'active' : ''}`}
                      onClick={() => setHorizonView(15)}
                    >
                      0..15
                    </button>
                    <button
                      type="button"
                      className={`eng-mini-btn ${horizonView === 40 ? 'active' : ''}`}
                      onClick={() => setHorizonView(40)}
                    >
                      0..40
                    </button>
                  </div>
                </div>
              </div>

              <div className="cmp-traj-grid">
                {COMPARE_JOINT_META.map((jm) => {
                  const perModelSeries = okResults.map((mr) => ({
                    mr,
                    vals: sliceTrajectoryForHorizon(mr, horizonView).map((row) => row[jm.idx] ?? 0),
                  }))
                  const gtVals = result.observation.gt_chunk
                    ? result.observation.gt_chunk.slice(0, horizonView).map((row) => row[jm.idx] ?? 0)
                    : []
                  const initVal = result.observation.state_deg?.[jm.idx]
                  const bounds = computeJointBounds(
                    [...perModelSeries.map((s) => s.vals), ...(gtVals.length ? [gtVals] : [])],
                    initVal,
                  )

                  const W = 320
                  const H = 132
                  const padL = 36
                  const padR = 10
                  const padT = 12
                  const padB = 22
                  const plotW = W - padL - padR
                  const plotH = H - padT - padB
                  const maxSteps = Math.max(1, horizonView - 1)
                  const xAt = (stepIdx: number) => padL + (stepIdx / maxSteps) * plotW
                  const yAt = (val: number) =>
                    padT + ((bounds.max - val) / Math.max(1e-6, bounds.max - bounds.min)) * plotH

                  const toPath = (vals: number[]) =>
                    vals
                      .map((v, i) => `${i === 0 ? 'M' : 'L'}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`)
                      .join(' ')

                  return (
                    <div key={jm.key} className="cmp-svg-card">
                      <div className="cmp-svg-card-hd">
                        <strong>
                          {jm.short} ({jm.key})
                        </strong>
                        <span>
                          init {(initVal ?? 0).toFixed(1)}
                          {jm.unit}
                        </span>
                      </div>
                      <svg viewBox={`0 0 ${W} ${H}`} className="cmp-traj-svg" role="img" aria-label={`${jm.key} trajectory`}>
                        {/* Y gridlines */}
                        {[bounds.max, (bounds.max + bounds.min) / 2, bounds.min].map((tick, ti) => (
                          <g key={ti}>
                            <line
                              x1={padL}
                              x2={W - padR}
                              y1={yAt(tick)}
                              y2={yAt(tick)}
                              stroke="currentColor"
                              strokeOpacity={0.14}
                              strokeDasharray="2 3"
                            />
                            <text
                              x={padL - 4}
                              y={yAt(tick) + 3}
                              textAnchor="end"
                              fontSize="9"
                              fill="currentColor"
                              opacity={0.65}
                            >
                              {tick.toFixed(0)}
                            </text>
                          </g>
                        ))}
                        {/* Initial state reference */}
                        {typeof initVal === 'number' && (
                          <line
                            x1={padL}
                            x2={W - padR}
                            y1={yAt(initVal)}
                            y2={yAt(initVal)}
                            stroke="currentColor"
                            strokeOpacity={0.32}
                            strokeDasharray="4 4"
                          />
                        )}
                        {/* Optional GT curve */}
                        {gtVals.length > 1 && (
                          <path
                            d={toPath(gtVals)}
                            fill="none"
                            stroke="currentColor"
                            strokeOpacity={0.65}
                            strokeWidth={1.6}
                            strokeDasharray="4 3"
                          />
                        )}
                        {/* Model predicted trajectories */}
                        {perModelSeries.map(({ mr, vals }) =>
                          vals.length > 1 ? (
                            <path
                              key={mr.policy_id}
                              d={toPath(vals)}
                              fill="none"
                              stroke={getPolicyColor(mr.policy_family)}
                              strokeWidth={2.2}
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            />
                          ) : null,
                        )}
                        {/* X axis ticks */}
                        {[0, Math.floor(maxSteps / 2), maxSteps].map((st) => (
                          <text
                            key={st}
                            x={xAt(st)}
                            y={H - 5}
                            textAnchor="middle"
                            fontSize="9"
                            fill="currentColor"
                            opacity={0.65}
                          >
                            t={st}
                          </text>
                        ))}
                      </svg>
                    </div>
                  )
                })}
              </div>
            </section>
          )}

          {/* Per-Joint t0 + Pairwise Delta Tables */}
          {okResults.length > 0 && (
            <section className="cmp-tables-grid">
              <div className="eng-panel cmp-table-card">
                <div className="cmp-section-hd">
                  <strong>{isEn ? 'Per-Joint t=0 Action Targets' : '逐关节首步动作目标 (t=0)'}</strong>
                </div>
                <table className="cmp-table">
                  <thead>
                    <tr>
                      <th>{isEn ? 'Joint' : '关节'}</th>
                      <th>{isEn ? 'Init' : '初始角'}</th>
                      {okResults.map((mr) => (
                        <th key={mr.policy_id} style={{ color: getPolicyColor(mr.policy_family) }}>
                          {POLICY_SHORT_LABELS[mr.policy_family] ?? mr.policy_id}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {COMPARE_JOINT_META.map((jm) => (
                      <tr key={jm.key}>
                        <td>
                          <code>{jm.short}</code>
                        </td>
                        <td>
                          {(result.observation.state_deg?.[jm.idx] ?? 0).toFixed(2)}
                          {jm.unit}
                        </td>
                        {okResults.map((mr) => (
                          <td key={mr.policy_id}>
                            {(mr.t0?.[jm.idx] ?? 0).toFixed(2)}
                            {jm.unit}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="eng-panel cmp-table-card">
                <div className="cmp-section-hd">
                  <strong>{isEn ? 'Pairwise Model Action Deltas (t0 & H15 MAE)' : '模型两两动作块差异 (t0 & H15 MAE)'}</strong>
                </div>
                {result.pairwise_deltas.length === 0 ? (
                  <div className="cmp-muted-note">
                    {isEn ? 'Select ≥ 2 succeeding models to see pairwise deltas.' : '勾选并成功运行至少 2 个模型后显示两两偏差。'}
                  </div>
                ) : (
                  <table className="cmp-table">
                    <thead>
                      <tr>
                        <th>{isEn ? 'Pair' : '模型对'}</th>
                        <th>t0 MAE</th>
                        <th>t0 arm5</th>
                        <th>H15 MAE</th>
                        <th>H15 arm5</th>
                        <th>H15 grip</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.pairwise_deltas.map((pd) => (
                        <tr key={`${pd.model_a}-${pd.model_b}`}>
                          <td>
                            <code>{pd.model_a.split('-')[0]}</code> vs <code>{pd.model_b.split('-')[0]}</code>
                          </td>
                          <td>{pd.t0_mae_deg.toFixed(2)}°</td>
                          <td>{pd.t0_arm5_mae_deg.toFixed(2)}°</td>
                          <td>{pd.h15_mae_deg.toFixed(2)}°</td>
                          <td>{pd.h15_arm5_mae_deg.toFixed(2)}°</td>
                          <td>{pd.h15_gripper_mae_pct.toFixed(2)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </section>
          )}

          {/* Live 3-Prompt Counterfactual shoulder_pan Bar Chart */}
          {probeResults.length > 0 && (
            <section className="eng-panel cmp-probe-panel">
              <div className="cmp-section-hd">
                <strong>
                  {isEn
                    ? 'Live 3-Prompt Counterfactual Language Probe — Tail [16:40] shoulder_pan (L / M / R)'
                    : '实时 3 句反事实语言探针 — 尾部 [16:40] shoulder_pan 均值（左 / 中 / 右）'}
                </strong>
                <span className="cmp-muted-note">
                  {isEn
                    ? 'Physical sort order: Left > Middle > Right (gate: spread ≥ 3.0° & strict monotonic)'
                    : '物理分拣方向：左仓 > 中仓 > 右仓（门禁：极差 ≥ 3.0° 且严格单调）'}
                </span>
              </div>

              <div className="cmp-probe-grid">
                {probeResults.map((mr) => {
                  const lp = mr.language_probe!
                  const bars = [
                    { key: 'left_guoren', label: isEn ? 'L · Left' : '左 · 果仁', val: lp.tail_pan_by_prompt.left_guoren ?? 0, fill: '#a86f46' },
                    { key: 'middle_nangua', label: isEn ? 'M · Mid' : '中 · 南瓜', val: lp.tail_pan_by_prompt.middle_nangua ?? 0, fill: '#4ea874' },
                    { key: 'right_mahua', label: isEn ? 'R · Right' : '右 · 麻花', val: lp.tail_pan_by_prompt.right_mahua ?? 0, fill: '#e6ae3c' },
                  ]
                  const maxAbs = Math.max(12, ...bars.map((b) => Math.abs(b.val)))
                  const W = 280
                  const H = 128
                  const midX = 148
                  const halfW = 92

                  return (
                    <div key={mr.policy_id} className="cmp-probe-card">
                      <div className="cmp-probe-card-hd">
                        <strong style={{ color: getPolicyColor(mr.policy_family) }}>
                          {POLICY_SHORT_LABELS[mr.policy_family] ?? mr.policy_id}
                        </strong>
                        <span className={`cmp-gate-pill ${lp.language_gate_passed ? 'pass' : 'warn'}`}>
                          {lp.language_gate_passed ? 'LANG PASS' : 'LANG FAIL'}
                        </span>
                      </div>

                      <svg viewBox={`0 0 ${W} ${H}`} className="cmp-probe-svg" role="img" aria-label={`${mr.policy_id} counterfactual pan bars`}>
                        <line x1={midX} x2={midX} y1={10} y2={H - 18} stroke="currentColor" strokeOpacity={0.35} />
                        {bars.map((b, bi) => {
                          const y = 16 + bi * 32
                          const w = (Math.abs(b.val) / maxAbs) * halfW
                          const x = b.val >= 0 ? midX : midX - w
                          return (
                            <g key={b.key}>
                              <text x={4} y={y + 15} fontSize="10.5" fill="currentColor" opacity={0.85}>
                                {b.label}
                              </text>
                              <rect x={x} y={y + 2} width={Math.max(2, w)} height={18} rx={3} fill={b.fill} fillOpacity={0.88} />
                              <text
                                x={b.val >= 0 ? x + w + 4 : x - 4}
                                y={y + 15}
                                textAnchor={b.val >= 0 ? 'start' : 'end'}
                                fontSize="10"
                                fontWeight={700}
                                fill="currentColor"
                              >
                                {b.val.toFixed(1)}°
                              </text>
                            </g>
                          )
                        })}
                        <text x={midX} y={H - 4} textAnchor="middle" fontSize="9" fill="currentColor" opacity={0.6}>
                          0°
                        </text>
                      </svg>

                      <div className="cmp-probe-stats">
                        <span>Δpan: <b>{lp.pan_spread_deg.toFixed(2)}°</b></span>
                        <span>L1(L,R): <b>{lp.l1_lr_deg.toFixed(2)}°</b></span>
                        <span>
                          {isEn ? 'Monotonic:' : '单调:'}{' '}
                          <b>{lp.pan_monotonic_strict ? (lp.pan_physical_left_gt_mid_gt_right ? 'L>M>R ✓' : '✓') : '✗'}</b>
                        </span>
                      </div>
                    </div>
                  )
                })}
              </div>
            </section>
          )}
        </>
      )}
    </div>
  )
}
