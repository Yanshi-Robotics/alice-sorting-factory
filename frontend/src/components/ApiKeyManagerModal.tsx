import { useCallback, useEffect, useState } from 'react'

export interface KeyReadinessEntry {
  provider: string
  source: 'env' | 'env_and_dot_key' | 'dot_api_key' | 'env_local' | 'key_dir' | 'missing' | string
  env_var: string
  file_name: string
  ready: boolean
  size_bytes: number
  local_override_present?: boolean
  shadowed_by_env?: boolean
}

interface ApiKeyManagerModalProps {
  open: boolean
  onClose: () => void
  onKeysChanged: () => void
}

const PROVIDERS: Array<{ id: 'openai' | 'deepseek' | 'gemini'; name: string; keyFile: string; modelsHint: string }> = [
  {
    id: 'openai',
    name: 'OpenAI API',
    keyFile: '.api.key/openai.key',
    modelsHint: 'gpt-6.2-sol / gpt-6.2-astra / gpt-5.4 / Vision',
  },
  {
    id: 'deepseek',
    name: 'DeepSeek API',
    keyFile: '.api.key/deepseek.key',
    modelsHint: 'deepseek-v4-pro / deepseek-flash（国内直连 + 原生 CoT & Vision）',
  },
  {
    id: 'gemini',
    name: 'Gemini API',
    keyFile: '.api.key/gemini.key',
    modelsHint: 'gemini-3.8-live / gemini-3.8-flash',
  },
]

function sourceLabel(src: string): string {
  switch (src) {
    case 'env_and_dot_key':
      return '系统进程环境 + .api.key/ (已同步)'
    case 'dot_api_key':
      return '.api.key/ 独立密钥文件 (0600)'
    case 'env':
      return '系统进程环境变量'
    case 'key_dir':
      return '外部共享密钥库（只读）'
    case 'env_local':
      return '兼容 .env.local (0600)'
    default:
      return '未配置'
  }
}

export function ApiKeyManagerModal({ open, onClose, onKeysChanged }: ApiKeyManagerModalProps) {
  const [keys, setKeys] = useState<Record<string, KeyReadinessEntry>>({})
  const [drafts, setDrafts] = useState<Record<string, string>>({ openai: '', deepseek: '', gemini: '' })
  const [busy, setBusy] = useState<string | null>(null)
  const [feedback, setFeedback] = useState<string>('')

  const loadKeys = useCallback(async () => {
    try {
      const r = await fetch('/api/keys')
      if (r.ok) {
        const d = (await r.json()) as { keys?: Record<string, KeyReadinessEntry> }
        if (d.keys) setKeys(d.keys)
      }
    } catch {
      setFeedback('无法读取 /api/keys 状态，请确认后端服务在线。')
    }
  }, [])

  useEffect(() => {
    if (open) {
      setFeedback('')
      void loadKeys()
    }
  }, [open, loadKeys])

  if (!open) return null

  const saveKey = async (provider: 'openai' | 'deepseek' | 'gemini') => {
    const val = (drafts[provider] || '').trim()
    if (!val) return
    setBusy(provider)
    setFeedback('')
    try {
      const r = await fetch('/api/keys', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider, api_key: val }),
      })
      const text = await r.text()
      let d: Record<string, unknown> = {}
      try {
        d = JSON.parse(text) as Record<string, unknown>
      } catch {
        d = { detail: text.slice(0, 160) }
      }
      if (!r.ok) {
        setFeedback(`保存失败：${String(d.detail ?? r.status)}`)
      } else {
        setDrafts((prev) => ({ ...prev, [provider]: '' }))
        const nextKeys = d.keys as Record<string, KeyReadinessEntry> | undefined
        if (nextKeys) setKeys(nextKeys)
        setFeedback(
          `已立即注入当前系统环境变量 (${nextKeys?.[provider]?.env_var ?? provider.toUpperCase()}) 并以 0600 权限写入 .api.key/${provider}.key。`,
        )
        onKeysChanged()
      }
    } catch (err) {
      setFeedback(`网络或服务错误：${String(err)}`)
    } finally {
      setBusy(null)
    }
  }

  const clearLocalOverride = async (provider: 'openai' | 'deepseek' | 'gemini') => {
    setBusy(`del-${provider}`)
    setFeedback('')
    try {
      const r = await fetch(`/api/keys/${provider}?protect_active=true`, { method: 'DELETE' })
      const d = (await r.json()) as { keys?: Record<string, KeyReadinessEntry>; detail?: string }
      if (r.ok && d.keys) {
        setKeys(d.keys)
        setFeedback(`已清除 .api.key/${provider}.key 与网页注入的环境变量（外部只读密钥库不受影响）。`)
        onKeysChanged()
      } else {
        setFeedback(`清除失败：${d.detail ?? r.status}`)
      }
    } catch (err) {
      setFeedback(`清除失败：${String(err)}`)
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="eng-modal-backdrop" style={{ zIndex: 90 }} onMouseDown={onClose}>
      <div
        className="eng-modal"
        role="dialog"
        aria-modal="true"
        aria-label="独立 API Key 密钥管理 (.api.key & 系统环境)"
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="eng-modal-hd">
          <div>
            <strong>独立 API Key 管理（.api.key/ 目录 &amp; 系统进程环境直通）</strong>
            <div className="eng-modal-sub">与 config/config.yaml 彻底物理隔离 · 零明文回传浏览器</div>
          </div>
          <button type="button" className="eng-btn" onClick={onClose}>
            关闭 (Esc)
          </button>
        </div>

        <div className="eng-security-banner">
          <strong>两种配置方式（任选其一）：</strong>
          <span>
            ① 手工文件：直接在项目根目录 <code>.api.key/</code> 下创建 <code>openai.key</code> / <code>deepseek.key</code> /{' '}
            <code>gemini.key</code> 粘贴密钥；
            ② 网页录入：在下方粘贴保存，后端会<strong>立即写入当前系统进程环境变量</strong>并以 <code>0600</code> 权限保存至{' '}
            <code>.api.key/</code>。
          </span>
        </div>

        <div className="eng-key-list">
          {PROVIDERS.map((p) => {
            const info = keys[p.id]
            const ready = Boolean(info?.ready)
            const canClearLocal =
              info?.source === 'dot_api_key' ||
              info?.source === 'env_and_dot_key' ||
              info?.source === 'env_local' ||
              Boolean(info?.local_override_present)
            return (
              <div key={p.id} className="eng-key-card">
                <div className="eng-key-top">
                  <div>
                    <strong>{p.name}</strong>
                    <span className="eng-key-hint">
                      文件: <code>{p.keyFile}</code> · {p.modelsHint}
                    </span>
                  </div>
                  <div className="eng-key-badges">
                    <span className={`eng-pill ${ready ? 'ok' : 'miss'}`}>{ready ? '已就绪 ✓' : '未配置'}</span>
                    <span className="eng-pill neutral">{sourceLabel(info?.source ?? 'missing')}</span>
                  </div>
                </div>
                <div className="eng-key-form">
                  <input
                    type="password"
                    autoComplete="off"
                    className="eng-input"
                    value={drafts[p.id] || ''}
                    onChange={(e) => setDrafts((prev) => ({ ...prev, [p.id]: e.target.value }))}
                    placeholder={`粘贴 ${info?.env_var ?? ''}（将立即写入系统环境与 ${p.keyFile}）`}
                  />
                  <button
                    type="button"
                    className="eng-btn primary"
                    disabled={busy !== null || !(drafts[p.id] || '').trim()}
                    onClick={() => void saveKey(p.id)}
                  >
                    写入环境 &amp; 保存
                  </button>
                  {canClearLocal && (
                    <button
                      type="button"
                      className="eng-btn"
                      disabled={busy !== null}
                      onClick={() => void clearLocalOverride(p.id)}
                    >
                      清除本地密钥
                    </button>
                  )}
                </div>
              </div>
            )
          })}
        </div>

        {feedback && <div className="eng-modal-feedback">{feedback}</div>}
      </div>
    </div>
  )
}
