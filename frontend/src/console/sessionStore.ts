/**
 * Shared browser-tab session ID manager so:
 * - Opening a fresh tab starts a cleanly separated, timestamped session (`sess-YYYYMMDD-HHMMSS-xxxx`)
 * - Clicking "新对话" creates a brand-new session while keeping older sessions in the Logs sidebar
 * - Switching between 3D Factory Mode <-> Naive Mode in the same tab preserves the active session
 */

const STORAGE_KEY = 'alice_active_session_id_v1'

function formatSessionTimestamp(now: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0')
  return (
    `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}` +
    `-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`
  )
}

export function generateSessionId(now: Date = new Date()): string {
  const rand = Math.random().toString(16).slice(2, 6).padEnd(4, '0')
  return `sess-${formatSessionTimestamp(now)}-${rand}`
}

export function getOrCreateActiveSessionId(): string {
  try {
    const existing = window.sessionStorage.getItem(STORAGE_KEY)
    if (existing && existing.trim()) {
      return existing.trim()
    }
    const fresh = generateSessionId()
    window.sessionStorage.setItem(STORAGE_KEY, fresh)
    return fresh
  } catch {
    return generateSessionId()
  }
}

export function createNewActiveSessionId(): string {
  const fresh = generateSessionId()
  try {
    window.sessionStorage.setItem(STORAGE_KEY, fresh)
  } catch {
    /* ignore storage quota/privacy restrictions */
  }
  return fresh
}
