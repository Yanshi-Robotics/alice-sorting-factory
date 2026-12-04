import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react'
import { EngineeringConsole } from './console/EngineeringConsole'
import type { UiBootMode } from './types/factory'

// Strict bundle isolation: direct Naive Mode boots NEVER load Three.js, R3F, VRM, or postprocessing chunks!
const LazyCyberFactoryApp = lazy(() => import('./stage/CyberFactoryApp'))

declare global {
  interface Window {
    __ALICE_BOOT_MODE__?: string
  }
}

/**
 * Resolve active UI boot mode with strict precedence:
 * 1. Explicit URL query (`?mode=naive` -> `'naive'`; `?mode=3d-factory` or `?gate=s1` -> `'3d-factory'`)
 * 2. Server-injected runtime global `window.__ALICE_BOOT_MODE__` (`scripts/launch.py [--mode] 3d-factory|naive`)
 * 3. Vite dev environment variable `VITE_DEFAULT_UI_MODE` (`scripts/dev.py [--mode] 3d-factory|naive`)
 * 4. Default `'3d-factory'` (3D Factory Mode: Cyber Gate & Sorting Workshop)
 */
export function resolveBootMode(
  search: string,
  injectedMode?: string | null,
  envMode?: string | null,
): UiBootMode {
  const params = new URLSearchParams(search)
  const queryMode = (params.get('mode') ?? '').trim().toLowerCase()
  const gateS1 = params.get('gate') === 's1'

  if (queryMode === 'naive') {
    return 'naive'
  }
  if (queryMode === '3d-factory' || gateS1) {
    return '3d-factory'
  }

  const injected = (injectedMode ?? '').trim().toLowerCase()
  if (injected === 'naive') {
    return 'naive'
  }
  if (injected === '3d-factory') {
    return '3d-factory'
  }

  const env = (envMode ?? '').trim().toLowerCase()
  if (env === 'naive') {
    return 'naive'
  }
  return '3d-factory'
}

function readInitialMode(): UiBootMode {
  const search = typeof window !== 'undefined' ? window.location.search : ''
  const injected = typeof window !== 'undefined' ? window.__ALICE_BOOT_MODE__ : undefined
  const envMode = import.meta.env.VITE_DEFAULT_UI_MODE as string | undefined
  return resolveBootMode(search, injected, envMode)
}

export default function App() {
  const [viewMode, setViewMode] = useState<UiBootMode>(readInitialMode)
  // True ONLY when switching back from in-app Naive Mode to 3D Factory Mode without unloading the page.
  // Any fresh page load or browser refresh (F5/Ctrl+R) starts with false -> mandatory Gate security check!
  const [allowResumeLiveWorkshop, setAllowResumeLiveWorkshop] = useState<boolean>(false)
  const unloadBeaconSentRef = useRef<boolean>(false)

  // Always disconnect SO-101 hardware + release all 3 V4L2 camera channels on browser refresh or tab close.
  // In-app 3D Factory Mode <-> Naive Mode switches never fire pagehide/beforeunload, preserving active sessions smoothly.
  useEffect(() => {
    if (typeof window === 'undefined') return
    const params = new URLSearchParams(window.location.search)
    if (params.get('gate') === 's1' || params.get('qaPreview')) return

    const sendUnloadDisconnect = () => {
      if (unloadBeaconSentRef.current) return
      unloadBeaconSentRef.current = true
      const body = JSON.stringify({ reason: 'page_unload', safe_park_first: true })
      let queued = false
      try {
        if (typeof navigator !== 'undefined' && typeof navigator.sendBeacon === 'function') {
          queued = navigator.sendBeacon(
            '/api/vla/disconnect',
            new Blob([body], { type: 'application/json' }),
          )
        }
      } catch {
        queued = false
      }
      if (!queued) {
        try {
          void fetch('/api/vla/disconnect', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body,
            keepalive: true,
          })
        } catch {
          /* ignore */
        }
      }
    }

    const onPageShow = () => {
      unloadBeaconSentRef.current = false
    }

    window.addEventListener('pagehide', sendUnloadDisconnect)
    window.addEventListener('beforeunload', sendUnloadDisconnect)
    window.addEventListener('pageshow', onPageShow)
    return () => {
      window.removeEventListener('pagehide', sendUnloadDisconnect)
      window.removeEventListener('beforeunload', sendUnloadDisconnect)
      window.removeEventListener('pageshow', onPageShow)
    }
  }, [])

  const switchViewMode = useCallback((next: UiBootMode) => {
    setAllowResumeLiveWorkshop(next === '3d-factory')
    setViewMode(next)
    if (typeof window !== 'undefined') {
      const url = new URL(window.location.href)
      if (next === 'naive') {
        url.searchParams.set('mode', 'naive')
        url.searchParams.delete('gate')
        url.searchParams.delete('qaPreview')
      } else {
        url.searchParams.delete('mode')
      }
      window.history.replaceState(null, '', `${url.pathname}${url.search}${url.hash}`)
    }
  }, [])

  // Keep browser Back/Forward navigation synchronized cleanly
  useEffect(() => {
    if (typeof window === 'undefined') return
    const onPop = () => setViewMode(readInitialMode())
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  if (viewMode === 'naive') {
    return <EngineeringConsole onSwitchTo3dFactory={() => switchViewMode('3d-factory')} />
  }

  return (
    <Suspense
      fallback={
        <div className="factory-boot-splash" role="status">
          <div className="boot-splash-card">
            <div className="card-eyebrow">STATION-01 // ALICE SORTING FACTORY · 3D FACTORY MODE</div>
            <strong>正在加载 3D 赛博分拣工厂与废土值守官 Alice…</strong>
          </div>
        </div>
      }
    >
      <LazyCyberFactoryApp
        allowResumeLiveWorkshop={allowResumeLiveWorkshop}
        onSwitchToNaive={() => switchViewMode('naive')}
      />
    </Suspense>
  )
}
