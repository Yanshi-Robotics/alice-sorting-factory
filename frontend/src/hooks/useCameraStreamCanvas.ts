import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { shouldReconnectCameraWs } from '../console/estopGateState'
import type { WorkerState } from '../types/factory'

export type CameraFeedRole = 'top' | 'wrist' | 'main'

const BYTE_TO_ROLE: Record<number, CameraFeedRole> = {
  0: 'top',
  1: 'wrist',
  2: 'main',
}

interface RoleCanvasBundle {
  canvas: HTMLCanvasElement
  ctx: CanvasRenderingContext2D | null
  texture: THREE.CanvasTexture
  decoding: boolean
  lastFrameAtMs: number
}

export interface CameraStreamCanvases {
  textures: Record<CameraFeedRole, THREE.CanvasTexture | null>
  liveStatus: Record<CameraFeedRole, boolean>
  wsConnected: boolean
}

function makeRoleBundle(width: number, height: number): RoleCanvasBundle | null {
  if (typeof document === 'undefined') return null
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')
  const texture = new THREE.CanvasTexture(canvas)
  texture.colorSpace = THREE.SRGBColorSpace
  texture.flipY = true
  texture.minFilter = THREE.LinearFilter
  texture.magFilter = THREE.LinearFilter
  texture.anisotropy = 4
  texture.generateMipmaps = false
  return { canvas, ctx, texture, decoding: false, lastFrameAtMs: 0 }
}

/**
 * Decodes multiplexed binary `/ws/cameras?roles=top,wrist,main&fps=12` directly onto
 * three GPU-ready `THREE.CanvasTexture` surfaces for the 3-screen control-room monitor rig.
 *
 * Strictly honors Phase 1's `shouldReconnectCameraWs` rule (never reconnects after 4000
 * or while hardware is disconnected).
 */
export function useCameraStreamCanvas(opts: {
  enabled: boolean
  workerState: WorkerState
  fps?: number
}): CameraStreamCanvases {
  const { enabled, workerState, fps = 12 } = opts
  const workerStateRef = useRef<WorkerState>(workerState)
  workerStateRef.current = workerState

  const [wsConnected, setWsConnected] = useState(false)
  const [liveStatus, setLiveStatus] = useState<Record<CameraFeedRole, boolean>>({
    top: false,
    wrist: false,
    main: false,
  })

  const bundles = useMemo<Record<CameraFeedRole, RoleCanvasBundle | null>>(
    () => ({
      main: makeRoleBundle(640, 480),
      top: makeRoleBundle(512, 384),
      wrist: makeRoleBundle(512, 384),
    }),
    [],
  )

  useEffect(() => {
    return () => {
      bundles.main?.texture.dispose()
      bundles.top?.texture.dispose()
      bundles.wrist?.texture.dispose()
    }
  }, [bundles])

  useEffect(() => {
    if (!enabled || typeof window === 'undefined') {
      setWsConnected(false)
      setLiveStatus({ top: false, wrist: false, main: false })
      return
    }

    let closed = false
    let ws: WebSocket | null = null
    let reconnectTimer: number | null = null

    const staleTimer = window.setInterval(() => {
      const now = performance.now()
      const nextTop = Boolean(bundles.top && now - bundles.top.lastFrameAtMs < 3200)
      const nextWrist = Boolean(bundles.wrist && now - bundles.wrist.lastFrameAtMs < 3200)
      const nextMain = Boolean(bundles.main && now - bundles.main.lastFrameAtMs < 3200)
      setLiveStatus((prev) =>
        prev.top === nextTop && prev.wrist === nextWrist && prev.main === nextMain
          ? prev
          : { top: nextTop, wrist: nextWrist, main: nextMain },
      )
    }, 1000)

    const drawOverlayBadge = (
      ctx: CanvasRenderingContext2D,
      w: number,
      h: number,
      role: CameraFeedRole,
    ) => {
      const accent = role === 'top' ? '#38dcf4' : role === 'wrist' ? '#f4be48' : '#22f09c'
      const tag =
        role === 'top'
          ? 'TOP · 俯视 [AI]'
          : role === 'wrist'
            ? 'WRIST · 腕部 [AI]'
            : 'MAIN · 第三视角 [LIVE]'
      ctx.fillStyle = 'rgba(6, 11, 18, 0.72)'
      ctx.fillRect(10, 10, 212, 28)
      ctx.fillStyle = accent
      ctx.beginPath()
      ctx.arc(24, 24, 4.5, 0, Math.PI * 2)
      ctx.fill()
      ctx.fillStyle = '#e8f6ff'
      ctx.font = '700 13px ui-monospace, SFMono-Regular, Menlo, monospace'
      ctx.textAlign = 'left'
      ctx.textBaseline = 'middle'
      ctx.fillText(tag, 36, 24)

      // Subtle corner crosshair
      ctx.strokeStyle = accent
      ctx.lineWidth = 1.6
      ctx.strokeRect(4, 4, w - 8, h - 8)
    }

    const connect = () => {
      if (closed) return
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
      const url = `${proto}://${window.location.host}/ws/cameras?roles=top,wrist,main&fps=${fps}`
      ws = new WebSocket(url)
      ws.binaryType = 'arraybuffer'

      ws.onopen = () => {
        if (!closed) setWsConnected(true)
      }

      ws.onmessage = (ev) => {
        if (closed || !(ev.data instanceof ArrayBuffer)) return
        const bytes = new Uint8Array(ev.data)
        if (bytes.byteLength < 8) return
        const role = BYTE_TO_ROLE[bytes[0]]
        if (!role) return
        const bundle = bundles[role]
        if (!bundle || !bundle.ctx || bundle.decoding) return

        bundle.decoding = true
        const blob = new Blob([bytes.subarray(1)], { type: 'image/jpeg' })
        createImageBitmap(blob)
          .then((bmp) => {
            if (!closed && bundle.ctx) {
              const { width, height } = bundle.canvas
              bundle.ctx.drawImage(bmp, 0, 0, width, height)
              drawOverlayBadge(bundle.ctx, width, height, role)
              bundle.texture.needsUpdate = true
              bundle.lastFrameAtMs = performance.now()
              setLiveStatus((prev) => (prev[role] ? prev : { ...prev, [role]: true }))
            }
            bmp.close()
          })
          .catch(() => {
            /* drop malformed frame silently */
          })
          .finally(() => {
            bundle.decoding = false
          })
      }

      ws.onclose = (ev) => {
        if (!closed) setWsConnected(false)
        if (
          shouldReconnectCameraWs({
            effectClosed: closed,
            closeCode: ev.code,
            workerState: workerStateRef.current,
          })
        ) {
          reconnectTimer = window.setTimeout(connect, 1400)
        }
      }

      ws.onerror = () => {
        ws?.close()
      }
    }

    connect()
    return () => {
      closed = true
      window.clearInterval(staleTimer)
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer)
      if (ws) {
        ws.onopen = null
        ws.onmessage = null
        ws.onclose = null
        ws.onerror = null
        ws.close()
      }
    }
  }, [enabled, fps, bundles])

  const textures = useMemo<Record<CameraFeedRole, THREE.CanvasTexture | null>>(
    () => ({
      main: bundles.main?.texture ?? null,
      top: bundles.top?.texture ?? null,
      wrist: bundles.wrist?.texture ?? null,
    }),
    [bundles],
  )

  return { textures, liveStatus, wsConnected }
}
