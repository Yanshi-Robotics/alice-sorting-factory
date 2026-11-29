import { useEffect, useRef, useState, type MutableRefObject } from 'react'

export interface FaceGazePoint {
  x: number
  y: number
  confidence: number
  source: 'mediapipe' | 'pointer' | 'idle'
  updatedAtMs: number
}

export type FaceLookAtStatus = 'idle' | 'tracking' | 'fallback'

interface UseFaceLookAtOptions {
  videoElement: HTMLVideoElement | null
  active: boolean
  intervalMs?: number
}

const DEFAULT_GAZE: FaceGazePoint = {
  x: 0,
  y: 0,
  confidence: 0,
  source: 'idle',
  updatedAtMs: 0,
}

export const MEDIAPIPE_LOCAL_WASM_ROOT = '/mediapipe/wasm'
export const MEDIAPIPE_FACE_MODEL_URL = '/mediapipe/models/blaze_face_short_range.tflite'
export const FACE_PRESENT_CONFIRM_MS = 1200
export const FACE_ABSENT_CONFIRM_MS = 4000
const POINTER_IDLE_DECAY_MS = 2500

function clampSigned(v: number): number {
  if (!Number.isFinite(v)) return 0
  return v < -1 ? -1 : v > 1 ? 1 : v
}

export class FacePresenceDebouncer {
  private present = false
  private detectStartMs: number | null = null
  private absenceStartMs: number | null = null
  private readonly confirmPresentMs: number
  private readonly confirmAbsentMs: number

  constructor(confirmPresentMs = FACE_PRESENT_CONFIRM_MS, confirmAbsentMs = FACE_ABSENT_CONFIRM_MS) {
    this.confirmPresentMs = confirmPresentMs
    this.confirmAbsentMs = confirmAbsentMs
  }

  isPresent(): boolean {
    return this.present
  }

  reset(): boolean {
    this.present = false
    this.detectStartMs = null
    this.absenceStartMs = null
    return this.present
  }

  update(faceDetected: boolean, nowMs: number): boolean {
    if (faceDetected) {
      this.absenceStartMs = null
      if (!this.present) {
        if (this.detectStartMs === null) this.detectStartMs = nowMs
        else if (nowMs - this.detectStartMs >= this.confirmPresentMs) this.present = true
      }
    } else {
      this.detectStartMs = null
      if (this.present) {
        if (this.absenceStartMs === null) this.absenceStartMs = nowMs
        else if (nowMs - this.absenceStartMs >= this.confirmAbsentMs) this.present = false
      }
    }
    return this.present
  }
}

/**
 * Throttled (~12-15 FPS) 100% offline operator face tracker driving VRM 1.0 eye contact (`vrm.lookAt`)
 * with pointer fallback when user camera is disabled.
 */
export function useFaceLookAt({
  videoElement,
  active,
  intervalMs = 74,
}: UseFaceLookAtOptions): {
  gazeRef: MutableRefObject<FaceGazePoint>
  status: FaceLookAtStatus
  facePresent: boolean
} {
  const gazeRef = useRef<FaceGazePoint>({ ...DEFAULT_GAZE })
  const [status, setStatus] = useState<FaceLookAtStatus>('idle')
  const [facePresent, setFacePresent] = useState(false)

  useEffect(() => {
    if (typeof window === 'undefined') return
    const onPointerMove = (ev: PointerEvent) => {
      if (gazeRef.current.source === 'mediapipe' && performance.now() - gazeRef.current.updatedAtMs < 600) {
        return
      }
      const w = Math.max(1, window.innerWidth)
      const h = Math.max(1, window.innerHeight)
      gazeRef.current = {
        x: clampSigned((ev.clientX / w - 0.5) * 1.4),
        y: clampSigned(-(ev.clientY / h - 0.45) * 1.2),
        confidence: 0.45,
        source: 'pointer',
        updatedAtMs: performance.now(),
      }
    }
    const decayTimer = setInterval(() => {
      const cur = gazeRef.current
      if (cur.source === 'pointer' && performance.now() - cur.updatedAtMs > POINTER_IDLE_DECAY_MS) {
        const nextX = Math.abs(cur.x) < 0.01 ? 0 : cur.x * 0.72
        const nextY = Math.abs(cur.y) < 0.01 ? 0 : cur.y * 0.72
        gazeRef.current = {
          x: nextX,
          y: nextY,
          confidence: nextX === 0 && nextY === 0 ? 0 : cur.confidence * 0.8,
          source: nextX === 0 && nextY === 0 ? 'idle' : 'pointer',
          updatedAtMs: cur.updatedAtMs,
        }
      }
    }, 220)
    window.addEventListener('pointermove', onPointerMove, { passive: true })
    return () => {
      clearInterval(decayTimer)
      window.removeEventListener('pointermove', onPointerMove)
    }
  }, [])

  useEffect(() => {
    if (!active || !videoElement) {
      setStatus('idle')
      setFacePresent(false)
      return
    }
    let cancelled = false
    let rafId = 0
    let lastDetectMs = 0
    const debouncer = new FacePresenceDebouncer()
    let lastReportedPresent = false
    let detector: {
      detectForVideo: (
        v: HTMLVideoElement,
        ts: number,
      ) => {
        detections?: Array<{
          boundingBox?: { originX: number; originY: number; width: number; height: number }
          categories?: Array<{ score?: number }>
        }>
      }
      close?: () => void
    } | null = null

    const startDetector = async () => {
      try {
        const vision = await import('@mediapipe/tasks-vision')
        if (cancelled) return
        const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_LOCAL_WASM_ROOT)
        if (cancelled) return
        const created = await vision.FaceDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MEDIAPIPE_FACE_MODEL_URL, delegate: 'CPU' },
          runningMode: 'VIDEO',
          minDetectionConfidence: 0.45,
        })
        if (cancelled) {
          created.close?.()
          return
        }
        detector = created
        setStatus('tracking')

        const tick = (now: number) => {
          if (cancelled || !detector) return
          if (
            now - lastDetectMs >= intervalMs &&
            videoElement.readyState >= 2 &&
            videoElement.videoWidth > 0 &&
            videoElement.videoHeight > 0
          ) {
            lastDetectMs = now
            try {
              const res = detector.detectForVideo(videoElement, now)
              const face = res.detections?.[0]
              const detected = Boolean(face?.boundingBox)
              const nextPresent = debouncer.update(detected, now)
              if (nextPresent !== lastReportedPresent) {
                lastReportedPresent = nextPresent
                setFacePresent(nextPresent)
              }
              if (face?.boundingBox) {
                const { originX, originY, width, height } = face.boundingBox
                const cx = (originX + width * 0.5) / videoElement.videoWidth
                const cy = (originY + height * 0.42) / videoElement.videoHeight
                const gx = clampSigned((0.5 - cx) * 2.0)
                const gy = clampSigned((0.46 - cy) * 1.8)
                gazeRef.current = {
                  x: gazeRef.current.x * 0.45 + gx * 0.55,
                  y: gazeRef.current.y * 0.45 + gy * 0.55,
                  confidence: face.categories?.[0]?.score ?? 0.8,
                  source: 'mediapipe',
                  updatedAtMs: now,
                }
              }
            } catch {
              /* skip transient frame */
            }
          }
          rafId = requestAnimationFrame(tick)
        }
        rafId = requestAnimationFrame(tick)
      } catch {
        if (!cancelled) {
          setStatus('fallback')
          setFacePresent(false)
        }
      }
    }

    void startDetector()
    return () => {
      cancelled = true
      if (rafId) cancelAnimationFrame(rafId)
      try {
        detector?.close?.()
      } catch {
        /* ignore */
      }
      detector = null
    }
  }, [active, videoElement, intervalMs])

  return { gazeRef, status, facePresent }
}
