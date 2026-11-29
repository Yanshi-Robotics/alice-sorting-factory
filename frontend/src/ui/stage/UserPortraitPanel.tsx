import { useEffect, useRef } from 'react'
import type { FaceLookAtStatus } from '../../core/presence/useFaceLookAt'

export interface UserPortraitPanelProps {
  active: boolean
  deviceId?: string
  status: FaceLookAtStatus
  facePresent: boolean
  onVideoElementChange: (el: HTMLVideoElement | null) => void
  onDisable: () => void
}

export function UserPortraitPanel({
  active,
  deviceId,
  status,
  facePresent,
  onVideoElementChange,
  onDisable,
}: UserPortraitPanelProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null)

  useEffect(() => {
    if (!active) {
      onVideoElementChange(null)
      return
    }
    let stopped = false
    let stream: MediaStream | null = null

    const startCam = async () => {
      try {
        if (!navigator.mediaDevices?.getUserMedia) return
        const videoConstraint: MediaTrackConstraints = deviceId
          ? { width: { ideal: 320 }, height: { ideal: 240 }, deviceId: { exact: deviceId } }
          : { width: { ideal: 320 }, height: { ideal: 240 }, facingMode: 'user' }
        stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraint,
          audio: false,
        })
        if (stopped) {
          stream.getTracks().forEach((t) => t.stop())
          return
        }
        const el = videoRef.current
        if (el) {
          el.srcObject = stream
          await el.play().catch(() => {})
          onVideoElementChange(el)
        }
      } catch {
        onVideoElementChange(null)
      }
    }

    void startCam()
    return () => {
      stopped = true
      onVideoElementChange(null)
      if (stream) stream.getTracks().forEach((t) => t.stop())
      if (videoRef.current) videoRef.current.srcObject = null
    }
  }, [active, deviceId, onVideoElementChange])

  if (!active) return null

  return (
    <aside className="user-portrait-pip" aria-label="本地操作员视线追踪画面">
      <video ref={videoRef} className="user-portrait-video" playsInline muted autoPlay />
      <div className="user-portrait-bar">
        <span className={`portrait-dot ${facePresent ? 'present' : status === 'tracking' ? 'tracking' : ''}`} />
        <span>{facePresent ? '已锁定视线' : status === 'tracking' ? '寻人中' : '镜头初始化'}</span>
        <button type="button" className="portrait-close" onClick={onDisable} title="关闭视线追踪">
          ✕
        </button>
      </div>
    </aside>
  )
}
