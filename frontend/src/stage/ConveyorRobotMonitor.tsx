import { memo, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import { useGLTF } from '@react-three/drei'
import * as THREE from 'three'
import type { ArmPoseState, FactoryDebugMode, StationInventory } from '../types/factory'
import type { CameraFeedRole } from '../hooks/useCameraStreamCanvas'
import { ModelErrorBoundary } from './FactoryEnvironment'
import {
  MONITOR_POSITION,
  MONITOR_ROTATION,
  MONITOR_SCALE,
  TRI_MONITOR_CONSOLE_GLB_URL,
} from './sceneConfig'

export const TRI_MONITOR_SCREEN_MESHES: Record<CameraFeedRole, string> = {
  main: 'Monitor_Screen_Main',
  top: 'Monitor_Screen_Top',
  wrist: 'Monitor_Screen_Wrist',
}

// Legacy alias kept for compatibility
export const INDUSTRIAL_MONITOR_SCREEN_MESH = TRI_MONITOR_SCREEN_MESHES.main
export const MONITOR_TEX_W = 640
export const MONITOR_TEX_H = 480
export const AUX_TEX_W = 512
export const AUX_TEX_H = 384

export interface CameraFeedDescriptor {
  online: boolean
  streamUrl: string
}

export interface ScreenVerificationResult {
  ok: boolean
  normalZ: number
  uvBounds: [number, number, number, number]
}

export interface ConveyorRobotMonitorProps {
  armPose: ArmPoseState
  inventory: StationInventory
  estopLatched: boolean
  inspectorOpen: boolean
  debugMode: FactoryDebugMode
  hardwareConnected?: boolean
  liveCameraTextures?: Partial<Record<CameraFeedRole, THREE.CanvasTexture | null>>
  liveCameraStatus?: Partial<Record<CameraFeedRole, boolean>>
  tabletopSource?: 'simulation' | 'camera'
  cameraFeeds?: Partial<Record<'main' | 'top' | 'wrist', CameraFeedDescriptor>>
  onInspectToggle?: () => void
  onScreenVerified?: (
    info: ScreenVerificationResult & { screens?: Partial<Record<CameraFeedRole, ScreenVerificationResult>> },
  ) => void
}

/**
 * Verify that each 3D monitor screen quad carries upright non-mirrored [0,0]..[1,1] UVs
 * and outward local +Z normal so live CanvasTexture / WebSocket camera feeds map 1:1 edge-to-edge.
 */
export function verifyMonitorScreenGeometryUvAndNormal(mesh: THREE.Mesh): ScreenVerificationResult {
  const geom = mesh.geometry
  const uvAttr = geom.attributes.uv
  const normAttr = geom.attributes.normal
  if (!uvAttr || !normAttr || uvAttr.count < 3) {
    return { ok: false, normalZ: 0, uvBounds: [0, 0, 0, 0] }
  }
  let minU = Infinity
  let maxU = -Infinity
  let minV = Infinity
  let maxV = -Infinity
  let sumNz = 0
  for (let i = 0; i < uvAttr.count; i += 1) {
    const u = uvAttr.getX(i)
    const v = uvAttr.getY(i)
    if (u < minU) minU = u
    if (u > maxU) maxU = u
    if (v < minV) minV = v
    if (v > maxV) maxV = v
    sumNz += normAttr.getZ(i)
  }
  const avgNz = sumNz / uvAttr.count
  const uvOk =
    Math.abs(minU) < 0.01 &&
    Math.abs(maxU - 1) < 0.01 &&
    Math.abs(minV) < 0.01 &&
    Math.abs(maxV - 1) < 0.01
  const normalOk = avgNz > 0.99
  return {
    ok: uvOk && normalOk,
    normalZ: avgNz,
    uvBounds: [minU, maxU, minV, maxV],
  }
}

interface CanvasFeed {
  canvas: HTMLCanvasElement
  ctx: CanvasRenderingContext2D | null
  texture: THREE.CanvasTexture
}

function createCanvasFeed(width: number, height: number): CanvasFeed | null {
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
  return { canvas, ctx, texture }
}

function drawMainStandbyFrame(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  armPose: ArmPoseState,
  inventory: StationInventory,
  estopLatched: boolean,
  hardwareConnected: boolean,
  phaseSec: number,
) {
  const bgGrad = ctx.createRadialGradient(w * 0.5, h * 0.44, 20, w * 0.5, h * 0.52, w * 0.68)
  bgGrad.addColorStop(0, '#18242e')
  bgGrad.addColorStop(0.55, '#0c131c')
  bgGrad.addColorStop(1, '#05080d')
  ctx.fillStyle = bgGrad
  ctx.fillRect(0, 0, w, h)

  // Perspective physical green cutting mat
  ctx.save()
  ctx.beginPath()
  ctx.moveTo(94, 108)
  ctx.lineTo(w - 94, 108)
  ctx.lineTo(w - 34, h - 76)
  ctx.lineTo(34, h - 76)
  ctx.closePath()
  const matGrad = ctx.createLinearGradient(0, 108, 0, h - 76)
  matGrad.addColorStop(0, '#0f3d2d')
  matGrad.addColorStop(0.5, '#15543e')
  matGrad.addColorStop(1, '#0c3024')
  ctx.fillStyle = matGrad
  ctx.fill()
  ctx.strokeStyle = 'rgba(130, 224, 184, 0.45)'
  ctx.lineWidth = 2
  ctx.stroke()

  ctx.strokeStyle = 'rgba(136, 232, 192, 0.14)'
  ctx.lineWidth = 1
  for (let i = 1; i < 8; i++) {
    const t = i / 8
    const y = 108 + (h - 184) * t
    ctx.beginPath()
    ctx.moveTo(94 - 60 * t, y)
    ctx.lineTo(w - 94 + 60 * t, y)
    ctx.stroke()
  }
  for (let i = 1; i < 10; i++) {
    const u = i / 10
    ctx.beginPath()
    ctx.moveTo(94 + (w - 188) * u, 108)
    ctx.lineTo(34 + (w - 68) * u, h - 76)
    ctx.stroke()
  }

  const bins: Array<[string, string, number, string, number]> = [
    ['BIN-01 L', 'MACADAMIA', inventory.bin_left, '#d48c52', 112],
    ['BIN-02 M', 'PUMPKIN', inventory.bin_middle, '#4ed28e', 252],
    ['BIN-03 R', 'TWIST', inventory.bin_right, '#f4be44', 392],
  ]
  for (const [code, sub, cnt, col, bx] of bins) {
    ctx.fillStyle = 'rgba(0, 0, 0, 0.48)'
    ctx.fillRect(bx + 6, 128, 128, 62)
    const binGrad = ctx.createLinearGradient(bx, 118, bx, 182)
    binGrad.addColorStop(0, '#24303e')
    binGrad.addColorStop(1, '#121821')
    ctx.fillStyle = binGrad
    ctx.fillRect(bx, 118, 126, 64)
    ctx.fillStyle = '#090e14'
    ctx.fillRect(bx + 8, 126, 110, 44)
    ctx.strokeStyle = col
    ctx.lineWidth = 2.2
    ctx.strokeRect(bx, 118, 126, 64)
    ctx.textAlign = 'left'
    ctx.fillStyle = col
    ctx.font = '700 15px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.fillText(code, bx + 12, 144)
    ctx.fillStyle = '#c8e0ec'
    ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.fillText(`${sub} · ${cnt}`, bx + 12, 164)
  }

  const pouches: Array<[number, number, string, string, number]> = [
    [186, 268, '#8c5832', '#c88c5c', -0.18],
    [320, 294, '#2f7a52', '#64c690', 0.14],
    [452, 260, '#b88622', '#f2c65a', -0.08],
  ]
  for (const [px, py, baseCol, hiCol, ang] of pouches) {
    ctx.save()
    ctx.translate(px, py)
    ctx.rotate(ang)
    ctx.fillStyle = 'rgba(0,0,0,0.42)'
    ctx.fillRect(-24, -12, 54, 34)
    const pg = ctx.createLinearGradient(-26, -16, 26, 18)
    pg.addColorStop(0, hiCol)
    pg.addColorStop(0.45, baseCol)
    pg.addColorStop(1, '#1c1814')
    ctx.fillStyle = pg
    ctx.fillRect(-26, -16, 52, 32)
    ctx.strokeStyle = 'rgba(255,255,255,0.28)'
    ctx.lineWidth = 1.2
    ctx.strokeRect(-24, -14, 48, 28)
    ctx.restore()
  }

  const baseX = w * 0.5
  const baseY = h - 76
  const sway = estopLatched ? 0 : Math.sin(phaseSec * 0.85) * 30
  const elbowX = baseX + sway * 0.62
  const elbowY = baseY - 88
  const tipX = elbowX + sway * 0.72
  const tipY = elbowY - 68

  ctx.strokeStyle = 'rgba(0, 0, 0, 0.38)'
  ctx.lineWidth = 14
  ctx.lineCap = 'round'
  ctx.beginPath()
  ctx.moveTo(baseX + 10, baseY + 4)
  ctx.lineTo(elbowX + 14, elbowY + 12)
  ctx.lineTo(tipX + 12, tipY + 12)
  ctx.stroke()

  ctx.strokeStyle = '#2d3746'
  ctx.lineWidth = 12
  ctx.beginPath()
  ctx.moveTo(baseX, baseY)
  ctx.lineTo(elbowX, elbowY)
  ctx.lineTo(tipX, tipY)
  ctx.stroke()
  ctx.strokeStyle = '#7cd8f4'
  ctx.lineWidth = 2.5
  ctx.beginPath()
  ctx.moveTo(baseX - 2, baseY)
  ctx.lineTo(elbowX - 2, elbowY)
  ctx.lineTo(tipX - 2, tipY)
  ctx.stroke()

  ctx.strokeStyle = '#d4e2ec'
  ctx.lineWidth = 3.5
  ctx.beginPath()
  ctx.moveTo(tipX - 9, tipY)
  ctx.lineTo(tipX - 13, tipY - 18)
  ctx.moveTo(tipX + 9, tipY)
  ctx.lineTo(tipX + 13, tipY - 18)
  ctx.stroke()
  for (const [jx, jy, r] of [
    [baseX, baseY, 13],
    [elbowX, elbowY, 9],
    [tipX, tipY, 7],
  ]) {
    ctx.fillStyle = '#e8a836'
    ctx.beginPath()
    ctx.arc(jx, jy, r, 0, Math.PI * 2)
    ctx.fill()
    ctx.fillStyle = '#18202c'
    ctx.beginPath()
    ctx.arc(jx, jy, r * 0.45, 0, Math.PI * 2)
    ctx.fill()
  }
  ctx.restore()

  const vig = ctx.createRadialGradient(w * 0.5, h * 0.5, w * 0.28, w * 0.5, h * 0.5, w * 0.65)
  vig.addColorStop(0, 'rgba(0,0,0,0)')
  vig.addColorStop(1, 'rgba(0,0,0,0.48)')
  ctx.fillStyle = vig
  ctx.fillRect(0, 0, w, h)

  const accent = estopLatched ? '#ff3a54' : hardwareConnected ? '#22f09c' : '#32daf4'
  ctx.strokeStyle = accent
  ctx.lineWidth = 2.5
  const bLen = 22
  for (const [cx, cy, dx, dy] of [
    [16, 16, 1, 1],
    [w - 16, 16, -1, 1],
    [16, h - 16, 1, -1],
    [w - 16, h - 16, -1, -1],
  ]) {
    ctx.beginPath()
    ctx.moveTo(cx + dx * bLen, cy)
    ctx.lineTo(cx, cy)
    ctx.lineTo(cx, cy + dy * bLen)
    ctx.stroke()
  }

  ctx.fillStyle = 'rgba(7, 13, 20, 0.86)'
  ctx.fillRect(22, 22, w - 44, 42)
  ctx.fillStyle = estopLatched ? '#ff4258' : '#22f09c'
  ctx.beginPath()
  ctx.arc(40, 43, 5.5, 0, Math.PI * 2)
  ctx.fill()

  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'
  ctx.fillStyle = '#e2f8ff'
  ctx.font = '700 18px ui-monospace, SFMono-Regular, Menlo, monospace'
  ctx.fillText('CAM-MAIN // SO-101 HERO', 54, 44)

  ctx.textAlign = 'right'
  ctx.fillStyle = estopLatched ? '#ff6478' : '#f6c24a'
  ctx.font = '700 16px ui-monospace, SFMono-Regular, Menlo, monospace'
  ctx.fillText(
    estopLatched
      ? 'E-STOP HOLD'
      : hardwareConnected
        ? `${Math.max(30, armPose.control_hz || 30).toFixed(0)} Hz · ARMED`
        : 'STANDBY // WAITING CAM',
    w - 34,
    44,
  )

  ctx.fillStyle = 'rgba(7, 13, 20, 0.86)'
  ctx.fillRect(22, h - 62, w - 44, 40)
  ctx.textAlign = 'center'
  ctx.fillStyle = '#f6c456'
  ctx.font = '700 15px ui-monospace, SFMono-Regular, Menlo, monospace'
  ctx.fillText('3-SCREEN CONTROL BAY · CLICK TO INSPECT', w * 0.5, h - 42)
}

function drawAuxStandbyFrame(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  role: 'TOP' | 'WRIST',
  inventory: StationInventory,
  estopLatched: boolean,
  phaseSec: number,
) {
  const accent = estopLatched ? '#ff485e' : role === 'TOP' ? '#38dcf4' : '#f4be48'
  ctx.fillStyle = '#09111a'
  ctx.fillRect(0, 0, w, h)

  ctx.strokeStyle = 'rgba(54, 206, 232, 0.11)'
  ctx.lineWidth = 1
  for (let x = 28; x < w; x += 28) {
    ctx.beginPath()
    ctx.moveTo(x, 0)
    ctx.lineTo(x, h)
    ctx.stroke()
  }
  for (let y = 28; y < h; y += 28) {
    ctx.beginPath()
    ctx.moveTo(0, y)
    ctx.lineTo(w, y)
    ctx.stroke()
  }

  ctx.strokeStyle = accent
  ctx.lineWidth = 3
  ctx.strokeRect(10, 10, w - 20, h - 20)

  ctx.fillStyle = 'rgba(7, 13, 20, 0.88)'
  ctx.fillRect(16, 16, w - 32, 38)
  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'
  ctx.fillStyle = accent
  ctx.font = '700 19px ui-monospace, SFMono-Regular, Menlo, monospace'
  ctx.fillText(role === 'TOP' ? 'CAM-TOP // OVERHEAD' : 'CAM-WRIST // EYE-IN-HAND', 28, 35)

  const cx = w * 0.5
  const cy = h * 0.54
  if (role === 'TOP') {
    ctx.fillStyle = '#0e3226'
    ctx.fillRect(36, 68, w - 72, h - 116)
    ctx.strokeStyle = '#3cc28e'
    ctx.lineWidth = 2
    ctx.strokeRect(36, 68, w - 72, h - 116)
    const targets: Array<[number, number, string, string]> = [
      [112, 204, `MACA · ${inventory.guoren}`, '#d69058'],
      [256, 236, `PUMP · ${inventory.nangua}`, '#4cd290'],
      [392, 198, `TWIST · ${inventory.mahua}`, '#f4c048'],
    ]
    for (const [tx, ty, lbl, col] of targets) {
      ctx.strokeStyle = col
      ctx.lineWidth = 2.5
      ctx.strokeRect(tx - 46, ty - 24, 92, 48)
      ctx.fillStyle = col
      ctx.font = '700 13px ui-monospace, SFMono-Regular, Menlo, monospace'
      ctx.textAlign = 'center'
      ctx.fillText(lbl, tx, ty - 34)
    }
    ctx.textAlign = 'center'
    ctx.fillStyle = '#9fd8ea'
    ctx.font = '700 14px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.fillText('AI VISIBLE · VLM + SMOLVLA', cx, h - 28)
  } else {
    ctx.strokeStyle = 'rgba(246, 186, 62, 0.58)'
    ctx.lineWidth = 2.2
    ctx.beginPath()
    ctx.arc(cx, cy, 86, 0, Math.PI * 2)
    ctx.stroke()
    ctx.beginPath()
    ctx.arc(cx, cy, 42 + (estopLatched ? 0 : Math.sin(phaseSec * 1.8) * 3), 0, Math.PI * 2)
    ctx.stroke()
    ctx.strokeStyle = '#56e4f8'
    ctx.lineWidth = 4
    ctx.beginPath()
    ctx.moveTo(cx - 108, cy + 74)
    ctx.lineTo(cx - 54, cy + 16)
    ctx.moveTo(cx + 108, cy + 74)
    ctx.lineTo(cx + 54, cy + 16)
    ctx.stroke()
    ctx.textAlign = 'center'
    ctx.fillStyle = '#f4d48c'
    ctx.font = '700 14px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.fillText('GRIPPER ALIGN · ROT-180 LOCKED', cx, h - 28)
  }
}

function makeScreenMaterial(name: string, initialTex: THREE.Texture | null): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    name,
    color: new THREE.Color('#000000'),
    emissive: new THREE.Color('#ffffff'),
    emissiveMap: initialTex,
    emissiveIntensity: 0.94,
    roughness: 0.42,
    metalness: 0.0,
    envMapIntensity: 0.08,
    toneMapped: true,
  })
}

function ConveyorRobotMonitorInner({
  armPose,
  inventory,
  estopLatched,
  inspectorOpen,
  debugMode,
  hardwareConnected = false,
  liveCameraTextures,
  liveCameraStatus,
  onInspectToggle,
  onScreenVerified,
}: ConveyorRobotMonitorProps) {
  const gltf = useGLTF(TRI_MONITOR_CONSOLE_GLB_URL)
  const [hovered, setHovered] = useState(false)
  const lastDrawMsRef = useRef(-1000)

  const mainStandby = useMemo(() => createCanvasFeed(MONITOR_TEX_W, MONITOR_TEX_H), [])
  const topStandby = useMemo(() => createCanvasFeed(AUX_TEX_W, AUX_TEX_H), [])
  const wristStandby = useMemo(() => createCanvasFeed(AUX_TEX_W, AUX_TEX_H), [])

  const screenMats = useMemo(
    () => ({
      main: makeScreenMaterial('Mat_TriMon_Live_Main', mainStandby?.texture ?? null),
      top: makeScreenMaterial('Mat_TriMon_Live_Top', topStandby?.texture ?? null),
      wrist: makeScreenMaterial('Mat_TriMon_Live_Wrist', wristStandby?.texture ?? null),
    }),
    [mainStandby, topStandby, wristStandby],
  )

  // Hot-swap between live WebSocket camera textures and standby telemetry canvases with zero GPU reallocations
  useEffect(() => {
    const pick = (role: CameraFeedRole, fallback: THREE.Texture | null) =>
      liveCameraStatus?.[role] && liveCameraTextures?.[role] ? liveCameraTextures[role]! : fallback

    const nextMain = pick('main', mainStandby?.texture ?? null)
    const nextTop = pick('top', topStandby?.texture ?? null)
    const nextWrist = pick('wrist', wristStandby?.texture ?? null)

    if (screenMats.main.emissiveMap !== nextMain) {
      screenMats.main.emissiveMap = nextMain
      screenMats.main.needsUpdate = true
    }
    if (screenMats.top.emissiveMap !== nextTop) {
      screenMats.top.emissiveMap = nextTop
      screenMats.top.needsUpdate = true
    }
    if (screenMats.wrist.emissiveMap !== nextWrist) {
      screenMats.wrist.emissiveMap = nextWrist
      screenMats.wrist.needsUpdate = true
    }
  }, [liveCameraTextures, liveCameraStatus, screenMats, mainStandby, topStandby, wristStandby])

  const monitorSceneClone = useMemo(() => {
    const clone = gltf.scene.clone(true)
    const results: Partial<Record<CameraFeedRole, ScreenVerificationResult>> = {}

    clone.traverse((obj) => {
      const mesh = obj as THREE.Mesh
      if (!mesh.isMesh) return
      if (mesh.name === TRI_MONITOR_SCREEN_MESHES.main) {
        results.main = verifyMonitorScreenGeometryUvAndNormal(mesh)
        mesh.castShadow = false
        mesh.receiveShadow = false
        mesh.material = screenMats.main
      } else if (mesh.name === TRI_MONITOR_SCREEN_MESHES.top) {
        results.top = verifyMonitorScreenGeometryUvAndNormal(mesh)
        mesh.castShadow = false
        mesh.receiveShadow = false
        mesh.material = screenMats.top
      } else if (mesh.name === TRI_MONITOR_SCREEN_MESHES.wrist) {
        results.wrist = verifyMonitorScreenGeometryUvAndNormal(mesh)
        mesh.castShadow = false
        mesh.receiveShadow = false
        mesh.material = screenMats.wrist
      } else {
        mesh.castShadow = true
        mesh.receiveShadow = true
        if (mesh.material instanceof THREE.MeshStandardMaterial) {
          const cloned = mesh.material.clone()
          cloned.wireframe = debugMode === 2
          mesh.material = cloned
        }
      }
    })

    const allOk = Boolean(results.main?.ok && results.top?.ok && results.wrist?.ok)
    const mainRes = results.main ?? { ok: false, normalZ: 0, uvBounds: [0, 0, 0, 0] as [number, number, number, number] }
    onScreenVerified?.({
      ok: allOk,
      normalZ: mainRes.normalZ,
      uvBounds: mainRes.uvBounds,
      screens: results,
    })
    return clone
  }, [gltf.scene, screenMats, debugMode, onScreenVerified])

  useEffect(() => {
    return () => {
      screenMats.main.dispose()
      screenMats.top.dispose()
      screenMats.wrist.dispose()
      mainStandby?.texture.dispose()
      topStandby?.texture.dispose()
      wristStandby?.texture.dispose()
    }
  }, [screenMats, mainStandby, topStandby, wristStandby])

  useEffect(() => {
    if (typeof document === 'undefined') return
    if (hovered) {
      document.body.style.cursor = 'pointer'
      return () => {
        document.body.style.cursor = ''
      }
    }
    return undefined
  }, [hovered])

  // Initial synchronous draw so frame 0 renders all 3 screens crisply immediately
  useEffect(() => {
    if (mainStandby?.ctx && !liveCameraStatus?.main) {
      drawMainStandbyFrame(
        mainStandby.ctx,
        MONITOR_TEX_W,
        MONITOR_TEX_H,
        armPose,
        inventory,
        estopLatched,
        hardwareConnected,
        0,
      )
      mainStandby.texture.needsUpdate = true
    }
    if (topStandby?.ctx && !liveCameraStatus?.top) {
      drawAuxStandbyFrame(topStandby.ctx, AUX_TEX_W, AUX_TEX_H, 'TOP', inventory, estopLatched, 0)
      topStandby.texture.needsUpdate = true
    }
    if (wristStandby?.ctx && !liveCameraStatus?.wrist) {
      drawAuxStandbyFrame(wristStandby.ctx, AUX_TEX_W, AUX_TEX_H, 'WRIST', inventory, estopLatched, 0)
      wristStandby.texture.needsUpdate = true
    }
  }, [mainStandby, topStandby, wristStandby, armPose, inventory, estopLatched, hardwareConnected, liveCameraStatus])

  useFrame((state) => {
    const nowMs = state.clock.elapsedTime * 1000
    if (nowMs - lastDrawMsRef.current < 165) return
    lastDrawMsRef.current = nowMs

    if (mainStandby?.ctx && !liveCameraStatus?.main) {
      drawMainStandbyFrame(
        mainStandby.ctx,
        MONITOR_TEX_W,
        MONITOR_TEX_H,
        armPose,
        inventory,
        estopLatched,
        hardwareConnected,
        state.clock.elapsedTime,
      )
      mainStandby.texture.needsUpdate = true
    }
    if (topStandby?.ctx && !liveCameraStatus?.top) {
      drawAuxStandbyFrame(topStandby.ctx, AUX_TEX_W, AUX_TEX_H, 'TOP', inventory, estopLatched, state.clock.elapsedTime)
      topStandby.texture.needsUpdate = true
    }
    if (wristStandby?.ctx && !liveCameraStatus?.wrist) {
      drawAuxStandbyFrame(
        wristStandby.ctx,
        AUX_TEX_W,
        AUX_TEX_H,
        'WRIST',
        inventory,
        estopLatched,
        state.clock.elapsedTime,
      )
      wristStandby.texture.needsUpdate = true
    }
  })

  return (
    <group
      name="conveyor-tri-monitor-console"
      position={[MONITOR_POSITION[0], MONITOR_POSITION[1], MONITOR_POSITION[2]]}
      rotation={[MONITOR_ROTATION[0], MONITOR_ROTATION[1], MONITOR_ROTATION[2]]}
      scale={MONITOR_SCALE}
      onClick={(e) => {
        e.stopPropagation()
        onInspectToggle?.()
      }}
      onPointerOver={(e) => {
        e.stopPropagation()
        setHovered(true)
      }}
      onPointerOut={(e) => {
        e.stopPropagation()
        setHovered(false)
      }}
    >
      <primitive object={monitorSceneClone} />

      {hovered && !inspectorOpen && (
        <pointLight position={[0, 0.22, 0.24]} intensity={0.28} distance={0.75} decay={2} color="#66e4f8" />
      )}
    </group>
  )
}

export const ConveyorRobotMonitor = memo(function ConveyorRobotMonitor(props: ConveyorRobotMonitorProps) {
  return (
    <ModelErrorBoundary fallback={null}>
      <Suspense fallback={null}>
        <ConveyorRobotMonitorInner {...props} />
      </Suspense>
    </ModelErrorBoundary>
  )
})

useGLTF.preload(TRI_MONITOR_CONSOLE_GLB_URL)
