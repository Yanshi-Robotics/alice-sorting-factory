import { Suspense, useEffect, useMemo, useRef } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useGLTF, useTexture } from '@react-three/drei'
import * as THREE from 'three'
import type { ArmPoseState, FactoryCameraMode, FactoryDebugMode, RenderQuality, StationInventory } from '../types/factory'
import { FactoryEnvironment } from './FactoryEnvironment'
import { FactoryPostProcessing } from './FactoryPostProcessing'
import { SortingBenchTwin } from './SortingBenchTwin'
import {
  AIRLOCK_EXTERIOR_GLB_URL,
  AIRLOCK_LIGHTMAP_URL,
  FACTORY_CAMERA_PRESETS,
  FACTORY_INTERIOR_GLB_URL,
  FACTORY_LIGHTMAP_URL,
  MONITOR_POSITION,
  MONITOR_ROTATION,
  MONITOR_SCALE,
  TELEMETRY_CONSOLE_GLB_URL,
  computeAdaptivePullback,
} from './sceneConfig'

interface CyberFactoryStageProps {
  cameraMode: FactoryCameraMode
  debugMode: FactoryDebugMode
  renderQuality: RenderQuality
  gateS1Mode: boolean
  armPose: ArmPoseState
  inventory: StationInventory
  onClickMonitor?: () => void
}

function applyLightmapAndDebug(
  root: THREE.Object3D,
  lightmap: THREE.Texture,
  debugMode: FactoryDebugMode,
  lightmapIntensity: number,
) {
  lightmap.flipY = false
  lightmap.channel = 1
  lightmap.colorSpace = THREE.SRGBColorSpace
  lightmap.needsUpdate = true

  root.traverse((obj) => {
    if (!(obj instanceof THREE.Mesh)) return
    obj.castShadow = true
    obj.receiveShadow = true
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material]
    for (const mat of mats) {
      if (!(mat instanceof THREE.MeshStandardMaterial)) continue
      if (!mat.userData.__origSaved) {
        mat.userData.__origSaved = true
        mat.userData.__origColor = mat.color.clone()
        mat.userData.__origMap = mat.map
        mat.userData.__origEmissive = mat.emissive.clone()
        mat.userData.__origEmissiveInt = mat.emissiveIntensity
      }
      mat.wireframe = debugMode === 2
      if (obj.geometry.getAttribute('uv1')) {
        mat.lightMap = lightmap
        mat.lightMapIntensity = debugMode === 6 || debugMode === 7 ? 1.65 : lightmapIntensity
      }
      if (debugMode === 3) {
        mat.map = mat.userData.__origMap
        mat.color.copy(mat.userData.__origColor)
        mat.lightMap = null
      } else if (debugMode === 6) {
        mat.map = null
        mat.color.set('#ffffff')
        mat.emissiveIntensity = 0.0
      } else {
        mat.map = mat.userData.__origMap
        mat.color.copy(mat.userData.__origColor)
        mat.emissive.copy(mat.userData.__origEmissive)
        mat.emissiveIntensity = mat.userData.__origEmissiveInt
      }
      if (mat.map) mat.map.anisotropy = 8
      mat.needsUpdate = true
    }
  })
}

function FactoryArchitecture({ debugMode, showAirlock }: { debugMode: FactoryDebugMode; showAirlock: boolean }) {
  const interior = useGLTF(FACTORY_INTERIOR_GLB_URL)
  const interiorLm = useTexture(FACTORY_LIGHTMAP_URL)
  const airlock = useGLTF(AIRLOCK_EXTERIOR_GLB_URL)
  const airlockLm = useTexture(AIRLOCK_LIGHTMAP_URL)

  const interiorScene = useMemo(() => interior.scene.clone(true), [interior.scene])
  const airlockScene = useMemo(() => airlock.scene.clone(true), [airlock.scene])

  useEffect(() => {
    applyLightmapAndDebug(interiorScene, interiorLm, debugMode, 1.15)
  }, [interiorScene, interiorLm, debugMode])

  useEffect(() => {
    applyLightmapAndDebug(airlockScene, airlockLm, debugMode, 1.1)
  }, [airlockScene, airlockLm, debugMode])

  return (
    <>
      {showAirlock ? <primitive object={airlockScene} /> : <primitive object={interiorScene} />}
    </>
  )
}

function TelemetryMonitorProp({
  onClick,
  debugMode,
}: {
  onClick?: () => void
  debugMode: FactoryDebugMode
}) {
  const gltf = useGLTF(TELEMETRY_CONSOLE_GLB_URL)
  const scene = useMemo(() => gltf.scene.clone(true), [gltf.scene])

  // Render crisp glowing status graphic directly onto TelemetryScreen in pure scene / idle state
  const screenTex = useMemo(() => {
    const canvas = document.createElement('canvas')
    canvas.width = 640
    canvas.height = 480
    const ctx = canvas.getContext('2d')
    if (ctx) {
      ctx.fillStyle = '#0a121b'
      ctx.fillRect(0, 0, 640, 480)
      ctx.strokeStyle = '#2dc4d8'
      ctx.lineWidth = 4
      ctx.strokeRect(14, 14, 612, 452)
      ctx.fillStyle = '#5ee8f6'
      ctx.font = 'bold 28px monospace'
      ctx.fillText('STATION-01 // 3-CAM TELEMETRY', 36, 62)
      ctx.fillStyle = '#f2b84b'
      ctx.font = 'bold 20px monospace'
      ctx.fillText('MAIN (/dev/video6) · TOP · WRIST', 36, 98)
      // Draw schematic sorting grid + 3 bins
      ctx.fillStyle = '#154b35'
      ctx.fillRect(60, 140, 520, 240)
      ctx.strokeStyle = '#6ad4a4'
      ctx.lineWidth = 1.5
      for (let x = 80; x <= 560; x += 40) {
        ctx.beginPath(); ctx.moveTo(x, 140); ctx.lineTo(x, 380); ctx.stroke()
      }
      for (let y = 160; y <= 360; y += 40) {
        ctx.beginPath(); ctx.moveTo(60, y); ctx.lineTo(580, y); ctx.stroke()
      }
      const bins: [number, string, string][] = [
        [90, 'BIN-01 L', '#c48152'],
        [255, 'BIN-02 M', '#58bc80'],
        [420, 'BIN-03 R', '#e8b646'],
      ]
      for (const [bx, label, col] of bins) {
        ctx.fillStyle = '#1c2430'
        ctx.fillRect(bx, 152, 130, 64)
        ctx.strokeStyle = col
        ctx.lineWidth = 3
        ctx.strokeRect(bx, 152, 130, 64)
        ctx.fillStyle = col
        ctx.font = 'bold 18px monospace'
        ctx.fillText(label, bx + 18, 190)
      }
      ctx.fillStyle = '#8ef0c8'
      ctx.font = 'bold 20px monospace'
      ctx.fillText('CLICK MONITOR -> EXPAND 3-SCREEN WALL', 95, 434)
    }
    const tex = new THREE.CanvasTexture(canvas)
    tex.colorSpace = THREE.SRGBColorSpace
    tex.flipY = false
    tex.needsUpdate = true
    return tex
  }, [])

  useEffect(() => {
    scene.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return
      o.castShadow = true
      o.receiveShadow = true
      if (o.name === 'TelemetryScreen') {
        o.material = new THREE.MeshStandardMaterial({
          map: screenTex,
          emissiveMap: screenTex,
          emissive: new THREE.Color('#ffffff'),
          emissiveIntensity: 0.72,
          roughness: 0.16,
          metalness: 0.08,
        })
      } else if (o.material instanceof THREE.MeshStandardMaterial) {
        o.material.wireframe = debugMode === 2
      }
    })
  }, [scene, screenTex, debugMode])

  return (
    <group
      position={[MONITOR_POSITION[0], MONITOR_POSITION[1], MONITOR_POSITION[2]]}
      rotation={[MONITOR_ROTATION[0], MONITOR_ROTATION[1], MONITOR_ROTATION[2]]}
      scale={MONITOR_SCALE}
      onClick={(e) => {
        e.stopPropagation()
        onClick?.()
      }}
    >
      <primitive object={scene} />
    </group>
  )
}

function CameraRig({ cameraMode }: { cameraMode: FactoryCameraMode }) {
  const { camera, size } = useThree()
  const targetRef = useRef(new THREE.Vector3(0, 1.35, -0.6))

  useFrame((_, delta) => {
    const preset = FACTORY_CAMERA_PRESETS[cameraMode] ?? FACTORY_CAMERA_PRESETS.gate_s1
    const aspect = size.width / Math.max(1, size.height)
    const pullback = cameraMode === 'console_seated' || cameraMode === 'gate_s1' ? computeAdaptivePullback(aspect) : 0
    const goalPos = new THREE.Vector3(preset.position[0], preset.position[1], preset.position[2] + pullback)
    const goalTarget = new THREE.Vector3(...preset.target)
    const k = Math.min(1, delta * 5.5)
    camera.position.lerp(goalPos, k)
    targetRef.current.lerp(goalTarget, k)
    if (camera instanceof THREE.PerspectiveCamera && Math.abs(camera.fov - preset.fov) > 0.05) {
      camera.fov = THREE.MathUtils.lerp(camera.fov, preset.fov, k)
      camera.updateProjectionMatrix()
    }
    camera.lookAt(targetRef.current)
  })

  return null
}

function SceneDiagnostics({ debugMode }: { debugMode: FactoryDebugMode }) {
  const { scene } = useThree()
  useEffect(() => {
    if (debugMode === 4) {
      scene.overrideMaterial = new THREE.MeshNormalMaterial()
    } else {
      scene.overrideMaterial = null
    }
    return () => {
      scene.overrideMaterial = null
    }
  }, [scene, debugMode])
  return null
}

export function CyberFactoryStage({
  cameraMode,
  debugMode,
  renderQuality,
  armPose,
  inventory,
  onClickMonitor,
}: CyberFactoryStageProps) {
  const showAirlock = cameraMode === 'airlock_entrance'

  return (
    <div className="factory-canvas-wrap">
      <Canvas
        shadows
        dpr={[1, 2]}
        gl={{
          antialias: false,
          powerPreference: 'high-performance',
          toneMapping: THREE.NoToneMapping,
        }}
        camera={{ position: [0, 1.46, 1.98], fov: 46, near: 0.05, far: 40 }}
      >
        <Suspense fallback={null}>
          <FactoryEnvironment />
          <SceneDiagnostics debugMode={debugMode} />
          <FactoryArchitecture debugMode={debugMode} showAirlock={showAirlock} />
          {!showAirlock && (
            <>
              <TelemetryMonitorProp onClick={onClickMonitor} debugMode={debugMode} />
              <group position={[0.0, 0.992, -2.35]} scale={1.55}>
                <SortingBenchTwin armPose={armPose} inventory={inventory} />
              </group>
            </>
          )}
          <CameraRig cameraMode={cameraMode} />
          <FactoryPostProcessing debugMode={debugMode} renderQuality={renderQuality} />
        </Suspense>
      </Canvas>
    </div>
  )
}
