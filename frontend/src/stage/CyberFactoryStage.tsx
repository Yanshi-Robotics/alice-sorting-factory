import { memo, Suspense, useCallback, useEffect, useMemo, useRef, type ReactNode } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useGLTF, useTexture } from '@react-three/drei'
import * as THREE from 'three'
import type {
  ArmPoseState,
  FactoryCameraMode,
  FactoryDebugMode,
  GateAccessStatus,
  RenderQuality,
  StationInventory,
} from '../types/factory'
import type { CameraFeedRole } from '../hooks/useCameraStreamCanvas'
import { ConveyorRobotMonitor } from './ConveyorRobotMonitor'
import { FactoryEnvironment, ModelErrorBoundary, VRM_PORTRAIT_LAYER, WORLD_LAYER } from './FactoryEnvironment'
import { FactoryPostProcessing } from './FactoryPostProcessing'
import {
  CYBER_GATE_EXTERIOR_GLB_URL,
  CYBER_GATE_LIGHTMAP_URL,
  FACTORY_CAMERA_PRESETS,
  WORKSHOP_INTERIOR_GLB_URL,
  WORKSHOP_LIGHTMAP_URL,
  isExteriorCameraMode,
  resolveWorkshopPresetForAspect,
  type CinematicCameraOverride,
} from './sceneConfig'

export interface CyberFactoryStageProps {
  cameraMode: FactoryCameraMode
  debugMode: FactoryDebugMode
  renderQuality: RenderQuality
  gateS1Mode: boolean
  gateStatus?: GateAccessStatus
  gateOpen?: boolean
  inspectorOpen?: boolean
  estopLatched?: boolean
  conveyorRunning?: boolean
  hardwareConnected?: boolean
  liveCameraTextures?: Partial<Record<CameraFeedRole, THREE.CanvasTexture | null>>
  liveCameraStatus?: Partial<Record<CameraFeedRole, boolean>>
  aliceLoaded?: boolean
  armPose: ArmPoseState
  inventory: StationInventory
  onClickMonitor?: () => void
  /** Wasteland Alice VRM slot (outside Cyber Gate / behind interior conveyor) */
  characterSlot?: ReactNode
}

interface StoredMaterialState {
  material: THREE.MeshStandardMaterial
  isStaticArch: boolean
  origMap: THREE.Texture | null
  origNormalMap: THREE.Texture | null
  origRoughnessMap: THREE.Texture | null
  origColor: THREE.Color
  origEmissive: THREE.Color
  origEmissiveIntensity: number
  origRoughness: number
  origMetalness: number
  origEnvMapIntensity: number
}

function belongsToPrefix(obj: THREE.Object3D, prefix: string): boolean {
  return obj.name.startsWith(prefix) || Boolean(obj.parent?.name?.startsWith(prefix))
}

/**
 * Strictly clone loaded GLB materials partitioned by `(material.uuid, isStaticArch)` so UV2 lightmaps
 * attach ONLY to static architecture (`CyberGate_Architecture_Static` / `Workshop_Architecture_Static`)
 * and never bleed onto dynamic doors, conveyor belt, or props.
 */
function cloneSceneAndPartitionMaterials(
  sourceScene: THREE.Object3D,
  archPrefix: string,
  emissivePrefixes: readonly string[],
): { sceneClone: THREE.Object3D; materialStates: StoredMaterialState[] } {
  const clone = sourceScene.clone(true)
  const states: StoredMaterialState[] = []
  const cache = new Map<string, THREE.Material>()

  const getClonedMat = (m: THREE.Material, useLightmap: boolean): THREE.Material => {
    const key = `${m.uuid}:${useLightmap ? 'arch-lm' : 'prop'}`
    const hit = cache.get(key)
    if (hit) return hit
    const dup = m.clone()
    cache.set(key, dup)
    return dup
  }

  clone.traverse((obj) => {
    const mesh = obj as THREE.Mesh
    if (!mesh.isMesh) return
    const isStaticArch = belongsToPrefix(mesh, archPrefix)
    const isEmissive = emissivePrefixes.some((p) => belongsToPrefix(mesh, p))
    mesh.castShadow = !isEmissive
    mesh.receiveShadow = true

    const useLightmap = isStaticArch && Boolean(mesh.geometry?.attributes?.uv1)
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material]
    const clonedMats = mats.map((m) => getClonedMat(m, useLightmap))
    mesh.material = Array.isArray(mesh.material) ? clonedMats : clonedMats[0]

    for (const cm of clonedMats) {
      if ((cm as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
        const std = cm as THREE.MeshStandardMaterial
        if (!states.some((s) => s.material === std)) {
          if (std.map) std.map.anisotropy = 8
          states.push({
            material: std,
            isStaticArch: useLightmap,
            origMap: std.map,
            origNormalMap: std.normalMap,
            origRoughnessMap: std.roughnessMap,
            origColor: std.color.clone(),
            origEmissive: std.emissive.clone(),
            origEmissiveIntensity: std.emissiveIntensity,
            origRoughness: std.roughness,
            origMetalness: std.metalness,
            origEnvMapIntensity: std.envMapIntensity,
          })
        }
      }
    }
  })

  return { sceneClone: clone, materialStates: states }
}

function applyFactoryDebugMaterialState(
  states: readonly StoredMaterialState[],
  lightMapTex: THREE.Texture,
  debugMode: FactoryDebugMode,
  baseLmIntensity: number,
): void {
  const disableLm = debugMode === 3
  const lightmapOnly = debugMode === 6
  const wireframe = debugMode === 2

  for (const st of states) {
    const mat = st.material
    mat.wireframe = wireframe
    if (lightmapOnly) {
      mat.map = null
      mat.normalMap = null
      mat.roughnessMap = null
      mat.color.setHex(st.isStaticArch ? 0xffffff : 0x1a202a)
      mat.roughness = 0.96
      mat.metalness = 0.0
      mat.emissiveIntensity = 0.0
      mat.envMapIntensity = 0.0
      mat.lightMap = st.isStaticArch ? lightMapTex : null
      mat.lightMapIntensity = st.isStaticArch ? 1.45 : 0.0
    } else {
      mat.map = st.origMap
      mat.normalMap = st.origNormalMap
      mat.roughnessMap = st.origRoughnessMap
      mat.color.copy(st.origColor)
      mat.roughness = st.origRoughness
      mat.metalness = st.origMetalness
      mat.emissive.copy(st.origEmissive)
      mat.emissiveIntensity = st.origEmissiveIntensity
      mat.envMapIntensity = st.isStaticArch && !disableLm ? 0.24 : st.origEnvMapIntensity
      mat.lightMap = st.isStaticArch && !disableLm ? lightMapTex : null
      mat.lightMapIntensity = st.isStaticArch && !disableLm ? baseLmIntensity : 0.0
    }
    mat.needsUpdate = true
  }
}

export function parseQaCameraFromSearch(search: string): CinematicCameraOverride | null {
  const raw = new URLSearchParams(search).get('qaCam')
  if (!raw) return null
  const nums = raw.split(',').map((s) => Number.parseFloat(s.trim()))
  if (nums.length < 6 || nums.some((n) => !Number.isFinite(n))) return null
  return {
    position: [nums[0], nums[1], nums[2]],
    target: [nums[3], nums[4], nums[5]],
    fov: nums.length >= 7 && Number.isFinite(nums[6]) ? nums[6] : 42,
  }
}

const CyberGateExteriorScene = memo(function CyberGateExteriorScene({
  debugMode,
  gateStatus,
  gateOpen,
}: {
  debugMode: FactoryDebugMode
  gateStatus: GateAccessStatus
  gateOpen: boolean
}) {
  const gltf = useGLTF(CYBER_GATE_EXTERIOR_GLB_URL)
  const lightMapTex = useTexture(CYBER_GATE_LIGHTMAP_URL)
  const doorOpenProgressRef = useRef(gateOpen ? 1 : 0)

  useEffect(() => {
    lightMapTex.colorSpace = THREE.SRGBColorSpace
    lightMapTex.flipY = false
    lightMapTex.channel = 1
    lightMapTex.anisotropy = 4
    lightMapTex.needsUpdate = true
  }, [lightMapTex])

  const { sceneClone, materialStates } = useMemo(
    () =>
      cloneSceneAndPartitionMaterials(gltf.scene, 'CyberGate_Architecture_Static', [
        'Gate_Status_Beacon',
        'Gate_Status_Strip',
        'CyberGate_Marquee_Hero',
        'CyberGate_Vertical_Neon',
        'CyberGate_BayGlass_And_Tubes',
      ]),
    [gltf.scene],
  )

  const dynamicRefs = useMemo(() => {
    const leftDoor = sceneClone.getObjectByName('Gate_Door_Left') ?? null
    const rightDoor = sceneClone.getObjectByName('Gate_Door_Right') ?? null
    const leftBaseX = leftDoor ? leftDoor.position.x : 0
    const rightBaseX = rightDoor ? rightDoor.position.x : 0
    const statusMats: THREE.MeshStandardMaterial[] = []
    for (const objName of ['Gate_Status_Beacon', 'Gate_Status_Strip']) {
      const obj = sceneClone.getObjectByName(objName)
      obj?.traverse((child) => {
        const mesh = child as THREE.Mesh
        if (!mesh.isMesh) return
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material]
        for (const m of mats) {
          if (m instanceof THREE.MeshStandardMaterial && !statusMats.includes(m)) {
            statusMats.push(m)
          }
        }
      })
    }
    return { leftDoor, rightDoor, leftBaseX, rightBaseX, statusMats }
  }, [sceneClone])

  useEffect(() => {
    return () => {
      for (const st of materialStates) st.material.dispose()
    }
  }, [materialStates])

  useEffect(() => {
    applyFactoryDebugMaterialState(materialStates, lightMapTex, debugMode, 0.72)
    // Satin acrylic diffuser roughness on backlit neon signage prevents round overhead spot glare
    if (debugMode !== 6) {
      for (const st of materialStates) {
        if (st.material.name === 'Prop_Gate_MarqueeFace' || st.material.name === 'Prop_Gate_VertNeonFace') {
          st.material.roughness = 0.78
          st.material.envMapIntensity = 0.08
          st.material.needsUpdate = true
        }
      }
      // Apply refined architectural PASS / SHALL NOT PASS gate beacon & jamb LED color (rich saturated core, zero white clip!)
      const hex =
        gateStatus === 'pass' ? '#0ec498' : gateStatus === 'checking' ? '#dca028' : '#e0203a'
      const intensity = gateStatus === 'pass' ? 1.45 : gateStatus === 'checking' ? 1.35 : 1.55
      for (const sm of dynamicRefs.statusMats) {
        sm.color.set(hex)
        sm.emissive.set(hex)
        sm.emissiveIntensity = intensity
        sm.needsUpdate = true
      }
    }
  }, [materialStates, lightMapTex, debugMode, gateStatus, dynamicRefs])

  useFrame((_, delta) => {
    const target = gateOpen ? 1 : 0
    const dt = Math.min(delta, 0.05)
    doorOpenProgressRef.current = THREE.MathUtils.damp(doorOpenProgressRef.current, target, 4.5, dt)
    const slide = doorOpenProgressRef.current * 0.64
    if (dynamicRefs.leftDoor) dynamicRefs.leftDoor.position.x = dynamicRefs.leftBaseX - slide
    if (dynamicRefs.rightDoor) dynamicRefs.rightDoor.position.x = dynamicRefs.rightBaseX + slide
  })

  return <primitive object={sceneClone} />
})

const SortingWorkshopInteriorScene = memo(function SortingWorkshopInteriorScene({
  debugMode,
  conveyorRunning,
  estopLatched,
}: {
  debugMode: FactoryDebugMode
  conveyorRunning: boolean
  estopLatched: boolean
}) {
  const gltf = useGLTF(WORKSHOP_INTERIOR_GLB_URL)
  const lightMapTex = useTexture(WORKSHOP_LIGHTMAP_URL)

  useEffect(() => {
    lightMapTex.colorSpace = THREE.SRGBColorSpace
    lightMapTex.flipY = false
    lightMapTex.channel = 1
    lightMapTex.anisotropy = 4
    lightMapTex.needsUpdate = true
  }, [lightMapTex])

  const { sceneClone, materialStates } = useMemo(
    () =>
      cloneSceneAndPartitionMaterials(gltf.scene, 'Workshop_Architecture_Static', [
        'Conveyor_Status_LED',
        'Workshop_Emissive_Fixtures',
        'Workshop_Overhead_Sign',
      ]),
    [gltf.scene],
  )

  const beltAndLedRefs = useMemo(() => {
    const beltTextures: THREE.Texture[] = []
    const beltObj = sceneClone.getObjectByName('Conveyor_Belt_Surface')
    beltObj?.traverse((child) => {
      const mesh = child as THREE.Mesh
      if (!mesh.isMesh) return
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material]
      for (const m of mats) {
        if (m instanceof THREE.MeshStandardMaterial) {
          for (const t of [m.map, m.normalMap, m.roughnessMap]) {
            if (t && !beltTextures.includes(t)) {
              t.wrapS = THREE.RepeatWrapping
              t.wrapT = THREE.RepeatWrapping
              beltTextures.push(t)
            }
          }
        }
      }
    })

    const ledMats: THREE.MeshStandardMaterial[] = []
    const ledObj = sceneClone.getObjectByName('Conveyor_Status_LED')
    ledObj?.traverse((child) => {
      const mesh = child as THREE.Mesh
      if (!mesh.isMesh) return
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material]
      for (const m of mats) {
        if (m instanceof THREE.MeshStandardMaterial && !ledMats.includes(m)) {
          ledMats.push(m)
        }
      }
    })
    return { beltTextures, ledMats }
  }, [sceneClone])

  useEffect(() => {
    return () => {
      for (const st of materialStates) st.material.dispose()
    }
  }, [materialStates])

  useEffect(() => {
    applyFactoryDebugMaterialState(materialStates, lightMapTex, debugMode, 0.70)
    if (debugMode !== 6) {
      // Restrained architectural hairline status LED (rich teal/emerald/crimson, zero white washout!)
      const hex = estopLatched ? '#d4203a' : conveyorRunning ? '#14ba82' : '#1696b0'
      const intensity = estopLatched ? 1.45 : conveyorRunning ? 1.25 : 1.05
      for (const lm of beltAndLedRefs.ledMats) {
        lm.color.set(hex)
        lm.emissive.set(hex)
        lm.emissiveIntensity = intensity
        lm.needsUpdate = true
      }
    }
  }, [materialStates, lightMapTex, debugMode, conveyorRunning, estopLatched, beltAndLedRefs])

  useFrame((_, delta) => {
    if (estopLatched || debugMode === 6) return
    const speed = conveyorRunning ? 0.16 : 0.022
    const step = Math.min(delta, 0.05) * speed
    for (const tex of beltAndLedRefs.beltTextures) {
      tex.offset.x = (tex.offset.x + step) % 1.0
    }
  })

  return <primitive object={sceneClone} />
})

function CameraRig({
  cameraMode,
  gateS1Mode,
  debugMode,
}: {
  cameraMode: FactoryCameraMode
  gateS1Mode: boolean
  debugMode: FactoryDebugMode
}) {
  const { camera, size } = useThree()
  const targetRef = useRef<THREE.Vector3 | null>(null)
  const prevModeRef = useRef<FactoryCameraMode>(cameraMode)
  const posScratch = useMemo(() => new THREE.Vector3(), [])
  const targetScratch = useMemo(() => new THREE.Vector3(), [])
  const qaOverride = useMemo(
    () => (typeof window !== 'undefined' ? parseQaCameraFromSearch(window.location.search) : null),
    [],
  )

  useEffect(() => {
    camera.layers.enable(WORLD_LAYER)
    camera.layers.enable(VRM_PORTRAIT_LAYER)
  }, [camera])

  // Snap instantaneously on first load, Gate S1 QA mode, or crossing exterior <-> interior doorway
  useEffect(() => {
    const aspect = size.width / Math.max(1, size.height)
    const preset = qaOverride
      ? {
          position: qaOverride.position,
          target: qaOverride.target,
          fov: qaOverride.fov ?? 42,
        }
      : resolveWorkshopPresetForAspect(cameraMode, aspect)
    const crossing = isExteriorCameraMode(prevModeRef.current) !== isExteriorCameraMode(cameraMode)
    prevModeRef.current = cameraMode
    if (!targetRef.current || gateS1Mode || crossing || qaOverride !== null || debugMode === 6) {
      camera.position.set(...preset.position)
      if (camera instanceof THREE.PerspectiveCamera) {
        camera.fov = preset.fov
        camera.updateProjectionMatrix()
      }
      targetRef.current = new THREE.Vector3(...preset.target)
      camera.lookAt(targetRef.current)
    }
  }, [camera, cameraMode, gateS1Mode, debugMode, size.width, size.height, qaOverride])

  useFrame((_, delta) => {
    if (qaOverride) {
      camera.position.set(...qaOverride.position)
      if (!targetRef.current) targetRef.current = new THREE.Vector3(...qaOverride.target)
      else targetRef.current.set(...qaOverride.target)
      camera.lookAt(targetRef.current)
      return
    }
    if (gateS1Mode || isExteriorCameraMode(cameraMode)) return
    const aspect = size.width / Math.max(1, size.height)
    const preset = resolveWorkshopPresetForAspect(cameraMode, aspect)
    const dt = Math.min(delta, 0.05)
    const alpha = 1 - Math.exp(-7.5 * dt)
    posScratch.set(...preset.position)
    targetScratch.set(...preset.target)
    if (!targetRef.current) targetRef.current = targetScratch.clone()
    camera.position.lerp(posScratch, alpha)
    targetRef.current.lerp(targetScratch, alpha)
    if (camera instanceof THREE.PerspectiveCamera && Math.abs(camera.fov - preset.fov) > 0.02) {
      camera.fov = THREE.MathUtils.lerp(camera.fov, preset.fov, alpha)
      camera.updateProjectionMatrix()
    }
    camera.lookAt(targetRef.current)
  })

  return null
}

function SceneDiagnostics({
  debugMode,
  cameraMode,
  aliceLoaded,
  monitorScreenStatusRef,
}: {
  debugMode: FactoryDebugMode
  cameraMode: FactoryCameraMode
  aliceLoaded: boolean
  monitorScreenStatusRef: React.MutableRefObject<{ ok: boolean; normalZ: number } | null>
}) {
  const { scene } = useThree()
  const frameCountRef = useRef(0)
  const startMsRef = useRef(performance.now())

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

  useFrame(() => {
    frameCountRef.current += 1
    const elapsed = performance.now() - startMsRef.current
    if (elapsed >= 500) {
      const fps = Math.round((frameCountRef.current * 1000) / elapsed)
      frameCountRef.current = 0
      startMsRef.current = performance.now()
      ;(window as unknown as Record<string, unknown>).__FACTORY_STAGE_QA__ = {
        ready: true,
        fps,
        cameraMode,
        debugMode,
        aliceLoaded,
        monitorScreen: monitorScreenStatusRef.current,
      }
    }
  })

  return null
}

export function CyberFactoryStage({
  cameraMode,
  debugMode,
  renderQuality,
  gateS1Mode,
  gateStatus = 'shall_not_pass',
  gateOpen = false,
  inspectorOpen = false,
  estopLatched = false,
  conveyorRunning = false,
  hardwareConnected = false,
  liveCameraTextures,
  liveCameraStatus,
  aliceLoaded = false,
  armPose,
  inventory,
  onClickMonitor,
  characterSlot,
}: CyberFactoryStageProps) {
  const isExterior = isExteriorCameraMode(cameraMode)
  const effectiveInspector =
    inspectorOpen || cameraMode === 'monitor_inspector' || cameraMode === 'telemetry_wall'
  const monitorScreenStatusRef = useRef<{ ok: boolean; normalZ: number } | null>(null)
  const handleScreenVerified = useCallback(
    (info: { ok: boolean; normalZ: number; uvBounds: [number, number, number, number] }) => {
      monitorScreenStatusRef.current = { ok: info.ok, normalZ: info.normalZ }
    },
    [],
  )

  const initialPreset = FACTORY_CAMERA_PRESETS[cameraMode] ?? FACTORY_CAMERA_PRESETS.gate_s1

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
        camera={{
          position: initialPreset.position,
          fov: initialPreset.fov,
          near: 0.05,
          far: 45,
        }}
      >
        <Suspense fallback={null}>
          <FactoryEnvironment isExterior={isExterior} gateStatus={gateStatus} debugMode={debugMode} />
          <SceneDiagnostics
            debugMode={debugMode}
            cameraMode={cameraMode}
            aliceLoaded={aliceLoaded}
            monitorScreenStatusRef={monitorScreenStatusRef}
          />
          <ModelErrorBoundary fallback={null}>
            {isExterior ? (
              <CyberGateExteriorScene
                debugMode={debugMode}
                gateStatus={gateStatus}
                gateOpen={gateOpen}
              />
            ) : (
              <>
                <SortingWorkshopInteriorScene
                  debugMode={debugMode}
                  conveyorRunning={conveyorRunning}
                  estopLatched={estopLatched}
                />
                <ConveyorRobotMonitor
                  armPose={armPose}
                  inventory={inventory}
                  estopLatched={estopLatched}
                  inspectorOpen={effectiveInspector}
                  debugMode={debugMode}
                  hardwareConnected={hardwareConnected}
                  liveCameraTextures={liveCameraTextures}
                  liveCameraStatus={liveCameraStatus}
                  onInspectToggle={onClickMonitor}
                  onScreenVerified={handleScreenVerified}
                />
              </>
            )}
          </ModelErrorBoundary>
          {!gateS1Mode && characterSlot}
          <CameraRig cameraMode={cameraMode} gateS1Mode={gateS1Mode} debugMode={debugMode} />
          <FactoryPostProcessing debugMode={debugMode} renderQuality={renderQuality} />
        </Suspense>
      </Canvas>
    </div>
  )
}

useGLTF.preload(CYBER_GATE_EXTERIOR_GLB_URL)
useGLTF.preload(WORKSHOP_INTERIOR_GLB_URL)
