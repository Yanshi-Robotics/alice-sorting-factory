import { useEffect, useMemo, useRef, useState, type MutableRefObject } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import { VRM, VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm'
import { VRMAnimation, VRMAnimationLoaderPlugin } from '@pixiv/three-vrm-animation'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import type { LipSyncEngine } from '../core/audio/LipSyncEngine'
import type { FaceGazePoint } from '../core/presence/useFaceLookAt'
import type {
  ArmPoseState,
  CompanionEmotion,
  CompanionGesture,
  CompanionSpeechState,
  GateAccessStatus,
  MicroLifeCue,
} from '../types/factory'
import { VRM_PORTRAIT_LAYER } from './FactoryEnvironment'
import {
  ALICE_GATE_POS,
  ALICE_GATE_ROT_Y,
  ALICE_WORKSHOP_POS,
  ALICE_WORKSHOP_ROT_Y,
  FACTORY_VRMA_CLIP_URLS,
  GATE_SECURITY_WAND_GLB_URL,
  GATE_TACTICAL_MASK_GLB_URL,
  VRM_ALICE_WASTELAND_URL,
  type FactoryVrmaClipName,
} from './sceneConfig'
import {
  applyCinemaMToonFusion,
  assignObjectTreeLayer,
  FactoryAliceController,
} from './FactoryAliceController'

export interface FactoryAliceAvatarProps {
  isExterior: boolean
  gateStatus: GateAccessStatus
  gateOpen: boolean
  speechState: CompanionSpeechState
  emotion: CompanionEmotion
  gesture: CompanionGesture
  gestureSeq?: number
  armPose: ArmPoseState
  lipSyncEngine: LipSyncEngine
  faceGazeRef?: MutableRefObject<FaceGazePoint>
  microLifeCue?: MicroLifeCue
  disabled?: boolean
  onLoaded?: (info: {
    name: string
    mtoonMaterials: number
    loadedVrmaClips: FactoryVrmaClipName[]
    hasCustomExpressions: boolean
  }) => void
  onError?: (error: Error) => void
}

async function loadSingleVrmaClip(url: string): Promise<VRMAnimation | null> {
  try {
    const loader = new GLTFLoader()
    loader.register((parser) => new VRMAnimationLoaderPlugin(parser))
    const gltf = await loader.loadAsync(url)
    const anims = gltf.userData.vrmAnimations as VRMAnimation[] | undefined
    return anims && anims.length > 0 ? anims[0] : null
  } catch {
    return null
  }
}

/**
 * Dedicated Layer-1 MToon Portrait Lighting Rig strictly isolated from scene PBR spotlights
 * so Wasteland Alice's skin, honey-caramel ponytail, and olive-khaki canvas workwear read cleanly
 * with sculpted 3/4 chiaroscuro and zero blowout in both exterior Cyber Gate and interior Workshop.
 */
function FactoryAliceLayer1Lights({
  isExterior,
  gateStatus,
}: {
  isExterior: boolean
  gateStatus: GateAccessStatus
}) {
  const rigRef = useRef<THREE.Group>(null)
  const anchorPos = isExterior ? ALICE_GATE_POS : ALICE_WORKSHOP_POS

  const keyTarget = useMemo(() => {
    const obj = new THREE.Object3D()
    obj.layers.set(VRM_PORTRAIT_LAYER)
    return obj
  }, [])

  useEffect(() => {
    keyTarget.position.set(anchorPos[0], anchorPos[1] + 1.32, anchorPos[2])
    keyTarget.updateMatrixWorld()
    if (rigRef.current) {
      assignObjectTreeLayer(rigRef.current, VRM_PORTRAIT_LAYER)
    }
  }, [keyTarget, anchorPos, isExterior, gateStatus])

  const gateRimColor =
    gateStatus === 'pass' ? '#24f0b8' : gateStatus === 'checking' ? '#f5b83c' : '#ff3c58'

  if (isExterior) {
    return (
      <group ref={rigRef} name="alice-layer1-gate-lights">
        <primitive object={keyTarget} />
        {/* Warm canopy 3/4 portrait key sculpting face & workwear jacket under AgX */}
        <directionalLight
          position={[anchorPos[0] + 0.96, 2.28, anchorPos[2] + 1.38]}
          target={keyTarget}
          intensity={1.06}
          color="#ffe6c6"
        />
        {/* Subtle neon cyan edge fill from left alley */}
        <pointLight
          position={[anchorPos[0] - 1.12, 1.68, anchorPos[2] + 0.62]}
          intensity={0.52}
          distance={3.6}
          decay={2}
          color="#56d8f8"
        />
        {/* Subtle gate beacon back-rim separating caramel hair & shoulders */}
        <pointLight
          position={[anchorPos[0] + 0.40, 1.88, anchorPos[2] - 0.72]}
          intensity={0.72}
          distance={3.2}
          decay={2}
          color={gateRimColor}
        />
        <hemisphereLight args={['#ffdcb8', '#1c2430', 0.22]} />
      </group>
    )
  }

  return (
    <group ref={rigRef} name="alice-layer1-workshop-lights">
      <primitive object={keyTarget} />
      {/* Warm industrial pendant 3/4 key */}
      <directionalLight
        position={[anchorPos[0] + 0.92, 2.12, anchorPos[2] + 1.08]}
        target={keyTarget}
        intensity={1.04}
        color="#ffe8cb"
      />
      {/* Subtle cool monitor bounce from left 3-screen bay */}
      <pointLight
        position={[-0.45, 1.54, 0.24]}
        intensity={0.38}
        distance={2.6}
        decay={2}
        color="#66d8f4"
      />
      {/* Warm tungsten back-rim separating caramel ponytail from corrugated dark bay */}
      <pointLight
        position={[anchorPos[0] - 0.35, 1.92, anchorPos[2] - 0.76]}
        intensity={0.78}
        distance={2.8}
        decay={2}
        color="#ffaf4c"
      />
      <hemisphereLight args={['#ffe0bd', '#1a202a', 0.21]} />
    </group>
  )
}

export function FactoryAliceAvatar({
  isExterior,
  gateStatus,
  gateOpen,
  speechState,
  emotion,
  gesture,
  gestureSeq = 0,
  armPose,
  lipSyncEngine,
  faceGazeRef,
  microLifeCue = 'none',
  disabled = false,
  onLoaded,
  onError,
}: FactoryAliceAvatarProps) {
  const { camera } = useThree()
  const camWorldScratch = useMemo(() => new THREE.Vector3(), [])
  const rootGroupRef = useRef<THREE.Group>(null)

  const [rig, setRig] = useState<{
    vrm: VRM
    controller: FactoryAliceController
    gateMask: THREE.Object3D | null
    gateWand: THREE.Object3D | null
    wandLedMaterials: THREE.MeshStandardMaterial[]
  } | null>(null)
  const lastExteriorRef = useRef(isExterior)
  const springResetRef = useRef(false)

  const propsRef = useRef({
    isExterior,
    gateStatus,
    gateOpen,
    speechState,
    emotion,
    gesture,
    gestureSeq,
    armPose,
    microLifeCue,
  })
  propsRef.current = {
    isExterior,
    gateStatus,
    gateOpen,
    speechState,
    emotion,
    gesture,
    gestureSeq,
    armPose,
    microLifeCue,
  }

  const onLoadedRef = useRef(onLoaded)
  onLoadedRef.current = onLoaded
  const onErrorRef = useRef(onError)
  onErrorRef.current = onError

  // Load single unified Wasteland Workwear Alice VRM 1.0 + all 11 Factory VRMA clips once
  useEffect(() => {
    if (disabled) {
      setRig(null)
      return
    }
    let cancelled = false
    let loadedVrm: VRM | null = null
    let vrmDisposed = false
    let controller: FactoryAliceController | null = null

    const disposeVrmOnce = (target: VRM | null) => {
      if (!target || vrmDisposed) return
      vrmDisposed = true
      VRMUtils.deepDispose(target.scene)
    }

    const loadAll = async () => {
      try {
        const loader = new GLTFLoader()
        loader.register((parser) => new VRMLoaderPlugin(parser))
        const gltf = await loader.loadAsync(VRM_ALICE_WASTELAND_URL)
        const vrm = gltf.userData.vrm as VRM | undefined
        if (!vrm) throw new Error(`Invalid VRM asset at ${VRM_ALICE_WASTELAND_URL}`)
        if (cancelled) {
          disposeVrmOnce(vrm)
          return
        }
        loadedVrm = vrm
        VRMUtils.rotateVRM0(vrm)

        const { mtoonCount } = applyCinemaMToonFusion(vrm)
        assignObjectTreeLayer(vrm.scene, VRM_PORTRAIT_LAYER)

        const clipEntries = Object.entries(FACTORY_VRMA_CLIP_URLS) as Array<[FactoryVrmaClipName, string]>
        const propLoader = new GLTFLoader()
        const [loadedClips, maskGltf, wandGltf] = await Promise.all([
          Promise.all(clipEntries.map(([, url]) => loadSingleVrmaClip(url))),
          propLoader.loadAsync(GATE_TACTICAL_MASK_GLB_URL).catch(() => null),
          propLoader.loadAsync(GATE_SECURITY_WAND_GLB_URL).catch(() => null),
        ])
        if (cancelled) {
          disposeVrmOnce(vrm)
          return
        }

        const vrmAnimations: Partial<Record<FactoryVrmaClipName, VRMAnimation | null>> = {}
        clipEntries.forEach(([name], idx) => {
          vrmAnimations[name] = loadedClips[idx]
        })

        // Attach exterior Gate black tactical mask directly to VRM 1.0 canonical normalized `head` bone
        // (guaranteed +Z forward out of nose, +Y up, +X left — matches Blender-sampled Alice Face envelope 1:1!)
        let gateMask: THREE.Object3D | null = null
        const normHead = vrm.humanoid?.getNormalizedBoneNode('head')
        if (maskGltf && normHead) {
          gateMask = maskGltf.scene
          gateMask.name = 'Alice_Gate_Tactical_Mask'
          gateMask.position.set(0, 0, 0)
          gateMask.rotation.set(0, 0, 0)
          gateMask.visible = propsRef.current.isExterior
          assignObjectTreeLayer(gateMask, VRM_PORTRAIT_LAYER)
          normHead.add(gateMask)
        }

        // Attach exterior Gate handheld security inspection wand directly to canonical normalized `rightHand` bone
        // (VRM 1.0 normalized rightHand: -X along palm toward knuckles, -Y inner palm surface, +Z thumb side).
        // Rotating +PI/2 around X aligns the wand's +Y blade cleanly along +Z (pointing out the thumb/index side of her fist).
        let gateWand: THREE.Object3D | null = null
        const wandLedMaterials: THREE.MeshStandardMaterial[] = []
        const normRightHand = vrm.humanoid?.getNormalizedBoneNode('rightHand')
        if (wandGltf && normRightHand) {
          gateWand = wandGltf.scene
          gateWand.name = 'Alice_Gate_Security_Wand'
          gateWand.position.set(-0.062, -0.022, 0.014)
          gateWand.rotation.set(Math.PI * 0.5, 0.0, -0.36)
          gateWand.scale.setScalar(1.00)
          gateWand.visible = propsRef.current.isExterior
          gateWand.traverse((obj) => {
            const mesh = obj as THREE.Mesh
            if (!mesh.isMesh) return
            const isLed = mesh.name.includes('Wand_Status_LED')
            const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material]
            for (const m of mats) {
              const std = m as THREE.MeshStandardMaterial
              if (std.isMeshStandardMaterial) {
                std.envMapIntensity = 0.45
                if (isLed) wandLedMaterials.push(std)
              }
            }
          })
          assignObjectTreeLayer(gateWand, VRM_PORTRAIT_LAYER)
          normRightHand.add(gateWand)
        }

        controller = new FactoryAliceController(vrm, { vrmAnimations })
        setRig({ vrm, controller, gateMask, gateWand, wandLedMaterials })
        const diag = controller.getDiagnostics()
        onLoadedRef.current?.({
          name: (vrm.meta as { name?: string } | undefined)?.name ?? 'Alice Wasteland',
          mtoonMaterials: mtoonCount,
          loadedVrmaClips: diag.loadedVrmaClips,
          hasCustomExpressions: diag.hasCustomExpressions,
        })
      } catch (err) {
        disposeVrmOnce(loadedVrm)
        loadedVrm = null
        if (!cancelled) {
          setRig(null)
          onErrorRef.current?.(err instanceof Error ? err : new Error(String(err)))
        }
      }
    }

    void loadAll()
    return () => {
      cancelled = true
      controller?.dispose()
      controller = null
      disposeVrmOnce(loadedVrm)
      loadedVrm = null
      setRig(null)
    }
  }, [disabled])

  // Re-bind layer, toggle exterior Gate security props (mask + wand), & reset hair SpringBones cleanly
  useEffect(() => {
    springResetRef.current = false
    if (rig) {
      if (rig.gateMask) rig.gateMask.visible = isExterior
      if (rig.gateWand) rig.gateWand.visible = isExterior
    }
    if (rig && rootGroupRef.current) {
      assignObjectTreeLayer(rootGroupRef.current, VRM_PORTRAIT_LAYER)
      rootGroupRef.current.updateMatrixWorld(true)
      rig.vrm.springBoneManager?.reset()
    }
  }, [rig, isExterior])

  // Update security wand status LED color to match live Gate verdict (green PASS / amber CHECKING / red FAIL)
  useEffect(() => {
    if (!rig || rig.wandLedMaterials.length === 0) return
    const hex = gateStatus === 'pass' ? 0x1ef0a8 : gateStatus === 'checking' ? 0xf5b83c : 0xff334d
    for (const mat of rig.wandLedMaterials) {
      mat.color.setHex(hex)
      mat.emissive.setHex(hex)
      mat.emissiveIntensity = gateStatus === 'pass' ? 2.4 : 3.2
      mat.needsUpdate = true
    }
  }, [rig, gateStatus])

  useFrame((_, delta) => {
    if (!rig || rig.controller.isDisposed()) return
    const p = propsRef.current
    if (lastExteriorRef.current !== p.isExterior) {
      lastExteriorRef.current = p.isExterior
      springResetRef.current = false
    }
    if (!springResetRef.current && rootGroupRef.current) {
      rootGroupRef.current.updateMatrixWorld(true)
      rig.vrm.springBoneManager?.reset()
      springResetRef.current = true
    }

    const frame = lipSyncEngine.getLatestFrame()
    const isRobotWorking =
      p.armPose.layer === 'vla_run' ||
      p.armPose.phase !== 'rest' ||
      Boolean(p.armPose.sim_phase && p.armPose.sim_phase !== 'idle')

    camera.getWorldPosition(camWorldScratch)

    const qaSearch = typeof window !== 'undefined' ? window.location.search : ''
    const qaParams = qaSearch.includes('qa') ? new URLSearchParams(qaSearch) : null
    const effEmotion = (qaParams?.get('qaEmotion') as CompanionEmotion | null) ?? p.emotion
    const effGesture = (qaParams?.get('qaGesture') as CompanionGesture | null) ?? p.gesture
    const effGestureSeq = qaParams?.has('qaGesture') ? 1 : p.gestureSeq

    rig.controller.update(delta, {
      sceneZone: p.isExterior ? 'gate' : 'workshop',
      gateStatus: p.gateStatus,
      gateOpen: p.gateOpen,
      speechState: qaParams?.has('qaViseme') ? 'speaking' : p.speechState,
      emotion: effEmotion,
      gesture: effGesture,
      gestureSeq: effGestureSeq,
      lipSync: frame,
      faceGaze: faceGazeRef?.current ?? null,
      armPose: p.armPose,
      isRobotWorking,
      cameraWorldPos: [camWorldScratch.x, camWorldScratch.y, camWorldScratch.z],
      microLifeCue: p.microLifeCue,
    })

    if (qaParams) {
      const qaBlink = qaParams.get('qaBlink')
      if (qaBlink !== null) {
        const bw = THREE.MathUtils.clamp(Number.parseFloat(qaBlink) || 0, 0, 1)
        rig.vrm.expressionManager?.setValue('blink', bw)
        rig.vrm.expressionManager?.update()
      }
      const qaViseme = qaParams.get('qaViseme')
      if (qaViseme) {
        for (const pair of qaViseme.split(',')) {
          const [k, v] = pair.split(':')
          if (k && v !== undefined) {
            rig.vrm.expressionManager?.setValue(k.trim(), THREE.MathUtils.clamp(Number.parseFloat(v) || 0, 0, 1))
          }
        }
        rig.vrm.expressionManager?.update()
      }
    }
  })

  if (disabled || !rig) return null

  const pos = isExterior ? ALICE_GATE_POS : ALICE_WORKSHOP_POS
  const rotY = isExterior ? ALICE_GATE_ROT_Y : ALICE_WORKSHOP_ROT_Y

  return (
    <group ref={rootGroupRef} name="factory-alice-vrm-root">
      <primitive object={rig.controller.getLookAtTargetObject()} />
      <FactoryAliceLayer1Lights isExterior={isExterior} gateStatus={gateStatus} />
      <group position={[pos[0], pos[1], pos[2]]} rotation={[0, rotY, 0]} name="factory-alice-anchor">
        <primitive object={rig.vrm.scene} />
      </group>
    </group>
  )
}
