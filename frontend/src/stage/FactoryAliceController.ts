import { MToonMaterial, type VRM, type VRMHumanBoneName } from '@pixiv/three-vrm'
import {
  createVRMAnimationClip,
  VRMLookAtQuaternionProxy,
  type VRMAnimation,
} from '@pixiv/three-vrm-animation'
import * as THREE from 'three'
import { formantVisemeToVrmVisemes } from '../core/audio/LipSyncEngine'
import type { FaceGazePoint } from '../core/presence/useFaceLookAt'
import {
  EMPTY_VRM_VISEMES,
  type ArmPoseState,
  type CompanionEmotion,
  type CompanionGesture,
  type CompanionSpeechState,
  type GateAccessStatus,
  type LipSyncFrame,
  type MicroLifeCue,
  type VrmVisemeWeights,
} from '../types/factory'
import { MONITOR_SCREEN_CENTER_WORLD, type FactoryVrmaClipName } from './sceneConfig'

export function assignObjectTreeLayer(root: THREE.Object3D, layer: number): number {
  let count = 0
  root.traverse((obj) => {
    obj.layers.set(layer)
    count += 1
  })
  return count
}

export function stripHipsHorizontalDrift(
  clip: THREE.AnimationClip,
  hipsNodeName?: string | null,
  restX = 0,
  restZ = 0,
): number {
  let patchedTracks = 0
  for (const track of clip.tracks) {
    if (!track.name.endsWith('.position')) continue
    const matchesExplicit = Boolean(hipsNodeName && track.name === `${hipsNodeName}.position`)
    const matchesHeuristic = /(?:^|[._/])hips\.position$/i.test(track.name)
    if (!matchesExplicit && !matchesHeuristic) continue
    const vals = track.values
    for (let i = 0; i + 2 < vals.length; i += 3) {
      vals[i] = restX
      vals[i + 2] = restZ
    }
    patchedTracks += 1
  }
  return patchedTracks
}

export const CUSTOM_EXPRESSION_KEYS = [
  'browUp',
  'browJoy',
  'browFun',
  'browSorrow',
  'browAngry',
  'eyeSmileL',
  'eyeSmileR',
  'eyeFun',
  'eyeSpread',
  'mouthSmileUp',
  'mouthFun',
  'mouthSmall',
] as const

export type CustomExpressionKey = (typeof CUSTOM_EXPRESSION_KEYS)[number]

const EMOTION_KEYS = ['happy', 'relaxed', 'surprised', 'sad', 'angry'] as const
type EmotionPresetKey = (typeof EMOTION_KEYS)[number]
const VISEME_KEYS = ['aa', 'ih', 'ou', 'ee', 'oh'] as const

const CONTROLLED_BONES: readonly VRMHumanBoneName[] = [
  'spine',
  'chest',
  'upperChest',
  'neck',
  'head',
  'leftUpperArm',
  'leftLowerArm',
  'leftHand',
  'rightUpperArm',
  'rightLowerArm',
  'rightHand',
  'rightThumbMetacarpal',
  'rightThumbProximal',
  'rightThumbDistal',
  'rightIndexProximal',
  'rightIndexIntermediate',
  'rightIndexDistal',
  'rightMiddleProximal',
  'rightMiddleIntermediate',
  'rightMiddleDistal',
  'rightRingProximal',
  'rightRingIntermediate',
  'rightRingDistal',
  'rightLittleProximal',
  'rightLittleIntermediate',
  'rightLittleDistal',
]

const RIGHT_GRIP_FINGER_BONES: readonly VRMHumanBoneName[] = [
  'rightIndexProximal',
  'rightIndexIntermediate',
  'rightIndexDistal',
  'rightMiddleProximal',
  'rightMiddleIntermediate',
  'rightMiddleDistal',
  'rightRingProximal',
  'rightRingIntermediate',
  'rightRingDistal',
  'rightLittleProximal',
  'rightLittleIntermediate',
  'rightLittleDistal',
]

const CUSTOM_EMOTION_TARGETS: Record<
  CompanionEmotion,
  {
    custom: Partial<Record<CustomExpressionKey, number>>
    preset: Partial<Record<EmotionPresetKey, number>>
  }
> = {
  neutral: { custom: {}, preset: {} },
  warm_smile: {
    custom: { mouthSmileUp: 0.48, eyeSmileL: 0.08, eyeSmileR: 0.08, browJoy: 0.30 },
    preset: {},
  },
  playful: {
    custom: { mouthSmileUp: 0.72, mouthFun: 0.36, eyeFun: 0.34, browFun: 0.52, browUp: 0.22 },
    preset: { surprised: 0.10 },
  },
  focused_serving: {
    custom: { mouthSmileUp: 0.34, eyeSmileL: 0.06, eyeSmileR: 0.06, browJoy: 0.22 },
    preset: {},
  },
  celebrating: {
    custom: { mouthSmileUp: 0.86, mouthFun: 0.52, eyeSmileL: 0.66, eyeSmileR: 0.66, browJoy: 0.72, browUp: 0.26 },
    preset: { happy: 0.30, surprised: 0.14 },
  },
  apologetic: {
    custom: { browSorrow: 0.78, mouthSmall: 0.42, browUp: 0.22 },
    preset: { sad: 0.28 },
  },
  curious: {
    custom: { browUp: 0.60, browFun: 0.34, eyeSpread: 0.42, mouthSmall: 0.22, mouthSmileUp: 0.24 },
    preset: { surprised: 0.14 },
  },
  shy: {
    custom: { browJoy: 0.42, browSorrow: 0.22, eyeSmileL: 0.46, eyeSmileR: 0.46, mouthSmileUp: 0.52, mouthSmall: 0.36 },
    preset: { relaxed: 0.18 },
  },
  surprised: {
    custom: { browUp: 0.88, eyeSpread: 0.64, mouthFun: 0.38, mouthSmileUp: 0.26 },
    preset: { surprised: 0.42 },
  },
  teasing: {
    custom: { mouthSmileUp: 0.76, mouthFun: 0.40, eyeSmileL: 0.50, eyeSmileR: 0.16, browFun: 0.70, browAngry: 0.16 },
    preset: { relaxed: 0.12 },
  },
}

const FALLBACK_PRESET_EMOTION_TARGETS: Record<CompanionEmotion, Partial<Record<EmotionPresetKey, number>>> = {
  neutral: {},
  warm_smile: { happy: 0.18 },
  playful: { happy: 0.26, surprised: 0.14 },
  focused_serving: { happy: 0.08 },
  celebrating: { happy: 0.90, surprised: 0.18 },
  apologetic: { sad: 0.46 },
  curious: { surprised: 0.24, happy: 0.08 },
  shy: { happy: 0.18, relaxed: 0.24 },
  surprised: { surprised: 0.62 },
  teasing: { happy: 0.26, relaxed: 0.16 },
}

const GESTURE_DURATIONS: Record<Exclude<CompanionGesture, 'none'>, number> = {
  wave: 2.4,
  nod: 0.95,
  dispatch: 2.6,
  point_monitors: 2.6,
  celebrate: 2.6,
  bow: 1.4,
  think: 2.6,
  heart: 2.4,
  shrug: 2.4,
  gate_block: 2.8,
  gate_welcome: 2.6,
}

type BaseLoopClipName = 'idle' | 'listen_lean' | 'gate_block'
type OneShotClipName =
  | 'wave'
  | 'dispatch'
  | 'point_monitors'
  | 'celebrate'
  | 'think'
  | 'heart'
  | 'shrug'
  | 'gate_welcome'

const GESTURE_TO_ONESHOT_CLIP: Partial<Record<CompanionGesture, OneShotClipName>> = {
  wave: 'wave',
  dispatch: 'dispatch',
  point_monitors: 'point_monitors',
  celebrate: 'celebrate',
  think: 'think',
  heart: 'heart',
  shrug: 'shrug',
  gate_welcome: 'gate_welcome',
}

const SPEAKING_AUTO_GESTURES: readonly Exclude<CompanionGesture, 'none'>[] = [
  'shrug',
  'point_monitors',
  'dispatch',
  'think',
  'heart',
]

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0
  return v < 0 ? 0 : v > 1 ? 1 : v
}

function damp(current: number, target: number, lambda: number, dt: number): number {
  return THREE.MathUtils.lerp(current, target, 1 - Math.exp(-lambda * dt))
}

function createZeroCustomWeights(): Record<CustomExpressionKey, number> {
  return {
    browUp: 0,
    browJoy: 0,
    browFun: 0,
    browSorrow: 0,
    browAngry: 0,
    eyeSmileL: 0,
    eyeSmileR: 0,
    eyeFun: 0,
    eyeSpread: 0,
    mouthSmileUp: 0,
    mouthFun: 0,
    mouthSmall: 0,
  }
}

const EYE_RIM_SKIP_RE = /(?:eyewhite|eyehighlight|eyeiris|eyeextra|innermouth|teeth)/i

export function applyCinemaMToonFusion(vrm: Pick<VRM, 'scene' | 'materials'>): {
  mtoonCount: number
  totalMaterials: number
} {
  const seen = new Set<THREE.Material>()
  let mtoonCount = 0

  const tuneMaterial = (mat: THREE.Material) => {
    if (seen.has(mat)) return
    seen.add(mat)

    const maybeMtoon = mat as MToonMaterial & { isMToonMaterial?: boolean }
    const isMtoon =
      mat instanceof MToonMaterial || Boolean(maybeMtoon.isMToonMaterial) || mat.type === 'MToonMaterial'

    if (isMtoon) {
      mat.toneMapped = false
      if (!EYE_RIM_SKIP_RE.test(mat.name ?? '')) {
        if (maybeMtoon.parametricRimColorFactor && typeof maybeMtoon.parametricRimColorFactor.setHex === 'function') {
          maybeMtoon.parametricRimColorFactor.setHex(0x5b4a2e)
        }
        if (typeof maybeMtoon.parametricRimFresnelPowerFactor === 'number') {
          maybeMtoon.parametricRimFresnelPowerFactor = 4.2
        }
        if (typeof maybeMtoon.parametricRimLiftFactor === 'number') {
          maybeMtoon.parametricRimLiftFactor = 0.0
        }
        if (typeof maybeMtoon.rimLightingMixFactor === 'number') {
          maybeMtoon.rimLightingMixFactor = 0.24
        }
      }
      mat.needsUpdate = true
      mtoonCount += 1
      return
    }

    const maybeStd = mat as THREE.MeshStandardMaterial
    if (maybeStd.isMeshStandardMaterial) {
      maybeStd.envMapIntensity = 0.30
      maybeStd.needsUpdate = true
    }
  }

  if (Array.isArray(vrm.materials)) {
    for (const mat of vrm.materials) if (mat) tuneMaterial(mat)
  }

  vrm.scene.traverse((obj) => {
    const mesh = obj as THREE.Mesh
    if (!mesh.isMesh) return
    mesh.castShadow = true
    mesh.receiveShadow = true
    mesh.frustumCulled = false
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material]
    for (const m of mats) if (m) tuneMaterial(m)
  })

  return { mtoonCount, totalMaterials: seen.size }
}

export interface FactoryAliceUpdateInput {
  sceneZone: 'gate' | 'workshop'
  gateStatus?: GateAccessStatus
  gateOpen?: boolean
  speechState: CompanionSpeechState
  emotion: CompanionEmotion
  gesture: CompanionGesture
  gestureSeq?: number
  lipSync: LipSyncFrame
  faceGaze?: FaceGazePoint | null
  armPose?: ArmPoseState
  isRobotWorking?: boolean
  cameraWorldPos?: readonly [number, number, number] | null
  microLifeCue?: MicroLifeCue
}

export interface FactoryAliceDiagnostics {
  sceneZone: 'gate' | 'workshop'
  speechState: CompanionSpeechState
  emotion: CompanionEmotion
  activeGesture: CompanionGesture
  loadedVrmaClips: FactoryVrmaClipName[]
  activeVrmaClip: FactoryVrmaClipName | null
  hasCustomExpressions: boolean
  visemeWeights: VrmVisemeWeights
  blinkWeight: number
}

export class FactoryAliceController {
  private readonly vrm: VRM
  private readonly rng: () => number
  private readonly mixer: THREE.AnimationMixer
  private readonly lookAtTarget = new THREE.Object3D()

  private readonly vrmaActions = new Map<FactoryVrmaClipName, THREE.AnimationAction>()
  private readonly vrmaDurations = new Map<FactoryVrmaClipName, number>()
  private currentBaseClip: BaseLoopClipName | null = null
  private activeOneShotClip: OneShotClipName | null = null
  private oneShotCrossfadedOut = false
  private readonly animatedNodeNames = new Set<string>()
  private readonly restQuats = new Map<VRMHumanBoneName, THREE.Quaternion>()
  private readonly preAdditiveQuats = new Map<VRMHumanBoneName, THREE.Quaternion>()

  private readonly availableCustomExpressions = new Set<CustomExpressionKey>()
  private readonly customExpressionWeights: Record<CustomExpressionKey, number> = createZeroCustomWeights()

  private sceneZone: 'gate' | 'workshop' = 'gate'
  private gateStatus: GateAccessStatus = 'shall_not_pass'
  private speechState: CompanionSpeechState = 'idle'
  private emotion: CompanionEmotion = 'warm_smile'
  private readonly emotionWeights: Record<EmotionPresetKey, number> = {
    happy: 0,
    relaxed: 0,
    surprised: 0,
    sad: 0,
    angry: 0,
  }
  private readonly visemeWeights: VrmVisemeWeights = { ...EMPTY_VRM_VISEMES }

  private activeGesture: CompanionGesture = 'none'
  private gestureElapsed = 0
  private gestureDuration = 0
  private lastGestureSeq = -1
  private lastRequestedGesture: CompanionGesture = 'none'
  private lastMicroLifeCue: MicroLifeCue = 'none'
  private speakingGestureCooldown = 1.6
  private speakingGestureIdx = 0
  private lastGatePassWelcomed = false

  private elapsed = 0
  private blinkTimer = 0
  private nextBlinkIn = 3.1
  private blinkPhase = -1
  private doubleBlinkPending = false
  private doubleBlinkGapTimer = -1
  private blinkWeight = 0
  private winkCooldown = 2.4
  private winkPhase = -1
  private winkWeight = 0
  private speechBrowPulse = 0

  private saccadeTimer = 0
  private nextSaccadeIn = 1.4
  private saccadeTargetYaw = 0
  private saccadeTargetPitch = 0
  private saccadeYaw = 0
  private saccadePitch = 0

  private smoothLookX = 0
  private smoothLookY = 1.44
  private smoothLookZ = 6.5
  private smoothHeadPitch = 0
  private smoothHeadYaw = 0

  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'XYZ')
  private readonly tmpQuat = new THREE.Quaternion()
  private disposed = false

  constructor(
    vrm: VRM,
    options: { vrmAnimations?: Partial<Record<FactoryVrmaClipName, VRMAnimation | null>>; rng?: () => number } = {},
  ) {
    this.vrm = vrm
    this.rng = options.rng ?? Math.random
    this.mixer = new THREE.AnimationMixer(vrm.scene)

    for (const boneName of CONTROLLED_BONES) {
      const node = this.getBone(boneName)
      if (node) this.restQuats.set(boneName, node.quaternion.clone())
    }

    const expr = this.vrm.expressionManager
    if (expr && typeof expr.getExpression === 'function') {
      for (const key of CUSTOM_EXPRESSION_KEYS) {
        if (expr.getExpression(key)) this.availableCustomExpressions.add(key)
      }
    }

    this.lookAtTarget.name = 'factory-alice-lookat-target'
    this.lookAtTarget.position.set(0, 1.44, 6.5)
    if (this.vrm.lookAt) this.vrm.lookAt.target = this.lookAtTarget

    this.nextBlinkIn = 2.5 + clamp01(this.rng()) * 3.5
    this.nextSaccadeIn = 0.8 + clamp01(this.rng()) * 1.6

    if (options.vrmAnimations) {
      const order: FactoryVrmaClipName[] = [
        'idle',
        'listen_lean',
        'gate_block',
        'gate_welcome',
        'wave',
        'dispatch',
        'point_monitors',
        'celebrate',
        'think',
        'heart',
        'shrug',
      ]
      for (const clipName of order) {
        const anim = options.vrmAnimations[clipName]
        if (anim) this.attachVrmAnimationClip(clipName, anim)
      }
    }
  }

  hasUnlockedCustomExpressions(): boolean {
    return (
      this.availableCustomExpressions.has('mouthSmileUp') &&
      this.availableCustomExpressions.has('browJoy') &&
      this.availableCustomExpressions.has('eyeSmileL') &&
      this.availableCustomExpressions.has('eyeSmileR')
    )
  }

  getLookAtTargetObject(): THREE.Object3D {
    return this.lookAtTarget
  }

  attachVrmAnimationClip(name: FactoryVrmaClipName, vrmAnimation: VRMAnimation): boolean {
    try {
      if (this.vrm.lookAt && !this.vrm.scene.getObjectByName('lookAtQuaternionProxy')) {
        const proxy = new VRMLookAtQuaternionProxy(this.vrm.lookAt)
        proxy.name = 'lookAtQuaternionProxy'
        this.vrm.scene.add(proxy)
      }
      const clip = createVRMAnimationClip(vrmAnimation, this.vrm)
      if (!clip || clip.tracks.length === 0) return false

      const hipsNode = this.getBone('hips')
      stripHipsHorizontalDrift(
        clip,
        hipsNode?.name ?? null,
        hipsNode ? hipsNode.position.x : 0,
        hipsNode ? hipsNode.position.z : 0,
      )
      for (const track of clip.tracks) {
        const nodeName = track.name.split('.')[0]
        if (nodeName) this.animatedNodeNames.add(nodeName)
      }

      const prev = this.vrmaActions.get(name)
      if (prev) prev.stop()

      const action = this.mixer.clipAction(clip)
      const isLoop = name === 'idle' || name === 'listen_lean' || name === 'gate_block'
      if (isLoop) {
        action.setLoop(THREE.LoopRepeat, Infinity)
      } else {
        action.setLoop(THREE.LoopOnce, 1)
        action.clampWhenFinished = true
      }

      this.vrmaActions.set(name, action)
      this.vrmaDurations.set(name, Math.max(0.8, clip.duration || 2.4))

      if (name === 'idle' && !this.currentBaseClip) {
        action.reset().setEffectiveWeight(1).play()
        this.currentBaseClip = 'idle'
      }
      return true
    } catch {
      return false
    }
  }

  private getBone(name: VRMHumanBoneName): THREE.Object3D | null {
    const humanoid = this.vrm.humanoid
    if (!humanoid) return null
    if (typeof humanoid.getNormalizedBoneNode === 'function') {
      const n = humanoid.getNormalizedBoneNode(name)
      if (n) return n
    }
    if (typeof humanoid.getRawBoneNode === 'function') return humanoid.getRawBoneNode(name)
    return null
  }

  private getDesiredBaseClip(): BaseLoopClipName | null {
    if (this.sceneZone === 'gate' && this.gateStatus !== 'pass' && this.vrmaActions.has('gate_block')) {
      return 'gate_block'
    }
    if (this.sceneZone === 'workshop' && this.speechState === 'listening' && this.vrmaActions.has('listen_lean')) {
      return 'listen_lean'
    }
    if (this.vrmaActions.has('idle')) return 'idle'
    if (this.vrmaActions.has('listen_lean')) return 'listen_lean'
    return this.vrmaActions.has('gate_block') ? 'gate_block' : null
  }

  private fadeOutOtherActions(
    keepAction: THREE.AnimationAction,
    excludeAction: THREE.AnimationAction | null,
    fadeSeconds: number,
  ): void {
    for (const act of this.vrmaActions.values()) {
      if (act === keepAction || act === excludeAction) continue
      if (act.isRunning() || act.getEffectiveWeight() > 0.001) act.fadeOut(fadeSeconds)
    }
  }

  private crossfadeToBaseClip(targetBase: BaseLoopClipName, fadeSeconds = 0.32): void {
    const nextAction = this.vrmaActions.get(targetBase)
    if (!nextAction) return
    const prevAction =
      (this.activeOneShotClip && !this.oneShotCrossfadedOut ? this.vrmaActions.get(this.activeOneShotClip) : null) ??
      (this.currentBaseClip ? this.vrmaActions.get(this.currentBaseClip) : null)

    if (prevAction && prevAction !== nextAction) {
      nextAction.enabled = true
      nextAction.reset()
      nextAction.setEffectiveTimeScale(1)
      nextAction.setEffectiveWeight(1)
      nextAction.play()
      prevAction.crossFadeTo(nextAction, fadeSeconds, false)
      this.fadeOutOtherActions(nextAction, prevAction, fadeSeconds)
    } else if (!nextAction.isRunning() || nextAction.getEffectiveWeight() < 0.99) {
      nextAction.enabled = true
      nextAction.reset()
      nextAction.setEffectiveTimeScale(1)
      nextAction.setEffectiveWeight(1)
      nextAction.play()
      this.fadeOutOtherActions(nextAction, null, fadeSeconds)
    }
    this.currentBaseClip = targetBase
  }

  private ensureActiveMixerPose(): void {
    if (this.vrmaActions.size === 0) return
    let totalWeight = 0
    for (const act of this.vrmaActions.values()) {
      if (act.enabled && (act.isRunning() || act.paused)) totalWeight += act.getEffectiveWeight()
    }
    const desiredBase = this.getDesiredBaseClip()
    if (!desiredBase) return
    const baseAction = this.vrmaActions.get(desiredBase)
    if (!baseAction) return

    if (totalWeight < 0.01) {
      baseAction.enabled = true
      baseAction.reset()
      baseAction.setEffectiveTimeScale(1)
      baseAction.setEffectiveWeight(1)
      baseAction.play()
      this.fadeOutOtherActions(baseAction, null, 0.2)
      this.currentBaseClip = desiredBase
      this.activeOneShotClip = null
      this.oneShotCrossfadedOut = false
      return
    }

    if (!this.activeOneShotClip && (!baseAction.isRunning() || baseAction.getEffectiveWeight() < 0.01)) {
      this.crossfadeToBaseClip(desiredBase, 0.25)
    }
  }

  triggerGesture(gesture: CompanionGesture): void {
    if (gesture === 'none') {
      if (this.activeOneShotClip) {
        const desiredBase = this.getDesiredBaseClip()
        if (desiredBase) this.crossfadeToBaseClip(desiredBase, 0.24)
        this.activeOneShotClip = null
        this.oneShotCrossfadedOut = false
      }
      this.activeGesture = 'none'
      this.gestureElapsed = 0
      this.gestureDuration = 0
      return
    }

    const prevOneShotClip = this.activeOneShotClip
    const prevCrossfadedOut = this.oneShotCrossfadedOut
    this.activeGesture = gesture
    this.gestureElapsed = 0
    this.oneShotCrossfadedOut = false

    const oneShotName = GESTURE_TO_ONESHOT_CLIP[gesture]
    const oneShotAction = oneShotName ? this.vrmaActions.get(oneShotName) : undefined
    if (oneShotName && oneShotAction) {
      const fromAction =
        (prevOneShotClip && !prevCrossfadedOut ? this.vrmaActions.get(prevOneShotClip) : null) ??
        (this.currentBaseClip ? this.vrmaActions.get(this.currentBaseClip) : null)

      oneShotAction.enabled = true
      oneShotAction.reset()
      oneShotAction.setEffectiveTimeScale(1)
      oneShotAction.setEffectiveWeight(1)
      oneShotAction.play()
      if (fromAction && fromAction !== oneShotAction) {
        fromAction.crossFadeTo(oneShotAction, 0.22, false)
        this.fadeOutOtherActions(oneShotAction, fromAction, 0.22)
      } else {
        this.fadeOutOtherActions(oneShotAction, null, 0.22)
      }
      this.activeOneShotClip = oneShotName
      this.gestureDuration = this.vrmaDurations.get(oneShotName) ?? GESTURE_DURATIONS[gesture]
    } else {
      if (prevOneShotClip && !prevCrossfadedOut) {
        const desiredBase = this.getDesiredBaseClip()
        if (desiredBase) this.crossfadeToBaseClip(desiredBase, 0.24)
      }
      this.activeOneShotClip = null
      this.oneShotCrossfadedOut = false
      this.gestureDuration = GESTURE_DURATIONS[gesture]
    }
  }

  private applyAdditiveBoneEuler(boneName: VRMHumanBoneName, rx: number, ry: number, rz: number): void {
    const bone = this.getBone(boneName)
    if (!bone) return
    this.tmpEuler.set(rx, ry, rz, 'XYZ')
    this.tmpQuat.setFromEuler(this.tmpEuler)
    bone.quaternion.multiply(this.tmpQuat)
  }

  private clampBoneAnatomicalEuler(
    boneName: 'neck' | 'head',
    maxPitch: number,
    maxYaw: number,
    maxRoll: number,
  ): void {
    const bone = this.getBone(boneName)
    if (!bone) return
    this.tmpEuler.setFromQuaternion(bone.quaternion, 'YXZ')
    const clampedY = THREE.MathUtils.clamp(this.tmpEuler.y, -maxYaw, maxYaw)
    const clampedX = THREE.MathUtils.clamp(this.tmpEuler.x, -maxPitch, maxPitch)
    const clampedZ = THREE.MathUtils.clamp(this.tmpEuler.z, -maxRoll, maxRoll)
    if (clampedY !== this.tmpEuler.y || clampedX !== this.tmpEuler.x || clampedZ !== this.tmpEuler.z) {
      this.tmpEuler.set(clampedX, clampedY, clampedZ, 'YXZ')
      bone.quaternion.setFromEuler(this.tmpEuler)
    }
  }

  private slerpBoneToEuler(boneName: VRMHumanBoneName, rx: number, ry: number, rz: number, weight: number): void {
    const bone = this.getBone(boneName)
    if (!bone || weight <= 0.0005) return
    this.tmpEuler.set(rx, ry, rz, 'XYZ')
    this.tmpQuat.setFromEuler(this.tmpEuler)
    bone.quaternion.slerp(this.tmpQuat, clamp01(weight))
  }

  private updateBlinks(dt: number, forceWinkCue = false): { blinkLeft: number; blinkRight: number } {
    const blinkDuration = 0.15
    if (this.blinkPhase >= 0) {
      this.blinkPhase += dt
      if (this.blinkPhase >= blinkDuration) {
        this.blinkPhase = -1
        this.blinkWeight = 0
        if (this.doubleBlinkPending) {
          this.doubleBlinkPending = false
          this.doubleBlinkGapTimer = 0.18
        }
      } else {
        const closeTime = 0.055
        this.blinkWeight =
          this.blinkPhase < closeTime
            ? Math.sin((this.blinkPhase / closeTime) * (Math.PI * 0.5))
            : Math.cos(((this.blinkPhase - closeTime) / (blinkDuration - closeTime)) * (Math.PI * 0.5))
      }
    } else if (this.doubleBlinkGapTimer >= 0) {
      this.doubleBlinkGapTimer -= dt
      this.blinkWeight = 0
      if (this.doubleBlinkGapTimer <= 0) {
        this.doubleBlinkGapTimer = -1
        this.blinkPhase = 0
      }
    } else {
      this.blinkTimer += dt
      this.blinkWeight = 0
      if (this.blinkTimer >= this.nextBlinkIn) {
        this.blinkTimer = 0
        this.blinkPhase = 0
        this.doubleBlinkPending = this.rng() < 0.22
        this.nextBlinkIn = 2.5 + clamp01(this.rng()) * 3.5
      }
    }

    const winkDuration = 0.32
    let targetWink = 0
    const winkEligible = this.emotion === 'playful' || this.emotion === 'teasing' || forceWinkCue
    if (winkEligible) {
      if (forceWinkCue && this.winkPhase < 0 && this.winkCooldown > 0.35) this.winkCooldown = 0.12
      if (this.winkPhase >= 0) {
        this.winkPhase += dt
        if (this.winkPhase >= winkDuration) {
          this.winkPhase = -1
          this.winkCooldown = 2.8 + clamp01(this.rng()) * 2.2
        } else {
          targetWink = Math.sin((this.winkPhase / winkDuration) * Math.PI) * 0.84
        }
      } else {
        this.winkCooldown -= dt
        if (this.winkCooldown <= 0) this.winkPhase = 0
      }
    } else {
      this.winkPhase = -1
      this.winkCooldown = 2.0
    }
    this.winkWeight = damp(this.winkWeight, targetWink, 18, dt)

    return {
      blinkLeft: clamp01(Math.max(this.blinkWeight, this.winkWeight)),
      blinkRight: clamp01(this.blinkWeight * 0.97),
    }
  }

  private updateSaccades(dt: number): void {
    this.saccadeTimer += dt
    if (this.saccadeTimer >= this.nextSaccadeIn) {
      this.saccadeTimer = 0
      this.nextSaccadeIn = 0.8 + clamp01(this.rng()) * 1.6
      this.saccadeTargetYaw = (this.rng() * 2 - 1) * 0.07
      this.saccadeTargetPitch = (this.rng() * 2 - 1) * 0.035
    }
    this.saccadeYaw = damp(this.saccadeYaw, this.saccadeTargetYaw, 12, dt)
    this.saccadePitch = damp(this.saccadePitch, this.saccadeTargetPitch, 12, dt)
  }

  update(deltaSeconds: number, input: FactoryAliceUpdateInput): void {
    if (this.disposed) return
    const dt = Math.min(0.05, Math.max(0.001, Number.isFinite(deltaSeconds) ? deltaSeconds : 1 / 60))
    this.elapsed += dt
    this.sceneZone = input.sceneZone
    this.gateStatus = input.gateStatus ?? 'shall_not_pass'
    this.speechState = input.speechState
    this.emotion =
      input.sceneZone === 'gate' && input.gateStatus === 'shall_not_pass' && input.emotion === 'warm_smile'
        ? 'focused_serving'
        : input.emotion
    const microCue = input.microLifeCue ?? 'none'

    // 1. Restore clean post-mixer bone transforms before mixer.update(dt)
    for (const [boneName, restQ] of this.restQuats) {
      const bone = this.getBone(boneName)
      if (!bone) continue
      const cleanBase = this.preAdditiveQuats.get(boneName) ?? restQ
      bone.quaternion.copy(this.animatedNodeNames.has(bone.name) ? cleanBase : restQ)
    }

    // 2. Auto-trigger `gate_welcome` once when gate passes/opens outside
    if (input.sceneZone === 'gate' && (input.gateStatus === 'pass' || input.gateOpen)) {
      if (!this.lastGatePassWelcomed) {
        this.lastGatePassWelcomed = true
        this.triggerGesture('gate_welcome')
      }
    } else if (input.sceneZone === 'gate' && input.gateStatus !== 'pass') {
      this.lastGatePassWelcomed = false
    }

    // Micro-life gesture triggers in Workshop
    if (microCue !== this.lastMicroLifeCue) {
      if (input.sceneZone === 'workshop' && this.activeGesture === 'none' && input.speechState === 'idle') {
        if (microCue === 'think_chin') this.triggerGesture('think')
        else if (microCue === 'warm_heart') this.triggerGesture('heart')
      }
      this.lastMicroLifeCue = microCue
    }

    // Explicit gesture triggers
    const seqChanged = input.gestureSeq !== undefined && input.gestureSeq !== this.lastGestureSeq
    if (input.gesture !== 'none' && (seqChanged || input.gesture !== this.lastRequestedGesture)) {
      this.triggerGesture(input.gesture)
      if (input.gestureSeq !== undefined) this.lastGestureSeq = input.gestureSeq
    }
    this.lastRequestedGesture = input.gesture

    // Advance active one-shot gesture timer & smooth return crossfade
    let gestureEnvelope = 0
    let gestureProgress = 0
    let gestureDrivenByVrma = false
    if (this.activeGesture !== 'none' && this.gestureDuration > 0) {
      this.gestureElapsed += dt
      const remaining = this.gestureDuration - this.gestureElapsed
      if (this.activeOneShotClip && !this.oneShotCrossfadedOut && remaining <= 0.28) {
        const desiredBase = this.getDesiredBaseClip()
        if (desiredBase) this.crossfadeToBaseClip(desiredBase, Math.max(0.14, Math.min(0.28, remaining + 0.08)))
        this.oneShotCrossfadedOut = true
      }
      if (this.gestureElapsed >= this.gestureDuration) {
        if (this.activeOneShotClip && !this.oneShotCrossfadedOut) {
          const desiredBase = this.getDesiredBaseClip()
          if (desiredBase) this.crossfadeToBaseClip(desiredBase, 0.22)
        }
        this.activeOneShotClip = null
        this.oneShotCrossfadedOut = false
        this.activeGesture = 'none'
        this.gestureElapsed = 0
        this.gestureDuration = 0
      } else {
        gestureProgress = clamp01(this.gestureElapsed / this.gestureDuration)
        gestureEnvelope = Math.pow(Math.sin(Math.PI * gestureProgress), 0.85)
        gestureDrivenByVrma = this.activeOneShotClip !== null
      }
    }

    // Autonomous expressive hand gestures while speaking inside Workshop
    const isAudiblySpeakingNow = input.speechState === 'speaking' || input.lipSync.speaking
    if (input.sceneZone === 'workshop' && isAudiblySpeakingNow && this.activeGesture === 'none') {
      this.speakingGestureCooldown -= dt
      if (this.speakingGestureCooldown <= 0) {
        const nextAuto = SPEAKING_AUTO_GESTURES[this.speakingGestureIdx % SPEAKING_AUTO_GESTURES.length]
        this.speakingGestureIdx += 1
        this.speakingGestureCooldown = 3.5 + clamp01(this.rng()) * 1.8
        this.triggerGesture(nextAuto)
      }
    } else if (!isAudiblySpeakingNow) {
      this.speakingGestureCooldown = Math.min(this.speakingGestureCooldown, 1.4)
    }

    if (!this.activeOneShotClip) {
      const desiredBase = this.getDesiredBaseClip()
      if (desiredBase && desiredBase !== this.currentBaseClip) {
        this.crossfadeToBaseClip(desiredBase, 0.34)
      }
    }
    this.ensureActiveMixerPose()
    this.mixer.update(dt)

    // Relaxed arms-down fallback if VRMA clips haven't loaded yet
    if (this.vrmaActions.size === 0) {
      this.slerpBoneToEuler('rightUpperArm', 0.05, 0.14, 1.24, 1.0)
      this.slerpBoneToEuler('rightLowerArm', 0.0, 0.28, 0.08, 1.0)
      this.slerpBoneToEuler('leftUpperArm', 0.05, -0.14, -1.24, 1.0)
      this.slerpBoneToEuler('leftLowerArm', 0.0, -0.28, -0.08, 1.0)
    }

    // Snapshot clean post-mixer bone transforms
    for (const boneName of CONTROLLED_BONES) {
      const bone = this.getBone(boneName)
      if (!bone) continue
      const cached = this.preAdditiveQuats.get(boneName)
      if (cached) cached.copy(bone.quaternion)
      else this.preAdditiveQuats.set(boneName, bone.quaternion.clone())
    }

    // 3. Visemes (`aa`, `ih`, `ou`, `ee`, `oh`) — strictly muted at exterior Gate (Alice wears her black mask
    //    and facility PA handles exterior announcements so nobody expects Alice to talk at the Gate).
    const allowMouthSpeech = input.sceneZone !== 'gate' && isAudiblySpeakingNow
    const rawVrmVisemes: VrmVisemeWeights =
      input.lipSync.vrmVisemes ??
      formantVisemeToVrmVisemes(input.lipSync.viseme, input.lipSync.speaking ? Math.max(0.35, input.lipSync.energy) : 0)
    for (const vKey of VISEME_KEYS) {
      const target = allowMouthSpeech ? clamp01(rawVrmVisemes[vKey] * 0.92) : 0
      const rate = target > this.visemeWeights[vKey] ? 22 : 12
      this.visemeWeights[vKey] = damp(this.visemeWeights[vKey], target, rate, dt)
    }

    const vowelEnergy = allowMouthSpeech
      ? Math.max(input.lipSync.energy, this.visemeWeights.aa, this.visemeWeights.oh, this.visemeWeights.ee)
      : 0
    const browTargetPulse =
      vowelEnergy > 0.16 ? clamp01((vowelEnergy - 0.12) * 0.42) * (0.55 + 0.45 * Math.sin(this.elapsed * 4.4)) : 0
    this.speechBrowPulse = damp(this.speechBrowPulse, browTargetPulse, 10, dt)

    // 4. Unlocked 12-Morph Custom Expression Engine
    const useCustom = this.hasUnlockedCustomExpressions()
    if (useCustom) {
      const recipe = CUSTOM_EMOTION_TARGETS[this.emotion] ?? CUSTOM_EMOTION_TARGETS.neutral
      for (const eKey of EMOTION_KEYS) {
        this.emotionWeights[eKey] = damp(this.emotionWeights[eKey], clamp01(recipe.preset[eKey] ?? 0), 6.5, dt)
      }
      for (const cKey of CUSTOM_EXPRESSION_KEYS) {
        let target = recipe.custom[cKey] ?? 0
        if (cKey === 'browUp') {
          target += this.speechBrowPulse
          if (this.speechState === 'listening') target += 0.18
          if (microCue === 'curious_tilt') target += 0.36
        } else if (cKey === 'eyeSpread') {
          if (this.speechState === 'listening') target += 0.26
          if (microCue === 'curious_tilt') target += 0.30
        } else if (cKey === 'mouthSmileUp') {
          if (this.speechState === 'listening') target += 0.12
          if (microCue === 'gentle_smile' || microCue === 'warm_heart') target += 0.22
          if (microCue === 'playful_wink') target += 0.24
        } else if (cKey === 'eyeSmileL' || cKey === 'eyeSmileR') {
          if (microCue === 'gentle_smile' || microCue === 'warm_heart') target += 0.16
        } else if (cKey === 'browFun' && (microCue === 'think_chin' || microCue === 'playful_wink')) {
          target += 0.30
        }
        this.customExpressionWeights[cKey] = damp(this.customExpressionWeights[cKey], clamp01(target), 7.5, dt)
      }
    } else {
      const fallback = FALLBACK_PRESET_EMOTION_TARGETS[this.emotion] ?? FALLBACK_PRESET_EMOTION_TARGETS.neutral
      for (const eKey of EMOTION_KEYS) {
        this.emotionWeights[eKey] = damp(this.emotionWeights[eKey], clamp01(fallback[eKey] ?? 0), 6.5, dt)
      }
    }

    // 5. Blinks & saccades
    const { blinkLeft, blinkRight } = this.updateBlinks(dt, microCue === 'playful_wink')
    this.updateSaccades(dt)

    const expr = this.vrm.expressionManager
    if (expr && typeof expr.setValue === 'function') {
      for (const vKey of VISEME_KEYS) expr.setValue(vKey, this.visemeWeights[vKey])
      const maxViseme = Math.max(
        this.visemeWeights.aa,
        this.visemeWeights.ih,
        this.visemeWeights.ou,
        this.visemeWeights.ee,
        this.visemeWeights.oh,
      )
      const mouthOpenGuard = 1 - Math.min(0.14, this.visemeWeights.aa * 0.14)
      expr.setValue('happy', clamp01(this.emotionWeights.happy * mouthOpenGuard))
      expr.setValue('relaxed', this.emotionWeights.relaxed)
      expr.setValue('surprised', this.emotionWeights.surprised)
      expr.setValue('sad', this.emotionWeights.sad)
      expr.setValue('angry', this.emotionWeights.angry)
      if (useCustom) {
        for (const cKey of CUSTOM_EXPRESSION_KEYS) {
          if (!this.availableCustomExpressions.has(cKey)) continue
          let val = this.customExpressionWeights[cKey]
          if (cKey === 'mouthSmileUp' || cKey === 'mouthFun') val *= 1 - Math.min(0.28, maxViseme * 0.28)
          else if (cKey === 'mouthSmall') val *= 1 - Math.min(0.7, maxViseme * 0.7)
          expr.setValue(cKey, clamp01(val))
        }
      }
      const hasUnilateral =
        typeof expr.getExpression === 'function'
          ? Boolean(expr.getExpression('blinkLeft') && expr.getExpression('blinkRight'))
          : true
      if (hasUnilateral) {
        expr.setValue('blinkLeft', blinkLeft)
        expr.setValue('blinkRight', blinkRight)
        expr.setValue('blink', 0)
      } else {
        expr.setValue('blink', Math.max(blinkLeft, blinkRight))
      }
    }

    // 6. Procedural nod/bow when not driven by VRMA
    if (this.activeGesture !== 'none' && gestureEnvelope > 0.001 && !gestureDrivenByVrma) {
      if (this.activeGesture === 'nod') {
        const nodPulse = Math.sin(gestureProgress * Math.PI * 2.0) * 0.15 * gestureEnvelope
        this.applyAdditiveBoneEuler('head', nodPulse, 0, 0)
        this.applyAdditiveBoneEuler('neck', nodPulse * 0.45, 0, 0)
      } else if (this.activeGesture === 'bow') {
        this.applyAdditiveBoneEuler('spine', 0.14 * gestureEnvelope, 0, 0)
        this.applyAdditiveBoneEuler('head', 0.08 * gestureEnvelope, 0, 0)
      }
    }

    // 6b. Exterior Gate Security Inspection Wand Grip & Active Sweeping Pose
    if (input.sceneZone === 'gate') {
      // Firmly wrap all 5 right-hand fingers around the security wand handle (VRM 1.0 right fingers curl palmar with +rz)
      for (const fBone of RIGHT_GRIP_FINGER_BONES) {
        this.slerpBoneToEuler(fBone, 0.0, 0.0, 0.92, 0.96)
      }
      this.slerpBoneToEuler('rightThumbMetacarpal', 0.24, 0.35, 0.30, 0.92)
      this.slerpBoneToEuler('rightThumbProximal', 0.18, 0.42, 0.22, 0.92)
      this.slerpBoneToEuler('rightThumbDistal', 0.12, 0.35, 0.16, 0.90)

      if (!input.gateOpen) {
        // Active security checkpoint wand scan sweep held cleanly at chest-side / waist height
        // (unmistakably visible glowing detector paddle sweeping left-right, ZERO overlap with her masked face!)
        const isScanning = input.gateStatus === 'checking' || input.gateStatus === 'shall_not_pass'
        const sweepSpeed = isScanning ? 1.85 : 1.15
        const sweepAmp = isScanning ? 0.28 : 0.14
        const sweep = Math.sin(this.elapsed * sweepSpeed) * sweepAmp
        const liftBob = Math.sin(this.elapsed * sweepSpeed * 2.0) * (isScanning ? 0.04 : 0.02)

        this.slerpBoneToEuler('rightUpperArm', -0.08 + liftBob, 0.26 + sweep * 0.38, 0.96, 0.94)
        this.slerpBoneToEuler('rightLowerArm', -0.10, 0.72 + sweep * 0.48, -0.08, 0.94)
        this.slerpBoneToEuler('rightHand', -0.10, 0.08 + sweep * 0.28, 0.12, 0.90)
      }
    }

    // 7. Gaze & look-at-3-monitors target
    const lookingAtMonitors =
      input.sceneZone === 'workshop' &&
      (Boolean(input.isRobotWorking) ||
        input.armPose?.layer === 'vla_run' ||
        microCue === 'glance_monitors' ||
        this.activeGesture === 'point_monitors')

    const camX = input.cameraWorldPos?.[0] ?? 0
    const camY = input.cameraWorldPos?.[1] ?? 1.44
    const camZ = input.cameraWorldPos?.[2] ?? (input.sceneZone === 'gate' ? 6.5 : 1.4)

    let targetX = camX
    let targetY = camY
    let targetZ = camZ
    let desiredHeadPitch = 0
    let desiredHeadYaw = 0

    if (lookingAtMonitors) {
      targetX = MONITOR_SCREEN_CENTER_WORLD[0] + this.saccadeYaw * 0.25
      targetY = MONITOR_SCREEN_CENTER_WORLD[1] + this.saccadePitch * 0.20
      targetZ = MONITOR_SCREEN_CENTER_WORLD[2]
      desiredHeadPitch = 0.15
      desiredHeadYaw = -0.34
    } else {
      const gx = input.faceGaze ? input.faceGaze.x : 0
      const gy = input.faceGaze ? input.faceGaze.y : 0
      const ambientX = Math.sin(this.elapsed * 0.42) * 0.06
      const ambientY = Math.sin(this.elapsed * 0.65) * 0.025
      targetX = camX + gx * 0.42 + ambientX + this.saccadeYaw * 1.1
      targetY = camY + gy * 0.24 + ambientY + this.saccadePitch * 0.9
      targetZ = camZ
      desiredHeadYaw = THREE.MathUtils.clamp(gx * 0.22 + ambientX * 0.32, -0.26, 0.26)
      desiredHeadPitch = THREE.MathUtils.clamp(-gy * 0.14 - ambientY * 0.22, -0.20, 0.20)
    }

    if (microCue === 'subtle_nod') desiredHeadPitch += Math.sin(this.elapsed * 4.5) * 0.07
    if (isAudiblySpeakingNow) {
      const speechAmp = Math.max(0.25, input.lipSync.energy)
      desiredHeadPitch += Math.sin(this.elapsed * 5.2) * 0.042 * speechAmp
      desiredHeadYaw += Math.sin(this.elapsed * 2.4) * 0.032 * speechAmp
    } else if (this.speechState === 'listening') {
      desiredHeadPitch += 0.035
    }

    this.smoothLookX = damp(this.smoothLookX, targetX, 7.5, dt)
    this.smoothLookY = damp(this.smoothLookY, targetY, 7.5, dt)
    this.smoothLookZ = damp(this.smoothLookZ, targetZ, 7.5, dt)
    this.smoothHeadPitch = damp(this.smoothHeadPitch, desiredHeadPitch, 6.5, dt)
    this.smoothHeadYaw = damp(this.smoothHeadYaw, desiredHeadYaw, 6.5, dt)

    this.lookAtTarget.position.set(this.smoothLookX, this.smoothLookY, this.smoothLookZ)
    this.lookAtTarget.updateMatrixWorld()

    const attentiveRoll =
      microCue === 'curious_tilt'
        ? 0.09
        : microCue === 'playful_wink'
          ? -0.07
          : this.emotion === 'curious'
            ? 0.075
            : this.emotion === 'teasing'
              ? -0.07
              : this.speechState === 'listening'
                ? 0.04
                : 0
    this.applyAdditiveBoneEuler('neck', this.smoothHeadPitch * 0.45, this.smoothHeadYaw * 0.45, attentiveRoll * 0.4)
    this.applyAdditiveBoneEuler('head', this.smoothHeadPitch * 0.55, this.smoothHeadYaw * 0.55, attentiveRoll * 0.6)
    this.clampBoneAnatomicalEuler('neck', 0.28, 0.40, 0.20)
    this.clampBoneAnatomicalEuler('head', 0.34, 0.48, 0.24)

    if (typeof this.vrm.update === 'function') this.vrm.update(dt)
  }

  getDiagnostics(): FactoryAliceDiagnostics {
    return {
      sceneZone: this.sceneZone,
      speechState: this.speechState,
      emotion: this.emotion,
      activeGesture: this.activeGesture,
      loadedVrmaClips: Array.from(this.vrmaActions.keys()),
      activeVrmaClip: this.activeOneShotClip ?? this.currentBaseClip,
      hasCustomExpressions: this.hasUnlockedCustomExpressions(),
      visemeWeights: { ...this.visemeWeights },
      blinkWeight: this.blinkWeight,
    }
  }

  isDisposed(): boolean {
    return this.disposed
  }

  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    this.mixer.stopAllAction()
    this.mixer.uncacheRoot(this.vrm.scene)
    if (this.vrm.lookAt && this.vrm.lookAt.target === this.lookAtTarget) {
      this.vrm.lookAt.target = null
    }
  }
}
