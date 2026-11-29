import type { FactoryCameraMode } from '../types/factory'

// Gate S1 v2 High-Craft PBR + Cycles UV2 GI Assets
export const WORKSHOP_INTERIOR_GLB_URL = '/models/factory/sorting-workshop-interior-v2.glb'
export const WORKSHOP_LIGHTMAP_URL = '/models/factory/sorting-workshop-lightmap-v2.jpg'
export const CYBER_GATE_EXTERIOR_GLB_URL = '/models/factory/cyber-gate-exterior-v2.glb'
export const CYBER_GATE_LIGHTMAP_URL = '/models/factory/cyber-gate-lightmap-v2.jpg'
export const TRI_MONITOR_CONSOLE_GLB_URL = '/models/factory/tri-monitor-console-v1.glb'
export const INDUSTRIAL_MONITOR_GLB_URL = TRI_MONITOR_CONSOLE_GLB_URL

// Compatibility exports for legacy callers
export const FACTORY_INTERIOR_GLB_URL = WORKSHOP_INTERIOR_GLB_URL
export const FACTORY_LIGHTMAP_URL = WORKSHOP_LIGHTMAP_URL
export const AIRLOCK_EXTERIOR_GLB_URL = CYBER_GATE_EXTERIOR_GLB_URL
export const AIRLOCK_LIGHTMAP_URL = CYBER_GATE_LIGHTMAP_URL
export const TELEMETRY_CONSOLE_GLB_URL = TRI_MONITOR_CONSOLE_GLB_URL

export const CYBER_GATE_HDRI_URL = '/hdri/cyber_gate_ibl_1k.hdr'
export const SORTING_WORKSHOP_HDRI_URL = '/hdri/sorting_workshop_ibl_1k.hdr'
export const FACTORY_HDRI_URL = SORTING_WORKSHOP_HDRI_URL

// Unified Wasteland Workwear Alice VRM 1.0 (Alice Style 2 likeness + wasteland utility workwear)
export const VRM_ALICE_WASTELAND_URL = '/models/vrm/alice-wasteland-v1.vrm'
export const VRM_ALICE_SECURITY_URL = VRM_ALICE_WASTELAND_URL
export const VRM_ALICE_WORKSHOP_URL = VRM_ALICE_WASTELAND_URL
export const VRM_CYBER_ALICE_URL = VRM_ALICE_WASTELAND_URL

// Exterior Cyber Gate Security Props (Blender 5.2 PBR GLBs — visible ONLY at exterior Gate)
export const GATE_TACTICAL_MASK_GLB_URL = '/models/props/tactical-mask-v1.glb'
export const GATE_SECURITY_WAND_GLB_URL = '/models/props/security-wand-v1.glb'

// Full 11-clip single-slot Blender 5.2.1 Factory VRMA suite
export const FACTORY_VRMA_CLIP_URLS = {
  idle: '/models/vrm/animations/factory_idle.vrma',
  listen_lean: '/models/vrm/animations/factory_listen_lean.vrma',
  wave: '/models/vrm/animations/factory_wave.vrma',
  dispatch: '/models/vrm/animations/factory_dispatch.vrma',
  point_monitors: '/models/vrm/animations/factory_point_monitors.vrma',
  celebrate: '/models/vrm/animations/factory_celebrate.vrma',
  think: '/models/vrm/animations/factory_think.vrma',
  heart: '/models/vrm/animations/factory_heart.vrma',
  shrug: '/models/vrm/animations/factory_shrug.vrma',
  gate_block: '/models/vrm/animations/factory_gate_block.vrma',
  gate_welcome: '/models/vrm/animations/factory_gate_welcome.vrma',
} as const

export type FactoryVrmaClipName = keyof typeof FACTORY_VRMA_CLIP_URLS

// Foreground 3-Screen Security Control-Room Console seated flush on widened left-front bolted deck (y = 1.050 m).
// Expanded MAIN center screen aligned flush with TOP screen top height while shifting left column (TOP + WRIST)
// further left and keeping right edge (`world x = -0.155 m`) completely clear of Alice's right-side region.
export const MONITOR_POSITION: readonly [number, number, number] = [-0.55, 1.05, 0.12]
export const MONITOR_ROTATION: readonly [number, number, number] = [0, 0.24, 0]
export const MONITOR_SCALE = 1.24
export const MONITOR_SCREEN_CENTER_WORLD: readonly [number, number, number] = [-0.56, 1.34, 0.12]

// Character Anchor Positions:
// - Workshop: grounded on floor (y = 0.0), 18.4 cm clean gap to left 3-screen console
// - Exterior Gate: grounded at exact wet asphalt surface (y = 0.0, in front of z=[2.45..2.74] 4 cm threshold)
export const ALICE_WORKSHOP_POS: readonly [number, number, number] = [0.22, 0.0, -0.34]
export const ALICE_WORKSHOP_ROT_Y = -0.14
export const ALICE_GATE_POS: readonly [number, number, number] = [-0.22, 0.0, 3.12]
export const ALICE_GATE_ROT_Y = 0.12
export const ALICE_CONSOLE_POS = ALICE_WORKSHOP_POS

export interface CameraPreset {
  position: [number, number, number]
  target: [number, number, number]
  fov: number
}

export interface CinematicCameraOverride {
  position: [number, number, number]
  target: [number, number, number]
  fov?: number
}

export function isExteriorCameraMode(mode: FactoryCameraMode): boolean {
  return mode === 'waiting_outside' || mode === 'gate_entry' || mode === 'airlock_entrance' || mode === 'gate_lookdown'
}

export const FACTORY_CAMERA_PRESETS: Record<FactoryCameraMode, CameraPreset> = {
  // Pure scene Gate S1 interior hero framing overhead sign, foreground conveyor, 3-screen bay, PLC bay & logistics shelves
  gate_s1: {
    position: [0.0, 1.48, 1.66],
    target: [0.0, 1.32, -0.58],
    fov: 43,
  },
  // Centered Cyberpunk Factory Gate hero (full marquee, armored doors, access kiosk, wet apron reflections, 60s AFK zone)
  waiting_outside: {
    position: [-0.08, 1.44, 6.55],
    target: [-0.08, 1.40, 2.35],
    fov: 43,
  },
  // Right-shifted entrance view so left-center cleanly exposes blast gate + neon sign + Wasteland Alice beside right-docked gate card
  gate_entry: {
    position: [0.76, 1.48, 6.58],
    target: [0.56, 1.40, 2.35],
    fov: 43,
  },
  // Compatibility alias for Phase 1 tests (`airlock_entrance.position[0] > 0.5`)
  airlock_entrance: {
    position: [0.76, 1.48, 6.58],
    target: [0.56, 1.40, 2.35],
    fov: 43,
  },
  // Exterior steep lookdown grounding & wet puddle reflection check
  gate_lookdown: {
    position: [-0.10, 2.48, 5.55],
    target: [-0.10, 0.72, 2.42],
    fov: 46,
  },
  // Main operator seated directly across conveyor from Wasteland Alice (right) + enlarged 3-screen control-room bay (left)
  workshop_seated: {
    position: [-0.20, 1.40, 1.84],
    target: [-0.20, 1.32, -0.34],
    fov: 43,
  },
  console_seated: {
    position: [-0.20, 1.40, 1.84],
    target: [-0.20, 1.32, -0.34],
    fov: 43,
  },
  // Close-up inspecting the enlarged 3-screen control-room console (tall MAIN + left-shifted TOP/WRIST, Alice right region untouched)
  monitor_inspector: {
    position: [-0.18, 1.36, 1.26],
    target: [-0.47, 1.32, 0.12],
    fov: 43,
  },
  telemetry_wall: {
    position: [-0.18, 1.36, 1.26],
    target: [-0.47, 1.32, 0.12],
    fov: 43,
  },
  // Legacy rear bench close-up alias
  bench_closeup: {
    position: [0.16, 1.50, -0.42],
    target: [1.45, 1.42, -1.68],
    fov: 43,
  },
  // S67 mandatory steep lookdown check (-0.55 rad pitch) verifying conveyor legs, floor grounding & contact AO
  steep_lookdown: {
    position: [0.0, 2.36, 1.48],
    target: [0.0, 0.84, -0.25],
    fov: 45,
  },
}

export function computeAdaptivePullback(aspect: number): number {
  const safeAspect = Number.isFinite(aspect) && aspect > 0.4 ? aspect : 16 / 9
  const narrowFactor = Math.max(0, Math.min(1, (16 / 9 - safeAspect) / (16 / 9 - 4 / 3)))
  return Number((narrowFactor * 0.26).toFixed(4))
}

export function resolveWorkshopPresetForAspect(mode: FactoryCameraMode, aspect: number): CameraPreset {
  const base = FACTORY_CAMERA_PRESETS[mode] ?? FACTORY_CAMERA_PRESETS.gate_s1
  if (mode === 'workshop_seated' || mode === 'console_seated' || mode === 'gate_s1') {
    const pullback = computeAdaptivePullback(aspect)
    return {
      position: [base.position[0], base.position[1], base.position[2] + pullback],
      target: [...base.target],
      fov: base.fov,
    }
  }
  if (mode === 'monitor_inspector' || mode === 'telemetry_wall') {
    const pullback = computeAdaptivePullback(aspect) * 1.35
    return {
      position: [base.position[0] - pullback * 0.12, base.position[1], base.position[2] + pullback],
      target: [...base.target],
      fov: base.fov,
    }
  }
  return base
}
