import type { FactoryCameraMode } from '../types/factory'

export const FACTORY_INTERIOR_GLB_URL = '/models/factory/cyber-factory-interior-v1.glb'
export const FACTORY_LIGHTMAP_URL = '/models/factory/cyber-factory-lightmap-v1.jpg'
export const AIRLOCK_EXTERIOR_GLB_URL = '/models/factory/airlock-exterior-v1.glb'
export const AIRLOCK_LIGHTMAP_URL = '/models/factory/airlock-lightmap-v1.jpg'
export const TELEMETRY_CONSOLE_GLB_URL = '/models/factory/telemetry-console-v1.glb'
export const SO101_DESK_GLB_URL = '/models/so101/so101-desk-v1.glb'
export const SORTING_BENCH_PROPS_GLB_URL = '/models/items/sorting-bench-props-v1.glb'
export const FACTORY_HDRI_URL = '/hdri/factory_bay_1k.hdr'
export const BENCH_HDRI_URL = '/hdri/kiara_interior_1k.hdr'
export const VRM_CYBER_ALICE_URL = '/models/vrm/alice-cyber-dispatch-v1.vrm'

export const MONITOR_POSITION: readonly [number, number, number] = [-0.48, 1.05, 0.17]
export const MONITOR_ROTATION: readonly [number, number, number] = [0, 0.34, 0]
export const MONITOR_SCALE = 0.94

export const ALICE_CONSOLE_POS: readonly [number, number, number] = [0.22, 0.0, -0.46]

export interface CameraPreset {
  position: [number, number, number]
  target: [number, number, number]
  fov: number
}

export const FACTORY_CAMERA_PRESETS: Record<FactoryCameraMode, CameraPreset> = {
  // Pure scene Gate S1 hero shot framing full overhead sign, console desk, monitor, racks, and rear amber bay
  gate_s1: {
    position: [0.0, 1.46, 1.98],
    target: [0.0, 1.46, -1.05],
    fov: 46,
  },
  // First-time entrance view: shifted right so ALICE SORTING FACTORY airlock sign & blast door sit unobstructed on the left
  airlock_entrance: {
    position: [0.85, 1.48, 6.15],
    target: [0.72, 1.42, 2.35],
    fov: 45,
  },
  // Main operator seated behind cyber dispatch console
  console_seated: {
    position: [0.0, 1.42, 1.62],
    target: [0.0, 1.38, -0.58],
    fov: 44,
  },
  // Close-up inspecting the left telemetry console while leaving Alice unobstructed on the right
  telemetry_wall: {
    position: [-0.14, 1.28, 0.98],
    target: [-0.42, 1.22, 0.14],
    fov: 42,
  },
  // Unobstructed close-up on the rear automated SO-101 3-bin sorting workstation
  bench_closeup: {
    position: [-0.07, 1.56, -1.46],
    target: [-0.05, 1.04, -2.35],
    fov: 43,
  },
  // S67 mandatory steep lookdown check (-0.55 rad pitch) verifying floor/console grounding & contact AO
  steep_lookdown: {
    position: [0.0, 2.28, 1.48],
    target: [0.0, 0.85, -0.35],
    fov: 46,
  },
}

export function computeAdaptivePullback(aspect: number): number {
  const safeAspect = Number.isFinite(aspect) && aspect > 0.4 ? aspect : 16 / 9
  const narrowFactor = Math.max(0, Math.min(1, (16 / 9 - safeAspect) / (16 / 9 - 4 / 3)))
  return Number((narrowFactor * 0.22).toFixed(4))
}
