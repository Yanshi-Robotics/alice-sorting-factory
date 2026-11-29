import { useEffect, useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { useGLTF } from '@react-three/drei'
import * as THREE from 'three'
import type { ArmPoseState, SkuSlotId, StationInventory } from '../types/factory'
import { SO101_DESK_GLB_URL, SORTING_BENCH_PROPS_GLB_URL } from './sceneConfig'

interface SortingBenchTwinProps {
  armPose: ArmPoseState
  inventory: StationInventory
}

const DEG2RAD = Math.PI / 180

/**
 * Real-meter 3D SO-101 sorting bench digital twin:
 * - Renders calibrated SO-101 URDF mesh (`so101-desk-v1.glb`) driven by live 6-DOF joint telemetry
 * - Renders Blender-baked green A3 cutting mat + 3 beveled white sorting bins (left/middle/right) + 3 real snack pouches
 */
export function SortingBenchTwin({ armPose, inventory }: SortingBenchTwinProps) {
  const so101Gltf = useGLTF(SO101_DESK_GLB_URL)
  const propsGltf = useGLTF(SORTING_BENCH_PROPS_GLB_URL)

  const armScene = useMemo(() => so101Gltf.scene.clone(true), [so101Gltf.scene])
  const propsScene = useMemo(() => propsGltf.scene.clone(true), [propsGltf.scene])

  const jointsRef = useRef<Record<string, THREE.Object3D | null>>({})
  const pouchesRef = useRef<Record<SkuSlotId, THREE.Object3D | null>>({
    guoren: null,
    nangua: null,
    mahua: null,
  })

  useEffect(() => {
    const names = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
    const map: Record<string, THREE.Object3D | null> = {}
    for (const n of names) {
      map[n] = armScene.getObjectByName(n) ?? armScene.getObjectByName(`${n}_joint`) ?? null
    }
    jointsRef.current = map

    pouchesRef.current = {
      guoren: propsScene.getObjectByName('Pouch_guoren') ?? null,
      nangua: propsScene.getObjectByName('Pouch_nangua') ?? null,
      mahua: propsScene.getObjectByName('Pouch_mahua') ?? null,
    }
  }, [armScene, propsScene])

  useFrame((_, delta) => {
    const alpha = Math.min(1, delta * 14)
    const j = armPose.joints_deg || {}
    const pan = ((j['shoulder_pan.pos'] ?? 0.9) * DEG2RAD)
    const lift = ((j['shoulder_lift.pos'] ?? -103.5) * DEG2RAD)
    const elbow = ((j['elbow_flex.pos'] ?? 93.9) * DEG2RAD)
    const wflex = ((j['wrist_flex.pos'] ?? 74.1) * DEG2RAD)
    const wroll = ((j['wrist_roll.pos'] ?? 14.3) * DEG2RAD)
    const grip = ((j['gripper.pos'] ?? 1.0) / 100) * 1.05

    const jm = jointsRef.current
    if (jm.shoulder_pan) jm.shoulder_pan.rotation.y = THREE.MathUtils.lerp(jm.shoulder_pan.rotation.y, -pan, alpha)
    if (jm.shoulder_lift) jm.shoulder_lift.rotation.z = THREE.MathUtils.lerp(jm.shoulder_lift.rotation.z, -lift * 0.55, alpha)
    if (jm.elbow_flex) jm.elbow_flex.rotation.z = THREE.MathUtils.lerp(jm.elbow_flex.rotation.z, -elbow * 0.55, alpha)
    if (jm.wrist_flex) jm.wrist_flex.rotation.z = THREE.MathUtils.lerp(jm.wrist_flex.rotation.z, -wflex * 0.55, alpha)
    if (jm.wrist_roll) jm.wrist_roll.rotation.x = THREE.MathUtils.lerp(jm.wrist_roll.rotation.x, wroll, alpha)
    if (jm.gripper) jm.gripper.rotation.z = THREE.MathUtils.lerp(jm.gripper.rotation.z, grip, alpha)

    // Reflect live inventory & sorted bin positions for each pouch
    const matPos: Record<SkuSlotId, [number, number, number]> = {
      guoren: [-0.105, 0.014, 0.02],
      nangua: [0.0, 0.014, -0.015],
      mahua: [0.105, 0.014, 0.02],
    }
    const binPos: Record<SkuSlotId, [number, number, number]> = {
      guoren: [-0.145, 0.026, -0.195],
      nangua: [0.0, 0.026, -0.195],
      mahua: [0.145, 0.026, -0.195],
    }
    const binCounts: Record<SkuSlotId, number> = {
      guoren: inventory.bin_left,
      nangua: inventory.bin_middle,
      mahua: inventory.bin_right,
    }

    ;(['guoren', 'nangua', 'mahua'] as const).forEach((sku) => {
      const obj = pouchesRef.current[sku]
      if (!obj) return
      const onMat = inventory[sku] > 0
      const inBin = binCounts[sku] > 0
      obj.visible = onMat || inBin || armPose.grasped_sku === sku
      const target = onMat ? matPos[sku] : binPos[sku]
      obj.position.lerp(new THREE.Vector3(target[0], target[1], target[2]), alpha)
    })
  })

  return (
    <group position={[0, 0, 0]}>
      <primitive object={propsScene} />
      {/* Mount SO-101 base cleanly on left edge of the cutting mat facing +X across the workspace (matching physical desk) */}
      <group position={[-0.31, 0.005, 0.04]} rotation={[0, 0.12, 0]}>
        <primitive object={armScene} />
      </group>
    </group>
  )
}
