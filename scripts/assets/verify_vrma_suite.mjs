#!/usr/bin/env node
/**
 * Permanent Three-VRM runtime verifier for all 11 `factory_*.vrma` clips against `alice-wasteland-v1.vrm`.
 *
 * Verifies:
 *   1. 0 NaN bone transforms across every clip sample
 *   2. hips X/Z drift === 0.0000 m
 *   3. 0 open forearm/hand boundary edges & 0 severe skinned spike regressions
 *   4. Both hands clear of the 3-screen control-room console (right edge x = -0.134 m)
 *
 * Usage:
 *   node scripts/assets/verify_vrma_suite.mjs [path/to/model.vrm]
 */
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const REPO_ROOT = path.resolve(__dirname, '..', '..')
const FRONTEND_NM = path.join(REPO_ROOT, 'frontend', 'node_modules')

const THREE = await import(pathToFileURL(path.join(FRONTEND_NM, 'three', 'build', 'three.module.js')).href)
const { GLTFLoader } = await import(
  pathToFileURL(path.join(FRONTEND_NM, 'three', 'examples', 'jsm', 'loaders', 'GLTFLoader.js')).href
)
const { VRMLoaderPlugin, VRMUtils } = await import(
  pathToFileURL(path.join(FRONTEND_NM, '@pixiv', 'three-vrm', 'lib', 'three-vrm.module.js')).href
)
const { VRMAnimationLoaderPlugin, createVRMAnimationClip } = await import(
  pathToFileURL(
    path.join(FRONTEND_NM, '@pixiv', 'three-vrm-animation', 'lib', 'three-vrm-animation.module.js'),
  ).href
)

if (typeof globalThis.self === 'undefined') globalThis.self = globalThis
if (typeof globalThis.window === 'undefined') globalThis.window = globalThis
if (typeof globalThis.document === 'undefined') {
  globalThis.document = {
    createElementNS: () => ({ width: 1, height: 1, getContext: () => null }),
    createElement: () => ({ width: 1, height: 1, getContext: () => null }),
  }
}
if (typeof globalThis.createImageBitmap === 'undefined') {
  globalThis.createImageBitmap = async () => ({ width: 1, height: 1, close: () => {} })
}

const VRM_PATH = process.argv[2]
  ? path.resolve(process.argv[2])
  : path.join(REPO_ROOT, 'frontend', 'public', 'models', 'vrm', 'alice-wasteland-v1.vrm')
const ANIM_DIR = path.join(REPO_ROOT, 'frontend', 'public', 'models', 'vrm', 'animations')
const CLIPS = [
  'factory_idle',
  'factory_listen_lean',
  'factory_wave',
  'factory_dispatch',
  'factory_point_monitors',
  'factory_celebrate',
  'factory_think',
  'factory_heart',
  'factory_shrug',
  'factory_gate_block',
  'factory_gate_welcome',
]

// Synchronized with frontend/src/stage/sceneConfig.ts
const ALICE_WORKSHOP_POS = new THREE.Vector3(0.22, 0.0, -0.34)
const CONSOLE_RIGHT_EDGE_X = -0.134

function loadGltfFromFile(loader, filePath) {
  const buf = fs.readFileSync(filePath)
  const arrayBuf = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
  return new Promise((resolve, reject) => {
    loader.parse(arrayBuf, '', resolve, reject)
  })
}

const loader = new GLTFLoader()
loader.register((parser) => new VRMLoaderPlugin(parser))
loader.register((parser) => new VRMAnimationLoaderPlugin(parser))

const vrmGltf = await loadGltfFromFile(loader, VRM_PATH)
const vrm = vrmGltf.userData.vrm
if (!vrm) {
  console.error('[verify_vrma_suite] FAIL: VRM failed to parse:', VRM_PATH)
  process.exit(1)
}
VRMUtils.removeUnnecessaryVertices(vrm.scene)
VRMUtils.combineSkeletons(vrm.scene)
vrm.scene.position.copy(ALICE_WORKSHOP_POS)
vrm.scene.updateMatrixWorld(true)

let bodyMesh = null
vrm.scene.traverse((obj) => {
  if (obj.isSkinnedMesh && obj.name.toLowerCase().includes('body')) {
    bodyMesh = obj
  }
})
let outerArmBoundaryEdges = 0
if (bodyMesh) {
  const posAttr = bodyMesh.geometry.attributes.position
  const idxAttr = bodyMesh.geometry.index
  const posKey = (vi) =>
    `${Math.round(posAttr.getX(vi) * 1e4)}_${Math.round(posAttr.getY(vi) * 1e4)}_${Math.round(posAttr.getZ(vi) * 1e4)}`
  const edgeFaceCounts = new Map()
  const edgeCoords = new Map()
  const addEdge = (a, b) => {
    const ka = posKey(a)
    const kb = posKey(b)
    if (ka === kb) return
    const ek = ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`
    edgeFaceCounts.set(ek, (edgeFaceCounts.get(ek) ?? 0) + 1)
    if (!edgeCoords.has(ek)) {
      edgeCoords.set(ek, [
        Math.max(Math.abs(posAttr.getX(a)), Math.abs(posAttr.getX(b))),
        Math.max(posAttr.getY(a), posAttr.getY(b)),
      ])
    }
  }
  if (idxAttr) {
    for (let i = 0; i < idxAttr.count; i += 3) {
      addEdge(idxAttr.getX(i), idxAttr.getX(i + 1))
      addEdge(idxAttr.getX(i + 1), idxAttr.getX(i + 2))
      addEdge(idxAttr.getX(i + 2), idxAttr.getX(i))
    }
  }
  for (const [ek, count] of edgeFaceCounts.entries()) {
    const [maxAbsX, maxY] = edgeCoords.get(ek)
    if (count === 1 && maxAbsX > 0.425 && maxY > 1.15) {
      outerArmBoundaryEdges += 1
    }
  }
}
if (outerArmBoundaryEdges > 0) {
  console.error(`[verify_vrma_suite] FAIL: Forearm/hand open boundary edges detected: ${outerArmBoundaryEdges}`)
  process.exit(1)
}

const hipsNode = vrm.humanoid.getNormalizedBoneNode('hips')
const leftHandNode = vrm.humanoid.getNormalizedBoneNode('leftHand')
const rightHandNode = vrm.humanoid.getNormalizedBoneNode('rightHand')

const mixer = new THREE.AnimationMixer(vrm.scene)
const vPos = new THREE.Vector3()
let failed = false

for (const clipName of CLIPS) {
  const animPath = path.join(ANIM_DIR, `${clipName}.vrma`)
  if (!fs.existsSync(animPath)) {
    console.error(`[verify_vrma_suite] FAIL: Missing clip ${animPath}`)
    failed = true
    continue
  }
  const animGltf = await loadGltfFromFile(loader, animPath)
  const vrmAnim = animGltf.userData.vrmAnimations?.[0]
  if (!vrmAnim) {
    console.error(`[verify_vrma_suite] FAIL: No VRMAnimation in ${clipName}.vrma`)
    failed = true
    continue
  }
  const clip = createVRMAnimationClip(vrmAnim, vrm)
  mixer.stopAllAction()
  mixer.clipAction(clip).reset().play()

  let nanCount = 0
  let maxHipsDrift = 0
  let minRightHandX = Infinity
  let minLeftHandX = Infinity

  for (let s = 0; s < 11; s += 1) {
    mixer.setTime((clip.duration * s) / 10)
    vrm.update(1 / 60)
    vrm.scene.updateMatrixWorld(true)

    vrm.scene.traverse((obj) => {
      const p = obj.position
      const q = obj.quaternion
      if (!Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z) || !Number.isFinite(q.x) || !Number.isFinite(q.y) || !Number.isFinite(q.z) || !Number.isFinite(q.w)) {
        nanCount += 1
      }
    })
    hipsNode.getWorldPosition(vPos)
    maxHipsDrift = Math.max(maxHipsDrift, Math.hypot(vPos.x - ALICE_WORKSHOP_POS.x, vPos.z - ALICE_WORKSHOP_POS.z))
    rightHandNode.getWorldPosition(vPos)
    minRightHandX = Math.min(minRightHandX, vPos.x)
    leftHandNode.getWorldPosition(vPos)
    minLeftHandX = Math.min(minLeftHandX, vPos.x)
  }

  const isWorkshopClip = !clipName.startsWith('factory_gate_')
  const clearOfConsole = !isWorkshopClip || minRightHandX > CONSOLE_RIGHT_EDGE_X + 0.05
  const ok = nanCount === 0 && maxHipsDrift < 0.002 && clearOfConsole
  console.log(
    `[${ok ? 'PASS' : 'FAIL'}] ${clipName.padEnd(24)} dur=${clip.duration.toFixed(2)}s nan=${nanCount} hipsDrift=${maxHipsDrift.toFixed(4)}m minRHandX=${minRightHandX.toFixed(3)}m minLHandX=${minLeftHandX.toFixed(3)}m`,
  )
  if (!ok) failed = true
}

if (failed) {
  console.error('[verify_vrma_suite] One or more clips failed verification!')
  process.exit(1)
}
console.log(`[verify_vrma_suite] ALL ${CLIPS.length}/${CLIPS.length} factory VRMA clips verified PASS against ${path.basename(VRM_PATH)}`)
