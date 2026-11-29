import { memo, useCallback, useEffect } from 'react'
import { useThree } from '@react-three/fiber'
import { Bloom, EffectComposer, SMAA, ToneMapping, Vignette } from '@react-three/postprocessing'
import { RenderPass, ToneMappingMode } from 'postprocessing'
import * as THREE from 'three'
import type { FactoryDebugMode, RenderQuality } from '../types/factory'
import { VRM_PORTRAIT_LAYER, WORLD_LAYER } from './FactoryEnvironment'

export const FACTORY_ALICE_ROOT_NAME = 'factory-alice-vrm-root'

interface FactoryPostProcessingProps {
  debugMode: FactoryDebugMode
  renderQuality?: RenderQuality
}

function hasVisibleLayer1Alice(scene: THREE.Scene): boolean {
  const root = scene.getObjectByName(FACTORY_ALICE_ROOT_NAME)
  return Boolean(root && root.visible)
}

/**
 * Isolated Two-Pass Layer RenderPass for `EffectComposer`:
 * - Pass 1 (`WORLD_LAYER = 0`): renders PBR Cyber Gate / Workshop + 3-screen control bay with high-intensity
 *   cinematic PBR spotlights (20+ intensity) while skipping MToon Alice.
 * - Pass 2 (`VRM_PORTRAIT_LAYER = 1`): renders Wasteland Alice VRM 1.0 strictly under her calibrated Layer-1
 *   MToon portrait lighting rig against Pass 1's depth buffer (preserving conveyor & monitor occlusion with
 *   ZERO scene spotlight blowout or white face bloom!).
 */
export class LayeredFactoryRenderPass extends RenderPass {
  constructor(scene: THREE.Scene, camera: THREE.Camera) {
    super(scene, camera)
  }

  override render(
    renderer: THREE.WebGLRenderer,
    inputBuffer: THREE.WebGLRenderTarget,
    outputBuffer: THREE.WebGLRenderTarget,
    deltaTime?: number,
    stencilTest?: boolean,
  ): void {
    const cam = this.camera
    const scn = this.scene
    if (!cam || !scn) {
      super.render(renderer, inputBuffer, outputBuffer, deltaTime, stencilTest)
      return
    }
    const prevMask = cam.layers.mask
    try {
      cam.layers.set(WORLD_LAYER)
      super.render(renderer, inputBuffer, outputBuffer, deltaTime, stencilTest)

      if (hasVisibleLayer1Alice(scn)) {
        const prevAutoClear = renderer.autoClear
        const prevShadowAutoUpdate = renderer.shadowMap.autoUpdate
        const prevBackground = scn.background
        try {
          cam.layers.set(VRM_PORTRAIT_LAYER)
          renderer.autoClear = false
          renderer.shadowMap.autoUpdate = false
          scn.background = null
          renderer.setRenderTarget(this.renderToScreen ? null : inputBuffer)
          renderer.render(scn, cam)
        } finally {
          scn.background = prevBackground
          renderer.shadowMap.autoUpdate = prevShadowAutoUpdate
          renderer.autoClear = prevAutoClear
        }
      }
    } finally {
      cam.layers.mask = prevMask
    }
  }
}

/**
 * Single-Pass Linear HalfFloat -> Layered World/Portrait Render -> SMAA -> Calibrated Cinema HDR Bloom ->
 * Vignette -> Single AgX ToneMapping (zero double-tonemap).
 */
export const FactoryPostProcessing = memo(function FactoryPostProcessing({
  debugMode,
  renderQuality = 'cinema',
}: FactoryPostProcessingProps) {
  const { gl } = useThree()
  const composerEnabled = debugMode !== 1
  const isDiagnostic = debugMode >= 3
  const isFast = renderQuality === 'fast'

  const createLayeredRenderPass = useCallback(
    (scene: THREE.Scene, camera: THREE.Camera) => new LayeredFactoryRenderPass(scene, camera),
    [],
  )

  useEffect(() => {
    if (composerEnabled) {
      gl.toneMapping = THREE.NoToneMapping
      gl.toneMappingExposure = 1.0
    } else {
      gl.toneMapping = THREE.AgXToneMapping
      gl.toneMappingExposure = 1.0
    }
  }, [gl, composerEnabled])

  if (!composerEnabled) return null

  return (
    <EffectComposer
      frameBufferType={THREE.HalfFloatType}
      multisampling={0}
      renderPass={createLayeredRenderPass}
    >
      <SMAA />
      {!isDiagnostic && !isFast ? (
        <Bloom mipmapBlur luminanceThreshold={1.28} intensity={0.18} radius={0.44} />
      ) : (
        <></>
      )}
      {!isDiagnostic ? <Vignette eskil={false} offset={0.20} darkness={0.44} /> : <></>}
      <ToneMapping mode={ToneMappingMode.AGX} />
    </EffectComposer>
  )
})
