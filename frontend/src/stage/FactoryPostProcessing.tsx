import { memo, useEffect } from 'react'
import { useThree } from '@react-three/fiber'
import { Bloom, EffectComposer, SMAA, ToneMapping, Vignette } from '@react-three/postprocessing'
import { ToneMappingMode } from 'postprocessing'
import * as THREE from 'three'
import type { FactoryDebugMode, RenderQuality } from '../types/factory'

interface FactoryPostProcessingProps {
  debugMode: FactoryDebugMode
  renderQuality?: RenderQuality
}

/**
 * Single-Pass Linear HalfFloat -> SMAA -> Calibrated HDR Bloom -> Vignette -> Single AgX ToneMapping.
 * Guarantees renderer.toneMapping = NoToneMapping whenever EffectComposer owns tonemapping.
 */
export const FactoryPostProcessing = memo(function FactoryPostProcessing({
  debugMode,
  renderQuality = 'cinema',
}: FactoryPostProcessingProps) {
  const { gl } = useThree()
  const composerEnabled = debugMode !== 1
  const isDiagnostic = debugMode >= 3
  const isFast = renderQuality === 'fast'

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
    <EffectComposer frameBufferType={THREE.HalfFloatType} multisampling={0}>
      <SMAA />
      {!isDiagnostic && !isFast ? (
        <Bloom mipmapBlur luminanceThreshold={1.04} intensity={0.42} radius={0.68} />
      ) : (
        <></>
      )}
      {!isDiagnostic ? <Vignette eskil={false} offset={0.22} darkness={0.38} /> : <></>}
      <ToneMapping mode={ToneMappingMode.AGX} />
    </EffectComposer>
  )
})
