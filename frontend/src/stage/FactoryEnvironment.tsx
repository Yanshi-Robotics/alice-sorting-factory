import { useEffect } from 'react'
import { useThree } from '@react-three/fiber'
import * as THREE from 'three'
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js'
import { FACTORY_HDRI_URL } from './sceneConfig'

interface FactoryEnvironmentProps {
  hdrUrl?: string
  envIntensity?: number
}

/**
 * Zone-isolated dark industrial PMREM IBL + real shadowed warm/cool cinematic SpotLights.
 * Enforces S62 Cartridge A indoor anti-washout caps: hemi <= 0.25, scene.environmentIntensity <= 0.36.
 */
export function FactoryEnvironment({
  hdrUrl = FACTORY_HDRI_URL,
  envIntensity = 0.34,
}: FactoryEnvironmentProps) {
  const { gl, scene } = useThree()

  useEffect(() => {
    let disposed = false
    const loader = new RGBELoader()
    const pmrem = new THREE.PMREMGenerator(gl)
    pmrem.compileEquirectangularShader()
    let envRT: THREE.WebGLRenderTarget | null = null

    loader.load(hdrUrl, (hdrTex) => {
      if (disposed) {
        hdrTex.dispose()
        return
      }
      hdrTex.mapping = THREE.EquirectangularReflectionMapping
      envRT = pmrem.fromEquirectangular(hdrTex)
      hdrTex.dispose()
      scene.environment = envRT.texture
      scene.environmentIntensity = Math.min(0.36, Math.max(0.12, envIntensity))
    })

    return () => {
      disposed = true
      if (envRT) envRT.dispose()
      pmrem.dispose()
    }
  }, [gl, scene, hdrUrl, envIntensity])

  return (
    <>
      <color attach="background" args={['#090d13']} />
      {/* Anti-washout dark industrial hemisphere fill (strictly <= 0.25) */}
      <hemisphereLight args={['#8fb8d4', '#1b2029', 0.22]} />

      {/* Primary shadowed cool-white key illuminating console & workstation */}
      <spotLight
        position={[1.1, 2.65, 0.72]}
        angle={0.82}
        penumbra={0.62}
        intensity={9.5}
        distance={8.5}
        decay={2}
        color="#d9ecff"
        castShadow
        shadow-mapSize-width={1024}
        shadow-mapSize-height={1024}
        shadow-bias={-0.0005}
      />

      {/* Secondary shadowed warm-amber industrial bay hero light illuminating SO-101 sorting workstation */}
      <spotLight
        position={[0.0, 2.55, -1.75]}
        angle={0.95}
        penumbra={0.62}
        intensity={20.0}
        distance={9.0}
        decay={2}
        color="#ffbe5c"
        castShadow
        shadow-mapSize-width={1024}
        shadow-mapSize-height={1024}
        shadow-bias={-0.0005}
      />

      {/* Gentle cyan rim accent on left telemetry console & server bay */}
      <directionalLight position={[-2.2, 2.1, 1.2]} intensity={0.55} color="#5cd2e6" />
      {/* Airlock entrance dedicated warm amber + cool cyan lights */}
      <pointLight position={[-0.35, 2.65, 4.35]} intensity={12.0} distance={8.5} decay={2} color="#ffba56" />
      <pointLight position={[1.85, 2.55, 5.75]} intensity={6.5} distance={8.5} decay={2} color="#4ad4ea" />
    </>
  )
}
