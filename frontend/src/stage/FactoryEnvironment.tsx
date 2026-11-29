import { Component, type ErrorInfo, type ReactNode, memo, useEffect, useMemo, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import * as THREE from 'three'
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js'
import type { GateAccessStatus } from '../types/factory'
import { CYBER_GATE_HDRI_URL, SORTING_WORKSHOP_HDRI_URL } from './sceneConfig'

export const WORLD_LAYER = 0
export const VRM_PORTRAIT_LAYER = 1

export class ModelErrorBoundary extends Component<
  { fallback?: ReactNode; children: ReactNode },
  { hasError: boolean }
> {
  constructor(props: { fallback?: ReactNode; children: ReactNode }) {
    super(props)
    this.state = { hasError: false }
  }

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true }
  }

  componentDidCatch(_err: Error, _info: ErrorInfo) {
    // Error boundary prevents optional GLB/VRM errors from crashing WebGL canvas
  }

  render() {
    if (this.state.hasError) {
      return this.props.fallback ?? null
    }
    return this.props.children
  }
}

const VOLUMETRIC_SHAFT_VERT = /* glsl */ `
varying vec2 vUv;
varying vec3 vNormalView;
varying vec3 vViewPos;

void main() {
  vUv = uv;
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  vViewPos = -mvPos.xyz;
  vNormalView = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * mvPos;
}
`

const VOLUMETRIC_SHAFT_FRAG = /* glsl */ `
uniform vec3 uColor;
uniform float uOpacity;
uniform float uTime;

varying vec2 vUv;
varying vec3 vNormalView;
varying vec3 vViewPos;

void main() {
  vec3 viewDir = normalize(vViewPos);
  // Crisp soft Fresnel edge fade (zero hard cylinder edges, zero milky washout)
  float edgeFade = pow(abs(dot(normalize(vNormalView), viewDir)), 2.4);
  float topFade = 1.0 - smoothstep(0.86, 1.0, vUv.y);
  float bottomFade = smoothstep(0.0, 0.78, vUv.y);
  float drift = 0.90 + 0.10 * sin(vUv.x * 12.566 + uTime * 0.40 + vUv.y * 4.0);
  float alpha = edgeFade * topFade * bottomFade * drift * uOpacity;
  gl_FragColor = vec4(uColor, alpha);
}
`

interface ShaftSpec {
  pos: [number, number, number]
  rot?: [number, number, number]
  topR: number
  botR: number
  height: number
  color: string
  opacity: number
}

const VolumetricAtmosphere = memo(function VolumetricAtmosphere({
  isExterior,
  gateStatus,
}: {
  isExterior: boolean
  gateStatus: GateAccessStatus
}) {
  const matRefs = useRef<THREE.ShaderMaterial[]>([])

  const gateAccent =
    gateStatus === 'pass' ? '#18f0ba' : gateStatus === 'checking' ? '#f5b83c' : '#ff2c4a'

  const shafts: ShaftSpec[] = useMemo(() => {
    if (isExterior) {
      return [
        { pos: [-0.22, 2.08, 3.06], topR: 0.22, botR: 0.92, height: 2.04, color: '#ffbe66', opacity: 0.024 },
        { pos: [-1.45, 2.10, 3.08], topR: 0.18, botR: 0.78, height: 1.98, color: '#24d8f8', opacity: 0.020 },
        { pos: [1.18, 2.10, 3.08], topR: 0.18, botR: 0.78, height: 1.98, color: '#f0348c', opacity: 0.020 },
        { pos: [-0.22, 1.48, 2.66], topR: 0.28, botR: 0.72, height: 1.48, color: gateAccent, opacity: 0.016 },
      ]
    }
    return [
      { pos: [-0.88, 1.66, 0.16], topR: 0.15, botR: 0.64, height: 1.40, color: '#ffb658', opacity: 0.022 },
      { pos: [0.08, 1.66, 0.16], topR: 0.15, botR: 0.68, height: 1.40, color: '#ffc068', opacity: 0.025 },
      { pos: [1.06, 1.66, 0.16], topR: 0.15, botR: 0.64, height: 1.40, color: '#ffb658', opacity: 0.020 },
      { pos: [-0.06, 1.72, -1.35], topR: 0.20, botR: 0.76, height: 1.44, color: '#38d2f4', opacity: 0.018 },
    ]
  }, [isExterior, gateAccent])

  const shaftMats = useMemo(() => {
    return shafts.map(
      (s) =>
        new THREE.ShaderMaterial({
          vertexShader: VOLUMETRIC_SHAFT_VERT,
          fragmentShader: VOLUMETRIC_SHAFT_FRAG,
          transparent: true,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
          side: THREE.DoubleSide,
          uniforms: {
            uColor: { value: new THREE.Color(s.color) },
            uOpacity: { value: s.opacity },
            uTime: { value: 0 },
          },
        }),
    )
  }, [shafts])

  useEffect(() => {
    matRefs.current = shaftMats
    return () => {
      for (const m of shaftMats) m.dispose()
    }
  }, [shaftMats])

  useFrame((state) => {
    const t = state.clock.elapsedTime
    for (const m of matRefs.current) {
      m.uniforms.uTime.value = t
    }
  })

  return (
    <group name="volumetric-atmosphere">
      {shafts.map((s, idx) => (
        <mesh
          key={`${isExterior ? 'ext' : 'int'}-shaft-${idx}`}
          position={s.pos}
          rotation={s.rot ?? [0, 0, 0]}
          material={shaftMats[idx]}
          renderOrder={4}
        >
          <cylinderGeometry args={[s.topR, s.botR, s.height, 24, 1, true]} />
        </mesh>
      ))}
    </group>
  )
})

interface FactoryEnvironmentProps {
  isExterior: boolean
  gateStatus?: GateAccessStatus
  debugMode?: number
}

/**
 * AAA Zone-Matched Baked 360° PMREM IBL + Deep 5:1 Chiaroscuro Shadowed Cinema Lighting + Volumetric Shafts.
 * Enforces S62 Cartridge A indoor anti-washout caps: hemi <= 0.14, scene.environmentIntensity <= 0.36.
 */
export function FactoryEnvironment({
  isExterior,
  gateStatus = 'shall_not_pass',
  debugMode = 0,
}: FactoryEnvironmentProps) {
  const { gl, scene } = useThree()
  const hdrUrl = isExterior ? CYBER_GATE_HDRI_URL : SORTING_WORKSHOP_HDRI_URL
  const targetEnvIntensity = isExterior ? 0.36 : 0.30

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
      scene.environmentIntensity = targetEnvIntensity
    })

    return () => {
      disposed = true
      if (envRT) envRT.dispose()
      pmrem.dispose()
    }
  }, [gl, scene, hdrUrl, targetEnvIntensity])

  const gateAccentColor =
    gateStatus === 'pass' ? '#12f5bc' : gateStatus === 'checking' ? '#f6ba3c' : '#ff2242'
  const showVolumetrics = debugMode === 0 || debugMode === 1

  return (
    <>
      <color attach="background" args={[isExterior ? '#04060c' : '#05080e']} />
      <fog
        attach="fog"
        args={[isExterior ? '#050812' : '#060a11', isExterior ? 7.2 : 5.8, isExterior ? 20.0 : 16.5]}
      />

      {/* Deep chiaroscuro anti-washout hemisphere base (<= 0.14 preserves rich dark blacks!) */}
      <hemisphereLight args={[isExterior ? '#5688b8' : '#6a96b8', '#0d1118', isExterior ? 0.10 : 0.12]} />

      {isExterior ? (
        <>
          {/* Exterior Hero Key: tight warm-amber overhead canopy spot casting 2048x2048 razor shadows onto armored door & rain apron */}
          <spotLight
            position={[-0.22, 3.06, 3.80]}
            angle={0.72}
            penumbra={0.68}
            intensity={20.0}
            distance={10.5}
            decay={2}
            color="#ffc46b"
            castShadow
            shadow-mapSize-width={2048}
            shadow-mapSize-height={2048}
            shadow-bias={-0.00035}
          />
          {/* Dynamic gate PASS/FAIL bounce raking gently across blast-door ribs & mirror-wet asphalt */}
          <pointLight
            position={[-0.22, 1.56, 3.04]}
            intensity={gateStatus === 'pass' ? 5.2 : 6.0}
            distance={6.8}
            decay={2}
            color={gateAccentColor}
          />
          {/* Dramatic Cyberpunk alley dual-tone specular rims: balanced cyan left, hot magenta right */}
          <pointLight position={[-2.18, 2.02, 3.55]} intensity={6.2} distance={7.2} decay={2} color="#18c8e8" />
          <pointLight position={[1.82, 2.38, 3.52]} intensity={6.6} distance={7.2} decay={2} color="#e62884" />
          {/* Low-angle wet asphalt specular grazing light behind camera to ignite puddle highlights */}
          <pointLight position={[-0.10, 0.65, 5.40]} intensity={2.4} distance={6.5} decay={2} color="#5eb8e8" />
        </>
      ) : (
        <>
          {/* Interior Hero Key: sculpted warm-gold 2900K industrial pendant pool with 2048x2048 crisp shadows */}
          <spotLight
            position={[0.14, 2.50, 0.72]}
            angle={0.70}
            penumbra={0.72}
            intensity={21.0}
            distance={8.2}
            decay={2}
            color="#ffbe64"
            castShadow
            shadow-mapSize-width={2048}
            shadow-mapSize-height={2048}
            shadow-bias={-0.00035}
          />
          {/* Secondary shadowed cool-teal architectural key sculpting corrugated backdrop, overhead pipes & PLC cabinet */}
          <spotLight
            position={[-0.84, 2.48, -0.32]}
            angle={0.78}
            penumbra={0.72}
            intensity={12.5}
            distance={8.0}
            decay={2}
            color="#7cd4ff"
            castShadow
            shadow-mapSize-width={2048}
            shadow-mapSize-height={2048}
            shadow-bias={-0.00035}
          />
          {/* Warm tungsten grazing accent on right-rear 3-tier BIN-01/02/03 molded logistics totes */}
          <pointLight position={[1.22, 1.96, -0.84]} intensity={7.2} distance={5.2} decay={2} color="#ffb24c" />
          {/* Crisp cool-cyan rim grazing left Rittal PLC cabinet & 3D brushed-titanium monitor hood */}
          <pointLight position={[-1.28, 1.78, -0.42]} intensity={5.8} distance={5.2} decay={2} color="#24d8f6" />
          {/* Focused subtle top specular accent grazing foreground conveyor chrome rails */}
          <pointLight position={[0.05, 1.92, 0.92]} intensity={2.8} distance={3.8} decay={2} color="#ffe0b4" />
        </>
      )}

      {showVolumetrics && <VolumetricAtmosphere isExterior={isExterior} gateStatus={gateStatus} />}
    </>
  )
}
