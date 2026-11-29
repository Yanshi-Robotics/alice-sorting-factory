import fs from 'node:fs'
import path from 'node:path'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const rawPort = process.env.ALICE_FACTORY_PORT ?? '8178'
const candidatePort = Number(rawPort)
const backendPort = process.env.VITE_BACKEND_PORT ?? '8179'
const backendTarget = process.env.ALICE_FACTORY_BACKEND_URL ?? `http://127.0.0.1:${backendPort}`
const tempLocalDir = path.resolve(__dirname, '../temp/local')
const resolvedEnvDir = fs.existsSync(path.join(tempLocalDir, '.env.local')) ? '../temp/local' : '..'

export default defineConfig({
  envDir: resolvedEnvDir,
  cacheDir: '../temp/cache/vite',
  plugins: [react()],
  optimizeDeps: {
    exclude: ['wlipsync'],
    esbuildOptions: { target: 'esnext' },
  },
  build: {
    target: 'esnext',
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('vite/preload-helper') || id.includes('node_modules/react') || id.includes('node_modules/scheduler')) {
            return 'vendor-react'
          }
          if (id.includes('node_modules/three/')) return 'vendor-three'
          if (id.includes('node_modules/@pixiv/')) return 'vendor-vrm'
          if (id.includes('node_modules/@react-three/')) return 'vendor-r3f'
          return undefined
        },
      },
    },
  },
  server: {
    host: '127.0.0.1',
    port: Number.isFinite(candidatePort) && candidatePort > 0 ? candidatePort : 8178,
    strictPort: true,
    proxy: {
      '/api': { target: backendTarget, changeOrigin: true },
      '/ws': { target: backendTarget, ws: true, changeOrigin: true },
    },
  },
})
