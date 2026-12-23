import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import cesium from 'vite-plugin-cesium'

export default defineConfig({
  plugins: [react(), cesium()],
  server: {
    port: 5174,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/sim': {
        target: 'http://127.0.0.1:8092',
        rewrite: path => path.replace(/^\/sim/, ''),
      },
    },
  },
})
