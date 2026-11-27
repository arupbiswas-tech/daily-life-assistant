import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // `npm run dev` forwards /api calls to the backend (no CORS setup needed)
    proxy: {
      '/api': process.env.VITE_API_PROXY ?? 'http://localhost:8001',
    },
  },
})
