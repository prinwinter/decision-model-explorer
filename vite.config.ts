import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// `base: './'` keeps every URL relative, so the build works on any GitHub Pages
// path (https://<user>.github.io/<repo>/) without configuration.
export default defineConfig({
  base: './',
  plugins: [react()],
  worker: { format: 'es' },
  // ORT ships its own .wasm next to its bundles; let Vite emit them as assets untouched.
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  build: { target: 'es2022', chunkSizeWarningLimit: 2000 },
});
