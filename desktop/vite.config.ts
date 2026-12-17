/// <reference types="vitest/config" />
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

// Tauri expects a fixed dev port and must not open a browser. 1430 is this app's own
// port (Jafari Terminal uses 5174, Jafari Charts 5180), so dev servers never collide.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  clearScreen: false,
  server: {
    port: 1430,
    strictPort: true,
    host: '127.0.0.1',
    watch: { ignored: ['**/src-tauri/**'] },
  },
  preview: {
    port: 1431,
    strictPort: true,
    host: '127.0.0.1',
  },
  envPrefix: ['VITE_'],
  // Web UI (TD-050): the daemon serves this same build at `/` (crates/nano-api/src/routes/
  // web.rs). Asset URLs must be absolute under `/assets/` — the daemon caches exactly that
  // prefix as immutable and answers other unknown paths without an extension with
  // index.html (client-side fallback; sections live in the `#/` hash anyway).
  base: '/',
  build: {
    assetsDir: 'assets',
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 800,
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
    restoreMocks: true,
  },
});
