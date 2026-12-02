import { defineConfig, devices } from '@playwright/test';

/**
 * E2E: the built UI (`vite preview`) in headless Chromium against
 * - the real `jafari-nano serve` (isolated data dir) when a binary is available, and
 * - a mock daemon for screens that need an attached Nano Router.
 * See e2e/global-setup.ts. No window is shown (headless).
 */
export default defineConfig({
  testDir: './e2e',
  outputDir: './test-results',
  globalSetup: './e2e/global-setup.ts',
  fullyParallel: false,
  workers: 1,
  timeout: 60_000,
  expect: { timeout: 10_000 },
  reporter: [['list']],
  use: {
    ...devices['Desktop Chrome'],
    baseURL: 'http://127.0.0.1:1431',
    viewport: { width: 1280, height: 800 },
    deviceScaleFactor: 1,
    locale: 'ru-RU',
    colorScheme: 'light',
    headless: true,
    trace: 'off',
  },
  projects: [{ name: 'chromium' }],
  webServer: {
    command: 'pnpm exec vite preview --host 127.0.0.1 --port 1431 --strictPort',
    url: 'http://127.0.0.1:1431',
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
