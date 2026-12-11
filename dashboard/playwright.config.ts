/**
 * Playwright smoke tests: the production build, served at the same sub-path as
 * GitHub Pages, opened in a real browser.
 *
 * Why: unit tests mock fetch, so they once stayed green while the live map was
 * blank (data paths started with "/" and 404'd under the sub-path). These tests
 * load the real static JSON through the real base path. See docs/TDD_CONTRACT.md §4.
 *
 * Run:  npm run e2e   (builds first; set PW_CHANNEL=msedge to use an installed
 * Edge instead of Playwright's own Chromium, e.g. on a machine without it).
 */
import { defineConfig } from '@playwright/test'

const BASE_PATH = '/global_freshwater_intelligence_project/'
const PORT = 4173

export default defineConfig({
  testDir: './e2e',
  timeout: 60_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  use: {
    baseURL: `http://localhost:${PORT}${BASE_PATH}`,
    channel: process.env.PW_CHANNEL || undefined,
    trace: 'retain-on-failure',
  },
  webServer: {
    command: `npm run build && npx vite preview --port ${PORT} --strictPort`,
    url: `http://localhost:${PORT}${BASE_PATH}`,
    env: { VITE_BASE_PATH: BASE_PATH },
    timeout: 180_000,
    reuseExistingServer: !process.env.CI,
  },
})
