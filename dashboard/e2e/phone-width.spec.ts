/**
 * Smoke test 3: every page fits a phone screen, with no sideways scrolling.
 *
 * Unit tests cannot see layout. A chart grid with a 440px minimum column once
 * made the country page wider than a 390px phone; this test would have caught it.
 */
import { expect, test } from '@playwright/test'

test.use({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true })

const PAGES: [string, string][] = [
  ['map', '.map-frame canvas'],
  ['findings/EGY', 'figure'],
  ['country/EGY', '.recharts-line-curve'],
  ['forecast/EGY', '.card'],
]

for (const [route, ready] of PAGES) {
  test(`#${route} fits a 390px phone screen`, async ({ page }) => {
    // A fresh page per route: changing only the #hash does not reload the app.
    await page.goto(`#${route}`)
    await expect(page.locator(ready).first()).toBeVisible()
    const [content, screen] = await page.evaluate(() => [
      document.documentElement.scrollWidth,
      document.documentElement.clientWidth,
    ])
    expect(content).toBeLessThanOrEqual(screen)
  })
}
