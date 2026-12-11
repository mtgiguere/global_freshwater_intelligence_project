/**
 * Smoke test 2: the findings page shows every result with its chart, and the
 * country search opens a country's history charts.
 * Golden paths 3, 5 and 6 in docs/TDD_CONTRACT.md §4.
 */
import { expect, test } from '@playwright/test'

test('the findings show H1-H7 with charts, and search opens a country history', async ({ page }) => {
  await page.goto('#findings')
  for (const id of ['H1', 'H2', 'H3', 'H4', 'H4b', 'H5', 'H6', 'H7']) {
    await expect(page.getByText(id, { exact: true })).toBeVisible()
  }
  // Every finding carries its chart: the static file must include the chart data.
  await expect(page.locator('figure')).toHaveCount(8)
  await expect(page.locator('figure').first().locator('.recharts-scatter-symbol path').first()).toBeVisible()

  await page.getByRole('searchbox').fill('Keny')
  await page.getByRole('option', { name: /kenya/i }).click()
  await expect(page.getByRole('heading', { name: 'Kenya', level: 2 })).toBeVisible()
  // Four history charts, each with a drawn line.
  await expect(page.locator('.recharts-line-curve')).toHaveCount(4)
})
