/**
 * Smoke test 1: the risk map loads real data and leads to a country's forecast.
 * Golden paths 1, 2 and 4 in docs/TDD_CONTRACT.md §4.
 */
import { expect, test } from '@playwright/test'

test('the map loads every country and opens a forecast with all three scores', async ({ page }) => {
  await page.goto('#map')
  await expect(page.locator('.map-frame canvas').first()).toBeVisible()

  // The table is built from the same static file as the map colours, so a full
  // table proves the data loaded through the deployed base path.
  await page.getByRole('button', { name: /show all countries as a table/i }).click()
  const table = page.getByRole('table')
  await expect(table.getByRole('row')).toHaveCount(184) // header + 183 countries

  await table.getByRole('button', { name: 'Egypt', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Egypt', level: 2 })).toBeVisible()
  for (const card of [/water scarcity forecast/i, /political instability forecast/i, /refugees living abroad/i]) {
    await expect(page.getByRole('heading', { name: card })).toBeVisible()
  }
  await expect(page.getByText(/high on the risk map|elevated on the risk map|critical on the risk map|low on the risk map/i)).toBeVisible()
})
