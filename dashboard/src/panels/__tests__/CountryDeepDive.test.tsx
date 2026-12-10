/**
 * CountryDeepDive component tests.
 *
 * Why TDD is partially applied (not strict RED/GREEN for chart rendering):
 * Recharts renders to SVG, which jsdom supports. However, the chart internals
 * (axes, lines, tooltips) are complex SVG structures that are fragile to
 * snapshot-test and add no behavioral value. Instead we verify:
 *   - The loading state renders correctly
 *   - The error state renders correctly
 *   - After successful load, chart section headings are present
 *   - The old HTML table is no longer rendered
 * Visual correctness of the charts is verified in the browser.
 */

import { render, screen, waitFor, within } from '@testing-library/react'
import { vi, beforeEach } from 'vitest'
import CountryDeepDive from '../CountryDeepDive'
import { api } from '../../api/client'

vi.mock('../../api/client', () => ({
  api: { countryDetail: vi.fn() },
}))

// Recharts renders SVG, which jsdom supports — no need to mock it.

const MOCK_DETAIL = {
  iso3: 'AFG',
  country_name: 'Afghanistan',
  timeseries: [
    { year: 2010, renewable_freshwater_percap: 1500, gdp_pc_ppp: 500, life_expectancy: 60.1, fsi_score: 110.2 },
    { year: 2015, renewable_freshwater_percap: 1480, gdp_pc_ppp: 550, life_expectancy: 61.5, fsi_score: 108.7 },
    { year: 2020, renewable_freshwater_percap: 1460, gdp_pc_ppp: 510, life_expectancy: 62.0, fsi_score: 111.1 },
  ],
}

beforeEach(() => {
  vi.resetAllMocks()
})

describe('CountryDeepDive', () => {
  it('shows a loading indicator while country data is being fetched', () => {
    vi.mocked(api.countryDetail).mockReturnValue(new Promise(() => {}))
    render(<CountryDeepDive iso3="AFG" />)
    expect(screen.getByText(/loading/i)).toBeInTheDocument()
  })

  it('shows an error message when the country is not found', async () => {
    vi.mocked(api.countryDetail).mockRejectedValue(new Error('404'))
    render(<CountryDeepDive iso3="XYZ" />)
    await waitFor(() =>
      expect(screen.getByText(/no data found/i)).toBeInTheDocument()
    )
  })

  it('explains gaps once, in the intro, without the old table dash note', async () => {
    vi.mocked(api.countryDetail).mockResolvedValue(MOCK_DETAIL)
    const { container } = render(<CountryDeepDive iso3="AFG" />)
    await waitFor(() => expect(screen.getByText(/missing years appear as gaps in the line/i)).toBeInTheDocument())
    expect(container).not.toHaveTextContent('"—"')
  })

  it('renders chart section headings after data loads', async () => {
    vi.mocked(api.countryDetail).mockResolvedValue(MOCK_DETAIL)
    render(<CountryDeepDive iso3="AFG" />)
    // Wait for loading to finish — the country name appears in the panel heading.
    await waitFor(() =>
      expect(screen.getByRole('heading', { name: /afghanistan/i })).toBeInTheDocument()
    )
    // Each chart has its own <h3> section heading — distinct from table <th> cells.
    expect(screen.getByRole('heading', { name: /freshwater per capita/i })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: /income per person/i })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: /life expectancy/i })).toBeInTheDocument()
  })

  it('does not render an HTML table after charts are live', async () => {
    vi.mocked(api.countryDetail).mockResolvedValue(MOCK_DETAIL)
    render(<CountryDeepDive iso3="AFG" />)
    // Wait for loading to finish first — the absence check only means something
    // once we know the data has arrived and been rendered.
    await waitFor(() =>
      expect(screen.getByRole('heading', { name: /afghanistan/i })).toBeInTheDocument()
    )
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
  })
  it('labels the income chart as income adjusted for local prices', async () => {
    // The series is World Bank GDP per person adjusted for what money buys locally,
    // in constant 2021 prices. The old caption said "2015 USD", which it no longer is.
    vi.mocked(api.countryDetail).mockResolvedValue(MOCK_DETAIL)
    render(<CountryDeepDive iso3="AFG" />)
    await waitFor(() =>
      expect(screen.getByRole('heading', { name: /income per person/i })).toBeInTheDocument()
    )
    expect(screen.getByText(/adjusted for local prices/i)).toBeInTheDocument()
  })
  it('lists the event behind a sharp jump under its chart, with a link to the source', async () => {
    // The marker on the line is drawn by Recharts, which needs a real browser; the list
    // under the chart carries the same words and the source link for every reader.
    vi.mocked(api.countryDetail).mockResolvedValue({
      ...MOCK_DETAIL,
      events: [
        {
          metric: 'life_expectancy',
          year: 2020,
          label: 'COVID-19',
          sentence: 'COVID-19 pandemic (2020-2021).',
          source: 'WHO',
          url: 'https://www.who.int/emergencies/diseases/novel-coronavirus-2019',
        },
      ],
    })
    render(<CountryDeepDive iso3="AFG" />)
    const sentence = await screen.findByText(/COVID-19 pandemic \(2020-2021\)/)
    const section = sentence.closest('section') as HTMLElement
    expect(within(section).getByRole('heading', { name: 'Life expectancy' })).toBeInTheDocument()
    expect(within(section).getByText('2020')).toBeInTheDocument()
    expect(within(section).getByRole('link', { name: /WHO/ })).toHaveAttribute(
      'href',
      'https://www.who.int/emergencies/diseases/novel-coronavirus-2019'
    )
  })
  it('leaves out events from years the charts do not show (before 1990)', async () => {
    vi.mocked(api.countryDetail).mockResolvedValue({
      ...MOCK_DETAIL,
      events: [
        {
          metric: 'life_expectancy',
          year: 1982,
          label: 'Conflict became a war',
          sentence: 'This fall came at the same time as an armed conflict in 1982.',
          source: 'UCDP',
          url: 'https://ucdp.uu.se/conflict/1',
        },
      ],
    })
    render(<CountryDeepDive iso3="AFG" />)
    await screen.findByRole('heading', { name: /afghanistan/i })
    expect(screen.queryByText(/armed conflict in 1982/)).not.toBeInTheDocument()
  })
  it('lists consecutive years with the same event on one line', async () => {
    // Rwanda's freshwater per person jumped in 1994 and again in 1995, both with the war
    // that began in 1994: one line, "1994–1995", not the same sentence twice.
    const war = {
      metric: 'renewable_freshwater_percap',
      label: 'Conflict became a war',
      sentence: 'Conflict became a war in 1994: fighting between the government and FPR.',
      source: 'UCDP',
      url: 'https://ucdp.uu.se/conflict/321',
    }
    vi.mocked(api.countryDetail).mockResolvedValue({
      ...MOCK_DETAIL,
      timeseries: [1993, 1994, 1995].map(year => ({ year, renewable_freshwater_percap: 1200 })),
      events: [{ ...war, year: 1994 }, { ...war, year: 1995 }],
    })
    render(<CountryDeepDive iso3="RWA" />)
    expect(await screen.findAllByText(/fighting between the government and FPR/)).toHaveLength(1)
    expect(screen.getByText('1994–1995')).toBeInTheDocument()
  })
})
