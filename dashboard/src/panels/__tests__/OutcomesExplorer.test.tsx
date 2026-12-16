import { describe, it, expect, vi } from 'vitest'
import { render, screen, waitFor, within } from '@testing-library/react'
import OutcomesExplorer from '../OutcomesExplorer'
import { api } from '../../api/client'

vi.mock('../../api/client', () => ({
  api: { hypotheses: vi.fn(), countryDetail: vi.fn() },
}))

describe('OutcomesExplorer', () => {
  it('badges a result that misses the 5% threshold as "Not significant", never confirmed', async () => {
    vi.mocked(api.hypotheses).mockResolvedValue([
      {
        id: 'H6', label: 'Drinking water access → Inequality (Gini)',
        exposure: 'basic_water_access_pct', outcome: 'gini',
        beta: -0.053, p_value: 0.438, n_obs: 1797, confirmed: false,
      },
    ])
    vi.mocked(api.countryDetail).mockRejectedValue(new Error('offline'))
    render(<OutcomesExplorer iso3="EGY" />)
    await waitFor(() => expect(screen.getByText('Not significant')).toBeInTheDocument())
    expect(screen.queryByText('Confirmed')).not.toBeInTheDocument()
  })

  it('badges a significant result that contradicts the hypothesis as "Opposite of expected"', async () => {
    // H7: p is below 0.05, but the sign points away from the hypothesis. Neither
    // "Statistically significant" (reads as support) nor "Not significant" is true.
    vi.mocked(api.hypotheses).mockResolvedValue([
      {
        id: 'H7', label: 'Groundwater loss → Later income',
        exposure: 'grace_trend_cm_yr', outcome: 'log_gdp_pc_ppp',
        beta: -0.03, p_value: 0.037, n_obs: 156, confirmed: false,
      },
    ])
    vi.mocked(api.countryDetail).mockRejectedValue(new Error('offline'))
    render(<OutcomesExplorer iso3="EGY" />)
    await waitFor(() => expect(screen.getByText('Opposite of expected')).toBeInTheDocument())
    expect(screen.queryByText('Not significant')).not.toBeInTheDocument()
  })

  it('counts countries, not country-years, for H7 and says its result points the other way', async () => {
    vi.mocked(api.hypotheses).mockResolvedValue([
      {
        id: 'H7', label: 'Groundwater loss → Later income',
        exposure: 'grace_trend_cm_yr', outcome: 'log_gdp_pc_ppp',
        beta: -0.03, p_value: 0.037, n_obs: 156, confirmed: false,
      },
    ])
    vi.mocked(api.countryDetail).mockRejectedValue(new Error('offline'))
    const { container } = render(<OutcomesExplorer iso3="EGY" />)
    await waitFor(() =>
      expect(screen.getByText(/opposite direction to the hypothesis \(p = 0\.037, n = 156 countries\)/i)).toBeInTheDocument()
    )
    expect(container).not.toHaveTextContent('156 country-years')
  })

  it('describes the statistics in plain words: no raw variable names, no "not yet"', async () => {
    // "not yet significant" implies more data would get there, which we cannot know.
    vi.mocked(api.hypotheses).mockResolvedValue([
      {
        id: 'H3', label: 'Less water per person (population growth) → Conflict probability',
        exposure: 'log_freshwater_percap', outcome: 'ucdp_conflict_binary',
        beta: -0.049, p_value: 0.082, n_obs: 10438, confirmed: false,
      },
    ])
    vi.mocked(api.countryDetail).mockRejectedValue(new Error('offline'))
    const { container } = render(<OutcomesExplorer iso3="EGY" />)
    await waitFor(() => expect(screen.getByText('Not significant')).toBeInTheDocument())
    expect(container).not.toHaveTextContent('log_freshwater_percap')
    expect(container).not.toHaveTextContent('ucdp_conflict_binary')
    expect(container).not.toHaveTextContent(/not yet/i)
  })
})

// A finding's chart, shaped as the API sends it: 20 dots of country-years, plus a line.
const H4_WITH_CHART = {
  id: 'H4', label: 'Drinking water access → Life expectancy',
  exposure: 'basic_water_access_pct', outcome: 'life_expectancy',
  beta: 0.184, p_value: 4.7e-10, n_obs: 4770, confirmed: true,
  chart: {
    points: Array.from({ length: 20 }, (_, i) => ({ x: i - 10, y: 0.18 * (i - 10), n: 238 + (i % 2) })),
    line: [{ x: -10, y: -1.8 }, { x: 9, y: 1.62 }],
  },
}

describe('OutcomesExplorer charts', () => {
  it('says what each dot is and what the chart compares', async () => {
    vi.mocked(api.hypotheses).mockResolvedValue([H4_WITH_CHART])
    vi.mocked(api.countryDetail).mockRejectedValue(new Error('offline'))
    render(<OutcomesExplorer iso3="EGY" />)
    await waitFor(() => expect(screen.getByText(/each dot groups about 239 country-years/i)).toBeInTheDocument())
    expect(screen.getByText(/life expectancy, years above or below usual/i)).toBeInTheDocument()
    expect(screen.getByText(/drinking water access, percentage points above or below usual/i)).toBeInTheDocument()
  })

  it('lists every dot as numbers, naming the countries on the groundwater chart', async () => {
    vi.mocked(api.hypotheses).mockResolvedValue([{
      id: 'H7', label: 'Groundwater loss → Later income',
      exposure: 'grace_trend_cm_yr', outcome: 'log_gdp_pc_ppp',
      beta: -0.03, p_value: 0.037, n_obs: 156, confirmed: false,
      chart: {
        points: [{ x: -1.25, y: 4.2, name: 'Egypt' }, { x: 0.5, y: -2.04, name: 'France' }],
        line: [{ x: -1.25, y: 2.6 }, { x: 0.5, y: -2.6 }],
      },
    }])
    vi.mocked(api.countryDetail).mockRejectedValue(new Error('offline'))
    render(<OutcomesExplorer iso3="EGY" />)
    await waitFor(() => expect(screen.getByText(/each dot is a country/i)).toBeInTheDocument())
    const table = screen.getByRole('table', { name: /the dots as numbers/i })
    const egypt = within(table).getByRole('row', { name: /egypt/i })
    expect(egypt).toHaveTextContent('−1.3 cm a year')
    expect(egypt).toHaveTextContent('+4.2%')
  })
})
