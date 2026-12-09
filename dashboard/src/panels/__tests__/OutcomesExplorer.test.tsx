import { describe, it, expect, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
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
