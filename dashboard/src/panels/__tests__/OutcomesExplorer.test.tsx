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
        id: 'H6', label: 'Safe water access → Inequality (Gini)',
        exposure: 'safe_water_access_pct', outcome: 'gini',
        beta: -0.1, p_value: 0.113, n_obs: 1520, confirmed: false,
      },
    ])
    vi.mocked(api.countryDetail).mockRejectedValue(new Error('offline'))
    render(<OutcomesExplorer iso3="EGY" />)
    await waitFor(() => expect(screen.getByText('Not significant')).toBeInTheDocument())
    expect(screen.queryByText('Confirmed')).not.toBeInTheDocument()
  })
})
