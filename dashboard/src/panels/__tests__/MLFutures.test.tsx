/**
 * MLFutures component tests.
 *
 * Why TDD is partially applied (not strict RED/GREEN for score bar rendering):
 * The score bars are CSS-driven visual elements — jsdom supports them but
 * testing exact pixel widths adds no behavioral value and creates fragile tests.
 * Instead we verify:
 *   - The loading state renders while data is being fetched
 *   - The synthetic-data warning banner appears when is_trained=false
 *   - The Compound Risk Score value is displayed after a successful load
 *   - An error message is shown when the endpoint fails
 * Visual correctness of the score bars is verified in the browser.
 */

import { render, screen, waitFor } from '@testing-library/react'
import { vi, beforeEach } from 'vitest'
import MLFutures from '../MLFutures'
import { api } from '../../api/client'

vi.mock('../../api/client', () => ({
  api: { predictCountry: vi.fn() },
}))

const MOCK_PREDICTION = {
  iso3: 'AFG',
  country_name: 'Afghanistan',
  year: 2025,
  scarcity_score: 0.78,
  instability_probability: 0.91,
  migration_score: 0.85,
  compound_risk_score: 84.2,
  is_trained: false,
}

beforeEach(() => {
  vi.resetAllMocks()
})

describe('MLFutures', () => {
  it('shows a loading indicator while predictions are being fetched', () => {
    vi.mocked(api.predictCountry).mockReturnValue(new Promise(() => {}))
    render(<MLFutures iso3="AFG" />)
    expect(screen.getByText(/loading/i)).toBeInTheDocument()
  })

  it('shows the synthetic-data warning banner when is_trained is false', async () => {
    vi.mocked(api.predictCountry).mockResolvedValue(MOCK_PREDICTION)
    render(<MLFutures iso3="AFG" />)
    await waitFor(() =>
      expect(screen.getByRole('alert')).toBeInTheDocument()
    )
    expect(screen.getByRole('alert')).toHaveTextContent(/synthetic data/i)
  })

  it('displays the Compound Risk Score after a successful load', async () => {
    vi.mocked(api.predictCountry).mockResolvedValue(MOCK_PREDICTION)
    render(<MLFutures iso3="AFG" />)
    await waitFor(() =>
      expect(screen.getByLabelText(/compound risk score/i)).toBeInTheDocument()
    )
    expect(screen.getByLabelText(/compound risk score/i)).toHaveTextContent('84.2')
  })

  it('shows an error message when the prediction endpoint fails', async () => {
    vi.mocked(api.predictCountry).mockRejectedValue(new Error('404'))
    render(<MLFutures iso3="ZZZ" />)
    await waitFor(() =>
      expect(screen.getByText(/could not load predictions/i)).toBeInTheDocument()
    )
  })

  it('says which year of data the forecast is based on', async () => {
    // The forecast for "year" is made from the previous year's observed data
    // (sources publish 1-3 years late). Readers must see how old the data is.
    vi.mocked(api.predictCountry).mockResolvedValue({ ...MOCK_PREDICTION, year: 2023 })
    render(<MLFutures iso3="AFG" />)
    await waitFor(() =>
      expect(screen.getByLabelText(/compound risk score/i)).toHaveTextContent(
        /based on data through 2022/i
      )
    )
  })

  it('reads the instability probability against the typical country, not fixed thresholds', async () => {
    // In the training data about 8 in 100 country-years saw a sharp fragility jump or a
    // new conflict within 3 years. A 30% probability is high relative to that, and the
    // reader needs that baseline to judge any number.
    vi.mocked(api.predictCountry).mockResolvedValue({
      ...MOCK_PREDICTION,
      instability_probability: 0.3,
    })
    render(<MLFutures iso3="AFG" />)
    await waitFor(() => expect(screen.getByText(/30 in 100/)).toBeInTheDocument())
    expect(screen.getByText(/30 in 100/)).toHaveTextContent(/about 8 in 100/)
  })

  it('shows scarcity and displacement as relative scores, not percentages', async () => {
    // These two are positions on a scale running from the least to the most affected
    // country-years in the training data. Writing "78%" would read as a probability.
    vi.mocked(api.predictCountry).mockResolvedValue(MOCK_PREDICTION)
    render(<MLFutures iso3="AFG" />)
    await waitFor(() => expect(screen.getByText(/scarcity score 78 of 100/i)).toBeInTheDocument())
    expect(screen.getByText(/scarcity score 78 of 100/i)).not.toHaveTextContent('%')
    expect(screen.getByText(/displacement score 85 of 100/i)).not.toHaveTextContent('%')
  })

  it('explains each score with its top drivers in plain language', async () => {
    // "Why this score?" — each driver says which way it pushed risk, and shows the
    // country's value next to the typical country's, in real-world units.
    vi.mocked(api.predictCountry).mockResolvedValue({
      ...MOCK_PREDICTION,
      drivers: {
        instability: [
          { variable: 'grace_lwe_anomaly_cm', effect: 'raises', contribution: 0.3, value: -8.8, typical: -1.9 },
        ],
      },
    })
    render(<MLFutures iso3="AFG" />)
    await waitFor(() => expect(screen.getByRole('listitem')).toBeInTheDocument())
    expect(screen.getByRole('listitem')).toHaveTextContent(/groundwater/i)
    expect(screen.getByRole('listitem')).toHaveTextContent(
      /raises risk.*-8\.8 cm.*typical: -1\.9 cm/i
    )
  })

  it('says "no data" for a driver whose input was not reported', async () => {
    vi.mocked(api.predictCountry).mockResolvedValue({
      ...MOCK_PREDICTION,
      drivers: {
        migration: [
          { variable: 'basic_water_access_pct', effect: 'raises', contribution: 0.1, value: null, typical: 80.6 },
        ],
      },
    })
    render(<MLFutures iso3="AFG" />)
    await waitFor(() => expect(screen.getByRole('listitem')).toBeInTheDocument())
    expect(screen.getByRole('listitem')).toHaveTextContent(/30-minute round trip: no data/i)
  })

  it('describes refugees as a running total living abroad, not people leaving each year', async () => {
    // UNHCR counts everyone from this country who holds refugee status abroad, at the
    // end of the year. "Refugees who had left the country (latest year)" read as a
    // yearly flow, so 317 for Namibia looked like a drop in the bucket of emigration.
    vi.mocked(api.predictCountry).mockResolvedValue({
      ...MOCK_PREDICTION,
      drivers: {
        migration: [
          { variable: 'refugee_outflow', effect: 'lowers', contribution: -1.4, value: 317, typical: 752 },
        ],
      },
    })
    render(<MLFutures iso3="NAM" />)
    await waitFor(() => expect(screen.getByRole('listitem')).toBeInTheDocument())
    expect(screen.getByRole('listitem')).toHaveTextContent(/refugees from this country living abroad \(total\): 317 people/i)
  })

  it('states the displacement forecast in people, against the typical country', async () => {
    // The displacement score sits on a log scale, so "34 of 100" was a few hundred
    // people for Namibia, yet it read as "MODERATE: a noticeable refugee outflow".
    // The summary now says the number of people and compares it with the typical
    // country, the same way the instability card compares its probability.
    vi.mocked(api.predictCountry).mockResolvedValue({
      ...MOCK_PREDICTION,
      migration_score: 0.34,
      expected_refugees: 341,
      typical_refugees: 752,
    })
    render(<MLFutures iso3="NAM" />)
    await waitFor(() =>
      expect(
        screen.getByText(/BELOW TYPICAL — The model expects about 340 people from this country to be living abroad as refugees \(typical country: about 750\)/)
      ).toBeInTheDocument()
    )
  })
  it('says income is adjusted for local prices', async () => {
    // Income comes from the World Bank series adjusted for what money buys locally
    // ("purchasing power parity"). Saying so in plain words lets a reader compare
    // Namibia with Norway without converting anything in their head.
    vi.mocked(api.predictCountry).mockResolvedValue({
      ...MOCK_PREDICTION,
      drivers: {
        instability: [
          { variable: 'gdp_pc_ppp', effect: 'raises', contribution: 0.2, value: 9953, typical: 18883 },
        ],
      },
    })
    render(<MLFutures iso3="NAM" />)
    await waitFor(() => expect(screen.getByRole('listitem')).toBeInTheDocument())
    expect(screen.getByRole('listitem')).toHaveTextContent(/income per person, adjusted for local prices: \$9,953/i)
  })
  it('describes drinking water as a protected source within a 30-minute round trip', async () => {
    // The measure is the WHO/UNICEF "basic" service: water from a protected source
    // (piped, borehole, protected well...) that takes 30 minutes or less to collect.
    // "Safe drinking water" overstated it: basic water is not tested for contamination.
    vi.mocked(api.predictCountry).mockResolvedValue({
      ...MOCK_PREDICTION,
      drivers: {
        scarcity: [
          { variable: 'basic_water_access_pct', effect: 'raises', contribution: 0.1, value: 86, typical: 97 },
        ],
      },
    })
    render(<MLFutures iso3="NAM" />)
    await waitFor(() => expect(screen.getByRole('listitem')).toBeInTheDocument())
    expect(screen.getByRole('listitem')).toHaveTextContent(
      /share of people with drinking water from a protected source within a 30-minute round trip: 86%/i
    )
  })
})
