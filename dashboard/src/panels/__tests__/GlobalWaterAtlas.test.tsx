/**
 * GlobalWaterAtlas component tests.
 *
 * Why TDD is partially applied here (not strict RED/GREEN for rendering):
 * Deck.gl requires WebGL, which jsdom does not support. The DeckGL canvas
 * component is therefore mocked. This lets us TDD the component's
 * data-fetching lifecycle (loading/loaded states) and verify the table
 * is removed. Visual correctness of the globe is verified in the browser.
 */

import { render, screen, waitFor, act, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import DeckGL from '@deck.gl/react'
import { GeoJsonLayer } from '@deck.gl/layers'
import { vi, beforeEach } from 'vitest'
import GlobalWaterAtlas from '../GlobalWaterAtlas'
import { api } from '../../api/client'

// vi.mock calls are hoisted to the top of the file by Vitest — they run
// before any import, so mocks are in place when the component module loads.

vi.mock('@deck.gl/react', () => ({
  default: vi.fn(() => <canvas data-testid="deckgl-canvas" />),
}))
vi.mock('@deck.gl/layers', () => ({ GeoJsonLayer: vi.fn() }))
vi.mock('@deck.gl/core', () => ({ MapView: vi.fn() }))
vi.mock('world-atlas/countries-110m.json', () => ({
  default: { type: 'Topology', objects: { countries: { type: 'GeometryCollection', geometries: [] } }, arcs: [] },
}))
vi.mock('topojson-client', () => ({
  feature: () => ({ type: 'FeatureCollection', features: [] }),
}))
vi.mock('../../api/client', () => ({
  api: { globalRisk: vi.fn() },
}))

const MOCK_RISKS = [
  { iso3: 'AFG', country_name: 'Afghanistan', year: 2023, compound_risk_score: 72.4 },
  { iso3: 'FRA', country_name: 'France',      year: 2023, compound_risk_score: 18.1 },
]

beforeEach(() => {
  vi.resetAllMocks()
})

describe('GlobalWaterAtlas', () => {
  it('shows a loading indicator while risk data is being fetched', () => {
    // Promise that never resolves — keeps the component in the loading state.
    vi.mocked(api.globalRisk).mockReturnValue(new Promise(() => {}))
    render(<GlobalWaterAtlas onCountrySelect={vi.fn()} onNavigate={vi.fn()} />)
    expect(screen.getByText(/loading/i)).toBeInTheDocument()
  })

  it('renders the Deck.gl canvas after data has loaded', async () => {
    vi.mocked(api.globalRisk).mockResolvedValue(MOCK_RISKS)
    render(<GlobalWaterAtlas onCountrySelect={vi.fn()} onNavigate={vi.fn()} />)
    await waitFor(() =>
      expect(screen.getByTestId('deckgl-canvas')).toBeInTheDocument()
    )
  })

  it('offers every country as a table, highest score first, for readers who cannot use the map', async () => {
    // The map needs a mouse or touch and sight. The table gives keyboard and
    // screen-reader users (and anyone who prefers a list) the same scores. It stays
    // closed until asked for, so the map remains the first thing people see.
    vi.mocked(api.globalRisk).mockResolvedValue([...MOCK_RISKS].reverse())
    render(<GlobalWaterAtlas onCountrySelect={vi.fn()} onNavigate={vi.fn()} />)
    const toggle = await screen.findByRole('button', { name: /show all countries as a table/i })
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
    await userEvent.click(toggle)
    const rows = within(screen.getByRole('table')).getAllByRole('row').slice(1)
    expect(rows.map(r => r.textContent)).toEqual(['Afghanistan72.4Critical', 'France18.1Low'])
  })

  it('explains why a country without a forecast is grey, using its map name', async () => {
    // Greenland (304) has no AQUASTAT freshwater or Fragile States Index data, so
    // the models cannot score it. A reader who clicks it should learn why, not
    // see a bare "GRL" and a dash.
    vi.mocked(api.globalRisk).mockResolvedValue(MOCK_RISKS)
    render(<GlobalWaterAtlas onCountrySelect={() => {}} onNavigate={() => {}} />)
    await waitFor(() => expect(screen.getByTestId('deckgl-canvas')).toBeInTheDocument())
    const props = vi.mocked(GeoJsonLayer).mock.calls.at(-1)![0] as unknown as {
      onClick: (info: { object: unknown }) => void
    }
    act(() => props.onClick({ object: { id: '304', properties: { name: 'Greenland' } } }))
    expect(screen.getByRole('heading', { name: 'Greenland' })).toBeInTheDocument()
    expect(screen.getByText(/no forecast/i)).toBeInTheDocument()
  })
  it("opens a country's forecast from its name in the table", async () => {
    vi.mocked(api.globalRisk).mockResolvedValue(MOCK_RISKS)
    const onCountrySelect = vi.fn()
    const onNavigate = vi.fn()
    render(<GlobalWaterAtlas onCountrySelect={onCountrySelect} onNavigate={onNavigate} />)
    await userEvent.click(await screen.findByRole('button', { name: /show all countries as a table/i }))
    await userEvent.click(screen.getByRole('button', { name: 'France' }))
    expect(onCountrySelect).toHaveBeenCalledWith('FRA')
    expect(onNavigate).toHaveBeenCalledWith('futures')
  })
  it("names a country and its score when the pointer rests on it, without a click", async () => {
    // Hovering shows "Afghanistan: 72.4, Critical"; a place with no forecast says so.
    vi.mocked(api.globalRisk).mockResolvedValue(MOCK_RISKS)
    render(<GlobalWaterAtlas onCountrySelect={vi.fn()} onNavigate={vi.fn()} />)
    await screen.findByTestId('deckgl-canvas')
    const { getTooltip } = vi.mocked(DeckGL).mock.calls.at(-1)![0] as unknown as {
      getTooltip: (info: { object?: unknown }) => { text: string } | null
    }
    expect(getTooltip({ object: { id: '004', properties: { name: 'Afghanistan' } } })).toMatchObject({
      text: 'Afghanistan: 72.4, Critical',
    })
    expect(getTooltip({ object: { id: '304', properties: { name: 'Greenland' } } })).toMatchObject({
      text: 'Greenland: no forecast',
    })
    expect(getTooltip({})).toBeNull()
  })
})
