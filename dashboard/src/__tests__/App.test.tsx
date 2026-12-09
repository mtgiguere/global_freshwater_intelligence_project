import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import App from '../App'

// Panels are replaced with stubs that show which panel and country were opened;
// their own behaviour is tested in their own files.
vi.mock('../panels/GlobalWaterAtlas', () => ({ default: () => <div>panel:atlas</div> }))
vi.mock('../panels/OutcomesExplorer', () => ({
  default: ({ iso3 }: { iso3: string }) => <div>panel:outcomes:{iso3}</div>,
}))
vi.mock('../panels/CountryDeepDive', () => ({
  default: ({ iso3 }: { iso3: string }) => <div>panel:country:{iso3}</div>,
}))
vi.mock('../panels/MLFutures', () => ({
  default: ({ iso3 }: { iso3: string }) => <div>panel:futures:{iso3}</div>,
}))
vi.mock('../api/client', () => ({ api: { globalRisk: vi.fn().mockResolvedValue([]) } }))

describe('App links', () => {
  beforeEach(() => {
    window.location.hash = ''
  })

  it('opens the panel and country named in the link (#forecast/EGY)', () => {
    window.location.hash = '#forecast/EGY'
    render(<App />)
    expect(screen.getByText('panel:futures:EGY')).toBeInTheDocument()
  })

  it('updates the link as the reader moves around, so any view can be shared', () => {
    window.location.hash = '#country/MEX'
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: /forecast/i }))
    expect(window.location.hash).toBe('#forecast/MEX')
  })
})
