import { describe, it, expect } from 'vitest'
import { iso3FromMapId } from '../numericToIso3'

describe('iso3FromMapId', () => {
  it('maps the zero-padded IDs the world map uses ("076" is Brazil)', () => {
    // world-atlas labels countries with 3-digit, zero-padded codes. Missing the
    // padding left every country with a code below 100 grey on the map.
    expect(iso3FromMapId('076')).toBe('BRA')
    expect(iso3FromMapId('004')).toBe('AFG')
  })
})
