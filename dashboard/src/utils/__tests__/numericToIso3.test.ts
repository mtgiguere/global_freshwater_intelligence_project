import { describe, it, expect } from 'vitest'
import { iso3FromMapId } from '../numericToIso3'
import worldAtlas from 'world-atlas/countries-110m.json'

describe('iso3FromMapId', () => {
  it('maps the zero-padded IDs the world map uses ("076" is Brazil)', () => {
    // world-atlas labels countries with 3-digit, zero-padded codes. Missing the
    // padding left every country with a code below 100 grey on the map.
    expect(iso3FromMapId('076')).toBe('BRA')
    expect(iso3FromMapId('004')).toBe('AFG')
  })

  it('has a code for every country shape on the world map', () => {
    // A shape without a code is drawn grey as "no data" even when the country is
    // scored. Armenia and Puerto Rico were missing this way.
    const shapes = worldAtlas.objects.countries.geometries as { id?: string; properties: { name: string } }[]
    const missing = shapes
      .filter(g => g.id !== undefined && iso3FromMapId(g.id) === undefined)
      .map(g => g.properties.name)
    expect(missing).toEqual([])
  })
})
