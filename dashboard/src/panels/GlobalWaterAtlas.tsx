/**
 * Panel 1 — Global Water Atlas
 *
 * The landing panel of the GFIP dashboard — an interactive flat world map rendered
 * via Deck.gl's MapView (WebGL). Every country is filled with a colour derived from
 * its Compound Risk Score (CRS, 0–100):
 *   - Deep red  (≥70): critical water-related vulnerability
 *   - Orange    (50–70): high stress
 *   - Amber     (30–50): elevated but manageable stress
 *   - Green     (<30): healthy water and stability buffers
 *   - Grey:     no data available for this country
 *
 * Clicking a country updates `selectedIso3` in App.tsx (via onCountrySelect),
 * simultaneously updating the CountrySearch input and priming the Country Deep
 * Dive and ML Futures panels for that country.
 *
 * NOTE: We use MapView (flat Mercator projection) instead of GlobeView.
 * Deck.gl's _GlobeView is an experimental API in v9.x that produces rendering
 * artefacts: polygon "spiralling" on wrap-around countries, and a visible equator
 * arc line. MapView is fully stable and shows all countries at once — better for
 * scanning a data dashboard quickly.
 *
 * TDD note: Deck.gl renders via WebGL, which jsdom cannot simulate. The component's
 * data-fetching lifecycle is covered in __tests__/GlobalWaterAtlas.test.tsx. The
 * colour-mapping logic is fully TDD'd in src/utils/__tests__/.
 *
 * Geographic data: Natural Earth 110m countries via world-atlas (npm).
 * Country colours: driven by the /api/v1/global/risk endpoint.
 */

import { useEffect, useState, useMemo } from 'react'
import DeckGL from '@deck.gl/react'
import { GeoJsonLayer } from '@deck.gl/layers'
import { MapView } from '@deck.gl/core'
import { feature } from 'topojson-client'
import type { Topology, GeometryCollection } from 'topojson-specification'
import type { GeoJsonProperties } from 'geojson'
import worldAtlas from 'world-atlas/countries-110m.json'
import { api } from '../api/client'
import type { CountryRisk } from '../api/client'
import { riskColor, buildRiskIndex, RISK_BANDS, NO_DATA_HEX } from '../utils/riskColors'
import { iso3FromMapId } from '../utils/numericToIso3'

// Convert the TopoJSON topology to a GeoJSON FeatureCollection once at module
// load — this is a pure transform of a static file, so it never needs to run again.
const WORLD_GEOJSON = feature(
  worldAtlas as unknown as Topology,
  (worldAtlas as unknown as Topology<{ countries: GeometryCollection<GeoJsonProperties> }>)
    .objects.countries,
)

// Zoom level 1.2 shows the full world with a small margin on all sides.
// latitude: 15 centres on the populated landmasses rather than the mid-ocean equator.
const INITIAL_VIEW_STATE = { longitude: 10, latitude: 15, zoom: 1.2 }


/** Shape of the info panel shown after a country is clicked. */
interface SelectedCountry {
  iso3: string
  name: string
  score: number | undefined
}

/** CRS tier label for the info bar. */
function tierLabel(score: number | undefined): string {
  if (score === undefined) return 'No data'
  return [...RISK_BANDS].reverse().find(b => score >= b.min)?.label ?? 'Low'
}

/**
 * GlobalWaterAtlas component — interactive flat world map panel.
 *
 * @param props.onCountrySelect - Called when a country is clicked. Updates the
 *   shared `selectedIso3` state in App.tsx so other panels stay in sync.
 * @param props.onNavigate - Called when the user clicks a navigation button in
 *   the info bar. Receives the panel id ("country" or "futures") and switches
 *   the active tab in App.tsx.
 */
export default function GlobalWaterAtlas({
  onCountrySelect,
  onNavigate,
}: {
  onCountrySelect: (iso3: string) => void
  onNavigate: (panel: 'country' | 'futures') => void
}) {
  const [risks, setRisks] = useState<CountryRisk[]>([])
  const [loading, setLoading] = useState(true)
  const [selected, setSelected] = useState<SelectedCountry | null>(null)
  // The table view: every country's score as a list, for keyboard and screen-reader
  // users and anyone who prefers reading to a map. Closed until asked for.
  const [showTable, setShowTable] = useState(false)

  useEffect(() => {
    api.globalRisk()
      .then(setRisks)
      .finally(() => setLoading(false))
  }, [])

  // Build two lookup maps once when risk data arrives:
  // riskIndex: iso3 → CRS score  (used by getFillColor on every render frame)
  // nameIndex: iso3 → full country name  (used in the click info bar)
  const riskIndex = useMemo(() => buildRiskIndex(risks), [risks])
  const nameIndex = useMemo(() => {
    const m = new Map<string, string>()
    for (const r of risks) m.set(r.iso3, r.country_name)
    return m
  }, [risks])

  // Unscored places (e.g. Greenland) are not in the risk list; fall back to the map's
  // own name so the card and the hover text never show a bare code.
  const placeName = (object: { id?: string | number; properties?: GeoJsonProperties }) => {
    const iso3 = iso3FromMapId(object.id)
    return (iso3 && nameIndex.get(iso3)) || object.properties?.name || iso3 || ''
  }

  // Hover text: name, score and band, so readers can scan the map without clicking.
  const tooltip = ({ object }: { object?: { id?: string | number; properties?: GeoJsonProperties } }) => {
    if (!object) return null
    const iso3 = iso3FromMapId(object.id)
    const score = iso3 ? riskIndex.get(iso3) : undefined
    const text = score === undefined
      ? `${placeName(object)}: no forecast`
      : `${placeName(object)}: ${score.toFixed(1)}, ${tierLabel(score)}`
    return {
      text,
      style: {
        background: 'var(--surface)', color: 'var(--ink)', font: '600 14px var(--sans)',
        padding: '6px 10px', borderRadius: '6px', boxShadow: 'var(--shadow)',
      },
    }
  }

  const layer = new GeoJsonLayer({
    id: 'countries',
    data: WORLD_GEOJSON,
    filled: true,
    stroked: true,
    lineWidthMinPixels: 0.5,
    // wrapLongitude splits polygons that cross the ±180° antimeridian before
    // rendering. Without this, Russia, Fiji, and Kiribati produce giant triangles
    // or horizontal streaks across the map width.
    wrapLongitude: true,
    // autoHighlight brightens whichever country the cursor is over, giving
    // immediate visual feedback that the map is interactive.
    autoHighlight: true,
    highlightColor: [255, 255, 255, 80],
    // getFillColor: called once per country feature per render frame.
    // The world-atlas shapefile uses ISO 3166-1 numeric IDs; numericToIso3
    // bridges to the alpha-3 codes used throughout the GFIP data stack.
    getFillColor: (f) => {
      const iso3 = iso3FromMapId(f.id)
      return riskColor(iso3 ? riskIndex.get(iso3) : undefined)
    },
    getLineColor: [255, 255, 255, 160],
    pickable: true,
    // onClick: set the selected country info bar AND notify App.tsx so that
    // CountryDeepDive and MLFutures are primed for this country.
    onClick: ({ object }) => {
      if (!object) { setSelected(null); return }
      const iso3 = iso3FromMapId(object.id)
      if (!iso3) return
      const score = riskIndex.get(iso3)
      setSelected({ iso3, name: placeName(object), score })
      onCountrySelect(iso3)
    },
    updateTriggers: { getFillColor: [riskIndex] },
  })

  if (loading) return <div className="container page"><p>Loading global risk data…</p></div>

  return (
    <div>
      <section className="hero">
        <div className="container">
          <p className="eyebrow">An open look at freshwater and human welfare</p>
          <h1>Where water runs short, what happens to people?</h1>
          <p className="lede">
            GFIP combines nine open global datasets to study how freshwater relates to
            stability, health and displacement, and gives each country with enough data a
            risk forecast that shows its working.
          </p>
          <div className="stats">
            <div>
              <div className="stat-value">{risks.length}</div>
              <div className="stat-label">countries with a risk forecast</div>
            </div>
            <div>
              <div className="stat-value">9</div>
              <div className="stat-label">open global datasets, 1946 to today</div>
            </div>
            <div>
              <div className="stat-value">7</div>
              <div className="stat-label">questions tested about water and people</div>
            </div>
            <div>
              <div className="stat-value">2010</div>
              <div className="stat-label">forecasts checked against real events since</div>
            </div>
          </div>
        </div>
      </section>

      <div className="container" style={{ paddingBottom: 56 }}>
        <div className="card map-card">
          {/* Map container — explicit height required by Deck.gl */}
          <div className="map-frame">
            <DeckGL
              views={new MapView({ id: 'map', repeat: true })}
              initialViewState={INITIAL_VIEW_STATE}
              controller={true}
              layers={[layer]}
              getTooltip={tooltip}
              style={{ position: 'absolute', inset: '0' }}
            />

            {/* Country card — appears after a country is clicked, floating over the
                map, with links straight to that country's history and forecast. */}
            {selected && (
              <div className="card" style={{
                position: 'absolute', top: 16, left: 16, padding: '16px 18px',
                minWidth: 260, maxWidth: 320,
              }}>
                <button
                  onClick={() => setSelected(null)}
                  aria-label="Dismiss country info"
                  style={{ position: 'absolute', top: 8, right: 10, background: 'none', border: 'none', color: 'var(--muted)', cursor: 'pointer', fontSize: 16 }}
                >
                  ✕
                </button>
                <div className="eyebrow" style={{ marginBottom: 2 }}>{selected.iso3}</div>
                <h3 style={{ marginBottom: 10 }}>{selected.name}</h3>
                {selected.score === undefined ? (
                  <p className="caption" style={{ margin: 0, fontSize: 14 }}>
                    <strong style={{ color: 'var(--ink)' }}>No forecast.</strong> The datasets
                    the models need (freshwater from FAO AQUASTAT, the Fragile States Index,
                    armed-conflict records) do not report this place separately, so it is left
                    grey rather than guessed. Territories such as Greenland are often reported
                    with, or without, the country they belong to.
                  </p>
                ) : (
                  <>
                    <div style={{ display: 'flex', alignItems: 'baseline', gap: 10, marginBottom: 4 }}>
                      <span style={{ font: '600 36px/1 var(--serif)', color: 'var(--ink)' }}>
                        {selected.score.toFixed(1)}
                      </span>
                      <span style={{ fontSize: 14, color: 'var(--text)', fontWeight: 600 }}>
                        {tierLabel(selected.score)}
                      </span>
                    </div>
                    <div className="caption" style={{ marginBottom: 14 }}>Compound Risk Score, 0–100</div>
                    <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                      <button className="btn btn-primary" onClick={() => onNavigate('futures')}>
                        Forecast →
                      </button>
                      <button className="btn btn-ghost" onClick={() => onNavigate('country')}>
                        Country history
                      </button>
                    </div>
                  </>
                )}
              </div>
            )}
          </div>

          <div className="map-bar">
            <div className="legend" aria-label="Map legend">
              <span className="legend-title">Compound Risk Score</span>
              {RISK_BANDS.map(b => (
                <span key={b.label} className="legend-item">
                  <span className="swatch" style={{ background: b.hex }} />
                  {b.label} <span style={{ color: 'var(--muted)' }}>({b.range})</span>
                </span>
              ))}
              <span className="legend-item">
                <span className="swatch" style={{ background: NO_DATA_HEX }} />
                No data
              </span>
            </div>
            <span className="caption" style={{ marginLeft: 'auto' }}>
              Point at a country for its score · click to open it · scroll to zoom · drag to pan
            </span>
          </div>
        </div>

        <p className="caption" style={{ marginTop: 14, maxWidth: 820 }}>
          The Compound Risk Score combines three parts: forecasts of water scarcity (30%) and
          political instability (35%), and UNHCR's latest count of refugees abroad (35%). The
          bands are for comparing
          countries; they are not validated alarm thresholds. Open a country's forecast to
          see what drives its score.
        </p>

        <button
          className="btn btn-ghost"
          aria-expanded={showTable}
          onClick={() => setShowTable(open => !open)}
        >
          {showTable ? 'Hide the table' : 'Show all countries as a table'}
        </button>
        {showTable && (
          <table className="risk-table">
            <caption className="caption">
              Compound Risk Score for every country with a forecast, highest first.
            </caption>
            <thead>
              <tr><th scope="col">Country</th><th scope="col">Score</th><th scope="col">Band</th></tr>
            </thead>
            <tbody>
              {[...risks]
                .sort((a, b) => b.compound_risk_score - a.compound_risk_score)
                .map(r => (
                  <tr key={r.iso3}>
                    <td>
                      <button
                        className="link-button"
                        onClick={() => { onCountrySelect(r.iso3); onNavigate('futures') }}
                      >
                        {r.country_name}
                      </button>
                    </td>
                    <td>{r.compound_risk_score.toFixed(1)}</td>
                    <td>
                      <span className="swatch" style={{ marginRight: 8, verticalAlign: '-2px', background: RISK_BANDS.find(b => b.label === tierLabel(r.compound_risk_score))?.hex }} />
                      {tierLabel(r.compound_risk_score)}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}
