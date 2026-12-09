/**
 * Panel 3 — Country Deep Dive
 *
 * Time-series panel showing historical trends for a selected country across four
 * dimensions: renewable freshwater per capita, income per person (GDP per capita, adjusted for local prices), life
 * expectancy, and FSI fragility score. Each metric gets its own line chart so a
 * reader can focus on one relationship at a time without being overwhelmed by a
 * multi-axis overlay.
 *
 * Uses Recharts LineChart with `connectNulls={false}` to display honest data gaps
 * rather than interpolated lines. A gap in the chart where data does not exist is
 * important information for a policymaker — it communicates measurement uncertainty,
 * not just missing pixels.
 *
 * What this panel tells a policymaker or researcher:
 *   - How freshwater availability has changed over time for this specific country
 *     (not global averages — what happened HERE).
 *   - Whether economic performance tracks the water trend (hypothesis H1:
 *     water scarcity → reduced GDP growth).
 *   - Whether life expectancy improved alongside water access growth (H4:
 *     water scarcity → higher under-5 mortality / lower life expectancy).
 *   - Whether state fragility rose during water-scarce periods (H2:
 *     water scarcity → higher FSI score / state fragility).
 *
 * Data sources shown (as labelled in the panel):
 *   - FAO AQUASTAT (freshwater)
 *   - World Bank (economy)
 *   - WHO (health)
 *   - Fund for Peace / FSI (fragility)
 *
 * TDD note: Recharts renders SVG, which jsdom supports. Component tests
 * in __tests__/CountryDeepDive.test.tsx verify loading state, error state,
 * chart heading presence, and absence of the old HTML table.
 * The prepareChartData transformation is fully TDD'd in src/utils/__tests__/.
 */

import { useEffect, useState } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceDot,
} from 'recharts'
import { api } from '../api/client'
import type { CountryDetail, EventLabel } from '../api/client'
import { prepareChartData } from '../utils/prepareChartData'
import type { ChartRow } from '../utils/prepareChartData'

// Chart definitions — each entry produces one panel with its own axis scale.
// Keeping these as data avoids four nearly-identical JSX blocks.
const CHARTS: {
  key: keyof Omit<ChartRow, 'year'>
  heading: string
  unit: string
  color: string
}[] = [
  {
    key: 'renewable_freshwater_percap',
    heading: 'Freshwater per capita',
    unit: 'm³/person/yr',
    color: '#1565c0',
  },
  {
    key: 'gdp_pc_ppp',
    heading: 'Income per person',
    unit: 'US dollars a year, adjusted for local prices (2021 prices)',
    color: '#2e7d32',
  },
  {
    key: 'life_expectancy',
    heading: 'Life expectancy',
    unit: 'years',
    color: '#6a1b9a',
  },
  {
    key: 'fsi_score',
    heading: 'State fragility (FSI)',
    unit: '0-120, higher = more fragile',
    color: '#c62828',
  },
]

/**
 * Merge consecutive years that name the same event into one line ("1994–1995"), so the
 * list under a chart never repeats a sentence. Events arrive sorted by year.
 */
function groupEvents(events: EventLabel[]): { first: number; last: number; event: EventLabel }[] {
  const lines: { first: number; last: number; event: EventLabel }[] = []
  for (const event of events) {
    const previous = lines[lines.length - 1]
    if (previous && previous.event.sentence === event.sentence && previous.last === event.year - 1) {
      previous.last = event.year
    } else {
      lines.push({ first: event.year, last: event.year, event })
    }
  }
  return lines
}

/**
 * CountryDeepDive component — historical trend charts for one country.
 *
 * @param props.iso3 - ISO 3166-1 alpha-3 country code for the country to display,
 *   e.g. "KEN" for Kenya. Changing this prop triggers a fresh API fetch and re-renders
 *   all four charts. In App.tsx the component is keyed on `country` so that React
 *   unmounts and remounts it (resetting loading state) on each new selection.
 */
export default function CountryDeepDive({ iso3 }: { iso3: string }) {
  const [detail, setDetail] = useState<CountryDetail | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    // `active` flag prevents a stale async response from updating state after the
    // component has unmounted or the iso3 prop has changed. Without this guard,
    // rapidly switching countries could cause a response from a previous country to
    // overwrite the data for the current one — a classic React async state race.
    let active = true
    api.countryDetail(iso3)
      .then(data  => { if (active) { setDetail(data);  setLoading(false) } })
      .catch(()   => { if (active) { setError(`No data found for country code "${iso3}"`); setLoading(false) } })
    return () => { active = false }
  }, [iso3])

  if (loading) return <p>Loading data for {iso3}…</p>
  if (error)   return <p style={{ color: '#c62828' }}>{error}</p>
  if (!detail) return null

  const chartData = prepareChartData(detail.timeseries)

  return (
    <div>
      <p className="eyebrow">Country history</p>
      <h2 style={{ fontSize: 40, marginBottom: 12 }}>
        {detail.country_name}{' '}
        <span style={{ color: 'var(--muted)', fontSize: 18, fontWeight: 400, fontFamily: 'var(--sans)' }}>{detail.iso3}</span>
      </h2>
      <p className="lede">
        Annual observations from 1990. Sources: FAO AQUASTAT (water), World Bank (economy),
        WHO (health), Fund for Peace (fragility). Missing years appear as gaps in the line.
        A ringed year is a sharp jump at the same time as a recorded event, named under the
        chart; matching dates does not prove the event caused it. A conflict means 25 or more
        battle deaths in a year, a war 1,000 or more (UCDP).
      </p>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(440px, 1fr))', gap: 20, marginTop: 24 }}>
        {CHARTS.map(({ key, heading, unit }) => {
          // Events for this line, within the charted years (the chart starts at 1990).
          const marks = (detail.events ?? [])
            .filter(e => e.metric === key)
            .map(e => ({ event: e, row: chartData.find(r => r.year === e.year) }))
            .filter(m => m.row?.[key] != null)
          const lines = groupEvents(marks.map(m => m.event))
          return (
          <section key={key} className="card" style={{ padding: '18px 18px 8px' }}>
            <h3 style={{ margin: '0 0 2px', fontSize: 18 }}>{heading}</h3>
            <p className="caption" style={{ margin: '0 0 10px' }}>{unit}</p>
            <ResponsiveContainer width="100%" height={210}>
              <LineChart data={chartData} margin={{ top: 4, right: 12, bottom: 4, left: 0 }}>
                {/* Recessive grid and axes: the line is the only thing that should stand out. */}
                <CartesianGrid vertical={false} stroke="#edf1f4" />
                <XAxis dataKey="year" tick={{ fontSize: 11, fill: '#66727e' }} tickLine={false} axisLine={{ stroke: '#dfe5eb' }} minTickGap={24} />
                <YAxis tick={{ fontSize: 11, fill: '#66727e' }} tickLine={false} axisLine={false} width={52} />
                <Tooltip
                  formatter={(value) =>
                    value == null ? 'No data' : Number(value).toLocaleString()
                  }
                />
                <Line
                  type="monotone"
                  dataKey={key}
                  stroke="#1f6fb2"
                  strokeWidth={2}
                  dot={false}
                  // connectNulls={false} is intentional — do NOT change this to true.
                  //
                  // When this is false, Recharts draws a visible break in the line
                  // wherever the data value is null. This is scientifically honest:
                  // for policymakers and researchers reading these charts, a gap is
                  // important information. It means "we don't have a measurement for
                  // this country in this year" — which could reflect a real data
                  // collection failure, a conflict that disrupted reporting, or a
                  // country that didn't exist yet (e.g. South Sudan before 2011).
                  //
                  // Connecting across gaps (connectNulls=true) would imply a smooth
                  // trend across years where we simply have no data — misleading to
                  // any reader who doesn't know to look for the missing point markers.
                  connectNulls={false}
                />
                {/* A ring on the line at each named jump. Hovering it shows the sentence
                    (an SVG title); the list under the chart has the same words and the
                    source link, for keyboards, screen readers and touch screens. */}
                {marks.map(({ event, row }) => (
                  <ReferenceDot
                    key={event.year}
                    x={event.year}
                    y={row?.[key] as number}
                    shape={(props: { cx?: number; cy?: number }) => (
                      <circle
                        cx={props.cx}
                        cy={props.cy}
                        r={6}
                        style={{ fill: 'var(--surface)', stroke: 'var(--ink)', strokeWidth: 2, cursor: 'help' }}
                      >
                        <title>{`${event.year}: ${event.sentence}`}</title>
                      </circle>
                    )}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
            {lines.length > 0 && (
              <ul className="caption" style={{ listStyle: 'none', padding: 0, margin: '6px 0 10px', lineHeight: 1.6 }}>
                {lines.map(({ first, last, event }) => (
                  <li key={first}>
                    <strong style={{ color: 'var(--ink)' }}>{first === last ? first : `${first}–${last}`}</strong>{' '}
                    {event.sentence}{' '}
                    <a href={event.url} target="_blank" rel="noopener noreferrer" style={{ whiteSpace: 'nowrap' }}>
                      Source: {event.source}
                    </a>
                  </li>
                ))}
              </ul>
            )}
          </section>
          )
        })}
      </div>

      <p className="caption" style={{ marginTop: 16 }}>
        {chartData.length} years of data (1990–present). "—" indicates data not available for that year.
      </p>
    </div>
  )
}
