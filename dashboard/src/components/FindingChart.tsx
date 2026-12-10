/**
 * The chart under one finding on the findings page.
 *
 * WHAT IT SHOWS
 * H1–H6 were tested by comparing each country with itself over time, after taking
 * out what happened worldwide each year (two-way fixed effects). So the dots are
 * not countries side by side: each dot groups a few hundred country-years, placed
 * by how far the water measure (across) and the outcome (up) were above or below
 * that country's usual level. The line through them has exactly the slope the
 * regression reported, so the chart and the published number cannot disagree
 * (the data is built in src/pipeline/finding_charts.py and checked there).
 *
 * H7 compares countries once each, so its dots are countries.
 *
 * Design: one series, so no legend; the caption says what a dot is. Dots are
 * 10px with a white ring, the line is 2px, the grid and axes are recessive, and
 * dashed lines at zero mark "usual". Hovering a dot shows its numbers; the
 * findings card also lists every dot in a table for keyboards and screen readers.
 */

import {
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { ChartPoint, FindingChart as FindingChartData } from '../api/client'

/** How one axis is described: a caption on the chart, a short name and unit for the hover. */
export interface AxisText {
  caption: string
  name: string
  unit: string
}

/** Formats a value with an explicit sign, e.g. "+2.1%" or "−0.6 years". */
function signed(value: number, unit: string): string {
  const sign = value > 0 ? '+' : value < 0 ? '−' : ''
  return `${sign}${Math.abs(value).toFixed(1)}${unit}`
}

/**
 * Round tick marks (steps of 1, 2 or 5 times a power of ten) covering the values,
 * so axes read "−2, −1, 0, +1, +2" rather than wherever the data happens to end.
 */
function niceTicks(values: number[], target = 4): number[] {
  const low = Math.min(...values, 0)
  const high = Math.max(...values, 0)
  const rough = (high - low) / target || 1
  const power = 10 ** Math.floor(Math.log10(rough))
  const step = [1, 2, 5, 10].map(m => m * power).find(s => s >= rough) ?? 10 * power
  const ticks: number[] = []
  for (let t = Math.floor(low / step) * step; t <= high + step * 1e-9; t += step) {
    ticks.push(Number(t.toPrecision(12)))
  }
  if (ticks[ticks.length - 1] < high) ticks.push(Number((ticks[ticks.length - 1] + step).toPrecision(12)))
  return ticks
}

/** A tick label: signed, with a decimal only when the steps are smaller than 1. */
function tickLabel(value: number, ticks: number[]): string {
  const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : 1
  const sign = value > 0 ? '+' : value < 0 ? '−' : ''
  return `${sign}${Math.abs(value).toFixed(step < 1 ? 1 : 0)}`
}

/** What one dot stands for, in words. */
function dotLabel(point: ChartPoint): string {
  return point.name ?? `About ${point.n} country-years`
}

function DotTooltip({
  active,
  payload,
  x,
  y,
}: {
  active?: boolean
  payload?: { payload: ChartPoint }[]
  x: AxisText
  y: AxisText
}) {
  // The fitted line has no `n` or `name`; only dots get a hover box.
  const point = payload?.[0]?.payload
  if (!active || !point || (point.n == null && point.name == null)) return null
  return (
    <div className="chart-tooltip">
      <strong>{dotLabel(point)}</strong>
      <div>{x.name}: {signed(point.x, x.unit)}</div>
      <div>{y.name}: {signed(point.y, y.unit)}</div>
    </div>
  )
}

export default function FindingChart({
  chart,
  x,
  y,
  note,
}: {
  chart: FindingChartData
  x: AxisText
  y: AxisText
  note?: string
}) {
  const grouped = chart.points.every(p => p.n != null)
  const perDot = grouped
    ? `Each dot groups about ${Math.round(
        chart.points.reduce((sum, p) => sum + (p.n ?? 0), 0) / chart.points.length,
      )} country-years. Countries are compared with themselves, with worldwide changes each year taken out.`
    : 'Each dot is a country.'

  const all = [...chart.points, ...chart.line]
  const xTicks = niceTicks(all.map(p => p.x))
  const yTicks = niceTicks(all.map(p => p.y))

  return (
    <figure style={{ margin: '4px 0 0' }}>
      <p className="caption" style={{ margin: '0 0 4px' }}>{y.caption}</p>
      <div role="img" aria-label={`${y.name} against ${x.name}: ${chart.points.length} dots and the fitted line.`}>
        <ResponsiveContainer width="100%" height={200}>
          {/* A ScatterChart, not a ComposedChart: in Recharts 3 only a scatter chart
              lets the hover describe the one dot under the pointer. */}
          <ScatterChart margin={{ top: 6, right: 12, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="#edf1f4" />
            <XAxis
              type="number"
              dataKey="x"
              domain={[xTicks[0], xTicks[xTicks.length - 1]]}
              ticks={xTicks}
              tick={{ fontSize: 11, fill: '#66727e' }}
              tickLine={false}
              axisLine={{ stroke: '#dfe5eb' }}
              tickFormatter={v => tickLabel(Number(v), xTicks)}
            />
            <YAxis
              type="number"
              dataKey="y"
              domain={[yTicks[0], yTicks[yTicks.length - 1]]}
              ticks={yTicks}
              tick={{ fontSize: 11, fill: '#66727e' }}
              tickLine={false}
              axisLine={false}
              width={44}
              tickFormatter={v => tickLabel(Number(v), yTicks)}
            />
            {/* Zero on each axis is "the usual level" (H7: an average country). */}
            <ReferenceLine x={0} stroke="#b8c2cc" strokeDasharray="4 4" />
            <ReferenceLine y={0} stroke="#b8c2cc" strokeDasharray="4 4" />
            {/* shared={false}: hovering a dot describes that dot, not the line beside it. */}
            <Tooltip shared={false} content={<DotTooltip x={x} y={y} />} cursor={false} />
            {/* The fitted line: its points are joined and drawn without markers. */}
            <Scatter
              data={chart.line}
              line={{ stroke: 'var(--navy)', strokeWidth: 2 }}
              shape={() => <g />}
              isAnimationActive={false}
            />
            <Scatter
              data={chart.points}
              fill="var(--water)"
              stroke="var(--surface)"
              strokeWidth={2}
              shape="circle"
              isAnimationActive={false}
            />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <p className="caption" style={{ margin: '2px 0 0', textAlign: 'center' }}>{x.caption}</p>
      <figcaption className="caption" style={{ marginTop: 6 }}>
        {perDot} {note ? `${note} ` : ''}The line is the result above.
      </figcaption>
    </figure>
  )
}

/**
 * Every dot of a chart as a table: the chart's numbers for keyboards, screen
 * readers and anyone who wants the exact values. It sits in the card's
 * statistics section, so it does not lengthen the page for everyone else.
 */
export function DotTable({ chart, x, y }: { chart: FindingChartData; x: AxisText; y: AxisText }) {
  const countries = chart.points.every(p => p.name != null)
  return (
    <table className="data-table">
      <caption className="caption">The dots as numbers</caption>
      <thead>
        <tr>
          <th scope="col">{countries ? 'Country' : 'Dot'}</th>
          <th scope="col">{x.name}</th>
          <th scope="col">{y.name}</th>
        </tr>
      </thead>
      <tbody>
        {chart.points.map(point => (
          <tr key={`${point.x}-${point.y}`}>
            <th scope="row">{dotLabel(point)}</th>
            <td>{signed(point.x, x.unit)}</td>
            <td>{signed(point.y, y.unit)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
