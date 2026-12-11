/**
 * Number formatting for the findings charts (components/FindingChart.tsx):
 * signed values with units, round axis ticks, and what a dot stands for.
 * Kept apart from the component so each rule can be unit-tested on its own.
 */
import type { ChartPoint } from '../api/client'

/** Formats a value with an explicit sign, e.g. "+2.1%" or "−0.6 years". */
export function signed(value: number, unit: string): string {
  const sign = value > 0 ? '+' : value < 0 ? '−' : ''
  return `${sign}${Math.abs(value).toFixed(1)}${unit}`
}

/**
 * Round tick marks (steps of 1, 2 or 5 times a power of ten) covering the values,
 * so axes read "−2, −1, 0, +1, +2" rather than wherever the data happens to end.
 */
export function niceTicks(values: number[], target = 4): number[] {
  const low = Math.min(...values, 0)
  const high = Math.max(...values, 0)
  const rough = (high - low) / target || 1
  const power = 10 ** Math.floor(Math.log10(rough))
  // 1, 2 or 5 times the power of ten below the rough step; if even 5 is too small, the next power of ten.
  const step = [1, 2, 5].map(m => m * power).find(s => s >= rough) ?? 10 * power
  // From the round tick at or below the lowest value, step up until a tick reaches the
  // highest. Each tick is rounded to 12 significant digits, so 0.1 + 0.2 reads 0.3.
  const ticks = [Number((Math.floor(low / step) * step).toPrecision(12))]
  while (ticks[ticks.length - 1] < high) {
    ticks.push(Number((ticks[ticks.length - 1] + step).toPrecision(12)))
  }
  return ticks
}

/** A tick label: signed, with a decimal only when the steps are smaller than 1. */
export function tickLabel(value: number, ticks: number[]): string {
  // One tick has no step; count it as a whole-number axis. (Without this check the step would be
  // NaN, which happens to print the same, so mutation testing cannot tell; the check states the intent.)
  const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : 1
  const sign = value > 0 ? '+' : value < 0 ? '−' : ''
  return `${sign}${Math.abs(value).toFixed(step < 1 ? 1 : 0)}`
}

/** What one dot stands for, in words. */
export function dotLabel(point: ChartPoint): string {
  return point.name ?? `About ${point.n} country-years`
}

/** True for a chart dot (a group of country-years, or a named country); false for a point on the fitted line. */
export function isDot(point: ChartPoint): boolean {
  return point.n != null || point.name != null
}
