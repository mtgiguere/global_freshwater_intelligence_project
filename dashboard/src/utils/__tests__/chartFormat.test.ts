/**
 * Tests for the findings-chart number formatting (utils/chartFormat.ts).
 *
 * Written after the code (it shipped with the findings charts), so they were
 * never seen failing. Mutation testing (Stryker, `npx stryker run`) stands in for
 * that: it changes the code in small ways and checks a test here fails each time.
 */
import { describe, expect, it } from 'vitest'
import { dotLabel, isDot, niceTicks, signed, tickLabel } from '../chartFormat'

describe('signed', () => {
  it('puts a plus on a positive value and a true minus sign on a negative one', () => {
    expect(signed(2.14, '%')).toBe('+2.1%')
    expect(signed(-0.56, ' years')).toBe('−0.6 years')
  })

  it('gives zero no sign', () => {
    expect(signed(0, ' points')).toBe('0.0 points')
  })
})

describe('niceTicks', () => {
  it('steps in round numbers and covers every value', () => {
    expect(niceTicks([-1.57, 1.59])).toEqual([-2, -1, 0, 1, 2])
  })

  it('uses steps of 2 or 5 times a power of ten when 1 would give too many ticks', () => {
    expect(niceTicks([-24.8, 32.1])).toEqual([-40, -20, 0, 20, 40])
    expect(niceTicks([-11.3, 2.7])).toEqual([-15, -10, -5, 0, 5])
  })

  it('steps up to the next power of ten when 5 is still too small', () => {
    // A range of 24 over 4 ticks wants steps of 6: 5 is too small, so 10.
    expect(niceTicks([-12, 12])).toEqual([-20, -10, 0, 10, 20])
  })

  it('stops at the first tick that reaches the top value, adding none beyond it', () => {
    expect(niceTicks([-1, 1])).toEqual([-1, -0.5, 0, 0.5, 1])
  })

  it('always includes zero, the "usual level" line', () => {
    expect(niceTicks([3, 7])).toContain(0)
    expect(niceTicks([-7, -3])).toContain(0)
  })

  it('works below 1, without floating-point leftovers like 0.30000000000000004', () => {
    expect(niceTicks([-0.27, 0.31])).toEqual([-0.4, -0.2, 0, 0.2, 0.4])
  })

  it('still returns a usable axis when every value is zero', () => {
    expect(niceTicks([0, 0])).toEqual([0])
  })
})

describe('tickLabel', () => {
  it('shows whole numbers when the steps are 1 or more', () => {
    expect(tickLabel(20, [-20, 0, 20])).toBe('+20')
    expect(tickLabel(-1, [-1, 0, 1])).toBe('−1')
    expect(tickLabel(0, [-1, 0, 1])).toBe('0')
  })

  it('shows one decimal when the steps are smaller than 1', () => {
    expect(tickLabel(0.2, [-0.2, 0, 0.2])).toBe('+0.2')
    expect(tickLabel(-0.4, [-0.4, -0.2, 0])).toBe('−0.4')
  })

  it('reads the step from the gap between ticks, also when they are all below zero', () => {
    expect(tickLabel(-1, [-1.5, -1, -0.5, 0])).toBe('−1.0')
  })

  it('treats a single tick as a whole-number axis', () => {
    expect(tickLabel(0, [0])).toBe('0')
  })
})

describe('dotLabel and isDot', () => {
  it('names a country dot, and says how many country-years a grouped dot holds', () => {
    expect(dotLabel({ x: 1, y: 2, name: 'Egypt' })).toBe('Egypt')
    expect(dotLabel({ x: 1, y: 2, n: 238 })).toBe('About 238 country-years')
  })

  it('tells a dot from a point on the fitted line, which has neither a count nor a name', () => {
    expect(isDot({ x: 1, y: 2, n: 238 })).toBe(true)
    expect(isDot({ x: 1, y: 2, name: 'Egypt' })).toBe(true)
    expect(isDot({ x: 1, y: 2 })).toBe(false)
  })
})
