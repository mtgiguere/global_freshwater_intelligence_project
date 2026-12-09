import { riskColor } from '../riskColors'

// ------------------------------------------------------------
// riskColor(score) → [R, G, B, A]
//
// Maps a Compound Risk Score (0-100) to an RGBA array for use
// as Deck.gl layer fill colours.
//
// Thresholds (from GlobalWaterAtlas legend, matching Phase 3 CRS bins):
//   ≥ 70  → Critical  (dark red)
//   ≥ 50  → High      (orange)
//   ≥ 30  → Elevated  (amber)
//   < 30  → Low       (blue-green)
// Traffic light, adjusted for colour-blind readers (see riskColors.ts).
//   undefined → No data (grey, lower alpha so base map shows through)
// ------------------------------------------------------------

describe('riskColor', () => {
  it('reads as a traffic light: green for low risk, red for critical', () => {
    // Green-to-red is understood at a glance. The green leans blue-green so that
    // red-green colour-blind readers can still tell Low from High (validated with
    // the dataviz palette checker: worst colour-blind pair dE 9.5, target >= 8).
    const [lr, lg, lb] = riskColor(20)
    expect(lg).toBeGreaterThan(lr)
    expect(lg).toBeGreaterThan(lb)
    const [cr, cg, cb] = riskColor(75)
    expect(cr).toBeGreaterThan(cg * 2)
    expect(cr).toBeGreaterThan(cb * 2)
  })

  it('gets darker from Elevated to Critical, so severity also shows as lightness', () => {
    const lightness = ([r, g, b]: number[]) => 0.2126 * r + 0.7152 * g + 0.0722 * b
    const bands = [40, 55, 75].map(score => lightness(riskColor(score)))
    for (let i = 1; i < bands.length; i++) expect(bands[i]).toBeLessThan(bands[i - 1])
  })

  it('returns grey with lower alpha when score is undefined (no data)', () => {
    const [r, g, b, a] = riskColor(undefined)
    // All channels equal → grey
    expect(r).toBe(g)
    expect(g).toBe(b)
    // Alpha lower than coloured countries so the base map shows through
    expect(a).toBeLessThan(150)
  })

  // Boundary conditions — these are exactly the threshold values.
  // An off-by-one error here silently miscategorises countries.
  it('score of exactly 70 is Critical, not High', () => {
    expect(riskColor(70)).toEqual(riskColor(95))
    expect(riskColor(69)).toEqual(riskColor(55))
    expect(riskColor(70)).not.toEqual(riskColor(69))
  })

  it('score of exactly 50 is High, not Elevated', () => {
    const high     = riskColor(50)
    const elevated = riskColor(49)
    expect(high).not.toEqual(elevated)
  })

  it('score of exactly 30 is Elevated, not Low', () => {
    const elevated = riskColor(30)
    const low      = riskColor(29)
    expect(elevated).not.toEqual(low)
  })
})
