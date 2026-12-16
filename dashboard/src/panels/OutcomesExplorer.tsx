/**
 * Panel 2 — Global Outcomes Explorer
 *
 * This panel visualises the Phase 3 hypothesis testing results. These are GLOBAL
 * findings — derived from two-way fixed effects panel regression across about 180
 * countries and up to 10,000 country-year observations. They answer the question:
 * "Across the entire world, does water availability predict human welfare?"
 *
 * The panel also shows a "Country Spotlight" per hypothesis: where does the
 * currently selected country sit on each relationship? This lets users connect
 * the global finding to a specific place they care about.
 *
 * WHAT THE NUMBERS MEAN
 * The key number on this panel is beta (β) — the regression coefficient. It tells
 * you HOW MUCH the outcome changes per unit improvement in the freshwater exposure,
 * holding constant everything permanently different between countries (geography,
 * history, culture) and everything that changed globally in any given year (global
 * economic cycles, technology, pandemics). This "two-way fixed effects" design is
 * a standard, careful way to study panel data, but it shows association, not proof
 * of cause: anything that changes within a country over time alongside the exposure
 * (for example population growth) can produce the same pattern.
 *
 * p-value: the probability of observing an effect this large by chance alone if the
 * true effect were zero. Values below 0.05 are the conventional threshold for
 * "statistically significant". However, even directional results (correct sign,
 * p > 0.05) are informative — they tell us the data is consistent with the theory.
 *
 * n_obs: the number of country-year observations used in this regression. Larger
 * samples give more power to detect small effects.
 *
 * CHARTS: each card shows the pattern behind its result (components/FindingChart.tsx):
 * the data the regression used, with a line whose slope is the published beta.
 */

import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { HypothesisResult, TimeSeriesPoint } from "../api/client";
import FindingChart, { DotTable } from "../components/FindingChart";
import type { AxisText } from "../components/FindingChart";

// ---------------------------------------------------------------------------
// Country spotlight — maps each hypothesis to the timeseries fields it needs
// ---------------------------------------------------------------------------

/**
 * Describes which fields from the country timeseries are relevant to a given
 * hypothesis. Used to populate the per-card country spotlight.
 */
interface HypothesisVars {
  /** The timeseries field for the freshwater exposure variable, if available. */
  exposureField?: keyof TimeSeriesPoint;
  /** Human-readable label and unit for the exposure. */
  exposureLabel?: string;
  /** The timeseries field for the human-welfare outcome variable, if available. */
  outcomeField?: keyof TimeSeriesPoint;
  /** Human-readable label and unit for the outcome. */
  outcomeLabel?: string;
}

/**
 * Maps each hypothesis ID to the timeseries fields available for the country spotlight.
 *
 * Not every hypothesis variable is in the API timeseries (e.g., basic_water_access_pct,
 * refugee_outflow, and grace_lwe_anomaly_cm are not exposed). Where a variable is
 * missing, the spotlight shows only what is available.
 */
const HYPOTHESIS_VARS: Record<string, HypothesisVars> = {
  H1: {
    exposureField: "renewable_freshwater_percap",
    exposureLabel: "Freshwater / capita (m³/yr)",
    outcomeField: "gdp_pc_ppp",
    outcomeLabel: "Income per person (adjusted for local prices)",
  },
  H2: {
    exposureField: "renewable_freshwater_percap",
    exposureLabel: "Freshwater / capita (m³/yr)",
    outcomeField: "fsi_score",
    outcomeLabel: "Fragile States Index (0–120, higher = more fragile)",
  },
  H3: {
    exposureField: "renewable_freshwater_percap",
    exposureLabel: "Freshwater / capita (m³/yr)",
    outcomeField: "ucdp_conflict_binary",
    outcomeLabel: "Armed conflict",
  },
  H4: {
    outcomeField: "life_expectancy",
    outcomeLabel: "Life expectancy (years)",
  },
  H4b: {
    outcomeField: "life_expectancy",
    outcomeLabel: "Life expectancy (proxy — U5MR not in API)",
  },
  H5: {
    exposureField: "renewable_freshwater_percap",
    exposureLabel: "Freshwater / capita (m³/yr)",
  },
  H6: {},
  H7: {
    outcomeField: "gdp_pc_ppp",
    outcomeLabel: "Income per person (adjusted for local prices)",
  },
};

/** Formats a timeseries value for display in the country spotlight. */
function formatValue(field: keyof TimeSeriesPoint, value: number): string {
  if (field === "renewable_freshwater_percap") {
    return value >= 1000
      ? `${(value / 1000).toFixed(1)}k m³/yr`
      : `${value.toFixed(0)} m³/yr`;
  }
  if (field === "gdp_pc_ppp") return `$${value.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
  if (field === "life_expectancy") return `${value.toFixed(1)} years`;
  if (field === "fsi_score") return `${value.toFixed(1)} / 120`;
  if (field === "ucdp_conflict_binary") return value === 1 ? "In conflict" : "No conflict recorded";
  return String(value);
}

/**
 * Returns the latest non-null value for a field from the timeseries, along with its year.
 * Works backwards from the most recent year so stale or missing trailing years don't hide data.
 */
function latestValue(
  ts: TimeSeriesPoint[],
  field: keyof TimeSeriesPoint,
): { value: number; year: number } | null {
  for (let i = ts.length - 1; i >= 0; i--) {
    const v = ts[i][field];
    if (v != null) return { value: v as number, year: ts[i].year };
  }
  return null;
}

// ---------------------------------------------------------------------------
// Chart wording — what each finding's axes measure
// ---------------------------------------------------------------------------

const WATER_PER_PERSON: AxisText = {
  caption: "Water per person, % above or below usual",
  name: "Water per person",
  unit: "%",
};
const WATER_ACCESS: AxisText = {
  caption: "Drinking water access, percentage points above or below usual",
  name: "Water access",
  unit: " percentage points",
};
const INCOME_HELD = "Income is held steady.";

/**
 * Axis wording for each finding's chart. The numbers arrive already in these
 * units (src/pipeline/finding_charts.py turns log values into percent and the
 * yes/no conflict measure into percentage points of chance).
 */
const CHART_TEXT: Record<string, { x: AxisText; y: AxisText; note?: string }> = {
  H1: {
    x: WATER_PER_PERSON,
    y: { caption: "Income per person, % above or below usual", name: "Income per person", unit: "%" },
  },
  H2: {
    x: WATER_PER_PERSON,
    y: {
      caption: "Fragile States Index, points above or below usual (higher is more fragile)",
      name: "Fragility",
      unit: " points",
    },
  },
  H3: {
    x: WATER_PER_PERSON,
    y: {
      caption: "Chance of armed conflict, percentage points above or below usual",
      name: "Chance of conflict",
      unit: " percentage points",
    },
  },
  H4: {
    x: WATER_ACCESS,
    y: { caption: "Life expectancy, years above or below usual", name: "Life expectancy", unit: " years" },
    note: INCOME_HELD,
  },
  H4b: {
    x: WATER_ACCESS,
    y: {
      caption: "Deaths before age 5 per 1,000 births, above or below usual",
      name: "Child deaths",
      unit: " per 1,000 births",
    },
    note: INCOME_HELD,
  },
  H5: {
    x: WATER_PER_PERSON,
    y: { caption: "Refugees living abroad, % above or below usual", name: "Refugees abroad", unit: "%" },
    note: INCOME_HELD,
  },
  H6: {
    x: WATER_ACCESS,
    y: {
      caption: "Gini inequality index, points above or below usual (higher is more unequal)",
      name: "Inequality",
      unit: " points",
    },
    note: INCOME_HELD,
  },
  H7: {
    x: {
      caption: "Groundwater trend, cm of water a year (below 0: drying out)",
      name: "Groundwater trend",
      unit: " cm a year",
    },
    y: {
      caption: "Income in 2018–2024, % above or below countries that started equally rich",
      name: "Later income",
      unit: "%",
    },
  },
};

// ---------------------------------------------------------------------------
// Plain-language context cards
// ---------------------------------------------------------------------------

/**
 * Plain-language context cards for each hypothesis.
 *
 * Written for a non-specialist audience — policymakers, journalists, citizens.
 * `why` explains the scientific theory. `insight` explains the GFIP result.
 * `limitation` is optional — flagged where data constraints apply.
 */
const DESCRIPTIONS: Record<string, { why: string; insight: string; limitation?: string }> = {
  H1: {
    why: `Water is a fundamental input to everything a country produces — food, energy,
      manufacturing, and healthy workers. As a population grows on a fixed water supply,
      each person has less to work with. This hypothesis asks: within the same country,
      as water per person falls, does income per person fall behind?`,
    insight: `Yes (p=0.012, about 5,700 country-years from 1990, when income adjusted for
      local prices begins): countries where water per person fell faster — because their
      populations grew faster — saw lower income per person than the global trend. A
      halving of water per person goes with roughly 20% lower income per person. What
      this cannot tell us is whether water is the
      reason: faster population growth affects income in many ways, and part of the
      link is arithmetic, since GDP per person also divides by population.`,
    limitation: `AQUASTAT's renewable freshwater figure is a long-term average:
      fixed for each country. So within a country, water per person falls only
      because the population grows. This test therefore measures population growth on
      a fixed water supply, not changes in water itself. Testing whether water itself matters needs year-to-year
      changes in water, such as rainfall and drought shocks — the next step for GFIP.`,
  },
  H2: {
    why: `State fragility — captured here by the Fragile States Index (FSI, 0=stable,
      120=fragile) — can be driven by water stress through multiple pathways: crop
      failure undermines rural livelihoods and erodes the social contract; competition
      over scarce water creates local conflicts that escalate; governments unable to
      provide safe water lose legitimacy. This hypothesis asks whether fragility rises
      as water per person falls within a country.`,
    insight: `Within the same country, a halving of water per person — driven by
      population growth — goes with an FSI about 8 points higher (more fragile;
      p=0.004, 2,902 country-years). The FSI global average is around 65. This fits the
      idea that pressure on a fixed water supply strains states, but population growth
      strains them in other ways too, so the result cannot isolate water.`,
    limitation: `AQUASTAT's renewable freshwater figure is a long-term average:
      fixed for each country. So within a country, water per person falls only
      because the population grows. This test therefore measures population growth on
      a fixed water supply, not changes in water itself.`,
  },
  H3: {
    why: `The "water wars" theory — that resource scarcity causes armed conflict — is one
      of the most politically prominent claims in international security. GFIP tests
      it using UCDP armed conflict data (at least 25 battle deaths in a year), asking:
      within a country, as water per person falls, does the chance of conflict rise?`,
    insight: `Not statistically significant (p=0.082). The direction fits the theory —
      less water per person, slightly more conflict — but a result this size could
      plausibly be chance. Armed conflict is rare, which makes small effects hard to
      detect. Combined with H2, the pattern is suggestive, not established.`,
    limitation: `AQUASTAT's renewable freshwater figure is a long-term average:
      fixed for each country. So within a country, water per person falls only
      because the population grows. This test therefore measures population growth on
      a fixed water supply, not changes in water itself.`,
  },
  H4: {
    why: `Safe drinking water and sanitation help prevent cholera, typhoid and
      diarrhoeal illness, which spread through contaminated water and food and poor
      hygiene. Diarrhoeal disease is a leading cause of death in young children. Extending
      drinking water access should therefore increase life expectancy directly (fewer
      deaths from waterborne disease) and indirectly (healthier workers, higher
      productivity, more investment in children's education).`,
    insight: `Water access here means drinking water from a protected source (piped, a
      borehole, a protected well) within a 30-minute round trip. Every additional
      percentage point of the population with that access is associated with 0.18 more
      years of life expectancy: going from 50% to 100% goes with about 9 extra years.
      With 4,770 observations and p below 0.001, this is one of the clearest findings
      in the project. It is an association, and the size shows why: countries that
      bring water to more people usually improve health care, income and sanitation at
      the same time, and those lengthen lives too.`,
  },
  H4b: {
    why: `Children under 5 are the most vulnerable to waterborne disease. Their immune
      systems are still developing, they are more susceptible to dehydration from
      diarrhoeal illness, and they receive a higher dose of pathogens relative to
      body weight. The under-5 mortality rate (U5MR) is therefore sensitive to
      water and sanitation quality. This
      hypothesis tests whether expanding drinking water access visibly reduces child deaths.`,
    insight: `Each percentage-point improvement in drinking water access is associated
      with 1.8 fewer deaths per 1,000 live births. The result is highly significant
      (p below 0.001, n=4,538). As with H4, this is an association: improvements in
      water access tend to arrive alongside vaccination, health clinics and higher
      incomes, which also save children's lives, so the number is larger than water
      alone could explain.`,
  },
  H5: {
    why: `Water scarcity can force people to flee through several channels: drought and
      crop failure destroy rural livelihoods; water-driven resource conflicts produce
      direct displacement; and economic collapse pushes people toward countries with
      better opportunities. This hypothesis asks whether, within a country, more of
      its people live abroad as refugees as water per person falls.`,
    insight: `Not statistically significant (p=0.135). The direction fits the theory
      (β = -0.898: less water per person, more refugees abroad), but the result could
      plausibly be chance. Most variation in refugee flows follows political violence,
      and many water-scarce countries see displacement inside their borders rather
      than across them, which this data does not count.`,
    limitation: `AQUASTAT's renewable freshwater figure is a long-term average:
      fixed for each country. So within a country, water per person falls only
      because the population grows. This test therefore measures population growth on
      a fixed water supply, not changes in water itself. The refugee figure is UNHCR's
      year-end total living abroad, not the number who left that year, and this test
      covers only 2000–2022.`,
  },
  H6: {
    why: `Access to drinking water is a basic service. When governments extend that service
      universally, several inequality-reducing mechanisms activate: poor households
      no longer spend a disproportionate share of income on water (the "water poverty
      trap"); healthier poor populations participate more in the formal economy; and
      governments willing to invest in universal water access tend to invest in other
      equalising public goods too. This hypothesis asks whether the Gini coefficient
      (0=perfect equality, 100=complete inequality) falls as water access rises.`,
    insight: `Each percentage-point increase in drinking water access is associated with
      a 0.05-point fall in the Gini coefficient. The direction fits the theory, but the
      result is not statistically significant (p=0.44): it could easily be chance.
      With only 1,797 observations (Gini data is sparse for low-income countries),
      there is not enough evidence either way.`,
    limitation: `Gini data has significant coverage gaps, particularly for the
      countries with the most to gain from water investment.`,
  },
  H7: {
    why: `Unlike annual rainfall, groundwater depletion is a slow, largely invisible
      process — aquifers that took millennia to fill are being emptied in decades.
      NASA's GRACE satellites observe it worldwide. This hypothesis compares countries
      that started equally rich (average income in 2003–2007) and asks: did those losing
      water faster end up with lower income in 2018–2024? We expected yes. The water
      measure is a trend, where below zero means drying out, so support would need a
      positive β.`,
    insight: `Not supported. We expected countries losing groundwater faster to end up
      poorer than countries that started equally rich. The data leans the other way: each
      extra centimetre of water lost a year goes with about 3% higher income later on
      (p = 0.037, 156 countries). That is not evidence that draining aquifers pays off.
      The three countries losing water fastest are Greenland, Iceland and Norway, where
      the satellites are probably seeing ice melt, and the strength of the pattern
      changes a lot with which countries are included.`,
    limitation: `GRACE cannot distinguish groundwater loss from soil moisture or
      ice-sheet changes at the country level. The trend captures
      total terrestrial water storage change, not groundwater exclusively.`,
  },
};

/**
 * True when the result clears the 5% threshold but its sign points away from the
 * hypothesis (H7). The API marks such a result confirmed=false, so a small p-value
 * never reads as support for a claim the data contradicts.
 */
const contradictsHypothesis = (h: HypothesisResult): boolean => !h.confirmed && h.p_value < 0.05;

/** The badge on a finding's card. */
const badgeText = (h: HypothesisResult): string => {
  if (h.confirmed) return "Statistically significant";
  return contradictsHypothesis(h) ? "Opposite of expected" : "Not significant";
};

/** The sample in words. H7 compares countries once each; the others use country-years. */
const sampleSize = (h: HypothesisResult): string =>
  `${h.n_obs.toLocaleString()} ${h.id === "H7" ? "countries" : "country-years"}`;

/**
 * Generate a plain-language interpretation of one hypothesis result.
 *
 * @param h - A single HypothesisResult from the /api/v1/hypotheses endpoint.
 * @returns A plain-English sentence summarising the finding.
 */
const interpret = (h: HypothesisResult): string => {
  // The size of the effect is explained in plain words in the card's lead text,
  // so this line only says how much confidence the numbers support.
  const stats = `p = ${h.p_value.toFixed(3)}, n = ${sampleSize(h)}`;
  if (contradictsHypothesis(h)) {
    return `The data points in the opposite direction to the hypothesis (${stats}), so it is not supported.`;
  }
  return h.p_value < 0.05
    ? `Statistically significant (${stats}): unlikely to be chance alone.`
    : `Not statistically significant (${stats}): a result this size could plausibly be chance.`;
};

// ---------------------------------------------------------------------------
// CountrySpotlight sub-component
// ---------------------------------------------------------------------------

/**
 * Shows where the selected country sits on the variables involved in one hypothesis.
 *
 * This is a "dot on the scatter" in text form — it tells the user whether their
 * country is above or below the global finding, grounding the abstract regression
 * result in a real place.
 *
 * @param countryName - Human-readable name of the selected country.
 * @param ts - Full time-series for the selected country.
 * @param vars - Which timeseries fields are relevant to this hypothesis.
 */
function CountrySpotlight({
  countryName,
  ts,
  vars,
}: {
  countryName: string;
  ts: TimeSeriesPoint[];
  vars: HypothesisVars;
}) {
  const exposure = vars.exposureField ? latestValue(ts, vars.exposureField) : null;
  const outcome = vars.outcomeField ? latestValue(ts, vars.outcomeField) : null;

  if (!exposure && !outcome) return null;

  return (
    <div style={{
      marginTop: 12,
      padding: "10px 14px",
      background: "#e8f4fd",
      borderRadius: 6,
      borderLeft: "3px solid #1a3a5c",
    }}>
      <div style={{ fontSize: 12, fontWeight: 700, color: "#1a3a5c", marginBottom: 6, textTransform: "uppercase", letterSpacing: "0.05em" }}>
        Country spotlight — {countryName}
      </div>
      <div style={{ display: "flex", gap: 24, flexWrap: "wrap" }}>
        {exposure && vars.exposureField && (
          <div style={{ fontSize: 13 }}>
            <span style={{ color: "#555" }}>{vars.exposureLabel}: </span>
            <strong>{formatValue(vars.exposureField, exposure.value)}</strong>
            <span style={{ color: "#888", fontSize: 11, marginLeft: 4 }}>({exposure.year})</span>
          </div>
        )}
        {outcome && vars.outcomeField && (
          <div style={{ fontSize: 13 }}>
            <span style={{ color: "#555" }}>{vars.outcomeLabel}: </span>
            <strong>{formatValue(vars.outcomeField, outcome.value)}</strong>
            <span style={{ color: "#888", fontSize: 11, marginLeft: 4 }}>({outcome.year})</span>
          </div>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

/**
 * OutcomesExplorer component — renders the H1–H7 global hypothesis results.
 *
 * Shows worldwide regression findings, plus a per-card
 * country spotlight that contextualises the global result for the selected country.
 *
 * @param props.iso3 - ISO3 code of the currently selected country (from App.tsx state).
 */
export default function OutcomesExplorer({ iso3 }: { iso3: string }) {
  const [hypotheses, setHypotheses] = useState<HypothesisResult[]>([]);
  const [loading, setLoading] = useState(true);
  const [countryTs, setCountryTs] = useState<TimeSeriesPoint[]>([]);
  const [countryName, setCountryName] = useState<string>(iso3);

  useEffect(() => {
    api.hypotheses().then(setHypotheses).finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    api.countryDetail(iso3).then(detail => {
      setCountryTs(detail.timeseries);
      setCountryName(detail.country_name);
    }).catch(() => {
      setCountryTs([]);
      setCountryName(iso3);
    });
  }, [iso3]);

  if (loading) return <p>Loading hypothesis results…</p>;

  return (
    <div style={{ maxWidth: 900 }}>
      <p className="eyebrow">What we found</p>
      <h2 style={{ fontSize: 40, marginBottom: 12 }}>Seven questions about water and people</h2>

      {/* Global study banner — makes clear these are worldwide findings, not per-country */}
      <div style={{
        background: "var(--navy)",
        color: "white",
        borderRadius: 10,
        padding: "12px 18px",
        marginBottom: 20,
        display: "flex",
        alignItems: "center",
        gap: 14,
      }}>
        <div>
          <div style={{ fontWeight: 700, fontSize: 15 }}>
            Worldwide findings · up to 10,000 country-year observations
          </div>
          <div style={{ fontSize: 13, opacity: 0.85, marginTop: 2 }}>
            These results describe global patterns, not individual countries.
            Each card also shows where <strong>{countryName}</strong> sits on that relationship.
          </div>
        </div>
      </div>

      <p style={{ color: "#555", marginTop: 0 }}>
        These results come from two-way fixed effects panel regression — a statistical
        method that controls for everything permanently different between countries
        (geography, history, culture) and asks: <em>within the same country, when the
        exposure changed, did human outcomes change?</em> It shows association, not
        proof of cause. One important caveat: the water-per-person findings (H1, H2,
        H3, H5) reflect <strong>population growth</strong> on a fixed water supply,
        because the water figure itself is a long-term average that does not change
        from year to year.
      </p>

      <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
        {hypotheses.map(h => {
          const desc = DESCRIPTIONS[h.id];
          return (
            <div key={h.id} className="card" style={{
              padding: "20px 22px",
              // Green border = statistically significant (p < 0.05).
              // Amber border = could plausibly be chance, or points away from the hypothesis.
              borderLeft: `4px solid ${h.confirmed ? "#2e7d32" : "#e65100"}`,
            }}>
              {/* Header row */}
              <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: "4px 12px", marginBottom: 10 }}>
                <span style={{ fontWeight: 700, fontSize: 18, color: "#1a3a5c" }}>{h.id}</span>
                <span style={{ fontWeight: 500 }}>{h.label}</span>
                <span style={{
                  marginLeft: "auto",
                  background: h.confirmed ? "#e8f5e9" : "#fff3e0",
                  color: h.confirmed ? "#2e7d32" : "#e65100",
                  borderRadius: 4, padding: "2px 10px", fontSize: 12,
                }}>
                  {badgeText(h)}
                </span>
              </div>

              {/* Lead finding — the most important sentence, always visible.
                  A policymaker should understand the key takeaway without
                  opening any expandable section. */}
              {desc && (
                <p style={{ margin: "0 0 10px", fontSize: 15, color: "#1a1a1a", lineHeight: 1.6, fontWeight: 400 }}>
                  {desc.insight}
                </p>
              )}

              {/* The pattern behind the result. Shown right after the finding so the
                  reader sees the evidence before anything else. */}
              {h.chart && CHART_TEXT[h.id] && (
                <FindingChart chart={h.chart} {...CHART_TEXT[h.id]} />
              )}

              {/* Country spotlight — shown immediately after the finding so the
                  reader can connect the global result to a specific country */}
              {countryTs.length > 0 && HYPOTHESIS_VARS[h.id] && (
                <CountrySpotlight
                  countryName={countryName}
                  ts={countryTs}
                  vars={HYPOTHESIS_VARS[h.id]}
                />
              )}

              {/* Statistics and methodology — tucked away for those who want them.
                  The β coefficient, p-value, and n are for researchers; the policymaker
                  has already got the finding above. */}
              <details style={{ marginTop: 12 }}>
                <summary style={{ cursor: "pointer", fontSize: 13, color: "#1a3a5c", fontWeight: 600 }}>
                  See the statistics & methodology
                </summary>
                <div style={{ marginTop: 10, paddingLeft: 12, borderLeft: "3px solid #e0e0e0" }}>
                  {/* β (beta) is the key number — it tells you HOW MUCH the outcome
                      changes per unit of exposure, not just whether a relationship exists. */}
                  <div style={{ display: "flex", gap: 24, marginBottom: 8, fontSize: 14, color: "#555" }}>
                    <span><strong>β</strong> = {h.beta.toFixed(3)}</span>
                    <span><strong>p</strong> = {h.p_value.toFixed(4)}</span>
                    <span><strong>n</strong> = {sampleSize(h)}</span>
                  </div>
                  <p style={{ margin: "0 0 8px", fontSize: 13, color: "#444" }}>{interpret(h)}</p>
                  {h.chart && CHART_TEXT[h.id] && (
                    <DotTable chart={h.chart} x={CHART_TEXT[h.id].x} y={CHART_TEXT[h.id].y} />
                  )}
                  {h.note && (
                    <p style={{ margin: "0 0 8px", fontSize: 12, color: "#888", fontStyle: "italic" }}>
                      {h.note}
                    </p>
                  )}
                  {desc && (
                    <>
                      <p style={{ margin: "8px 0 6px", fontSize: 13, color: "#444", lineHeight: 1.6 }}>
                        <strong>Why this hypothesis?</strong> {desc.why}
                      </p>
                      {desc.limitation && (
                        <p style={{ margin: 0, fontSize: 12, color: "#888", fontStyle: "italic", lineHeight: 1.5 }}>
                          ⚠ Data caveat: {desc.limitation}
                        </p>
                      )}
                    </>
                  )}
                </div>
              </details>
            </div>
          );
        })}
      </div>
    </div>
  );
}
