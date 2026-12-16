/**
 * Panel 5 — ML Futures
 *
 * Forward-looking panel. Shows the two Phase 4 model outputs and UNHCR's latest
 * refugee count for the currently selected country, plus the combined Compound Risk
 * Score:
 *
 *   1. Water Scarcity Score (0–1)
 *      XGBoost Regression — predicts log(freshwater per capita) 5 years
 *      ahead. A score near 1.0 means the model expects severe future water scarcity
 *      given current trends in usage, population, and GRACE groundwater anomalies.
 *
 *   2. Instability Probability (0–1)
 *      XGBoost Binary Classifier — predicts P(FSI score jumps >5 points OR a new
 *      armed conflict begins within 3 years). A score of 0.8 means the model assigns
 *      80% probability to significant political deterioration in the near term.
 *
 *   3. Displacement Score (0–1)
 *      UNHCR's latest count of refugees from the country, on a log scale (0 = none,
 *      1 = the largest count on record). Not a model: none beat "same as last year"
 *      in testing (docs/METHODOLOGY_NOTES.md). null when UNHCR has no count.
 *
 *   4. Compound Risk Score (0–100)
 *      Weighted combination: Scarcity × 30% + Instability × 35% + Displacement × 35%.
 *      Instability and displacement carry slightly more weight because they represent
 *      the fastest-moving, most policy-actionable risks. A missing part is left out
 *      and the other weights scaled up.
 *
 * IMPORTANT — is_trained flag:
 * The FastAPI backend has a synthetic CI fallback that generates plausible-looking
 * scores without real model files. When `is_trained=false`, the API is in this
 * fallback mode and the numbers are illustrative only. A prominent warning banner is
 * shown to communicate this clearly to users. To generate real forecasts, run:
 *   `uv run python src/models/train_all.py`
 * This trains the two models on the Master Panel and saves them to data/models/.
 *
 * TDD note (per TDD contract §"Where strict RED/GREEN TDD is not fully applicable"):
 * UI rendering is excluded from strict RED/GREEN cycles. The useEffect data-fetch
 * pattern and the is_trained warning banner are covered by RTL tests in
 * __tests__/MLFutures.test.tsx. WebGL-dependent rendering is not tested.
 */

import { useEffect, useState } from "react";
import type { CountryPrediction, Driver } from "../api/client";
import { RISK_BANDS } from "../utils/riskColors";
import { api } from "../api/client";

/**
 * How often instability onset actually happened in the training data: about 8% of
 * country-years saw an FSI jump of more than 5 points or a new armed conflict within
 * the following 3 years (printed by train_all.py as "Positive rate"). The instability
 * model is calibrated to this rate, so it is the honest yardstick for any one country. It is an
 * average, not the typical (middle) country, which sits lower: about 6 in 100 today.
 */
const AVERAGE_ONSET_RATE = 0.08;

/**
 * A count of people rounded to two significant figures ("about 340", "about 22,000",
 * "about 6.6 million"). Model predictions are not precise to the person, and a round
 * number says so without a caveat.
 */
function aboutPeople(n: number): string {
  if (n >= 1e6) return `${Number((n / 1e6).toPrecision(2))} million`;
  if (n < 10) return String(Math.round(n));
  return Number(n.toPrecision(2)).toLocaleString("en-US");
}

/**
 * Plain-language name and real-world units for each variable a driver can refer to.
 * Values arrive from the API already in real units (m³, dollars, people, %).
 */
const VARIABLES: Record<string, { label: string; format: (v: number) => string }> = {
  freshwater_percap: {
    label: "Renewable freshwater per person",
    format: v => `${Math.round(v).toLocaleString("en-US")} m³ a year`,
  },
  gdp_pc_ppp: {
    // World Bank GDP per person adjusted for what money buys locally (purchasing
    // power parity), in constant 2021 prices, so countries compare like for like.
    label: "Income per person, adjusted for local prices",
    format: v => `$${Math.round(v).toLocaleString("en-US")}`,
  },
  population: {
    // Labelled as SIZE on purpose: the models use population as a country-size measure
    // (bigger countries have more places where trouble can start), not as crowding.
    // "Population: 128.6 million ▲ raises risk" read as "too crowded" to a first reader.
    label: "Country size (population)",
    format: v => (v >= 1e6 ? `${(v / 1e6).toFixed(1)} million` : Math.round(v).toLocaleString("en-US")),
  },
  basic_water_access_pct: {
    // WHO/UNICEF "basic" drinking water service. Not "safe": the water is not tested.
    label: "Share of people with drinking water from a protected source within a 30-minute round trip",
    format: v => `${Math.round(v)}%`,
  },
  grace_lwe_anomaly_cm: {
    label: "Groundwater and stored water (GRACE satellites, change vs. 2004–2009)",
    format: v => `${v.toFixed(1)} cm`,
  },
  fsi_score: {
    label: "Fragile States Index (0 = stable, 120 = most fragile)",
    format: v => v.toFixed(1),
  },
  refugee_outflow: {
    // UNHCR's count of everyone from this country holding refugee status abroad at the
    // end of the year: a running total, not people leaving that year, and not ordinary
    // emigration. "Refugees who had left the country (latest year)" read as a yearly flow.
    label: "Refugees from this country living abroad (total)",
    format: v => `${Math.round(v).toLocaleString("en-US")} people`,
  },
  ucdp_conflict_binary: {
    label: "Armed conflict in the previous two years",
    format: v => (v > 0 ? "yes" : "no"),
  },
};

/** One line of "Why this score?": direction, what, this country's value vs. typical. */
function DriverLine({ driver }: { driver: Driver }) {
  const variable = VARIABLES[driver.variable] ?? { label: driver.variable, format: String };
  const value = driver.value === null ? "no data" : variable.format(driver.value);
  const typical = driver.typical === null ? "" : ` (typical: ${variable.format(driver.typical)})`;
  const arrow = driver.effect === "raises" ? "▲ raises risk" : "▼ lowers risk";
  return (
    <li style={{ margin: "2px 0" }}>
      <strong style={{ color: driver.effect === "raises" ? "#ad3826" : "#1f6fb2" }}>{arrow}</strong>
      {" — "}
      {variable.label}: {value}
      {typical}
    </li>
  );
}

const MODELS: Array<{
  key: keyof CountryPrediction;
  /** Key of this model in prediction.drivers. */
  driversKey: string;
  label: string;
  method: string;
  predicts: string;
  color: string;
  why: string;
  how: string;
  /** The plain-language verdict. Gets the whole forecast for figures beyond the score. */
  interpret: (score: number, prediction: CountryPrediction) => string;
  /** What the card says when this score is missing. */
  noData: string;
}> = [
  {
    key: "scarcity_score",
    driversKey: "scarcity",
    label: "Water Scarcity Forecast",
    method: "Gradient Boosting Regression",
    predicts: "log(freshwater per capita) 5 years ahead",
    color: "#1565c0",
    why: `Water scarcity is a slow-moving crisis that often isn't visible until it's
      too late — aquifers are depleted silently, rivers are over-allocated for
      decades before they run dry. This model was built to give an early-warning
      signal: given recent trends in freshwater per person, population, income,
      access to drinking water and groundwater (from GRACE satellites), how much renewable
      freshwater will this country have per person in five years?`,
    how: `Trained on every country-year in the GFIP Master Panel with observed freshwater
      data (about 180 countries; AQUASTAT freshwater data currently ends in 2023) using
      Gradient Boosting — a technique that builds hundreds of small decision trees, each
      correcting the errors of the last. Inputs: freshwater per person in each of the
      previous three years and its 5-year average (what is the trend?), population and
      income per person, the share of people with drinking water from a protected
      source nearby, and GRACE groundwater anomalies (is the underground reserve
      declining?). The score places
      the predicted freshwater per person on a scale from the best-supplied (0) to the
      worst-supplied (100) country-years in the data, on a logarithmic scale. It compares
      countries; it is not a probability.`,
    noData: "No data — this country has too little freshwater and population data to forecast.",
    interpret: (s) => {
      const score = `scarcity score ${Math.round(s * 100)} of 100`;
      if (s >= 0.7) return `SEVERE — ${score}. In five years this country is expected to have very little renewable freshwater per person, among the lowest in the world.`;
      if (s >= 0.4) return `TIGHT — ${score}. Freshwater per person is expected to be close to or below the global middle in five years.`;
      return `AMPLE — ${score}. Freshwater per person is expected to remain relatively plentiful in five years.`;
    },
  },
  {
    key: "instability_probability",
    driversKey: "instability",
    label: "Political Instability Forecast",
    method: "XGBoost Binary Classifier",
    predicts: "P(FSI jump >5 pts OR new conflict within 3 years)",
    color: "#b71c1c",
    why: `Political instability and armed conflict cause immense human suffering and are
      extremely costly to reverse. Early warning systems that can flag deteriorating
      conditions before crisis erupts are one of the most valuable tools in
      international development and peace-building. This model asks: given everything
      we know about this country's water stress, economic health, and existing
      fragility, how likely is it to experience significant political deterioration
      or the onset of new armed conflict in the next three years?`,
    how: `Built using XGBoost, a gradient-boosted decision-tree method that can capture
      combined effects (for example, water stress mattering more where incomes are low).
      The model is trained to predict an onset: a jump of more than 5 points in the
      Fragile States Index, OR the start of a new armed conflict (UCDP definition), within
      3 years. Inputs: freshwater per person (previous two years and 3-year average),
      income per person, population, access to drinking water, whether the country was in armed
      conflict in each of the previous two years, and GRACE groundwater anomalies. The
      output is a calibrated probability: across all countries it averages out to how
      often onset really happened. Note that it measures a NEW crisis, so a country already
      deep in conflict can score lower than one at peace but under pressure. How well does it
      work? We replayed history: standing in 2010, 2013, 2016 and 2019 with only the data
      available then, the model forecast every country and was checked against what
      happened next. Given one country that went on to see an onset and one that did not,
      it ranked the first higher about 71% of the time on average (AUC 0.66–0.73).
      Simply ranking countries by their Fragile States Index gets 68%, a gap small enough to
      be chance. It caught some crises (Yemen from 2010, Eritrea and Niger from 2013) and missed
      others, including the Arab Spring, Syria and Myanmar's 2021 coup. Treat it as one signal among several, not a prediction.`,
    noData: "No data — this country has too little data to forecast.",
    interpret: (s) => {
      // This is a real probability, so it is read against how often the event
      // actually happens (AVERAGE_ONSET_RATE), not against fixed cut-offs.
      const chance = `The model puts the chance of a sharp rise in state fragility or a new armed conflict within 3 years at about ${Math.round(s * 100)} in 100 (average: about ${Math.round(AVERAGE_ONSET_RATE * 100)} in 100).`;
      const ratio = s / AVERAGE_ONSET_RATE;
      if (ratio >= 2) return `WELL ABOVE AVERAGE — ${chance}`;
      if (ratio >= 1.25) return `ABOVE AVERAGE — ${chance}`;
      if (ratio >= 0.6) return `CLOSE TO AVERAGE — ${chance}`;
      return `BELOW AVERAGE — ${chance}`;
    },
  },
  {
    key: "migration_score",
    driversKey: "migration",
    label: "Displacement: Refugees Living Abroad",
    method: "UNHCR count (no model)",
    predicts: "UNHCR's latest year-end count of refugees from the country",
    color: "#e65100",
    why: `Forced displacement is one of the most severe humanitarian consequences of
      combined water stress, economic failure, and political violence. According to
      UNHCR, more than 100 million people are forcibly displaced worldwide. Understanding which
      countries are most likely to generate large refugee flows in the coming years
      helps international agencies pre-position resources, and helps destination
      countries plan for arrivals. It is the last link in the chain GFIP investigates:
      water → instability → displacement.`,
    how: `This is UNHCR's own count, not a forecast: everyone from this country holding
      refugee status abroad at the end of the year (a running total, not people leaving
      that year). We tested models that used freshwater, income, population, drinking
      water, armed conflict and state fragility to forecast this count one, three and
      five years ahead. None beat the simplest guess, "the same as last year": refugee
      numbers are driven by wars and persecution that this kind of yearly data cannot
      foresee. So the most honest figure is the latest count. The bar places it on a log
      scale from none (0) to the largest count on record (100).`,
    noData: "No data — UNHCR has no count of refugees from this country.",
    interpret: (s, p) => {
      // The score is a position on a log scale, so "34 of 100" can be a few hundred
      // people. Say the number of people and compare it with the typical country, as
      // the instability card does with its probability. Refugee counts are extremely
      // skewed (most countries: hundreds; a few: millions), hence the wide bands.
      if (p.refugees_abroad == null || p.refugees_year == null || !p.typical_refugees) {
        return `Displacement score ${Math.round(s * 100)} of 100.`;
      }
      const people = `UNHCR counted about ${aboutPeople(p.refugees_abroad)} people from this country living abroad as refugees at the end of ${p.refugees_year} (typical country: about ${aboutPeople(p.typical_refugees)}).`;
      const ratio = p.refugees_abroad / p.typical_refugees;
      if (ratio >= 10) return `WELL ABOVE TYPICAL — ${people}`;
      if (ratio >= 2) return `ABOVE TYPICAL — ${people}`;
      if (ratio >= 0.5) return `CLOSE TO TYPICAL — ${people}`;
      return `BELOW TYPICAL — ${people}`;
    },
  },
];

/**
 * ScoreBar — horizontal progress-bar visualisation for a normalised score (0–1).
 *
 * Renders a coloured fill proportional to `value` against a grey track. The CSS
 * transition gives a smooth animation when the value changes (e.g. when the user
 * selects a new country), which helps the reader perceive the change rather than
 * just seeing a new static bar.
 *
 * @param props.value - Score in the range [0, 1]. 0 = bar is empty; 1 = bar is full.
 * @param props.color - CSS colour string for the filled portion, e.g. "#1565c0".
 */
function ScoreBar({ value, color, label }: { value: number; color: string; label: string }) {
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(value * 100)}
      style={{ background: "var(--water-soft)", borderRadius: 999, height: 8, margin: "10px 0 14px" }}
    >
      <div
        style={{
          width: `${Math.round(value * 100)}%`,
          background: color,
          height: "100%",
          borderRadius: 999,
          transition: "width 0.4s ease",
        }}
      />
    </div>
  );
}

/**
 * MLFutures component — ML predictions panel for the selected country.
 *
 * @param props.iso3 - ISO 3166-1 alpha-3 country code for the country to predict,
 *   e.g. "SDN" for Sudan. Changing this prop triggers a new API request. The
 *   `cancelled` flag in the useEffect cleanup ensures stale responses from a
 *   previous country do not overwrite the current country's data.
 *   App.tsx keys this component on `iso3`, so each new country starts with fresh state.
 */
export default function MLFutures({ iso3 }: { iso3: string }) {
  const [prediction, setPrediction] = useState<CountryPrediction | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    // `cancelled` is a boolean flag set to true in the cleanup function (the
    // function returned from useEffect). React calls the cleanup when the component
    // unmounts OR when the iso3 prop changes before the previous fetch resolves.
    //
    // Without this pattern, selecting Country A then quickly selecting Country B
    // could result in B's render being overwritten by A's late-arriving response.
    // The flag is cheaper and more reliable than AbortController for this use case.
    //
    // There is no need to reset `loading` or `error` here: App.tsx keys this
    // component on the country code, so choosing a new country remounts it with
    // fresh state (loading = true, error = null). Resetting state inside the
    // effect would cost an extra render, which the React lint rule flags.
    let cancelled = false;
    api
      .predictCountry(iso3)
      .then(data => {
        if (!cancelled) {
          setPrediction(data);
          setLoading(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setError("Could not load predictions.");
          setLoading(false);
        }
      });
    return () => {
      // Mark any in-flight request as stale. The fetch itself is not aborted
      // (the network request completes), but its result is silently discarded.
      cancelled = true;
    };
  }, [iso3]);

  const band = prediction
    ? [...RISK_BANDS].reverse().find(b => prediction.compound_risk_score >= b.min) ?? RISK_BANDS[0]
    : null;

  return (
    <div style={{ maxWidth: 860 }}>
      <p className="eyebrow">Risk forecast</p>
      <h2 style={{ fontSize: 40, marginBottom: 12 }}>{prediction?.country_name ?? iso3}</h2>
      <p className="lede">
        Two models each answer one question about this country's near-term future, and a
        third card shows how many of its people already live abroad as refugees. The
        forecasts are <em>risk signals</em>, not predictions that something will happen: the
        models learned which patterns came before past crises, and check whether those
        patterns are present in the latest data.
      </p>

      {loading && <p>Loading predictions…</p>}
      {error && <p style={{ color: "#ad3826" }}>{error}</p>}

      {prediction && (
        <>
          {/* is_trained warning banner — shown when the API is in synthetic CI fallback mode.
              The FastAPI backend can run without real model files, but in that mode it
              returns deterministic synthetic scores (seeded by iso3 hash) that are designed
              to look plausible for CI purposes only. They are NOT real predictions.
              The `role="alert"` attribute ensures screen readers announce this to
              accessibility users — it is the most important thing on the page when present. */}
          {!prediction.is_trained && (
            <div
              role="alert"
              style={{
                background: "#fff3e0",
                border: "1px solid #ff9800",
                borderRadius: 6,
                padding: "8px 12px",
                marginBottom: 16,
                fontSize: 13,
                color: "#8a3b00",
              }}
            >
              Synthetic data — models not yet trained on real Master Panel. Run{" "}
              <code>uv run python src/models/train_all.py</code> to generate real forecasts.
            </div>
          )}

          {/* Summary: the compound score, its band on the map, and the data year. */}
          <div
            aria-label="Compound Risk Score"
            className="card"
            style={{ padding: "24px 28px", margin: "8px 0 28px", display: "flex", gap: 32, alignItems: "center", flexWrap: "wrap" }}
          >
            <div>
              <div style={{ font: "600 64px/1 var(--serif)", color: "var(--ink)" }}>
                {prediction.compound_risk_score.toFixed(1)}
              </div>
              {band && (
                <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 10, fontWeight: 600, color: "var(--ink)" }}>
                  <span className="swatch" style={{ background: band.hex }} />
                  {band.label} on the risk map
                </div>
              )}
            </div>
            <div style={{ flex: 1, minWidth: 260, fontSize: 14, color: "var(--text)" }}>
              <strong>Compound Risk Score (0–100)</strong> · based on data through {prediction.year - 1}.
              <div className="caption" style={{ marginTop: 6 }}>
                Combines the three parts below. The data sources publish one to three years
                late, so the score reflects the latest year available. Bands are for comparing
                countries, not validated alarm thresholds.
              </div>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 20, marginBottom: 28 }}>
            {MODELS.map(m => {
              const raw = prediction[m.key];
              // A missing score is "no data", never zero: an empty bar would read as
              // "no risk", so the card shows no bar and says so instead.
              const score = typeof raw === "number" ? raw : null;
              return (
                <section key={m.key} className="card" style={{ padding: "22px 26px" }}>
                  <h3 style={{ marginBottom: 2 }}>{m.label}</h3>
                  {score !== null && <ScoreBar value={score} color="var(--water)" label={m.label} />}
                  {/* Plain-language verdict — the so-what, shown immediately after the bar */}
                  <p style={{ margin: "0 0 16px", fontSize: 16, color: "var(--ink)", lineHeight: 1.6 }}>
                    {score !== null ? m.interpret(score, prediction) : m.noData}
                  </p>
                  {/* "Why this score?" — the inputs that moved this country's prediction
                      most, measured against the typical country today (SHAP values). */}
                  {prediction.drivers?.[m.driversKey] && (
                    <div style={{ fontSize: 14, margin: "0 0 14px", padding: "14px 16px", background: "var(--page)", borderRadius: 8 }}>
                      <strong style={{ color: "var(--ink)" }}>Why this score?</strong>{" "}
                      <span className="caption">
                        The inputs that moved this country's score most, compared with the
                        typical country today. These are patterns the model learned from past
                        data, not proven causes.
                      </span>
                      <ul style={{ margin: "8px 0 0", paddingLeft: 20, lineHeight: 1.7 }}>
                        {prediction.drivers[m.driversKey].map(d => (
                          <DriverLine key={d.variable} driver={d} />
                        ))}
                      </ul>
                    </div>
                  )}
                  {/* Method and technical detail — for researchers, tucked away */}
                  <details style={{ fontSize: 14 }}>
                    <summary style={{ cursor: "pointer", color: "var(--water)", fontWeight: 600 }}>
                      How was this made?
                    </summary>
                    <div style={{ marginTop: 10, paddingLeft: 14, borderLeft: "3px solid var(--line)" }}>
                      <p className="caption" style={{ margin: "0 0 8px" }}>
                        <strong>Method:</strong> {m.method} · <strong>Output:</strong> {m.predicts}
                      </p>
                      <p style={{ margin: "0 0 8px", lineHeight: 1.6 }}>
                        <strong>Why we built it:</strong> {m.why}
                      </p>
                      <p style={{ margin: 0, lineHeight: 1.6 }}>
                        <strong>How it works:</strong> {m.how}
                      </p>
                    </div>
                  </details>
                </section>
              );
            })}
          </div>

          <div className="card" style={{ padding: "22px 26px", boxShadow: "none", background: "transparent" }}>
            <h3>How the Compound Risk Score is built</h3>
            <p style={{ fontFamily: "var(--mono)", fontSize: 14, color: "var(--ink)" }}>
              CRS = 100 × (0.30 × Scarcity + 0.35 × Instability + 0.35 × Displacement)
            </p>
            <p className="caption" style={{ margin: 0, fontSize: 14 }}>
              Each component runs from 0 to 1 before combining. Instability and displacement
              carry slightly more weight because they move fastest and matter most for
              near-term response. Because instability is a true probability (most countries are
              well under 0.2), in practice it moves the compound score less than its weight
              suggests. If a part has no data, it is left out and the other weights are scaled
              up to add to 100%.
            </p>
          </div>
        </>
      )}
    </div>
  );
}
