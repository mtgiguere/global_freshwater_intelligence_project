/**
 * App — Root React component for the GFIP Dashboard.
 *
 * Defines the overall dashboard layout (top navigation bar with CountrySearch, tab
 * bar with four panel buttons, main content area) and manages the single piece of
 * shared state: `selectedIso3` (the ISO3 alpha-3 code of the currently focused
 * country, defaulting to "AFG"). All four panels receive `selectedIso3` as a prop
 * and re-render when it changes.
 *
 * STATE ARCHITECTURE
 * A deliberate design decision: there is only ONE piece of global state — which
 * country the user has selected. Everything else (risk data, time series, predictions)
 * is fetched by the individual panels when they mount or when `selectedIso3` changes.
 * This keeps the root component simple and avoids a global state manager (Redux,
 * Zustand) for what is essentially a single-select interface.
 *
 * SHARED DATA (allCountries)
 * The global risk list (GET /api/v1/global/risk) is loaded once here and passed to
 * CountrySearch for the autocomplete. GlobalWaterAtlas also fetches the same endpoint
 * independently (for the globe colours) — this is a small, intentional duplication
 * that keeps panels self-contained. Both requests are served from the browser cache
 * after the first one completes.
 *
 * PANELS
 * Each panel corresponds to a phase or result type of the GFIP project:
 *   - GlobalWaterAtlas: globe with CRS colours (Phase 5 / Phase 4 ML scores)
 *   - OutcomesExplorer: H1–H7 regression results (Phase 3)
 *   - CountryDeepDive: historical time-series charts (Phase 1 Master Panel)
 *   - MLFutures: per-country ML predictions (Phase 4 models)
 *
 * The goal: a UN analyst, a journalist, or a curious citizen can open this and
 * immediately understand the relationship between water and human welfare without
 * reading a single line of code.
 */

import { useState, useEffect, Component } from "react";
import type { ReactNode } from "react";
import GlobalWaterAtlas from "./panels/GlobalWaterAtlas";
import OutcomesExplorer from "./panels/OutcomesExplorer";
import CountryDeepDive from "./panels/CountryDeepDive";
import MLFutures from "./panels/MLFutures";
import CountrySearch from "./components/CountrySearch";
import { api } from "./api/client";
import type { CountryRisk } from "./api/client";

/**
 * PanelErrorBoundary — catches runtime errors inside a dashboard panel so that
 * one broken panel shows an error message rather than blanking the entire app.
 *
 * React error boundaries must be class components (hooks cannot catch render
 * errors). When a child component throws during render or in a lifecycle method,
 * getDerivedStateFromError sets `hasError=true` and the fallback UI is shown
 * instead of the crashed child.
 */
class PanelErrorBoundary extends Component<
  { children: ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: ReactNode }) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error.message };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div style={{ padding: 32, color: "#c62828", fontFamily: "monospace", fontSize: 14 }}>
          <strong>Panel error:</strong> {this.state.message}
          <br />
          <span style={{ color: "#555", fontSize: 12 }}>
            Open the browser console (F12) for the full stack trace.
          </span>
        </div>
      );
    }
    return this.props.children;
  }
}

type Panel = "atlas" | "outcomes" | "country" | "futures";

/**
 * Shareable links: the address bar names the panel and country, e.g.
 * …/#forecast/EGY opens Egypt's forecast. Lets anyone send a link straight to
 * the view they mean.
 */
const LINK_NAMES: Record<Panel, string> = {
  atlas: "map",
  outcomes: "findings",
  country: "country",
  futures: "forecast",
};

function readLink(): { panel: Panel; iso3: string } {
  const [name, iso3] = window.location.hash.replace(/^#/, "").split("/");
  const panel = (Object.keys(LINK_NAMES) as Panel[]).find(p => LINK_NAMES[p] === name);
  return { panel: panel ?? "atlas", iso3: iso3?.toUpperCase() || "AFG" };
}

const NAV: { id: Panel; label: string }[] = [
  { id: "atlas", label: "Risk map" },
  { id: "outcomes", label: "What we found" },
  { id: "country", label: "Country history" },
  { id: "futures", label: "Forecast" },
];

/**
 * App component — dashboard shell.
 *
 * Renders the navigation header and routes between panels based on the `active`
 * state. The `country` (selectedIso3) state is shared downward to CountryDeepDive
 * and MLFutures via props; selecting a country in CountrySearch or clicking on the
 * globe both update it.
 */
export default function App() {
  /** Currently active panel tab — determines which panel is rendered in `<main>`. */
  const [active, setActive] = useState<Panel>(() => readLink().panel);
  /** ISO3 code of the currently selected country; drives CountryDeepDive and MLFutures. */
  const [country, setCountry] = useState<string>(() => readLink().iso3);
  /** Full country risk list, loaded once for the CountrySearch autocomplete. */
  const [allCountries, setAllCountries] = useState<CountryRisk[]>([]);

  // Keep the address bar in step with what the reader is looking at.
  useEffect(() => {
    const link = active === "atlas" ? "#map" : `#${LINK_NAMES[active]}/${country}`;
    if (window.location.hash !== link) window.history.replaceState(null, "", link);
  }, [active, country]);

  // Load the country list once on mount for the CountrySearch autocomplete dropdown.
  // If the API is unavailable (e.g. network error, Render cold start), CountrySearch
  // degrades gracefully — it shows an empty dropdown rather than crashing.
  useEffect(() => {
    api.globalRisk().then(setAllCountries).catch(() => {/* search degrades gracefully to empty */});
  }, []);

  return (
    <div>
      <header className="site-header">
        <div className="container">
          <a
            className="brand"
            href="#map"
            onClick={e => { e.preventDefault(); setActive("atlas"); }}
          >
            {/* A single water drop: the project's mark. */}
            <svg width="22" height="28" viewBox="0 0 22 28" aria-hidden="true">
              <path d="M11 1C11 1 2 12.5 2 18.5a9 9 0 0 0 18 0C20 12.5 11 1 11 1z" fill="#7fb8e6" />
              <path d="M6.5 18.5a4.5 4.5 0 0 0 4.5 4.5" stroke="#fff" strokeWidth="1.6" fill="none" strokeLinecap="round" opacity="0.8" />
            </svg>
            <span>
              <div className="brand-name">Global Freshwater Intelligence Project</div>
              <div className="brand-sub">Water · Stability · Human welfare</div>
            </span>
          </a>
          <nav className="tabs" aria-label="Sections">
            {NAV.map(({ id, label }) => (
              <button
                key={id}
                className="tab"
                aria-current={active === id ? "page" : undefined}
                onClick={() => setActive(id)}
              >
                {label}
              </button>
            ))}
          </nav>
          <CountrySearch
            countries={allCountries}
            onSelect={iso3 => { setCountry(iso3); setActive("country"); }}
          />
        </div>
      </header>
      {/* Data currency notice — sources like FSI, UCDP, and World Bank publish
          with a 12–18 month lag. This sets honest expectations so readers don't
          take missing 2025–2026 events as a gap in the project. */}
      <div className="notice">
        <div className="container">
          <strong>Data through 2024.</strong> The source datasets (FSI, UCDP, World Bank,
          AQUASTAT) publish 12–18 months late, so 2025 and 2026 events are not yet in any
          public dataset.
        </div>
      </div>
      <main>
        <PanelErrorBoundary>
          {active === "atlas" && (
            <GlobalWaterAtlas
              onCountrySelect={setCountry}
              onNavigate={(panel) => setActive(panel)}
            />
          )}
          {active !== "atlas" && (
            <div className="container page">
              {active === "outcomes" && <OutcomesExplorer iso3={country} />}
              {active === "country" && <CountryDeepDive key={country} iso3={country} />}
              {active === "futures" && <MLFutures key={country} iso3={country} />}
            </div>
          )}
        </PanelErrorBoundary>
      </main>
      <footer className="site-footer">
        <div className="container">
          <p>
            <strong>Open science.</strong> Every number here can be traced and rerun: the data
            pipeline, statistical tests, models and this site are public on{" "}
            <a href="https://github.com/mtgiguere/global_freshwater_intelligence_project">GitHub</a>.
          </p>
          <p>
            Sources: FAO AQUASTAT, World Bank, NASA GRACE, Fund for Peace (FSI), UCDP, ACLED,
            UNODC, WHO, UNHCR, UN DESA. Forecasts are risk signals for comparison, not
            predictions of events. GFIP is an independent project, not an official UN product.
          </p>
        </div>
      </footer>
    </div>
  );
}
