# Global Freshwater Intelligence Project

> **Water is not just an environmental metric.**
> This project treats freshwater as a root-cause variable that drives economic performance,
> government stability, conflict, migration, and human longevity — and builds the data
> infrastructure, statistical models, and predictive tools to show that at global scale.

**Live dashboard → https://mtgiguere.github.io/global_freshwater_intelligence_project/**

235 countries · 1946–2026 · 252 Python tests · 88 frontend tests · 95.0% coverage

---

## What you can do with it

Open the dashboard and you can:

- **See the world's water risk at a glance** — an interactive map where every country is coloured by its Compound Risk Score (CRS), a 0–100 index combining water scarcity, political instability risk, and how many people already live abroad as refugees.
- **Click any country** to see its score, then jump directly to its historical data or ML-generated forecast.
- **Explore the science** — seven rigorously tested hypotheses (H1–H7) testing how water relates to GDP, life expectancy, conflict, and migration, including the ones the data did not support. Plain-language findings plus the regression statistics for researchers.
- **See forward-looking forecasts** — two ML models forecasting each country's water scarcity and political instability, next to UNHCR's latest refugee count. We tested models for displacement too; none beat "the same as last year", so the site shows the count itself.

No login required. No installation. Just open the link.

---

## Key Findings

Seven hypotheses tested using two-way fixed effects panel regression across up to 10,000 country-year observations. These are associations, not proof of cause.

**Read H1, H2, H3 and H5 with care.** Their water measure, renewable freshwater per person, uses a long-term average water supply that is fixed for each country. Within a country it changes only because population changes, so these four measure **population growth on a fixed water supply**, not changes in water itself. Testing water directly, with rainfall and drought shocks, is the next step.

| # | Finding | β | p |
|---|---------|---|---|
| H1 | Where water per person fell faster (population grew faster), **income per person fell behind**: halving water per person goes with roughly 20% lower income per person (adjusted for local prices, from 1990). Part of this is arithmetic, since both divide by population | +0.314 | 0.012 |
| H2 | Halving water per person (through population growth) goes with a Fragile States Index about **8 points higher** (more fragile) | −11.06 | 0.004 |
| H3 | Less water per person, slightly more armed conflict — **not statistically significant** | −0.049 | 0.082 |
| H4 | Each percentage point of people with drinking water from a protected source within a 30-minute round trip goes with **0.18 more years of life expectancy**. An association: water access arrives alongside better health care and incomes | +0.184 | <0.001 |
| H4b | Each percentage point of drinking water access goes with **1.8 fewer child deaths per 1,000 live births** (again an association, not water alone) | −1.796 | <0.001 |
| H5 | Less water per person, more refugees living abroad — **not statistically significant**; UNHCR data is limited | −0.898 | 0.135 |
| H6 | More drinking water access, slightly lower inequality (Gini) — **not statistically significant**; Gini data is sparse | −0.053 | 0.438 |
| H7 | **Not supported.** We expected countries losing stored water faster (GRACE satellites) to end up poorer than countries that started equally rich. The data leans the other way: each extra centimetre lost a year goes with about 3% higher later income. The measure includes melting ice, and the size of the pattern depends heavily on which countries are included | −0.030 | 0.037 |

Full methodology and data caveats are on the dashboard's "What we found" page.

---

## Scope — One Angle on a Bigger Question

GFIP looks at **one** pressure on a nation's stability: **freshwater**. It is not the
only one, and we know it.

Any resource a country depends on can become a pressure point if it runs short or loses
its value, whether nature supplies it or people make it:

- **Wealth that pays for water.** Qatar, Kuwait and the UAE have almost no natural
  freshwater, yet they are water-secure today. They desalinate seawater, paid for by oil
  and gas. If those revenues shrink as the world moves to renewables, that security, and
  the cheap water and energy their citizens are used to, could come under strain.
  Water is still the issue, but the risk comes from outside water.
- **Other critical bottlenecks.** Taiwan and advanced microchips, a handful of countries
  and critical minerals, global grain exporters and food: a country rich in something
  the world needs is stable partly *because* of it, and exposed if that changes.
- **Talk and narratives.** News and political rhetoric, such as Egypt's warnings over
  Ethiopia's Nile dam or the 2025 suspension of the Indus Waters Treaty, can both raise
  tension and signal it early. GFIP's models read no news.

Following every one of these would be a different and much larger project. GFIP stays
deliberately with water. Treat its forecasts as one lens among several, not a complete
picture of a country's future.

---

## Dashboard Panels

| Panel | What it shows |
|-------|--------------|
| **Global Water Atlas** | Interactive world map. Countries coloured by Compound Risk Score. Point at a country for its score, click it to open its data, or show every country as a table. |
| **Global Outcomes Explorer** | The H1–H7 hypothesis results — global findings, a chart of the data behind each one (its line has the published slope), plus a "Country Spotlight" showing where the selected country sits on each relationship. |
| **Country Deep Dive** | Historical time-series charts for the selected country: freshwater per capita, GDP, life expectancy, FSI fragility score. Sharp jumps are ringed and named with a conflict or worldwide crisis at the same time. |
| **Risk Forecast (ML Futures)** | Water Scarcity Forecast and Political Instability Forecast (ML models), UNHCR's latest count of refugees abroad, and the combined Compound Risk Score. |

---

## Project Status

```
Phase 1  ✓  Data Engineering    — Master Panel: 14,931 rows × 36 cols, 235 countries, 1946–2026
Phase 2  ✓  EDA                 — notebooks/01_eda.ipynb
Phase 3  ✓  Hypothesis Testing  — H1, H2, H4, H4b significant; H3, H5, H6 not; H7 opposite of expected (R, analysis/)
Phase 4  ✓  ML Modelling        — XGBoost (instability and scarcity) + UNHCR refugee count + Compound Risk Score
Phase 5  ✓  Dashboard           — React 19 + Deck.gl + Recharts, deployed to GitHub Pages
```

---

## Developer Setup

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- Node 18+

### Run locally

```bash
# 1. Install Python dependencies
uv sync --group dev

# 2. Run tests
uv run pytest
uv run ruff check .

# 3. Train the ML models (requires data/processed/master_panel.parquet)
#    Sets PYTHONPATH so src.api is importable — needed on Windows PowerShell
$env:PYTHONPATH = "."; python src/models/train_all.py   # PowerShell
PYTHONPATH=. python src/models/train_all.py             # bash/zsh

# 4. Start the API (port 8000)
python -m uvicorn src.api.main:app --reload --port 8000

# 5. Start the dashboard (port 5173)
cd dashboard
npm install
npm run dev       # → http://localhost:5173
npm test          # Vitest + React Testing Library
```

> **Note on `uv` availability:** If `uv` is not on your PATH, activate the `.venv`
> environment directly (`source .venv/bin/activate` or `.venv\Scripts\Activate.ps1`)
> and use `python` directly.

### Update the static data files

The dashboard reads pre-generated JSON files from `dashboard/public/data/`.
Regenerate them whenever the Master Panel or trained models change:

```bash
# PowerShell
$env:PYTHONPATH = "."; python scripts/generate_static.py

# bash/zsh
PYTHONPATH=. python scripts/generate_static.py
```

Then commit the updated files and push — GitHub Actions redeploys automatically.

---

## Deployment

The dashboard is deployed as a **fully static site** on GitHub Pages — no backend
required at runtime. All API responses are pre-generated as JSON files.

### GitHub Pages (live)

Deployed automatically on every push to `main` via `.github/workflows/deploy-pages.yml`.

**One-time setup** (already done for this repo):
1. GitHub → Settings → Pages → Source → **GitHub Actions**
2. Push to `main` — the workflow builds the React app and deploys

Live URL: `https://mtgiguere.github.io/global_freshwater_intelligence_project/`

### Custom domain

To serve from a custom domain (e.g. `gfip.yourorg.org`):
1. Add a `dashboard/public/CNAME` file containing just the domain
2. Remove or clear the `VITE_BASE_PATH` env var in the deploy workflow
3. Configure the domain in GitHub Settings → Pages

### Live API (future)

If you want real-time predictions or a live data feed:

1. Deploy `src/api/` to [Render](https://render.com), [Railway](https://railway.app), or [Fly.io](https://fly.io)
2. Set `VITE_API_URL=https://your-api.onrender.com` in the Vercel/GitHub Actions build env
3. Schedule a Lambda or GitHub Actions cron to re-run the pipeline and `train_all.py`
   when new source data is available (AQUASTAT updates annually, World Bank quarterly)

The FastAPI backend is production-ready and the frontend switches modes via a single
env var — no code changes needed.

---

## Repository Structure

```
gfip/
  data/
    raw/          # Immutable original downloads (gitignored — use S3/DVC)
    interim/      # Cleaned individual source datasets
    processed/    # master_panel.parquet (gitignored)
    models/       # Trained .joblib files (gitignored — generated by train_all.py)
    external/     # Shapefiles, lookup tables
  analysis/       # R — Phase 3 hypothesis testing (H1–H7)
  docs/
    TDD_CONTRACT.md        # Engineering guardrails
    METHODOLOGY_NOTES.md   # Data limitations (seasonal aridity)
    GFIP_Master_Documentation_v1.0.docx
  notebooks/      # Jupyter EDA (Phase 2)
  scripts/
    generate_static.py   # Pre-generates JSON for GitHub Pages deployment
  src/
    ingest/       # One module per data source (Phase 1)
    pipeline/     # master_panel.py + validate.py (Phase 1)
    models/       # ML training + evaluation (Phase 4) + train_all.py
    api/          # FastAPI application (Phase 4–5)
  dashboard/      # React 19 + TypeScript frontend (Phase 5)
    public/data/  # Pre-generated static JSON (committed, served by GitHub Pages)
  tests/          # Mirrors src/ — one test file per source module
  .github/
    workflows/
      ci.yml            # Lint + security + coverage gates (every PR)
      deploy-pages.yml  # Static build + GitHub Pages deploy (every push to main)
```

---

## Data Sources

All data is standardised to ISO 3166-1 alpha-3 country codes; money is in constant 2021 international dollars, adjusted for local prices.
The Master Panel joins all sources on `[iso3, year]` using an outer join (so no country
is dropped for missing a single source).

| Source | Organisation | Coverage |
|--------|-------------|---------|
| AQUASTAT | FAO | Freshwater resources, withdrawal by sector |
| GRACE/GRACE-FO | NASA | Terrestrial water storage anomalies (groundwater proxy) |
| World Bank Open Data | World Bank | Income per person (adjusted for local prices), Gini, farming share of GDP, drinking water access |
| Fragile States Index | Fund for Peace | State fragility (12 indicators) |
| UCDP | Uppsala University | Armed conflict (≥25 battle deaths/year) |
| UNODC | UN | Homicide rates |
| GHDx | IHME / WHO | Life expectancy, under-5 mortality, disease burden |
| UNHCR | UNHCR / IOM | Refugee outflow, IDPs, asylum applications |
| UN DESA | United Nations | Population (total, urban, rural) |

---

## Engineering Standards

Strict TDD and CI/CD from day one. Read [`docs/TDD_CONTRACT.md`](docs/TDD_CONTRACT.md)
before writing any `src/` code. It covers the one-test-at-a-time discipline, JIT,
test red flags, and the pre-commit checklist.

### CI Gates (every pull request)

| Gate | Tool | Threshold |
|------|------|-----------|
| Linting | Ruff | Zero violations |
| Vulnerability scan | pip-audit | No known CVEs |
| Test coverage | pytest-cov | ≥ 90% |

### Commit convention

Describe the behaviour added or fixed, not the code written:
- `add: aquastat ingest validates iso3 codes before joining` — good
- `fix: global_risk returns per-country latest FSI year, not global max` — good
- `add: implement parse_aquastat()` — bad (describes code, not behaviour)

---

*Built for curiosity. Engineered for longevity.*
