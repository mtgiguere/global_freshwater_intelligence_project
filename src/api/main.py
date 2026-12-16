"""GFIP FastAPI application — the complete backend for the React dashboard.

This module is the central server for the Global Freshwater Intelligence Project.
It exposes all data and analytical results as a REST API consumed by the React
dashboard (dashboard/src/). It is deployed on Render; the frontend is on Vercel.

What this API does
------------------
It serves three categories of data:

1. Master Panel data — the 15,156-row x 37-column dataset built in Phase 1,
   covering 236 countries from 1946-2026. If the parquet file is not present
   (it is gitignored; it only exists after running the Phase 1 pipeline locally
   or downloading from S3), all endpoints fall back gracefully to hardcoded
   synthetic data so that the dashboard still renders in CI and on fresh clones.

2. Phase 3 hypothesis results — the statistical findings, supported or not, from the R
   analysis in analysis/. Results are hardcoded here because Phase 5 does not
   yet have a database layer; a future version will load these from a database
   populated by the R pipeline.

3. Phase 4 ML predictions — forward projections for each country from the two
   machine learning models (XGBoost instability, XGBoost scarcity), UNHCR's latest
   refugee count (displacement: no model beat "same as last year") and the Compound
   Risk Score that combines them. If
   the trained model files are not present (run `uv run python src/models/train_all.py`
   to produce them), the endpoint returns synthetic data with `is_trained=False`
   so the dashboard can display an appropriate warning to the user.

Endpoints
---------
GET /health
    Liveness probe. Returns {"status": "ok", "version": "1.0.0"}.

GET /api/v1/global/risk
    Compound Risk Score for every country, most recent year available.
    Used by the GlobalWaterAtlas panel to colour the Deck.gl globe.

GET /api/v1/country/{iso3}
    Full historical time series for one country (all available years).
    Used by the CountryDeepDive panel to plot trends over time.

GET /api/v1/hypotheses
    All H1-H7 Phase 3 statistical results (effect sizes, p-values, n).
    Used by the OutcomesExplorer and HypothesisDetail panels.

GET /api/v1/predict/{iso3}
    Predictions for one country (scarcity, instability, displacement,
    and the composite Compound Risk Score). Used by the MLFutures panel.

Run locally:
    uv run uvicorn src.api.main:app --reload --port 8000
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pycountry
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    CountryDetail,
    CountryPrediction,
    CountryRisk,
    FindingChart,
    HealthResponse,
    HypothesisResult,
    TimeSeriesPoint,
)
from src.models.explain import VARIABLE_SOURCES, describe_drivers, explain_prediction
from src.models.features import CORE_INPUTS, trim_to_forecast_year
from src.pipeline.events import label_jumps
from src.pipeline.finding_charts import finding_charts

app = FastAPI(
    title="GFIP API",
    description="Global Freshwater Intelligence Project — data and predictions API",
    version="1.0.0",
)

# ALLOWED_ORIGINS env var controls CORS in production.
# Set it on Render to your Vercel URL, e.g. "https://gfip.vercel.app"
# Multiple origins: comma-separated, e.g. "https://gfip.vercel.app,http://localhost:5173"
# Defaults to "*" for local development and CI.
_ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

# CORS (Cross-Origin Resource Sharing) is a browser security mechanism that
# prevents JavaScript on one domain from making HTTP requests to a different domain
# unless the server explicitly permits it. Our React app is hosted on Vercel
# (e.g. https://gfip.vercel.app) while the API is on Render (e.g. https://gfip-api.onrender.com).
# Without this middleware the browser would block every API call from the dashboard.
# In production, set ALLOWED_ORIGINS to the exact Vercel URL so we do not
# accidentally expose the API to other origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["GET"],
    allow_headers=["*"],
)

_PANEL_PATH = Path(__file__).parents[2] / "data" / "processed" / "master_panel.parquet"
_CONFLICT_EVENTS_PATH = Path(__file__).parents[2] / "data" / "processed" / "conflict_events.parquet"
_MODELS_DIR = Path(__file__).parents[2] / "data" / "models"

# ---------------------------------------------------------------------------
# Phase 3 statistical results — hardcoded from the R analysis in analysis/
# ---------------------------------------------------------------------------
# These are the confirmed findings from the seven hypothesis tests run in R
# using OLS regression with country and year fixed effects on the Master Panel.
#
# Each `beta` value is the OLS coefficient estimate — the slope of the regression
# line between the exposure variable and the outcome variable, holding other
# factors constant. Interpreting beta:
#   - Positive beta: higher freshwater (or water access) is associated with a
#     higher value of the outcome (e.g. higher GDP per capita).
#   - Negative beta: higher freshwater is associated with a lower value of the
#     outcome (e.g. lower FSI fragility score, which is good — lower = more stable).
#
# IMPORTANT — what H1, H2, H3 and H5 actually measure. AQUASTAT's renewable
# freshwater is a long-term average: fixed for each country. With country fixed
# effects, the only variation left in log(freshwater per person) is
# -log(population). So these four test POPULATION GROWTH on a fixed water supply,
# not changes in water itself (within-country correlation of the two: -1.000).
# For H1 part of the effect is mechanical: GDP per capita also divides by
# population. A proper test of changing water (rainfall/drought shocks, e.g. SPEI)
# is on the todo list; see docs/METHODOLOGY_NOTES.md.
#
# Values are hardcoded here because Phase 5 does not yet have a database.
# A future version will query a database populated by a scheduled R pipeline run.
# The R analysis that produces these numbers lives in analysis/tests/testthat/test_h*.R
# (H1-H6 are also in analysis/R/results_table.R).
#
# Last re-run December 2026, after income switched to the series adjusted for local
# prices (available from 1990, so H1 lost its pre-1990 years), drinking water
# switched to the "basic" measure nearly every country reports, and H7 adopted the
# country-robust standard errors every other hypothesis uses. H1, H2, H3 and H5 were
# re-run again when water switched from internal-only to FAO's total renewable water
# (rivers flowing in now count). Before-and-after numbers: docs/METHODOLOGY_NOTES.md.
_HYPOTHESIS_RESULTS = [
    HypothesisResult(
        id="H1",
        label="Less water per person (population growth) → GDP per capita",
        exposure="log_freshwater_percap",
        outcome="log_gdp_pc_ppp",
        beta=0.3527,
        p_value=0.0032,
        n_obs=5894,
        confirmed=True,
    ),
    HypothesisResult(
        id="H2",
        label="Less water per person (population growth) → State fragility",
        exposure="log_freshwater_percap",
        outcome="fsi_score",
        beta=-8.418,
        p_value=0.022,
        n_obs=3081,
        confirmed=True,
    ),
    HypothesisResult(
        id="H3",
        label="Less water per person (population growth) → Conflict probability",
        exposure="log_freshwater_percap",
        outcome="ucdp_conflict_binary",
        beta=-0.051,
        p_value=0.074,
        n_obs=10632,
        confirmed=False,
        note="Right direction but not significant (p=0.07)",
    ),
    HypothesisResult(
        id="H4",
        label="Drinking water access → Life expectancy",
        exposure="basic_water_access_pct",
        outcome="life_expectancy",
        beta=0.184,
        p_value=4.7e-10,
        n_obs=4770,
        confirmed=True,
    ),
    HypothesisResult(
        id="H4b",
        label="Drinking water access → Under-5 mortality",
        exposure="basic_water_access_pct",
        outcome="u5mr",
        beta=-1.796,
        p_value=2.4e-19,
        n_obs=4538,
        confirmed=True,
    ),
    HypothesisResult(
        id="H5",
        label="Less water per person (population growth) → Refugees living abroad",
        exposure="log_freshwater_percap",
        outcome="log_refugee_outflow",
        beta=-0.866,
        p_value=0.143,
        n_obs=4100,
        confirmed=False,
        note="Right direction but not significant (p=0.14); covers 2000-2023 only",
    ),
    HypothesisResult(
        id="H6",
        label="Drinking water access → Inequality (Gini)",
        exposure="basic_water_access_pct",
        outcome="gini",
        beta=-0.053,
        p_value=0.438,
        n_obs=1797,
        confirmed=False,
        note="Right direction but not significant (p=0.44)",
    ),
    # H7 is NOT supported. The exposure is each country's groundwater TREND in cm a year:
    # negative means drying out. The hypothesis (drying countries end up poorer) needs a
    # POSITIVE beta: less negative trend, higher income. The beta is negative, so drying
    # countries ended up richer. Until December 2026 the variable was called a "depletion
    # rate", its sign was read backwards, and H7 was published as confirmed.
    HypothesisResult(
        id="H7",
        label="Groundwater loss → Later income",
        exposure="grace_trend_cm_yr",
        outcome="log_gdp_pc_ppp",
        beta=-0.030,
        p_value=0.037,
        n_obs=156,
        confirmed=False,
        note="One row per country, comparing countries with the same 2003-2007 income",
    ),
]


def _load_panel() -> pd.DataFrame | None:
    """Load the Master Panel parquet file if it exists; otherwise return None.

    The Master Panel (data/processed/master_panel.parquet) is the 15,156-row
    dataset produced by the Phase 1 pipeline. It is gitignored because it is
    too large for version control and because it contains data from sources
    whose redistribution terms require users to download from origin.

    Without the parquet file — which is the normal state on a fresh clone,
    in CI, and on the deployed Render instance before the pipeline is run —
    every endpoint that calls this function falls back to hardcoded synthetic
    data. This means the dashboard always renders; it just shows illustrative
    placeholder numbers rather than real data, and the user sees no error.

    To populate real data locally:
        uv run python src/pipeline/master_panel.py

    Returns:
        The Master Panel as a pandas DataFrame, or None if the file is absent.
    """
    if _PANEL_PATH.exists():
        return pd.read_parquet(_PANEL_PATH)
    return None


def _load_conflict_events() -> pd.DataFrame | None:
    """Load the conflict events table written by the pipeline (assemble.py), if present.

    One row per conflict starting or becoming a war, per country (see
    src/pipeline/events.py). Without it the history charts simply carry no event labels.
    """
    if _CONFLICT_EVENTS_PATH.exists():
        return pd.read_parquet(_CONFLICT_EVENTS_PATH)
    return None


def _load_models() -> dict | None:
    """Load the trained Phase 4 model files if they exist; otherwise return None.

    This function returns None whenever any of the three required files are absent.
    That is the expected state on a fresh clone or in CI — the models are not
    trained yet. The caller (predict_country) handles the None case by returning
    synthetic placeholder data with is_trained=False.

    Once `uv run python src/models/train_all.py` has been run, these files are
    written to data/models/:
      - instability_model.joblib  — XGBoost binary classifier
      - scarcity_model.joblib     — XGBoost regressor
      - normalization_stats.json  — the scarcity output's training range and the
                                    largest refugee count on record, needed to put
                                    each part on [0,1] for the Compound Risk Score

    Returns:
        A dict with keys 'instability', 'scarcity' and 'norm'
        (the loaded scikit-learn / XGBoost model objects plus the normalisation
        stats dict), or None if any required file is missing.
    """
    required = [
        "instability_model.joblib",
        "scarcity_model.joblib",
        "normalization_stats.json",
    ]
    if not all((_MODELS_DIR / f).exists() for f in required):
        return None
    import joblib

    models = {
        "instability": joblib.load(_MODELS_DIR / "instability_model.joblib"),
        "scarcity": joblib.load(_MODELS_DIR / "scarcity_model.joblib"),
        "norm": json.loads((_MODELS_DIR / "normalization_stats.json").read_text()),
    }
    # Optional: the "typical country today" reference group for explanations
    # (written by train_all.py). Older model directories don't have it; explanations
    # then fall back to the training-data average.
    background_path = _MODELS_DIR / "explain_background.joblib"
    if background_path.exists():
        models["background"] = joblib.load(background_path)
    return models


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Liveness probe — used by deployment monitoring and load balancers."""
    return HealthResponse()


@app.get("/api/v1/global/risk", response_model=list[CountryRisk])
def global_risk() -> list[CountryRisk]:
    """Return the most recent Compound Risk Score for every country.

    Used by the dashboard landing page to colour the global map.
    Scores run 0-100; ≥70 = Critical, 50-70 = High, 30-50 = Elevated.
    """
    panel = _load_panel()
    if panel is None:
        return [
            CountryRisk(
                iso3="AFG", country_name="Afghanistan", year=2023, compound_risk_score=72.4
            ),
            CountryRisk(iso3="FRA", country_name="France", year=2023, compound_risk_score=18.1),
            CountryRisk(iso3="IND", country_name="India", year=2023, compound_risk_score=55.3),
        ]

    # Once the models are trained, colour the map by the real Compound Risk Score —
    # the exact number each country's forecast page shows, computed by the same code
    # path, so the map and the forecast can never disagree.
    models = _load_models()
    if models is not None:
        results = []
        for iso3, country_rows in panel.groupby("iso3"):
            # No year with all core inputs observed -> nothing real to score.
            # Leaving the country out makes it grey ("no data") on the map.
            if country_rows.dropna(subset=CORE_INPUTS).empty:
                continue
            # World Bank regional aggregates (EUU, ARB, LDC...) use ISO3-like codes
            # but are not countries in ISO 3166-1, so they are not scored.
            if pycountry.countries.get(alpha_3=str(iso3)) is None:
                continue
            prediction = _run_models(str(iso3), country_rows.sort_values("year"), models)
            results.append(
                CountryRisk(
                    iso3=prediction.iso3,
                    country_name=prediction.country_name,
                    year=prediction.year,
                    compound_risk_score=prediction.compound_risk_score,
                )
            )
        return results

    # Without trained models, we use the FSI score as a proxy CRS until the real
    # ML models are trained (see train_all.py).  The key issue: panel["year"].max()
    # may return a year beyond FSI coverage (~2022), giving NaN for every country
    # and collapsing all scores to the default 50.0 — turning the globe uniformly
    # orange.  Fix: per country, use the most recent year where FSI is non-null.
    # Countries with no FSI data at all simply won't appear in `fsi_rows` and will
    # render as grey on the globe, which is the correct "no data" signal.
    fsi_rows = (
        panel[panel["fsi_score"].notna()].sort_values("year").drop_duplicates("iso3", keep="last")
    )
    # If somehow the panel has no FSI data at all, fall back to the global latest year
    # (scores will default to 50 but at least the globe shows country shapes).
    latest = (
        fsi_rows if not fsi_rows.empty else panel[panel["year"] == int(panel["year"].max())].copy()
    )

    results = []
    for _, row in latest.iterrows():
        # FSI proxy for Compound Risk Score: FSI ranges 0 (stable) to 120 (fragile).
        # Dividing by 1.2 maps it to the 0-100 CRS scale.
        # Once train_all.py has been run, /predict/{iso3} provides real ML-based scores.
        fsi = _safe_float(row.get("fsi_score"))
        crs = round(min(fsi / 1.2, 100.0), 1) if fsi is not None else 50.0
        iso3 = str(row["iso3"])
        results.append(
            CountryRisk(
                iso3=iso3,
                country_name=_country_name(iso3),
                year=int(row["year"]),
                compound_risk_score=crs,
            )
        )
    return results


@app.get("/api/v1/country/{iso3}", response_model=CountryDetail)
def country_detail(iso3: str) -> CountryDetail:
    """Return full time-series data for one country.

    Used by the Country Deep Dive panel to plot historical trends.
    Returns 404 if the ISO3 code is not in the Master Panel.
    """
    panel = _load_panel()
    if panel is None:
        if iso3.upper() not in {"AFG", "FRA", "IND", "USA", "NGA"}:
            raise HTTPException(status_code=404, detail=f"Country {iso3} not found")
        return CountryDetail(
            iso3=iso3.upper(),
            country_name=_country_name(iso3.upper()),
            timeseries=[
                TimeSeriesPoint(
                    year=2020,
                    renewable_freshwater_percap=1500.0,
                    gdp_pc_ppp=500.0,
                    life_expectancy=63.0,
                ),
                TimeSeriesPoint(
                    year=2021,
                    renewable_freshwater_percap=1480.0,
                    gdp_pc_ppp=510.0,
                    life_expectancy=63.5,
                ),
            ],
        )

    country_data = panel[panel["iso3"] == iso3.upper()]
    if country_data.empty:
        raise HTTPException(status_code=404, detail=f"Country {iso3} not found")

    timeseries = []
    for _, row in country_data.sort_values("year").iterrows():
        timeseries.append(
            TimeSeriesPoint(
                year=int(row["year"]),
                renewable_freshwater_percap=_safe_float(row.get("renewable_freshwater_percap")),
                gdp_pc_ppp=_safe_float(row.get("gdp_pc_ppp")),
                life_expectancy=_safe_float(row.get("life_expectancy")),
                fsi_score=_safe_float(row.get("fsi_score")),
                ucdp_conflict_binary=_safe_int(row.get("ucdp_conflict_binary")),
            )
        )
    # Name the event behind each sharp jump in the charted lines. With no conflict table
    # (a fresh clone), worldwide events such as COVID-19 can still be named.
    conflicts = _load_conflict_events()
    if conflicts is None:
        conflicts = pd.DataFrame(columns=["iso3", "year", "kind", "description", "url"])
    events = label_jumps(country_data, conflicts[conflicts["iso3"] == iso3.upper()])
    return CountryDetail(
        iso3=iso3.upper(),
        country_name=_country_name(iso3.upper()),
        timeseries=timeseries,
        events=events,
    )


@app.get("/api/v1/hypotheses", response_model=list[HypothesisResult])
def hypotheses_summary() -> list[HypothesisResult]:
    """Return Phase 3 hypothesis testing results for all H1-H7.

    Used by the Outcomes Explorer panel to display effect sizes and
    statistical significance. When the Master Panel is present each result also
    carries its chart: the data the regression used, with a fitted line whose
    slope is the published beta (src/pipeline/finding_charts.py).
    """
    panel = _load_panel()
    if panel is None:
        return _HYPOTHESIS_RESULTS
    charts = finding_charts(panel)
    # H7's dots are countries: name them for the hover, in place of the ISO3 code.
    for point in charts["H7"]["points"]:
        point["name"] = _country_name(point.pop("iso3"))
    return [
        result.model_copy(update={"chart": FindingChart(**charts[result.id])})
        for result in _HYPOTHESIS_RESULTS
    ]


# Synthetic prediction data for CI / environments without a trained model file.
# These values are illustrative (not real forecasts) and is_trained=False
# signals the dashboard to display a "no model" warning to the user.
_SYNTHETIC_PREDICTIONS: dict[str, CountryPrediction] = {
    "AFG": CountryPrediction(
        iso3="AFG",
        country_name="Afghanistan",
        year=2025,
        scarcity_score=0.78,
        instability_probability=0.91,
        migration_score=0.85,
        compound_risk_score=84.2,
        is_trained=False,
    ),
    "FRA": CountryPrediction(
        iso3="FRA",
        country_name="France",
        year=2025,
        scarcity_score=0.12,
        instability_probability=0.08,
        migration_score=0.06,
        compound_risk_score=9.1,
        is_trained=False,
    ),
    "IND": CountryPrediction(
        iso3="IND",
        country_name="India",
        year=2025,
        scarcity_score=0.61,
        instability_probability=0.42,
        migration_score=0.38,
        compound_risk_score=49.3,
        is_trained=False,
    ),
    "USA": CountryPrediction(
        iso3="USA",
        country_name="United States",
        year=2025,
        scarcity_score=0.18,
        instability_probability=0.15,
        migration_score=0.09,
        compound_risk_score=14.4,
        is_trained=False,
    ),
    "NGA": CountryPrediction(
        iso3="NGA",
        country_name="Nigeria",
        year=2025,
        scarcity_score=0.55,
        instability_probability=0.68,
        migration_score=0.59,
        compound_risk_score=61.8,
        is_trained=False,
    ),
}


@app.get("/api/v1/predict/{iso3}", response_model=CountryPrediction)
def predict_country(iso3: str) -> CountryPrediction:
    """Return ML model predictions for one country.

    When the trained model files exist (run train_all.py first), uses the
    Phase 4 models — XGBoost instability and XGBoost scarcity — plus UNHCR's
    latest refugee count, on the most recent panel row for this country
    and returns is_trained=True.

    In CI and environments without the parquet/model files, returns synthetic
    data with is_trained=False. Five reference countries (AFG/FRA/IND/USA/NGA)
    get illustrative differentiated scores; every other valid ISO3 code gets a
    neutral 50/50/50 placeholder — never a 404, because the user just clicked
    a country on the map and deserves a response with a clear "not trained" caveat.
    """
    iso3 = iso3.upper()
    panel = _load_panel()
    models = _load_models()

    if panel is None or models is None:
        # Return a hardcoded synthetic prediction for the five reference countries,
        # or a neutral 50/50/50 placeholder for any other valid ISO3 code.
        # We never return 404 in synthetic mode — the user has just clicked a country
        # on the map and deserves a response. The is_trained=False flag and the
        # dashboard warning banner communicate clearly that these are not real forecasts.
        # 404 is reserved for the real-data path (country not in the Master Panel).
        prediction = _SYNTHETIC_PREDICTIONS.get(iso3)
        if prediction is None:
            prediction = CountryPrediction(
                iso3=iso3,
                country_name=_country_name(iso3),
                year=2025,
                scarcity_score=0.50,
                instability_probability=0.50,
                migration_score=0.50,
                compound_risk_score=50.0,
                is_trained=False,
            )
        return prediction

    # Real model path — panel and model files are present.
    country_rows = panel[panel["iso3"] == iso3].sort_values("year")
    if country_rows.empty:
        raise HTTPException(status_code=404, detail=f"Country {iso3} not found")

    return _run_models(iso3, country_rows, models)


def _run_models(iso3: str, country_rows: pd.DataFrame, models: dict) -> CountryPrediction:
    """Run the two Phase 4 ML models and read UNHCR's latest count for a country.

    This function is only called when both the Master Panel and the trained
    model files are present. It handles feature construction, prediction, score
    normalisation, and assembly of the Compound Risk Score.

    Args:
        iso3: ISO 3166-1 alpha-3 country code (e.g. "IND").
        country_rows: All rows for this country from the Master Panel, sorted by
            year ascending. The full history is needed to compute lag and rolling
            features (e.g. 3-year lag of freshwater, 5-year rolling mean of GDP)
            even though we only predict on the most recent row.
        models: Dict returned by _load_models() — the three fitted model objects
            plus the normalisation stats.

    Returns:
        A CountryPrediction with is_trained=True and scores derived from the
        real ML models rather than synthetic fallback data.
    """
    from src.models.compound_risk import compute_compound_risk_score
    from src.models.features import add_log_transforms
    from src.models.instability import build_instability_features
    from src.models.scarcity import build_scarcity_features

    # UNHCR's latest refugee count, taken before trimming: refugee counts are published
    # sooner than freshwater data, so the latest count can be newer than the forecast year.
    reported = country_rows.dropna(subset=["refugee_outflow"])
    refugees_abroad = float(reported["refugee_outflow"].iloc[-1]) if not reported.empty else None
    refugees_year = int(reported["year"].iloc[-1]) if not reported.empty else None

    # Step 0 — forecast from the year after the last observed data, not from the
    # blank current-year rows (see trim_to_forecast_year for why this matters).
    country_rows = trim_to_forecast_year(country_rows)

    # Step 1 — add log-transformed columns (log_freshwater_percap, log_gdp_pc_ppp, etc.)
    # that the model feature builders expect. The transforms are defined in features.py
    # and applied consistently here and during training to avoid train/serve skew.
    panel_with_logs = add_log_transforms(country_rows)

    # Step 2 — build the feature matrices for each model.
    # Each build_*_features function selects and constructs the columns that the
    # corresponding model was trained on. Passing the full country history here
    # (not just the last row) is critical: lag and rolling features require
    # preceding years to be present in the DataFrame before they can be computed.
    X_instab = build_instability_features(panel_with_logs)
    X_scarc = build_scarcity_features(panel_with_logs)

    # Step 3 — predict on the last row only (the most recent year of data).
    # .iloc[[-1]] keeps the result as a single-row DataFrame rather than a Series,
    # which is what scikit-learn/XGBoost expect as input to predict().
    instab_prob = float(models["instability"].predict_proba(X_instab.iloc[[-1]])[:, 1][0])

    # Step 4 — normalise the scarcity score to [0, 1].
    # The scarcity model predicts log(renewable_freshwater_percap 5 years ahead).
    # A higher predicted value means MORE water — lower scarcity. We invert the
    # normalised scale (1 - ...) so that the scarcity score follows the same
    # direction as instability and displacement: higher score = worse outcome = more risk.
    scarc_raw = float(models["scarcity"].predict(X_scarc.iloc[[-1]])[0])
    s_min = models["norm"]["scarcity"]["min"]
    s_max = models["norm"]["scarcity"]["max"]
    # Lower predicted log(freshwater) = higher scarcity — so invert the [0,1] scale.
    # The 1e-9 guard prevents division by zero if min == max (degenerate training set).
    scarc_norm = 1.0 - float(np.clip((scarc_raw - s_min) / max(s_max - s_min, 1e-9), 0, 1))

    # Step 5 — the displacement score: UNHCR's latest count, not a model. No model
    # (one, three or five years ahead, with water, income, conflict and fragility as
    # inputs) beat "same as last year" in testing; see docs/METHODOLOGY_NOTES.md. The
    # count goes on a log scale, 0 refugees = 0 and the largest count on record = 1,
    # because counts run from dozens to millions. No count means no score (None).
    if refugees_abroad is None:
        migr_norm = None
    else:
        largest = models["norm"]["displacement"]["largest"]
        migr_norm = float(np.clip(np.log1p(refugees_abroad) / np.log1p(largest), 0, 1))

    # Step 6 — the Compound Risk Score: scarcity 30%, instability 35%, displacement
    # 35% (compound_risk.py), on a 0-100 scale. A missing part is left out and the
    # other weights scaled up, so "no data" never counts as "no risk".
    crs = round(
        float(
            compute_compound_risk_score(
                np.array([scarc_norm]),
                np.array([instab_prob]),
                np.array([np.nan if migr_norm is None else migr_norm]),
            )[0]
        ),
        1,
    )
    latest_year = int(country_rows["year"].max())

    return CountryPrediction(
        iso3=iso3,
        country_name=_country_name(iso3),
        year=latest_year,
        scarcity_score=round(scarc_norm, 4),
        instability_probability=round(instab_prob, 4),
        migration_score=None if migr_norm is None else round(migr_norm, 4),
        compound_risk_score=min(crs, 100.0),
        refugees_abroad=refugees_abroad,
        refugees_year=refugees_year,
        typical_refugees=models["norm"].get("typical", {}).get("refugee_outflow"),
        is_trained=True,
        drivers=_explain_scores(models, X_scarc, X_instab, _unreported(country_rows)),
    )


def _unreported(country_rows: pd.DataFrame) -> set[str]:
    """Variables with no reported value in the year the forecast's lag-1 inputs come from.

    The models received these as gaps. "Why this score?" says "no data" for them
    rather than showing a number.
    """
    lag1_year = country_rows[country_rows["year"] == country_rows["year"].max() - 1]
    return {
        variable
        for variable, column in VARIABLE_SOURCES.items()
        if column in lag1_year.columns and lag1_year[column].isna().all()
    }


def _explain_scores(
    models: dict,
    X_scarc: pd.DataFrame,
    X_instab: pd.DataFrame,
    missing: set[str],
) -> dict[str, list[dict]]:
    """The top drivers behind the two model scores ("Why this score?").

    Each model is explained on the same row it predicted from. ``risk_sign`` records
    which way each model's raw output points: the scarcity model predicts freshwater per
    person, where more means LESS risk (-1); for instability more means more risk (1).
    Displacement has no drivers: it is UNHCR's count, not a model.
    Typical values come from training (normalization_stats.json, key "typical").
    When training saved a reference group, drivers are measured against it.
    """
    typical = models["norm"].get("typical", {})
    # Reference group per model: every country's latest forecast row, saved by
    # train_all.py, so each driver reads "compared with the typical country today".
    background = models.get("background", {})
    explained = {}
    for name, X, risk_sign in [
        ("scarcity", X_scarc, -1),
        ("instability", X_instab, 1),
    ]:
        row = X.iloc[[-1]]
        contributions = explain_prediction(models[name], row, background=background.get(name))
        explained[name] = describe_drivers(
            contributions, row, risk_sign, typical=typical, missing=missing
        )
    return explained


def _country_name(iso3: str) -> str:
    """Look up the full English country name for an ISO 3166-1 alpha-3 code.

    The Master Panel uses ISO3 codes (e.g. "IND", "FRA", "NGA") as the primary
    country identifier throughout — they are unambiguous, compact, and stable.
    However, the API and dashboard need full human-readable names ("India",
    "France", "Nigeria") for display in labels, tooltips, and search results.

    We use pycountry rather than a hand-rolled lookup table because it implements
    the authoritative ISO 3166-1 standard and handles edge cases correctly
    (e.g. "United States" vs "United States of America", Kosovo's special status,
    territories with alpha-3 codes that are not sovereign states).

    Args:
        iso3: A three-letter ISO 3166-1 alpha-3 country code.

    Returns:
        The official ISO English short name for the country (e.g. "India"),
        or the original iso3 string if the code is not found in pycountry's
        database (graceful fallback so the API never returns an error for an
        unknown code — the frontend can still display the code itself).
    """
    try:
        return pycountry.countries.get(alpha_3=iso3).name
    except AttributeError:
        return iso3


def _safe_float(val) -> float | None:
    """Convert a value to float, returning None for NaN, None, or non-numeric inputs.

    The Master Panel has significant data gaps — many countries did not report
    certain variables in certain years — represented as pandas NA / numpy NaN.
    Pydantic rejects NaN as an invalid float in JSON responses (NaN is not a valid
    JSON value), so we convert NaN to None (JSON null), which the dashboard handles
    by leaving an honest gap in the chart rather than crashing.

    The `v != v` expression is a deliberate IEEE 754 trick: in floating-point
    arithmetic, NaN is the ONLY value that is not equal to itself. So `v != v`
    returns True if and only if v is NaN. We use this instead of math.isnan()
    because math.isnan() raises TypeError when passed a non-float type (e.g. a
    numpy integer or None), whereas the `float(val)` conversion above already
    guarantees v is a Python float by the time we reach the NaN check.

    Args:
        val: Any value — typically a pandas Series element which may be a float,
            int, numpy scalar, NaN, or None.

    Returns:
        A Python float, or None if the value is NaN, None, or cannot be converted.
    """
    try:
        v = float(val)
        # NaN check: NaN is the only float where `x != x` is True (IEEE 754).
        # math.isnan() would raise TypeError on non-float inputs, so we use this
        # form after already having called float() above.
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def _safe_int(val) -> int | None:
    """Convert a value to int, returning None for None, NaN, or non-numeric inputs.

    Used when extracting integer columns (e.g. ucdp_conflict_binary, which is
    0 or 1) from the Master Panel. Pandas may represent these as float64 columns
    with NaN for missing years; int() handles the numeric conversion while the
    try/except catches None and NaN (NaN raises ValueError under int()).

    Args:
        val: Any value — typically a pandas Series element which may be a float,
            int, numpy scalar, NaN, or None.

    Returns:
        A Python int, or None if the value is None, NaN, or cannot be converted.
    """
    try:
        return int(val)
    except (TypeError, ValueError):
        return None
