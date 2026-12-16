"""GFIP API endpoints — strict TDD.

The FastAPI backend serves the Master Panel data and ML model predictions
to the React dashboard. Every endpoint is tested against a synthetic data
fixture so tests run without the real parquet file.

Note: UI rendering is not tested here (see TDD contract). These tests
cover the API contract: correct status codes, response schemas, and
data transformations. They are the guarantee that the frontend can
depend on a stable interface.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


def test_health_check_returns_200():
    """API must respond to health checks — used by deployment monitoring."""
    response = client.get("/health")
    assert response.status_code == 200


def test_health_check_returns_status_ok():
    response = client.get("/health")
    assert response.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Global risk endpoint
# ---------------------------------------------------------------------------


def test_global_risk_returns_200():
    """GET /api/v1/global/risk must return 200."""
    response = client.get("/api/v1/global/risk")
    assert response.status_code == 200


def test_global_risk_returns_list():
    """Response must be a list of country risk objects."""
    response = client.get("/api/v1/global/risk")
    data = response.json()
    assert isinstance(data, list)


def test_global_risk_each_item_has_required_fields():
    """Each country risk object must have iso3, year, and compound_risk_score."""
    response = client.get("/api/v1/global/risk")
    data = response.json()
    assert data, "global risk must list at least one country"
    item = data[0]
    assert "iso3" in item
    assert "year" in item
    assert "compound_risk_score" in item


def test_global_risk_scores_are_in_0_100():
    """Compound risk scores must be in [0, 100]."""
    response = client.get("/api/v1/global/risk")
    for item in response.json():
        assert 0 <= item["compound_risk_score"] <= 100


# ---------------------------------------------------------------------------
# Country detail endpoint
# ---------------------------------------------------------------------------


def test_country_detail_valid_iso3_returns_200():
    """A valid ISO3 code must return 200 with country data."""
    response = client.get("/api/v1/country/AFG")
    assert response.status_code == 200


def test_country_detail_invalid_iso3_returns_404():
    """An unknown ISO3 code must return 404."""
    response = client.get("/api/v1/country/ZZZ")
    assert response.status_code == 404


def test_country_detail_response_schema():
    """Country detail must include iso3, name, and time-series data."""
    response = client.get("/api/v1/country/AFG")
    data = response.json()
    assert "iso3" in data
    assert "timeseries" in data
    assert isinstance(data["timeseries"], list)


# ---------------------------------------------------------------------------
# Hypotheses summary endpoint
# ---------------------------------------------------------------------------


def test_hypotheses_summary_returns_200():
    """GET /api/v1/hypotheses must return all H1-H7 results."""
    response = client.get("/api/v1/hypotheses")
    assert response.status_code == 200


def test_hypotheses_summary_contains_all_hypotheses():
    """Response must include results for H1 through H7."""
    data = client.get("/api/v1/hypotheses").json()
    ids = {h["id"] for h in data}
    for expected in ["H1", "H2", "H3", "H4", "H4b", "H5", "H6", "H7"]:
        assert expected in ids


def test_groundwater_finding_is_not_confirmed_because_its_sign_contradicts_the_hypothesis():
    """H7 expected drying countries to end up poorer. Its exposure is the groundwater TREND
    (cm a year, negative = drying), so support would need a positive beta. The beta is
    negative: drying countries ended up richer. A small p-value cannot confirm a
    hypothesis the data points away from.
    """
    h7 = next(h for h in client.get("/api/v1/hypotheses").json() if h["id"] == "H7")
    assert h7["exposure"] == "grace_trend_cm_yr"
    assert h7["beta"] < 0
    assert h7["confirmed"] is False


def test_hypotheses_carry_no_chart_without_the_master_panel():
    """Without the panel (CI, a fresh clone) the findings still load, just without charts."""
    with patch("src.api.main._load_panel", return_value=None):
        data = client.get("/api/v1/hypotheses").json()
    assert all(h["chart"] is None for h in data)


def _findings_panel() -> pd.DataFrame:
    """Every column the findings use, for ten real countries over 2002-2024."""
    rng = np.random.default_rng(3)
    countries = ["EGY", "IND", "BRA", "KEN", "FRA", "USA", "PAK", "NGA", "PER", "VNM"]
    rows = [
        {"iso3": iso3, "year": year, "grace_lwe_anomaly_cm": -0.5 * c * (year - 2002)}
        for c, iso3 in enumerate(countries)
        for year in range(2002, 2025)
    ]
    panel = pd.DataFrame(rows)
    size = len(panel)
    panel["gdp_pc_ppp"] = rng.uniform(1_000, 50_000, size)
    panel["renewable_freshwater_percap"] = rng.uniform(100, 20_000, size)
    panel["refugee_outflow"] = rng.integers(0, 10_000, size)
    panel["ucdp_conflict_binary"] = rng.integers(0, 2, size)
    for column in ("fsi_score", "basic_water_access_pct", "life_expectancy", "u5mr", "gini"):
        panel[column] = rng.uniform(10, 90, size)
    return panel


def test_hypotheses_carry_their_chart_with_country_names_on_the_groundwater_dots():
    with patch("src.api.main._load_panel", return_value=_findings_panel()):
        data = {h["id"]: h for h in client.get("/api/v1/hypotheses").json()}
    assert len(data["H1"]["chart"]["points"]) == 20
    names = {point["name"] for point in data["H7"]["chart"]["points"]}
    assert "Egypt" in names


# ---------------------------------------------------------------------------
# Country prediction endpoint
# ---------------------------------------------------------------------------


def test_predict_country_returns_200_for_known_iso3():
    """GET /api/v1/predict/{iso3} must return 200 for a known country."""
    response = client.get("/api/v1/predict/AFG")
    assert response.status_code == 200


def test_predict_country_returns_200_with_neutral_fallback_for_unknown_iso3():
    """In synthetic mode (no panel/models), any ISO3 returns 200 with a neutral
    50/50/50 placeholder rather than 404.  The user may have just clicked any
    country on the map; a graceful response with is_trained=False is more useful
    than an error.  404 is reserved for the real-data path when the country is
    genuinely absent from the Master Panel.

    We mock _load_panel and _load_models to None so this test exercises the
    synthetic path regardless of whether train_all.py has been run locally.
    """
    with (
        patch("src.api.main._load_panel", return_value=None),
        patch("src.api.main._load_models", return_value=None),
    ):
        response = client.get("/api/v1/predict/UGA")
    assert response.status_code == 200
    data = response.json()
    assert data["iso3"] == "UGA"
    assert data["is_trained"] is False
    assert data["scarcity_score"] == 0.50
    assert data["instability_probability"] == 0.50
    assert data["compound_risk_score"] == 50.0


def test_predict_country_response_has_required_fields():
    """Response must contain all CountryPrediction schema fields."""
    data = client.get("/api/v1/predict/AFG").json()
    for field in (
        "iso3",
        "country_name",
        "year",
        "scarcity_score",
        "instability_probability",
        "migration_score",
        "compound_risk_score",
        "is_trained",
    ):
        assert field in data, f"Missing field: {field}"


def test_predict_country_scores_are_in_valid_ranges():
    """Component scores must be [0,1] and compound_risk_score must be [0,100]."""
    data = client.get("/api/v1/predict/IND").json()
    assert 0 <= data["scarcity_score"] <= 1
    assert 0 <= data["instability_probability"] <= 1
    assert 0 <= data["migration_score"] <= 1
    assert 0 <= data["compound_risk_score"] <= 100


def test_predict_country_is_trained_is_false_without_model_file():
    """is_trained must be False when serving synthetic CI fallback data.

    The dashboard uses this flag to display a 'no trained model' caveat
    so users know the scores are illustrative, not real forecasts.

    We mock _load_panel and _load_models to None so this test exercises the
    synthetic path even after train_all.py has been run locally.
    """
    with (
        patch("src.api.main._load_panel", return_value=None),
        patch("src.api.main._load_models", return_value=None),
    ):
        data = client.get("/api/v1/predict/USA").json()
    assert data["is_trained"] is False


def test_predict_country_iso3_is_case_insensitive():
    """Lowercase and mixed-case ISO3 codes must resolve the same as uppercase."""
    upper = client.get("/api/v1/predict/NGA").json()
    lower = client.get("/api/v1/predict/nga").json()
    assert upper["iso3"] == lower["iso3"]
    assert upper["compound_risk_score"] == lower["compound_risk_score"]


def test_predict_country_is_trained_true_when_models_loaded():
    """is_trained must be True when the endpoint uses real trained models.

    When both the Master Panel and all three model files are present, the
    endpoint must run the real models and set is_trained=True so the dashboard
    removes the synthetic-data warning banner.
    """
    # Build a minimal panel with all columns the feature builders need
    fake_panel = pd.DataFrame(
        {
            "iso3": ["AFG"] * 5,
            "year": [2017, 2018, 2019, 2020, 2021],
            "renewable_freshwater_percap": [1500.0] * 5,
            "gdp_pc_ppp": [500.0] * 5,
            "population": [38_000_000.0] * 5,
            "basic_water_access_pct": [55.0] * 5,
            "ucdp_conflict_binary": [1] * 5,
            "grace_lwe_anomaly_cm": [-2.0] * 5,
            "fsi_score": [108.0] * 5,
            "refugee_outflow": [2_500_000.0] * 5,
        }
    )

    # Instability model: XGBoost classifier — returns probability array
    fake_instability = MagicMock()
    fake_instability.predict_proba.return_value = np.array([[0.1, 0.9]])

    # Scarcity model: XGBoost regressor — returns predicted log(freshwater_percap)
    fake_scarcity = MagicMock()
    fake_scarcity.predict.return_value = np.array([6.5])

    fake_models = {
        "instability": fake_instability,
        "scarcity": fake_scarcity,
        "norm": {"scarcity": {"min": 0.0, "max": 10.0}, "displacement": {"largest": 6_500_000.0}},
    }

    with (
        patch("src.api.main._load_panel", return_value=fake_panel),
        patch("src.api.main._load_models", return_value=fake_models),
    ):
        response = client.get("/api/v1/predict/AFG")

    assert response.status_code == 200
    assert response.json()["is_trained"] is True


def _fake_models() -> dict:
    """Stand-in models that return fixed outputs, so a test can inspect what they were fed."""
    fake_instability = MagicMock()
    fake_instability.predict_proba.return_value = np.array([[0.9, 0.1]])
    fake_scarcity = MagicMock()
    fake_scarcity.predict.return_value = np.array([6.5])
    return {
        "instability": fake_instability,
        "scarcity": fake_scarcity,
        "norm": {"scarcity": {"min": 0.0, "max": 10.0}, "displacement": {"largest": 6_500_000.0}},
    }


def _panel_with_empty_recent_years() -> pd.DataFrame:
    """A country observed 2017-2021, then blank rows for 2022-2026.

    This is the real shape of the Master Panel: the panel runs to the current year,
    but sources publish 1-3 years late, so the most recent rows are empty.
    """
    observed = pd.DataFrame(
        {
            "iso3": ["MEX"] * 5,
            "year": [2017, 2018, 2019, 2020, 2021],
            "renewable_freshwater_percap": [3200.0] * 5,
            "gdp_pc_ppp": [20_000.0] * 5,
            "population": [126_000_000.0] * 5,
            "basic_water_access_pct": [43.0] * 5,
            "ucdp_conflict_binary": [np.nan] * 5,
            "grace_lwe_anomaly_cm": [-9.0] * 5,
            "fsi_score": [70.0] * 5,
            "refugee_outflow": [10_000.0] * 5,
        }
    )
    empty = pd.DataFrame({"iso3": ["MEX"] * 5, "year": [2022, 2023, 2024, 2025, 2026]})
    return pd.concat([observed, empty], ignore_index=True)


def test_predict_country_scores_from_latest_observed_data_not_empty_recent_years():
    """The models must be fed the country's real latest values. Predicting on the
    blank 2026 row zero-filled every input (population 1, GDP $1, 0% safe water),
    so most countries got identical scores — Mexico and Norway both 77%."""
    models = _fake_models()
    with (
        patch("src.api.main._load_panel", return_value=_panel_with_empty_recent_years()),
        patch("src.api.main._load_models", return_value=models),
    ):
        client.get("/api/v1/predict/MEX")

    fed = models["instability"].predict_proba.call_args[0][0]
    assert fed["log_freshwater_percap_lag1"].iloc[0] == np.log1p(3200.0)


def test_predict_country_year_is_the_year_the_forecast_is_made_from():
    """The dashboard labels the forecast with this year, so it must be the year the
    models actually forecast from (the year after the last observed data), not the
    last calendar year in the panel."""
    with (
        patch("src.api.main._load_panel", return_value=_panel_with_empty_recent_years()),
        patch("src.api.main._load_models", return_value=_fake_models()),
    ):
        response = client.get("/api/v1/predict/MEX")
    assert response.json()["year"] == 2022


def test_predict_country_with_no_observed_core_data_still_responds():
    """Some territories are in the panel but have never had freshwater and population
    reported in the same year. Clicking one must not crash the API."""
    panel = pd.DataFrame(
        {
            "iso3": ["MEX"] * 3,
            "year": [2020, 2021, 2022],
            "renewable_freshwater_percap": [np.nan] * 3,
            "gdp_pc_ppp": [20_000.0] * 3,
            "population": [126_000_000.0] * 3,
            "basic_water_access_pct": [43.0] * 3,
            "ucdp_conflict_binary": [np.nan] * 3,
            "grace_lwe_anomaly_cm": [-9.0] * 3,
            "fsi_score": [70.0] * 3,
            "refugee_outflow": [10_000.0] * 3,
        }
    )
    with (
        patch("src.api.main._load_panel", return_value=panel),
        patch("src.api.main._load_models", return_value=_fake_models()),
    ):
        response = client.get("/api/v1/predict/MEX")
    assert response.status_code == 200


def test_global_risk_map_shows_the_same_score_as_the_country_forecast():
    """The map legend says it shows the Compound Risk Score (scarcity 30%, instability
    35%, migration 35%). Once the models are trained, the map must colour each country
    by that same score — previously it showed an FSI-based stand-in, so a country's
    colour on the map disagreed with the number on its forecast page."""
    panel = _panel_with_empty_recent_years()
    with (
        patch("src.api.main._load_panel", return_value=panel),
        patch("src.api.main._load_models", return_value=_fake_models()),
    ):
        on_map = client.get("/api/v1/global/risk").json()
        forecast = client.get("/api/v1/predict/MEX").json()
    mex = next(c for c in on_map if c["iso3"] == "MEX")
    assert mex["compound_risk_score"] == forecast["compound_risk_score"]


def test_global_risk_map_leaves_out_countries_with_no_observed_core_data():
    """A country that has never had freshwater and population reported must
    show as grey ("no data") on the map, not as a score made up from blank rows."""
    blank = pd.DataFrame({"iso3": ["ATA"] * 3, "year": [2024, 2025, 2026]})
    panel = pd.concat([_panel_with_empty_recent_years(), blank], ignore_index=True)
    with (
        patch("src.api.main._load_panel", return_value=panel),
        patch("src.api.main._load_models", return_value=_fake_models()),
    ):
        on_map = client.get("/api/v1/global/risk").json()
    assert [c["iso3"] for c in on_map] == ["MEX"]


def test_global_risk_map_scores_a_country_whose_income_is_not_published():
    """The World Bank publishes no price-adjusted income for Yemen, South Sudan,
    Eritrea, Venezuela or Cuba. The models treat an unreported input as unknown and
    still forecast from the rest, so these countries must stay on the map rather than
    turn grey: leaving out some of the highest-risk countries would mislead more than
    a forecast made without one input."""
    yemen = _panel_with_empty_recent_years().assign(iso3="YEM", gdp_pc_ppp=np.nan)
    panel = pd.concat([_panel_with_empty_recent_years(), yemen], ignore_index=True)
    with (
        patch("src.api.main._load_panel", return_value=panel),
        patch("src.api.main._load_models", return_value=_fake_models()),
    ):
        on_map = client.get("/api/v1/global/risk").json()
    assert sorted(c["iso3"] for c in on_map) == ["MEX", "YEM"]


def test_global_risk_map_leaves_out_regional_aggregates():
    """World Bank data includes regional aggregates such as EUU (European Union) and
    ARB (Arab World) with ISO3-like codes. They are not countries, so they must not
    be scored as if they were one."""
    aggregate = _panel_with_empty_recent_years().assign(iso3="EUU")
    panel = pd.concat([_panel_with_empty_recent_years(), aggregate], ignore_index=True)
    with (
        patch("src.api.main._load_panel", return_value=panel),
        patch("src.api.main._load_models", return_value=_fake_models()),
    ):
        on_map = client.get("/api/v1/global/risk").json()
    assert [c["iso3"] for c in on_map] == ["MEX"]


def test_predict_country_explains_each_score_with_its_top_drivers():
    """Each of the three scores comes with the inputs that moved it most ("Why this
    score?"), so a reader can see why, for example, Mexico scores as it does."""

    def fake_explain(model, row, background=None):
        # Pretend groundwater dominates every model's prediction for this country.
        contributions = pd.Series(0.0, index=row.columns)
        contributions["grace_lwe_anomaly_cm_lag1"] = 0.9
        return contributions

    models = _fake_models()
    with (
        patch("src.api.main._load_panel", return_value=_panel_with_empty_recent_years()),
        patch("src.api.main._load_models", return_value=models),
        patch("src.api.main.explain_prediction", side_effect=fake_explain),
    ):
        data = client.get("/api/v1/predict/MEX").json()

    top = data["drivers"]["instability"][0]
    assert top["variable"] == "grace_lwe_anomaly_cm"
    assert top["effect"] == "raises"


def test_predict_country_explains_against_todays_countries_when_available():
    """Training saves each model's reference group (every country's latest row) so a
    driver reads as "compared with the typical country today". The API must pass it on."""
    models = _fake_models()
    reference = pd.DataFrame({"anything": [1.0]})
    models["background"] = {"scarcity": reference, "instability": reference}
    seen = []

    def recording_explain(model, row, background=None):
        seen.append(background)
        return pd.Series(0.0, index=row.columns)

    with (
        patch("src.api.main._load_panel", return_value=_panel_with_empty_recent_years()),
        patch("src.api.main._load_models", return_value=models),
        patch("src.api.main.explain_prediction", side_effect=recording_explain),
    ):
        client.get("/api/v1/predict/MEX")

    assert len(seen) == 2  # scarcity and instability; displacement is a count
    assert all(bg is reference for bg in seen)


def test_predict_country_driver_shows_no_value_for_an_unreported_input():
    """Sudan has no safe-water data, so the model received a gap. Its driver must
    show no value ("no data"), not "0% safe water access"."""
    panel = _panel_with_empty_recent_years()
    panel["basic_water_access_pct"] = np.nan

    def fake_explain(model, row, background=None):
        contributions = pd.Series(0.0, index=row.columns)
        contributions["basic_water_access_pct_lag1"] = 0.9
        return contributions

    with (
        patch("src.api.main._load_panel", return_value=panel),
        patch("src.api.main._load_models", return_value=_fake_models()),
        patch("src.api.main.explain_prediction", side_effect=fake_explain),
    ):
        data = client.get("/api/v1/predict/MEX").json()

    top = data["drivers"]["instability"][0]
    assert top["variable"] == "basic_water_access_pct"
    assert top["value"] is None


def test_hypothesis_is_confirmed_only_when_significant_and_in_the_predicted_direction():
    """'Confirmed' means p < 0.05 AND the sign the hypothesis predicts. A right-direction
    result that misses the threshold (H3 at p=0.08, H5 at p=0.14) is suggestive, not
    confirmed; a significant result in the wrong direction (H7) is evidence against.

    Predicted sign of beta, if more water (or less drying) is better for people:
    income and life expectancy rise (+); fragility, conflict, child deaths, refugees
    and inequality fall (-).
    """
    predicted_sign = {
        "H1": 1, "H2": -1, "H3": -1, "H4": 1, "H4b": -1, "H5": -1, "H6": -1, "H7": 1,
    }  # fmt: skip
    results = client.get("/api/v1/hypotheses").json()
    assert {h["id"]: h["confirmed"] for h in results} == {
        h["id"]: h["p_value"] < 0.05 and h["beta"] * predicted_sign[h["id"]] > 0 for h in results
    }


def test_freshwater_per_person_hypotheses_say_population_drives_the_change():
    """AQUASTAT's renewable water is a fixed long-term average for each country, so
    within a country, water per person changes only because population changes.
    Labels must not suggest these tests measure changing water supply."""
    results = client.get("/api/v1/hypotheses").json()
    per_person = [h for h in results if h["exposure"] == "log_freshwater_percap"]
    assert len(per_person) == 4
    for h in per_person:
        assert "population" in h["label"].lower(), h["id"]


def test_predict_country_states_unhcrs_latest_refugee_count_and_its_year():
    """No model beat "same as last year" at forecasting refugees (docs/METHODOLOGY_NOTES.md),
    so the displacement card shows UNHCR's own latest count. Refugee counts are published
    sooner than freshwater data, so the latest count can be newer than the year the other
    forecasts start from; it is reported with its own year."""
    panel = _panel_with_empty_recent_years()
    panel.loc[panel["year"] == 2024, "refugee_outflow"] = 12_345.0
    with (
        patch("src.api.main._load_panel", return_value=panel),
        patch("src.api.main._load_models", return_value=_fake_models()),
    ):
        data = client.get("/api/v1/predict/MEX").json()

    assert (data["refugees_abroad"], data["refugees_year"]) == (12_345.0, 2024)


def test_predict_country_places_the_latest_refugee_count_on_a_0_to_1_log_scale():
    """The displacement score is the latest count on a log scale: 0 refugees is 0, the
    largest count on record is 1. A log scale, because counts run from a few dozen to
    millions, and doubling from 1,000 to 2,000 matters as much as from 1 to 2 million."""
    panel = _panel_with_empty_recent_years()
    panel.loc[panel["year"] == 2024, "refugee_outflow"] = 12_345.0
    models = _fake_models()
    models["norm"]["displacement"] = {"largest": 6_500_000.0}
    with (
        patch("src.api.main._load_panel", return_value=panel),
        patch("src.api.main._load_models", return_value=models),
    ):
        data = client.get("/api/v1/predict/MEX").json()

    assert data["migration_score"] == round(np.log1p(12_345.0) / np.log1p(6_500_000.0), 4)


def test_predict_country_without_a_refugee_count_scores_from_the_other_two_parts():
    """A country UNHCR has never counted (none on the map today, but sources change)
    must not read as "no refugees". Its displacement score is unknown, not zero, and
    its combined score comes from water scarcity and instability alone, their weights
    scaled up to add to 100%."""
    panel = _panel_with_empty_recent_years().assign(refugee_outflow=np.nan)
    with (
        patch("src.api.main._load_panel", return_value=panel),
        patch("src.api.main._load_models", return_value=_fake_models()),
    ):
        data = client.get("/api/v1/predict/MEX").json()

    both = (0.30 * data["scarcity_score"] + 0.35 * data["instability_probability"]) / 0.65
    assert data["migration_score"] is None
    assert data["compound_risk_score"] == pytest.approx(both * 100, abs=0.05)


def test_predict_country_gives_the_typical_countrys_refugees_for_comparison():
    """A number of people means little alone: "about 400 refugees abroad" is small or
    large only next to the typical country. Training saves that typical value (the
    median, across countries, of each country's latest count), and the forecast passes
    it on."""
    models = _fake_models()
    models["norm"]["typical"] = {"refugee_outflow": 752.0}
    with (
        patch("src.api.main._load_panel", return_value=_panel_with_empty_recent_years()),
        patch("src.api.main._load_models", return_value=models),
    ):
        data = client.get("/api/v1/predict/MEX").json()

    assert data["typical_refugees"] == 752.0


def test_country_detail_labels_a_sharp_jump_with_the_event_at_the_same_time():
    """The history chart marks Syria's 2011 fall in life expectancy with the civil war
    UCDP records as beginning that year."""
    panel = pd.DataFrame(
        {"iso3": "SYR", "year": [2009, 2010, 2011], "life_expectancy": [72.0, 72.2, 70.2]}
    )
    conflicts = pd.DataFrame(
        [
            {
                "iso3": "SYR",
                "year": 2011,
                "kind": "began",
                "description": "fighting between the government and Syrian insurgents",
                "url": "https://ucdp.uu.se/conflict/299",
            }
        ]
    )
    with (
        patch("src.api.main._load_panel", return_value=panel),
        patch("src.api.main._load_conflict_events", return_value=conflicts),
    ):
        events = client.get("/api/v1/country/SYR").json()["events"]
    assert [(e["metric"], e["year"], e["label"], e["source"]) for e in events] == [
        ("life_expectancy", 2011, "Conflict began", "UCDP")
    ]


def test_country_detail_names_worldwide_events_without_the_conflict_table():
    """On a fresh clone the conflict table is absent; COVID-19 can still be named."""
    panel = pd.DataFrame({"iso3": "NAM", "year": [2020, 2021], "life_expectancy": [62.0, 59.3]})
    with (
        patch("src.api.main._load_panel", return_value=panel),
        patch("src.api.main._load_conflict_events", return_value=None),
    ):
        events = client.get("/api/v1/country/NAM").json()["events"]
    assert [(e["year"], e["label"]) for e in events] == [(2021, "COVID-19")]
