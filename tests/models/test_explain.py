"""Per-country explanations: which inputs pushed a prediction up or down.

The dashboard's "Why this score?" lists the inputs that moved a country's score
most. That is only honest if the contributions account for the whole score — so
the core property tested here is additivity: contributions add up exactly to the
gap between this prediction and the model's average prediction.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from src.models.explain import describe_drivers, explain_prediction


def _fitted_regressor():
    """A small model where `water` drives the target and `noise` is irrelevant."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"water": np.linspace(0, 10, 200), "noise": rng.permutation(200) / 20})
    y = 3.0 * X["water"]
    return GradientBoostingRegressor(random_state=0).fit(X, y), X


def test_contributions_add_up_to_the_gap_from_the_average_prediction():
    model, X = _fitted_regressor()
    row = X.iloc[[150]]
    contributions = explain_prediction(model, row)
    gap = model.predict(row)[0] - model.predict(X).mean()
    assert abs(contributions.sum() - gap) < 1e-6


def test_drivers_combine_the_lags_of_one_variable_into_one_driver():
    """The models see freshwater last year, two years ago and as a 3-year average.
    A reader thinks of that as one thing — freshwater per person — so its
    contributions are summed into a single driver."""
    contributions = pd.Series(
        {
            "log_freshwater_percap_lag1": 0.5,
            "log_freshwater_percap_lag2": 0.2,
            "log_freshwater_percap_roll3_mean": 0.1,
            "log_gdp_pc_ppp_lag1": -0.3,
        }
    )
    row = pd.DataFrame([dict.fromkeys(contributions.index, 1.0)])
    drivers = describe_drivers(contributions, row, risk_sign=1)
    freshwater = next(d for d in drivers if d["variable"] == "freshwater_percap")
    assert abs(freshwater["contribution"] - 0.8) < 1e-9


def test_driver_effect_is_stated_in_terms_of_risk():
    """The scarcity model predicts freshwater per person, where MORE is BETTER, so an
    input that raises its prediction lowers scarcity risk (risk_sign=-1). For the
    instability and displacement models higher output is higher risk (risk_sign=1)."""
    contributions = pd.Series({"log_gdp_pc_ppp_lag1": 0.4})
    row = pd.DataFrame([{"log_gdp_pc_ppp_lag1": 9.0}])
    assert describe_drivers(contributions, row, risk_sign=-1)[0]["effect"] == "lowers"
    assert describe_drivers(contributions, row, risk_sign=1)[0]["effect"] == "raises"


def test_drivers_are_the_strongest_few_strongest_first_in_either_direction():
    """A reader needs the handful of inputs that mattered most, whichever way they
    pushed — a large push down is as informative as a large push up."""
    contributions = pd.Series(
        {
            "log_gdp_pc_ppp_lag1": -0.9,
            "log_population_lag1": 0.5,
            "basic_water_access_pct_lag1": 0.05,
            "grace_lwe_anomaly_cm_lag1": 0.7,
        }
    )
    row = pd.DataFrame([dict.fromkeys(contributions.index, 1.0)])
    drivers = describe_drivers(contributions, row, risk_sign=1, top=3)
    assert [d["variable"] for d in drivers] == ["gdp_pc_ppp", "grace_lwe_anomaly_cm", "population"]


def test_driver_value_is_last_years_value_in_real_world_units():
    """Readers need "3,180 m³ per person", not the model's internal log(1 + x) scale.
    The value shown is last year's (lag 1) — the most recent the model saw."""
    contributions = pd.Series(
        {"log_freshwater_percap_lag1": 0.5, "log_freshwater_percap_lag2": 0.2}
    )
    row = pd.DataFrame(
        [{"log_freshwater_percap_lag1": np.log1p(3180.0), "log_freshwater_percap_lag2": 9.9}]
    )
    driver = describe_drivers(contributions, row, risk_sign=1)[0]
    assert abs(driver["value"] - 3180.0) < 1e-6


def test_driver_shows_the_typical_value_alongside_this_countrys_value():
    """A value means little alone: "-8.8 cm of groundwater" needs "(typical: -1.2)".
    Typical values are medians from the training data, passed in real-world units."""
    contributions = pd.Series({"log_gdp_pc_ppp_lag1": -0.4})
    row = pd.DataFrame([{"log_gdp_pc_ppp_lag1": np.log1p(20_000.0)}])
    driver = describe_drivers(contributions, row, risk_sign=1, typical={"gdp_pc_ppp": 12_000.0})[0]
    assert driver["typical"] == 12_000.0


def test_contributions_can_be_measured_against_a_chosen_reference_group():
    """By default, contributions are measured against the average over ALL training
    data (decades of history). The dashboard shows a country next to the typical
    country TODAY, so it measures against that group instead (the background):
    contributions then add up to the gap between this prediction and the average
    prediction over the background rows."""
    model, X = _fitted_regressor()
    background = X.iloc[100:200]
    row = X.iloc[[20]]
    contributions = explain_prediction(model, row, background=background)
    gap = model.predict(row)[0] - model.predict(background).mean()
    assert abs(contributions.sum() - gap) < 1e-6


def test_driver_value_is_empty_when_the_input_was_missing_not_zero():
    """A variable the API lists as unreported gets no value ("no data"), whatever
    number the feature row holds: showing "safe water access: 0%" for a country with
    no data would be false."""
    contributions = pd.Series({"basic_water_access_pct_lag1": 0.3})
    row = pd.DataFrame([{"basic_water_access_pct_lag1": 0.0}])
    driver = describe_drivers(contributions, row, risk_sign=1, missing={"basic_water_access_pct"})[
        0
    ]
    assert driver["value"] is None


def test_driver_value_is_empty_when_the_feature_row_holds_a_gap():
    """Models now receive unreported inputs as gaps (NaN), not zeros. A gap has no
    value to show, and NaN is not valid JSON, so the driver says "no data" (None)."""
    contributions = pd.Series({"basic_water_access_pct_lag1": 0.3})
    row = pd.DataFrame([{"basic_water_access_pct_lag1": np.nan}])
    driver = describe_drivers(contributions, row, risk_sign=1)[0]
    assert driver["value"] is None


def test_drivers_too_small_to_matter_are_left_out():
    """Listing a driver says "this mattered". When one input dominates, the runners-up
    can be tiny: in Namibia's water forecast, income moved the score about a sixth as
    much as water per person did, yet it was listed beside it, and it pointed the
    opposite way from income in the instability forecast. That read as a contradiction
    when it was really noise. A driver is shown only when it moved the score at least
    a quarter as much as the strongest one. Measuring against the strongest driver,
    not a fixed number, keeps the rule the same for every model, whatever its units."""
    contributions = pd.Series(
        {
            "log_freshwater_percap_lag1": 0.104,
            "log_gdp_pc_ppp_lag1": -0.017,
            "basic_water_access_pct_lag1": 0.016,
        }
    )
    row = pd.DataFrame([dict.fromkeys(contributions.index, 1.0)])
    drivers = describe_drivers(contributions, row, risk_sign=1)
    assert [d["variable"] for d in drivers] == ["freshwater_percap"]
