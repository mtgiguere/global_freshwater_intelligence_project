"""Instability Risk Predictor — strict TDD.

Model 2 from the project plan: given current water stress, economic conditions,
and conflict history, predict P(political instability onset within 3 years).

What IS unit-testable in an ML model:
  - Target construction (forward-looking label computation)
  - Feature matrix construction (correct columns, no future leakage)
  - Model output schema (probabilities in [0, 1], correct shape)
  - Benchmark: AUC > 0.5 (model beats random on held-out data)

What is NOT unit-testable: exact coefficient values, feature importances,
hyperparameter choices. These are validated by benchmark and evaluation metrics.
"""

import numpy as np
import pandas as pd

from src.models.instability import (
    build_instability_features,
    build_instability_target,
    predict_instability,
    train_instability_model,
)


def _make_stable_panel() -> pd.DataFrame:
    """Panel where no country experiences instability — all targets should be 0."""
    return pd.DataFrame(
        {
            "iso3": ["AAA"] * 10,
            "year": list(range(2000, 2010)),
            "fsi_score": [50.0] * 10,  # flat — no increase
            "ucdp_conflict_binary": [0] * 10,  # no conflict
            "log_freshwater_percap": [7.5] * 10,
            "log_gdp_pc_ppp": [8.0] * 10,
            "log_population": [17.0] * 10,
            "basic_water_access_pct": [80.0] * 10,
            "grace_lwe_anomaly_cm": [0.0] * 10,
        }
    )


def _make_unstable_panel() -> pd.DataFrame:
    """Panel where a country experiences a sudden FSI jump in year 2005."""
    fsi = [50.0, 50.0, 50.0, 55.0, 57.0, 62.0, 63.0, 64.0, 65.0, 66.0]
    return pd.DataFrame(
        {
            "iso3": ["AAA"] * 10,
            "year": list(range(2000, 2010)),
            "fsi_score": fsi,  # jumps >5 points by 2005
            "ucdp_conflict_binary": [0] * 10,
            "log_freshwater_percap": [7.5] * 10,
            "log_gdp_pc_ppp": [8.0] * 10,
            "log_population": [17.0] * 10,
            "basic_water_access_pct": [80.0] * 10,
            "grace_lwe_anomaly_cm": [0.0] * 10,
        }
    )


# ---------------------------------------------------------------------------
# build_instability_target
# ---------------------------------------------------------------------------


def test_build_instability_target_returns_series():
    result = build_instability_target(_make_stable_panel())
    assert isinstance(result, pd.Series)


def test_build_instability_target_stable_country_gets_zero():
    """A country with flat FSI and no conflict must have target = 0."""
    panel = _make_stable_panel()
    target = build_instability_target(panel, horizon_years=3)
    # Rows where target is computable (not the last horizon_years rows) should be 0
    valid = target.dropna()
    assert (valid == 0).all()


def test_build_instability_target_fsi_jump_triggers_instability():
    """An FSI increase > 5 points within the horizon must set target = 1."""
    panel = _make_unstable_panel()
    target = build_instability_target(panel, horizon_years=3)
    # Year 2002: FSI at 50.0. By 2005 it's 62.0 — a jump of 12. Target should be 1.
    assert target.iloc[2] == 1


def test_build_instability_target_last_rows_are_nan():
    """The last horizon_years rows cannot have a target — future not observable."""
    panel = _make_stable_panel()
    target = build_instability_target(panel, horizon_years=3)
    assert target.iloc[-3:].isna().all()


def test_build_instability_target_conflict_onset_triggers_instability():
    """Transition from 0 to 1 in ucdp_conflict_binary within horizon = instability."""
    panel = _make_stable_panel().copy()
    panel.loc[panel["year"] == 2003, "ucdp_conflict_binary"] = 1  # new conflict in 2003
    target = build_instability_target(panel, horizon_years=3)
    # Year 2000: conflict starts in 2003 (within 3 years). Target should be 1.
    assert target.iloc[0] == 1


def test_build_instability_target_conflict_onset_detected_when_peace_years_are_nan():
    """UCDP only lists conflict years: the Master Panel has 1.0 for conflict and NaN
    (not 0) for every peaceful year. A NaN year followed by a conflict year is still a
    new conflict onset. (Before this test, a fixture with explicit 0s hid the fact that
    the onset rule never fired on real data.)"""
    panel = _make_stable_panel().copy()
    panel["ucdp_conflict_binary"] = np.nan
    panel.loc[panel["year"] == 2003, "ucdp_conflict_binary"] = 1.0
    target = build_instability_target(panel, horizon_years=3)
    assert target.iloc[0] == 1


def test_build_instability_target_keeps_panel_index_so_rows_match_features():
    """The target must stay on the panel's own row labels (training drops rows, so
    labels have gaps). A re-indexed target gets joined to the wrong country-years."""
    panel = _make_unstable_panel()
    panel.index = panel.index + 1000
    target = build_instability_target(panel, horizon_years=3)
    # Year 2002 (label 1002): FSI 50 -> 62 by 2005, a jump > 5 points.
    assert target.loc[1002] == 1


# ---------------------------------------------------------------------------
# build_instability_features
# ---------------------------------------------------------------------------


def test_build_instability_features_returns_dataframe():
    panel = _make_stable_panel()
    X = build_instability_features(panel)
    assert isinstance(X, pd.DataFrame)


def test_build_instability_features_contains_water_variables():
    """Water stress variables must appear in the feature matrix."""
    X = build_instability_features(_make_stable_panel())
    assert any("freshwater" in c for c in X.columns)


def test_build_instability_features_no_future_columns():
    """Feature matrix must not contain 'fsi_score' raw (only lagged values)."""
    X = build_instability_features(_make_stable_panel())
    assert "fsi_score" not in X.columns  # raw current FSI is future-leaky as a feature


def test_build_instability_features_leave_unreported_inputs_missing_not_zero():
    """Safe-water access is reported for about a quarter of country-years, the Fragile
    States Index from 2006, satellite groundwater from 2002. Filling those gaps with 0
    told the model "nobody has safe water" for most of history, and it learned that 0
    meant "an early year", not "a dry country". A gap stays a gap: XGBoost learns where
    to send missing values from the data itself."""
    panel = _make_stable_panel()
    panel["basic_water_access_pct"] = np.nan
    X = build_instability_features(panel)
    assert X["basic_water_access_pct_lag1"].isna().all()


def test_build_instability_features_count_a_blank_conflict_year_as_no_conflict():
    """UCDP lists only years with armed conflict, so in the Master Panel a blank
    conflict year means peace, not "unknown". That one gap really is a zero."""
    panel = _make_stable_panel()
    panel["ucdp_conflict_binary"] = np.nan
    X = build_instability_features(panel)
    assert (X["ucdp_conflict_binary_lag1"].iloc[1:] == 0).all()


# ---------------------------------------------------------------------------
# train and predict
# ---------------------------------------------------------------------------


def test_train_instability_model_returns_a_fitted_object():
    """Training must return a fitted model object without crashing."""
    panel = pd.concat([_make_stable_panel(), _make_unstable_panel()], ignore_index=True)
    panel.loc[panel["iso3"] == "AAA", "iso3"] = ["AAA"] * 10 + ["BBB"] * 10
    X = build_instability_features(panel)
    y = build_instability_target(panel)
    valid = y.notna()
    model = train_instability_model(X[valid], y[valid])
    assert model is not None


def test_instability_probabilities_average_out_to_the_real_onset_rate():
    """The dashboard shows this score as a probability ("23% chance within 3 years"),
    so it has to behave like one: across the training data, the average predicted
    probability must match how often onset actually happened. Up-weighting the rare
    positive class (scale_pos_weight) breaks this — it pushed the average to ~34%
    when the true rate was ~8%, telling readers in stable countries they faced a
    coin-flip risk of crisis."""
    n = 400
    X = pd.DataFrame({"stress": np.linspace(0.0, 1.0, n)})
    # 10% onset rate, concentrated where stress is highest (every 2nd row of the top 20%).
    y = pd.Series(0.0, index=X.index)
    y.iloc[-80::2] = 1.0
    model = train_instability_model(X, y)
    mean_prob = predict_instability(model, X).mean()
    assert abs(mean_prob - y.mean()) < 0.02


def test_predict_instability_returns_probabilities_in_0_1():
    """Predictions must be probabilities between 0 and 1."""
    panel = pd.concat([_make_stable_panel(), _make_unstable_panel()], ignore_index=True)
    panel.loc[panel["iso3"] == "AAA", "iso3"] = ["AAA"] * 10 + ["BBB"] * 10
    X = build_instability_features(panel)
    y = build_instability_target(panel)
    valid = y.notna()
    model = train_instability_model(X[valid], y[valid])
    probs = predict_instability(model, X[valid])
    assert isinstance(probs, np.ndarray)
    assert probs.min() >= 0.0
    assert probs.max() <= 1.0
    assert len(probs) == valid.sum()


def test_build_instability_target_window_is_calendar_years_not_rows():
    """Onset "within 3 years" of 2000 means 2001-2003. With 2001 missing from the
    series, counting 3 rows ahead would reach 2004 and wrongly count a 2004 FSI jump."""
    panel = _make_stable_panel()
    panel = panel[panel["year"] != 2001].copy()
    panel.loc[panel["year"] == 2004, "fsi_score"] = 60.0  # jump of 10, but in year 4
    target = build_instability_target(panel, horizon_years=3)
    row_2000 = panel.index[panel["year"] == 2000][0]
    assert target.loc[row_2000] == 0
