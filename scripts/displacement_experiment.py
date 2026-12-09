"""Can any model forecast refugee numbers better than "the same as last year"?

Reproduces the tables in docs/METHODOLOGY_NOTES.md, section "Displacement: No Model
Beat 'Same as Last Year'". The answer was no, so the site shows UNHCR's latest count
instead of a forecast. This script keeps the evidence runnable.

What is predicted: UNHCR's year-end count of people from a country living abroad as
refugees, on the scale log(refugees + 1). Counts run from a few dozen to millions, so
errors are measured on that log scale (an error of 0.1 is roughly 10% either way).

How it is tested: train on rows whose target year is before 2015, score on target years
2015 onward. Every input is looked up by calendar year, never by row position, so a
country with a gap in its records never passes off an older value as last year's.

Variants:
  1. One year ahead: the retired model (Random Forest predicting the count), and models
     predicting the CHANGE from last year's count, against "same as last year".
  2. Three and five years ahead: models predicting the change over the horizon, against
     "no change". "Big" rows are crises of 100,000 refugees or more.

Usage:
    PYTHONPATH=. python scripts/displacement_experiment.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.models.features import add_log_transforms

PANEL = Path(__file__).parents[1] / "data" / "processed" / "master_panel.parquet"
TEST_FROM = 2015
BIG = np.log(100_000 + 1)

# The inputs the retired model used: water per person, income, population, armed conflict,
# state fragility and drinking-water access, plus the refugee count itself.
CONDITIONS = [
    "log_freshwater_percap",
    "log_gdp_pc_ppp",
    "log_population",
    "ucdp_conflict_binary",
    "fsi_score",
    "basic_water_access_pct",
]


def _by_year(panel: pd.DataFrame, col: str, years_back: int) -> np.ndarray:
    """Each row's value of `col` from `years_back` calendar years earlier (NaN if none)."""
    series = panel.set_index(["iso3", "year"])[col]
    wanted = pd.MultiIndex.from_arrays([panel["iso3"], panel["year"] - years_back])
    return series.reindex(wanted).to_numpy()


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _load() -> pd.DataFrame:
    panel = add_log_transforms(pd.read_parquet(PANEL))
    # Keep rows with freshwater data, as model training does.
    panel = panel.dropna(subset=["log_freshwater_percap"]).sort_values(["iso3", "year"])
    panel = panel.reset_index(drop=True)
    # UCDP lists conflicts, not peace: a blank conflict year means no conflict.
    panel["ucdp_conflict_binary"] = panel["ucdp_conflict_binary"].fillna(0)
    panel["log_refugees"] = np.log(panel["refugee_outflow"].clip(lower=0) + 1)
    return panel


def one_year_ahead(panel: pd.DataFrame) -> None:
    """Inputs from last year predict this year's count (or its change from last year)."""
    inputs = pd.DataFrame({f"{c}_lag1": _by_year(panel, c, 1) for c in CONDITIONS})
    inputs["ucdp_conflict_binary_lag2"] = _by_year(panel, "ucdp_conflict_binary", 2)
    inputs["log_freshwater_percap_roll3_mean"] = np.mean(
        [_by_year(panel, "log_freshwater_percap", k) for k in range(1, 4)], axis=0
    )
    last = _by_year(panel, "log_refugees", 1)
    inputs["log_refugee_outflow_lag1"] = last
    y = panel["log_refugees"].to_numpy()

    has_y = ~np.isnan(y)
    train = (panel["year"].to_numpy() < TEST_FROM) & has_y
    test = (panel["year"].to_numpy() >= TEST_FROM) & has_y & ~np.isnan(last)
    train_change = train & ~np.isnan(last)
    change = y - last
    actual, base = y[test], last[test]
    big = actual >= BIG
    iso3, year = panel["iso3"].to_numpy()[test], panel["year"].to_numpy()[test]

    def report(name: str, pred: np.ndarray) -> None:
        syria = np.where((iso3 == "SYR") & (year == 2016))[0]
        syr = f"{np.expm1(pred[syria[0]]) / 1e6:.1f}M" if len(syria) else "n/a"
        print(
            f"  {name:<58} all {_rmse(pred, actual):.3f}  big {_rmse(pred[big], actual[big]):.3f}"
            f"  Syria 2016 {syr}"
        )

    print(f"One year ahead: {int(test.sum())} test rows, {int(big.sum())} big")
    report("Same as last year", base)
    rf = {"n_estimators": 200, "max_depth": 6, "random_state": 42, "n_jobs": -1}
    m = RandomForestRegressor(**rf).fit(inputs[train], y[train])
    report("Random Forest, predicts the count (the retired model)", m.predict(inputs[test]))
    m = RandomForestRegressor(**rf).fit(inputs[train_change], change[train_change])
    report("Random Forest, predicts the change", base + m.predict(inputs[test]))
    m = XGBRegressor(
        n_estimators=300, max_depth=2, learning_rate=0.03, tree_method="exact", random_state=42
    ).fit(inputs[train_change], change[train_change])
    report("XGBoost depth 2, predicts the change", base + m.predict(inputs[test]))
    no_count = inputs.drop(columns=["log_refugee_outflow_lag1"])
    m = RandomForestRegressor(**rf).fit(no_count[train_change], change[train_change])
    report(
        "Random Forest, predicts the change, without last year's count",
        base + m.predict(no_count[test]),
    )


def further_ahead(panel: pd.DataFrame, horizon: int) -> None:
    """This year's conditions and count predict the change over `horizon` years."""
    inputs = panel[[*CONDITIONS, "log_refugees"]].copy()
    inputs["ucdp_conflict_binary_prev"] = _by_year(panel, "ucdp_conflict_binary", 1)
    inputs["log_refugees_prev"] = _by_year(panel, "log_refugees", 1)
    inputs["refugee_momentum3"] = inputs["log_refugees"] - _by_year(panel, "log_refugees", 3)
    target = _by_year(panel, "log_refugees", -horizon)
    now = inputs["log_refugees"].to_numpy()

    rows = ~np.isnan(now) & ~np.isnan(target)
    target_year = panel["year"].to_numpy() + horizon
    train, test = rows & (target_year < TEST_FROM), rows & (target_year >= TEST_FROM)
    change = target - now
    actual, base = target[test], now[test]
    big = actual >= BIG

    m = XGBRegressor(
        n_estimators=300, max_depth=2, learning_rate=0.03, tree_method="exact", random_state=42
    ).fit(inputs[train], change[train])
    xgb = base + m.predict(inputs[test])
    m = RandomForestRegressor(
        n_estimators=300, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1
    ).fit(inputs[train].fillna(-999), change[train])
    rf = base + m.predict(inputs[test].fillna(-999))
    print(
        f"{horizon} years ahead: no change {_rmse(base, actual):.3f}"
        f" (big {_rmse(base[big], actual[big]):.3f})"
        f" | XGBoost {_rmse(xgb, actual):.3f} (big {_rmse(xgb[big], actual[big]):.3f})"
        f" | Random Forest {_rmse(rf, actual):.3f} (big {_rmse(rf[big], actual[big]):.3f})"
    )


if __name__ == "__main__":
    data = _load()
    one_year_ahead(data)
    for h in (3, 5):
        further_ahead(data, h)
