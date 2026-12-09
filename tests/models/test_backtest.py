"""Backtest — would GFIP have flagged past crises using only the data available then?

The central rule is no leakage: when forecasting "as of" a year, the model may only
learn from outcomes that had already happened by then.
"""

from unittest.mock import patch

import pandas as pd

from src.models.backtest import backtest_instability, outcome_known_by
from src.models.instability import train_instability_model as real_train


def test_an_outcome_is_known_only_once_its_whole_window_has_passed():
    """Forecasting as of 2015 means data through 2014 is available. The outcome for
    year Y covers Y+1 .. Y+3, so it is fully known only if Y+3 <= 2014, i.e. Y <= 2011.
    The 2012 outcome (2013-2015) is not yet known in 2015."""
    years = pd.Series([2010, 2011, 2012, 2013])
    known = outcome_known_by(years, forecast_year=2015, horizon_years=3)
    assert known.tolist() == [True, True, False, False]


def _panel(n_years: int = 20) -> pd.DataFrame:
    """Two countries, 2000-2019, with every column the instability model uses.
    Country BBB starts an armed conflict in 2010 and 2016 so outcomes vary."""
    rows = []
    for iso3 in ["AAA", "BBB"]:
        for i, year in enumerate(range(2000, 2000 + n_years)):
            conflict = 1.0 if iso3 == "BBB" and year in (2010, 2016) else None
            rows.append(
                {
                    "iso3": iso3,
                    "year": year,
                    "fsi_score": 60.0,
                    "ucdp_conflict_binary": conflict,
                    "log_freshwater_percap": 7.0 + 0.01 * i,
                    "log_gdp_pc_ppp": 8.0,
                    "log_population": 16.0,
                    "basic_water_access_pct": 80.0,
                    "grace_lwe_anomaly_cm": 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_backtest_trains_only_on_outcomes_known_by_the_forecast_year():
    """Forecasting as of 2015, the latest trainable row is 2011 (outcome 2012-2014)."""
    seen_years = []

    def recording_train(X, y):
        seen_years.extend(panel.loc[X.index, "year"].tolist())
        return real_train(X, y)

    panel = _panel()
    with patch("src.models.backtest.train_instability_model", side_effect=recording_train):
        backtest_instability(panel, forecast_year=2015)
    assert max(seen_years) == 2011
