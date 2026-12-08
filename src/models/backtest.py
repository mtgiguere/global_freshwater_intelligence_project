"""Backtest: would GFIP have flagged past crises using only the data available at the time?

A model can look accurate simply because, during evaluation, it was allowed to learn
from information that did not yet exist at the moment it claims to be forecasting.
This is "leakage", and it is the most common way forecasting studies overstate
their skill.

A backtest replays history honestly. Pick a forecast year, say 2015. Pretend it is
2015: the data sources have published up to 2014, and nothing after. Train the model
only on outcomes that were fully known by then, forecast every country, and then —
because it is not really 2015 — check what actually happened in the following years.
Repeating this for several forecast years shows how the model would have performed
in real use.
"""

import pandas as pd

from src.models.instability import (
    build_instability_features,
    build_instability_target,
    predict_instability,
    train_instability_model,
)


def outcome_known_by(years: pd.Series, forecast_year: int, horizon_years: int) -> pd.Series:
    """Which country-years' outcomes were fully known when forecasting in ``forecast_year``.

    Forecasting in year F, data is available through F - 1. The outcome for year Y
    covers years Y+1 .. Y+horizon, so it is known only if Y + horizon <= F - 1.
    Training on any later row would let the model learn from the future.
    """
    return years + horizon_years <= forecast_year - 1


def backtest_instability(
    panel: pd.DataFrame, forecast_year: int, horizon_years: int = 3
) -> pd.DataFrame:
    """Replay one instability forecast as it could have been made in ``forecast_year``.

    The model is trained only on outcomes known by then (see ``outcome_known_by``),
    then forecasts every country from its ``forecast_year`` row — whose inputs are
    the previous year's data. The actual outcome (did a sharp FSI jump or a new armed
    conflict follow within ``horizon_years``?) is returned alongside for scoring.

    Args:
        panel: Master Panel prepared as for training (log transforms added; rows with
            missing freshwater dropped — see train_all._prepare_panel).
        forecast_year: The year to stand in.
        horizon_years: Outcome window, as in ``build_instability_target``.

    Returns:
        One row per country with a ``forecast_year`` row: ``iso3``, ``probability``
        (the forecast), and ``outcome`` (1 = onset happened, 0 = it didn't; NaN if
        the window runs past the end of the data).
    """
    target = build_instability_target(panel, horizon_years=horizon_years)
    X = build_instability_features(panel)
    years = panel.loc[X.index, "year"]
    trainable = target.loc[X.index].notna() & outcome_known_by(years, forecast_year, horizon_years)
    model = train_instability_model(X[trainable], target.loc[X.index][trainable])
    at = years == forecast_year
    return pd.DataFrame(
        {
            "iso3": panel.loc[X.index[at], "iso3"].to_numpy(),
            "probability": predict_instability(model, X[at]),
            "outcome": target.loc[X.index[at]].to_numpy(),
        }
    )
