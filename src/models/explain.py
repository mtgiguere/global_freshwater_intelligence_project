"""Explain one country's prediction: which inputs pushed it up, and which pushed it down.

A risk score on its own invites the question "why?". This module answers it with
SHAP values (SHapley Additive exPlanations; Lundberg & Lee 2017), the standard method
for explaining individual predictions from tree-based models such as ours.

The idea, in plain language: start from the model's average prediction across all
countries. Then ask how much each input — freshwater per person, income, conflict
history, groundwater — moved THIS country's prediction away from that average. The
contributions are shared out fairly (using a result from game theory, the Shapley
value), and they always add up exactly to the difference between this country's
prediction and the average. That additivity is what makes it honest to say
"these inputs explain this score".

Limitation: SHAP explains what the MODEL does, not what causes what in the world.
"Large population raised the instability score" means the model learned that pattern
from past data — not that population causes conflict.
"""

import re

import numpy as np
import pandas as pd
import shap

# The Master Panel column behind each real-world variable the models use. Used to look
# up typical values (train_all.py) and to tell whether a country's latest value was
# actually reported (the API). Conflict is not listed: in UCDP data a blank year means
# "no armed conflict", not "unknown".
VARIABLE_SOURCES = {
    "freshwater_percap": "renewable_freshwater_percap",
    "gdp_pc_ppp": "gdp_pc_ppp",
    "population": "population",
    "basic_water_access_pct": "basic_water_access_pct",
    "grace_lwe_anomaly_cm": "grace_lwe_anomaly_cm",
    "fsi_score": "fsi_score",
    "refugee_outflow": "refugee_outflow",
}


def explain_prediction(
    model, row: pd.DataFrame, background: pd.DataFrame | None = None
) -> pd.Series:
    """Return each input's contribution to the prediction for one row.

    Args:
        model: A fitted tree-based model (XGBoost or scikit-learn RandomForest).
        row: A single-row feature DataFrame, with the columns the model was trained on.
        background: Optional reference group. Without it, contributions are measured
            against the model's average over all its training data (decades of history).
            With it, they are measured against the average prediction over these rows —
            the dashboard passes every country's latest row, so a driver reads as
            "compared with the typical country today", matching the typical values it
            displays. (SHAP's "interventional" mode.)

    Returns:
        A Series indexed by feature name. Positive values pushed this prediction above
        the model's average, negative values pushed it below. They sum to
        (this prediction - the average prediction), in the model's own output units.
    """
    if background is None:
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.TreeExplainer(
            model, data=background, feature_perturbation="interventional"
        )
    values = explainer.shap_values(row)
    return pd.Series(values[0], index=row.columns)


def _variable(feature: str) -> str:
    """The real-world variable behind a model feature: strip the log transform and the
    lag / rolling-window suffix (log_freshwater_percap_lag2 -> freshwater_percap)."""
    name = re.sub(r"_(lag\d+|roll\d+_mean)$", "", feature)
    return name.removeprefix("log_")


def describe_drivers(
    contributions: pd.Series,
    row: pd.DataFrame,
    risk_sign: int,
    top: int = 3,
    typical: dict[str, float] | None = None,
    missing: set[str] | None = None,
    min_share: float = 0.25,
) -> list[dict]:
    """Turn raw contributions into one driver per real-world variable.

    The models see some variables several times (last year, two years ago, a rolling
    average). A reader thinks of those as one thing, so their contributions are summed.

    ``risk_sign`` says which way the model's output points: 1 when a higher output means
    more risk (instability, displacement), -1 when it means less (scarcity predicts
    freshwater per person, where more is better). Each driver's ``effect`` is stated in
    terms of RISK — "raises" or "lowers" — because that is what the reader cares about.

    Only the ``top`` strongest drivers are returned, strongest first, whichever direction
    they push: a large push down is as informative as a large push up.

    A driver is also left out when it moved the score less than ``min_share`` of what the
    strongest driver did. Listing an input tells the reader "this mattered"; a runner-up a
    sixth the size of the leader is noise, and two noisy drivers pointing opposite ways in
    two models read as a contradiction. The threshold is relative to the strongest driver,
    not a fixed number, because each model's contributions are in its own units.

    ``typical`` maps each variable to its median in the training data (real-world units),
    shown next to the country's own value so the reader can judge it.

    ``missing`` names variables whose latest value was not reported. The driver shows
    no value ("no data") for them; so does any gap (NaN) in the feature row itself.
    """
    typical = typical or {}
    missing = missing or set()
    by_variable = contributions.groupby(contributions.index.map(_variable)).sum()
    by_variable = by_variable.reindex(by_variable.abs().sort_values(ascending=False).index)
    by_variable = by_variable.head(top)
    if not by_variable.empty:
        by_variable = by_variable[by_variable.abs() >= min_share * by_variable.abs().iloc[0]]
    return [
        {
            "variable": variable,
            "contribution": float(value),
            "effect": "raises" if value * risk_sign > 0 else "lowers",
            "value": None if variable in missing else _last_year_value(row, variable),
            "typical": typical.get(variable),
        }
        for variable, value in by_variable.items()
    ]


def _last_year_value(row: pd.DataFrame, variable: str) -> float | None:
    """Last year's value of a variable (its lag-1 feature), in real-world units.

    Features named log_* hold log(1 + x) — see add_log_transforms — so they are turned
    back into the original units (m³ per person, dollars, people) with exp(v) - 1.
    """
    for feature in row.columns:
        if _variable(feature) == variable and feature.endswith("_lag1"):
            v = float(row[feature].iloc[0])
            if np.isnan(v):
                return None  # an unreported input: "no data"
            return float(np.expm1(v)) if feature.startswith("log_") else v
