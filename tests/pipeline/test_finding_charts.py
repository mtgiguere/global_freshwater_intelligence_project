"""Tests for the findings-page charts (src/pipeline/finding_charts.py).

Each chart must show the same relationship the R hypothesis tests measured, so
the key property is that the slope of the charted points equals the published
beta. The synthetic panels below are built with a known beta, so the expected
answer is exact.
"""

import numpy as np
import pandas as pd

from src.pipeline.finding_charts import (
    ChartSpec,
    binned,
    finding_chart,
    finding_charts,
    groundwater_chart,
    within_residuals,
)


def _synthetic_panel(beta: float = 0.5, seed: int = 0) -> pd.DataFrame:
    """An unbalanced panel: outcome = beta * exposure + country level + year level.

    Countries cover different years, so removing the country and year levels
    takes more than one pass (as in the real panel, where coverage varies).
    Every year is covered by at least three countries, so no row is dropped
    for being the only one in its year.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(12):
        for year in range(1990 + c % 3, 2005 + c % 4):
            exposure = rng.normal()
            rows.append(
                {
                    "iso3": f"C{c:02d}",
                    "year": year,
                    "exposure": exposure,
                    "outcome": beta * exposure + 3.0 * c + 0.2 * (year - 1990),
                }
            )
    return pd.DataFrame(rows)


def test_within_residuals_slope_equals_the_two_way_fixed_effects_beta():
    resid = within_residuals(_synthetic_panel(beta=0.5), "outcome", "exposure")
    slope = (resid["x"] * resid["y"]).sum() / (resid["x"] ** 2).sum()
    assert abs(slope - 0.5) < 1e-8


def test_within_residuals_leaves_out_country_years_missing_either_value():
    # R's regressions skip a country-year with a missing value, so the chart must too.
    panel = _synthetic_panel(beta=0.5)
    panel.loc[0, "outcome"] = np.nan
    panel.loc[1, "exposure"] = np.nan
    resid = within_residuals(panel, "outcome", "exposure")
    assert len(resid) == len(panel) - 2
    slope = (resid["x"] * resid["y"]).sum() / (resid["x"] ** 2).sum()
    assert abs(slope - 0.5) < 1e-8


def test_within_residuals_also_holds_a_control_steady():
    # H4-H6 also hold income steady. Here the exposure moves with income, and
    # income raises the outcome too, so ignoring it would give the wrong slope.
    panel = _synthetic_panel(beta=0.5)
    rng = np.random.default_rng(1)
    panel["income"] = 0.8 * panel["exposure"] + rng.normal(size=len(panel))
    panel["outcome"] += 2.0 * panel["income"]
    resid = within_residuals(panel, "outcome", "exposure", controls=["income"])
    slope = (resid["x"] * resid["y"]).sum() / (resid["x"] ** 2).sum()
    assert abs(slope - 0.5) < 1e-8


def test_within_residuals_leaves_out_a_country_seen_in_only_one_year():
    # A country with one usable year shows no change over time, so R's fixest
    # leaves it out of the count; the chart's dots must add up to the same count.
    panel = _synthetic_panel(beta=0.5)
    lone = pd.DataFrame([{"iso3": "ZZZ", "year": 1995, "exposure": 1.0, "outcome": 9.0}])
    resid = within_residuals(pd.concat([panel, lone], ignore_index=True), "outcome", "exposure")
    assert "ZZZ" not in set(resid["iso3"])
    assert len(resid) == len(panel)


def test_binned_groups_country_years_into_equal_dots_left_to_right():
    resid = within_residuals(_synthetic_panel(beta=0.5), "outcome", "exposure")
    dots = binned(resid, bins=20)
    assert len(dots) == 20
    assert sum(d["n"] for d in dots) == len(resid)
    assert max(d["n"] for d in dots) - min(d["n"] for d in dots) <= 1
    xs = [d["x"] for d in dots]
    assert xs == sorted(xs)


def test_finding_chart_line_has_the_regression_slope_across_the_dots():
    chart = finding_chart(_synthetic_panel(beta=0.5), ChartSpec("outcome", "exposure"))
    assert len(chart["points"]) == 20
    line = chart["line"]
    for point in line:
        assert abs(point["y"] - 0.5 * point["x"]) < 1e-8
    # The line spans the dots, not beyond them.
    assert line[0]["x"] == chart["points"][0]["x"]
    assert line[-1]["x"] == chart["points"][-1]["x"]


def test_finding_chart_shows_a_logged_measure_as_percent_above_or_below_usual():
    # A log difference of r is a change of 100 * (e^r - 1) percent. The line
    # then curves slightly, so it carries enough points to draw the curve.
    panel = _synthetic_panel(beta=0.5)
    plain = finding_chart(panel, ChartSpec("outcome", "exposure"))
    chart = finding_chart(panel, ChartSpec("outcome", "exposure", exposure_scale="log"))
    for shown, raw in zip(chart["points"], plain["points"], strict=True):
        assert abs(shown["x"] - 100 * np.expm1(raw["x"])) < 1e-8
        assert shown["y"] == raw["y"]
    assert len(chart["line"]) > 2
    for point in chart["line"]:
        assert abs(point["y"] - 0.5 * np.log1p(point["x"] / 100)) < 1e-8


def test_finding_chart_shows_a_yes_no_outcome_as_percentage_points_of_chance():
    # H3's outcome is 1 in a year of armed conflict and 0 otherwise, so a
    # leftover of 0.02 means a 2 percentage-point higher chance of conflict.
    panel = _synthetic_panel(beta=0.5)
    plain = finding_chart(panel, ChartSpec("outcome", "exposure"))
    chart = finding_chart(panel, ChartSpec("outcome", "exposure", outcome_scale="chance"))
    for shown, raw in zip(chart["points"], plain["points"], strict=True):
        assert abs(shown["y"] - 100 * raw["y"]) < 1e-8


def _groundwater_panel(beta: float = -0.03) -> pd.DataFrame:
    """Countries whose later income = 0.9 x starting income + beta x groundwater trend + 1.

    The groundwater trend (cm a year) is a straight line through each country's
    GRACE readings, as in analysis/R/models.R (compute_grace_trend).
    """
    rows = []
    for c in range(10):
        rate = -2.0 + 0.4 * c
        base = 8.0 + 0.3 * (c % 4)
        later = 0.9 * base + beta * rate + 1.0
        for year in range(2002, 2025):
            rows.append(
                {
                    "iso3": f"C{c:02d}",
                    "year": year,
                    "grace_lwe_anomaly_cm": rate * (year - 2002),
                    "log_gdp_pc_ppp": base if year <= 2007 else later,
                }
            )
    return pd.DataFrame(rows)


def test_groundwater_chart_has_a_dot_per_country_and_the_published_slope():
    chart = groundwater_chart(_groundwater_panel(beta=-0.03))
    assert len(chart["points"]) == 10
    x = np.array([p["x"] for p in chart["points"]])
    y = np.log1p(np.array([p["y"] for p in chart["points"]]) / 100)
    slope = np.polyfit(x, y, 1)[0]
    assert abs(slope - (-0.03)) < 1e-8


def test_groundwater_chart_line_follows_the_slope_through_the_average_country():
    chart = groundwater_chart(_groundwater_panel(beta=-0.03))
    xs = [p["x"] for p in chart["points"]]
    centre = np.mean(xs)
    assert chart["line"][0]["x"] == min(xs)
    assert chart["line"][-1]["x"] == max(xs)
    for point in chart["line"]:
        assert abs(np.log1p(point["y"] / 100) - (-0.03) * (point["x"] - centre)) < 1e-8


def test_finding_charts_builds_every_finding_from_the_raw_master_panel():
    # The Master Panel holds raw values; the log columns R uses are added here.
    rng = np.random.default_rng(2)
    panel = _groundwater_panel().drop(columns="log_gdp_pc_ppp")
    size = len(panel)
    panel["gdp_pc_ppp"] = rng.uniform(1_000, 50_000, size)
    panel["renewable_freshwater_percap"] = rng.uniform(100, 20_000, size)
    panel["refugee_outflow"] = rng.integers(0, 10_000, size)
    panel["ucdp_conflict_binary"] = rng.integers(0, 2, size)
    for column in ("fsi_score", "basic_water_access_pct", "life_expectancy", "u5mr", "gini"):
        panel[column] = rng.uniform(10, 90, size)
    charts = finding_charts(panel)
    assert set(charts) == {"H1", "H2", "H3", "H4", "H4b", "H5", "H6", "H7"}
    assert len(charts["H7"]["points"]) == 10
