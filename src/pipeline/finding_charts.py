"""Chart data for the findings page: the pattern behind each hypothesis result.

WHAT THE CHARTS SHOW
H1-H6 were tested with two-way fixed effects (analysis/R/models.R): each country
is compared with itself over time, after removing what happened worldwide in
each year. A plain scatter of countries against each other would show a
different, usually much stronger, pattern (rich countries have both more water
access and longer lives for many reasons), so it would misrepresent what was
tested.

Instead, each chart plots the data the regression actually used. For every
country-year we subtract that country's usual level and that year's worldwide
level from both the exposure and the outcome. What is left is "how far above or
below its usual level this country was, beyond the worldwide trend that year".
By the Frisch-Waugh-Lovell theorem, a straight line fitted through these
leftovers has exactly the slope the regression reported (beta), so the chart
and the published number cannot disagree.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.pipeline.r_panel import build_r_panel

# Removing country and year levels is repeated until nothing changes by more
# than this. In an unbalanced panel (countries cover different years) one pass
# is not enough: taking out year levels slightly disturbs the country levels.
_TOLERANCE = 1e-12
_MAX_PASSES = 1000


@dataclass(frozen=True)
class ChartSpec:
    """Which columns one finding's regression used (see analysis/R and the API's results)."""

    outcome: str
    exposure: str
    controls: tuple[str, ...] = ()
    # How each axis is shown: "plain" keeps the measure's own units (years,
    # index points); "log" turns a log difference into percent above or below
    # usual; "chance" turns a yes/no (1/0) outcome into percentage points of chance.
    exposure_scale: str = "plain"
    outcome_scale: str = "plain"


# Enough points along the fitted line to draw it smoothly when an axis is in percent.
_LINE_POINTS = 25


def _shown(value: float, scale: str) -> float:
    """Convert a leftover to the units the chart shows.

    The regressions use logs of income, water per person and refugee numbers.
    A log difference of r means the value is e^r times its usual level, which is
    100 * (e^r - 1) percent above (or below, when negative) usual. Readers know
    percent; nobody outside statistics reads log points.
    """
    if scale == "log":
        return float(100 * np.expm1(value))
    if scale == "chance":
        return 100 * value
    return value


def _drop_single_observations(panel: pd.DataFrame) -> pd.DataFrame:
    """Leave out countries (and years) with only one usable row, as R's fixest does.

    A country seen in one year shows no change over time, so it adds nothing to
    the slope. fixest drops such rows before counting, so dropping them here
    makes the chart's dots add up to the published number of country-years.
    Dropping a country can leave a year with one row, so this repeats.
    """
    while True:
        size = len(panel)
        for key in ("iso3", "year"):
            panel = panel[panel.groupby(key)[key].transform("size") > 1]
        if len(panel) == size:
            return panel


def within_residuals(
    panel: pd.DataFrame, outcome: str, exposure: str, controls: Sequence[str] = ()
) -> pd.DataFrame:
    """Return each country-year's exposure (x) and outcome (y) net of country and year levels.

    Controls (H4-H6 hold income steady) are taken out as well: after removing
    country and year levels from every column, the part of the exposure and the
    outcome that moves with the controls is removed by least squares. The
    leftovers then carry exactly the regression's slope.
    """
    columns = [outcome, exposure, *controls]
    panel = _drop_single_observations(panel.dropna(subset=columns))
    values = panel[columns].astype(float)
    for _ in range(_MAX_PASSES):
        previous = values
        values = values - values.groupby(panel["iso3"]).transform("mean")
        values = values - values.groupby(panel["year"]).transform("mean")
        if (values - previous).abs().to_numpy().max() < _TOLERANCE:
            break
    if controls:
        held = values[list(controls)].to_numpy()
        for column in (outcome, exposure):
            fit, *_ = np.linalg.lstsq(held, values[column].to_numpy(), rcond=None)
            values[column] = values[column] - held @ fit
    return pd.DataFrame(
        {
            "iso3": panel["iso3"],
            "year": panel["year"],
            "x": values[exposure],
            "y": values[outcome],
        }
    )


def binned(resid: pd.DataFrame, bins: int = 20) -> list[dict]:
    """Group the leftovers into dots of equal size, ordered by the exposure.

    Thousands of country-year points would be an unreadable cloud, so they are
    sorted by the exposure and split into `bins` groups of (nearly) equal size.
    Each dot sits at its group's average exposure and average outcome. This is
    a "binned scatter", a standard way to show a regression's shape.
    """
    ordered = resid.sort_values("x")
    groups = (ordered.iloc[rows] for rows in np.array_split(np.arange(len(ordered)), bins))
    return [
        {"x": float(group["x"].mean()), "y": float(group["y"].mean()), "n": len(group)}
        for group in groups
    ]


def finding_chart(panel: pd.DataFrame, spec: ChartSpec) -> dict:
    """Return the dots and the fitted line for one finding.

    The line is drawn only across the range of the dots, so it never claims
    anything about changes larger than the data contains.
    """
    resid = within_residuals(panel, spec.outcome, spec.exposure, spec.controls)
    slope = float((resid["x"] * resid["y"]).sum() / (resid["x"] ** 2).sum())
    dots = binned(resid)
    points = [
        {
            "x": _shown(d["x"], spec.exposure_scale),
            "y": _shown(d["y"], spec.outcome_scale),
            "n": d["n"],
        }
        for d in dots
    ]
    line = [
        {"x": _shown(x, spec.exposure_scale), "y": _shown(slope * x, spec.outcome_scale)}
        for x in np.linspace(dots[0]["x"], dots[-1]["x"], _LINE_POINTS)
    ]
    return {"points": points, "line": line}


# H7 windows, as in analysis/tests/testthat/test_h7_groundwater.R: GRACE begins
# in 2002, so starting income is the 2003-2007 average and later income the
# 2018-2024 average. A groundwater trend needs at least five years of readings.
_START_YEARS = (2003, 2007)
_LATER_YEARS = (2018, 2024)
_MIN_GRACE_YEARS = 5


def groundwater_chart(panel: pd.DataFrame) -> dict:
    """Return one dot per country for H7, with the fitted line.

    H7 is not a fixed-effects test. Each country is one row: its groundwater
    trend (cm of water a year, from NASA's GRACE satellites; negative means
    the ground is drying out), its starting income and its later income. The
    regression asks whether, among countries that started equally rich, those
    losing groundwater faster ended up poorer.

    The chart keeps the groundwater trend on the horizontal axis as it is, and
    shows on the vertical axis each country's later income compared with a
    country of the same starting income and an average groundwater trend.
    (Statisticians call this a partial residual plot: the leftover from the
    full regression plus the groundwater part of the fit.) A line fitted
    through these dots has exactly the published slope.
    """
    grace = panel.dropna(subset=["grace_lwe_anomaly_cm"])
    grace = grace[grace.groupby("iso3")["iso3"].transform("size") >= _MIN_GRACE_YEARS]
    rate = grace.groupby("iso3")[["year", "grace_lwe_anomaly_cm"]].apply(
        lambda g: np.polyfit(g["year"], g["grace_lwe_anomaly_cm"], 1)[0]
    )

    def mean_income(years: tuple[int, int]) -> pd.Series:
        window = panel[panel["year"].between(*years)]
        return window.groupby("iso3")["log_gdp_pc_ppp"].mean()

    rows = pd.DataFrame(
        {"rate": rate, "start": mean_income(_START_YEARS), "later": mean_income(_LATER_YEARS)}
    ).dropna()
    design = np.column_stack([np.ones(len(rows)), rows["rate"], rows["start"]])
    fit, *_ = np.linalg.lstsq(design, rows["later"].to_numpy(), rcond=None)
    slope = float(fit[1])
    leftover = rows["later"].to_numpy() - design @ fit
    centred = rows["rate"] - rows["rate"].mean()
    partial = leftover + slope * centred.to_numpy()
    points = [
        {"x": float(x), "y": _shown(float(y), "log"), "iso3": iso3}
        for iso3, x, y in zip(rows.index, rows["rate"], partial, strict=True)
    ]
    ends = np.linspace(rows["rate"].min(), rows["rate"].max(), _LINE_POINTS)
    line = [{"x": float(x), "y": _shown(slope * (x - rows["rate"].mean()), "log")} for x in ends]
    return {"points": points, "line": line}


# The regression behind each fixed-effects finding, matching analysis/tests/testthat
# (test_h1_gdp.R, test_h2_h6.R, test_h6_inequality.R) and the API's published results.
# H4-H6 hold income steady. H7 has its own chart (groundwater_chart).
CHART_SPECS: dict[str, ChartSpec] = {
    "H1": ChartSpec("log_gdp_pc_ppp", "log_freshwater_percap", (), "log", "log"),
    "H2": ChartSpec("fsi_score", "log_freshwater_percap", (), "log"),
    "H3": ChartSpec("ucdp_conflict_binary", "log_freshwater_percap", (), "log", "chance"),
    "H4": ChartSpec("life_expectancy", "basic_water_access_pct", ("log_gdp_pc_ppp",)),
    "H4b": ChartSpec("u5mr", "basic_water_access_pct", ("log_gdp_pc_ppp",)),
    "H5": ChartSpec(
        "log_refugee_outflow", "log_freshwater_percap", ("log_gdp_pc_ppp",), "log", "log"
    ),
    "H6": ChartSpec("gini", "basic_water_access_pct", ("log_gdp_pc_ppp",)),
}


def finding_charts(panel: pd.DataFrame) -> dict[str, dict]:
    """Return the chart for every finding, keyed by hypothesis id, from the Master Panel."""
    prepared = build_r_panel(panel)
    # As in test_h2_h6.R: log(count + 1), so a year with no refugees counts as 0.
    prepared["log_refugee_outflow"] = np.log1p(prepared["refugee_outflow"])
    charts = {key: finding_chart(prepared, spec) for key, spec in CHART_SPECS.items()}
    charts["H7"] = groundwater_chart(prepared)
    return charts
