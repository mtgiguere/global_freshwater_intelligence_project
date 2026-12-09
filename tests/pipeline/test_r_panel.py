"""R panel export — strict TDD, one test at a time.

The hypothesis tests in analysis/ (R) read a CSV copy of the Master Panel with
three log columns added. Building that copy in code, every time the panel is
rebuilt, keeps R from silently testing stale data.
"""

import numpy as np
import pandas as pd

from src.pipeline.r_panel import build_r_panel


def test_build_r_panel_adds_natural_log_of_income():
    """R's regressions use log income, so a 1% change means the same everywhere."""
    panel = pd.DataFrame(
        {
            "iso3": ["NAM"],
            "year": [2020],
            "gdp_pc_ppp": [9800.0],
            "renewable_freshwater_percap": [2500.0],
            "population": [2_500_000.0],
        }
    )
    result = build_r_panel(panel)
    assert result["log_gdp_pc_ppp"].iloc[0] == np.log(9800.0)


def test_build_r_panel_counts_zero_freshwater_as_the_lowest_value_not_minus_infinity():
    """Kuwait's renewable freshwater rounds to zero in some years.

    The log of zero is minus infinity, which would break every regression that
    includes Kuwait. Values below 1 m³ per person are counted as 1 m³, so their
    log is 0: still the lowest value in the panel, and the ordering is kept.
    This matches how the EDA notebook (notebooks/01_eda.ipynb) logs water.
    """
    panel = pd.DataFrame(
        {
            "iso3": ["KWT", "NAM"],
            "year": [1965, 2020],
            "gdp_pc_ppp": [50000.0, 9800.0],
            "renewable_freshwater_percap": [0.0, 2500.0],
            "population": [500_000.0, 2_500_000.0],
        }
    )
    result = build_r_panel(panel)
    assert result["log_freshwater_percap"].tolist() == [0.0, np.log(2500.0)]


def test_build_r_panel_counts_a_blank_conflict_year_as_no_conflict():
    """UCDP lists conflicts, not peace: a country-year it does not list had none.

    In the Master Panel those years are blank. For H3 (water -> conflict) a
    blank must read as "no conflict" (0), or the regression sees only conflict
    years and has nothing to compare them with. This is the one column family
    where blank has a known meaning; every other gap stays a gap.
    """
    panel = pd.DataFrame(
        {
            "iso3": ["NAM", "NAM"],
            "year": [2019, 2020],
            "gdp_pc_ppp": [9800.0, 9500.0],
            "renewable_freshwater_percap": [2500.0, 2450.0],
            "population": [2_500_000.0, 2_540_000.0],
            "ucdp_conflict_binary": [1.0, np.nan],
            "ucdp_conflict_count": [2.0, np.nan],
        }
    )
    result = build_r_panel(panel)
    assert result["ucdp_conflict_binary"].tolist() == [1.0, 0.0]
    assert result["ucdp_conflict_count"].tolist() == [2.0, 0.0]
