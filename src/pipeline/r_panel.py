"""Build the copy of the Master Panel that the R hypothesis tests read.

The R analysis (analysis/, Phase 3) reads data/processed/master_panel_r.csv:
the Master Panel plus log columns. Logs are used because income, water and
population span several orders of magnitude (Kuwait has about 7 m³ of
renewable freshwater per person a year, Iceland about 500,000), and in a log
scale a 1% change counts the same for a small country as for a large one.
"""

import numpy as np
import pandas as pd


def build_r_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the panel with the log columns R's regressions use."""
    result = panel.copy()
    # UCDP lists conflicts, not peace: a year it does not list had no conflict.
    for col in ("ucdp_conflict_binary", "ucdp_conflict_count"):
        if col in result.columns:
            result[col] = result[col].fillna(0)
    result["log_gdp_pc_ppp"] = np.log(result["gdp_pc_ppp"])
    # Below 1 m³ per person counts as 1 m³ (log 0), so zero is not minus infinity.
    result["log_freshwater_percap"] = np.log(result["renewable_freshwater_percap"].clip(lower=1))
    return result
