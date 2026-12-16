"""Renewable freshwater per person, worked out from FAO's total and UN population."""

import pandas as pd

_M3_PER_KM3 = 1e9


def add_freshwater_percap(panel: pd.DataFrame) -> pd.DataFrame:
    """Return the panel with renewable_freshwater_percap (m³ per person a year) added."""
    result = panel.copy()
    reported = result["total_renewable_water_km3"]
    result["total_renewable_water_km3"] = reported.where(reported > 0)
    # "last" skips blank years, so this is each country's most recent estimate.
    latest = result.sort_values("year").groupby("iso3")["total_renewable_water_km3"].last()
    # Only years FAO lists get a figure. A listed 0 still counts as a listed year.
    supply_km3 = result["iso3"].map(latest).where(reported.notna())
    result["renewable_freshwater_percap"] = supply_km3 * _M3_PER_KM3 / result["population"]
    return result
