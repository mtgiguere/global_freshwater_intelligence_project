"""Renewable freshwater per person — strict TDD, one test at a time."""

import pandas as pd
import pytest

from src.pipeline.water import add_freshwater_percap


def test_freshwater_per_person_is_total_renewable_water_divided_by_population():
    """Egypt: 57.5 km³ a year shared by 112,618,250 people is 510.6 m³ each. The panel
    counts people one by one (not in thousands); 1 km³ is a billion m³."""
    panel = pd.DataFrame(
        {
            "iso3": ["EGY"],
            "year": [2022],
            "total_renewable_water_km3": [57.5],
            "population": [112_618_250.0],
        }
    )
    result = add_freshwater_percap(panel)
    assert result["renewable_freshwater_percap"].tolist() == pytest.approx([510.574], abs=0.001)


def test_a_revised_supply_estimate_does_not_look_like_the_country_drying_out():
    """FAO lists Bhutan at 95, then 81, then 78 km³. The water did not change; the
    estimate did. Every year uses the latest estimate, so with a steady population
    water per person is steady too."""
    panel = pd.DataFrame(
        {
            "iso3": ["BTN"] * 3,
            "year": [1993, 1994, 2004],
            "total_renewable_water_km3": [95.0, 81.0, 78.0],
            "population": [600_000.0] * 3,
        }
    )
    result = add_freshwater_percap(panel)
    assert result["renewable_freshwater_percap"].tolist() == [130_000.0] * 3


def test_a_total_of_zero_means_fao_has_no_figure_not_that_there_is_no_water():
    """FAO lists Samoa's total as 0 because its parts were never reported. Samoa is a
    rainy island: "no data" is honest, "zero water" would make it the driest place on
    Earth."""
    panel = pd.DataFrame(
        {
            "iso3": ["WSM"],
            "year": [2022],
            "total_renewable_water_km3": [0.0],
            "population": [215_000.0],
        }
    )
    result = add_freshwater_percap(panel)
    assert result["renewable_freshwater_percap"].isna().all()


def test_years_fao_does_not_cover_stay_empty():
    """Population runs to 2025 but FAO's figures stop in 2023. Filling in the later years
    would present a guess as published data. The first years stay filled even if FAO's
    total was incomplete then (Fiji is listed as 0 in 1961): the supply is fixed."""
    panel = pd.DataFrame(
        {
            "iso3": ["FJI"] * 3,
            "year": [1961, 2023, 2024],
            "total_renewable_water_km3": [0.0, 28.55, None],
            "population": [1_000_000.0] * 3,
        }
    )
    result = add_freshwater_percap(panel)
    assert result["renewable_freshwater_percap"].tolist() == pytest.approx(
        [28_550.0, 28_550.0, float("nan")], nan_ok=True
    )
