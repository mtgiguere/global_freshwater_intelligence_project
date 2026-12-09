"""Tests for src/pipeline/events.py: naming the event behind a sharp jump in a line.

The country history charts mark a year where a line jumps sharply with the event that
happened at the same time (a conflict starting, a worldwide crisis). These tests pin down
which jumps get a label and what the label says.
"""

import pandas as pd

from src.pipeline.events import conflict_events, label_jumps


def _conflict(year=2011, kind="began", **overrides):
    """One conflict event for Syria, as conflict_events() produces them."""
    row = {
        "iso3": "SYR",
        "year": year,
        "kind": kind,
        "description": "fighting between the government and Syrian insurgents",
        "url": "https://ucdp.uu.se/conflict/299",
    }
    return pd.DataFrame([{**row, **overrides}])


def test_label_jumps_names_the_conflict_that_began_the_year_life_expectancy_fell_sharply():
    """Syria's life expectancy fell 2 years in 2011, the year its civil war began."""
    country = pd.DataFrame({"year": [2009, 2010, 2011], "life_expectancy": [72.0, 72.2, 70.2]})
    labels = label_jumps(country, _conflict())
    assert labels == [
        {
            "metric": "life_expectancy",
            "year": 2011,
            "label": "Conflict began",
            "sentence": (
                "Conflict began in 2011: fighting between the government and Syrian insurgents."
            ),
            "source": "UCDP",
            "url": "https://ucdp.uu.se/conflict/299",
        }
    ]


def test_label_jumps_matches_a_conflict_that_began_the_year_before_the_fall():
    """A conflict that starts late in a year often shows up in the next year's figures."""
    country = pd.DataFrame({"year": [2010, 2011, 2012], "life_expectancy": [72.2, 72.0, 70.0]})
    labels = label_jumps(country, _conflict(year=2011))
    assert [(label["year"], label["sentence"]) for label in labels] == [
        (
            2012,
            "Conflict began in 2011: fighting between the government and Syrian insurgents.",
        )
    ]


def test_label_jumps_ignores_a_change_measured_across_a_missing_year():
    """2009 to 2011 is two years of change, not a one-year jump."""
    country = pd.DataFrame({"year": [2008, 2009, 2011], "life_expectancy": [72.4, 72.2, 70.2]})
    assert label_jumps(country, _conflict()) == []


def test_label_jumps_says_when_a_conflict_escalated_to_war():
    """UCDP counts a conflict as a war in years with 1,000 or more battle deaths."""
    country = pd.DataFrame({"year": [2011, 2012], "life_expectancy": [72.0, 70.0]})
    labels = label_jumps(country, _conflict(year=2012, kind="war"))
    assert [(label["label"], label["sentence"]) for label in labels] == [
        (
            "Conflict became a war",
            "Conflict became a war in 2012: fighting between the government and Syrian insurgents.",
        )
    ]


def test_label_jumps_labels_a_fall_in_income_of_a_tenth_or_more():
    """Income is compared in proportion: a 12% fall counts, a 5% fall does not."""
    country = pd.DataFrame({"year": [2010, 2011, 2012], "gdp_pc_ppp": [10_000.0, 9_500.0, 8_360.0]})
    labels = label_jumps(country, _conflict(year=2011))
    assert [(label["metric"], label["year"]) for label in labels] == [("gdp_pc_ppp", 2012)]


def test_label_jumps_labels_a_rise_in_state_fragility_of_four_points_or_more():
    """Higher FSI means more fragile, so the bad direction is up; a fall is not labelled."""
    country = pd.DataFrame({"year": [2010, 2011, 2012], "fsi_score": [88.0, 93.0, 88.0]})
    labels = label_jumps(country, _conflict(year=2011))
    assert [(label["metric"], label["year"]) for label in labels] == [("fsi_score", 2011)]


def test_label_jumps_labels_freshwater_per_person_jumping_either_way():
    """Freshwater per person moves suddenly only when the population does: people fleeing
    (it rises) or returning (it falls). Either way, a 5% jump in a year gets a label."""
    country = pd.DataFrame(
        {"year": [2010, 2011, 2012], "renewable_freshwater_percap": [800.0, 880.0, 830.0]}
    )
    labels = label_jumps(country, _conflict(year=2011))
    assert [label["year"] for label in labels] == [2011, 2012]


def test_label_jumps_names_the_covid_pandemic_for_a_sharp_fall_in_2020_or_2021():
    """Namibia's life expectancy fell sharply in 2021, with no conflict to match."""
    country = pd.DataFrame({"year": [2020, 2021], "life_expectancy": [62.0, 59.3]})
    no_conflicts = _conflict().iloc[0:0]
    assert label_jumps(country, no_conflicts) == [
        {
            "metric": "life_expectancy",
            "year": 2021,
            "label": "COVID-19",
            "sentence": "COVID-19 pandemic (2020-2021).",
            "source": "WHO",
            "url": "https://www.who.int/emergencies/diseases/novel-coronavirus-2019",
        }
    ]


def test_label_jumps_names_the_global_financial_crisis_for_a_sharp_fall_in_2009():
    """Ukraine's income fell by about 15% in 2009, during the world recession."""
    country = pd.DataFrame({"year": [2008, 2009], "gdp_pc_ppp": [14_000.0, 11_900.0]})
    labels = label_jumps(country, _conflict().iloc[0:0])
    assert [(label["label"], label["sentence"], label["source"]) for label in labels] == [
        (
            "Financial crisis",
            "Global financial crisis (2008-2009).",
            "IMF",
        )
    ]


def test_label_jumps_names_the_war_when_several_conflicts_match_one_jump():
    """A minor conflict starting matters less than another one becoming a war."""
    country = pd.DataFrame({"year": [2011, 2012], "life_expectancy": [72.0, 70.0]})
    conflicts = pd.concat(
        [
            _conflict(year=2012, description="a minor insurgency"),
            _conflict(year=2012, kind="war", description="the civil war"),
        ]
    )
    labels = label_jumps(country, conflicts)
    assert [label["label"] for label in labels] == ["Conflict became a war"]


def _prio(**overrides):
    """One conflict-year row of the UCDP/PRIO Armed Conflict Dataset (the columns we use)."""
    row = {
        "conflict_id": 299,
        "location": "Syria",
        "side_a": "Government of Syria",
        "side_b": "Syrian insurgents",
        "incompatibility": 2,
        "territory_name": None,
        "year": 2011,
        "intensity_level": 1,
        "type_of_conflict": 3,
    }
    return {**row, **overrides}


def test_conflict_events_marks_the_first_year_of_a_conflict_as_began():
    prio = pd.DataFrame([_prio(year=2011), _prio(year=2012)])
    assert conflict_events(prio).to_dict("records") == [
        {
            "iso3": "SYR",
            "year": 2011,
            "kind": "began",
            "description": "fighting between the government and Syrian insurgents",
            "url": "https://ucdp.uu.se/conflict/299",
        }
    ]


def test_conflict_events_marks_a_conflict_flaring_again_after_a_quiet_year_as_began():
    """UCDP lists only years with 25+ battle deaths, so a gap means the fighting stopped."""
    prio = pd.DataFrame([_prio(year=2011), _prio(year=2012), _prio(year=2015)])
    assert conflict_events(prio)["year"].tolist() == [2011, 2015]


def test_conflict_events_marks_the_year_a_conflict_became_a_war():
    """Intensity 2 in UCDP is a war: 1,000 or more battle deaths that year."""
    prio = pd.DataFrame(
        [_prio(year=2011), _prio(year=2012, intensity_level=2), _prio(year=2013, intensity_level=2)]
    )
    events = conflict_events(prio)
    assert list(zip(events["year"], events["kind"], strict=True)) == [
        (2011, "began"),
        (2012, "war"),
    ]


def test_conflict_events_names_the_territory_a_conflict_is_fought_over():
    prio = pd.DataFrame(
        [
            _prio(
                location="Ethiopia",
                side_a="Government of Ethiopia",
                side_b="TPLF",
                incompatibility=1,
                territory_name="Tigray",
            )
        ]
    )
    assert conflict_events(prio)["description"].tolist() == [
        "fighting between the government and TPLF over Tigray"
    ]


def test_conflict_events_gives_each_country_in_a_war_between_states_its_own_event():
    """Interstate conflicts list every government involved; UCDP adds former names in
    brackets ("Russia (Soviet Union)"), which the sentence leaves out."""
    prio = pd.DataFrame(
        [
            _prio(
                conflict_id=431,
                location="Afghanistan, Russia (Soviet Union)",
                side_a="Government of Afghanistan",
                side_b="Government of Russia (Soviet Union)",
                type_of_conflict=2,
                year=1979,
            )
        ]
    )
    events = conflict_events(prio)
    assert list(zip(events["iso3"], events["description"], strict=True)) == [
        ("AFG", "fighting between Afghanistan and Russia"),
        ("RUS", "fighting between Afghanistan and Russia"),
    ]


def test_label_jumps_names_a_worldwide_event_before_a_minor_conflict():
    """US life expectancy fell in 2020. UCDP lists the US government's fight with al-Qaida
    (25-999 battle deaths, mostly abroad) as starting in 2019, but the pandemic is the
    event to name. A war (1,000+ battle deaths a year) would still come first."""
    country = pd.DataFrame({"year": [2019, 2020], "life_expectancy": [78.8, 77.0]})
    minor = _conflict(year=2019, description="fighting between the government and al-Qaida")
    assert [label["label"] for label in label_jumps(country, minor)] == ["COVID-19"]


def test_label_jumps_ranks_a_conflict_that_began_as_a_war_above_a_worldwide_event():
    """Ethiopia's Tigray war began in late 2020 with over 1,000 battle deaths; it, not the
    pandemic, is the event to name for 2021."""
    country = pd.DataFrame({"year": [2020, 2021], "life_expectancy": [65.0, 63.0]})
    tigray = _conflict(year=2020, kind="began_as_war", description="fighting over Tigray")
    assert [(label["label"], label["sentence"]) for label in label_jumps(country, tigray)] == [
        (
            "War began",
            "War began in 2020: fighting over Tigray.",
        )
    ]


def test_conflict_events_marks_a_conflict_at_war_in_its_first_year_as_began_as_war():
    prio = pd.DataFrame([_prio(year=2020, intensity_level=2), _prio(year=2021, intensity_level=2)])
    assert conflict_events(prio)["kind"].tolist() == ["began_as_war"]


def test_conflict_events_trims_stray_spaces_from_side_names():
    """UCDP writes "al-Qaida " with a trailing space; the sentence must not show it."""
    prio = pd.DataFrame([_prio(side_b="al-Qaida ")])
    assert conflict_events(prio)["description"].tolist() == [
        "fighting between the government and al-Qaida"
    ]
