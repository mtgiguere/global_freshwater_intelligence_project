"""UNHCR download — the country-labelling step.

The HTTP calls are not unit-tested (see test_download.py). What is tested is the
correctness-critical step: turning API rows into country-year rows.
"""

from src.ingest.download.unhcr import _items_to_rows


def test_unhcr_rows_are_labelled_with_iso3_not_unhcr_country_codes():
    """UNHCR uses its own 3-letter country codes, which differ from ISO 3166-1 for
    many countries — and some collide: UNHCR "ARE" is Egypt, while ISO "ARE" is the
    United Arab Emirates. Each row must be labelled with the ISO code UNHCR provides
    (coo_iso). Labelling by the code we requested put Egypt's refugees under the
    UAE and lost Sudan (UNHCR "SUD") entirely."""
    items = [
        {
            "year": 2022,
            "coo": "ARE",
            "coo_iso": "EGY",
            "refugees": 24390,
            "idps": "0",
            "asylum_seekers": 27834,
        },
        {
            "year": 2022,
            "coo": "SUD",
            "coo_iso": "SDN",
            "refugees": 837188,
            "idps": 3553000,
            "asylum_seekers": 70000,
        },
    ]
    rows = _items_to_rows(items)
    assert [(r["Country"], r["Refugees"]) for r in rows] == [("EGY", 24390), ("SDN", 837188)]


def test_unhcr_rows_skip_origins_that_are_not_countries():
    """UNHCR also reports people of unknown origin (UNK) and stateless people (XXA).
    These matter, but they are not countries, so they have no place in a
    country-year panel."""
    items = [
        {"year": 2022, "coo_iso": "UNK", "refugees": 100},
        {"year": 2022, "coo_iso": "XXA", "refugees": 200},
        {"year": 2022, "coo_iso": "SDN", "refugees": 837188},
    ]
    assert [r["Country"] for r in _items_to_rows(items)] == ["SDN"]
