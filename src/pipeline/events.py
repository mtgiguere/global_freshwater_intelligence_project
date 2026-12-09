"""Name the event behind a sharp jump in a country's history chart.

When a line on the Country history page jumps sharply (life expectancy falls by years,
income collapses), a reader's first question is "what happened?". This module finds
those jumps and, when a recorded event happened at the same time, labels the year with
it, so the chart answers the question instead of leaving the reader to guess.

The page says "at the same time as", never "because of". A war and a fall in
life expectancy in the same year are very likely connected, but this module only checks
dates; it does not and cannot prove a cause.

Events come from:
  - UCDP/PRIO Armed Conflict Dataset (Uppsala Conflict Data Program): the year an armed
    conflict began (25+ battle deaths in a year) or escalated to war (1,000+).
  - A short list of worldwide events (the 2009 financial crisis, the COVID-19 pandemic),
    named when no war matches. ReliefWeb disasters are planned once GFIP has an app name.
"""

import re

import pandas as pd
import pycountry

from src.ingest.download.ucdp import _UCDP_NAME_MAP

# How big a one-year change must be to count as a sharp jump, in plain units a reader
# can check against the chart.
# "units" are measured as a plain difference; "share" as a proportion of last year's
# value, because a $1,000 fall means a crisis in a poor country and little in a rich one.
#   life_expectancy: 1.5 years. In normal times it changes by a few tenths of a year;
#     a fall of 1.5 years in one year happens with wars, epidemics and disasters.
#   gdp_pc_ppp: 10%. Income per person falls by a tenth in a year in deep recessions,
#     wars and collapses; ordinary recessions are a few percent.
#   fsi_score: 4 points on the 0-120 Fragile States Index. Most countries move by a
#     point or two a year; 4 or more is a sharp deterioration.
#   renewable_freshwater_percap: 5%. The water itself is a long-run average, so this
#     line moves only as the population does, a percent or two a year. A 5% jump means
#     people fled (it rises) or returned (it falls), as in Rwanda in 1994-1997.
# The last value is the bad direction: -1 when falling is bad, +1 when rising is bad.
# Only jumps in the bad direction get a label, so a recovery is never tied to a war.
# Freshwater per person is the exception (0: either way), since both directions mean
# people moving.
_JUMPS = {
    "life_expectancy": (1.5, "units", -1),
    "gdp_pc_ppp": (0.10, "share", -1),
    "fsi_score": (4.0, "units", +1),
    "renewable_freshwater_percap": (0.05, "share", 0),
}


# How each kind of conflict event is labelled. The page says once, above the charts, that
# a war is 1,000 or more battle deaths in a year and a conflict 25 or more (UCDP's
# thresholds), and that a matching date is not proof of a cause, so each line stays short.
_CONFLICT_WORDING = {
    "began": "Conflict began",
    "war": "Conflict became a war",
    "began_as_war": "War began",
}


# Events that hit most countries at once, so a sharp fall in those years with no conflict
# to name is very likely tied to them. Each names its own years and an authoritative page.
_WORLD_EVENTS = [
    {
        # The world economy shrank in 2009 for the first time since the Second World War.
        # 2008 is left out: most countries' figures fell in 2009, and the crisis is dated
        # from late 2008.
        "years": {2009},
        "label": "Financial crisis",
        "what": "Global financial crisis (2008-2009)",
        "source": "IMF",
        "url": "https://www.imf.org/en/publications/weo/issues/2016/12/31/crisis-and-recovery",
    },
    {
        "years": {2020, 2021},
        "label": "COVID-19",
        "what": "COVID-19 pandemic (2020-2021)",
        "source": "WHO",
        "url": "https://www.who.int/emergencies/diseases/novel-coronavirus-2019",
    },
]


def label_jumps(country: pd.DataFrame, events: pd.DataFrame) -> list[dict]:
    """Label each sharp jump in one country's lines with an event at the same time.

    Args:
        country: One country's rows: ``year`` plus one column per charted metric.
        events: Events for this country: ``year``, ``kind``, ``description``, ``url``.

    Returns:
        One dict per labelled jump: ``metric``, ``year``, ``label`` (a few words for the
        chart), ``sentence`` (the hover text), ``source`` and ``url``.
    """
    labels = []
    rows = country.sort_values("year").set_index("year")
    for metric, (size, measure, bad) in _JUMPS.items():
        if metric not in rows:
            continue
        # Change from the previous calendar year, looked up by year rather than by row,
        # so a change measured across a missing year never passes for a one-year jump.
        values = rows[metric]
        previous = values.reindex(values.index - 1).to_numpy()
        change = values - previous
        if measure == "share":
            change = change / previous
        for year, step in change.items():
            if not (step * bad if bad else abs(step)) >= size:
                continue
            event = _event_at(events, int(year))
            if event is None:
                continue
            labels.append(
                {
                    "metric": metric,
                    "year": int(year),
                    "label": event["label"],
                    "sentence": f"{event['what']}.",
                    "source": event["source"],
                    "url": event["url"],
                }
            )
    return labels


def _event_at(events: pd.DataFrame, year: int) -> dict | None:
    """The event to name for a jump in `year`, the biggest first.

    Order: a war (1,000+ battle deaths a year), then a worldwide event (a pandemic, a world
    recession), then a minor conflict starting (25-999 deaths). A minor conflict rarely
    moves a whole country's figures, and UCDP lists some under a government that fights
    them abroad (the US against al-Qaida), so a worldwide crisis is the likelier match.
    """
    # Same year or the year before: a conflict that starts late in a year often
    # shows up in the next year's figures, and most figures are annual averages.
    match = events[events["year"].isin([year, year - 1])]
    wars = match[match["kind"].isin(["war", "began_as_war"])]
    if not wars.empty:
        return _conflict_event(wars.iloc[0])
    # Worldwide events match their own years only: they are dated precisely.
    for world in _WORLD_EVENTS:
        if year in world["years"]:
            return world
    if not match.empty:
        return _conflict_event(match.iloc[0])
    return None


def _conflict_event(conflict: pd.Series) -> dict:
    """The label, wording and source for one conflict event."""
    label = _CONFLICT_WORDING[conflict["kind"]]
    return {
        "label": label,
        "what": f"{label} in {conflict['year']}: {conflict['description']}",
        "source": "UCDP",
        "url": conflict["url"],
    }


def conflict_events(prio: pd.DataFrame) -> pd.DataFrame:
    """Turn the UCDP/PRIO Armed Conflict Dataset into dated conflict events per country.

    The dataset has one row per conflict per year with 25 or more battle deaths. The events
    worth naming on a chart are the year a conflict began (or flared up again after a
    quiet year) and the year it became a war.

    Args:
        prio: The UCDP/PRIO Armed Conflict Dataset (one row per conflict-year).

    Returns:
        One row per event: ``iso3``, ``year``, ``kind`` ("began", "began_as_war" or
        "war"), ``description`` (plain words for the hover sentence) and ``url``
        (UCDP's page for the conflict).
    """
    prio = prio.sort_values(["conflict_id", "year"])
    # A conflict "began" in its first year, and again in any year after one or more
    # years with fewer than 25 battle deaths (UCDP leaves those years out).
    previous = prio.groupby("conflict_id")["year"].shift()
    began = previous.isna() | (prio["year"] - previous > 1)
    # It "became a war" in a year at intensity 2 (1,000+ battle deaths) straight after a
    # year at intensity 1 (25-999).
    previous_intensity = prio.groupby("conflict_id")["intensity_level"].shift()
    war = ~began & (prio["intensity_level"] == 2) & (previous_intensity == 1)
    # A conflict at war in its very first year "began as a war": as big an event as one
    # becoming a war, and named as such.
    kind = pd.Series("war", index=prio.index)
    kind[began] = "began"
    kind[began & (prio["intensity_level"] == 2)] = "began_as_war"
    events = prio[began | war].assign(kind=kind)
    rows = []
    for conflict in events.to_dict("records"):
        description = _describe(conflict)
        # "location" lists the governments involved: one country for a civil war, two or
        # more for a war between states. Each of them gets the event.
        for name in conflict["location"].split(","):
            iso3 = _iso3(name.strip())
            if iso3 is None:
                continue
            rows.append(
                {
                    "iso3": iso3,
                    "year": int(conflict["year"]),
                    "kind": conflict["kind"],
                    "description": description,
                    "url": f"https://ucdp.uu.se/conflict/{conflict['conflict_id']}",
                }
            )
    return pd.DataFrame(rows, columns=["iso3", "year", "kind", "description", "url"])


def _iso3(name: str) -> str | None:
    """ISO3 code for a UCDP location name; None for historical entities (e.g. Hyderabad)."""
    # UCDP adds former names in brackets ("Russia (Soviet Union)"); the shared map in the
    # UCDP download script handles those, and pycountry the rest.
    if name in _UCDP_NAME_MAP:
        return _UCDP_NAME_MAP[name]
    return pycountry.countries.lookup(name).alpha_3


def _government(side: str) -> str:
    """'Government of Russia (Soviet Union)' -> 'Russia'."""
    return re.sub(r"\s*\(.*\)", "", side.removeprefix("Government of ")).strip()


def _describe(conflict: dict) -> str:
    """Plain words for who fought whom, and over what, from one UCDP/PRIO row."""
    # Type 2 is a war between states: name both sides. Their territory names are often
    # UCDP shorthand ("Common border"), so they are left out.
    if conflict["type_of_conflict"] == 2:
        sides = [
            _government(g) for side in ("side_a", "side_b") for g in conflict[side].split(", ")
        ]
        return f"fighting between {', '.join(sides[:-1])} and {sides[-1]}"
    words = f"fighting between the government and {conflict['side_b'].strip()}"
    # Incompatibility 1 means the conflict is over territory (UCDP names it);
    # 2 means over who governs, which "fighting between the government and ..." says.
    if conflict["incompatibility"] == 1:
        words += f" over {conflict['territory_name']}"
    return words
