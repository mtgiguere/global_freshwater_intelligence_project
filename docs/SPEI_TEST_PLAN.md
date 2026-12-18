# Drought Re-Test of H1, H2, H3 and H5 — Plan Written Before the Data

**Status:** plan only. Written 18 December 2026, before any drought data was downloaded
or any result seen. Every later change to this plan will be listed at the bottom with
its date and reason, so a reader can tell what was decided before and after the results.

## Why

H1, H2, H3 and H5 use water per person. Its supply figure is a fixed long-term average,
so within a country it changes only as population grows (METHODOLOGY_NOTES.md, "H1, H2,
H3, H5 Measure Population Growth"). These tests cannot say whether *water itself*
matters. Drought can: it changes from year to year and does not depend on population,
income or politics. That makes a drought shock close to a natural experiment, the
approach used by Miguel, Satyanath & Sergenti (2004) and later work.

## The Drought Measure

**SPEI** (Standardised Precipitation-Evapotranspiration Index; Vicente-Serrano et al.
2010): rainfall minus the water the air demands (evapotranspiration), compared with the
same place's own history. 0 is normal; -1 is a moderate drought, about one year in six;
-2 is extreme. Because it includes heat, it captures droughts that rainfall alone misses.

**Source:** SPEIbase (Beguería, Vicente-Serrano and colleagues, CSIC), monthly, 0.5° grid,
from 1901, built from CRU TS weather data with Penman-Monteith evapotranspiration. Data
licence: Open Database License 1.0 on the official page (Google Earth Engine lists CC BY
4.0). Free download, no registration.

**Version: only data computed with the corrected code.** In November 2026 the authors found
that every SPEIbase release from v2.6 to v2.12.0, including the current download (v2.11),
converted evapotranspiration from daily to monthly totals wrongly: each grid cell got one
fixed month length in every month. The fix is in their code from v2.13.0 (v2.13.1, released
18 December 2026, also fixes rare missing values at exactly 0). We will use either their
corrected data release or our own run of their v2.13.1 code on CRU TS 4.10, whichever comes
first, and record which. No earlier version will be used, even as a check.
**Decision (18 December 2026): wait for the authors' corrected release** rather than
compute it here. Nothing depends on speed, and their own release is the version other
researchers will use.

**From grid to country-year** (decided now, before seeing any result):

1. **Timescale:** SPEI-12 for December, which sums the water balance of the whole
   calendar year (January to December).
2. **Weighting:** each grid cell weighted by how many people lived there in 2000
   (GHS-POP, European Commission JRC, CC BY 4.0), so a drought counts where people are.
   Weights are fixed at one year so they cannot move with the outcomes. Without it,
   empty deserts would dominate countries like Egypt, Algeria or Australia.
3. **Same country borders as GRACE** (Natural Earth through regionmask).

## The Four Tests

Two-way fixed effects as before (country and year), errors clustered by country. Each
outcome gets this year's SPEI and last year's, because a drought's effects can arrive
the following year. The **tested number is their sum**: the total effect of one unit
wetter (one standard deviation of a place's usual year-to-year swing).

| | Outcome | Years | If drought harms people, the sum is |
|---|---|---|---|
| H1-D | Income growth: change in log income per person (adjusted for local prices) | from 1991 | positive (wetter, faster growth) |
| H2-D | Fragile States Index | from 2006 | negative (wetter, less fragile) |
| H3-D | Armed conflict in the year (UCDP, yes/no) | from 1946 | negative (wetter, less conflict) |
| H5-D | log(refugees abroad + 1) (UNHCR) | from 2000 | negative (wetter, fewer refugees) |

Each test runs to the last year that both the drought data and the outcome cover.

H1-D uses growth, not the income level, because a drought is a one-off shock: it should
show as a slower year, and the level then carries the loss forward (Dell, Jones & Olken
2012).

**What counts as support:** the sum has the predicted sign and p < 0.05 after a Holm
correction across the four tests (four chances at a false alarm need a stricter bar than
one). A significant result in the wrong direction is reported as "not supported", as H7
is. Every result is published with its 95% confidence interval, including nulls: a narrow
interval around zero is a finding too.

## Checks Decided Now (reported whatever they show)

1. **Countries fed by rivers from upstream.** Drought inside Egypt's borders says nothing
   about the Nile. Re-run without countries that get more than half their water from
   upstream (AQUASTAT's dependency ratio). If results change, river countries need an
   upstream drought measure, which this plan does not build.
2. **Drought years only:** SPEI below -1 as a yes/no in place of the continuous value,
   since harm may begin only past a threshold.
3. **Area weighting** instead of population weighting.
4. **Placebo:** next year's SPEI added. A future drought cannot cause this year's outcome,
   so a clear effect there would point to a flaw in the design.

## Limits Known in Advance

- SPEI is computed from weather-station records interpolated to a grid. Where stations
  are sparse (parts of Africa and the Middle East, often the countries of most interest)
  it is less accurate, and noise in a measure pulls estimates toward zero.
- Country averages hide droughts that hit one region of a large country.
- One-year shocks test sudden drought, not the slow decline of a river or an aquifer.
  A null result would not show that long-term scarcity is harmless.
- Countries can buffer droughts (irrigation, imports, desalination); the tests measure
  what got through.

## What Happens to the Site

Nothing changes until the results exist. Then Matt decides how they appear, with the
current population-based results kept and labelled for what they measure.

## Changes to This Plan

None yet.
