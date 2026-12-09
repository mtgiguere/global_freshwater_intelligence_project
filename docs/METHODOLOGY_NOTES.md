# Methodological Notes — Data Limitations Discovered During EDA

These are not engineering bugs. They are scientific observations about the data that
shape how the Phase 3 analysis must be designed and interpreted.

## Annual Averages Mask Seasonal Water Stress

**Discovery (Phase 2 EDA):**
The primary exposure variable — `renewable_freshwater_percap` from AQUASTAT — is an
annual average. This makes countries like India, Pakistan, and the Sahel *appear*
adequately watered when they are effectively bone-dry for 6–9 months of the year.

**The mechanism:**
Monsoon climates receive the majority of annual precipitation in a 60–90 day window.
When the monsoon arrives, the ground is baked hard from months of heat. Water runs off
as floods rather than infiltrating to recharge aquifers. The annual "total" looks fine.
The lived reality is severe seasonal scarcity for most of the year.

**Why this matters for each hypothesis:**
- H1–H4: Cross-sectional correlations between freshwater and human outcomes are
  artificially weakened because the annual average misclassifies seasonally-arid
  countries as water-secure.
- H7 (groundwater): Monsoon countries are among the heaviest aquifer extractors
  precisely *because* surface water is seasonally unreliable. GRACE data reveals
  the depletion that annual averages hide.

**What this means for Phase 3:**
1. Annual freshwater per capita is a necessary but insufficient exposure variable.
2. Fixed effects panel regression partially addresses this by controlling for
   time-invariant country characteristics (including climate type).
3. The SPEI (Standardised Precipitation-Evapotranspiration Index) from CMIP6/WorldClim
   data captures drought duration and intensity at monthly resolution and should be
   included as a supplementary exposure variable in Phase 3 models.
4. A `seasonal_aridity_flag` (see below) should be computed and used as a moderating
   variable — effects of freshwater stress may be stronger in seasonally arid countries.

## The Seasonal Aridity Flag — Plan

**Definition:** A country-year is seasonally arid if it experiences more than 6 months
per year with average precipitation below 50mm (roughly 1.6mm/day — the standard
meteorological dry month threshold).

**Data source:** WorldClim 2.1 — 30-year average monthly precipitation at 2.5 arc-minute
resolution, available as free GeoTIFF downloads at worldclim.org.

**Implementation plan:**
1. Download 12 monthly precipitation GeoTIFFs from WorldClim 2.1.
2. Aggregate each raster to country level (area-weighted mean, same approach as GRACE).
3. For each country: count months where monthly_precip_mm < 50.
4. Output variables:
   - `dry_months_count` — integer 0–12, number of months below threshold
   - `seasonal_aridity_flag` — boolean, True if dry_months_count > 6
5. Add both to the Master Panel as static country-level features (WorldClim is a
   long-term climatological average, not time-varying — join on iso3 only, not year).

**Expected findings:**
Countries flagged: most of MENA, Sahel, Horn of Africa, Pakistan, northwestern India,
Central Asia, northern Mexico, southwestern USA, parts of Brazil (Nordeste), Australia
(interior). These are exactly the countries where the annual freshwater average
misrepresents lived water scarcity.

**Phase 3 moderation analysis:**
Run regressions separately for `seasonal_aridity_flag == True` and `== False`.
The hypothesis is that H1–H5 effect sizes will be significantly larger in the
seasonally-arid group — because in these countries, a reduction in annual freshwater
represents a reduction in an already marginal and unreliable supply, not just a
reduction from abundance.

## Backtest — Would the Instability Model Have Flagged Past Crises?

**Method** (`scripts/backtest.py`, `src/models/backtest.py`): for each forecast year F,
train only on outcomes fully known by F (data through F-1; an outcome for year Y covers
Y+1..Y+3, so it is known only if Y+3 <= F-1), forecast every country from its year-F row,
and score against what happened in F+1..F+3. The baseline ranks countries by last year's
Fragile States Index.

| Forecast as of | Countries | Onsets | Model AUC | FSI baseline AUC |
|---|---|---|---|---|
| 2010 | 171 | 17 | 0.643 | 0.577 |
| 2013 | 173 | 23 | 0.695 | 0.742 |
| 2016 | 173 | 9 | 0.751 | 0.730 |
| 2019 | 173 | 16 | 0.695 | 0.665 |
| **Average** | | | **0.696** | **0.679** |

**Reading it:** modestly better than the obvious baseline in 3 of 4 years. With only 9-23
onsets per year, differences of a few AUC points are within noise. Caught: Syria, Niger and
Bangladesh (2013), Lebanon (2016). Missed: the Arab Spring (Tunisia, Libya at 3% in 2010),
Myanmar 2021 (4%), Sudan 2019.

**Ablations** (average AUC, measured before the missing-values change below): without
GRACE 0.690; without safe-water access 0.720. Both within noise of the full model (then
0.706), so neither input is removed. Known quirk kept on
record: GRACE measures all stored water, so glacier and ice loss (e.g. Norway, -79.6 cm)
looks like groundwater depletion to the model.

## Missing Values Stay Missing (December 2026)

Until December 2026 every model filled unreported inputs with 0. Most inputs cover only
part of history: safe-water access about a quarter of country-years (from 2000), the
Fragile States Index from 2006, GRACE groundwater from 2002. So for most training years
the models saw "nobody has safe water, fragility zero". They learned that those zeros
meant "an early year", and they penalised any country whose data was missing today (for
example Namibia, which reports no "safely managed" water figure). Now gaps stay gaps:
XGBoost and the Random Forest learn from the data which way a missing value should go.
The one exception is armed conflict, where UCDP's blank years mean peace and stay 0.

The scarcity model moved from scikit-learn's GradientBoostingRegressor, which refuses
missing values, to XGBoost with exact splits (the default 256-bin approximation is too
coarse for a forecast this close to last year's value). Before and after, on the same data:

| Model | Measure | Before | After | Baseline |
|---|---|---|---|---|
| Instability | backtest AUC, average of 4 years | 0.706 | 0.696 | 0.679 (FSI) |
| Instability | average probability today vs. real onset rate (8.2%) | 11.5% | 8.4% | |
| Scarcity | RMSE on 2015+ (log m³ per person) | 0.0635 | 0.0624 | 0.1016 (same as last year) |
| Displacement | RMSE on 2015+ (log refugees + 1) | 0.470 | 0.475 | 0.420 (same as last year) |

Ranking accuracy is unchanged within noise, but the instability probabilities are now
honest on average: the old model overstated today's risk by about 40%, and 14 countries
were above a 30% chance against 4 now. Twenty countries changed band on the risk map.

**Open issue — the displacement model loses to "same as last year"**, before and after
this change, and it underestimates the largest crises (Syria about 2.6 million predicted
against 6.5 million). Planned fix: predict the change from last year's count rather than
the count itself, and keep it only if it beats the baseline.

**Earlier figure corrected:** a test-AUC of 0.74 quoted before this backtest came from a
split that trained on 2012-2014 rows whose outcome windows reached into the test years
(slight leakage). The backtest's average (about 0.70) is the honest number.

## H1, H2, H3, H5 Measure Population Growth, Not Changing Water

AQUASTAT's total renewable water resources is a long-term average, fixed for each
country (Egypt: 1.0 billion m³ in every year 1961-2022). With country fixed effects,
the only within-country variation left in log(freshwater per capita) is
-log(population): across the panel the two correlate at -1.000 after demeaning.

So H1, H2, H3 and H5 estimate the association between **population growth on a fixed
water supply** and each outcome. That is a real form of water stress, but it cannot be
separated from every other effect of population growth. For H1 part of the effect is
mechanical, because GDP per capita also divides by population. The scarcity forecast
is likewise, in effect, a population projection over a fixed supply.

Not affected: H4, H4b and H6 (safe-water access varies over time) and H7 (GRACE
storage varies over time).

**Todo: re-test with water that changes.** The standard approach in the literature
uses rainfall and drought shocks, which vary from year to year independently of
population (e.g. Miguel, Satyanath & Sergenti 2004). Candidate open dataset: SPEI
(Standardised Precipitation-Evapotranspiration Index, global gridded, CC BY).
Aggregate to country-year, then re-run H1-H3 and H5 with it as the exposure.

## Known Blind Spots — Shared Water (todo / limitations)

Recorded 2026-12-08 so they are not lost. None are modelled yet.

**1. Upstream dependency (todo).** GFIP treats a country's water as one number. It
does not know who controls it. Egypt gets about 97% of its renewable water from
upstream (the Nile, now regulated by Ethiopia's GERD), and Pakistan about three
quarters (the Indus, under a treaty India declared "in abeyance" in April 2025).
AQUASTAT publishes this as the *dependency ratio*, so it is available. Candidate
input for the instability model, to be tested with the backtest (scripts/backtest.py),
not added on faith.

**2. Disputes inside countries (limitation).** The unit of analysis is the whole
country, so disputes between jurisdictions sharing a river are invisible: the
Colorado River (seven US states, a 1922 compact that over-allocated the river) or
the Cauvery (Karnataka and Tamil Nadu, deadly riots in 2016). The US scores low risk
nationally, which is fair at that level but hides basin-level stress. The literature
suggests institutions (binding agreements, accepted courts) decide whether shared-
water tension stays in courtrooms or turns violent.

**3. News and narratives (scope note).** Rhetoric can raise tension
(Yanagizawa-Drott 2014, on radio in Rwanda) and news text improves conflict
forecasts (Mueller & Rauh 2018, APSR). Note the counterpoint for water: in shared
river basins, cooperative events outnumber conflictive ones roughly two to one
(Wolf et al. 2003), so "water wars" framing may overstate the risk. GDELT-style news
data could sharpen the instability model, which missed fast-moving events like the
Arab Spring. Machine-coded news is noisy and grows in volume over time, so this
would be its own project.
