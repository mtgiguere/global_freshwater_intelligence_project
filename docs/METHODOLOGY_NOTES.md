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
| 2010 | 171 | 17 | 0.665 | 0.577 |
| 2013 | 173 | 23 | 0.783 | 0.742 |
| 2016 | 173 | 9 | 0.742 | 0.730 |
| 2019 | 173 | 16 | 0.738 | 0.665 |
| **Average** | | | **0.732** | **0.679** |

(December 2026 data: income adjusted for local prices, basic drinking water; see "Better
Data" below. Before that change the average was 0.696.)

**Reading it:** better than the obvious baseline in all 4 years. With only 9-23 onsets per
year, differences of a few AUC points are within noise. Caught: Eritrea, Azerbaijan, Syria
and Ukraine in the top ten from 2013, Yemen from 2010. Missed: the Arab Spring (Libya at
0%, Tunisia 3%, Syria 6% in 2010), Myanmar 2021 (2%), Sudan 2019 (9%).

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
against 6.5 million). Resolved by retiring the model: see "Displacement: No Model Beat
'Same as Last Year'" below.

**Earlier figure corrected:** a test-AUC of 0.74 quoted before this backtest came from a
split that trained on 2012-2014 rows whose outcome windows reached into the test years
(slight leakage). The backtest's average (0.70, then 0.73 after the December 2026 data
fixes) is the honest number.

## Better Data: Income Adjusted for Local Prices, Basic Drinking Water (December 2026)

**What changed in the data:**
- **Income** now comes from the World Bank series adjusted for local prices
  (NY.GDP.PCAP.PP.KD, constant 2021 international $). The old series (NY.GDP.PCAP.KD)
  converted at market exchange rates, so it made countries with low prices look poorer
  than their people are. The adjusted series starts in 1990.
- **Drinking water** now uses the WHO/UNICEF "basic" measure (SH.H2O.BASW.ZS: a protected
  source within a 30-minute round trip) instead of "safely managed" (SH.H2O.SMDW.ZS), which
  also needs water-quality testing many countries cannot report. Countries with a value
  in 2015: 174 before, 257 after (World Bank figures, before regional totals are removed).
  The column was renamed `basic_water_access_pct` so its name says what it holds.
- **The World Bank downloader was losing countries.** It asked for "the most recent 65
  values"; the API pages that query wrongly. Asked for an explicit year range, the water
  series returns 259 entries instead of 155. Older series lost little (inequality: 4
  values; farming share: 237).
- **79 World Bank regional totals** ("World", "Sub-Saharan Africa", income groups) had
  three-letter codes and sat in the panel as countries: 274 "countries" became 235.
  They had no conflict, refugee or freshwater data, so they did not enter the models.
- **The R input file** (master_panel_r.csv) was a one-off export from June 2026. The
  panel builder now writes it every time, so R cannot test stale data.
- **Income is no longer required to score a country.** The World Bank publishes no
  adjusted income for Yemen, South Sudan, Eritrea, Venezuela, Cuba or North Korea. Under
  the old rule a forecast started from the last year with an income figure, so the site
  showed Yemen as of 2019, South Sudan as of 2016 and Eritrea as of 2012 while labelling
  them current. All now start from 2023, with income treated as unknown.

**Models**, against the "Missing Values Stay Missing" results above:

| Model | Measure | Before | After | Baseline |
|---|---|---|---|---|
| Instability | backtest AUC, average of 4 years | 0.696 | 0.732 | 0.679 (FSI) |
| Instability | average probability today (real onset rate 8.2%) | 8.4% | 8.7% | |
| Scarcity | RMSE on 2015+ | 0.0624 | 0.0591 | 0.1016 |
| Displacement | RMSE on 2015+ | 0.475 | 0.478 | 0.420 |

"No data" drivers on the forecast pages: 14 before, 18 after, and none is water any more:
9 are GRACE groundwater gaps (mostly small or island countries), 8 are income for the six
countries without a published figure, 1 is Puerto Rico's refugee count.

**Hypotheses re-run in R** (analysis/tests/testthat/):

| | β before | p before | n before | β after | p after | n after |
|---|---|---|---|---|---|---|
| H1 income | 0.469 | <0.001 | 9,562 | 0.314 | 0.012 | 5,716 |
| H2 fragility | -11.06 | 0.004 | 2,902 | unchanged | | |
| H3 conflict | -0.049 | 0.082 | 10,438 | unchanged | | |
| H4 life expectancy | 0.078 | 0.001 | 3,567 | 0.184 | <0.001 | 4,770 |
| H4b child deaths | -0.652 | <0.001 | 3,369 | -1.796 | <0.001 | 4,538 |
| H5 refugees | -0.929 | 0.159 | 2,288 | -0.898 | 0.135 | 3,923 |
| H6 inequality | -0.100 | 0.113 | 1,520 | -0.053 | 0.438 | 1,797 |
| H7 groundwater | -0.030 | 0.041 | 159 | -0.030 | 0.037 | 156 |

- H2 and H3 use neither income nor water access, and came out identical: a check that
  nothing else moved. The June file reproduces every old H1-H6 number exactly.
- H1 is weaker but still significant. It lost the years before 1990, so it now rests on
  about 5,700 country-years instead of 9,600.
- H4 and H4b are larger because "basic" water is a different measure with a different
  spread, and covers more low-income countries. Effects this size are more than water
  alone could explain; they are associations with development as a whole.
- H6 moves further from significance.
- **H7: the old p = 0.041 could not be reproduced.** It was typed in when the dashboard
  was built. With plain lm() errors the June data gives p = 0.120 (December data: 0.089).
  H7 now uses heteroskedasticity-robust errors, which is what "clustered by country",
  the rule every other hypothesis follows, means when each country is one row: p = 0.037.
  **Correction (16 December 2026): H7 is not supported; its sign had been read backwards.
  See "H7: Not Supported" below.**

**Arithmetic corrected:** two findings sentences converted β wrongly. H1 said halving water
per person goes with "roughly 47% lower GDP per person"; with β = 0.469 it was 28%
(0.5^0.469 = 0.72), and with today's β = 0.314 it is 20%. H2 said "about 11 points higher";
β is per natural-log unit, so halving (ln 0.5 = -0.69) gives about 8 points.

## Displacement: No Model Beat "Same as Last Year" (December 2026)

Reproduce with `PYTHONPATH=. python scripts/displacement_experiment.py`.

The displacement model predicted each country's year-end count of refugees abroad
(UNHCR, log(refugees + 1)) from last year's inputs. It lost to the simplest baseline,
"the same as last year", and badly underestimated the largest crises. Before retiring
it, we tested the obvious fix and longer horizons. Train on target years before 2015,
test on 2015 onward; RMSE on log(refugees + 1), lower is better; "big" = crises of
100,000 or more.

**One year ahead** (1,429 test rows, 174 big):

| Variant | RMSE all | RMSE big | Syria 2016 (actual 5.5M) |
|---|---|---|---|
| Same as last year | **0.420** | **0.500** | 4.9M |
| Random Forest, predicts the count (the model on the site) | 0.487 | 0.573 | 2.3M |
| Random Forest, predicts the change from last year | 0.458 | 0.520 | 5.1M |
| XGBoost depth 2, predicts the change | 0.429 | 0.509 | 5.1M |
| Random Forest, predicts the change, without last year's count as an input | 0.429 | 0.504 | 5.6M |

**Further ahead**, predicting the change from the current count:

| Horizon | No change | XGBoost depth 2 | Random Forest | Big crises: no change / best model |
|---|---|---|---|---|
| 3 years | 0.677 | 0.671 | 0.662 | 0.836 / 0.862 |
| 5 years | 0.918 | 0.892 | 0.886 | 1.272 / 1.241 |

Predicting the change fixed the Syria underestimate, but nothing beat "same as last year"
one year ahead, and the 2-3.5% gains at 3-5 years vanish or reverse on the big crises,
the cases that matter. No input foresaw Ukraine 2022 (about 30,000 refugees abroad to 5.7
million in a year). Refugee totals are driven by wars and persecution that yearly water,
income, conflict and fragility data cannot see coming.

**Decision:** the site shows UNHCR's latest count instead of a forecast, labelled with the
year it was counted. Its score is log(refugees + 1) / log(largest count on record + 1),
so 0 = none and 1 = the largest crisis in the data (6.85 million). When a country has no
count, its Compound Risk Score uses the two other parts, their weights scaled up to add
to 100%; every mapped country has a count today. Effects: Syria and Ukraine now show
their real counts (4.9 and 5.2 million at the end of 2025) where the model expected 2.6
and 2.0 million. Puerto Rico's combined score fell from 27.1 to 13.4: UNHCR counts 0
refugees from it (Puerto Ricans are US citizens), where the model had invented 583.
Countries with a few dozen refugees abroad rose slightly (Denmark 18.6 to 24.5), because
the scale now starts at zero rather than at the model's smallest prediction. Sixteen
countries changed band.

**Also fixed:** lag and rolling features looked one *row* back, not one calendar year.
Where rows skip years (training drops rows with no target), "last year" could be older.
They now look up the calendar year and leave a gap when it is missing. The water
scarcity and instability results did not change.

## Event Labels on the Country History Charts (December 2026)

A sharp one-year jump in a history line is ringed and named with an event recorded at
the same time (`src/pipeline/events.py`). Matching dates is not proof of a cause, and
the page says so.

**What counts as a sharp jump**, in plain units: life expectancy falling 1.5 years or
more; income per person falling 10% or more; the Fragile States Index rising 4 points or
more; freshwater per person moving 5% or more either way (it moves suddenly only when
people flee or return). Only the bad direction is labelled, so a recovery is never tied
to a war. Changes across a missing year do not count.

**Which event is named**, biggest first: a UCDP conflict that became a war, or began as
one (1,000+ battle deaths a year), in the same year or the year before; then a worldwide
event in its own years (global financial crisis 2009, COVID-19 2020-2021); then a minor
conflict starting (25-999 deaths). Minor conflicts rank below worldwide events because
UCDP lists some under a government fighting abroad: without this, the US's 2020 fall in
life expectancy was pinned on its conflict with al-Qaida.

**Coverage:** 222 labels in 108 countries from 1990. Natural disasters and epidemics
other than COVID-19 (the Haiti earthquake, Ebola) are not yet named: ReliefWeb's
disasters API now requires an approved app name, which GFIP has requested.

## H7: Not Supported, and a Correction (December 2026)

**What we got wrong.** Until 16 December 2026 GFIP said that countries losing groundwater
faster end up with about 3% *lower* income per extra centimetre lost a year. The data says
about 3% *higher*. The variable was called a "depletion rate", but it is the yearly change
in stored water, so negative means drying out. Its coefficient (-0.030) was read as if
positive meant drying. The R test expected the same wrong sign, so it passed. A review of
the site's text against its own charts caught it: the chart's line was right all along.

**What changed.** The variable is now `grace_trend_cm_yr`, the R test states which sign would
support the hypothesis, and an API test checks that no finding is marked confirmed unless
its sign matches its hypothesis.

**How firm is the opposite pattern?** (`analysis/tests/testthat/test_h7_groundwater.R`)

| Countries | n | β | p |
|---|---|---|---|
| All | 156 | -0.030 | 0.037 |
| Without Greenland | 155 | -0.045 | 0.068 |
| Without Greenland, Iceland, Norway | 153 | -0.095 | 0.002 |
| Without glacier countries | 144 | -0.098 | 0.006 |
| Trend under 1 cm a year either way | 135 | -0.193 | 0.002 |

The sign never changes, but the size varies sixfold. With all countries and a stricter
small-sample error (HC3) p is 0.128. We did not set out to test this direction and have no
tested explanation for it, so it is reported as "not supported", not as a new finding.
GRACE weighs all water, so ice melt counts as groundwater loss.

## Charts on the Findings Page (December 2026)

Each finding card shows the data behind its result (`src/pipeline/finding_charts.py`).
A plain scatter of countries side by side would be the wrong picture: H1-H6 compare each
country with itself over time, after taking out what happened worldwide each year (two-way
fixed effects), and differences between countries are much larger and have many causes.

**H1-H6.** From each country-year, both the water measure and the outcome have the
country's usual level and the year's worldwide level removed (repeated until stable, since
countries cover different years); for H4-H6 the part that moves with income is removed too.
The leftovers are sorted by the water measure and grouped into 20 dots of equal size. By the
Frisch-Waugh-Lovell theorem, the line through these leftovers has exactly the regression's
slope. Countries seen in only one year are left out, as R's fixest does, so the dots add up
to the published number of country-years. Log values are shown as percent above or below
usual; H3's yes/no conflict measure as percentage points of chance.

**H7.** One dot per country: its groundwater trend against its 2018-2024 income compared
with a country of the same 2003-2007 income and an average groundwater trend (the
regression's leftover plus the groundwater part of the fit, a "partial residual" plot).

**Check (December 2026 panel):** every chart's slope and count match the published
results: H1 0.3143 (5,716), H2 -11.059 (2,902), H3 -0.049 (10,438), H4 0.184 (4,770),
H4b -1.796 (4,538), H5 -0.898 (3,923), H6 -0.053 (1,797), H7 -0.030 (156 countries).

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

Not affected: H4, H4b and H6 (drinking-water access varies over time) and H7 (GRACE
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
