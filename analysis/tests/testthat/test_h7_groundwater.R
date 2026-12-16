library(testthat)
library(fixest)
library(dplyr)

source(here::here("R", "load_panel.R"))
source(here::here("R", "models.R"))

skip_if_not(file.exists(panel_path()), "master_panel_r.csv not found -- skipping H7 tests")
panel <- load_panel()

# H7: Groundwater Depletion as the Hidden Accelerant
#
# H7 requires a fundamentally different empirical approach from H1-H6.
# The mechanism operates over 10-30 year horizons:
#   - Countries deplete aquifers today for agriculture
#   - 10-20 years later, groundwater runs out
#   - Agriculture collapses, food prices rise, instability follows
#
# The test: among countries that started equally rich, did those losing water faster
# end up with lower income? This is a conditional growth regression (convergence
# framework):
#   log(income 2018-2024) ~ grace_trend + log(income 2003-2007) + error
#
# READ THE SIGN WITH CARE. grace_trend is the yearly change in stored water:
# NEGATIVE means drying out. So the hypothesis (drying -> poorer) predicts a
# POSITIVE coefficient: a higher trend (less drying) goes with higher income.
#
# RESULT: the coefficient is NEGATIVE. Drying countries ended up richer than their
# starting income predicts, so H7 is NOT supported. Until December 2026 this file
# called the variable a "depletion rate", expected a negative sign, and so counted
# evidence against the hypothesis as support for it.

test_that("H7: groundwater trend is computable", {
  trend <- compute_grace_trend(panel)
  expect_s3_class(trend, "data.frame")
  expect_true("grace_trend_cm_yr" %in% names(trend))
  expect_gte(nrow(trend), 50L)
  n_depleting <- sum(trend$grace_trend_cm_yr < 0, na.rm = TRUE)
  cat(sprintf("\n  Countries with declining groundwater trend: %d/%d (%.0f%%)\n",
              n_depleting, nrow(trend), 100 * n_depleting / nrow(trend)))
  expect_gt(n_depleting, nrow(trend) / 2)
})

# One row per country: groundwater trend, starting income and later income.
h7_rows <- function(panel) {
  mean_income <- function(from, to, name) {
    panel |>
      filter(year >= from, year <= to) |>
      group_by(iso3) |>
      summarise("{name}" := mean(log_gdp_pc_ppp, na.rm = TRUE), .groups = "drop")
  }
  compute_grace_trend(panel) |>
    inner_join(mean_income(2003, 2007, "log_gdp_base"), by = "iso3") |>
    inner_join(mean_income(2018, 2024, "log_gdp_later"), by = "iso3") |>
    filter(!is.na(log_gdp_base), !is.na(log_gdp_later))
}

# Standard errors: every GFIP hypothesis clusters its standard errors by country, so
# that a country whose outcome swings more than others does not make the result look
# more certain than it is. Here each country is one row, so clustering by country is
# the same as heteroskedasticity-robust errors (vcov = "hetero").
fit_h7 <- function(rows) {
  feols(log_gdp_later ~ grace_trend_cm_yr + log_gdp_base, data = rows, vcov = "hetero")
}

report_h7 <- function(label, m) {
  ct <- coeftable(m)["grace_trend_cm_yr", ]
  cat(sprintf("  H7 %-32s beta = %.4f  p = %.3f  n = %d\n",
              label, ct[["Estimate"]], ct[["Pr(>|t|)"]], nobs(m)))
}

test_that("H7 is not supported: drying countries did not end up poorer", {
  m <- fit_h7(h7_rows(panel))
  report_h7("all countries", m)
  # Support would need a positive coefficient. If new data ever flips this sign, the
  # published finding must be rewritten, so this test should fail loudly.
  expect_lt(coef(m)[["grace_trend_cm_yr"]], 0)
})

test_that("H7 sign does not depend on a few extreme countries", {
  # GRACE weighs all water, ice included. The fastest "groundwater" losers are
  # Greenland, Iceland and Norway, most likely melting ice. The size and certainty of
  # the result move a lot when such countries are left out; its sign does not.
  rows <- h7_rows(panel)
  glaciers <- c("ISL", "NOR", "CAN", "USA", "CHL", "ARG", "RUS", "CHE", "AUT",
                "NZL", "TJK", "KGZ", "GRL")
  variants <- list(
    "without Greenland" = filter(rows, iso3 != "GRL"),
    "without the 3 fastest losers" = filter(rows, !iso3 %in% c("GRL", "ISL", "NOR")),
    "without glacier countries" = filter(rows, !iso3 %in% glaciers),
    "trend under 1 cm a year only" = filter(rows, abs(grace_trend_cm_yr) < 1)
  )
  for (label in names(variants)) {
    m <- fit_h7(variants[[label]])
    report_h7(label, m)
    expect_lt(coef(m)[["grace_trend_cm_yr"]], 0)
  }
})

test_that("H7 fragility: model runs and produces a coefficient (direction deferred)", {
  # The H7 fragility channel operates over 10-30 year horizons (project plan).
  # GRACE data spans 2002-2026 -- only 20 years -- and FSI only from 2006.
  # As above, the trend is negative when a country is drying, so "drying -> more
  # fragile" would show as a NEGATIVE coefficient here. Earlier specifications
  # (conditional level, FSI change) did not show it in this window, so there is no
  # evidence for this channel either.
  #
  # Direction test deferred. Will require:
  #   - Distributed lag models (project plan Phase 3)
  #   - Longer time series as GRACE-FO continues to 2040+
  #
  # Testing structure only for now.
  trend <- compute_grace_trend(panel)

  fsi_avg <- panel |>
    filter(year >= 2010, year <= 2023) |>
    group_by(iso3) |>
    summarise(mean_fsi = mean(fsi_score, na.rm = TRUE), .groups = "drop") |>
    filter(!is.na(mean_fsi))

  df <- inner_join(trend, fsi_avg, by = "iso3")
  m  <- lm(mean_fsi ~ grace_trend_cm_yr, data = df)
  beta <- coef(m)[["grace_trend_cm_yr"]]
  cat(sprintf("  H7 (trend -> FSI) beta = %.4f  n=%d  [no claim made]\n", beta, nrow(df)))
  expect_s3_class(m, "lm")
  expect_true("grace_trend_cm_yr" %in% names(coef(m)))
})
