"""Backtest the instability model: would it have flagged past crises in time?

For each forecast year, the model is trained only on outcomes known by then (no
leakage — see src/models/backtest.py), forecasts every country, and is scored against
what actually happened over the next three years.

Two numbers per year:
  - Model AUC: given one country that went on to see an onset (a sharp Fragile States
    Index jump or a new armed conflict) and one that did not, how often the model
    ranked the first higher. 0.5 = coin flip, 1.0 = perfect.
  - Baseline AUC: the same, for the simplest alternative anyone could use — ranking
    countries by last year's Fragile States Index. A forecasting model is only worth
    its complexity if it beats this.

Usage (from the project root):
    PYTHONPATH=. python scripts/backtest.py
    PYTHONPATH=. python scripts/backtest.py --without grace_lwe_anomaly_cm_lag1
"""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.models import instability  # noqa: E402
from src.models.backtest import backtest_instability  # noqa: E402
from src.models.train_all import _load_panel, _prepare_panel  # noqa: E402

FORECAST_YEARS = [2010, 2013, 2016, 2019]


def _fsi_last_year(panel: pd.DataFrame, forecast_year: int) -> pd.Series:
    """Each country's Fragile States Index in the year before the forecast."""
    rows = panel[panel["year"] == forecast_year - 1]
    return rows.set_index("iso3")["fsi_score"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--without", nargs="*", default=[], help="feature columns to leave out (ablation)"
    )
    args = parser.parse_args()

    panel = _prepare_panel(_load_panel())
    features = [c for c in instability._FEATURE_COLS if c not in args.without]
    if args.without:
        print(f"Ablation: leaving out {args.without}")

    with patch.object(instability, "_FEATURE_COLS", features):
        for year in FORECAST_YEARS:
            result = backtest_instability(panel, forecast_year=year).dropna(subset=["outcome"])
            result["fsi"] = result["iso3"].map(_fsi_last_year(panel, year))
            scored = result.dropna(subset=["fsi"])
            model_auc = roc_auc_score(scored["outcome"], scored["probability"])
            base_auc = roc_auc_score(scored["outcome"], scored["fsi"])
            print(
                f"\n=== Forecast as of {year} (outcome {year + 1}-{year + 3}) ===\n"
                f"  countries {len(scored)}  |  onsets {int(scored['outcome'].sum())}"
                f"  |  model AUC {model_auc:.3f}  |  FSI baseline AUC {base_auc:.3f}"
            )
            top = scored.sort_values("probability", ascending=False).head(10)
            flagged = ", ".join(
                f"{r.iso3} {r.probability:.0%}{' ✓' if r.outcome == 1 else ''}"
                for r in top.itertuples()
            )
            print(f"  top 10 flagged (✓ = onset happened): {flagged}")
            missed = scored[(scored["outcome"] == 1)].sort_values("probability").head(8)
            print(
                "  lowest-scored countries that DID see an onset: "
                + ", ".join(f"{r.iso3} {r.probability:.0%}" for r in missed.itertuples())
            )


if __name__ == "__main__":
    main()
