"""Download UNHCR refugee statistics via the public API.

No API key required. For each year, one request returns every country of origin
(all destinations combined), giving country-year displacement totals.
API docs: https://api.unhcr.org/docs/refugee-statistics.html

Country codes: UNHCR has its own 3-letter country codes, which differ from ISO
3166-1 for many countries, and some collide with a different country's ISO code
(UNHCR "ARE" is Egypt; ISO "ARE" is the United Arab Emirates; Sudan is UNHCR
"SUD"). An earlier version requested each ISO code as a UNHCR code, which put
Egypt's refugees under the UAE and silently dropped Sudan, Germany and others.
Every API row carries the true ISO code in ``coo_iso``, so we label rows with that.
"""

from pathlib import Path

import pandas as pd
import pycountry
import requests

_API_BASE = "https://api.unhcr.org/population/v1/population/"
_YEAR_START = 2000
_YEAR_END = 2025


def _items_to_rows(items: list[dict]) -> list[dict]:
    """Turn UNHCR API rows into load_unhcr()-compatible rows, keyed by ISO3 (coo_iso)."""
    return [
        {
            "Country": item["coo_iso"],
            "Year": item["year"],
            "Refugees": item.get("refugees") or 0,
            "IDPs": item.get("idps") or 0,
            "AsylumSeekers": item.get("asylum_seekers") or 0,
        }
        for item in items
        # Skip UNHCR's non-country origins (UNK = unknown origin, XXA = stateless).
        if pycountry.countries.get(alpha_3=item["coo_iso"]) is not None
    ]


def _fetch_year(year: int) -> list[dict]:
    """Fetch one year for every country of origin (coo_all) — one row per origin."""
    r = requests.get(
        _API_BASE,
        params={"yearFrom": year, "yearTo": year, "coo_all": "true", "limit": 1000},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["items"]


def download_unhcr(dest_dir: Path) -> Path:
    """Download UNHCR population stats and save as load_unhcr()-compatible CSV."""
    dest = dest_dir / "unhcr_displacement.csv"
    if dest.exists():
        print("  UNHCR — already exists, skipping")
        return dest

    dest_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []
    for year in range(_YEAR_START, _YEAR_END + 1):
        all_records.extend(_items_to_rows(_fetch_year(year)))

    df = pd.DataFrame(all_records).sort_values(["Country", "Year"]).reset_index(drop=True)
    df.to_csv(dest, index=False)
    print(f"  UNHCR — saved ({dest.stat().st_size:,} bytes, {len(df):,} rows)")
    return dest


if __name__ == "__main__":
    raw_dir = Path(__file__).parents[3] / "data" / "raw" / "unhcr"
    print("Downloading UNHCR displacement data...")
    result = download_unhcr(raw_dir)
    print(f"\nDone. File at {result}")
