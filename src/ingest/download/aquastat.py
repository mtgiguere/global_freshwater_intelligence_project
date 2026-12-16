"""Download the AQUASTAT freshwater variables in AQUASTAT's long format.

Two sources, because neither alone has everything we need:

- FAO's own data API (the one behind its AQUASTAT download page) gives TOTAL renewable
  water: rain inside the country plus rivers flowing in from its neighbours.
- The World Bank API gives the two withdrawal variables (it republishes AQUASTAT).

The World Bank also publishes renewable water, but only the INTERNAL part, which leaves
out rivers from upstream. Egypt without the Nile has 1.0 km³ a year instead of 57.5.
This project used that figure until December 2026; see src/ingest/aquastat.py.

Both are saved in one file (Area, Variable Name, Year, Value) for load_aquastat().
"""

import io
from datetime import date
from pathlib import Path

import pandas as pd
import pycountry
import requests

# Pre-built set of valid ISO 3166-1 alpha-3 codes — filters out WB regional aggregates
_VALID_ISO3 = {c.alpha_3 for c in pycountry.countries}

# World Bank indicator codes for the AQUASTAT freshwater variables
_WB_TO_AQUASTAT: dict[str, str] = {
    "ER.H2O.FWTL.K3": "Total freshwater withdrawal",
    "ER.H2O.FWAG.ZS": "Agricultural water withdrawal as % of total freshwater withdrawal",
}

_WB_API = "https://api.worldbank.org/v2/country/all/indicator/{indicator}"


# FAO runs a published SQL query against its AQUASTAT database and returns a CSV.
_FAO_API = "https://api.data.apps.fao.org/api/v2/bigquery"
_FAO_QUERY = (
    "https://data.apps.fao.org/catalog/dataset/945666e6-7803-4621-b8ef-cfd885a84596"
    "/resource/4a000a1b-24f0-4328-aab6-b9b525892090/download/query_en.sql"
)
_FAO_TOTAL_RENEWABLE_WATER = "4188"  # in 10^9 m³ a year, which is the same as km³
_FAO_FIRST_YEAR = 1958

# FAO identifies countries by UN M49 number, which is the ISO 3166-1 numeric code.
_M49_TO_ISO3 = {int(c.numeric): c.alpha_3 for c in pycountry.countries}


def _fetch_fao_total_renewable_water() -> list[dict]:
    r = requests.get(
        _FAO_API,
        params={
            "sql_url": _FAO_QUERY,
            "area": "World",
            "variable": _FAO_TOTAL_RENEWABLE_WATER,
            "year": ",".join(str(y) for y in range(_FAO_FIRST_YEAR, date.today().year + 1)),
            "type": "country",
        },
        timeout=180,
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.content.decode("utf-8")))
    if df.empty:
        raise ValueError("FAO returned no rows for total renewable water")
    units = df["Unit"].unique().tolist()
    if units != ["10^9 m3/year"]:
        raise ValueError(f"FAO changed the unit of total renewable water: {units}")
    iso3 = df["m49"].map(_M49_TO_ISO3)
    unmapped = df.loc[iso3.isna(), "Country"].unique().tolist()
    if unmapped:
        raise ValueError(f"unmapped countries — no ISO3 code found: {unmapped}")
    return pd.DataFrame(
        {
            "Area": iso3,
            "Variable Name": "Total renewable water resources",
            "Year": df["Year"],
            "Value": df["Value"],
            "Symbol": df["Symbol"],  # FAO's quality flag: E estimate, I imputed, X external...
            "Md": "",
        }
    ).to_dict("records")


def _fetch_wb_indicator(indicator: str) -> list[dict]:
    records, page = [], 1
    while True:
        r = requests.get(
            _WB_API.format(indicator=indicator),
            params={"format": "json", "per_page": 1000, "page": page},
            timeout=120,
        )
        r.raise_for_status()
        meta, data = r.json()
        for row in data:
            iso3 = row.get("countryiso3code", "")
            if iso3 not in _VALID_ISO3:  # exclude WB regional aggregates
                continue
            records.append(
                {
                    "Area": iso3,  # use ISO3 code directly — avoids WB name quirks
                    "Variable Name": _WB_TO_AQUASTAT[indicator],
                    "Year": int(row["date"]),
                    "Value": row["value"],
                    "Symbol": "",
                    "Md": "",
                }
            )
        if page >= meta["pages"]:
            break
        page += 1
    return records


def download_aquastat(dest_dir: Path) -> Path:
    """Download total renewable water (FAO) and withdrawals (World Bank) into one file."""
    dest = dest_dir / "aquastat_all.csv"
    if dest.exists():
        print("  AQUASTAT — already exists, skipping")
        return dest

    dest_dir.mkdir(parents=True, exist_ok=True)
    print("  Total renewable water resources (FAO)... downloading")
    all_records = _fetch_fao_total_renewable_water()

    for indicator, variable_name in _WB_TO_AQUASTAT.items():
        print(f"  {variable_name[:50]}... downloading")
        all_records.extend(_fetch_wb_indicator(indicator))

    df = pd.DataFrame(all_records)
    df.to_csv(dest, index=False)
    print(f"  AQUASTAT — saved ({dest.stat().st_size:,} bytes, {len(df):,} rows)")
    return dest


if __name__ == "__main__":
    raw_dir = Path(__file__).parents[3] / "data" / "raw" / "aquastat"
    print("Downloading AQUASTAT (FAO and World Bank APIs)...")
    result = download_aquastat(raw_dir)
    print(f"\nDone. File at {result}")
