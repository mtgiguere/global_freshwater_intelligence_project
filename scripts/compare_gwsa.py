"""Compare GFIP's risk scores with the UN's Global Water Security 2023 Assessment (GWSA).

GWSA (MacAlister et al., 2023, UNU-INWEH) scores 186 countries out of 100 on ten
components of water security: drinking water, sanitation, health, water quality,
availability, value, governance, human safety, economic safety and resource stability.
High = secure.

GFIP's Compound Risk Score (0-100) forecasts pressure from water scarcity, political
instability and displacement. High = risk.

So if the two agree, they should be NEGATIVELY related: secure countries low-risk.
Where they disagree is the interesting part: each disagreement shows something one
measure captures and the other does not.

GWSA's table is copyright UNU-INWEH (all rights reserved), so it is NOT in this
repository. To run this script, extract Appendix II of the report
(https://unu.edu/inweh/collection/global-water-security-2023-assessment) to
data/raw/gwsa/gwsa2023_appendix2.csv. Only our findings, cited, are published
(docs/GWSA_COMPARISON.md).

Usage (from the project root):
    PYTHONPATH=. python scripts/compare_gwsa.py
"""

import json
from pathlib import Path

import pandas as pd
import pycountry

ROOT = Path(__file__).parent.parent
GWSA_CSV = ROOT / "data" / "raw" / "gwsa" / "gwsa2023_appendix2.csv"
PREDICT_DIR = ROOT / "dashboard" / "public" / "data" / "predict"

COMPONENTS = [
    "drinking_water",
    "sanitation",
    "good_health",
    "water_quality",
    "water_availability",
    "water_value",
    "water_governance",
    "human_safety",
    "economic_safety",
    "resource_stability",
]

# GWSA uses UN official names; a few need help to reach an ISO3 code.
_NAME_FIXES = {
    "State of Palestine": "PSE",
    "Democratic Republic of the Congo": "COD",
    "Democratic People's Republic of Korea": "PRK",
    "Republic of Korea": "KOR",
    "Micronesia (Federated States of)": "FSM",
    "Türkiye": "TUR",
    "Turkiye": "TUR",
    "Turkey": "TUR",
    "Antigua and Barbuda": "ATG",
    "Bolivia (Plurinational State of)": "BOL",
    "Republic of Congo": "COG",
    "Côte d'Ivoire": "CIV",
    "Iran (Islamic Republic of)": "IRN",
    "Lao People's Democratic Republic": "LAO",
    "Venezuela (Bolivarian Republic of)": "VEN",
}


def _clean(name: str) -> str:
    """Undo PDF line-break hyphens ("Bar- buda") and curly apostrophes."""
    return name.replace("- ", "").replace(chr(0x2019), "'")


def _to_iso3(name: str) -> str | None:
    name = _clean(name)
    if name in _NAME_FIXES:
        return _NAME_FIXES[name]
    try:
        return pycountry.countries.lookup(name).alpha_3
    except LookupError:
        try:
            match = pycountry.countries.search_fuzzy(name)[0]
            print(f"  fuzzy match (check): {name} -> {match.alpha_3} {match.name}")
            return match.alpha_3
        except LookupError:
            return None


def _gfip_scores() -> pd.DataFrame:
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in PREDICT_DIR.glob("*.json")]
    return pd.DataFrame(rows)[
        [
            "iso3",
            "country_name",
            "compound_risk_score",
            "scarcity_score",
            "instability_probability",
            "migration_score",
        ]
    ]


def main() -> None:
    gwsa = pd.read_csv(GWSA_CSV)
    gwsa["iso3"] = gwsa["country"].map(_to_iso3)
    unmapped = gwsa.loc[gwsa["iso3"].isna(), "country"].tolist()
    if unmapped:
        raise ValueError(f"unmapped countries — no ISO3 code found: {unmapped}")

    both = gwsa.merge(_gfip_scores(), on="iso3")
    print(f"GWSA countries {len(gwsa)} | GFIP countries matched {len(both)}")

    def rho(a: pd.Series, b: pd.Series) -> float:
        return a.corr(b, method="spearman")

    print("\nSpearman correlation with GWSA national score (negative = agree):")
    for col in [
        "compound_risk_score",
        "scarcity_score",
        "instability_probability",
        "migration_score",
    ]:
        print(f"  {col:26s} {rho(both['national_score'], both[col]):+.2f}")

    full = both[both["components_complete"]]
    print("\nEach GWSA component vs GFIP sub-scores (Spearman):")
    print(f"  {'component':22s} {'scarcity':>9s} {'instab.':>9s} {'migration':>9s} {'CRS':>6s}")
    for c in COMPONENTS:
        print(
            f"  {c:22s} {rho(full[c], full['scarcity_score']):+9.2f}"
            f" {rho(full[c], full['instability_probability']):+9.2f}"
            f" {rho(full[c], full['migration_score']):+9.2f}"
            f" {rho(full[c], full['compound_risk_score']):+6.2f}"
        )

    # Disagreements: rank both measures 0-1 (GWSA flipped so high = insecure).
    both["gwsa_insecurity_rank"] = (-both["national_score"]).rank(pct=True)
    both["gfip_risk_rank"] = both["compound_risk_score"].rank(pct=True)
    both["gap"] = both["gfip_risk_rank"] - both["gwsa_insecurity_rank"]
    cols = ["country_name", "national_score", "level", "compound_risk_score"]
    print("\nGFIP sees MORE risk than GWSA's water-security score suggests:")
    print(both.sort_values("gap", ascending=False).head(12)[cols].to_string(index=False))
    print("\nGWSA sees MORE water insecurity than GFIP's risk score suggests:")
    print(both.sort_values("gap").head(12)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
