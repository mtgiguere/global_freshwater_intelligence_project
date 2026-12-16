# GFIP and the Global Water Security 2023 Assessment — How They Compare

The UN University's Global Water Security 2023 Assessment (GWSA; MacAlister et al., 2023,
UNU-INWEH) scores 186 countries out of 100 on ten components of water security. GFIP's
Compound Risk Score forecasts pressure from water scarcity, political instability and
displacement. We compared the two for the 181 countries both cover, to understand what
each one sees that the other does not.

GWSA's country scores are copyright UNU-INWEH and are not reproduced here. To repeat
this analysis, see `scripts/compare_gwsa.py`.

> MacAlister, C., Baggio, G., Perera, D., Qadir, M., Taing, L., Smakhtin, V. (2023).
> *Global Water Security 2023 Assessment.* United Nations University Institute for Water,
> Environment and Health, Hamilton, Canada.

## Summary

**They measure different, complementary things.** GWSA asks *are people water-secure
today?*, mostly whether they are served with safe water, sanitation, good governance and
protection from disasters. GFIP asks *does natural water scarcity, together with fragility,
point to future instability and displacement?* The two agree moderately (Spearman −0.36;
negative means agreement, since high GWSA = secure and high GFIP = risk).

## Where they line up

| GWSA component | Strongest GFIP match | Spearman |
|---|---|---|
| Water availability | Scarcity score | −0.61 |
| Water resource stability | Scarcity score | −0.50 |
| Water quality | Displacement score | −0.45 |
| Sanitation | Displacement score | −0.40 |
| Drinking water | Displacement score | −0.36 |
| Water value | Displacement score | −0.35 |
| Water governance | Displacement score | −0.35 |

- **The physical side agrees.** GWSA's availability and resource-stability components
  match GFIP's scarcity model, which was built independently from different data. This
  is a useful check on both. Availability agreed less well (−0.55) until December 2026, when
  GFIP began counting rivers that flow in from other countries.
- **Service delivery tracks displacement**, not scarcity. Countries where water and
  sanitation services are poor are the same countries people tend to leave.

## What each one sees that the other doesn't

- **GFIP's instability forecast has little counterpart in GWSA** (strongest match: water
  availability, −0.30; no other component above |0.12|). Political fragility and conflict risk are GFIP's distinct contribution.
- **GWSA's disaster components have no counterpart in GFIP.** Human safety (deaths
  from water-related disasters) and economic safety (flood and drought losses) show no
  relationship with any GFIP score (|ρ| ≤ 0.21). GFIP does not model floods, storms or
  droughts as events.

## Where they disagree most

**GFIP sees more risk than GWSA's score suggests:** Jordan, Kuwait, Israel, the UAE and
Türkiye, along with Algeria, Tunisia, Morocco and conflict-affected Ukraine. Most of the first
group are rated secure or moderately secure by GWSA, despite having very little natural
freshwater. Their security is bought, through desalination, imports and efficient
infrastructure. GFIP looks at the scarcity underneath it. Both are right about
different things. (See the README's Scope section: whether bought security lasts is a
question GFIP does not try to answer.)

**GWSA sees more insecurity than GFIP's score suggests:** small island states (Vanuatu,
Solomon Islands, Saint Kitts and Nevis, Dominica, Sao Tome and Principe) and water-rich tropical
countries (Guyana, Papua New Guinea, Timor-Leste, Liberia). These countries have
plenty of water but poor services or high exposure to storms and floods. GFIP's scarcity
model sees abundant water and scores them low-risk, which is a real limitation:
**abundant water is not the same as water security.**

## Questions this raises (for discussion with the GWSA authors)

1. Would a GWSA-style service-delivery score improve GFIP's displacement forecasts?
2. Does GFIP's instability signal add anything useful to a water-security assessment,
   for example as a forward-looking companion to a snapshot?
3. How should countries whose water security depends on income be treated in a
   forecast?
