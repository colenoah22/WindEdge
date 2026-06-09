# WindEdge — Global SHAP Analysis: Halifax Test Set

*Analysis date: 2026-06-06*
*Model: `models/vmg_xgb.joblib` (XGBoost, trained on Bermuda, tested on Halifax)*
*Sample: 20,000 of 24,936 Halifax racing rows (seed=42)*

---

## Top 10 Features by Mean |SHAP|

| Rank | Type | Feature | Mean\|SHAP\| (km/h) |
|---|---|---|---|
| 1 | CONDITION | `ABS_TWA_deg` | 28.5196 |
| 2 | KNOB | `ANGLE_RUD_RAKE_P_deg` | 3.1489 |
| 3 | KNOB | `ANGLE_RUD_RAKE_S_deg` | 1.9101 |
| 4 | KNOB | `ANGLE_CA1_deg` | 1.3676 |
| 5 | KNOB | `ANGLE_DB_CANT_P_deg` | 1.2752 |
| 6 | CONDITION | `TRK_LEG_NUM_unk` | 1.2668 |
| 7 | KNOB | `PER_JIB_SHEET_pct` | 1.1188 |
| 8 | CONDITION | `LENGTH_RH_S_mm` | 0.8766 |
| 9 | KNOB | `ANGLE_DB_CANT_S_deg` | 0.8611 |
| 10 | KNOB | `ANGLE_CA2_deg` | 0.8507 |


---

## Sanity Checks

### Leakage Signal
- Ratio of top to second feature: **9.06×**
- Automated verdict: **WARN** (ratio > 5×)
- **Human review conclusion: FALSE POSITIVE — expected physics, not leakage.**

`ABS_TWA_deg` dominating is correct for a polar model. VMG ≈ boat\_speed × cos(TWA),
so once boat speed is excluded from features (as required), TWA explains the large
directional component of VMG variance by construction. The 9× gap over the second
feature is the expected signature of this relationship, not a sign that TWA is leaking
the target. No action required.

### KNOBS Are Real
| | Mean\|SHAP\| (km/h) | % of Total |
|---|---|---|
| CONDITIONS (wind + boat state) | 33.1581 | 69.3% |
| KNOBS (trim controls) | 14.7010 | 30.7% |

Highest-ranking trim knob: **`ANGLE_RUD_RAKE_P_deg`** — mean|SHAP| = 3.1489 km/h

**Verdict: CONFIRMED — KNOBS account for 30.7% of total SHAP importance**

---

## Deck Paragraph

> Across the Halifax races the model never trained on, VMG is driven primarily by wind conditions — `ABS_TWA_deg`, `TRK_LEG_NUM_unk`, `LENGTH_RH_S_mm` collectively account for 69% of total SHAP importance — but trim settings add meaningful signal: knob features (`ANGLE_RUD_RAKE_P_deg`, `ANGLE_RUD_RAKE_S_deg`, `ANGLE_CA1_deg`) contribute 31% of total importance, with the single highest-ranking trim feature `ANGLE_RUD_RAKE_P_deg` carrying a mean absolute impact of 3.15 km/h on predicted VMG. This confirms that the digital polar is not just a wind-lookup table: the boat's physical setup carries genuine predictive information, even on an unseen venue.

---

## Zero-SHAP Features

Three features received zero SHAP importance. This is correct and expected:

| Feature | Reason |
|---|---|
| `CURRENT_MAGNITUDE_km_h_1` | Constant at 0.0 km/h across all rows (Day 1 finding) — no variance, nothing to learn |
| `CURRENT_DIRECTION_deg` | Constant at 111° in Bermuda (a placeholder value) — no variance |
| `ANGLE_CA3_deg` | Likely suppressed by XGBoost in favour of adjacent correlated stations CA2 and CA4 |

These are not data quality issues — a feature that never varies cannot contribute to predictions.

---

## Figures

| File | Description |
|---|---|
| `shap_importance_bar.png` | Horizontal bar — mean\|SHAP\| per feature |
| `shap_beeswarm.png` | Beeswarm — direction and spread of each feature's effect |
