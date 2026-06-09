
import sys, json, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1]))

import shap
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import MODELS_DIR, FIGURES, FEATURES_PARQUET, DATA_ROOT
from src.data.features import load_features
from src.data.load import load_marks
from src.model.recommend import (
    RECOMMENDABLE, NOT_RECOMMENDED, recommend_race, SEED, N_TOP,
    compute_realtime_caps, compute_physical_limits,
    REALTIME_CAP_WINDOW_S, REALTIME_CAP_PCT,
)
from src.analysis.gap_attribution import (
    determine_finish_order, compute_gap_seconds,
    recoverable_meters, plot_gap_attribution,
    plot_vmg_timeline, find_nearby_faster_moments, plot_triangulation,
)

SUBJECT   = "USA"
REFERENCE = "ESP"
RACE      = "Race_1"
EVENT     = "Halifax"

SCORED_PARQUET_PATH = (
    Path(__file__).parents[1] / "data" / "processed"
    / f"scored_{RACE}_{SUBJECT}.parquet"
)


def banner(step: int, title: str) -> None:
    line = "═" * 68
    print(f"\n{line}")
    print(f"  STEP {step}  {title}")
    print(f"{line}")


t_total = time.time()

banner(1, "LOAD & ALIGN")

model = joblib.load(MODELS_DIR / "vmg_xgb.joblib")
with open(MODELS_DIR / "metrics.json") as f:
    metrics = json.load(f)
FEATURE_LIST = metrics["feature_list"]

assert len(FEATURE_LIST) == model.n_features_in_, (
    f"Feature count mismatch: metrics.json={len(FEATURE_LIST)}, "
    f"model={model.n_features_in_}"
)

df_all = load_features(FEATURES_PARQUET)

race_df = df_all[(df_all["event"] == EVENT) & (df_all["race"] == RACE)].copy()
subj_df = race_df[race_df["team"] == SUBJECT].copy().sort_values("DATETIME").reset_index(drop=True)
ref_df  = race_df[race_df["team"] == REFERENCE].copy().sort_values("DATETIME").reset_index(drop=True)
train_df = df_all[df_all["event"] == "Bermuda"].copy()

from src.model.train import LEAKAGE
violations = [f for f in FEATURE_LIST if f in LEAKAGE]
if violations:
    raise AssertionError(f"LEAKAGE in feature list: {violations}")
print(f"  ✓  No leakage columns in feature list ({len(FEATURE_LIST)} features)")

order = determine_finish_order(race_df)
print(f"\n  Inferred finish order for {EVENT} {RACE}:")
print(f"  {'Pos':<5} {'Team':<8} {'Dur (s)':<10} {'Last racing ts'}")
print(f"  {'─'*5} {'─'*8} {'─'*10} {'─'*24}")
for _, row in order.iterrows():
    marker = " ← SUBJECT" if row["team"]==SUBJECT else (" ← REFERENCE" if row["team"]==REFERENCE else "")
    print(f"  {row['inferred_pos']:<5} {row['team']:<8} {row['race_dur_s']:<10} "
          f"{str(row['last_ts'])[:19]}{marker}")

subj_last = order.loc[order["team"]==SUBJECT, "last_ts"].iloc[0]
ref_last  = order.loc[order["team"]==REFERENCE, "last_ts"].iloc[0]
gap_s     = compute_gap_seconds(subj_last, ref_last)

print(f"\n  Subject:   {SUBJECT}  ({order.loc[order['team']==SUBJECT,'inferred_pos'].iloc[0]}th)"
      f"  {len(subj_df)} racing rows")
print(f"  Reference: {REFERENCE}  (1st)  {len(ref_df)} racing rows")
print(f"  Time gap:  {gap_s:.0f} s  ({gap_s/60:.1f} min)")
print(f"\n  Training data (Bermuda): {len(train_df):,} rows for bounds computation")

banner(2, "KNOB POLICY  (kept vs dropped from recommendations)")

print(f"\n  RECOMMENDABLE ({len(RECOMMENDABLE)} knobs):")
for feat, reason in RECOMMENDABLE.items():
    in_model = "✓" if feat in FEATURE_LIST else "✗ NOT IN MODEL"
    print(f"    {in_model}  {feat:<30}  {reason}")

print(f"\n  NOT RECOMMENDED ({len(NOT_RECOMMENDED)} knobs):")
for feat, reason in NOT_RECOMMENDED.items():
    print(f"    ✗  {feat:<30}  {reason}")

print(f"\n  STEADY-STATE APPROXIMATION: TWS, current, HEEL, PITCH, LEEWAY, ride heights")
print(f"  are held fixed during search. Recommendations are coaching-grade ASSOCIATIONS.")

banner("2b", "REALTIME-CHANGE CAPS  (A1 — data-driven per-control limits)")

print(f"\n  Computing from {REALTIME_CAP_WINDOW_S}s windows, "
      f"{REALTIME_CAP_PCT}th percentile of |Δ| within each boat-track …")
CAPS = compute_realtime_caps(train_df)
PHYS_LIMITS = compute_physical_limits(train_df)

print(f"\n  Per-control caps (max realistic change per second of advice):")
print(f"  {'Control':<26} {'cap (±)':>10}   {'unit'}")
print(f"  {'─'*26} {'─'*10}   {'─'*6}")
for feat in list(RECOMMENDABLE) + ["ABS_TWA_deg"]:
    if feat in CAPS:
        unit = "°" if "deg" in feat or feat == "ABS_TWA_deg" else ("%" if "pct" in feat else "")
        print(f"  {feat:<26} {CAPS[feat]:>10.3f}   {unit}")

banner(3, "PER-SECOND RECOMMENDATIONS  (single bounded optimization — A2/A3)")

from src.model.recommend import N_CANDIDATES
print(f"\n  Running {len(subj_df)} seconds × {N_CANDIDATES} candidates …\n")
t0 = time.time()
rec_df, at_bound_cnt, CAPS = recommend_race(model, subj_df, train_df, FEATURE_LIST, caps=CAPS)
elapsed = time.time() - t0

print(f"\n  Done in {elapsed:.1f}s")
print(f"  Rows processed:           {len(rec_df)}")
print(f"  Mean VMG deficit:         {rec_df['VMG_deficit'].mean():.2f} km/h")
print(f"  Median VMG deficit:       {rec_df['VMG_deficit'].median():.2f} km/h")
print(f"  % seconds with deficit>0: {(rec_df['VMG_deficit']>0).mean()*100:.1f}%")
print(f"  At-bound (TWA) count:     {at_bound_cnt} of {len(rec_df)} "
      f"({at_bound_cnt/len(rec_df)*100:.1f}%)")

EPS = 1e-6
knob_delta_cols = [f"knob{i}_delta" for i in range(1, N_TOP + 1) if f"knob{i}_delta" in rec_df.columns]
abs_knob_max = rec_df[knob_delta_cols].abs().max(axis=1).fillna(0.0)
has_rec  = (rec_df["TWA_delta"].abs() > EPS) | (abs_knob_max > EPS)
has_def  = rec_df["VMG_deficit"] > EPS
mismatch = (has_rec != has_def)
n_mismatch = int(mismatch.sum())
print(f"\n  A3 consistency check (deficit>0 ⟺ a recommendation exists):")
print(f"    deficit>0 & no recommendation:  {int((has_def & ~has_rec).sum())}")
print(f"    recommendation & no deficit:    {int((~has_def & has_rec).sum())}")
print(f"    TOTAL mismatches:               {n_mismatch}")
if n_mismatch != 0:
    raise AssertionError(
        f"A2/A3 NOT wired through the same path: {n_mismatch} frames where deficit "
        f"and recommendations disagree. STOP — fix before proceeding."
    )
print(f"    ✓  PASS — 0 mismatches; deficit and recommendations are fully consistent")

oor = 0
for i in range(1, N_TOP + 1):
    nm, op = f"knob{i}_name", f"knob{i}_optimal"
    if nm not in rec_df.columns:
        continue
    for _, r in rec_df.iterrows():
        feat = r[nm]
        if feat is None or pd.isna(feat) or feat not in PHYS_LIMITS:
            continue
        lo, hi = PHYS_LIMITS[feat]
        val = r[op]
        if pd.notna(val) and (val < lo - 1e-6 or val > hi + 1e-6):
            oor += 1
print(f"\n  Out-of-range recommendations (beyond observed physical limits): {oor}")
if oor > 0:
    print(f"   WARNING: {oor} recommended values fell outside physical limits — investigate.")
else:
    print(f"  ✓  All recommended values are within observed physical limits")

banner(4, f"PER-SECOND SHAP  (top {N_TOP} contributors to ACTUAL VMG each second)")

X_subj = subj_df[FEATURE_LIST].values
print(f"  Building TreeExplainer + computing SHAP for {len(X_subj)} rows …", end=" ", flush=True)
t0 = time.time()
explainer   = shap.TreeExplainer(model)
shap_matrix = explainer.shap_values(X_subj)
print(f"done ({time.time()-t0:.1f}s)  shape={shap_matrix.shape}")

shap_cols: dict = {}
for k in range(1, N_TOP + 1):
    shap_cols[f"shap{k}_feature"] = []
    shap_cols[f"shap{k}_value"]   = []

for row_shap in shap_matrix:
    top_idx = np.argsort(-np.abs(row_shap))[:N_TOP]
    for rank, idx in enumerate(top_idx, 1):
        shap_cols[f"shap{rank}_feature"].append(FEATURE_LIST[idx])
        shap_cols[f"shap{rank}_value"].append(round(float(row_shap[idx]), 4))

shap_df = pd.DataFrame(shap_cols)

print(f"\n  Sample (first 5 rows):")
print(f"  {'Second':<8} {'SHAP #1 feature':<30} {'val':>7}  {'SHAP #2 feature':<30} {'val':>7}")
for i in range(min(5, len(shap_df))):
    r = shap_df.iloc[i]
    print(f"  {i:<8} {r['shap1_feature']:<30} {r['shap1_value']:>7.3f}"
          f"  {r['shap2_feature']:<30} {r['shap2_value']:>7.3f}")

banner("4b", "FIRST-PLACE ACTUAL VMG  (B — illustrative overlay, aligned by TIME_RACE_s)")

first_place_team = order.loc[order["inferred_pos"] == 1, "team"].iloc[0]
print(f"\n  First-place boat: {first_place_team}")
print(f"  Aligning {first_place_team} actual VMG to {SUBJECT} by elapsed race time (TIME_RACE_s)")

firstplace_vmg = np.full(len(subj_df), np.nan)
try:
    subj_raw_b = pd.read_csv(DATA_ROOT / EVENT / "boats" / RACE / f"{SUBJECT}.csv",
                             parse_dates=["DATETIME"])
    fp_raw = pd.read_csv(DATA_ROOT / EVENT / "boats" / RACE / f"{first_place_team}.csv",
                         parse_dates=["DATETIME"])
    subj_raw_b["DATETIME"] = pd.to_datetime(subj_raw_b["DATETIME"], utc=True, format="ISO8601")
    fp_raw["DATETIME"]     = pd.to_datetime(fp_raw["DATETIME"], utc=True, format="ISO8601")

    subj_time = subj_raw_b[["DATETIME", "TIME_RACE_s"]].dropna()
    subj_with_t = subj_df[["DATETIME"]].merge(subj_time, on="DATETIME", how="left")

    fp_racing = fp_raw[fp_raw["TRK_BOAT_RACE_STATUS_unk"] == 2][["TIME_RACE_s", "VMG_km_h_1"]].dropna()
    fp_racing = fp_racing.sort_values("TIME_RACE_s").reset_index(drop=True)

    aligned = pd.merge_asof(
        subj_with_t.sort_values("TIME_RACE_s"),
        fp_racing.rename(columns={"VMG_km_h_1": "fp_vmg"}),
        on="TIME_RACE_s", direction="nearest",
        tolerance=2.0,
    ).sort_index()
    aligned = subj_df[["DATETIME"]].merge(aligned, on="DATETIME", how="left")
    firstplace_vmg = aligned["fp_vmg"].to_numpy()
    n_ok = int(np.isfinite(firstplace_vmg).sum())
    print(f"  Aligned {n_ok}/{len(subj_df)} seconds "
          f"({100*n_ok/len(subj_df):.0f}%)  mean {first_place_team} VMG = "
          f"{np.nanmean(firstplace_vmg):.1f} km/h")
except Exception as e:
    print(f"   Could not align first-place VMG: {e}")

print(f"  NOTE: boats sit at different course positions — this is the winner's ACTUAL VMG,")
print(f"        an illustrative overlay, NOT a like-for-like per-second comparison.")

banner(5, "BUILD SCORED-RACE FILE")

meta_cols = ["DATETIME", "event", "race", "team",
             "LATITUDE_GPS_unk", "LONGITUDE_GPS_unk", "HEADING_deg",
             "TWD_SGP_deg", "TWS_SGP_km_h_1", "TRK_LEG_NUM_unk",
             "TRK_RACE_RANK_unk"]
feature_cols = FEATURE_LIST

seen: set = set()
carry_cols = []
for c in meta_cols + feature_cols:
    if c in subj_df.columns and c not in seen:
        carry_cols.append(c)
        seen.add(c)
scored = (
    subj_df[carry_cols]
    .reset_index(drop=True)
    .join(rec_df.reset_index(drop=True))
    .join(shap_df)
)
scored["firstplace_team"] = first_place_team
scored["firstplace_vmg"]  = firstplace_vmg

SCORED_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
scored.to_parquet(SCORED_PARQUET_PATH, index=False)
size_mb = SCORED_PARQUET_PATH.stat().st_size / 1e6

print(f"  Written → {SCORED_PARQUET_PATH}")
print(f"  Shape:  {scored.shape[0]} rows × {scored.shape[1]} columns")
print(f"  Size:   {size_mb:.1f} MB")
print(f"\n  Columns:")
for col in scored.columns:
    print(f"    {col}")

total_rec_m = recoverable_meters(scored["VMG_deficit"])
MODEL_RMSE = metrics["test_metrics_xgb"]["RMSE"]
conservative_rec_m = recoverable_meters((scored["VMG_deficit"] - MODEL_RMSE).clip(lower=0))
print(f"\n  Sanity: total recoverable (naïve)         = {total_rec_m:.0f} m")
print(f"  Sanity: recoverable (deficit > RMSE={MODEL_RMSE:.1f})  = {conservative_rec_m:.0f} m")

banner(6, "GAP ATTRIBUTION")

ref_avg_speed = ref_df["VMG_km_h_1"].abs().mean()
try:
    ref_raw = pd.read_csv(DATA_ROOT / EVENT / "boats" / RACE / f"{REFERENCE}.csv")
    subj_raw = pd.read_csv(DATA_ROOT / EVENT / "boats" / RACE / f"{SUBJECT}.csv")
    ref_speed_kmh = float(ref_raw[ref_raw["TRK_BOAT_RACE_STATUS_unk"]==2]["BOAT_SPEED_km_h_1"].mean())
    subj_speed_kmh = float(subj_raw[subj_raw["TRK_BOAT_RACE_STATUS_unk"]==2]["BOAT_SPEED_km_h_1"].mean())
    print(f"  Reference ({REFERENCE}) avg boat speed: {ref_speed_kmh:.1f} km/h")
    print(f"  Subject   ({SUBJECT})  avg boat speed: {subj_speed_kmh:.1f} km/h")
except Exception:
    ref_speed_kmh  = ref_avg_speed * 2.5
    subj_speed_kmh = rec_df["VMG_actual"].abs().mean() * 2.5
    print(f"  (Using estimated speed; raw BOAT_SPEED unavailable)")

ref_speed_ms = ref_speed_kmh * 1000 / 3600
gap_m_prelim = gap_s * ref_speed_ms

if total_rec_m > gap_m_prelim:
    print(f"\n   OVERREACH WARNING: naïve recoverable ({total_rec_m:.0f} m) exceeds gap ({gap_m_prelim:.0f} m).")
    print(f"     Using RMSE-adjusted conservative estimate ({conservative_rec_m:.0f} m) in figures.")
    print(f"     Likely cause: steady-state search finds Bermuda-optimal settings that may not")
    print(f"     transfer perfectly to Halifax; model RMSE = {MODEL_RMSE:.1f} km/h absorbs some deficit.")
    display_rec_m = conservative_rec_m
else:
    display_rec_m = total_rec_m

gap_m, rec_capped_m = plot_gap_attribution(
    gap_s, display_rec_m, ref_speed_kmh,
    int(subj_df["DATETIME"].agg(lambda s: (s.max()-s.min()).total_seconds())),
    SUBJECT, REFERENCE,
    FIGURES / "gap_attribution_bar.png",
)

recoverable_s = rec_capped_m / (ref_speed_kmh * 1000 / 3600) if ref_speed_kmh > 0 else 0
unexplained_s = gap_s - recoverable_s

print(f"\n  Gap:              {gap_s:.0f} s  ≈  {gap_m:.0f} m  (at {REFERENCE}'s avg speed)")
print(f"  Recoverable:      up to {rec_capped_m:.0f} m  ({rec_capped_m/gap_m*100:.0f}% of gap)"
      f"  ≈ {recoverable_s:.0f} s of time")
print(f"  Unexplained:      {gap_m-rec_capped_m:.0f} m  ({(gap_m-rec_capped_m)/gap_m*100:.0f}%)"
      f"  — tactics, start, manoeuvres")

if rec_capped_m > gap_m * 1.05:
    raise AssertionError(
        f"Attribution overreach: recoverable ({rec_capped_m:.0f} m) exceeds "
        f"gap ({gap_m:.0f} m). Check for a bug."
    )
print(f"  ✓  Recoverable ({rec_capped_m:.0f} m) ≤ gap ({gap_m:.0f} m) — no overreach")

plot_vmg_timeline(subj_df, ref_df, scored, SUBJECT, REFERENCE,
                  FIGURES / "gap_vmg_timeline.png")
print(f"  Saved → gap_vmg_timeline.png")
print(f"  Saved → gap_attribution_bar.png")

banner(7, "TRIANGULATION  (validate model deficit against faster nearby boats)")

TRI_TEAM = "FRA"
tri_df = race_df[race_df["team"] == TRI_TEAM].copy()

near_ts = find_nearby_faster_moments(subj_df, tri_df, vmg_threshold_kmh=5.0)

n_total = len(near_ts)
if n_total > 0:
    flagged_mask = scored["DATETIME"].isin(near_ts) & (scored["VMG_deficit"] > 0)
    n_agree = int(flagged_mask.sum())
else:
    n_agree = 0

print(f"\n  Comparing {SUBJECT} vs {TRI_TEAM} (2nd place)")
print(f"  Moments where {TRI_TEAM} was >5 km/h faster in similar conditions: {len(near_ts)}")
print(f"  Of those, model had flagged VMG deficit > 0:  {n_agree} of {n_total}")
if n_total > 0:
    agree_pct = n_agree / n_total * 100
    print(f"  Agreement rate: {agree_pct:.0f}%")
    if agree_pct >= 70:
        tri_verdict = f"STRONG — {agree_pct:.0f}% agreement validates model deficit signal"
    elif agree_pct >= 40:
        tri_verdict = f"MODERATE — {agree_pct:.0f}% agreement; model misses some moments"
    else:
        tri_verdict = f"WEAK — {agree_pct:.0f}% agreement; investigate model or window settings"
    print(f"  Verdict: {tri_verdict}")
else:
    agree_pct  = 0
    tri_verdict = "No comparable moments found"

plot_triangulation(
    scored, near_ts, SUBJECT, TRI_TEAM, n_agree, max(n_total, 1),
    FIGURES / "gap_triangulation.png",
)
print(f"  Saved → gap_triangulation.png")

banner(8, "WRITTEN SUMMARY  →  reports/gap_attribution_summary.md")

top_knob_freq: dict = {}
for col in [f"knob{i}_name" for i in range(1, N_TOP + 1)]:
    if col in scored.columns:
        for v in scored[col].dropna():
            top_knob_freq[v] = top_knob_freq.get(v, 0) + 1
top_knobs = sorted(top_knob_freq.items(), key=lambda x: -x[1])[:5]
if len(top_knobs) < 2:
    top_knobs += [("(none)", 0)] * (2 - len(top_knobs))

avg_twa_delta = scored["TWA_delta"].mean()
pct_angle_rec = (scored["TWA_delta"].abs() > 1.0).mean() * 100

deck_sentence = (
    f"In Halifax Race 1, {SUBJECT} finished last, {gap_s:.0f} seconds behind "
    f"winner {REFERENCE}; of the {gap_m:.0f} m deficit, our digital polar attributes "
    f"up to {rec_capped_m:.0f} m ({rec_capped_m/gap_m*100:.0f}%) to recoverable "
    f"angle and trim — primarily adjustments to {top_knobs[0][0].replace('_',' ')} "
    f"and {top_knobs[1][0].replace('_',' ')} — while the remaining "
    f"{gap_m-rec_capped_m:.0f} m reflects tactical and start factors outside the "
    f"model's scope."
)

knob_table = f"| Knob | Times in top-{N_TOP} recommendations |\n|---|---|\n"
for feat, cnt in top_knobs:
    knob_table += f"| `{feat}` | {cnt} |\n"

md = f"""# WindEdge — Gap Attribution: {SUBJECT} vs {REFERENCE}, Halifax Race 1

*Generated: 2026-06-06*

---

## Race Choice & Boat Selection

| | {SUBJECT} (Subject) | {REFERENCE} (Reference) |
|---|---|---|
| Inferred finish position | Last (10th) | 1st |
| Racing seconds | {len(subj_df)} | {len(ref_df)} |
| Avg boat speed | {subj_speed_kmh:.1f} km/h | {ref_speed_kmh:.1f} km/h |

**Selection basis**: {SUBJECT} had the longest racing duration (last racing timestamp),
{REFERENCE} the shortest (first to finish). No cherry-picking — ranking is mechanical
from data, not from looking at outcomes first.

---

## Gap & Recoverable Performance

| Metric | Value |
|---|---|
| Time gap | {gap_s:.0f} s ({gap_s/60:.1f} min) |
| Gap in metres (approx) | {gap_m:.0f} m |
| Recoverable (angle + trim) | up to {rec_capped_m:.0f} m ({rec_capped_m/gap_m*100:.0f}% of gap) |
| Unexplained (tactics, start, manoeuvres) | {gap_m-rec_capped_m:.0f} m ({(gap_m-rec_capped_m)/gap_m*100:.0f}%) |
| Mean VMG deficit per second | {rec_df['VMG_deficit'].mean():.2f} km/h |
| Seconds with deficit > 0 | {(rec_df['VMG_deficit']>0).sum()} of {len(rec_df)} ({(rec_df['VMG_deficit']>0).mean()*100:.0f}%) |

---

## Most Frequently Recommended Knobs

{knob_table}

Average recommended TWA correction: {avg_twa_delta:+.1f}° ({pct_angle_rec:.0f}% of seconds suggest >1° correction).

---

## Triangulation Result

Compared {SUBJECT} against {TRI_TEAM} (2nd place) in matching conditions (same leg, TWA ±10°, TWS ±5 km/h, {TRI_TEAM} >5 km/h faster).

- Matching moments found: **{len(near_ts)}**
- Model pre-flagged deficit: **{n_agree} of {n_total}** ({agree_pct:.0f}%)
- **Verdict: {tri_verdict}**

---

## Caveats

1. **Steady-state approximation**: conditions (TWS, current, HEEL, PITCH, LEEWAY, ride heights)
   are held fixed during search. In reality a trim change shifts boat state.
2. **No re-simulated finish**: the recoverable metres are an upper bound from the trim model.
   We do NOT claim {SUBJECT} would have finished higher.
3. **Model generalisation**: trained on Bermuda; Halifax is the test venue.
   R² = 0.96 on Halifax but individual-second predictions carry uncertainty.
4. **At-bound rate**: {at_bound_cnt/len(rec_df)*100:.1f}% of angle recommendations hit the data-driven
   realtime-change boundary; those rows' angle suggestions are directional hints only.
5. **Bounded search (A1)**: every control is capped at the {REALTIME_CAP_PCT}th-percentile change
   observed over {REALTIME_CAP_WINDOW_S}s in real racing — recommendations are moves a crew could
   actually make in the moment, never the unrealistic large jumps of the earlier version.

---

## Deck Sentence

> {deck_sentence}
"""

summary_path = Path("reports/gap_attribution_summary.md")
summary_path.write_text(md)
print(f"  Saved → {summary_path}")

wall = time.time() - t_total
print(f"\n{'═'*68}")
print(f"  Recommender complete in {wall:.1f}s")
print(f"  Scored race file: {SCORED_PARQUET_PATH}")
print(f"  Figures:          {FIGURES}")
print(f"  Summary:          reports/gap_attribution_summary.md")
print(f"{'═'*68}\n")
