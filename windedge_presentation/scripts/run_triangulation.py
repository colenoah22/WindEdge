
import sys, json, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1]))

import shap
import numpy as np
import pandas as pd
import joblib

from src.config import MODELS_DIR, FEATURES_PARQUET, DATA_ROOT, PROCESSED
from src.data.features import load_features
from src.model.recommend import (
    recommend_race, compute_realtime_caps, N_TOP,
)
from src.analysis.gap_attribution import (
    determine_finish_order, compute_gap_seconds, recoverable_meters,
)

RACE      = "Race_1"
EVENT     = "Halifax"
SUBJECT   = "USA"
WINNER    = "ESP"

USA_PARQUET = PROCESSED / "scored_Race_1_USA.parquet"
ESP_PARQUET = PROCESSED / "scored_race1_ESP.parquet"
STATS_JSON  = PROCESSED / "triangulation_stats.json"


def banner(step, title: str) -> None:
    line = "═" * 70
    print(f"\n{line}\n  STEP {step}  {title}\n{line}")


t_total = time.time()
banner(1, f"SCORE {WINNER} THROUGH THE SAME PIPELINE AS {SUBJECT}")

model = joblib.load(MODELS_DIR / "vmg_xgb.joblib")
with open(MODELS_DIR / "metrics.json") as f:
    metrics = json.load(f)
FEATURE_LIST = metrics["feature_list"]
MODEL_RMSE   = metrics["test_metrics_xgb"]["RMSE"]

df_all   = load_features(FEATURES_PARQUET)
race_df  = df_all[(df_all["event"] == EVENT) & (df_all["race"] == RACE)].copy()
train_df = df_all[df_all["event"] == "Bermuda"].copy()

esp_df = race_df[race_df["team"] == WINNER].copy().sort_values("DATETIME").reset_index(drop=True)
usa_df = race_df[race_df["team"] == SUBJECT].copy().sort_values("DATETIME").reset_index(drop=True)

print(f"  ONE model (Bermuda-trained) → applied to {WINNER}'s OWN Halifax conditions & setup")
print(f"  {WINNER} racing rows: {len(esp_df)}    {SUBJECT} racing rows: {len(usa_df)}")
print(f"  Same feature list ({len(FEATURE_LIST)}), same cleaning filter, same bounded search")

CAPS = compute_realtime_caps(train_df)

print(f"\n  Running bounded joint optimization for {WINNER} ({len(esp_df)} seconds)…\n")
t0 = time.time()
esp_rec, esp_at_bound, CAPS = recommend_race(model, esp_df, train_df, FEATURE_LIST, caps=CAPS)
print(f"\n  Done in {time.time()-t0:.1f}s")

print(f"  Computing per-second SHAP for {WINNER}…", end=" ", flush=True)
t0 = time.time()
explainer   = shap.TreeExplainer(model)
shap_matrix = explainer.shap_values(esp_df[FEATURE_LIST].values)
print(f"done ({time.time()-t0:.1f}s)")

shap_cols: dict = {}
for k in range(1, N_TOP + 1):
    shap_cols[f"shap{k}_feature"] = []
    shap_cols[f"shap{k}_value"]   = []
for row_shap in shap_matrix:
    top_idx = np.argsort(-np.abs(row_shap))[:N_TOP]
    for rank, idx in enumerate(top_idx, 1):
        shap_cols[f"shap{rank}_feature"].append(FEATURE_LIST[idx])
        shap_cols[f"shap{rank}_value"].append(round(float(row_shap[idx]), 4))
esp_shap = pd.DataFrame(shap_cols)

EPS = 1e-6
knob_delta_cols = [f"knob{i}_delta" for i in range(1, N_TOP + 1) if f"knob{i}_delta" in esp_rec.columns]
abs_knob_max = esp_rec[knob_delta_cols].abs().max(axis=1).fillna(0.0)
has_rec = (esp_rec["TWA_delta"].abs() > EPS) | (abs_knob_max > EPS)
has_def = esp_rec["VMG_deficit"] > EPS
n_mismatch = int((has_rec != has_def).sum())
print(f"  A3 consistency (ESP): {n_mismatch} mismatches", end="")
if n_mismatch:
    raise AssertionError("ESP scoring inconsistent — STOP.")
print("  ✓ PASS")

meta_cols = ["DATETIME", "event", "race", "team",
             "LATITUDE_GPS_unk", "LONGITUDE_GPS_unk", "HEADING_deg",
             "TWD_SGP_deg", "TWS_SGP_km_h_1", "TRK_LEG_NUM_unk", "TRK_RACE_RANK_unk"]
seen: set = set()
carry = []
for c in meta_cols + FEATURE_LIST:
    if c in esp_df.columns and c not in seen:
        carry.append(c); seen.add(c)

esp_scored = (
    esp_df[carry].reset_index(drop=True)
    .join(esp_rec.reset_index(drop=True))
    .join(esp_shap)
)
esp_scored["firstplace_team"] = WINNER
esp_scored["firstplace_vmg"]  = esp_df["VMG_km_h_1"].values

ESP_PARQUET.parent.mkdir(parents=True, exist_ok=True)
esp_scored.to_parquet(ESP_PARQUET, index=False)
print(f"\n  Written → {ESP_PARQUET}  ({esp_scored.shape[0]} rows × {esp_scored.shape[1]} cols)")

usa_scored = pd.read_parquet(USA_PARQUET)
usa_scored["DATETIME"] = pd.to_datetime(usa_scored["DATETIME"], utc=True)
esp_scored["DATETIME"] = pd.to_datetime(esp_scored["DATETIME"], utc=True)


banner(2, "PER-BOAT VMG TIME SERIES  (actual, model-optimal, deficit)")

def elapsed_s(d):
    return (d["DATETIME"] - d["DATETIME"].iloc[0]).dt.total_seconds().astype(int)

usa_scored["elapsed_s"] = elapsed_s(usa_scored)
esp_scored["elapsed_s"] = elapsed_s(esp_scored)

for name, d in [(WINNER, esp_scored), (SUBJECT, usa_scored)]:
    print(f"  {name}: actual VMG mean {d['VMG_actual'].mean():6.2f} | "
          f"optimal mean {d['VMG_optimal'].mean():6.2f} | "
          f"deficit mean {d['VMG_deficit'].mean():5.2f} km/h  ({len(d)} s)")


banner(3, "VARIANCE & DEFICIT SUMMARY  (hypothesis: ESP < USA on mean & std)")

def deficit_stats(d) -> dict:
    dd = d["VMG_deficit"].clip(lower=0)
    return {
        "mean":        float(dd.mean()),
        "std":         float(dd.std()),
        "max":         float(dd.max()),
        "pct_within2": float((dd <= 2).mean() * 100),
        "pct_within5": float((dd <= 5).mean() * 100),
        "n":           int(len(dd)),
    }

esp_stats = deficit_stats(esp_scored)
usa_stats = deficit_stats(usa_scored)

print(f"\n  {'Metric':<26}{WINNER:>10}{SUBJECT:>10}{'Diff (USA-ESP)':>16}")
print(f"  {'-'*26}{'-'*10}{'-'*10}{'-'*16}")
rows = [
    ("Mean deficit (km/h)",   "mean",        "{:.2f}"),
    ("Std deficit (km/h)",    "std",         "{:.2f}"),
    ("Max deficit (km/h)",    "max",         "{:.2f}"),
    ("% within 2 km/h",       "pct_within2", "{:.1f}%"),
    ("% within 5 km/h",       "pct_within5", "{:.1f}%"),
]
for label, key, fmt in rows:
    e, u = esp_stats[key], usa_stats[key]
    diff = u - e
    print(f"  {label:<26}{fmt.format(e):>10}{fmt.format(u):>10}{diff:>+16.2f}")

mean_ok = esp_stats["mean"] < usa_stats["mean"]
std_ok  = esp_stats["std"]  < usa_stats["std"]
print(f"\n  HYPOTHESIS CHECK (reported honestly):")
print(f"    ESP mean deficit < USA mean deficit?  {esp_stats['mean']:.2f} < {usa_stats['mean']:.2f}  "
      f"→ {'YES ✓' if mean_ok else 'NO ✗'}")
print(f"    ESP std deficit  < USA std deficit?   {esp_stats['std']:.2f} < {usa_stats['std']:.2f}  "
      f"→ {'YES ✓' if std_ok else 'NO ✗'}")
if mean_ok and std_ok:
    hyp_result = "CONFIRMED — winner operated closer to optimal AND more consistently"
    print(f"    ✓  {hyp_result}")
elif mean_ok or std_ok:
    hyp_result = f"PARTIAL — {'mean' if mean_ok else 'std'} supports it, the other does not"
    print(f"     {hyp_result}")
else:
    hyp_result = "NOT SUPPORTED — winner was not closer/steadier on these metrics"
    print(f"    ✗  {hyp_result} (reported plainly, not massaged)")


banner(4, "TRIANGULATION STAT  (ESP during USA's high-deficit moments)")

THRESH_KMH = 3.0
q75 = usa_scored["VMG_deficit"].quantile(0.75)
usa_high = usa_scored[usa_scored["VMG_deficit"] >= q75]
high_times = usa_high["elapsed_s"].values
print(f"  USA top-quartile deficit threshold: {q75:.2f} km/h  "
      f"({len(usa_high)} of {len(usa_scored)} seconds)")

esp_by_t = esp_scored.set_index("elapsed_s")["VMG_deficit"]
esp_at_high = esp_by_t.reindex(high_times).dropna()

esp_mean_at_high = float(esp_at_high.mean()) if len(esp_at_high) else float("nan")
esp_overall_mean = esp_stats["mean"]
pct_below_thresh = float((esp_at_high <= THRESH_KMH).mean() * 100) if len(esp_at_high) else float("nan")

print(f"  Matched ESP seconds at those times: {len(esp_at_high)}")
print(f"  ESP mean deficit during USA's high-deficit moments: {esp_mean_at_high:.2f} km/h")
print(f"  ESP overall mean deficit:                            {esp_overall_mean:.2f} km/h")
print(f"  % of those moments ESP was within {THRESH_KMH:.0f} km/h of its own optimal: {pct_below_thresh:.0f}%")

triangulation_supports = (pct_below_thresh >= 50) and (esp_mean_at_high < usa_high["VMG_deficit"].mean() * 0.5)
if triangulation_supports:
    headline = (
        f"In {pct_below_thresh:.0f}% of the moments {SUBJECT} had its biggest gaps to optimal, "
        f"{WINNER} was within {THRESH_KMH:.0f} km/h of its own optimal — the performance our model "
        f"recommends is what the winning boat was already doing."
    )
else:
    headline = (
        f"During {SUBJECT}'s biggest gaps to optimal, {WINNER} averaged {esp_mean_at_high:.1f} km/h "
        f"off its OWN optimal (vs USA {usa_high['VMG_deficit'].mean():.1f} km/h at those moments) — "
        f"close to ESP's own race-long average, NOT decisively nearer optimal. The per-second VMG "
        f"deficit metric does not, on this race, show the winner hugging its potential more tightly."
    )
print(f"\n  HEADLINE (honesty-aware) → {headline}")


banner(5, "CUMULATIVE RECOVERABLE DISTANCE")

order   = determine_finish_order(race_df)
usa_last = order.loc[order["team"] == SUBJECT, "last_ts"].iloc[0]
esp_last = order.loc[order["team"] == WINNER,  "last_ts"].iloc[0]
gap_s    = compute_gap_seconds(usa_last, esp_last)

try:
    esp_raw = pd.read_csv(DATA_ROOT / EVENT / "boats" / RACE / f"{WINNER}.csv")
    esp_speed_kmh = float(esp_raw[esp_raw["TRK_BOAT_RACE_STATUS_unk"] == 2]["BOAT_SPEED_km_h_1"].mean())
except Exception:
    esp_speed_kmh = 50.0

gap_m = gap_s * esp_speed_kmh * 1000 / 3600
recoverable_m = recoverable_meters(usa_scored["VMG_deficit"])
recoverable_m_capped = min(recoverable_m, gap_m)

print(f"  USA→ESP finishing gap:        {gap_s:.0f} s   ≈ {gap_m:.0f} m  (at ESP {esp_speed_kmh:.1f} km/h)")
print(f"  USA cumulative deficit:       {recoverable_m:.0f} m of made-good not achieved")
print(f"  Recoverable (capped to gap):  up to {recoverable_m_capped:.0f} m "
      f"({recoverable_m_capped/gap_m*100:.0f}% of the gap)")

recoverable_sentence = (
    f"USA's gap to ESP at the finish was {gap_m:.0f} meters; the model identifies up to "
    f"{recoverable_m_capped:.0f} m of that as recoverable performance (better angle and trim) — "
    f"the remainder is tactics, maneuvers, and starting position the tool doesn't address."
)
print(f"\n  {recoverable_sentence}")


mean_closer = usa_stats["mean"] - esp_stats["mean"]
consistency_gain = (usa_stats["std"] - esp_stats["std"]) / usa_stats["std"] * 100 if usa_stats["std"] else 0
takeaway = (
    f"ESP operated {mean_closer:.1f} km/h closer to optimal on average and was "
    f"{consistency_gain:.0f}% more consistent than USA — winners aren't just faster, "
    f"they're closer to their potential more often."
    if (mean_ok and std_ok) else
    f"On these held-out Halifax races the winner-closer-to-optimal pattern was "
    f"{'partially ' if (mean_ok or std_ok) else 'NOT '}supported "
    f"(ESP mean {esp_stats['mean']:.1f} vs USA {usa_stats['mean']:.1f} km/h; "
    f"ESP std {esp_stats['std']:.1f} vs USA {usa_stats['std']:.1f})."
)


stats = {
    "race": f"{EVENT} {RACE}",
    "subject": SUBJECT, "winner": WINNER,
    "esp_stats": esp_stats, "usa_stats": usa_stats,
    "hypothesis": {"mean_ok": mean_ok, "std_ok": std_ok, "result": hyp_result},
    "triangulation": {
        "usa_q75_threshold": float(q75),
        "n_high_moments": int(len(usa_high)),
        "n_matched": int(len(esp_at_high)),
        "esp_mean_at_high": esp_mean_at_high,
        "esp_overall_mean": esp_overall_mean,
        "thresh_kmh": THRESH_KMH,
        "pct_below_thresh": pct_below_thresh,
        "supports_hypothesis": bool(triangulation_supports),
        "usa_mean_at_high": float(usa_high["VMG_deficit"].mean()),
        "headline": headline,
    },
    "recoverable": {
        "gap_s": float(gap_s), "gap_m": float(gap_m),
        "esp_speed_kmh": float(esp_speed_kmh),
        "cumulative_deficit_m": float(recoverable_m),
        "recoverable_m_capped": float(recoverable_m_capped),
        "sentence": recoverable_sentence,
    },
    "takeaway": takeaway,
    "model_note": "Model trained on Bermuda; both boats' Halifax data is held out (cross-venue validation).",
    "model_rmse": MODEL_RMSE,
}
with open(STATS_JSON, "w") as f:
    json.dump(stats, f, indent=2)
print(f"\n  Stats → {STATS_JSON}")

print(f"\n{'═'*70}")
print(f"  Triangulation analysis complete in {time.time()-t_total:.1f}s")
print(f"  TAKEAWAY: {takeaway}")
print(f"{'═'*70}\n")
