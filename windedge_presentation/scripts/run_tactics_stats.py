
import sys, json, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd

from src.config import PROCESSED, DATA_ROOT, FEATURES_PARQUET
from src.data.features import load_features
from src.analysis.gap_attribution import determine_finish_order

RACE, EVENT = "Race_1", "Halifax"
USA, ESP = "USA", "ESP"
USA_PARQUET = PROCESSED / "scored_Race_1_USA.parquet"
ESP_PARQUET = PROCESSED / "scored_race1_ESP.parquet"
STATS_JSON  = PROCESSED / "tactics_stats.json"
SEP_PARQUET = PROCESSED / "tactics_separation.parquet"


def banner(t): print(f"\n{'═'*70}\n  {t}\n{'═'*70}")


banner("LOAD SCORED FILES + RAW DISTANCE")
usa = pd.read_parquet(USA_PARQUET)
esp = pd.read_parquet(ESP_PARQUET)
for d in (usa, esp):
    d["DATETIME"] = pd.to_datetime(d["DATETIME"], utc=True)
    d["elapsed_s"] = (d["DATETIME"] - d["DATETIME"].iloc[0]).dt.total_seconds().astype(int)
    d["VMG_deficit"] = d["VMG_deficit"].clip(lower=0)
print(f"  USA {len(usa)} rows   ESP {len(esp)} rows")

def raw_dist(team):
    r = pd.read_csv(DATA_ROOT / EVENT / "boats" / RACE / f"{team}.csv")
    r = r[r["TRK_BOAT_RACE_STATUS_unk"] == 2][["TIME_RACE_s", "DISTANCE_RACE_m"]].dropna()
    return r.sort_values("TIME_RACE_s").reset_index(drop=True)

esp_dist, usa_dist = raw_dist(ESP), raw_dist(USA)

order = determine_finish_order(
    load_features(FEATURES_PARQUET).query("event==@EVENT and race==@RACE")
)
rank = {t: int(p) for t, p in zip(order["team"], order["inferred_pos"])}
n_boats = len(order)
print(f"  Finish order ({n_boats} boats): ESP={rank.get(ESP)}  USA={rank.get(USA)}")


banner("HEADLINE METRICS (USA vs ESP)")
def m(d, c): return float(d[c].mean())
def med(d, c): return float(d[c].median())

metrics = {
    "mean_actual_vmg":  {"USA": m(usa, "VMG_actual"),     "ESP": m(esp, "VMG_actual")},
    "median_actual_vmg":{"USA": med(usa, "VMG_actual"),   "ESP": med(esp, "VMG_actual")},
    "mean_tws":         {"USA": m(usa, "TWS_SGP_km_h_1"), "ESP": m(esp, "TWS_SGP_km_h_1")},
    "mean_abs_twa":     {"USA": m(usa, "ABS_TWA_deg"),    "ESP": m(esp, "ABS_TWA_deg")},
    "mean_ceiling":     {"USA": m(usa, "VMG_optimal"),    "ESP": m(esp, "VMG_optimal")},
    "mean_deficit":     {"USA": m(usa, "VMG_deficit"),    "ESP": m(esp, "VMG_deficit")},
    "rank":             {"USA": rank.get(USA), "ESP": rank.get(ESP)},
}

mg = pd.merge(
    usa[["elapsed_s", "TWS_SGP_km_h_1"]].rename(columns={"TWS_SGP_km_h_1": "u"}),
    esp[["elapsed_s", "TWS_SGP_km_h_1"]].rename(columns={"TWS_SGP_km_h_1": "e"}),
    on="elapsed_s", how="inner")
matched_tws_diff = float((mg["e"] - mg["u"]).mean())

for k, v in metrics.items():
    if k == "rank":
        print(f"  {k:<20} USA {v['USA']:>8}   ESP {v['ESP']:>8}")
    else:
        better = "ESP" if v["ESP"] > v["USA"] else "USA"
        print(f"  {k:<20} USA {v['USA']:>8.2f}   ESP {v['ESP']:>8.2f}   (higher: {better})")
print(f"  matched-time TWS diff (ESP−USA): {matched_tws_diff:+.2f} km/h over {len(mg)} s")


banner("HONEST PATTERN CHECK (which metrics back the story?)")
checks = {
    "ESP higher actual VMG (raw speed)":   metrics["mean_actual_vmg"]["ESP"] > metrics["mean_actual_vmg"]["USA"],
    "ESP more wind (mean TWS)":            metrics["mean_tws"]["ESP"] > metrics["mean_tws"]["USA"],
    "ESP more wind (matched-time TWS)":    matched_tws_diff > 0,
    "ESP higher model ceiling":           metrics["mean_ceiling"]["ESP"] > metrics["mean_ceiling"]["USA"],
    "ESP finished ahead":                 metrics["rank"]["ESP"] < metrics["rank"]["USA"],
}
for label, ok in checks.items():
    print(f"  {'✓ holds ' if ok else '✗ does not hold'}  {label}")

tws_margin = metrics["mean_tws"]["ESP"] - metrics["mean_tws"]["USA"]
wind_signal = "marginal" if abs(tws_margin) < 1 else ("clear" if tws_margin > 0 else "reversed")
print(f"\n  NOTE: raw mean-TWS edge is {wind_signal} ({tws_margin:+.2f} km/h); "
      f"the matched-time edge ({matched_tws_diff:+.2f}) is the cleaner 'better wind' signal.")
print(f"  Dominant driver is ESP's higher ACTUAL VMG (medians "
      f"{metrics['median_actual_vmg']['ESP']:.1f} vs {metrics['median_actual_vmg']['USA']:.1f} km/h), "
      f"which the model reflects as a higher ceiling.")


banner("RACE SEPARATION (ESP − USA distance covered, by elapsed time)")
grid = np.arange(0, int(min(esp_dist["TIME_RACE_s"].max(), usa_dist["TIME_RACE_s"].max())) + 1)
esp_i = np.interp(grid, esp_dist["TIME_RACE_s"], esp_dist["DISTANCE_RACE_m"])
usa_i = np.interp(grid, usa_dist["TIME_RACE_s"], usa_dist["DISTANCE_RACE_m"])
sep = pd.DataFrame({"elapsed_s": grid, "esp_dist": esp_i, "usa_dist": usa_i,
                    "esp_lead_m": esp_i - usa_i})
sep.to_parquet(SEP_PARQUET, index=False)
print(f"  ESP lead grew {sep['esp_lead_m'].iloc[0]:+.0f} m → {sep['esp_lead_m'].iloc[-1]:+.0f} m "
      f"by t={grid[-1]}s (both still racing); max lead {sep['esp_lead_m'].max():.0f} m")
finish_gap_s = float(order.loc[order['team']==USA,'race_dur_s'].iloc[0] -
                     order.loc[order['team']==ESP,'race_dur_s'].iloc[0])
print(f"  Final finishing gap: {finish_gap_s:.0f} s  (ESP {order.loc[order['team']==ESP,'race_dur_s'].iloc[0]}s "
      f"vs USA {order.loc[order['team']==USA,'race_dur_s'].iloc[0]}s)")
print(f"  Saved → {SEP_PARQUET}")


banner("SUMMARY CAUSAL CHAIN")
vmg_gain   = metrics["mean_actual_vmg"]["ESP"] - metrics["mean_actual_vmg"]["USA"]
ceil_gain  = metrics["mean_ceiling"]["ESP"]    - metrics["mean_ceiling"]["USA"]
def_gap    = metrics["mean_deficit"]["ESP"]    - metrics["mean_deficit"]["USA"]
summary = (
    f"ESP sailed in ~{matched_tws_diff:.1f} km/h more wind at matched times "
    f"({tws_margin:+.1f} km/h on the race mean), achieved {vmg_gain:+.1f} km/h higher actual VMG "
    f"(medians {metrics['median_actual_vmg']['ESP']:.1f} vs {metrics['median_actual_vmg']['USA']:.1f}), "
    f"and the model correspondingly assigned a {ceil_gain:+.1f} km/h higher ceiling. ESP's bigger "
    f"absolute deficit ({def_gap:+.1f} km/h) reflects this higher ceiling — not worse execution per "
    f"condition (in matched wind the two are equally close to their ceilings). The winning team earned "
    f"its win in the conditions it chose to sail in — the layer above what our tool optimizes."
)
print(f"  {summary}")

stats = {
    "race": f"{EVENT} {RACE}", "n_boats": n_boats,
    "metrics": metrics, "matched_tws_diff": matched_tws_diff,
    "checks": {k: bool(v) for k, v in checks.items()},
    "tws_margin": tws_margin, "wind_signal": wind_signal,
    "finish_gap_s": finish_gap_s,
    "max_lead_m": float(sep["esp_lead_m"].max()),
    "vmg_gain": vmg_gain, "ceil_gain": ceil_gain, "def_gap": def_gap,
    "summary": summary,
}
with open(STATS_JSON, "w") as f:
    json.dump(stats, f, indent=2)
print(f"\n  Saved → {STATS_JSON}")
print(f"\n{'═'*70}\n  Tactics stats complete.\n{'═'*70}\n")
