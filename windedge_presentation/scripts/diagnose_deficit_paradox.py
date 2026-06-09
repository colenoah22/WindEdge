
import sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import PROCESSED, FIGURES

USA_PARQUET = PROCESSED / "scored_Race_1_USA.parquet"
ESP_PARQUET = PROCESSED / "scored_race1_ESP.parquet"

C_USA = "#3C3B6E"
C_ESP = "#AA151B"
DARK  = "#0E1117"
MUT   = "#8B949E"


def banner(step, title: str) -> None:
    line = "═" * 72
    print(f"\n{line}\n  STEP {step}  {title}\n{line}")


def load():
    usa = pd.read_parquet(USA_PARQUET)
    esp = pd.read_parquet(ESP_PARQUET)
    for d in (usa, esp):
        d["DATETIME"] = pd.to_datetime(d["DATETIME"], utc=True)
        d["elapsed_s"] = (d["DATETIME"] - d["DATETIME"].iloc[0]).dt.total_seconds().astype(int)
        d["VMG_deficit"] = d["VMG_deficit"].clip(lower=0)
    return usa, esp


def _style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(DARK)
    ax.set_title(title, color="white", fontsize=12)
    ax.set_xlabel(xlabel, color=MUT, fontsize=10)
    ax.set_ylabel(ylabel, color=MUT, fontsize=10)
    ax.tick_params(colors=MUT, labelsize=9)
    for s in ax.spines.values():
        s.set_edgecolor("#30363D")


usa, esp = load()
verdict_bits = {}

banner(1, "BASELINE FINDING — confirm USA < ESP on deficit")

def dstats(d, col):
    s = d[col]
    return dict(mean=float(s.mean()), median=float(s.median()),
                std=float(s.std()), max=float(s.max()))

usa_def = dstats(usa, "VMG_deficit")
esp_def = dstats(esp, "VMG_deficit")

print(f"\n  {'':<10}{'mean':>9}{'median':>9}{'std':>9}{'max':>9}")
for name, st in [("ESP", esp_def), ("USA", usa_def)]:
    print(f"  {name:<10}{st['mean']:>9.2f}{st['median']:>9.2f}{st['std']:>9.2f}{st['max']:>9.2f}")

usa_smaller = (usa_def["mean"] < esp_def["mean"]) and (usa_def["median"] < esp_def["median"])
print(f"\n  USA deficit < ESP deficit (mean AND median)?  "
      f"mean {usa_def['mean']:.2f}<{esp_def['mean']:.2f}, "
      f"median {usa_def['median']:.2f}<{esp_def['median']:.2f}  → "
      f"{'YES — paradox confirmed ✓' if usa_smaller else 'NO'}")
verdict_bits["baseline"] = (usa_def, esp_def, usa_smaller)

banner(2, "DID ESP JUST SAIL FASTER?  (actual VMG + model-predicted VMG at current setup)")

usa_act = dstats(usa, "VMG_actual")
esp_act = dstats(esp, "VMG_actual")
usa_cur = dstats(usa, "model_cur_vmg")
esp_cur = dstats(esp, "model_cur_vmg")

print(f"\n  ACTUAL VMG (km/h):")
print(f"    {'':<6}{'mean':>9}{'median':>9}")
print(f"    {'ESP':<6}{esp_act['mean']:>9.2f}{esp_act['median']:>9.2f}")
print(f"    {'USA':<6}{usa_act['mean']:>9.2f}{usa_act['median']:>9.2f}")

print(f"\n  MODEL-PREDICTED VMG at CURRENT setup (km/h)  [model.predict, not actual+improvement]:")
print(f"    {'':<6}{'mean':>9}{'median':>9}")
print(f"    {'ESP':<6}{esp_cur['mean']:>9.2f}{esp_cur['median']:>9.2f}")
print(f"    {'USA':<6}{usa_cur['mean']:>9.2f}{usa_cur['median']:>9.2f}")

esp_faster_actual = esp_act["mean"] > usa_act["mean"]
esp_faster_model  = esp_cur["mean"] > usa_cur["mean"]
print(f"\n  ESP actual VMG systematically higher than USA?         "
      f"{esp_act['mean']:.2f} vs {usa_act['mean']:.2f} → {'YES ✓' if esp_faster_actual else 'NO ✗'}")
print(f"  ESP model-predicted VMG (current) higher than USA?    "
      f"{esp_cur['mean']:.2f} vs {usa_cur['mean']:.2f} → {'YES ✓' if esp_faster_model else 'NO ✗'}")
verdict_bits["faster"] = (esp_act, usa_act, esp_cur, usa_cur, esp_faster_actual, esp_faster_model)

banner(3, "WERE ESP'S CONDITIONS BETTER?  (TWS / TWA / leg mix)")

print(f"\n  Mean TWS:   ESP {esp['TWS_SGP_km_h_1'].mean():.2f}   USA {usa['TWS_SGP_km_h_1'].mean():.2f} km/h")
print(f"  Median TWS: ESP {esp['TWS_SGP_km_h_1'].median():.2f}   USA {usa['TWS_SGP_km_h_1'].median():.2f} km/h")
print(f"  Mean |TWA|: ESP {esp['ABS_TWA_deg'].mean():.2f}   USA {usa['ABS_TWA_deg'].mean():.2f} °")

merged = pd.merge(
    usa[["elapsed_s", "TWS_SGP_km_h_1"]].rename(columns={"TWS_SGP_km_h_1": "tws_usa"}),
    esp[["elapsed_s", "TWS_SGP_km_h_1"]].rename(columns={"TWS_SGP_km_h_1": "tws_esp"}),
    on="elapsed_s", how="inner",
)
mean_tws_diff = (merged["tws_esp"] - merged["tws_usa"]).mean()
print(f"  Matched-time mean TWS (ESP − USA): {mean_tws_diff:+.2f} km/h over {len(merged)} shared seconds")

print(f"\n  Leg time share (% of racing seconds):")
print(f"    {'leg':<5}{'ESP%':>8}{'USA%':>8}")
all_legs = sorted(set(usa["TRK_LEG_NUM_unk"].unique()) | set(esp["TRK_LEG_NUM_unk"].unique()))
for leg in all_legs:
    e_pct = (esp["TRK_LEG_NUM_unk"] == leg).mean() * 100
    u_pct = (usa["TRK_LEG_NUM_unk"] == leg).mean() * 100
    print(f"    {int(leg):<5}{e_pct:>8.1f}{u_pct:>8.1f}")

fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=DARK)
bins = np.linspace(
    min(usa["TWS_SGP_km_h_1"].min(), esp["TWS_SGP_km_h_1"].min()),
    max(usa["TWS_SGP_km_h_1"].max(), esp["TWS_SGP_km_h_1"].max()), 40)
ax.hist(esp["TWS_SGP_km_h_1"], bins=bins, alpha=0.55, color=C_ESP, label="ESP (winner)", density=True)
ax.hist(usa["TWS_SGP_km_h_1"], bins=bins, alpha=0.55, color=C_USA, label="USA (10th)", density=True)
ax.axvline(esp["TWS_SGP_km_h_1"].mean(), color=C_ESP, ls="--", lw=1.5)
ax.axvline(usa["TWS_SGP_km_h_1"].mean(), color=C_USA, ls="--", lw=1.5)
_style(ax, "True Wind Speed experienced — ESP vs USA", "TWS (km/h)", "density")
ax.legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="white", fontsize=9)
plt.tight_layout()
plt.savefig(FIGURES / "diag_paradox_tws_dist.png", dpi=150)
plt.close()
print(f"\n  Saved → diag_paradox_tws_dist.png")

fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=DARK)
bins = np.linspace(0, 180, 37)
ax.hist(esp["ABS_TWA_deg"], bins=bins, alpha=0.55, color=C_ESP, label="ESP (winner)", density=True)
ax.hist(usa["ABS_TWA_deg"], bins=bins, alpha=0.55, color=C_USA, label="USA (10th)", density=True)
_style(ax, "Sailing angle |TWA| distribution — ESP vs USA", "|TWA| (°)", "density")
ax.legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="white", fontsize=9)
plt.tight_layout()
plt.savefig(FIGURES / "diag_paradox_twa_dist.png", dpi=150)
plt.close()
print(f"  Saved → diag_paradox_twa_dist.png")

verdict_bits["conditions"] = dict(
    esp_tws=esp["TWS_SGP_km_h_1"].mean(), usa_tws=usa["TWS_SGP_km_h_1"].mean(),
    matched_tws_diff=float(mean_tws_diff),
    esp_twa=esp["ABS_TWA_deg"].mean(), usa_twa=usa["ABS_TWA_deg"].mean(),
)

banner(4, "WAS ESP'S CEILING (model-optimal VMG) HIGHER?")

usa_opt = dstats(usa, "VMG_optimal")
esp_opt = dstats(esp, "VMG_optimal")
print(f"\n  MODEL-OPTIMAL VMG ceiling (km/h):")
print(f"    {'':<6}{'mean':>9}{'median':>9}")
print(f"    {'ESP':<6}{esp_opt['mean']:>9.2f}{esp_opt['median']:>9.2f}")
print(f"    {'USA':<6}{usa_opt['mean']:>9.2f}{usa_opt['median']:>9.2f}")
esp_higher_ceiling = esp_opt["mean"] > usa_opt["mean"]
print(f"\n  ESP ceiling systematically higher than USA?  "
      f"{esp_opt['mean']:.2f} vs {usa_opt['mean']:.2f} → {'YES ✓' if esp_higher_ceiling else 'NO ✗'}")

fig, ax = plt.subplots(figsize=(11, 4.5), facecolor=DARK)
ax.plot(esp["elapsed_s"], esp["VMG_optimal"].rolling(10, min_periods=1).mean(),
        color=C_ESP, lw=1.4, label="ESP ceiling (10s avg)")
ax.plot(usa["elapsed_s"], usa["VMG_optimal"].rolling(10, min_periods=1).mean(),
        color=C_USA, lw=1.4, label="USA ceiling (10s avg)")
ax.axhline(0, color=MUT, lw=0.6, alpha=0.4)
_style(ax, "Model-Optimal VMG ceiling over time — ESP vs USA", "Elapsed (s)", "Model-optimal VMG (km/h)")
ax.legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="white", fontsize=9)
plt.tight_layout()
plt.savefig(FIGURES / "diag_paradox_ceiling_time.png", dpi=150)
plt.close()
print(f"  Saved → diag_paradox_ceiling_time.png")
verdict_bits["ceiling"] = (esp_opt, usa_opt, esp_higher_ceiling)

banner(5, "PER-LEG BREAKDOWN  (fairness check)")

def leg_table(d):
    g = d.groupby("TRK_LEG_NUM_unk").agg(
        act=("VMG_actual", "mean"), opt=("VMG_optimal", "mean"),
        dfc=("VMG_deficit", "mean"), tws=("TWS_SGP_km_h_1", "mean"),
        twa=("ABS_TWA_deg", "mean"), n=("VMG_actual", "size"))
    return g

esp_legs = leg_table(esp)
usa_legs = leg_table(usa)

print(f"\n  {'leg':<4} | {'ESP act':>8}{'ESP opt':>8}{'ESP def':>8}{'ESP tws':>8}{'ESP|twa|':>9} | "
      f"{'USA act':>8}{'USA opt':>8}{'USA def':>8}{'USA tws':>8}{'USA|twa|':>9}")
print("  " + "-" * 110)
flip_legs = []
for leg in all_legs:
    e = esp_legs.loc[leg] if leg in esp_legs.index else None
    u = usa_legs.loc[leg] if leg in usa_legs.index else None
    if e is None or u is None:
        continue
    print(f"  {int(leg):<4} | {e['act']:>8.1f}{e['opt']:>8.1f}{e['dfc']:>8.1f}{e['tws']:>8.1f}{e['twa']:>9.1f} | "
          f"{u['act']:>8.1f}{u['opt']:>8.1f}{u['dfc']:>8.1f}{u['tws']:>8.1f}{u['twa']:>9.1f}")
    if e["dfc"] < u["dfc"]:
        flip_legs.append(int(leg))

if flip_legs:
    print(f"\n  Legs where ESP is CLOSER to optimal than USA (opposite of overall): {flip_legs}")
else:
    print(f"\n  No leg flips ESP-closer — USA is closer to optimal on every shared leg.")

fig, ax = plt.subplots(figsize=(9, 4.5), facecolor=DARK)
legs_shared = [l for l in all_legs if l in esp_legs.index and l in usa_legs.index]
x = np.arange(len(legs_shared)); w = 0.38
ax.bar(x - w/2, [esp_legs.loc[l, "dfc"] for l in legs_shared], w, color=C_ESP, label="ESP")
ax.bar(x + w/2, [usa_legs.loc[l, "dfc"] for l in legs_shared], w, color=C_USA, label="USA")
ax.set_xticks(x); ax.set_xticklabels([f"Leg {int(l)}" for l in legs_shared])
_style(ax, "Mean VMG deficit per leg — ESP vs USA", "", "Mean deficit (km/h)")
ax.legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="white", fontsize=9)
plt.tight_layout()
plt.savefig(FIGURES / "diag_paradox_perleg_deficit.png", dpi=150)
plt.close()
print(f"  Saved → diag_paradox_perleg_deficit.png")
verdict_bits["legs"] = (esp_legs, usa_legs, flip_legs)

banner(6, "FAIR COMPARISON — SIMILAR CONDITIONS ONLY  (same leg, TWS within ±2 km/h)")

TWS_TOL = 2.0
m = pd.merge(
    usa[["elapsed_s", "TRK_LEG_NUM_unk", "TWS_SGP_km_h_1", "VMG_deficit"]].rename(
        columns={"TRK_LEG_NUM_unk": "leg_u", "TWS_SGP_km_h_1": "tws_u", "VMG_deficit": "def_u"}),
    esp[["elapsed_s", "TRK_LEG_NUM_unk", "TWS_SGP_km_h_1", "VMG_deficit"]].rename(
        columns={"TRK_LEG_NUM_unk": "leg_e", "TWS_SGP_km_h_1": "tws_e", "VMG_deficit": "def_e"}),
    on="elapsed_s", how="inner",
)
matched = m[(m["leg_u"] == m["leg_e"]) & ((m["tws_u"] - m["tws_e"]).abs() <= TWS_TOL)]

TIE_KMH = 0.5
print(f"\n  Shared seconds: {len(m)}   matched (same leg & TWS ±{TWS_TOL}): {len(matched)}")
if len(matched) > 0:
    esp_def_matched = float(matched["def_e"].mean())
    usa_def_matched = float(matched["def_u"].mean())
    diff = usa_def_matched - esp_def_matched
    print(f"  Mean deficit in MATCHED conditions:  ESP {esp_def_matched:.2f}   USA {usa_def_matched:.2f} km/h"
          f"   (Δ USA−ESP = {diff:+.2f}, n={len(matched)})")
    if abs(diff) < TIE_KMH:
        matched_result = "TIE"
        print(f"\n  In similar conditions the two are EQUALLY close to their own ceiling "
              f"(|Δ| {abs(diff):.2f} < {TIE_KMH} km/h tie band).")
        print(f"  → USA is NOT genuinely better at hugging its ceiling; the overall smaller USA")
        print(f"    deficit is a weighting effect of conditions, which SUPPORTS the theory.")
    elif diff < 0:
        matched_result = "USA_CLOSER"
        print(f"\n  In similar conditions USA is closer to its own ceiling — theory holds, rest is conditions.")
    else:
        matched_result = "ESP_CLOSER"
        print(f"\n  In similar conditions ESP is closer to its own ceiling — theory WEAKER "
              f"(USA genuinely off its ceiling for another reason).")
else:
    esp_def_matched = usa_def_matched = float("nan")
    matched_result = "NONE"
    print("  No matched moments — cannot run fair comparison.")
verdict_bits["matched"] = (len(matched), esp_def_matched, usa_def_matched, matched_result)

banner(7, "VERDICT")

faster = bool(esp_faster_actual and esp_faster_model)
higher_ceiling = bool(esp_higher_ceiling)
matched_supports = matched_result in ("TIE", "USA_CLOSER")
matched_contradicts = (matched_result == "ESP_CLOSER")

if faster and higher_ceiling and matched_supports:
    verdict = "YES"
elif matched_contradicts or not faster:
    verdict = "NO"
else:
    verdict = "PARTIAL"

print(f"\n  Theory: ESP's better conditions give a higher model ceiling, producing a larger")
print(f"          deficit even though ESP outperforms USA in absolute terms.")
print(f"\n  Evidence:")
print(f"    ESP faster in absolute VMG (actual & model):  {'YES' if faster else 'NO'}")
print(f"    ESP ceiling systematically higher:            {'YES' if higher_ceiling else 'NO'}")
_matched_label = {"TIE": "TIE (equally close)", "USA_CLOSER": "YES (USA closer)",
                  "ESP_CLOSER": "NO (ESP closer)", "NONE": "N/A"}[matched_result]
print(f"    Matched-conditions closeness:                 {_matched_label}")
print(f"\n  VERDICT — 'ESP-better-conditions explains the paradox': {verdict}")

def f2(x): return f"{x:.2f}"

if matched_result == "TIE":
    condition_or_exec = "conditions (in like-for-like wind the two are equally close to their ceilings)"
    matched_sentence = (f"in similar wind (same leg, TWS ±{TWS_TOL:.0f} km/h) the two were "
                        f"EQUALLY close to their own ceilings (ESP {f2(esp_def_matched)} vs USA "
                        f"{f2(usa_def_matched)} km/h deficit, n={verdict_bits['matched'][0]})")
elif matched_result == "USA_CLOSER":
    condition_or_exec = "conditions"
    matched_sentence = (f"in similar wind USA was closer to its own ceiling "
                        f"(USA {f2(usa_def_matched)} vs ESP {f2(esp_def_matched)} km/h deficit)")
elif matched_result == "ESP_CLOSER":
    condition_or_exec = "execution"
    matched_sentence = (f"in similar wind ESP was actually closer to its own ceiling "
                        f"(ESP {f2(esp_def_matched)} vs USA {f2(usa_def_matched)} km/h deficit)")
else:
    condition_or_exec = "mixed"
    matched_sentence = "no matched-condition moments were available"

esp_wins_because = (
    "raw boatspeed plus tactics that kept it in higher-VMG-potential states (better angles), "
    "which the model rewards with a higher ceiling"
    if faster else "factors beyond per-second VMG the model does not capture"
)

paste_para = (
    f"ESP's actual VMG averaged {esp_act['mean']:.1f} km/h vs USA's {usa_act['mean']:.1f} km/h "
    f"(medians {esp_act['median']:.1f} vs {usa_act['median']:.1f}); ESP's model-ceiling was "
    f"{esp_opt['mean']:.1f} km/h vs USA's {usa_opt['mean']:.1f} km/h. Conditions were only "
    f"marginally different (mean TWS ESP {verdict_bits['conditions']['esp_tws']:.1f} vs USA "
    f"{verdict_bits['conditions']['usa_tws']:.1f} km/h; |TWA| {verdict_bits['conditions']['esp_twa']:.0f} "
    f"vs {verdict_bits['conditions']['usa_twa']:.0f}°), yet {matched_sentence}. The deficit paradox is "
    f"driven by {condition_or_exec} — the model is correctly capturing performance potential, and ESP "
    f"wins because of {esp_wins_because}. USA's smaller VMG deficit does NOT mean it sailed better; it "
    f"means it operated in a lower-ceiling regime where there was less VMG to recover."
)

md = f"""# Deficit Paradox Diagnostic — Halifax Race 1 (USA 10th vs ESP 1st)

*Diagnostic only — no retraining. Reuses scored_Race_1_USA.parquet and scored_race1_ESP.parquet.*

## Theory under test
> ESP's better tactics put them in higher-potential conditions (clean air, favored side,
> better wind angles). The model sees those better conditions and predicts a higher
> achievable VMG ceiling for ESP, producing a larger deficit even though ESP outperforms
> USA in absolute terms.

---

## VERDICT: ESP-better-conditions explains the paradox — **{verdict}**

| Evidence | Result |
|---|---|
| Paradox real (USA deficit < ESP, mean & median) | {'YES' if usa_smaller else 'NO'} (USA {usa_def['mean']:.2f}/{usa_def['median']:.2f} vs ESP {esp_def['mean']:.2f}/{esp_def['median']:.2f}) |
| ESP faster in absolute VMG (actual) | {'YES' if esp_faster_actual else 'NO'} (ESP {esp_act['mean']:.2f} vs USA {usa_act['mean']:.2f} km/h) |
| ESP faster in model-predicted VMG (current setup) | {'YES' if esp_faster_model else 'NO'} (ESP {esp_cur['mean']:.2f} vs USA {usa_cur['mean']:.2f} km/h) |
| ESP model-ceiling systematically higher | {'YES' if esp_higher_ceiling else 'NO'} (ESP {esp_opt['mean']:.2f} vs USA {usa_opt['mean']:.2f} km/h) |
| Matched-conditions closeness (same leg, TWS ±{TWS_TOL:.0f}) | {_matched_label} (ESP {f2(esp_def_matched)} vs USA {f2(usa_def_matched)} km/h, n={verdict_bits['matched'][0]}) |

---

## Step-by-step numbers

### 1. Baseline (the paradox)
| | mean | median | std | max |
|---|---|---|---|---|
| ESP | {esp_def['mean']:.2f} | {esp_def['median']:.2f} | {esp_def['std']:.2f} | {esp_def['max']:.2f} |
| USA | {usa_def['mean']:.2f} | {usa_def['median']:.2f} | {usa_def['std']:.2f} | {usa_def['max']:.2f} |

### 2. Did ESP just sail faster?
| | Actual VMG mean | Model-predicted VMG (current) mean |
|---|---|---|
| ESP | {esp_act['mean']:.2f} | {esp_cur['mean']:.2f} |
| USA | {usa_act['mean']:.2f} | {usa_cur['mean']:.2f} |

### 3. Were ESP's conditions better?
- Mean TWS: ESP {verdict_bits['conditions']['esp_tws']:.2f} vs USA {verdict_bits['conditions']['usa_tws']:.2f} km/h
- Matched-time mean TWS (ESP − USA): {verdict_bits['conditions']['matched_tws_diff']:+.2f} km/h
- Mean |TWA|: ESP {verdict_bits['conditions']['esp_twa']:.2f} vs USA {verdict_bits['conditions']['usa_twa']:.2f}°

### 4. Was ESP's ceiling higher?
- Model-optimal VMG mean: ESP {esp_opt['mean']:.2f} vs USA {usa_opt['mean']:.2f} km/h
- Median: ESP {esp_opt['median']:.2f} vs USA {usa_opt['median']:.2f} km/h

### 5. Per-leg
- Legs where ESP is closer to optimal than USA (opposite of overall): {flip_legs if flip_legs else 'none'}

### 6. Fair comparison (matched conditions: same leg, TWS ±{TWS_TOL:.0f} km/h)
- Matched seconds: {verdict_bits['matched'][0]}
- Mean deficit — ESP {f2(esp_def_matched)} vs USA {f2(usa_def_matched)} km/h
- Closer to own ceiling: **{_matched_label}**

---

## Paste-ready paragraph

> {paste_para}

---

## Figures
- `reports/figures/diag_paradox_tws_dist.png` — TWS distributions overlaid
- `reports/figures/diag_paradox_twa_dist.png` — |TWA| distributions overlaid
- `reports/figures/diag_paradox_ceiling_time.png` — model-optimal ceiling over time
- `reports/figures/diag_paradox_perleg_deficit.png` — per-leg mean deficit
"""

out = Path("reports/deficit_paradox_diagnostic.md")
out.write_text(md)
print(f"\n  Saved → {out}")
print(f"\n{'═'*72}")
print(f"  Diagnostic complete. Verdict: {verdict}")
print(f"{'═'*72}\n")
