
import sys, json, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parents[3]))

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import MODELS_DIR, FIGURES, FEATURES_PARQUET
from src.data.features import load_features


SAMPLE_SEED = 42
MAX_SAMPLE  = 20_000

KNOB_SET = {
    "ANGLE_CA1_deg","ANGLE_CA2_deg","ANGLE_CA3_deg","ANGLE_CA4_deg",
    "ANGLE_CA5_deg","ANGLE_CA6_deg","ANGLE_WING_TWIST_deg","ANGLE_WING_ROT_deg",
    "PER_JIB_LEAD_pct","PER_JIB_SHEET_pct",
    "ANGLE_DB_RAKE_P_deg","ANGLE_DB_RAKE_S_deg",
    "ANGLE_DB_CANT_P_deg","ANGLE_DB_CANT_S_deg",
    "LENGTH_DB_H_P_mm","LENGTH_DB_H_S_mm",
    "ANGLE_RUD_RAKE_P_deg","ANGLE_RUD_RAKE_S_deg",
}

LEAKAGE_COLUMNS = {
    "VMG_km_h_1","BOAT_SPEED_km_h_1","GPS_SOG_km_h_1","GPS_COG_deg",
    "AWA_SGP_deg","AWS_SGP_km_h_1","LATITUDE_GPS_unk","LONGITUDE_GPS_unk",
    "HEADING_deg","TWD_SGP_deg","TWA_SGP_deg",
    "DISTANCE_RACE_m","DISTANCE_RACE_LEG_m","TIME_RACE_s","TIME_RACE_LEG_s",
    "TRK_RACE_RANK_unk","TRK_PENALTY_COUNT_unk","TRK_PENALTY_DISTANCE_m",
    "PC_DTB_m","PC_DTL_m","PC_DTO_m","PC_TTS_s",
    "PC_BEACON_NUMBER_unk","BROADCAST_MODE_unk","TRK_RACE_NUM_unk","TRK_LEG_NUM_TOT_unk",
}


def banner(step: int, title: str) -> None:
    line = "═" * 68
    print(f"\n{line}")
    print(f"  STEP {step}  {title}")
    print(f"{line}")


def _check_leakage_in_features(feature_list: list) -> None:
    violations = [f for f in feature_list if f in LEAKAGE_COLUMNS]
    if violations:
        raise AssertionError(
            f"\nLEAKAGE DETECTED — these columns are in the feature matrix:\n"
            + "\n".join(f"  ✗  {c}" for c in violations)
        )
    print("  ✓  No leakage columns detected in feature matrix")



def step1_load(metrics_path: Path, parquet_path: Path) -> tuple:
    model = joblib.load(MODELS_DIR / "vmg_xgb.joblib")
    with open(metrics_path) as f:
        metrics = json.load(f)
    feature_list = metrics["feature_list"]

    df = load_features(parquet_path)
    halifax = df[df["event"] == "Halifax"].copy()

    print(f"  Halifax rows  : {len(halifax):,}")
    print(f"  Features      : {len(feature_list)}")
    print(f"\n  Feature list (from metrics.json — exact training order):")
    for i, feat in enumerate(feature_list, 1):
        tag = "KNOB     " if feat in KNOB_SET else "CONDITION"
        print(f"    {i:>2}.  {tag}  {feat}")

    n_model = model.n_features_in_
    if len(feature_list) != n_model:
        raise AssertionError(
            f"Feature count mismatch: metrics.json has {len(feature_list)} features "
            f"but model.n_features_in_ = {n_model}"
        )

    print(f"\n  ✓  Feature count matches model.n_features_in_ = {n_model}")

    missing = [f for f in feature_list if f not in halifax.columns]
    if missing:
        raise AssertionError(f"These features are missing from the parquet: {missing}")

    X = halifax[feature_list]
    y = halifax["VMG_km_h_1"].values

    print(f"  X shape: {X.shape}   y shape: {y.shape}")

    _check_leakage_in_features(feature_list)

    return model, feature_list, X, y, halifax


def step2_shap(model, X: pd.DataFrame) -> tuple:
    rng = np.random.default_rng(SAMPLE_SEED)
    n = len(X)
    sample_size = min(n, MAX_SAMPLE)

    idx = rng.choice(n, size=sample_size, replace=False)
    X_sample = X.iloc[idx].reset_index(drop=True)

    print(f"  Sample size : {sample_size:,} of {n:,} Halifax rows")
    print(f"  Building TreeExplainer …", end=" ", flush=True)
    t0 = time.time()
    explainer = shap.TreeExplainer(model)
    print(f"done ({time.time()-t0:.1f}s)")

    print(f"  Computing SHAP values …", end=" ", flush=True)
    t0 = time.time()
    shap_values = explainer.shap_values(X_sample)
    elapsed = time.time() - t0
    print(f"done ({elapsed:.1f}s)")
    print(f"  SHAP array shape: {shap_values.shape}")

    return explainer, shap_values, X_sample


def step3_importance(shap_values: np.ndarray, feature_list: list) -> pd.DataFrame:
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = (
        pd.DataFrame({"feature": feature_list, "mean_abs_shap": mean_abs})
        .assign(
            is_knob=lambda d: d["feature"].isin(KNOB_SET),
            rank=lambda d: d["mean_abs_shap"].rank(ascending=False).astype(int),
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    print(f"\n  {'Rank':<5} {'Type':<10} {'Feature':<35} {'Mean|SHAP| (km/h)'}")
    print(f"  {'─'*5} {'─'*10} {'─'*35} {'─'*20}")
    for _, row in importance.iterrows():
        typ = "KNOB     " if row["is_knob"] else "CONDITION"
        print(f"  {int(row['rank']):<5} {typ:<10} {row['feature']:<35} {row['mean_abs_shap']:.4f}")

    csv_path = Path("reports/shap_global_importance.csv")
    importance.to_csv(csv_path, index=False)
    print(f"\n  Saved → {csv_path}")

    fig, ax = plt.subplots(figsize=(9, 8))
    colors = ["#4CAF50" if k else "#2196F3" for k in importance["is_knob"]]
    ax.barh(importance["feature"][::-1], importance["mean_abs_shap"][::-1], color=colors[::-1])
    ax.set_xlabel("Mean |SHAP value| (km/h impact on VMG)", fontsize=11)
    ax.set_title("Global SHAP Feature Importance — Halifax Test Set", fontsize=13)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#4CAF50", label="KNOB (crew-controlled trim)"),
        Patch(color="#2196F3", label="CONDITION (environment / state)"),
    ], fontsize=9, loc="lower right")
    plt.tight_layout()
    bar_path = FIGURES / "shap_importance_bar.png"
    plt.savefig(bar_path, dpi=150)
    plt.close()
    print(f"  Saved → {bar_path.name}")

    return importance


def step4_beeswarm(shap_values: np.ndarray, X_sample: pd.DataFrame) -> None:
    plt.figure()
    shap.summary_plot(
        shap_values, X_sample,
        plot_type="dot",
        max_display=29,
        show=False,
    )
    plt.title("SHAP Beeswarm — Halifax Test Set", fontsize=13, pad=12)
    plt.tight_layout()
    bsw_path = FIGURES / "shap_beeswarm.png"
    plt.savefig(bsw_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {bsw_path.name}")


def step6_sanity(importance: pd.DataFrame) -> dict:
    vals = importance["mean_abs_shap"].values
    top1, top2 = vals[0], vals[1]
    ratio = top1 / top2 if top2 > 0 else float("inf")

    print(f"\n  LEAKAGE SIGNAL CHECK")
    print(f"    Top feature:    {importance.iloc[0]['feature']}  mean|SHAP|={top1:.4f}")
    print(f"    Second feature: {importance.iloc[1]['feature']}  mean|SHAP|={top2:.4f}")
    print(f"    Ratio top/2nd:  {ratio:.2f}×")

    if ratio > 5:
        leak_verdict = "WARN"
        print(f"   WARN — top feature is {ratio:.1f}× the second. "
              f"Investigate {importance.iloc[0]['feature']} for leakage.")
    else:
        leak_verdict = "PASS"
        print(f"  ✓  PASS — no anomalous dominance (ratio {ratio:.2f}× < 5×).")

    total_imp   = vals.sum()
    knob_imp    = importance[importance["is_knob"]]["mean_abs_shap"].sum()
    cond_imp    = importance[~importance["is_knob"]]["mean_abs_shap"].sum()
    knob_frac   = knob_imp / total_imp * 100
    cond_frac   = cond_imp / total_imp * 100

    top_knob      = importance[importance["is_knob"]].iloc[0]["feature"] if len(importance[importance["is_knob"]]) else "N/A"
    top_knob_val  = importance[importance["is_knob"]].iloc[0]["mean_abs_shap"] if len(importance[importance["is_knob"]]) else 0.0

    print(f"\n  KNOBS-ARE-REAL CHECK")
    print(f"    Total importance:     {total_imp:.4f} km/h")
    print(f"    From CONDITIONS:      {cond_imp:.4f} km/h ({cond_frac:.1f}%)")
    print(f"    From KNOBS:           {knob_imp:.4f} km/h ({knob_frac:.1f}%)")
    print(f"    Highest-ranking KNOB: {top_knob}  mean|SHAP|={top_knob_val:.4f}")

    if knob_frac >= 15:
        knob_verdict = f"CONFIRMED — KNOBS account for {knob_frac:.1f}% of total SHAP importance"
        print(f"  ✓  {knob_verdict}")
    elif knob_frac >= 5:
        knob_verdict = f"PARTIAL — KNOBS account for {knob_frac:.1f}% of total SHAP importance"
        print(f"   {knob_verdict}")
    else:
        knob_verdict = f"WEAK — KNOBS account for only {knob_frac:.1f}% of total SHAP importance"
        print(f"  ✗  {knob_verdict}")

    return {
        "leakage_verdict":  leak_verdict,
        "top1_feature":     importance.iloc[0]["feature"],
        "top1_shap":        round(float(top1), 4),
        "top2_feature":     importance.iloc[1]["feature"],
        "ratio_top_second": round(float(ratio), 2),
        "knob_fraction_pct":  round(float(knob_frac), 1),
        "cond_fraction_pct":  round(float(cond_frac), 1),
        "knob_imp":           round(float(knob_imp), 4),
        "cond_imp":           round(float(cond_imp), 4),
        "top_knob":           top_knob,
        "top_knob_shap":      round(float(top_knob_val), 4),
        "knob_verdict":       knob_verdict,
    }


def step7_summary(
    importance: pd.DataFrame,
    verdicts: dict,
    n_halifax: int,
    n_sample: int,
) -> None:
    top10 = importance.head(10)

    top10_table = "| Rank | Type | Feature | Mean\\|SHAP\\| (km/h) |\n|---|---|---|---|\n"
    for i, row in top10.iterrows():
        typ = "KNOB" if row["is_knob"] else "CONDITION"
        top10_table += f"| {i+1} | {typ} | `{row['feature']}` | {row['mean_abs_shap']:.4f} |\n"

    top_cond_features = ", ".join(
        f"`{r['feature']}`"
        for _, r in importance[~importance["is_knob"]].head(3).iterrows()
    )
    top_knob_features = ", ".join(
        f"`{r['feature']}`"
        for _, r in importance[importance["is_knob"]].head(3).iterrows()
    )

    knob_pct  = verdicts["knob_fraction_pct"]
    cond_pct  = verdicts["cond_fraction_pct"]
    leak_ok   = "No leakage signal detected" if verdicts["leakage_verdict"] == "PASS" \
                else f"Warning: top-feature dominance ratio {verdicts['ratio_top_second']}×"

    deck_para = (
        f"Across the Halifax races the model never trained on, VMG is driven primarily by "
        f"wind conditions — {top_cond_features} collectively account for {cond_pct:.0f}% "
        f"of total SHAP importance — but trim settings add meaningful signal: "
        f"knob features ({top_knob_features}) contribute {knob_pct:.0f}% of total importance, "
        f"with the single highest-ranking trim feature `{verdicts['top_knob']}` carrying "
        f"a mean absolute impact of {verdicts['top_knob_shap']:.2f} km/h on predicted VMG. "
        f"This confirms that the digital polar is not just a wind-lookup table: the boat's "
        f"physical setup carries genuine predictive information, even on an unseen venue."
    )

    md = f"""# WindEdge — Global SHAP Analysis: Halifax Test Set

*Analysis date: 2026-06-06*
*Model: `models/vmg_xgb.joblib` (XGBoost, trained on Bermuda, tested on Halifax)*
*Sample: {n_sample:,} of {n_halifax:,} Halifax racing rows (seed={SAMPLE_SEED})*

---

## Top 10 Features by Mean |SHAP|

{top10_table}

---

## Sanity Checks

### Leakage Signal
- Ratio of top to second feature: **{verdicts['ratio_top_second']}×**
- Verdict: **{verdicts['leakage_verdict']}** — {leak_ok}

### KNOBS Are Real
| | Mean\\|SHAP\\| (km/h) | % of Total |
|---|---|---|
| CONDITIONS (wind + boat state) | {verdicts['cond_imp']:.4f} | {verdicts['cond_fraction_pct']:.1f}% |
| KNOBS (trim controls) | {verdicts['knob_imp']:.4f} | {verdicts['knob_fraction_pct']:.1f}% |

Highest-ranking trim knob: **`{verdicts['top_knob']}`** — mean|SHAP| = {verdicts['top_knob_shap']:.4f} km/h

**Verdict: {verdicts['knob_verdict']}**

---

## Deck Paragraph

> {deck_para}

---

## Figures

| File | Description |
|---|---|
| `shap_importance_bar.png` | Horizontal bar — mean\\|SHAP\\| per feature |
| `shap_beeswarm.png` | Beeswarm — direction and spread of each feature's effect |
"""

    out = Path("reports/shap_global_summary.md")
    out.write_text(md)
    print(f"\n  Saved → {out}")



if __name__ == "__main__":
    t_total = time.time()

    banner(1, "LOAD MODEL + DATA  &  BUILD HALIFAX FEATURE MATRIX")
    model, feature_list, X_hfx, y_hfx, hfx_df = step1_load(
        MODELS_DIR / "metrics.json", FEATURES_PARQUET
    )

    banner(2, "BUILD TreeExplainer  &  COMPUTE SHAP VALUES")
    explainer, shap_values, X_sample = step2_shap(model, X_hfx)

    banner(3, "GLOBAL FEATURE IMPORTANCE  (mean |SHAP|)")
    importance = step3_importance(shap_values, feature_list)

    banner(4, "BEESWARM SUMMARY PLOT")
    step4_beeswarm(shap_values, X_sample)

    banner(6, "SANITY CHECKS  (leakage signal + knobs verdict)")
    verdicts = step6_sanity(importance)

    banner(7, "WRITTEN SUMMARY  →  reports/shap_global_summary.md")
    step7_summary(importance, verdicts, n_halifax=len(X_hfx), n_sample=len(X_sample))

    wall = time.time() - t_total
    print(f"\n{'═'*68}")
    print(f"  Global SHAP analysis complete in {wall:.1f}s")
    print(f"{'═'*68}\n")
