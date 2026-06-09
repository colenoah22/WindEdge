
import sys, json, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import joblib

from src.config   import (MODEL_FEATURES, TARGET, FIGURES, MODELS_DIR,
                           FEATURES_PARQUET, DATA_ROOT)
from src.data.load     import load_marks
from src.data.features import load_features
from src.model.train    import (VAL_RACES, LEAKAGE, check_leakage, split_data,
                                tune_and_train)
from src.model.evaluate import (compute_metrics, mean_baseline, polar_baseline,
                                plot_pred_vs_actual, plot_residuals,
                                plot_feature_importance)
from src.viz.course_maps import save_all_bermuda_maps


def banner(step: int, title: str) -> None:
    line = "═" * 68
    print(f"\n{line}")
    print(f"  STEP {step}  {title}")
    print(f"{line}")


def fmt_metrics(m: dict) -> str:
    return f"RMSE={m['RMSE']:7.4f}  MAE={m['MAE']:7.4f}  R²={m['R2']:+.4f}"


t0 = time.time()

banner(1, "LOAD DATA")

df = load_features(FEATURES_PARQUET)
print(f"  Loaded  {len(df):>8,} rows  ×  {df.shape[1]} columns")
print(f"  Events: {df['event'].unique().tolist()}")
for ev, grp in df.groupby("event"):
    print(f"    {ev:<10}  {len(grp):>7,} rows  "
          f"races: {sorted(grp['race'].unique())}")

marks_df = load_marks(DATA_ROOT)

banner(2, "DEFINE FEATURES  &  PROVE NO LEAKAGE")

features = MODEL_FEATURES
missing = [f for f in features if f not in df.columns]
if missing:
    raise ValueError(f"Features in config missing from parquet: {missing}")

print(f"\n  Model will use {len(features)} features:\n")
cond_set = {
    "TWS_SGP_km_h_1","ABS_TWA_deg","CURRENT_DIRECTION_deg",
    "CURRENT_MAGNITUDE_km_h_1","HEEL_deg","PITCH_deg","LEEWAY_deg",
    "LENGTH_RH_P_mm","LENGTH_RH_S_mm","LENGTH_RH_BOW_mm","TRK_LEG_NUM_unk",
}
for f in features:
    tag = "CONDITION" if f in cond_set else "KNOB     "
    print(f"    {tag}  {f}")

print(f"\n  Excluded columns and reason:")
print(f"  {'Column':<40} {'Reason'}")
print(f"  {'-'*40} {'-'*28}")
for col, reason in sorted(LEAKAGE.items()):
    print(f"  {col:<40} {reason}")

print(f"\n  Running leakage assertion…", end=" ")
check_leakage(features)
print("✓  PASSED — no leakage columns in feature matrix")

banner(3, "SPLIT  (train / val / test)")

train_df, val_df, test_df = split_data(df)

train_races = sorted(train_df["race"].unique())
val_races   = sorted(val_df["race"].unique())

print(f"\n  Train  — Bermuda  {sorted(train_df['race'].unique())}  →  {len(train_df):>7,} rows")
print(f"  Val    — Bermuda  {val_races}              →  {len(val_df):>7,} rows")
print(f"  Test   — Halifax  (all races)              →  {len(test_df):>7,} rows")
print(f"\n  NOTE: Halifax is completely withheld until Step 6 final evaluation.")

X_train = train_df[features].values
y_train = train_df[TARGET].values
X_val   = val_df[features].values
y_val   = val_df[TARGET].values
X_test  = test_df[features].values
y_test  = test_df[TARGET].values

banner(4, "BASELINES")

print("\n  Computing mean-VMG baseline…")
base_mean = mean_baseline(y_train, y_test)
print(f"    Mean baseline   {fmt_metrics(base_mean)}")

print("  Computing classic polar baseline (TWA × TWS lookup table)…")
base_polar = polar_baseline(train_df, test_df)
print(f"    Polar baseline  {fmt_metrics(base_polar)}")

print(f"\n  These are the bars XGBoost must beat.")

banner(5, "TRAIN XGBoost  (Bermuda train+val, early stopping on val)")

print(f"\n  Grid: 4 combinations  ×  max 2000 trees  ×  early-stop=50\n")
t_train = time.time()
model, best_params, val_rmse = tune_and_train(X_train, y_train, X_val, y_val)
elapsed = time.time() - t_train

print(f"\n  Best parameters:")
for k, v in best_params.items():
    print(f"    {k:<22} {v}")
print(f"  Best val RMSE: {val_rmse:.4f}")
print(f"  Training time: {elapsed:.1f}s")

banner(6, "EVALUATE  on Halifax test set  (first look)")

y_pred = model.predict(X_test)
xgb_metrics = compute_metrics(y_test, y_pred)

col = 18
print(f"\n  {'Model':<{col}}  RMSE      MAE       R²")
print(f"  {'─'*col}  {'─'*8}  {'─'*8}  {'─'*8}")
print(f"  {'Mean baseline':<{col}}  {base_mean['RMSE']:.4f}    {base_mean['MAE']:.4f}    {base_mean['R2']:+.4f}")
print(f"  {'Polar baseline':<{col}}  {base_polar['RMSE']:.4f}    {base_polar['MAE']:.4f}    {base_polar['R2']:+.4f}")
print(f"  {'XGBoost':<{col}}  {xgb_metrics['RMSE']:.4f}    {xgb_metrics['MAE']:.4f}    {xgb_metrics['R2']:+.4f}")
print(f"  {'─'*col}  {'─'*8}  {'─'*8}  {'─'*8}")

rmse_vs_mean  = (base_mean['RMSE']  - xgb_metrics['RMSE']) / base_mean['RMSE']  * 100
rmse_vs_polar = (base_polar['RMSE'] - xgb_metrics['RMSE']) / base_polar['RMSE'] * 100
print(f"\n  XGBoost vs mean-baseline RMSE:   {rmse_vs_mean:+.1f}%")
print(f"  XGBoost vs polar-baseline RMSE:  {rmse_vs_polar:+.1f}%")

if rmse_vs_polar > 0:
    print(f"\n  ✓  Model beats the wind-only polar baseline — KNOBS carry real information.")
else:
    print(f"\n  ✗  Model does NOT beat polar baseline. Investigate feature engineering.")

banner(7, "SAVE ARTEFACTS")

MODELS_DIR.mkdir(exist_ok=True)
model_path = MODELS_DIR / "vmg_xgb.joblib"
joblib.dump(model, model_path)
print(f"  Model  → {model_path}")

metrics_payload = {
    "model": "XGBoost",
    "feature_list": features,
    "n_features": len(features),
    "val_races": VAL_RACES,
    "split": {
        "train_rows": int(len(train_df)),
        "val_rows":   int(len(val_df)),
        "test_rows":  int(len(test_df)),
        "train_races": train_races,
        "val_races":   val_races,
        "test_event":  "Halifax",
    },
    "best_params": best_params,
    "best_val_rmse": round(val_rmse, 4),
    "baselines": {
        "mean_baseline":  base_mean,
        "polar_baseline": base_polar,
    },
    "test_metrics_xgb": xgb_metrics,
    "improvement_pct": {
        "vs_mean_rmse":  round(rmse_vs_mean,  2),
        "vs_polar_rmse": round(rmse_vs_polar, 2),
    },
}

metrics_path = MODELS_DIR / "metrics.json"
with open(metrics_path, "w") as f:
    json.dump(metrics_payload, f, indent=2)
print(f"  Metrics → {metrics_path}")

banner(8, "DIAGNOSTIC FIGURES")

print("  Saving diagnostic figures…")

p1 = FIGURES / "diag_pred_vs_actual.png"
plot_pred_vs_actual(y_test, y_pred, p1)
print(f"    {p1.name}")

p2 = FIGURES / "diag_residuals.png"
plot_residuals(y_test, y_pred, p2)
print(f"    {p2.name}")

p3 = FIGURES / "diag_feature_importance.png"
plot_feature_importance(model, features, p3, top_n=20)
print(f"    {p3.name}")

banner(9, "BERMUDA RACE MAPS  (all races)")

print("  Saving one map per race + combined grid…")
save_all_bermuda_maps(df, marks_df, FIGURES)

wall = time.time() - t0
print(f"\n{'═'*68}")
print(f"  Day 2 complete in {wall:.1f}s")
print(f"  Model:   {model_path}")
print(f"  Metrics: {metrics_path}")
print(f"  Figures: {FIGURES}")
print(f"{'═'*68}\n")
