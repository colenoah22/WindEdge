
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    resid = y_true - y_pred
    rmse  = float(np.sqrt(np.mean(resid ** 2)))
    mae   = float(np.mean(np.abs(resid)))
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2    = float(1 - ss_res / ss_tot)
    return {"RMSE": round(rmse, 4), "MAE": round(mae, 4), "R2": round(r2, 4)}



def mean_baseline(y_train: np.ndarray, y_test: np.ndarray) -> dict:
    preds = np.full_like(y_test, fill_value=float(y_train.mean()))
    return compute_metrics(y_test, preds)


def polar_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    twa_edges = np.linspace(0, 180, 19)
    tws_min   = train_df["TWS_SGP_km_h_1"].min() - 0.01
    tws_max   = train_df["TWS_SGP_km_h_1"].max() + 0.01
    tws_edges = np.linspace(tws_min, tws_max, 7)

    tr = train_df.copy()
    tr["_twa_bin"] = pd.cut(tr["ABS_TWA_deg"],        bins=twa_edges, labels=False)
    tr["_tws_bin"] = pd.cut(tr["TWS_SGP_km_h_1"],     bins=tws_edges, labels=False)
    lookup = (
        tr.groupby(["_twa_bin", "_tws_bin"])["VMG_km_h_1"]
        .mean()
        .reset_index()
        .rename(columns={"VMG_km_h_1": "_polar_pred"})
    )

    te = test_df.copy()
    te["_twa_bin"] = pd.cut(te["ABS_TWA_deg"],     bins=twa_edges, labels=False)
    te["_tws_bin"] = pd.cut(te["TWS_SGP_km_h_1"], bins=tws_edges, labels=False)
    te = te.merge(lookup, on=["_twa_bin", "_tws_bin"], how="left")

    valid   = te.dropna(subset=["_polar_pred"])
    n_miss  = len(te) - len(valid)
    if n_miss > 0:
        print(f"    [polar baseline] {n_miss} test rows outside training wind range → dropped")

    return compute_metrics(valid["VMG_km_h_1"].values, valid["_polar_pred"].values)



def plot_pred_vs_actual(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true, y_pred, s=1, alpha=0.15, rasterized=True, color="#2196F3")
    lo = min(y_true.min(), y_pred.min()) - 3
    hi = max(y_true.max(), y_pred.max()) + 3
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Perfect (y = x)")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual VMG (km/h)", fontsize=12)
    ax.set_ylabel("Predicted VMG (km/h)", fontsize=12)
    ax.set_title("Predicted vs Actual VMG — Halifax test set", fontsize=13)
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    resid = y_pred - y_true
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_pred, resid, s=1, alpha=0.12, rasterized=True, color="#FF6B35")
    ax.axhline(0, color="crimson", lw=1.5, ls="--", label="Zero residual")
    ax.set_xlabel("Predicted VMG (km/h)", fontsize=12)
    ax.set_ylabel("Residual — pred − actual (km/h)", fontsize=12)
    ax.set_title("Residuals vs Predicted — Halifax test set", fontsize=13)
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names: list, path: Path, top_n: int = 20) -> None:
    imp = pd.Series(model.feature_importances_, index=feature_names).nlargest(top_n)
    imp = imp.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9, max(5, top_n * 0.38)))
    colors = ["#4CAF50" if "KNOB" in n or n.startswith("ANGLE") or n.startswith("PER_")
              or n.startswith("LENGTH_DB") or n.startswith("ANGLE_RUD")
              else "#2196F3"
              for n in imp.index]
    knob_set = {
        "ANGLE_CA1_deg","ANGLE_CA2_deg","ANGLE_CA3_deg","ANGLE_CA4_deg",
        "ANGLE_CA5_deg","ANGLE_CA6_deg","ANGLE_WING_TWIST_deg","ANGLE_WING_ROT_deg",
        "PER_JIB_LEAD_pct","PER_JIB_SHEET_pct",
        "ANGLE_DB_RAKE_P_deg","ANGLE_DB_RAKE_S_deg",
        "ANGLE_DB_CANT_P_deg","ANGLE_DB_CANT_S_deg",
        "LENGTH_DB_H_P_mm","LENGTH_DB_H_S_mm",
        "ANGLE_RUD_RAKE_P_deg","ANGLE_RUD_RAKE_S_deg",
    }
    colors = ["#4CAF50" if n in knob_set else "#2196F3" for n in imp.index]

    ax.barh(imp.index, imp.values, color=colors)
    ax.set_xlabel("Gain-based importance", fontsize=11)
    ax.set_title(f"Feature importance (gain) — top {top_n}", fontsize=13)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#4CAF50", label="KNOB (crew-controlled)"),
        Patch(color="#2196F3", label="CONDITION (environment/state)"),
    ], fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
