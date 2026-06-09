
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



def determine_finish_order(race_df: pd.DataFrame) -> pd.DataFrame:
    order = (
        race_df.groupby("team")["DATETIME"]
        .agg(first_ts="min", last_ts="max")
        .reset_index()
        .assign(
            race_dur_s=lambda d: (d["last_ts"] - d["first_ts"]).dt.total_seconds().astype(int)
        )
        .sort_values("last_ts")
        .reset_index(drop=True)
    )
    order["inferred_pos"] = range(1, len(order) + 1)
    return order


def compute_gap_seconds(subject_last: pd.Timestamp, reference_last: pd.Timestamp) -> float:
    return float(abs((subject_last - reference_last).total_seconds()))


def recoverable_meters(vmg_deficit_series: pd.Series) -> float:
    return float((vmg_deficit_series.clip(lower=0) / 3600.0 * 1000.0).sum())



def plot_gap_attribution(
    gap_s: float,
    recoverable_m: float,
    ref_avg_speed_kmh: float,
    race_dur_s: int,
    subject: str,
    reference: str,
    path: Path,
) -> tuple:
    ref_speed_ms  = ref_avg_speed_kmh * 1000.0 / 3600.0
    gap_m         = gap_s * ref_speed_ms
    rec_capped    = min(recoverable_m, gap_m)
    other_m       = max(0.0, gap_m - rec_capped)
    rec_pct       = rec_capped / gap_m * 100 if gap_m > 0 else 0

    fig, ax = plt.subplots(figsize=(9, 5))

    cats   = ["Actual gap\n(total)", f"Recoverable\n(angle + trim)\n≈{rec_pct:.0f}% of gap",
              "Unexplained\n(tactics, start,\nmanoeuvres)"]
    vals   = [gap_m, rec_capped, other_m]
    colors = ["#E53935", "#4CAF50", "#9E9E9E"]

    bars = ax.bar(cats, vals, color=colors, width=0.5, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + gap_m * 0.02,
                f"{val:.0f} m", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("Distance (metres)", fontsize=11)
    ax.set_title(
        f"Gap Attribution — {subject} (last) vs {reference} (1st)\n"
        f"Halifax Race 1  ·  {gap_s:.0f} s gap  ·  {race_dur_s} s racing",
        fontsize=12,
    )
    ax.set_ylim(0, gap_m * 1.35)

    ax.text(0.98, 0.97,
            "Recoverable = steady-state trim estimate only.\n"
            "NOT a re-simulated finish or guaranteed result.",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="#888", style="italic")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return gap_m, rec_capped


def plot_vmg_timeline(
    subj_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    rec_df: pd.DataFrame,
    subject: str,
    reference: str,
    path: Path,
) -> None:
    ref_ts  = ref_df.set_index("DATETIME")["VMG_km_h_1"]
    subj_ts = subj_df.set_index("DATETIME")["VMG_km_h_1"]

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)

    t = rec_df["DATETIME"].values

    axes[0].plot(t, rec_df["VMG_actual"],  label=f"{subject} actual",        color="#2196F3", lw=1.2)
    axes[0].plot(t, rec_df["VMG_optimal"], label="Model-optimal (same wind)", color="#4CAF50", lw=1.2, ls="--")
    axes[0].fill_between(t, rec_df["VMG_actual"], rec_df["VMG_optimal"],
                          where=(rec_df["VMG_optimal"] > rec_df["VMG_actual"]),
                          alpha=0.25, color="#FF6B35", label="Deficit")
    axes[0].set_ylabel("VMG (km/h)"); axes[0].legend(fontsize=8); axes[0].set_title("Actual vs Model-Optimal VMG", fontsize=11)

    axes[1].fill_between(t, 0, rec_df["VMG_deficit"], color="#FF6B35", alpha=0.7)
    axes[1].plot(t, rec_df["VMG_deficit"], color="#E64A19", lw=0.8)
    axes[1].set_ylabel("VMG deficit (km/h)"); axes[1].set_title("Per-Second VMG Deficit", fontsize=11)
    avg_def = rec_df["VMG_deficit"].mean()
    axes[1].axhline(avg_def, color="red", ls="--", lw=1, label=f"Mean = {avg_def:.1f} km/h")
    axes[1].legend(fontsize=8)

    axes[2].plot(subj_ts.index, subj_ts.values, label=f"{subject} (last)",   color="#E53935", lw=1, alpha=0.8)
    ref_reindexed = ref_ts.reindex(subj_ts.index, method="nearest")
    axes[2].plot(subj_ts.index, ref_reindexed.values, label=f"{reference} (1st)", color="#4CAF50", lw=1, alpha=0.8)
    axes[2].set_ylabel("VMG (km/h)"); axes[2].set_xlabel("Time (UTC)")
    axes[2].legend(fontsize=8); axes[2].set_title(f"{subject} vs {reference} — Actual VMG", fontsize=11)

    fig.suptitle(f"Halifax Race 1 VMG Analysis — {subject} vs {reference}", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()



def find_nearby_faster_moments(
    subj_df: pd.DataFrame,
    other_df: pd.DataFrame,
    vmg_threshold_kmh: float = 5.0,
    twa_tol_deg: float = 10.0,
    tws_tol_kmh: float = 5.0,
) -> pd.DatetimeIndex:
    s = subj_df.set_index("DATETIME")[
        ["VMG_km_h_1", "ABS_TWA_deg", "TWS_SGP_km_h_1", "TRK_LEG_NUM_unk"]
    ]
    o = other_df.set_index("DATETIME")[
        ["VMG_km_h_1", "ABS_TWA_deg", "TWS_SGP_km_h_1", "TRK_LEG_NUM_unk"]
    ]

    o_aligned = o.reindex(s.index, method="nearest", tolerance=pd.Timedelta("2s"))
    merged = s.join(o_aligned, rsuffix="_other").dropna()

    mask = (
        (merged["VMG_km_h_1_other"]  > merged["VMG_km_h_1"] + vmg_threshold_kmh) &
        (abs(merged["ABS_TWA_deg_other"]  - merged["ABS_TWA_deg"])  <= twa_tol_deg) &
        (abs(merged["TWS_SGP_km_h_1_other"] - merged["TWS_SGP_km_h_1"]) <= tws_tol_kmh) &
        (merged["TRK_LEG_NUM_unk_other"] == merged["TRK_LEG_NUM_unk"])
    )
    return merged[mask].index


def plot_triangulation(
    rec_df: pd.DataFrame,
    near_faster_ts: pd.DatetimeIndex,
    subject: str,
    other_team: str,
    n_agree: int,
    n_total: int,
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)

    t      = rec_df["DATETIME"].values
    actual = rec_df["VMG_actual"].values
    opt    = rec_df["VMG_optimal"].values
    deficit= rec_df["VMG_deficit"].values

    axes[0].plot(t, actual, color="#2196F3", lw=1.2, label=f"{subject} actual VMG")
    axes[0].plot(t, opt, color="#4CAF50", lw=1.2, ls="--", label="Model-optimal VMG")
    axes[0].fill_between(t, actual, opt, where=(opt > actual), alpha=0.2, color="#FF6B35")
    for ts in near_faster_ts:
        axes[0].axvline(pd.Timestamp(ts), color="red", lw=0.7, alpha=0.5)
    axes[0].set_ylabel("VMG (km/h)")
    axes[0].set_title(
        f"Triangulation: {subject} vs {other_team}\n"
        f"Red lines = moments {other_team} was >5 km/h faster in similar conditions",
        fontsize=11
    )
    axes[0].legend(fontsize=8)

    axes[1].fill_between(t, 0, deficit, color="#FF6B35", alpha=0.7, label="Model VMG deficit")
    for ts in near_faster_ts:
        axes[1].axvline(pd.Timestamp(ts), color="red", lw=0.7, alpha=0.5)
    axes[1].set_ylabel("VMG deficit (km/h)")
    axes[1].set_xlabel("Time (UTC)")
    axes[1].legend(fontsize=8)
    axes[1].set_title(
        f"Model agreement: {n_agree} of {n_total} faster-neighbour moments "
        f"({100*n_agree/n_total:.0f}%) were pre-flagged by model deficit > 0",
        fontsize=11
    )

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
