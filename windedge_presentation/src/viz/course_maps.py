
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm


_TEAM_PALETTE = {
    "AUS": "#FFD700", "BRA": "#009C3B", "CAN": "#FF0000",
    "DEN": "#C60C30", "ESP": "#AA151B", "FRA": "#0055A4",
    "GBR": "#012169", "GER": "#FFCE00", "ITA": "#009246",
    "NZL": "#000000", "SUI": "#D52B1E", "SWE": "#006AA7",
    "USA": "#3C3B6E",
}

_MARK_COLOR  = "#FF4500"
_MARK_MARKER = "^"


def plot_race_map(
    boats_df: pd.DataFrame,
    marks_df: pd.DataFrame,
    event: str,
    race: str,
    ax: Optional[plt.Axes] = None,
    title_prefix: str = "",
) -> plt.Figure:
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(7, 7))
    else:
        fig = ax.get_figure()

    boats = boats_df[(boats_df["event"] == event) & (boats_df["race"] == race)]
    marks = marks_df[(marks_df["event"] == event) & (marks_df["race"] == race)]

    teams = sorted(boats["team"].unique())
    n = len(teams)
    cmap_fallback = cm.get_cmap("tab10", n)

    for i, team in enumerate(teams):
        grp = boats[boats["team"] == team].sort_values("DATETIME")
        color = _TEAM_PALETTE.get(team, cmap_fallback(i))
        ax.plot(
            grp["LONGITUDE_GPS_unk"], grp["LATITUDE_GPS_unk"],
            lw=0.9, alpha=0.75, label=team, color=color,
        )

    if not marks.empty:
        mark_pos = marks.groupby("MARK")[["LATITUDE_deg", "LONGITUDE_deg"]].mean()
        for mark_name, row in mark_pos.iterrows():
            ax.scatter(row["LONGITUDE_deg"], row["LATITUDE_deg"],
                       s=90, marker=_MARK_MARKER, color=_MARK_COLOR, zorder=6)
            ax.annotate(
                mark_name,
                (row["LONGITUDE_deg"], row["LATITUDE_deg"]),
                textcoords="offset points", xytext=(5, 4),
                fontsize=7, color=_MARK_COLOR, fontweight="bold",
            )

    ax.set_title(f"{title_prefix}{event} — {race}  ({n} boats)", fontsize=10)
    ax.set_xlabel("Longitude", fontsize=8)
    ax.set_ylabel("Latitude", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_aspect("equal")

    if n <= 6:
        ax.legend(loc="best", fontsize=7, ncol=1)
    else:
        ax.legend(loc="upper left", fontsize=6, ncol=2)

    return fig


def save_all_bermuda_maps(
    feat_df: pd.DataFrame,
    marks_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    bermuda_races = sorted(
        feat_df[feat_df["event"] == "Bermuda"]["race"].unique()
    )

    for race in bermuda_races:
        fig = plot_race_map(feat_df, marks_df, "Bermuda", race)
        out = figures_dir / f"bermuda_race_map_{race}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"    saved  {out.name}")
