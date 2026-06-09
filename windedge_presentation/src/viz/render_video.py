
import argparse, sys, time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DEFAULT_FPS    = 30
DEFAULT_SPEED  = 4
DEFAULT_START  = 200
DEFAULT_END    = 450
DEFAULT_OUT    = Path("reports/windedge_race_replay.mp4")
SCORED_PARQUET = Path("data/processed/scored_Race_1_USA.parquet")

C_BG      = "#0E1117"
C_PANEL   = "#161B22"
C_BORDER  = "#30363D"
C_TEXT    = "white"
C_MUTED   = "#8B949E"
C_ACTUAL  = "#2196F3"
C_OPTIMAL = "#4CAF50"
C_DEFICIT = "#FF6B35"
C_WIND    = "#00CFFF"
C_HEADING = "#FFD700"
C_REC     = "#4CAF50"
C_USA     = "#3C3B6E"
C_SHAP_P  = "#4CAF50"
C_SHAP_N  = "#EF5350"

REQUIRED = [
    "LATITUDE_GPS_unk", "LONGITUDE_GPS_unk", "HEADING_deg",
    "TWD_SGP_deg", "TWS_SGP_km_h_1", "TRK_LEG_NUM_unk",
    "VMG_actual", "VMG_optimal", "VMG_deficit",
    "TWA_actual", "TWA_optimal", "TWA_delta", "HEADING_optimal",
    "knob1_name", "knob1_delta", "knob1_actual", "knob1_optimal",
    "knob2_name", "knob2_delta", "knob3_name", "knob3_delta",
    "shap1_feature", "shap1_value", "shap2_feature", "shap2_value",
    "shap3_feature", "shap3_value", "at_bound",
]

SHAP_LABELS = {
    "ABS_TWA_deg": "Wind angle", "TWS_SGP_km_h_1": "Wind speed",
    "HEEL_deg": "Heel", "PITCH_deg": "Pitch", "LEEWAY_deg": "Leeway",
    "TRK_LEG_NUM_unk": "Leg", "LENGTH_RH_P_mm": "Port ride ht",
    "LENGTH_RH_S_mm": "Stbd ride ht", "LENGTH_RH_BOW_mm": "Bow ride ht",
    "ANGLE_RUD_RAKE_P_deg": "Port rud rake",
    "ANGLE_RUD_RAKE_S_deg": "Stbd rud rake",
    "ANGLE_CA1_deg": "Camber 1", "ANGLE_CA2_deg": "Camber 2",
    "ANGLE_CA3_deg": "Camber 3", "ANGLE_CA4_deg": "Camber 4",
    "ANGLE_CA5_deg": "Camber 5", "ANGLE_CA6_deg": "Camber 6",
    "ANGLE_WING_ROT_deg": "Wing rot.",
    "ANGLE_WING_TWIST_deg": "Wing twist", "PER_JIB_SHEET_pct": "Jib sheet",
    "PER_JIB_LEAD_pct": "Jib lead", "ANGLE_DB_RAKE_P_deg": "Port foil rake",
    "ANGLE_DB_RAKE_S_deg": "Stbd foil rake",
    "ANGLE_DB_CANT_P_deg": "Port foil cant", "ANGLE_DB_CANT_S_deg": "Stbd foil cant",
    "CURRENT_DIRECTION_deg": "Current dir", "CURRENT_MAGNITUDE_km_h_1": "Current spd",
    "LENGTH_DB_H_P_mm": "Port foil depth", "LENGTH_DB_H_S_mm": "Stbd foil depth",
}
KNOB_LABELS = SHAP_LABELS



def _lerp(a, b, t):
    return a + (b - a) * t


def _angle_lerp(a0, a1, t):
    diff = ((a1 - a0 + 180) % 360) - 180
    return (a0 + diff * t) % 360


def _precompute(df: pd.DataFrame, race_times: np.ndarray) -> dict:
    n = len(df)
    raw = np.clip(race_times, 0, n - 1 - 1e-9)
    i0  = raw.astype(int)
    i1  = np.minimum(i0 + 1, n - 1)
    frc = raw - i0

    def L(col):
        return _lerp(df[col].values[i0], df[col].values[i1], frc)

    def A(col):
        a0 = df[col].values[i0]
        a1 = df[col].values[i1]
        diff = ((a1 - a0 + 180) % 360) - 180
        return (a0 + diff * frc) % 360

    return {
        "lat":        L("LATITUDE_GPS_unk"),
        "lon":        L("LONGITUDE_GPS_unk"),
        "heading":    A("HEADING_deg"),
        "heading_opt":A("HEADING_optimal"),
        "twd":        A("TWD_SGP_deg"),
        "tws":        L("TWS_SGP_km_h_1"),
        "twa_actual": L("TWA_actual"),
        "twa_optimal":L("TWA_optimal"),
        "vmg_actual": L("VMG_actual"),
        "vmg_optimal":L("VMG_optimal"),
        "vmg_deficit":np.clip(L("VMG_deficit"), 0, None),
        "elapsed":    race_times,
        "sec_idx":    i0,
    }



def _geo_offset(lat, lon, bearing_deg, length_deg):
    brg  = np.radians(bearing_deg)
    dlat = length_deg * np.cos(brg)
    dlon = length_deg * np.sin(brg) / np.cos(np.radians(lat))
    return lat + dlat, lon + dlon



def _setup_figure(df: pd.DataFrame, marks_df: pd.DataFrame) -> dict:
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=C_BG)

    gs = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[0.15, 0.60, 0.25],
        hspace=0.42,
        left=0.055, right=0.975, top=0.95, bottom=0.075,
    )
    gs_mid = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs[1], wspace=0.08, width_ratios=[1.5, 1],
    )
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs[2], wspace=0.22, width_ratios=[1, 1],
    )

    ax_hdr  = fig.add_subplot(gs[0])
    ax_map  = fig.add_subplot(gs_mid[0])
    ax_vmg  = fig.add_subplot(gs_mid[1])
    ax_shap = fig.add_subplot(gs_bot[0])
    ax_knob = fig.add_subplot(gs_bot[1])

    for ax in (ax_hdr, ax_map, ax_vmg, ax_shap, ax_knob):
        ax.set_facecolor(C_PANEL)
        ax.tick_params(colors=C_MUTED, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_BORDER)

    ax_hdr.axis("off")

    ax_hdr.text(0.01, 0.90, "WindEdge · SailGP Digital Polar",
                transform=ax_hdr.transAxes,
                fontsize=13, fontweight="bold", color="white", va="top")
    ax_hdr.text(0.01, 0.48, "Halifax Race 1 · USA · Recommendations every second",
                transform=ax_hdr.transAxes,
                fontsize=9, color=C_MUTED, va="top")

    metric_x  = [0.29, 0.43, 0.57, 0.71, 0.855]
    metric_w  = 0.11
    metric_h  = 0.88
    mt_labels = ["Actual VMG", "Model-Optimal VMG", "VMG Deficit",
                 "TWA act → rec", "Wind speed · Leg"]
    mt_colors = [C_ACTUAL, C_OPTIMAL, C_DEFICIT, C_WIND, C_HEADING]
    mt_texts  = []

    for xi, label, col in zip(metric_x, mt_labels, mt_colors):
        box = FancyBboxPatch(
            (xi - 0.005, 0.02), metric_w, metric_h,
            boxstyle="round,pad=0.01", linewidth=1,
            edgecolor=C_BORDER, facecolor="#1E2330",
            transform=ax_hdr.transAxes, zorder=1,
        )
        ax_hdr.add_patch(box)
        ax_hdr.text(xi + metric_w / 2 - 0.005, 0.80, label,
                    transform=ax_hdr.transAxes,
                    fontsize=7, color=C_MUTED, ha="center", va="top")
        t = ax_hdr.text(xi + metric_w / 2 - 0.005, 0.45, "—",
                        transform=ax_hdr.transAxes,
                        fontsize=14, fontweight="bold", color=col,
                        ha="center", va="center")
        mt_texts.append(t)

    time_txt = ax_hdr.text(0.985, 0.90, "0:00 / 0:00",
                           transform=ax_hdr.transAxes,
                           fontsize=10, color=C_MUTED, ha="right", va="top")
    at_bound_txt = ax_hdr.text(0.985, 0.20, "",
                               transform=ax_hdr.transAxes,
                               fontsize=8, color=C_DEFICIT, ha="right", va="top")

    lat_c = df["LATITUDE_GPS_unk"].mean()
    ax_map.set_aspect(1 / np.cos(np.radians(lat_c)))

    pad = 0.004
    lon_vals = [df["LONGITUDE_GPS_unk"].min(), df["LONGITUDE_GPS_unk"].max()]
    lat_vals = [df["LATITUDE_GPS_unk"].min(),  df["LATITUDE_GPS_unk"].max()]
    if not marks_df.empty:
        lon_vals += [marks_df["LONGITUDE_deg"].min(), marks_df["LONGITUDE_deg"].max()]
        lat_vals += [marks_df["LATITUDE_deg"].min(),  marks_df["LATITUDE_deg"].max()]
    ax_map.set_xlim(min(lon_vals) - pad, max(lon_vals) + pad)
    ax_map.set_ylim(min(lat_vals) - pad, max(lat_vals) + pad)
    ax_map.set_xlabel("Longitude", color=C_MUTED, fontsize=8)
    ax_map.set_ylabel("Latitude",  color=C_MUTED, fontsize=8)
    ax_map.set_title("Course Map", color=C_TEXT, fontsize=10, pad=4)
    ax_map.tick_params(colors=C_MUTED, labelsize=7)

    ax_map.plot(df["LONGITUDE_GPS_unk"], df["LATITUDE_GPS_unk"],
                color="rgba" if False else "#3A3A5C", lw=1, alpha=0.5, zorder=1)

    MARK_COLORS = {"WG1": "#00BFFF", "WG2": "#00BFFF",
                   "LG1": "#FF6B35", "LG2": "#FF6B35",
                   "M1":  "#FFD700", "SL1": "#ADFF2F", "SL2": "#ADFF2F",
                   "FL1": "#ADFF2F", "FL2": "#ADFF2F"}
    if not marks_df.empty:
        for mark, grp in marks_df.groupby("MARK"):
            mlat = grp["LATITUDE_deg"].mean()
            mlon = grp["LONGITUDE_deg"].mean()
            mc   = MARK_COLORS.get(mark, "white")
            ax_map.scatter(mlon, mlat, s=60, color=mc, marker="^", zorder=5)
            ax_map.text(mlon + 0.0003, mlat + 0.0002, mark,
                        color=mc, fontsize=7, fontweight="bold", zorder=6)

    breadcrumb, = ax_map.plot([], [], color="#4466AA", lw=2, alpha=0.8, zorder=2)

    _ylo, _yhi = ax_map.get_ylim()
    arrow_len = (_yhi - _ylo) * 0.14

    def _make_arrow(color, lw=2.5, ms=10):
        arr = FancyArrowPatch(
            (df["LONGITUDE_GPS_unk"].iloc[0], df["LATITUDE_GPS_unk"].iloc[0]),
            (df["LONGITUDE_GPS_unk"].iloc[0] + 0.001, df["LATITUDE_GPS_unk"].iloc[0]),
            arrowstyle="->", mutation_scale=ms,
            color=color, linewidth=lw, zorder=7, clip_on=False,
        )
        ax_map.add_patch(arr)
        return arr

    arrow_wind = _make_arrow(C_WIND,    lw=2.5, ms=10)
    arrow_head = _make_arrow(C_HEADING, lw=2.5, ms=10)
    arrow_rec  = _make_arrow(C_REC,     lw=2.0, ms=10)

    boat_dot, = ax_map.plot([], [], "o", color=C_USA, ms=12, zorder=8,
                            markeredgecolor="white", markeredgewidth=1.5)

    from matplotlib.lines import Line2D
    ax_map.legend(
        handles=[
            Line2D([0], [0], color=C_WIND,    lw=2, label="Wind FROM"),
            Line2D([0], [0], color=C_HEADING, lw=2, label="Actual heading"),
            Line2D([0], [0], color=C_REC,     lw=2, label="Rec. heading"),
        ],
        fontsize=7, facecolor=C_PANEL, edgecolor=C_BORDER,
        labelcolor=C_TEXT, loc="lower left", framealpha=0.9,
    )

    elapsed_all = (
        pd.to_datetime(df["DATETIME"], utc=True) - pd.to_datetime(df["DATETIME"].iloc[0], utc=True)
    ).dt.total_seconds().values

    ax_vmg.set_facecolor(C_PANEL)
    ax_vmg.set_xlim(elapsed_all[0], elapsed_all[-1])
    ax_vmg.set_ylim(-80, 65)
    ax_vmg.set_xlabel("Elapsed (s)", color=C_MUTED, fontsize=8)
    ax_vmg.set_ylabel("VMG (km/h)",  color=C_MUTED, fontsize=8)
    ax_vmg.set_title("VMG — USA Actual vs Model-Optimal vs Winner", color=C_TEXT, fontsize=10, pad=4)
    ax_vmg.axhline(0, color=C_MUTED, lw=0.6, alpha=0.4)

    opt_a = df["VMG_optimal"].values
    act_a = df["VMG_actual"].values
    ax_vmg.fill_between(elapsed_all, act_a, opt_a,
                         where=(opt_a > act_a),
                         color=C_DEFICIT, alpha=0.22, zorder=1)

    if "firstplace_vmg" in df.columns and df["firstplace_vmg"].notna().any():
        fp_team = df["firstplace_team"].iloc[0] if "firstplace_team" in df.columns else "1st"
        ax_vmg.plot(elapsed_all, df["firstplace_vmg"].values, color=C_HEADING,
                    lw=1.1, ls="-.", alpha=0.8, zorder=2, label=f"{fp_team} actual (winner)")

    ax_vmg.plot(elapsed_all, opt_a, color=C_OPTIMAL, lw=1.2,
                ls="--", alpha=0.85, zorder=3, label="USA model-optimal")
    ax_vmg.plot(elapsed_all, act_a, color=C_ACTUAL,  lw=1.5,
                alpha=0.85, zorder=4, label="USA actual")
    ax_vmg.legend(fontsize=6.5, facecolor=C_PANEL, edgecolor=C_BORDER,
                  labelcolor=C_TEXT, loc="lower right", framealpha=0.9)

    vmg_cursor = ax_vmg.axvline(0, color="white", lw=1.5, alpha=0.7, zorder=5)
    vmg_dot,   = ax_vmg.plot([], [], "o", color=C_ACTUAL, ms=5, zorder=6)

    ax_shap.set_title("Why this VMG? (SHAP)", color=C_TEXT, fontsize=9, pad=3)
    ax_knob.set_title("Top Knob Adjustments",  color=C_TEXT, fontsize=9, pad=3)
    for ax in (ax_shap, ax_knob):
        ax.tick_params(colors=C_MUTED, labelsize=7.5)
        ax.set_xlabel("Impact on VMG (km/h)", color=C_MUTED, fontsize=7.5)

    fig.text(0.5, 0.018,
             "Steady-state approximation · conditions held fixed · "
             "coaching-grade associations · model R²=0.96 RMSE=8.1 km/h",
             ha="center", fontsize=7, color="#555555")

    return {
        "fig": fig,
        "ax_map": ax_map, "ax_vmg": ax_vmg,
        "ax_shap": ax_shap, "ax_knob": ax_knob,
        "breadcrumb": breadcrumb,
        "boat_dot": boat_dot,
        "arrow_wind": arrow_wind,
        "arrow_head": arrow_head,
        "arrow_rec":  arrow_rec,
        "vmg_cursor": vmg_cursor,
        "vmg_dot":    vmg_dot,
        "mt_texts":   mt_texts,
        "time_txt":   time_txt,
        "at_bound_txt": at_bound_txt,
        "arrow_len": arrow_len,
        "elapsed_all": elapsed_all,
    }



def _draw_shap(ax, row: pd.Series) -> None:
    ax.clear()
    ax.set_facecolor(C_PANEL)
    ax.set_title("Why this VMG? (SHAP)", color=C_TEXT, fontsize=9, pad=3)
    ax.set_xlabel("Impact (km/h)", color=C_MUTED, fontsize=7.5)
    ax.tick_params(colors=C_MUTED, labelsize=7.5)
    for spine in ax.spines.values():
        spine.set_edgecolor(C_BORDER)

    names, vals = [], []
    for i in range(1, 6):
        n = row.get(f"shap{i}_feature")
        v = row.get(f"shap{i}_value", 0.0)
        if n is None or pd.isna(n):
            continue
        names.append(SHAP_LABELS.get(str(n), str(n).replace("_", " ")))
        vals.append(float(v))

    if not names:
        return
    colors = [C_SHAP_P if v > 0 else C_SHAP_N for v in vals]
    bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1], edgecolor="none")
    ax.axvline(0, color=C_MUTED, lw=0.7)
    mx = max(abs(v) for v in vals) * 1.6 or 1
    ax.set_xlim(-mx, mx)
    for bar, val in zip(bars, vals[::-1]):
        ax.text(val + mx * 0.05 * np.sign(val), bar.get_y() + bar.get_height() / 2,
                f"{val:+.2f}", va="center", ha="left" if val >= 0 else "right",
                fontsize=7, color=C_TEXT)


def _draw_knob(ax, row: pd.Series) -> None:
    ax.clear()
    ax.set_facecolor(C_PANEL)
    ax.set_title("Top Knob Adjustments", color=C_TEXT, fontsize=9, pad=3)
    ax.set_xlabel("Recommended change", color=C_MUTED, fontsize=7.5)
    ax.tick_params(colors=C_MUTED, labelsize=7.5)
    for spine in ax.spines.values():
        spine.set_edgecolor(C_BORDER)

    names, deltas = [], []
    for i in range(1, 6):
        n = row.get(f"knob{i}_name")
        d = row.get(f"knob{i}_delta", 0.0)
        if n is None or pd.isna(n) or pd.isna(d):
            continue
        names.append(KNOB_LABELS.get(str(n), str(n).replace("_", " ")))
        deltas.append(float(d))

    if not names:
        ax.text(0.5, 0.5, "Current setup near optimal ✓",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=10, color=C_OPTIMAL)
        return

    colors = [C_OPTIMAL if d > 0 else C_DEFICIT for d in deltas]
    bars = ax.barh(names[::-1], deltas[::-1], color=colors[::-1], edgecolor="none")
    ax.axvline(0, color=C_MUTED, lw=0.7)
    mx = max(abs(d) for d in deltas) * 1.6 or 1
    ax.set_xlim(-mx, mx)
    for bar, delta in zip(bars, deltas[::-1]):
        label = f"{delta:+.2f}"
        ax.text(delta + mx * 0.05 * np.sign(delta),
                bar.get_y() + bar.get_height() / 2,
                label, va="center", ha="left" if delta >= 0 else "right",
                fontsize=7, color=C_TEXT)



def render_video(
    parquet_path: Path = SCORED_PARQUET,
    fps: int = DEFAULT_FPS,
    race_seconds_per_video_second: float = DEFAULT_SPEED,
    start_time: Optional[float] = DEFAULT_START,
    end_time:   Optional[float] = DEFAULT_END,
    output_path: Path = DEFAULT_OUT,
) -> Path:
    parquet_path = Path(parquet_path)
    output_path  = Path(output_path)

    print("Loading scored race file …")
    if not parquet_path.exists():
        raise FileNotFoundError(f"Scored parquet not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    df["DATETIME"] = pd.to_datetime(df["DATETIME"], utc=True)
    df["elapsed_s"] = (
        (df["DATETIME"] - df["DATETIME"].iloc[0]).dt.total_seconds()
    )

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            f"Scored parquet is missing expected columns:\n  {missing}\n"
            "Re-run scripts/run_recommender.py to regenerate the file."
        )
    print(f"  {len(df)} race-seconds loaded, {len(df.columns)} columns — all required columns present")

    t0 = start_time if start_time is not None else float(df["elapsed_s"].iloc[0])
    t1 = end_time   if end_time   is not None else float(df["elapsed_s"].iloc[-1])
    df = df[(df["elapsed_s"] >= t0) & (df["elapsed_s"] <= t1)].copy().reset_index(drop=True)
    df["elapsed_s"] -= df["elapsed_s"].iloc[0]
    race_dur = float(df["elapsed_s"].iloc[-1])

    n_frames     = int(np.ceil(race_dur / race_seconds_per_video_second * fps))
    video_dur_s  = n_frames / fps
    race_times   = np.linspace(0, race_dur - 1e-9, n_frames)

    print(f"  Clip: {t0:.0f}–{t1:.0f} s of race  ({race_dur:.0f} race-seconds)")
    print(f"  Speed: {race_seconds_per_video_second}× → "
          f"{video_dur_s:.1f} s video  ({video_dur_s/60:.1f} min)")
    print(f"  Frames: {n_frames}  at {fps} fps")

    print("Pre-computing interpolated frame values …")
    interp = _precompute(df, race_times)

    try:
        from src.data.load import load_marks
        from src.config import DATA_ROOT
        marks_all = load_marks(DATA_ROOT)
        marks_df  = marks_all[(marks_all["event"] == "Halifax") &
                               (marks_all["race"]  == "Race_1")]
    except Exception:
        marks_df = pd.DataFrame()

    print("Setting up figure …")
    artists = _setup_figure(df, marks_df)
    fig     = artists["fig"]

    total_race_s = int(df["elapsed_s"].iloc[-1])

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import os
        from imageio_ffmpeg import get_ffmpeg_exe
        os.environ["IMAGEIO_FFMPEG_EXE"] = get_ffmpeg_exe()
        import imageio.v2 as iio
    except ImportError:
        raise RuntimeError(
            "imageio-ffmpeg not found. Install with:\n  pip install imageio-ffmpeg"
        )

    prev_sec_idx = -1
    t_start = time.time()

    print(f"Rendering {n_frames} frames to {output_path} …")

    writer_kwargs = {
        "fps": fps,
        "codec": "libx264",
        "quality": 8,
        "macro_block_size": 8,
        "pixelformat": "yuv420p",
    }

    with iio.get_writer(str(output_path), **writer_kwargs) as writer:
        for fi in range(n_frames):
            lat   = float(interp["lat"][fi])
            lon   = float(interp["lon"][fi])
            hdg   = float(interp["heading"][fi])
            hdg_r = float(interp["heading_opt"][fi])
            twd   = float(interp["twd"][fi])
            tws   = float(interp["tws"][fi])
            twa_a = float(interp["twa_actual"][fi])
            twa_r = float(interp["twa_optimal"][fi])
            vmg_a = float(interp["vmg_actual"][fi])
            vmg_o = float(interp["vmg_optimal"][fi])
            def_v = float(interp["vmg_deficit"][fi])
            el    = float(interp["elapsed"][fi])
            si    = int(interp["sec_idx"][fi])

            aln = artists["arrow_len"]

            trail_end = si + 1
            artists["breadcrumb"].set_xdata(df["LONGITUDE_GPS_unk"].values[:trail_end])
            artists["breadcrumb"].set_ydata(df["LATITUDE_GPS_unk"].values[:trail_end])

            artists["boat_dot"].set_xdata([lon])
            artists["boat_dot"].set_ydata([lat])

            wl, wlo = _geo_offset(lat, lon, twd, aln * 1.1)
            artists["arrow_wind"].set_positions((lon, lat), (wlo, wl))

            hl, hlo = _geo_offset(lat, lon, hdg, aln)
            artists["arrow_head"].set_positions((lon, lat), (hlo, hl))

            rl, rlo = _geo_offset(lat, lon, hdg_r, aln)
            artists["arrow_rec"].set_positions((lon, lat), (rlo, rl))

            artists["vmg_cursor"].set_xdata([el, el])
            artists["vmg_dot"].set_xdata([el])
            artists["vmg_dot"].set_ydata([vmg_a])

            at_b = bool(df["at_bound"].iloc[si]) if si < len(df) else False
            e_m, e_s = int(el) // 60, int(el) % 60
            t_m, t_s = total_race_s // 60, total_race_s % 60
            artists["time_txt"].set_text(f"{e_m:02d}:{e_s:02d} / {t_m:02d}:{t_s:02d}")
            artists["at_bound_txt"].set_text("angle at boundary" if at_b else "")

            row = df.iloc[si]
            deficit_col = C_DEFICIT if def_v > 10 else (C_OPTIMAL if def_v < 3 else C_WIND)
            metric_vals = [
                f"{vmg_a:.1f} km/h",
                f"{vmg_o:.1f} km/h",
                f"{def_v:.1f} km/h",
                f"{twa_a:.1f}°→{twa_r:.1f}°",
                f"{tws:.1f} km/h · Leg {int(row.get('TRK_LEG_NUM_unk', 0))}",
            ]
            for txt, val in zip(artists["mt_texts"], metric_vals):
                txt.set_text(val)
            artists["mt_texts"][2].set_color(deficit_col)

            if si != prev_sec_idx:
                _draw_shap(artists["ax_shap"], row)
                _draw_knob(artists["ax_knob"], row)
                prev_sec_idx = si

            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            writer.append_data(buf)

            if fi % fps == 0 or fi == n_frames - 1:
                elapsed_wall = time.time() - t_start
                fps_actual   = (fi + 1) / elapsed_wall if elapsed_wall > 0 else 0
                eta          = (n_frames - fi - 1) / fps_actual if fps_actual > 0 else 0
                pct          = (fi + 1) / n_frames * 100
                print(f"  Frame {fi+1:>5}/{n_frames}  ({pct:4.0f}%)  "
                      f"{fps_actual:.1f} fps  ETA {eta:.0f}s", flush=True)

    wall = time.time() - t_start
    size_mb = output_path.stat().st_size / 1e6
    print(f"\n✓  Done in {wall:.0f}s")
    print(f"   Output : {output_path.resolve()}")
    print(f"   Duration: {video_dur_s:.1f}s  ({fps} fps, {n_frames} frames)")
    print(f"   File size: {size_mb:.1f} MB")
    return output_path



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render scored race file to MP4")
    parser.add_argument("--fps",   type=int,   default=DEFAULT_FPS)
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED,
                        help="Race-seconds per video-second (default 4)")
    parser.add_argument("--start", type=float, default=DEFAULT_START,
                        help="Race elapsed second to start (default 200 = hero clip)")
    parser.add_argument("--end",   type=float, default=DEFAULT_END,
                        help="Race elapsed second to end (default 450 = hero clip)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--full",  action="store_true",
                        help="Render full race (overrides --start/--end, sets speed=5)")
    args = parser.parse_args()

    if args.full:
        args.start = 0
        args.end   = 800
        args.speed = 5.0
        args.output = Path("reports/windedge_full_race.mp4")

    render_video(
        fps=args.fps,
        race_seconds_per_video_second=args.speed,
        start_time=args.start,
        end_time=args.end,
        output_path=args.output,
    )
