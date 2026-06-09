
from typing import Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go


_USA_BLUE   = "#3C3B6E"
_TRACK_OLD  = "rgba(100,100,180,0.35)"
_WIND_COLOR = "#00CFFF"
_HEAD_COLOR = "#FFD700"


def _offset(lat, lon, bearing_deg, dist_m):
    R = 6_371_000.0
    brg = np.radians(bearing_deg)
    dlat = (dist_m / R) * np.cos(brg)
    dlon = (dist_m / R) * np.sin(brg) / np.cos(np.radians(lat))
    return lat + np.degrees(dlat), lon + np.degrees(dlon)


def build_course_map(
    df: pd.DataFrame,
    frame_idx: int,
    marks_df: Optional[pd.DataFrame] = None,
) -> go.Figure:
    fig = go.Figure()
    cur = df.iloc[frame_idx]
    lat, lon = float(cur["LATITUDE_GPS_unk"]), float(cur["LONGITUDE_GPS_unk"])

    fig.add_trace(go.Scattermapbox(
        lat=df["LATITUDE_GPS_unk"], lon=df["LONGITUDE_GPS_unk"],
        mode="lines", line={"color": "rgba(80,80,80,0.4)", "width": 1},
        hoverinfo="skip", showlegend=False,
    ))

    past = df.iloc[: frame_idx + 1]
    fig.add_trace(go.Scattermapbox(
        lat=past["LATITUDE_GPS_unk"], lon=past["LONGITUDE_GPS_unk"],
        mode="lines", line={"color": _TRACK_OLD, "width": 2},
        hoverinfo="skip", showlegend=False,
    ))

    hdg = float(cur.get("HEADING_deg", 0))
    hl, hlo = _offset(lat, lon, hdg, 120)
    fig.add_trace(go.Scattermapbox(
        lat=[lat, hl], lon=[lon, hlo],
        mode="lines", line={"color": _HEAD_COLOR, "width": 3},
        hoverinfo="skip", showlegend=False,
    ))

    twd = float(cur.get("TWD_SGP_deg", 0))
    tws = float(cur.get("TWS_SGP_km_h_1", 25))
    wl, wlo = _offset(lat, lon, twd, 160)
    fig.add_trace(go.Scattermapbox(
        lat=[lat, wl], lon=[lon, wlo],
        mode="lines", line={"color": _WIND_COLOR, "width": 2},
        hovertemplate=f"Wind FROM {twd:.0f}°  {tws:.1f} km/h<extra></extra>",
        name="Wind", showlegend=True,
    ))

    opt_hdg = float(cur.get("HEADING_optimal", hdg))
    rl, rlo = _offset(lat, lon, opt_hdg, 150)
    fig.add_trace(go.Scattermapbox(
        lat=[lat, rl], lon=[lon, rlo],
        mode="lines", line={"color": "#4CAF50", "width": 2},
        hovertemplate=f"Recommended heading: {opt_hdg:.0f}°<extra></extra>",
        name="Rec. heading", showlegend=True,
    ))

    if marks_df is not None and not marks_df.empty:
        mark_pos = marks_df.groupby("MARK")[["LATITUDE_deg","LONGITUDE_deg"]].mean()
        mark_colors = {
            "WG1": "#00BFFF", "WG2": "#00BFFF",
            "LG1": "#FF6B35", "LG2": "#FF6B35",
            "M1":  "#FFD700",
            "SL1": "#ADFF2F", "SL2": "#ADFF2F",
            "FL1": "#ADFF2F", "FL2": "#ADFF2F",
        }
        for mark, row in mark_pos.iterrows():
            fig.add_trace(go.Scattermapbox(
                lat=[row["LATITUDE_deg"]], lon=[row["LONGITUDE_deg"]],
                mode="markers+text",
                marker={"size": 10, "color": mark_colors.get(mark, "#FFF")},
                text=[mark], textposition="top right",
                textfont={"size": 9, "color": mark_colors.get(mark, "#FFF")},
                hovertemplate=f"<b>{mark}</b><extra></extra>",
                showlegend=False,
            ))

    deficit = float(cur.get("VMG_deficit", 0))
    ring_color = "#FF4500" if deficit > 5 else _USA_BLUE
    fig.add_trace(go.Scattermapbox(
        lat=[lat], lon=[lon],
        mode="markers+text",
        marker={"size": 18, "color": _USA_BLUE,
                "opacity": 1.0},
        text=["USA"], textposition="top center",
        textfont={"size": 12, "color": "white"},
        hovertemplate=(
            f"<b>USA</b><br>"
            f"VMG: {cur.get('VMG_actual',0):.1f} km/h<br>"
            f"Optimal: {cur.get('VMG_optimal',0):.1f} km/h<br>"
            f"Deficit: {deficit:.1f} km/h<extra></extra>"
        ),
        name="USA", showlegend=False,
    ))

    center_lat = df["LATITUDE_GPS_unk"].mean()
    center_lon = df["LONGITUDE_GPS_unk"].mean()
    fig.update_layout(
        mapbox={
            "style": "carto-darkmatter",
            "center": {"lat": center_lat, "lon": center_lon},
            "zoom": 13.2,
        },
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        paper_bgcolor="#0E1117",
        legend={"font": {"color": "white", "size": 10},
                "bgcolor": "rgba(14,17,23,0.7)",
                "x": 0.01, "y": 0.99},
        height=640,
    )
    return fig
