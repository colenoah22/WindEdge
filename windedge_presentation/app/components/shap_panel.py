
import pandas as pd
import plotly.graph_objects as go

_SHAP_LABELS = {
    "ABS_TWA_deg":          "Wind angle (|TWA|)",
    "TWS_SGP_km_h_1":       "Wind speed (TWS)",
    "HEEL_deg":             "Heel angle",
    "PITCH_deg":            "Pitch",
    "LEEWAY_deg":           "Leeway",
    "TRK_LEG_NUM_unk":      "Current leg",
    "LENGTH_RH_P_mm":       "Port ride height",
    "LENGTH_RH_S_mm":       "Stbd ride height",
    "LENGTH_RH_BOW_mm":     "Bow ride height",
    "ANGLE_RUD_RAKE_P_deg": "Port rudder rake",
    "ANGLE_RUD_RAKE_S_deg": "Stbd rudder rake",
    "ANGLE_CA1_deg":        "Wing camber 1",
    "ANGLE_CA2_deg":        "Wing camber 2",
    "ANGLE_CA4_deg":        "Wing camber 4",
    "ANGLE_WING_ROT_deg":   "Wing rotation",
    "ANGLE_WING_TWIST_deg": "Wing twist",
    "PER_JIB_SHEET_pct":    "Jib sheet",
    "PER_JIB_LEAD_pct":     "Jib lead",
    "ANGLE_DB_RAKE_P_deg":  "Port foil rake",
    "ANGLE_DB_RAKE_S_deg":  "Stbd foil rake",
}


def build_shap_panel(row: pd.Series) -> go.Figure:
    features, values = [], []
    for i in range(1, 6):
        feat = row.get(f"shap{i}_feature")
        val  = row.get(f"shap{i}_value", 0.0)
        if feat is None or pd.isna(feat):
            continue
        label = _SHAP_LABELS.get(str(feat), str(feat).replace("_", " "))
        features.append(label)
        values.append(float(val))

    if not features:
        fig = go.Figure()
        fig.update_layout(paper_bgcolor="#0E1117", height=240)
        return fig

    colors = ["#4CAF50" if v > 0 else "#EF5350" for v in values]

    fig = go.Figure(go.Bar(
        x=values[::-1],
        y=features[::-1],
        orientation="h",
        marker_color=colors[::-1],
        text=[f"{v:+.2f}" for v in values[::-1]],
        textposition="outside",
        textfont={"color": "white", "size": 10},
        hovertemplate="%{y}: %{x:+.3f} km/h<extra></extra>",
    ))

    max_abs = max(abs(v) for v in values) if values else 1
    fig.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        font={"color": "white"},
        xaxis={
            "title": "SHAP value (km/h on VMG)",
            "gridcolor": "rgba(255,255,255,0.07)",
            "zeroline": True, "zerolinecolor": "rgba(255,255,255,0.3)",
            "color": "white",
            "range": [-(max_abs * 1.5), max_abs * 1.5],
            "tickfont": {"size": 9},
        },
        yaxis={"tickfont": {"size": 10}, "color": "white"},
        margin={"t": 28, "b": 30, "l": 5, "r": 55},
        height=240,
        title={"text": "Why this VMG? (SHAP)", "font": {"color": "#aaa", "size": 11}, "x": 0.5},
    )
    return fig
