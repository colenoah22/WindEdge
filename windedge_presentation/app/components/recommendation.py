
import pandas as pd
import plotly.graph_objects as go

_KNOB_SHORT = {
    "ANGLE_RUD_RAKE_P_deg": "Port rudder rake",
    "ANGLE_RUD_RAKE_S_deg": "Stbd rudder rake",
    "ANGLE_CA1_deg":        "Wing camber 1",
    "ANGLE_CA2_deg":        "Wing camber 2",
    "ANGLE_CA4_deg":        "Wing camber 4",
    "ANGLE_CA5_deg":        "Wing camber 5",
    "ANGLE_CA6_deg":        "Wing camber 6",
    "ANGLE_WING_ROT_deg":   "Wing rotation",
    "ANGLE_WING_TWIST_deg": "Wing twist",
    "PER_JIB_SHEET_pct":    "Jib sheet",
    "PER_JIB_LEAD_pct":     "Jib lead",
    "ANGLE_DB_RAKE_P_deg":  "Port foil rake",
    "ANGLE_DB_RAKE_S_deg":  "Stbd foil rake",
}

_UNITS = {
    "ANGLE_WING_ROT_deg": "°", "ANGLE_WING_TWIST_deg": "°",
    "ANGLE_CA1_deg": "°", "ANGLE_CA2_deg": "°",
    "ANGLE_CA4_deg": "°", "ANGLE_CA5_deg": "°", "ANGLE_CA6_deg": "°",
    "ANGLE_DB_RAKE_P_deg": "°", "ANGLE_DB_RAKE_S_deg": "°",
    "ANGLE_RUD_RAKE_P_deg": "°", "ANGLE_RUD_RAKE_S_deg": "°",
    "PER_JIB_SHEET_pct": "%", "PER_JIB_LEAD_pct": "%",
}


def build_recommendation_panel(row: pd.Series) -> go.Figure:
    knobs, deltas, currents, optimals = [], [], [], []
    for i in range(1, 6):
        name  = row.get(f"knob{i}_name")
        delta = row.get(f"knob{i}_delta", 0.0)
        cur   = row.get(f"knob{i}_actual", 0.0)
        opt   = row.get(f"knob{i}_optimal", 0.0)
        if name is None or pd.isna(name) or pd.isna(delta):
            continue
        knobs.append(str(name))
        deltas.append(float(delta))
        currents.append(float(cur))
        optimals.append(float(opt))

    if not knobs:
        fig = go.Figure()
        fig.add_annotation(
            text="No significant adjustments needed",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font={"color": "#4CAF50", "size": 13},
        )
        fig.update_layout(paper_bgcolor="#161B22", height=240)
        return fig

    labels = [_KNOB_SHORT.get(k, k.replace("_", " ")) for k in knobs]
    units  = [_UNITS.get(k, "") for k in knobs]

    bar_colors = ["#4CAF50" if d > 0 else "#FF6B35" for d in deltas]
    hover = [
        f"<b>{labels[i]}</b><br>"
        f"Current: {currents[i]:.2f}{units[i]}<br>"
        f"Optimal: {optimals[i]:.2f}{units[i]}<br>"
        f"Change: {deltas[i]:+.2f}{units[i]}"
        for i in range(len(knobs))
    ]

    fig = go.Figure(go.Bar(
        x=deltas[::-1],
        y=labels[::-1],
        orientation="h",
        marker_color=bar_colors[::-1],
        text=[f"{d:+.2f}{u}" for d, u in zip(deltas[::-1], units[::-1])],
        textposition="outside",
        textfont={"color": "white", "size": 10},
        hovertemplate=[h + "<extra></extra>" for h in hover[::-1]],
    ))

    max_abs = max(abs(d) for d in deltas) if deltas else 1
    fig.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        font={"color": "white"},
        xaxis={
            "title": "Recommended change",
            "gridcolor": "rgba(255,255,255,0.07)",
            "zeroline": True, "zerolinecolor": "rgba(255,255,255,0.3)",
            "color": "white",
            "range": [-(max_abs * 1.6), max_abs * 1.6],
            "tickfont": {"size": 9},
        },
        yaxis={"tickfont": {"size": 10}, "color": "white"},
        margin={"t": 28, "b": 30, "l": 5, "r": 65},
        height=240,
        title={"text": "Top Knob Adjustments", "font": {"color": "#aaa", "size": 11}, "x": 0.5},
    )
    return fig
