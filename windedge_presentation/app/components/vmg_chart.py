
import pandas as pd
import plotly.graph_objects as go


def build_vmg_chart(df: pd.DataFrame, frame_idx: int) -> go.Figure:
    elapsed = ((df["DATETIME"] - df["DATETIME"].iloc[0])
               .dt.total_seconds().astype(int))

    actual  = df["VMG_actual"].values
    optimal = df["VMG_optimal"].values
    cur_s   = int(elapsed.iloc[frame_idx])
    cur_vmg = float(df["VMG_actual"].iloc[frame_idx])
    cur_opt = float(df["VMG_optimal"].iloc[frame_idx])

    fig = go.Figure()

    fig.add_hline(y=0, line_color="rgba(255,255,255,0.2)", line_width=1)

    fig.add_trace(go.Scatter(
        x=elapsed, y=optimal,
        fill=None, mode="lines",
        line={"color": "rgba(0,0,0,0)", "width": 0},
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=elapsed, y=actual,
        fill="tonexty",
        fillcolor="rgba(255,107,53,0.20)",
        mode="none",
        name="Deficit area", showlegend=False, hoverinfo="skip",
    ))

    fig.add_trace(go.Scatter(
        x=elapsed, y=optimal,
        mode="lines",
        line={"color": "#4CAF50", "width": 1.5, "dash": "dot"},
        name="USA model-optimal",
        hovertemplate="%{y:.1f} km/h<extra>Optimal</extra>",
    ))

    fig.add_trace(go.Scatter(
        x=elapsed, y=actual,
        mode="lines",
        line={"color": "#2196F3", "width": 2},
        name="USA actual",
        hovertemplate="%{y:.1f} km/h<extra>Actual</extra>",
    ))

    fig.add_vline(
        x=cur_s,
        line_color="rgba(255,255,255,0.6)",
        line_width=1.5,
        line_dash="dash",
    )

    fig.add_annotation(
        x=cur_s, y=cur_vmg,
        text=f"  {cur_vmg:.1f}",
        showarrow=False,
        font={"color": "#2196F3", "size": 11},
        xanchor="left",
    )

    fig.update_layout(
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font={"color": "white"},
        xaxis={
            "title": "Elapsed time (s)",
            "gridcolor": "rgba(255,255,255,0.07)",
            "zeroline": False,
            "color": "white",
        },
        yaxis={
            "title": "VMG (km/h)",
            "gridcolor": "rgba(255,255,255,0.07)",
            "zeroline": False,
            "color": "white",
        },
        legend={
            "font": {"color": "white", "size": 10},
            "bgcolor": "rgba(0,0,0,0)",
            "orientation": "h",
            "x": 0, "y": 1.08,
        },
        margin={"t": 30, "b": 40, "l": 55, "r": 10},
        height=210,
        title={
            "text": "USA Actual vs Model-Optimal",
            "font": {"color": "white", "size": 12},
            "x": 0.5,
        },
    )
    return fig
