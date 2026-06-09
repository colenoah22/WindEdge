
import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_HERE       = Path(__file__).resolve()
PROCESSED   = _HERE.parents[1] / "data" / "processed"
USA_PARQUET = PROCESSED / "scored_Race_1_USA.parquet"
ESP_PARQUET = PROCESSED / "scored_race1_ESP.parquet"
STATS_JSON  = PROCESSED / "tactics_stats.json"
SEP_PARQUET = PROCESSED / "tactics_separation.parquet"

C_USA = "#3C3B6E"
C_ESP = "#AA151B"
C_CEIL = "#4CAF50"
DARK  = "#0E1117"
PANEL = "#161B22"

st.set_page_config(page_title="WindEdge · Tactics vs Execution", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background-color:#0E1117; }
  [data-testid="stHeader"]           { background-color:#0E1117; }
  h1,h2,h3,h4,p,label,span,td,th     { color:white !important; }
  .card { background:#161B22; border:1px solid #30363D; border-radius:10px; padding:14px 16px; height:100%; }
  .lbl  { font-size:0.70rem; color:#8B949E; text-transform:uppercase; letter-spacing:0.5px; }
  .row2 { display:flex; justify-content:space-between; align-items:baseline; margin-top:6px; }
  .val  { font-size:1.5rem; font-weight:700; }
  .who  { font-size:0.72rem; color:#8B949E; margin-top:6px; }
  .thesis { background:rgba(76,175,80,0.08); border:1px solid #4CAF50; border-radius:8px;
            padding:10px 14px; font-size:0.9rem; color:#A5D6A7; }
  .summary { background:rgba(33,150,243,0.07); border:1px solid #2196F3; border-radius:10px;
             padding:16px 18px; font-size:1.02rem; line-height:1.5; }
  .cap { color:#8B949E; font-size:0.84rem; margin-top:2px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading…")
def load():
    usa = pd.read_parquet(USA_PARQUET); esp = pd.read_parquet(ESP_PARQUET)
    for d in (usa, esp):
        d["DATETIME"] = pd.to_datetime(d["DATETIME"], utc=True)
        d["elapsed_s"] = (d["DATETIME"] - d["DATETIME"].iloc[0]).dt.total_seconds().astype(int)
        d["VMG_deficit"] = d["VMG_deficit"].clip(lower=0)
    stats = json.loads(STATS_JSON.read_text()) if STATS_JSON.exists() else {}
    sep = pd.read_parquet(SEP_PARQUET) if SEP_PARQUET.exists() else pd.DataFrame()
    return usa, esp, stats, sep


usa, esp, stats, sep = load()
M = stats.get("metrics", {})

st.markdown(
    "<h2 style='margin-bottom:0'>Why ESP's ceiling — and deficit — is bigger</h2>"
    "<p style='color:#8B949E;margin-top:2px'>Halifax Race 1 · ESP (1st) vs USA (10th)</p>",
    unsafe_allow_html=True,
)
st.markdown("<div style='margin-top:12px'></div>", unsafe_allow_html=True)


def metric_card(label, usa_v, esp_v, fmt, higher_better=True, lower_better=False):
    if lower_better:
        esp_wins = esp_v < usa_v
    else:
        esp_wins = esp_v > usa_v
    esp_col = "#4CAF50" if esp_wins else "white"
    usa_col = "#4CAF50" if not esp_wins else "white"
    winner  = "ESP ▲" if esp_wins else "USA ▲"
    return (
        f"<div class='card'><div class='lbl'>{label}</div>"
        f"<div class='row2'><span style='color:#8B949E;font-size:0.8rem'>USA</span>"
        f"<span class='val' style='color:{usa_col}'>{fmt.format(usa_v)}</span></div>"
        f"<div class='row2'><span style='color:#8B949E;font-size:0.8rem'>ESP</span>"
        f"<span class='val' style='color:{esp_col}'>{fmt.format(esp_v)}</span></div>"
        f"<div class='who'>Winner: <b>{winner}</b></div></div>"
    )

c = st.columns(4)
with c[0]:
    st.markdown(metric_card("Mean actual VMG (km/h)",
                M["mean_actual_vmg"]["USA"], M["mean_actual_vmg"]["ESP"], "{:.2f}"),
                unsafe_allow_html=True)
with c[1]:
    st.markdown(metric_card("Mean TWS experienced (km/h)",
                M["mean_tws"]["USA"], M["mean_tws"]["ESP"], "{:.2f}"),
                unsafe_allow_html=True)
with c[2]:
    st.markdown(metric_card("Mean model ceiling (km/h)",
                M["mean_ceiling"]["USA"], M["mean_ceiling"]["ESP"], "{:.2f}"),
                unsafe_allow_html=True)
with c[3]:
    st.markdown(metric_card("Final race rank",
                M["rank"]["USA"], M["rank"]["ESP"], "{:.0f}", lower_better=True),
                unsafe_allow_html=True)

st.markdown("<div style='margin-top:14px'></div>", unsafe_allow_html=True)


def dist_chart(series, title, color, xrange, xtitle, mean_v):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=series, histnorm="probability density",
                               marker_color=color, opacity=0.85, nbinsx=40))
    fig.add_vline(x=mean_v, line_color="white", line_dash="dash", line_width=1.5,
                  annotation_text=f"mean {mean_v:.1f}", annotation_font_color="white",
                  annotation_font_size=10)
    fig.update_layout(
        title={"text": title, "font": {"color": "white", "size": 12}, "x": 0.5},
        paper_bgcolor=DARK, plot_bgcolor=DARK, font={"color": "white"},
        xaxis={"title": xtitle, "range": xrange, "gridcolor": "rgba(255,255,255,0.07)", "color": "white"},
        yaxis={"title": "density", "gridcolor": "rgba(255,255,255,0.07)", "color": "white"},
        margin={"t": 36, "b": 40, "l": 50, "r": 12}, height=300, showlegend=False,
    )
    return fig


def overlay_chart(s_usa, s_esp, title, xrange, xtitle, nb=40):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=s_esp, histnorm="probability density", name="ESP (1st)",
                               marker_color=C_ESP, opacity=0.55, nbinsx=nb))
    fig.add_trace(go.Histogram(x=s_usa, histnorm="probability density", name="USA (10th)",
                               marker_color=C_USA, opacity=0.55, nbinsx=nb))
    fig.update_layout(
        barmode="overlay",
        title={"text": title, "font": {"color": "white", "size": 12}, "x": 0.5},
        paper_bgcolor=DARK, plot_bgcolor=DARK, font={"color": "white"},
        xaxis={"title": xtitle, "range": xrange, "gridcolor": "rgba(255,255,255,0.07)", "color": "white"},
        yaxis={"title": "density", "gridcolor": "rgba(255,255,255,0.07)", "color": "white"},
        legend={"orientation": "h", "x": 0, "y": 1.14, "font": {"color": "white", "size": 9},
                "bgcolor": "rgba(0,0,0,0)"},
        margin={"t": 44, "b": 40, "l": 50, "r": 12}, height=300,
    )
    return fig


st.markdown("#### Raw performance — actual VMG")
vmg_range = [min(usa["VMG_actual"].min(), esp["VMG_actual"].min()) - 3,
             max(usa["VMG_actual"].max(), esp["VMG_actual"].max()) + 3]
p1, p2 = st.columns(2)
with p1:
    st.plotly_chart(dist_chart(usa["VMG_actual"], "USA — actual VMG", C_USA, vmg_range,
                               "VMG (km/h)", M["mean_actual_vmg"]["USA"]),
                    use_container_width=True, config={"displayModeBar": False})
with p2:
    st.plotly_chart(dist_chart(esp["VMG_actual"], "ESP — actual VMG", C_ESP, vmg_range,
                               "VMG (km/h)", M["mean_actual_vmg"]["ESP"]),
                    use_container_width=True, config={"displayModeBar": False})
st.markdown("<p class='cap'>ESP's distribution is shifted right (median "
            f"{M['median_actual_vmg']['ESP']:.1f} vs {M['median_actual_vmg']['USA']:.1f} km/h) — "
            "they sailed faster, period.</p>", unsafe_allow_html=True)

st.markdown("<div style='margin-top:10px'></div>", unsafe_allow_html=True)

st.markdown("#### Conditions — the tactical evidence")
q1, q2 = st.columns(2)
tws_range = [min(usa["TWS_SGP_km_h_1"].min(), esp["TWS_SGP_km_h_1"].min()) - 1,
             max(usa["TWS_SGP_km_h_1"].max(), esp["TWS_SGP_km_h_1"].max()) + 1]
with q1:
    st.plotly_chart(overlay_chart(usa["TWS_SGP_km_h_1"], esp["TWS_SGP_km_h_1"],
                                  "True Wind Speed experienced", tws_range, "TWS (km/h)"),
                    use_container_width=True, config={"displayModeBar": False})
with q2:
    st.plotly_chart(overlay_chart(usa["ABS_TWA_deg"], esp["ABS_TWA_deg"],
                                  "Sailing angle |TWA|", [0, 180], "|TWA| (°)"),
                    use_container_width=True, config={"displayModeBar": False})
st.markdown("<div style='margin-top:10px'></div>", unsafe_allow_html=True)

st.markdown("#### Tactical outcome — ESP pulled ahead")
if not sep.empty:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sep["elapsed_s"], y=sep["esp_lead_m"], mode="lines",
                             line={"color": C_ESP, "width": 2.2},
                             fill="tozeroy", fillcolor="rgba(170,21,27,0.18)",
                             name="ESP lead (m)", hovertemplate="%{y:.0f} m ahead<extra>%{x}s</extra>"))
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.25)", line_width=1)
    fig.update_layout(
        title={"text": "ESP lead over USA — distance covered at matched elapsed time",
               "font": {"color": "white", "size": 12}, "x": 0.5},
        paper_bgcolor=DARK, plot_bgcolor=DARK, font={"color": "white"},
        xaxis={"title": "Elapsed (s)", "gridcolor": "rgba(255,255,255,0.07)", "color": "white"},
        yaxis={"title": "ESP ahead (m)", "gridcolor": "rgba(255,255,255,0.07)", "color": "white"},
        margin={"t": 36, "b": 40, "l": 55, "r": 12}, height=300, showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

st.markdown("<div style='margin-top:10px'></div>", unsafe_allow_html=True)

st.markdown("#### The model ceiling — closing the loop")
fig = go.Figure()
fig.add_trace(go.Scatter(x=esp["elapsed_s"], y=esp["VMG_optimal"].rolling(10, min_periods=1).mean(),
                         mode="lines", line={"color": C_ESP, "width": 1.6}, name="ESP ceiling (10s avg)"))
fig.add_trace(go.Scatter(x=usa["elapsed_s"], y=usa["VMG_optimal"].rolling(10, min_periods=1).mean(),
                         mode="lines", line={"color": C_USA, "width": 1.6}, name="USA ceiling (10s avg)"))
fig.add_hline(y=0, line_color="rgba(255,255,255,0.2)", line_width=1)
fig.update_layout(
    title={"text": "Model-optimal VMG ceiling over time", "font": {"color": "white", "size": 12}, "x": 0.5},
    paper_bgcolor=DARK, plot_bgcolor=DARK, font={"color": "white"},
    xaxis={"title": "Elapsed (s)", "gridcolor": "rgba(255,255,255,0.07)", "color": "white"},
    yaxis={"title": "Model-optimal VMG (km/h)", "gridcolor": "rgba(255,255,255,0.07)", "color": "white"},
    legend={"orientation": "h", "x": 0, "y": 1.16, "font": {"color": "white", "size": 9}, "bgcolor": "rgba(0,0,0,0)"},
    margin={"t": 44, "b": 40, "l": 55, "r": 12}, height=300,
)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
