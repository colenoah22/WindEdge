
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
STATS_JSON  = PROCESSED / "triangulation_stats.json"

C_ACTUAL  = "#2196F3"
C_OPTIMAL = "#4CAF50"
C_DEFICIT = "#FF6B35"
C_ESP     = "#AA151B"
C_USA     = "#3C3B6E"

st.set_page_config(page_title="WindEdge · Triangulation", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background-color: #0E1117; }
  [data-testid="stHeader"]           { background-color: #0E1117; }
  h1,h2,h3,h4,p,label,span,td,th     { color: white !important; }
  .card {
    background:#161B22; border:1px solid #30363D; border-radius:10px;
    padding:16px 18px; height:100%;
  }
  .card-good   { border-left:4px solid #4CAF50; }
  .card-warn   { border-left:4px solid #FF9800; }
  .card-neutral{ border-left:4px solid #2196F3; }
  .big   { font-size:1.15rem; font-weight:600; line-height:1.45; }
  .huge  { font-size:2.0rem; font-weight:700; }
  .lbl   { font-size:0.72rem; color:#8B949E; text-transform:uppercase; letter-spacing:0.5px; }
  .note  { font-size:0.8rem; color:#8B949E; }
  .methodbox {
    background:rgba(33,150,243,0.08); border:1px solid #2196F3; border-radius:8px;
    padding:10px 14px; font-size:0.82rem; color:#9Fc7e8;
  }
  .honestbox {
    background:rgba(255,152,0,0.10); border:1px solid #FF9800; border-radius:8px;
    padding:10px 14px; font-size:0.84rem; color:#FFCC80;
  }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading scored races…")
def load_all():
    usa = pd.read_parquet(USA_PARQUET)
    esp = pd.read_parquet(ESP_PARQUET)
    for d in (usa, esp):
        d["DATETIME"] = pd.to_datetime(d["DATETIME"], utc=True)
        d["elapsed_s"] = (d["DATETIME"] - d["DATETIME"].iloc[0]).dt.total_seconds().astype(int)
    stats = json.loads(STATS_JSON.read_text()) if STATS_JSON.exists() else {}
    return usa, esp, stats


def deficit_stats(d):
    dd = d["VMG_deficit"].clip(lower=0)
    return {
        "mean": dd.mean(), "std": dd.std(), "max": dd.max(),
        "within2": (dd <= 2).mean() * 100, "within5": (dd <= 5).mean() * 100,
    }


def vmg_chart(d, title, color, ymin, ymax):
    el  = d["elapsed_s"].values
    act = d["VMG_actual"].values
    opt = d["VMG_optimal"].values
    fig = go.Figure()
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.18)", line_width=1)
    fig.add_trace(go.Scatter(x=el, y=opt, mode="lines",
                             line={"color": "rgba(0,0,0,0)"}, showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=el, y=act, mode="none", fill="tonexty",
                             fillcolor="rgba(255,107,53,0.18)", name="Deficit", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=el, y=opt, mode="lines",
                             line={"color": C_OPTIMAL, "width": 1.4, "dash": "dash"},
                             name="Model-optimal", hovertemplate="%{y:.1f}<extra>opt</extra>"))
    fig.add_trace(go.Scatter(x=el, y=act, mode="lines",
                             line={"color": color, "width": 2},
                             name="Actual", hovertemplate="%{y:.1f}<extra>actual</extra>"))
    fig.update_layout(
        title={"text": title, "font": {"color": "white", "size": 13}, "x": 0.5},
        paper_bgcolor="#0E1117", plot_bgcolor="#0E1117", font={"color": "white"},
        xaxis={"title": "Elapsed (s)", "gridcolor": "rgba(255,255,255,0.07)", "color": "white", "zeroline": False},
        yaxis={"title": "VMG (km/h)", "gridcolor": "rgba(255,255,255,0.07)", "color": "white",
               "range": [ymin, ymax], "zeroline": False},
        legend={"orientation": "h", "x": 0, "y": 1.12, "font": {"color": "white", "size": 9},
                "bgcolor": "rgba(0,0,0,0)"},
        margin={"t": 50, "b": 40, "l": 55, "r": 12}, height=340,
    )
    return fig


usa, esp, stats = load_all()
us = deficit_stats(usa)
es = deficit_stats(esp)

st.markdown(
    "<h2 style='margin-bottom:0'>WindEdge · Triangulation & Validation</h2>"
    "<p style='color:#8B949E;margin-top:2px'>Halifax Race 1 · ESP (1st) vs USA (10th) · "
    "each boat scored against its OWN model-optimal</p>",
    unsafe_allow_html=True,
)

st.markdown("<div style='margin-top:10px'></div>", unsafe_allow_html=True)

tri = stats.get("triangulation", {})
rec = stats.get("recoverable", {})
supports = tri.get("supports_hypothesis", False)

c1, c2 = st.columns([1.25, 1])
with c1:
    card_cls = "card card-good" if supports else "card card-warn"
    verdict = ("✓ Winner was demonstrably nearer optimal at USA's worst moments"
               if supports else
               "Honest result: the per-second VMG-deficit metric does NOT validate the hypothesis")
    st.markdown(
        f"<div class='{card_cls}'>"
        f"<div class='lbl'>Triangulation — ESP during USA's biggest gaps</div>"
        f"<div class='note' style='margin-top:8px'>{verdict}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"<div class='card card-neutral'>"
        f"<div class='lbl'>Recoverable performance</div>"
        f"<div class='huge' style='color:#4CAF50'>{rec.get('recoverable_m_capped',0):.0f} m</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

st.markdown("<div style='margin-top:14px'></div>", unsafe_allow_html=True)

ymin = min(usa["VMG_actual"].min(), esp["VMG_actual"].min(),
           usa["VMG_optimal"].min(), esp["VMG_optimal"].min()) - 5
ymax = max(usa["VMG_optimal"].max(), esp["VMG_optimal"].max(),
           usa["VMG_actual"].max(), esp["VMG_actual"].max()) + 5

g1, g2 = st.columns(2)
with g1:
    st.plotly_chart(vmg_chart(esp, "ESP (winner) — Actual vs Model-Optimal", C_ESP, ymin, ymax),
                    use_container_width=True, config={"displayModeBar": False})
with g2:
    st.plotly_chart(vmg_chart(usa, "USA (10th) — Actual vs Model-Optimal", C_USA, ymin, ymax),
                    use_container_width=True, config={"displayModeBar": False})

st.markdown("#### Variance &amp; Deficit Summary")
st.caption("Deficit = model-optimal − actual VMG (0 when the model recommends no change). "
           "Lower mean = closer to potential; lower std = more consistent. "
           "Hypothesis tested: winner (ESP) should be lower on both.")

def better(metric, e, u, lower_is_better=True):
    if abs(e - u) < 1e-9:
        return "ESP", "USA", ""
    esp_better = (e < u) if lower_is_better else (e > u)
    return ("ESP" if esp_better else "USA"), ("winner" if esp_better else "back-of-fleet"), \
           ("#4CAF50" if esp_better else "#FF9800")

table_rows = [
    ("Mean deficit (km/h)", es["mean"], us["mean"], True,  "{:.2f}"),
    ("Std deficit (km/h)",  es["std"],  us["std"],  True,  "{:.2f}"),
    ("Max deficit (km/h)",  es["max"],  us["max"],  True,  "{:.1f}"),
    ("% within 2 km/h of optimal", es["within2"], us["within2"], False, "{:.1f}%"),
    ("% within 5 km/h of optimal", es["within5"], us["within5"], False, "{:.1f}%"),
]

html = ["<table style='width:100%; border-collapse:collapse; font-size:0.9rem'>"]
html.append("<tr style='border-bottom:1px solid #30363D'>"
            "<th style='text-align:left; padding:7px'>Metric</th>"
            "<th style='text-align:right; padding:7px; color:#AA151B'>ESP (winner)</th>"
            "<th style='text-align:right; padding:7px; color:#6C6BA8'>USA (10th)</th>"
            "<th style='text-align:right; padding:7px'>Diff (USA−ESP)</th>"
            "<th style='text-align:center; padding:7px'>Closer to optimal</th></tr>")
for label, e, u, lib, fmt in table_rows:
    win_boat, _, col = better(label, e, u, lib)
    diff = u - e
    badge = f"<span style='color:{col}; font-weight:600'>{win_boat}</span>" if col else win_boat
    html.append(
        f"<tr style='border-bottom:1px solid #1E2330'>"
        f"<td style='padding:7px'>{label}</td>"
        f"<td style='text-align:right; padding:7px'>{fmt.format(e)}</td>"
        f"<td style='text-align:right; padding:7px'>{fmt.format(u)}</td>"
        f"<td style='text-align:right; padding:7px'>{diff:+.2f}</td>"
        f"<td style='text-align:center; padding:7px'>{badge}</td></tr>"
    )
html.append("</table>")
st.markdown("".join(html), unsafe_allow_html=True)

st.markdown("<div style='margin-top:16px'></div>", unsafe_allow_html=True)

hyp = stats.get("hypothesis", {})
if hyp.get("mean_ok") and hyp.get("std_ok"):
    st.markdown(f"<div class='card card-good'><div class='lbl'>Takeaway</div>"
                f"<div class='big'>{stats.get('takeaway','')}</div></div>",
                unsafe_allow_html=True)
