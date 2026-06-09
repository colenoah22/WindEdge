
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import pandas as pd
import streamlit as st

from app.components.map_view       import build_course_map
from app.components.vmg_chart      import build_vmg_chart
from app.components.shap_panel     import build_shap_panel
from app.components.recommendation import build_recommendation_panel

_HERE          = Path(__file__).resolve()
SCORED_PARQUET = _HERE.parents[1] / "data" / "processed" / "scored_Race_1_USA.parquet"
DATA_ROOT      = _HERE.parents[2] / "Foil_Forward_ODC" / "DataChallenge_Export"

st.set_page_config(
    page_title="WindEdge · SailGP Digital Polar",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
  [data-testid="stAppViewContainer"]  { background-color: #0E1117; }
  [data-testid="stHeader"]            { background-color: #0E1117; }
  [data-testid="stSidebar"]           { background-color: #161B22; }
  h1, h2, h3, h4, p, label, span     { color: white !important; }
  .stSlider > div > div               { color: white; }
  .metric-card {
    background: #161B22; border: 1px solid #30363D;
    border-radius: 8px; padding: 10px 14px; text-align: center;
  }
  .metric-value  { font-size: 1.7rem; font-weight: 700; }
  .metric-label  { font-size: 0.72rem; color: #8B949E; margin-top: 2px; }
  .deficit-high  { color: #FF4500; }
  .deficit-low   { color: #4CAF50; }
  .neutral       { color: #00CFFF; }
  .warn-box {
    background: rgba(255,100,0,0.12); border: 1px solid #FF6B35;
    border-radius: 6px; padding: 8px 12px; font-size: 0.8rem; color: #FF9944;
  }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading race data…")
def load_scored():
    df = pd.read_parquet(SCORED_PARQUET)
    df["DATETIME"] = pd.to_datetime(df["DATETIME"], utc=True)
    df["elapsed_s"] = (df["DATETIME"] - df["DATETIME"].iloc[0]).dt.total_seconds().astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_marks():
    try:
        from src.data.load import load_marks as _lm
        marks = _lm(DATA_ROOT)
        return marks[(marks["event"] == "Halifax") & (marks["race"] == "Race_1")]
    except Exception:
        return pd.DataFrame()


df     = load_scored()
marks  = load_marks()
N      = len(df)
total_s = int(df["elapsed_s"].iloc[-1])


if "frame" not in st.session_state:
    st.session_state["frame"]   = 0
if "playing" not in st.session_state:
    st.session_state["playing"] = False


st.markdown(
    "<h2 style='margin-bottom:0'>WindEdge &nbsp;·&nbsp; SailGP Digital Polar</h2>"
    "<p style='color:#8B949E;margin-top:2px;font-size:0.85rem'>"
    "Halifax Race 1 &nbsp;·&nbsp; USA &nbsp;·&nbsp; "
    "Trim recommendations + SHAP explanations, every second</p>",
    unsafe_allow_html=True,
)

st.divider()

ctrl_cols = st.columns([1, 1, 8, 1, 1, 2])

with ctrl_cols[0]:
    if st.button("⏮", help="Reset to start"):
        st.session_state["frame"]   = 0
        st.session_state["playing"] = False

with ctrl_cols[1]:
    if st.button("◀", help="Step back"):
        st.session_state["frame"]   = max(0, st.session_state["frame"] - 1)
        st.session_state["playing"] = False

with ctrl_cols[2]:
    frame = st.slider(
        "Race time", min_value=0, max_value=N - 1,
        value=st.session_state["frame"],
        label_visibility="collapsed",
        key="slider",
    )
    st.session_state["frame"] = frame

with ctrl_cols[3]:
    if st.button("▶", help="Step forward"):
        st.session_state["frame"]   = min(N - 1, st.session_state["frame"] + 1)
        st.session_state["playing"] = False

with ctrl_cols[4]:
    play_label = "⏸" if st.session_state["playing"] else "▶▶"
    if st.button(play_label, help="Play / Pause"):
        st.session_state["playing"] = not st.session_state["playing"]

with ctrl_cols[5]:
    fi = st.session_state["frame"]
    elapsed = int(df["elapsed_s"].iloc[fi])
    st.markdown(
        f"<div style='color:#8B949E;font-size:0.85rem;padding-top:8px;text-align:right'>"
        f"{elapsed//60:02d}:{elapsed%60:02d} / {total_s//60:02d}:{total_s%60:02d}</div>",
        unsafe_allow_html=True,
    )

fi  = st.session_state["frame"]
row = df.iloc[fi]


mc = st.columns(5)
vmg_a   = float(row.get("VMG_actual", 0))
vmg_o   = float(row.get("VMG_optimal", 0))
deficit = float(row.get("VMG_deficit", 0))
twa_a   = float(row.get("TWA_actual", 0))
twa_d   = float(row.get("TWA_delta", 0))
tws     = float(row.get("TWS_SGP_km_h_1", 0))
leg     = int(row.get("TRK_LEG_NUM_unk", 0))
at_b    = bool(row.get("at_bound", False))

deficit_cls = "deficit-high" if deficit > 10 else ("deficit-low" if deficit < 3 else "neutral")

mc[0].markdown(f"""
<div class="metric-card">
  <div class="metric-value" style="color:#2196F3">{vmg_a:.1f}</div>
  <div class="metric-label">Actual VMG (km/h)</div>
</div>""", unsafe_allow_html=True)

mc[1].markdown(f"""
<div class="metric-card">
  <div class="metric-value" style="color:#4CAF50">{vmg_o:.1f}</div>
  <div class="metric-label">Model-Optimal VMG (km/h)</div>
</div>""", unsafe_allow_html=True)

mc[2].markdown(f"""
<div class="metric-card">
  <div class="metric-value {deficit_cls}">{deficit:.1f}</div>
  <div class="metric-label">VMG Deficit (km/h)</div>
</div>""", unsafe_allow_html=True)

twa_color = "#00CFFF"
mc[3].markdown(f"""
<div class="metric-card">
  <div class="metric-value" style="color:{twa_color}">{twa_a:.1f}° → {twa_a+twa_d:.1f}°</div>
  <div class="metric-label">TWA actual → recommended</div>
</div>""", unsafe_allow_html=True)

mc[4].markdown(f"""
<div class="metric-card">
  <div class="metric-value" style="color:#FFD700">{tws:.1f} km/h</div>
  <div class="metric-label">True Wind Speed · Leg {leg}</div>
</div>""", unsafe_allow_html=True)

st.markdown("<div style='margin-top:8px'></div>", unsafe_allow_html=True)

left, right = st.columns([62, 38], gap="medium")

with left:
    fig_map = build_course_map(df, fi, marks if not marks.empty else None)
    st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})

with right:
    fig_vmg = build_vmg_chart(df, fi)
    st.plotly_chart(fig_vmg, use_container_width=True, config={"displayModeBar": False})

    r1, r2 = st.columns(2, gap="small")
    with r1:
        fig_shap = build_shap_panel(row)
        st.plotly_chart(fig_shap, use_container_width=True, config={"displayModeBar": False})
    with r2:
        fig_rec = build_recommendation_panel(row)
        st.plotly_chart(fig_rec, use_container_width=True, config={"displayModeBar": False})

if st.session_state["playing"]:
    if fi < N - 1:
        time.sleep(0.25)
        st.session_state["frame"] = fi + 1
        st.rerun()
    else:
        st.session_state["playing"] = False
