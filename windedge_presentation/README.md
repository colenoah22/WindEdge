# WindEdge — Presentation Bundle

A trimmed, self-contained copy of the project with only what we present in the
3-minute pitch: the three dashboards, the figures we kept, the code that produces
them, and the data + model they run on. No unused scripts, no comments, no emojis.

The full project (with everything) is kept separately in `../windedge/`.

## What to open during the pitch
1. **Live coaching dashboard** (the demo): `app/streamlit_app.py`
2. **`reports/figures/ablation_rmse.png`** — the knobs are real within a venue (8/8 races),
   but venue-specific across venues.
3. **`reports/figures/gap_attribution_bar.png`** — recoverable performance vs the gap.
4. Full beat-by-beat script: **`reports/presentation_script.md`**

## Run the dashboards
Use `python3 -m streamlit` (not bare `streamlit`).

```bash
pip install -r requirements.txt

python3 -m streamlit run app/streamlit_app.py                       # live coaching (USA)
python3 -m streamlit run app/triangulation_dashboard.py        --server.port 8502
python3 -m streamlit run app/tactics_vs_execution_dashboard.py --server.port 8503
```

The dashboards read the pre-computed files in `data/processed/` and `models/`, so they
launch immediately — no need to retrain.

## Regenerate the figures (optional)
```bash
python3 -m src.data.features          # build the feature table
python3 scripts/run_day2.py           # model + diagnostic figures + Bermuda race map
python3 scripts/run_ablation.py       # ablation_rmse.png (the knobs story)
python3 -m src.explain.shap_global    # shap_beeswarm.png, shap_importance_bar.png
python3 scripts/run_recommender.py    # gap_*.png + USA scored file
python3 scripts/run_triangulation.py  # ESP scored file + triangulation stats
python3 scripts/run_tactics_stats.py  # tactics stats for dashboard 3
python3 scripts/diagnose_deficit_paradox.py  # diag_paradox_*.png
```

Raw SailGP data is not bundled; the code expects the challenge export at
`../Foil_Forward_ODC/DataChallenge_Export/`.

## Headline numbers
- VMG model, held-out Halifax: **R² = 0.96**, RMSE 8.1 km/h; beats a wind-only polar by 21%.
- Trim knobs help within a venue on **8/8 Bermuda races (+1.0 km/h)**; they do not transfer
  across venues — setup is venue-specific.
- For the last-place boat, up to **1,716 m of a 2,256 m gap** is recoverable through angle
  and trim; the rest is tactics and the start.

Evidence ledger: `reports/RESULTS_SUMMARY.md`. Q&A caveats: `reports/methodology_notes.md`.
