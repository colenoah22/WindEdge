# WindEdge — Results Summary & Evidence Ledger

*SailGP Foil Forward Ocean of Data Challenge — Stream #1: Above the Water*

**WindEdge** is a "digital polar": an XGBoost model that predicts a boat's VMG from wind
conditions and boat setup, with SHAP explanations, a bounded per-second trim recommender,
and three Streamlit dashboards plus a broadcast-style replay video. This document is the
honest evidence ledger — every headline claim, the method that tests it, the result, and the
limitation.

---

## Evidence ledger

| # | Claim | Method | Result | Status |
|---|---|---|---|---|
| 1 | A digital polar predicts VMG and generalises to an unseen venue | Train Bermuda → test **held-out Halifax**; vs mean & polar baselines | R²=**0.96**, RMSE=**8.08 km/h**; beats mean 80%, polar 21% | **Proven** |
| 2 | Trim knobs carry **real** VMG signal beyond wind | **Within-venue** leave-one-race-out ablation (Bermuda, 8 races): conditions-only vs +knobs | Knobs improve RMSE **+1.0 km/h on 8/8 races** | **Proven** |
| 3 | …but that knob signal is **venue-specific** | **Cross-venue** ablation (Bermuda→Halifax) | Knobs **don't transfer** (−0.83 km/h); conditions-only is best | **Proven (honest bound)** |
| 4 | Model finds **recoverable** VMG via realistic trim changes | Bounded recommender (data-driven realtime caps), consistency invariant | deficit ⟺ recommendation, **0 mismatches**; 0 out-of-range | **Mechanism sound** |
| 5 | Winners sail faster | Pure-data winner-vs-last across **13 races**, both venues | Higher **median** VMG in **12/13 (92%)** | **Generalises** |
| 6 | Winners sail in better wind | Same 13-race comparison | More TWS in **10/13 (77%)**, +1.06 km/h mean | **Modest tendency** |
| 7 | Winner hugs its own model-optimal more tightly than the loser | Triangulation, Halifax R1 | ESP deficit 9.0 > USA 7.7 — **opposite** | **Falsified (reported)** |
| 8 | The #7 "paradox" = winner sailed a higher-potential regime | 7-step diagnostic, Halifax R1 | ESP faster + higher ceiling; matched conditions a TIE | **Supported** |

---

## The headline story (what to present)

**1. The model is real and generalises.** Cross-venue R²=0.96, beating a wind-only polar by
21%. The conditions physics (wind, heel, pitch, leeway, ride height, leg) transfer cleanly
from Bermuda to Halifax.

**2. Trim matters — and we proved it the hard way.** A clean leave-one-race-out ablation
shows the trim knobs improve VMG prediction on **every one of 8 Bermuda races** (+1.0 km/h).
This is the gold-standard test (conditions held identical, knobs the only change), not just
SHAP attribution.

**3. The honest twist that makes us credible: trim is venue-specific.** The same knobs that
help within Bermuda **do not transfer** to Halifax — a conditions-only model is actually more
accurate cross-venue. Wind and physics are universal; the optimal knob↔VMG mapping is tuned to
local sea state and wind character. **This is exactly why SailGP teams re-tune their setup at
every event** — our data independently rediscovers a known truth of the sport, and it tells us
the production recommender must be **venue-calibrated**.

**4. We let our own hypotheses fail.** We expected the winner to sail closer to its model-optimal
than the back-of-fleet boat. It didn't (ESP's deficit was *larger*). Rather than bury it, we
diagnosed it: the winner sailed a higher-potential regime, so the model correctly assigns it a
higher ceiling — bigger deficit ≠ worse execution. Across 13 races, winners do post higher median
VMG (12/13); the "better wind" tactical edge is real but modest (10/13, +1.1 km/h).

---

## What we can and cannot claim (honesty boundaries)

**Can claim**
- The conditions-based digital polar generalises cross-venue (R²=0.96).
- Trim knobs carry real, measurable VMG signal *within a venue* (8/8 ablation).
- The recommender is internally consistent, bounded to realistic per-second changes, and
  flags recoverable VMG as a coaching-grade estimate.
- Winning correlates with higher median VMG fleet-wide (12/13 races).

**Cannot / should not claim**
- That the cross-venue recommender's exact knob deltas are trustworthy — the ablation shows
  knob mappings are venue-specific. (Production fix: train per venue.)
- That following a recommendation *would* yield the predicted VMG — never validated on-water;
  it's a steady-state, coaching-grade association, not a causal guarantee.
- That the tool explains *winning* — VMG-optimality ≠ race outcome (claim #7 falsified). Winning
  lives in the tactical layer above trim.

---

## Limitations (stated plainly)
1. **Cross-venue recommender.** The deployed Bermuda→Halifax config is an honest stress test that
   *revealed* venue-specificity; a shipped tool would calibrate knobs per venue or add sea-state
   features.
2. **Steady-state search.** Conditions/boat-state held fixed during optimization; a real trim
   change shifts heel/pitch/ride height.
3. **No on-water validation.** "Recoverable" is a model upper bound, externally checked only via
   triangulation (faster boats existed where the model flagged headroom).
4. **Boat-level narratives** (triangulation, paradox, tactics) showcase Halifax R1; the cross-race
   script generalises the *winner-speed* part to 13 races but the per-second recommender comparison
   remains single-race.

---

## Reproduce
```bash
python3 -m src.data.features            # build processed parquet
python3 scripts/run_day2.py             # train + evaluate model
python3 -m src.explain.shap_global      # global SHAP
python3 scripts/run_ablation.py         # ← knobs ablation (within + cross venue)
python3 scripts/run_cross_race_validation.py   # ← 13-race winner check
python3 scripts/run_recommender.py      # score USA + gap attribution
python3 scripts/run_triangulation.py    # ESP scoring + triangulation
python3 scripts/diagnose_deficit_paradox.py    # paradox diagnostic
python3 scripts/run_tactics_stats.py    # tactics-vs-execution stats
# dashboards:
python3 -m streamlit run app/streamlit_app.py
python3 -m streamlit run app/triangulation_dashboard.py        --server.port 8502
python3 -m streamlit run app/tactics_vs_execution_dashboard.py --server.port 8503
# video:
python3 -m src.viz.render_video --full
```

## Key figures
- `reports/figures/ablation_rmse.png` — within-venue (knobs help) vs cross-venue (don't transfer)
- `reports/figures/cross_race_winner_vs_last.png` — winner speed & wind edge across 13 races
- `reports/figures/shap_beeswarm.png` — global feature attribution
- `reports/figures/diag_paradox_ceiling_time.png` — ceiling over time, winner vs loser
