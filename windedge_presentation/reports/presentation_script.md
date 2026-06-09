# WindEdge — 3-Minute Presentation Script

Two presenters (A and B). Total ~3:00. ~390 spoken words + one live demo.

## Setup before you start (do this in the 60s before you're up)
- Dashboards running:
  - `python3 -m streamlit run app/streamlit_app.py` → localhost:8501 (the demo)
- Have these tabs/files open and ready to switch to:
  1. **localhost:8501** — paused near a high-deficit moment (scrub to ~second 250).
  2. `reports/figures/ablation_rmse.png` (the two-panel knobs figure).
  3. `reports/figures/gap_attribution_bar.png` OR localhost:8502 (recoverable card).
- **Fallback if the live demo lags:** have `reports/windedge_hero_clip.mp4` open to play instead.

---

## BEAT 1 — Hook  [0:00–0:20]  · Presenter A
**SHOW:** localhost:8501, paused on a frame with a big orange deficit area on the VMG chart.
**SAY:**
> "In SailGP the gap from first to last can be over 150 seconds. The hard question is *why* — was the crew actually slow, or was it tactics, the start, dirty air? We built **WindEdge** to answer that second by second. It's a digital polar — a model that predicts a boat's VMG from the wind and from how the boat is set up."

## BEAT 2 — Credibility  [0:20–0:45]  · Presenter A
**SHOW:** stay on the dashboard (or flash the README key-numbers table for 3s).
**SAY:**
> "We trained it on the Bermuda event and tested it on Halifax — a venue it never saw. It predicts VMG with an R-squared of **0.96**, and it beats a classic wind-only polar by **21 percent**. So it's not just relearning the textbook curve — how you set the boat up genuinely carries signal."

## BEAT 3 — LIVE DEMO  [0:45–1:45]  · Presenter B  (the centrepiece — 60s)
**SHOW:** localhost:8501. Drag the time slider slowly. Point with the cursor as you talk.
**SAY:**
> "This is the live coaching view for the **last-place** boat in a Halifax race. [scrub] Top left is the boat on the course. This chart is its **actual VMG in blue** versus what our model says was **achievable in green** — the orange gap is performance left on the table. [point at SHAP panel] Down here, every second, the model explains *why* the VMG is what it is — that's SHAP — and [point at knob panel] tells the crew exactly what to change: ease the jib, a couple of degrees more rudder rake. [scrub into a high-deficit stretch] Watch the gap open through this section — and the recommendation updates live as the wind shifts."

## BEAT 4 — The honest finding  [1:45–2:25]  · Presenter A  (your differentiator — 40s)
**SHOW:** `reports/figures/ablation_rmse.png` (full screen).
**SAY:**
> "Here's the part we're most proud of. We tested: does the boat's setup *really* matter, or is it all wind? [point left panel] Within a single venue, adding the trim controls improves the model on **all eight races**. [point right panel] But across venues — Bermuda to Halifax — that signal **doesn't transfer**. The physics travel; the optimal setup doesn't. That's exactly why SailGP teams re-tune at every event — our data found it independently. And when our hypothesis that *winners sail closest to optimal* turned out **false**, we reported it and diagnosed why, instead of hiding it."

## BEAT 5 — Impact  [2:25–2:55]  · Presenter B  (30s)
**SHOW:** `reports/figures/gap_attribution_bar.png` (or localhost:8502 recoverable card).
**SAY:**
> "Put it together: for that last-place boat, of its **2,250-metre** gap to the winner, the model identifies up to **1,700 metres** as recoverable through better angle and trim. The rest is tactics and the start. That turns 'we were slow' into a number a coach can act on — and the same engine runs as a live broadcast overlay."

## BEAT 6 — Close  [2:55–3:00]  · Presenter A
**SHOW:** team name / project title.
**SAY:**
> "WindEdge — honest, per-second performance you can actually coach. Thank you."

---

## If a judge asks "isn't 0.96 / the AUC too good — leakage?"
> "No — we excluded boat speed and apparent wind, and a wind-only model already hits R-squared 0.90, because VMG is structurally driven by point of sail — that's what a polar is. The model's lift over that comes from boat state and setup. We verified it cross-venue on a held-out event, so there's no train/test overlap."

## Timing notes
- Beats 1+2 must be under 45s total — resist over-explaining the model; the demo sells it.
- The demo (Beat 3) is the moment — practise the scrub so the orange gap visibly grows.
- If you're running long, cut Beat 2 to one sentence ("R-squared 0.96 cross-venue, beats a wind-only polar by 21%").
