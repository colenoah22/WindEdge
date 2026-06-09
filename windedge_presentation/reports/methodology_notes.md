# Methodology & Caveat Notes

These explanatory / caveat text blocks were removed from the live dashboards to give them
a production look. They are preserved here verbatim for the video narration, the README,
and the Q&A. Nothing was deleted from the analysis — only on-screen prose.

---

## Dashboard 1 (streamlit_app.py) — header subtitle (comparison phrasing)

> Halifax Race 1 · USA (10th) vs ESP (1st) · Trim recommendations + SHAP explanations, every second

*(Replaced with a USA-only subtitle; this is now a USA-only coaching dashboard.)*

## Dashboard 1 — at-boundary notice box

> Recommended angle is at search boundary — direction of change is reliable but exact magnitude should be treated as a hint.

## Dashboard 1 — bottom methodology paragraph

> Each control is bounded to a realistic per-second change (data-driven cap); the angle stays an on-tack steering correction. Steady-state approximation — conditions held fixed during search; recommendations are coaching-grade associations, not guaranteed-causal prescriptions. Gold dash-dot line is the winner's actual VMG (illustrative — boats sit at different course positions). Model trained on Bermuda; tested on Halifax (R²=0.96, RMSE=8.1 km/h).

---

## Dashboard 2 (triangulation_dashboard.py) — "How to read this" intro box

> How to read this: ONE model — trained on Bermuda, with both boats' Halifax data fully held out — is applied to each boat's own conditions and setup. The two boats experienced different races, so this is each boat vs its own potential, not a raw boat-to-boat speed comparison. We do not claim USA would have beaten ESP with the model.

## Dashboard 2 — Triangulation card paragraph (the long headline)

> During USA's biggest gaps to optimal, ESP averaged 8.7 km/h off its OWN optimal (vs USA 12.5 km/h at those moments) — close to ESP's own race-long average, NOT decisively nearer optimal. The per-second VMG deficit metric does not, on this race, show the winner hugging its potential more tightly.

## Dashboard 2 — Recoverable performance card sub-text

> of USA's 2256 m finishing gap to ESP (162 s) — up to 76% from better angle & trim. The rest is tactics, manoeuvres & start position.

## Dashboard 2 — "Honest finding (hypothesis NOT supported)" callout box

> Honest finding (hypothesis NOT supported):
> On Halifax Race 1, ESP — the winner — actually sat +1.3 km/h on mean modeled VMG-deficit and was less consistent than USA (std 4.7 vs 3.9 km/h). The result holds on the median too, so it is not just outliers.
> What this means: winning is not the same as maximising instantaneous VMG every second. ESP won through course positioning, clean air, fewer costly manoeuvres and tactical choices that a per-second VMG-optimality model does not capture. WindEdge's value is in flagging recoverable VMG (see the 1,716 m above), not in explaining race outcomes — and we report that distinction rather than massaging the numbers to fit the hypothesis.

## Dashboard 2 — footer line

> Model: XGBoost trained on Bermuda; Halifax held out (R²=0.96, RMSE=8.1 km/h). Each boat scored with the identical bounded recommender. Comparison is each boat vs its OWN model-optimal — not boat-to-boat raw speed.

---

## Dashboard 3 (tactics_vs_execution_dashboard.py) — thesis callout box

> Better tactics → better conditions → higher actual VMG → higher model ceiling. ESP wins by being faster in better wind, not by trimming better per condition. A bigger deficit here means more potential in a better regime — the model doing its job, not the model being wrong.

## Dashboard 3 — wind / TWS "honest note"

> Honest note: the raw mean-TWS edge is marginal (+0.14 km/h). The cleaner 'better wind' signal is the matched-time difference of +1.56 km/h (ESP vs USA at the same elapsed seconds). The dominant driver is ESP's higher actual VMG.

## Dashboard 3 — caption under conditions (TWS / |TWA|) chart

> Better tactics put ESP in marginally faster wind (matched-time +1.6 km/h) and slightly tighter mean angle (88° vs 92°) — the conditions a crew earns through positioning, not trim. Honest read: the wind edge is modest; the bigger story is the higher actual VMG it produced.

## Dashboard 3 — caption under tactical-outcome / separation chart

> Tactics played out: ESP held the front and stretched to 1222 m of separation, finishing 163 s ahead. (Distance covered at matched elapsed time — rank/DTL columns are not populated for Halifax, so we use cumulative course distance.)

## Dashboard 3 — model-ceiling explanation paragraph

> Because the model uses each boat's own conditions, it correctly assigns ESP a higher ceiling (mean 4.4 vs 1.8 km/h) — that's where the bigger absolute deficit comes from. The model is behaving correctly: more potential in higher-potential states.

## Dashboard 3 — blue summary callout

> ESP sailed in ~1.6 km/h more wind at matched times (+0.1 km/h on the race mean), achieved +1.3 km/h higher actual VMG (medians 11.2 vs 1.5), and the model correspondingly assigned a +2.6 km/h higher ceiling. ESP's bigger absolute deficit (+1.3 km/h) reflects this higher ceiling — not worse execution per condition (in matched wind the two are equally close to their ceilings). The winning team earned its win in the conditions it chose to sail in — the layer above what our tool optimizes.

## Dashboard 3 — footer line

> Model: XGBoost trained on Bermuda; Halifax held out. Each boat scored with the identical bounded recommender against its OWN conditions. Bigger deficit ≠ worse execution — it = more headroom in a higher-potential regime.
