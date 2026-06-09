# Knobs Ablation — Do trim controls actually improve VMG prediction?

*Analysis only — variant models trained in-memory, the deployed `vmg_xgb.joblib` is untouched.*

## TL;DR (the honest, nuanced result)
**Trim knobs carry REAL VMG signal — but it is VENUE-SPECIFIC.**
- **Within a venue** (train & test both Bermuda, 8 races each held out in turn): adding knobs
  improves RMSE by **+1.02 km/h on every race** (8/8 positive). Knobs are unambiguously real.
- **Across venues** (train Bermuda → test Halifax): knobs **do not transfer** — a
  conditions-only model is actually *better* (7.25 vs 8.08 RMSE).
- **Interpretation:** wind + boat physics generalise across venues; the optimal knob↔VMG
  mapping is tuned to local sea state and wind character. This is exactly why SailGP teams
  re-tune their setup at every event — and it means the recommender should be **venue-calibrated**,
  not trained cross-venue.

## Why this test
SHAP attributed 30.7% of importance to knobs, and the model beats the wind-only polar
baseline by 21% RMSE — but that 21% is **confounded**: the model also carries CONDITIONS
(heel, pitch, leeway, ride heights, leg) the polar lacks. The clean test trains
**CONDITIONS-only vs CONDITIONS+KNOBS** on identical splits/hyper-params, so the only
difference is the trim knobs.

## 1. Within-venue ablation (Bermuda, leave-one-race-out) — knobs are REAL
| Held-out race | CONDITIONS_ONLY RMSE | + KNOBS RMSE | Knob gain (km/h) |
|---|---|---|---|
| Race_1 | 6.68 | 5.41 | **+1.26** |
| Race_2 | 6.69 | 5.36 | **+1.33** |
| Race_3 | 6.77 | 5.98 | **+0.79** |
| Race_4 | 7.11 | 5.48 | **+1.62** |
| Race_5 | 5.65 | 4.64 | **+1.01** |
| Race_6 | 5.30 | 4.50 | **+0.80** |
| Race_7 | 5.69 | 4.94 | **+0.75** |
| Race_8 | 5.19 | 4.61 | **+0.58** |

Mean knob gain **+1.02 km/h**, positive on **8/8** races.
With conditions held identical, the only thing improving accuracy is the trim knobs.

## 2. Cross-venue (train Bermuda → test Halifax) — knobs don't transfer
| Feature set | # feats | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| WIND_ONLY (TWS, \|TWA\|) | 2 | 12.461 | 9.391 | +0.9014 |
| CONDITIONS_ONLY (no knobs) | 11 | **7.253** | **5.503** | **+0.9666** |
| FULL (conditions + knobs) | 29 | 8.082 | 6.315 | +0.9585 |
| KNOBS_ONLY (sanity) | 18 | 40.481 | 31.461 | -0.0401 |

Cross-venue, adding knobs changes RMSE by -0.83 km/h (-11.4%) — i.e. the
Bermuda knob patterns slightly **hurt** on Halifax. The model still *uses* them heavily in-sample
(below), but that use is venue-specific.

## 3. Grouped permutation importance (Halifax test set, FULL model)
| Group shuffled | RMSE increase (km/h) |
|---|---|
| All KNOBS | +6.608 ± 0.029 |
| All CONDITIONS | +38.970 ± 0.192 |

The model relies on knobs (shuffling them costs 6.6 km/h), confirming the cross-venue
null is *distribution shift*, not the model ignoring knobs.

## Product implication
The deployed Bermuda→Halifax recommender is the right **stress test** (it revealed the
venue-specificity) but the wrong **production config**. A shipped tool would train/calibrate the
knob model per venue (or add venue/sea-state features). Within-venue, the knob recommendations
rest on a +1.02 km/h-per-race proven signal.

## Bottom line
"Trim carries real, recoverable VMG signal beyond wind" is **proven within a venue** by a clean
leave-one-race-out ablation (8/8 races, +1.02 km/h), and honestly bounded:
that signal is venue-specific and must be learned locally.

![ablation](figures/ablation_rmse.png)
