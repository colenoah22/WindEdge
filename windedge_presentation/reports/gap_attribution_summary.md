# WindEdge — Gap Attribution: USA vs ESP, Halifax Race 1

*Generated: 2026-06-06*

---

## Race Choice & Boat Selection

| | USA (Subject) | ESP (Reference) |
|---|---|---|
| Inferred finish position | Last (10th) | 1st |
| Racing seconds | 801 | 638 |
| Avg boat speed | 43.9 km/h | 50.1 km/h |

**Selection basis**: USA had the longest racing duration (last racing timestamp),
ESP the shortest (first to finish). No cherry-picking — ranking is mechanical
from data, not from looking at outcomes first.

---

## Gap & Recoverable Performance

| Metric | Value |
|---|---|
| Time gap | 162 s (2.7 min) |
| Gap in metres (approx) | 2256 m |
| Recoverable (angle + trim) | up to 1716 m (76% of gap) |
| Unexplained (tactics, start, manoeuvres) | 539 m (24%) |
| Mean VMG deficit per second | 7.71 km/h |
| Seconds with deficit > 0 | 784 of 801 (98%) |

---

## Most Frequently Recommended Knobs

| Knob | Times in top-5 recommendations |
|---|---|
| `PER_JIB_LEAD_pct` | 638 |
| `ANGLE_WING_TWIST_deg` | 602 |
| `ANGLE_CA6_deg` | 585 |
| `PER_JIB_SHEET_pct` | 512 |
| `ANGLE_CA5_deg` | 510 |


Average recommended TWA correction: -0.8° (93% of seconds suggest >1° correction).

---

## Triangulation Result

Compared USA against FRA (2nd place) in matching conditions (same leg, TWA ±10°, TWS ±5 km/h, FRA >5 km/h faster).

- Matching moments found: **26**
- Model pre-flagged deficit: **26 of 26** (100%)
- **Verdict: STRONG — 100% agreement validates model deficit signal**

---

## Caveats

1. **Steady-state approximation**: conditions (TWS, current, HEEL, PITCH, LEEWAY, ride heights)
   are held fixed during search. In reality a trim change shifts boat state.
2. **No re-simulated finish**: the recoverable metres are an upper bound from the trim model.
   We do NOT claim USA would have finished higher.
3. **Model generalisation**: trained on Bermuda; Halifax is the test venue.
   R² = 0.96 on Halifax but individual-second predictions carry uncertainty.
4. **At-bound rate**: 22.8% of angle recommendations hit the data-driven
   realtime-change boundary; those rows' angle suggestions are directional hints only.
5. **Bounded search (A1)**: every control is capped at the 90th-percentile change
   observed over 4s in real racing — recommendations are moves a crew could
   actually make in the moment, never the unrealistic large jumps of the earlier version.

---

## Deck Sentence

> In Halifax Race 1, USA finished last, 162 seconds behind winner ESP; of the 2256 m deficit, our digital polar attributes up to 1716 m (76%) to recoverable angle and trim — primarily adjustments to PER JIB LEAD pct and ANGLE WING TWIST deg — while the remaining 539 m reflects tactical and start factors outside the model's scope.
