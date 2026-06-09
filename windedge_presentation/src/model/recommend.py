
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd


RECOMMENDABLE: dict = {
    "ANGLE_WING_ROT_deg":   "wing rotation — broad authority over sail power",
    "ANGLE_CA1_deg":        "camber 1 (bottom) — global SHAP rank 4, 1.37 km/h",
    "ANGLE_CA2_deg":        "camber 2 — global SHAP rank 10, 0.85 km/h",
    "ANGLE_CA4_deg":        "camber 4 — global SHAP rank 23, 0.22 km/h",
    "ANGLE_CA5_deg":        "camber 5 — global SHAP rank 26, 0.08 km/h",
    "ANGLE_CA6_deg":        "camber 6 (top) — global SHAP rank 25, 0.15 km/h",
    "ANGLE_WING_TWIST_deg": "wing twist — differential top/bottom angle",
    "PER_JIB_SHEET_pct":    "jib sheet — global SHAP rank 7, 1.12 km/h",
    "PER_JIB_LEAD_pct":     "jib lead — global SHAP rank 11, 0.82 km/h",
    "ANGLE_DB_RAKE_P_deg":  "port daggerboard rake — leeward when HEEL > 0",
    "ANGLE_DB_RAKE_S_deg":  "stbd daggerboard rake — leeward when HEEL < 0",
    "ANGLE_RUD_RAKE_P_deg": "port rudder rake — global SHAP rank 2, 3.15 km/h",
    "ANGLE_RUD_RAKE_S_deg": "stbd rudder rake — global SHAP rank 3, 1.91 km/h",
}

NOT_RECOMMENDED: dict = {
    "ANGLE_CA3_deg":       "zero SHAP (mean|SHAP|=0.00) — model cannot distinguish its effect",
    "ANGLE_DB_CANT_P_deg": "near-fixed in practice; complex coupling with flight mode (spec)",
    "ANGLE_DB_CANT_S_deg": "near-fixed in practice (spec)",
    "LENGTH_DB_H_P_mm":    "foil deploy depth — mode/manoeuvre action, not continuous trim",
    "LENGTH_DB_H_S_mm":    "foil deploy depth — mode/manoeuvre action",
    "ANGLE_RUDDER_deg":    "steering deflection — not a trim setting; excluded from model",
    "LENGTH_RH_P_mm":      "ride height — outcome of foil settings, not a direct control",
    "LENGTH_RH_S_mm":      "ride height — outcome",
    "LENGTH_RH_BOW_mm":    "ride height — outcome",
}

TWA_UPWIND_MIN    = 15
TWA_UPWIND_MAX    = 85
TWA_DOWNWIND_MIN  = 95
TWA_DOWNWIND_MAX  = 175
TWS_BAND_KMH      = 5
N_CANDIDATES      = 600
SEED              = 42
PCT_LO, PCT_HI    = 5, 95
N_TOP             = 5

REALTIME_CAP_WINDOW_S = 4
REALTIME_CAP_PCT      = 90
TWA_REALTIME_CAP_MAX  = 8.0
MANUAL_CAP_OVERRIDES: dict = {}
MIN_IMPROVEMENT_KMH   = 0.25


def compute_realtime_caps(
    df: pd.DataFrame,
    window_s: int = REALTIME_CAP_WINDOW_S,
    pct: float = REALTIME_CAP_PCT,
) -> dict:
    controls = list(RECOMMENDABLE) + ["ABS_TWA_deg"]
    caps: dict = {}

    group_keys = [k for k in ("event", "race", "team") if k in df.columns]

    for feat in controls:
        if feat not in df.columns:
            continue
        diffs = []
        if group_keys:
            for _, grp in df.groupby(group_keys, observed=True):
                s = grp.sort_values("DATETIME")[feat].reset_index(drop=True)
                d = s.diff(window_s).abs().dropna()
                if len(d):
                    diffs.append(d)
        else:
            d = df[feat].diff(window_s).abs().dropna()
            if len(d):
                diffs.append(d)

        if diffs:
            pooled = pd.concat(diffs)
            cap = float(pooled.quantile(pct / 100.0))
            caps[feat] = max(cap, 1e-3)

    if "ABS_TWA_deg" in caps:
        caps["ABS_TWA_deg"] = min(caps["ABS_TWA_deg"], TWA_REALTIME_CAP_MAX)

    caps.update(MANUAL_CAP_OVERRIDES)
    return caps



def precompute_bounds(train_df: pd.DataFrame) -> dict:
    df = train_df.copy()
    df["_band"] = (df["TWS_SGP_km_h_1"] / TWS_BAND_KMH).round() * TWS_BAND_KMH

    lookup: dict = {}
    for (band, leg), grp in df.groupby(["_band", "TRK_LEG_NUM_unk"], observed=True):
        bounds: dict = {}
        for feat in RECOMMENDABLE:
            if feat not in grp.columns:
                continue
            vals = grp[feat].dropna()
            if len(vals) < 20:
                continue
            lo = float(vals.quantile(PCT_LO / 100))
            hi = float(vals.quantile(PCT_HI / 100))
            if hi - lo > 0.05:
                bounds[feat] = (lo, hi)
        lookup[(float(band), float(leg))] = bounds

    return lookup


def _get_bounds(lookup: dict, tws: float, leg: float) -> dict:
    band = round(tws / TWS_BAND_KMH) * TWS_BAND_KMH
    key  = (float(band), float(leg))
    if key in lookup:
        return lookup[key]
    same_leg = [(abs(k[0] - tws), k) for k in lookup if k[1] == leg]
    if same_leg:
        return lookup[min(same_leg)[1]]
    all_keys = [(abs(k[0] - tws) + abs(k[1] - leg) * 10, k) for k in lookup]
    return lookup[min(all_keys)[1]] if all_keys else {}



def compute_physical_limits(df: pd.DataFrame) -> dict:
    limits = {}
    for feat in RECOMMENDABLE:
        if feat in df.columns:
            v = df[feat].dropna()
            if len(v):
                limits[feat] = (float(v.min()), float(v.max()))
    return limits



def recommend_one_second(
    model,
    row: pd.Series,
    knob_bounds: dict,
    caps: dict,
    feature_list: list,
    rng: np.random.Generator,
    n_candidates: int = N_CANDIDATES,
) -> dict:
    feat_idx = {f: i for i, f in enumerate(feature_list)}
    base = np.array(
        [float(row[f]) if f in row.index and pd.notna(row[f]) else 0.0
         for f in feature_list],
        dtype=float,
    )

    candidates = np.tile(base, (n_candidates, 1))

    raw_twa     = float(row.get("TWA_SGP_deg", row.get("ABS_TWA_deg", 90.0)))
    current_abs = abs(raw_twa)
    twa_sign    = -1 if raw_twa < 0 else 1
    twa_cap     = float(caps.get("ABS_TWA_deg", 20.0))

    if current_abs < 90:
        phys_lo, phys_hi = TWA_UPWIND_MIN, TWA_UPWIND_MAX
    else:
        phys_lo, phys_hi = TWA_DOWNWIND_MIN, TWA_DOWNWIND_MAX

    twa_lo = max(phys_lo, current_abs - twa_cap)
    twa_hi = min(phys_hi, current_abs + twa_cap)
    if twa_hi - twa_lo > 1e-6 and "ABS_TWA_deg" in feat_idx:
        candidates[:, feat_idx["ABS_TWA_deg"]] = rng.uniform(twa_lo, twa_hi, n_candidates)

    heel = float(row.get("HEEL_deg", 0.0))
    windward_rake = "ANGLE_DB_RAKE_S_deg" if heel > 0 else "ANGLE_DB_RAKE_P_deg"

    active_bounds: dict = {}
    for feat, (obs_lo, obs_hi) in knob_bounds.items():
        if feat not in feat_idx or feat == windward_rake:
            continue
        cur = float(base[feat_idx[feat]])
        cap = float(caps.get(feat, obs_hi - obs_lo))
        lo  = max(obs_lo, cur - cap)
        hi  = min(obs_hi, cur + cap)
        if hi - lo > 1e-6:
            candidates[:, feat_idx[feat]] = rng.uniform(lo, hi, n_candidates)
            active_bounds[feat] = (lo, hi)

    candidates[0] = base.copy()

    preds     = model.predict(candidates)
    model_cur = float(preds[0])
    best_i    = int(np.argmax(preds))
    model_opt = float(preds[best_i])

    improvement = model_opt - model_cur

    if improvement < MIN_IMPROVEMENT_KMH:
        best_i      = 0
        improvement = 0.0

    best_abs = float(candidates[best_i, feat_idx.get("ABS_TWA_deg", 0)]) \
               if "ABS_TWA_deg" in feat_idx else current_abs

    at_bound = improvement > 0 and (
        abs(best_abs - twa_lo) < 0.4 or abs(best_abs - twa_hi) < 0.4
    )

    deltas: dict = {}
    for feat in active_bounds:
        opt = float(candidates[best_i, feat_idx[feat]])
        cur = float(base[feat_idx[feat]])
        deltas[feat] = (cur, opt, opt - cur)

    top = sorted(deltas.items(), key=lambda x: abs(x[1][2]), reverse=True)[:N_TOP]

    actual_vmg     = float(row.get("VMG_km_h_1", 0.0))
    vmg_optimal    = actual_vmg + improvement
    twa_signed_opt = best_abs * twa_sign
    twd            = float(row.get("TWD_SGP_deg", 0.0))
    heading_opt    = (twd - twa_signed_opt) % 360

    out: dict = {
        "TWA_actual":      raw_twa,
        "ABS_TWA_actual":  current_abs,
        "TWA_optimal":     twa_signed_opt,
        "ABS_TWA_optimal": best_abs,
        "TWA_delta":       twa_signed_opt - raw_twa,
        "HEADING_optimal": heading_opt,
        "VMG_actual":      actual_vmg,
        "VMG_optimal":     vmg_optimal,
        "VMG_deficit":     improvement,
        "model_cur_vmg":   model_cur,
        "model_opt_vmg":   model_opt,
        "at_bound":        at_bound,
    }

    for i, (feat, (cur, opt, delta)) in enumerate(top, 1):
        out[f"knob{i}_name"]    = feat
        out[f"knob{i}_actual"]  = cur
        out[f"knob{i}_optimal"] = opt
        out[f"knob{i}_delta"]   = delta
    for i in range(len(top) + 1, N_TOP + 1):
        out[f"knob{i}_name"]    = None
        out[f"knob{i}_actual"]  = None
        out[f"knob{i}_optimal"] = None
        out[f"knob{i}_delta"]   = None

    return out



def recommend_race(
    model,
    race_df: pd.DataFrame,
    train_df: pd.DataFrame,
    feature_list: list,
    caps: Optional[dict] = None,
    n_candidates: int = N_CANDIDATES,
    seed: int = SEED,
) -> tuple:
    rng           = np.random.default_rng(seed)
    bounds_lookup = precompute_bounds(train_df)
    if caps is None:
        caps = compute_realtime_caps(train_df)

    records: list       = []
    at_bound_count: int = 0

    total = len(race_df)
    for row_i, (_, row) in enumerate(race_df.iterrows()):
        tws       = float(row.get("TWS_SGP_km_h_1", 25.0))
        leg       = float(row.get("TRK_LEG_NUM_unk", 1.0))
        knob_bnds = _get_bounds(bounds_lookup, tws, leg)

        rec = recommend_one_second(model, row, knob_bnds, caps, feature_list, rng, n_candidates)
        if rec["at_bound"]:
            at_bound_count += 1
        records.append(rec)

        if (row_i + 1) % 100 == 0 or (row_i + 1) == total:
            pct = (row_i + 1) / total * 100
            mean_def = sum(r["VMG_deficit"] for r in records) / len(records)
            print(f"    {row_i+1:>4}/{total}  ({pct:4.0f}%)  "
                  f"mean deficit so far: {mean_def:.2f} km/h", flush=True)

    return pd.DataFrame(records), at_bound_count, caps
