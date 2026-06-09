
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib

from src.config import MODEL_FEATURES, TARGET, MODELS_DIR

VAL_RACES = ["Race_7"]

LEAKAGE = {
    "VMG_km_h_1":       "target",
    "BOAT_SPEED_km_h_1": "speed_leakage",
    "GPS_SOG_km_h_1":   "speed_leakage",
    "GPS_COG_deg":      "speed_leakage",
    "AWA_SGP_deg":      "apparent_wind_leakage",
    "AWS_SGP_km_h_1":   "apparent_wind_leakage",
    "LATITUDE_GPS_unk":  "metadata",
    "LONGITUDE_GPS_unk": "metadata",
    "HEADING_deg":       "metadata",
    "TWD_SGP_deg":       "metadata",
    "TWA_SGP_deg":       "raw_signed_twa_replaced_by_ABS_TWA_deg",
    "DISTANCE_RACE_m":      "race_progress",
    "DISTANCE_RACE_LEG_m":  "race_progress",
    "TIME_RACE_s":          "race_progress",
    "TIME_RACE_LEG_s":      "race_progress",
    "TRK_RACE_RANK_unk":       "race_outcome",
    "TRK_PENALTY_COUNT_unk":   "race_outcome",
    "TRK_PENALTY_DISTANCE_m":  "race_outcome",
    "PC_DTB_m":  "race_outcome",
    "PC_DTL_m":  "race_outcome",
    "PC_DTO_m":  "race_outcome",
    "PC_TTS_s":  "race_outcome",
    "PC_BEACON_NUMBER_unk": "identifier",
    "BROADCAST_MODE_unk":   "identifier",
    "TRK_RACE_NUM_unk":     "identifier",
    "TRK_LEG_NUM_TOT_unk":  "identifier",
    "ANGLE_RUDDER_deg":     "steering_not_trim",
    "RATE_PITCH_deg_s_1":   "dynamic_rate_excluded",
    "RATE_ROLL_deg_s_1":    "dynamic_rate_excluded",
    "RATE_YAW_deg_s_1":     "dynamic_rate_excluded",
    "BOAT":  "redundant_identifier",
    "event": "split_key",
    "race":  "split_key",
    "team":  "split_key",
}


def check_leakage(features: list) -> None:
    violations = [(f, LEAKAGE[f]) for f in features if f in LEAKAGE]
    if violations:
        lines = "\n".join(f"  ✗  {col:<35} reason: {reason}" for col, reason in violations)
        raise AssertionError(
            f"LEAKAGE DETECTED — {len(violations)} column(s) must not be features:\n{lines}"
        )


def split_data(df: pd.DataFrame) -> tuple:
    bermuda = df[df["event"] == "Bermuda"].copy()
    halifax = df[df["event"] == "Halifax"].copy()

    val_df   = bermuda[bermuda["race"].isin(VAL_RACES)]
    train_df = bermuda[~bermuda["race"].isin(VAL_RACES)]
    test_df  = halifax

    return train_df, val_df, test_df


def tune_and_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple:
    from sklearn.metrics import mean_squared_error

    grid = [
        {"max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3},
        {"max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3},
        {"max_depth": 6, "learning_rate": 0.10, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3},
        {"max_depth": 4, "learning_rate": 0.10, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3},
    ]

    best_rmse, best_model, best_params = float("inf"), None, None

    for p in grid:
        model = xgb.XGBRegressor(
            n_estimators=2000,
            early_stopping_rounds=50,
            importance_type="gain",
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1,
            **p,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        preds = model.predict(X_val)
        rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
        n_trees = model.best_iteration + 1
        print(f"    depth={p['max_depth']}  lr={p['learning_rate']}  "
              f"trees={n_trees:>4}  val RMSE={rmse:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_params = {**p, "n_estimators": n_trees}

    return best_model, best_params, best_rmse
