
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1]
DATA_ROOT    = PROJECT_ROOT.parent / "Foil_Forward_ODC" / "DataChallenge_Export"
PROCESSED    = PROJECT_ROOT / "data" / "processed"
FIGURES      = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR   = PROJECT_ROOT / "models"

PROCESSED.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_PARQUET = PROCESSED / "features.parquet"

TARGET = "VMG_km_h_1"

CONDITIONS = [
    "TWS_SGP_km_h_1",
    "TWA_SGP_deg",
    "ABS_TWA_deg",
    "CURRENT_DIRECTION_deg",
    "CURRENT_MAGNITUDE_km_h_1",
    "HEEL_deg",
    "PITCH_deg",
    "LEEWAY_deg",
    "LENGTH_RH_P_mm",
    "LENGTH_RH_S_mm",
    "LENGTH_RH_BOW_mm",
    "TRK_LEG_NUM_unk",
]

KNOBS = [
    "ANGLE_CA1_deg",
    "ANGLE_CA2_deg",
    "ANGLE_CA3_deg",
    "ANGLE_CA4_deg",
    "ANGLE_CA5_deg",
    "ANGLE_CA6_deg",
    "ANGLE_WING_TWIST_deg",
    "ANGLE_WING_ROT_deg",
    "PER_JIB_LEAD_pct",
    "PER_JIB_SHEET_pct",
    "ANGLE_DB_RAKE_P_deg",
    "ANGLE_DB_RAKE_S_deg",
    "ANGLE_DB_CANT_P_deg",
    "ANGLE_DB_CANT_S_deg",
    "LENGTH_DB_H_P_mm",
    "LENGTH_DB_H_S_mm",
    "ANGLE_RUD_RAKE_P_deg",
    "ANGLE_RUD_RAKE_S_deg",
]

METADATA = [
    "DATETIME",
    "event",
    "race",
    "team",
    "LATITUDE_GPS_unk",
    "LONGITUDE_GPS_unk",
    "HEADING_deg",
    "TWD_SGP_deg",
    "TRK_RACE_RANK_unk",
    "TRK_LEG_NUM_unk",
]

EXCLUDE = [
    "BOAT_SPEED_km_h_1",
    "GPS_SOG_km_h_1",
    "GPS_COG_deg",
    "AWA_SGP_deg",
    "AWS_SGP_km_h_1",
    "DISTANCE_RACE_m",
    "DISTANCE_RACE_LEG_m",
    "TIME_RACE_s",
    "TIME_RACE_LEG_s",
    "TRK_PENALTY_COUNT_unk",
    "TRK_PENALTY_DISTANCE_m",
    "PC_DTB_m",
    "PC_DTL_m",
    "PC_DTO_m",
    "PC_TTS_s",
    "PC_BEACON_NUMBER_unk",
    "BROADCAST_MODE_unk",
    "TRK_RACE_NUM_unk",
    "TRK_LEG_NUM_TOT_unk",
    "ANGLE_RUDDER_deg",
    "TRK_BOAT_RACE_STATUS_unk",
    "RATE_PITCH_deg_s_1",
    "RATE_ROLL_deg_s_1",
    "RATE_YAW_deg_s_1",
    "BOAT",
]

MODEL_FEATURES = [c for c in CONDITIONS if c != "TWA_SGP_deg"] + KNOBS
