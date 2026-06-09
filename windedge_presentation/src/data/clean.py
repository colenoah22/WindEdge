
import pandas as pd
import numpy as np


RH_COLS = ["LENGTH_RH_P_mm", "LENGTH_RH_S_mm", "LENGTH_RH_BOW_mm"]


def clean_boats(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    n_start = len(df)
    report = {}

    racing_mask = df["TRK_BOAT_RACE_STATUS_unk"] == 2
    df = df[racing_mask].copy()
    report["non_racing dropped"] = n_start - len(df)

    required = ["VMG_km_h_1", "TWS_SGP_km_h_1", "TWA_SGP_deg"]
    before = len(df)
    df = df.dropna(subset=required)
    report["NaN in target/wind dropped"] = before - len(df)

    before = len(df)
    rh_cols_present = [c for c in RH_COLS if c in df.columns]
    if rh_cols_present:
        severe_rh_fault = (df[rh_cols_present] < -500).any(axis=1)
        df = df[~severe_rh_fault]
    report["ride height fault (<-500 mm) dropped"] = before - len(df)

    before = len(df)
    bad_tws = (df["TWS_SGP_km_h_1"] < 0) | (df["TWS_SGP_km_h_1"] > 120)
    df = df[~bad_tws]
    report["impossible TWS dropped"] = before - len(df)

    before = len(df)
    bad_vmg = df["VMG_km_h_1"].abs() > 150
    df = df[~bad_vmg]
    report["impossible VMG (>150 km/h) dropped"] = before - len(df)

    n_end = len(df)

    if verbose:
        print(f"\n[clean] Input rows:  {n_start:>10,}")
        for rule, count in report.items():
            print(f"  {rule:<45} {count:>8,}")
        print(f"[clean] Output rows: {n_end:>10,}  "
              f"({100*n_end/n_start:.1f}% retained)")

        summary = (
            df.groupby(["event", "race"])
            .agg(rows=("DATETIME", "count"), boats=("team", "nunique"))
            .reset_index()
        )
        print("\n[clean] Rows remaining per event/race:")
        print(summary.to_string(index=False))
        print()

    return df.reset_index(drop=True)


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    nulls = df.isnull().sum()
    pct = (nulls / len(df) * 100).round(2)
    return pd.DataFrame({"null_count": nulls, "null_pct": pct}).sort_values(
        "null_pct", ascending=False
    )


if __name__ == "__main__":
    from src.config import DATA_ROOT
    from src.data.load import load_boats
    raw = load_boats(DATA_ROOT)
    clean = clean_boats(raw)
    print(missingness_report(clean).head(20))
