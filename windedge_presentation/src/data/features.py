
from pathlib import Path
import pandas as pd

from src.config import (
    TARGET,
    CONDITIONS,
    KNOBS,
    METADATA,
    FEATURES_PARQUET,
    DATA_ROOT,
)
from src.data.load import load_boats
from src.data.clean import clean_boats


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    want = list(dict.fromkeys(METADATA + [TARGET] + CONDITIONS + KNOBS))

    present = [c for c in want if c in df.columns]
    missing = [c for c in want if c not in df.columns]
    if missing:
        print(f"[features] Columns in config but absent in data (skipped): {missing}")

    return df[present].copy()


def save_features(df: pd.DataFrame, path: Path = FEATURES_PARQUET) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    size_mb = path.stat().st_size / 1e6
    print(f"[features] Saved {len(df):,} rows → {path}  ({size_mb:.1f} MB)")
    return path


def load_features(path: Path = FEATURES_PARQUET) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Feature parquet not found at {path}.\n"
            "Run: python -m src.data.features"
        )
    df = pd.read_parquet(path)
    df["DATETIME"] = pd.to_datetime(df["DATETIME"], utc=True)
    return df


if __name__ == "__main__":
    print("=== WindEdge feature pipeline ===")
    print(f"Data root: {DATA_ROOT}")

    raw = load_boats(DATA_ROOT)
    clean = clean_boats(raw, verbose=True)
    features = build_features(clean)
    save_features(features)

    print("\nFeature table shape:", features.shape)
    print("Columns:", features.columns.tolist())
    print("\nSample (5 rows):")
    print(features.head().to_string())
