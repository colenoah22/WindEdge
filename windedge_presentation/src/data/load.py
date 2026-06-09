
from pathlib import Path
import pandas as pd


def load_boats(data_root: Path) -> pd.DataFrame:
    frames = []
    schema_report = {}

    for event_dir in sorted(data_root.iterdir()):
        if not event_dir.is_dir():
            continue
        event = event_dir.name
        boats_dir = event_dir / "boats"
        if not boats_dir.exists():
            continue

        event_cols = None
        for race_dir in sorted(boats_dir.iterdir()):
            if not race_dir.is_dir() or race_dir.name.startswith("."):
                continue
            race = race_dir.name

            for csv_path in sorted(race_dir.glob("*.csv")):
                team = csv_path.stem
                df = pd.read_csv(csv_path)
                df["DATETIME"] = pd.to_datetime(df["DATETIME"], utc=True, format="ISO8601")
                df["event"] = event
                df["race"] = race
                df["team"] = team

                if event_cols is None:
                    event_cols = set(df.columns)

                frames.append(df)

        if event_cols is not None:
            schema_report[event] = event_cols

    if not frames:
        raise FileNotFoundError(f"No boat CSVs found under {data_root}")

    combined = pd.concat(frames, ignore_index=True)

    if "TRK_RACE_RANK_unk" not in combined.columns:
        combined["TRK_RACE_RANK_unk"] = float("nan")
    else:
        pass

    all_events = list(schema_report.keys())
    if len(all_events) >= 2:
        base_cols = schema_report[all_events[0]]
        for ev in all_events[1:]:
            only_base = base_cols - schema_report[ev]
            only_ev = schema_report[ev] - base_cols
            if only_base or only_ev:
                print(f"[load] Schema diff {all_events[0]} vs {ev}:")
                if only_base:
                    print(f"  Only in {all_events[0]}: {sorted(only_base)}")
                if only_ev:
                    print(f"  Only in {ev}: {sorted(only_ev)}")

    combined["ABS_TWA_deg"] = combined["TWA_SGP_deg"].abs()

    combined = combined.sort_values(["event", "race", "team", "DATETIME"]).reset_index(drop=True)

    n_race_combos = combined.groupby(["event", "race"]).ngroups
    print(f"[load] Loaded {len(combined):,} rows from {combined['event'].nunique()} events, "
          f"{n_race_combos} races, {combined['team'].nunique()} teams")

    return combined


def load_marks(data_root: Path) -> pd.DataFrame:
    frames = []

    for event_dir in sorted(data_root.iterdir()):
        if not event_dir.is_dir():
            continue
        event = event_dir.name
        marks_dir = event_dir / "marks"
        if not marks_dir.exists():
            continue

        for race_dir in sorted(marks_dir.iterdir()):
            if not race_dir.is_dir() or race_dir.name.startswith("."):
                continue
            race = race_dir.name
            marks_csv = race_dir / "marks.csv"
            if not marks_csv.exists():
                continue

            df = pd.read_csv(marks_csv)
            df["DATETIME"] = pd.to_datetime(df["DATETIME"], utc=True, format="ISO8601")
            df["event"] = event
            df["race"] = race
            frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No marks CSVs found under {data_root}")

    combined = pd.concat(frames, ignore_index=True).sort_values(
        ["event", "race", "DATETIME"]
    ).reset_index(drop=True)

    n_race_combos = combined.groupby(["event", "race"]).ngroups
    print(f"[load] Loaded marks: {len(combined):,} rows, "
          f"{combined['event'].nunique()} events, {n_race_combos} races")

    return combined


if __name__ == "__main__":
    from src.config import DATA_ROOT
    boats = load_boats(DATA_ROOT)
    marks = load_marks(DATA_ROOT)
    print(boats.dtypes)
    print(boats[["event", "race", "team"]].drop_duplicates().to_string())
