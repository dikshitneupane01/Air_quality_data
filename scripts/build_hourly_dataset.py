"""
build_hourly_dataset.py

Combine the downloaded OpenAQ daily files into one hourly PM2.5 table
(UTC index, one column per station, missing hours kept as NaN) and write a
validation report.

Run from the project root:
  python scripts/build_hourly_dataset.py

Outputs (data/processed/):
  hourly_pm25_raw.parquet   combined hourly PM2.5, NOT cleaned
  validation_report.csv     per station and year: coverage, gaps, suspicious values
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# location_id -> (column name, expected PM2.5 sensor id)
STATIONS = {
    3459: ("embassy_pm25", 7710),
    3460: ("phora_pm25", 7711),
}


def read_location(folder: Path, loc_id: int, sensor_id: int):
    files = sorted(folder.rglob("*.csv.gz"))
    if not files:
        raise SystemExit(f"No .csv.gz files found under {folder}")
    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip().lower() for c in df.columns]

    # the docs show both 'sensors_id' and 'sensor_id' in different places
    sid_col = "sensors_id" if "sensors_id" in df.columns else "sensor_id"

    df["parameter"] = df["parameter"].astype(str).str.strip().str.lower()
    pm = df[df["parameter"] == "pm25"].copy()

    found_ids = sorted(pm[sid_col].dropna().unique().tolist())
    if found_ids != [sensor_id]:
        print(f"  NOTE: PM2.5 sensor ids found at location {loc_id}: {found_ids} "
              f"(expected [{sensor_id}]). Keeping only {sensor_id}.")
        pm = pm[pm[sid_col] == sensor_id]

    units = pm["units"].dropna().unique().tolist()
    print(f"  {len(files)} files, {len(df):,} rows, {len(pm):,} PM2.5 rows, units={units}")

    pm["ts"] = pd.to_datetime(pm["datetime"], utc=True, errors="coerce")
    bad_ts = pm["ts"].isna().sum()
    if bad_ts:
        print(f"  WARNING: {bad_ts} rows with unparseable datetime dropped")
    pm["value"] = pd.to_numeric(pm["value"], errors="coerce")
    pm = pm.dropna(subset=["ts"])
    return pm[["ts", "value"]]


def to_hourly(pm: pd.DataFrame, name: str) -> pd.Series:
    n_dupes = pm.duplicated("ts").sum()
    if n_dupes:
        print(f"  {n_dupes} duplicate timestamps (averaged)")
    # floor to the hour in case of sub-hourly records, average within the hour
    s = pm.groupby(pm["ts"].dt.floor("h"))["value"].mean()
    s.name = name
    return s


def longest_run(mask: pd.Series) -> int:
    """Longest run of consecutive True values."""
    if not mask.any():
        return 0
    groups = (mask != mask.shift()).cumsum()
    return int(mask.groupby(groups).sum().max())


def longest_identical_run(s: pd.Series) -> int:
    """Longest run of equal consecutive non-missing values (stuck sensor check)."""
    v = s.dropna()
    if v.empty:
        return 0
    # only count truly consecutive hours
    idx = s.index
    valid = s.notna()
    change = (s != s.shift()) | ~valid
    groups = change.cumsum()
    runs = s.groupby(groups).agg(lambda x: x.notna().sum())
    return int(runs.max())


def validate(wide: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in wide.columns:
        s = wide[col]
        first, last = s.first_valid_index(), s.last_valid_index()
        if first is None:
            continue
        s = s.loc[first:last]
        for year, g in s.groupby(s.index.year):
            missing = g.isna()
            vals = g.dropna()
            rows.append({
                "station": col,
                "year_utc": year,
                "expected_hours": len(g),
                "present_hours": int(g.notna().sum()),
                "pct_present": round(100 * g.notna().mean(), 1),
                "longest_gap_hours": longest_run(missing),
                "n_negative": int((vals < 0).sum()),
                "n_zero": int((vals == 0).sum()),
                "n_above_1000": int((vals > 1000).sum()),
                "longest_identical_run_hours": longest_identical_run(g),
                "mean": round(vals.mean(), 1) if len(vals) else np.nan,
                "median": round(vals.median(), 1) if len(vals) else np.nan,
                "max": round(vals.max(), 1) if len(vals) else np.nan,
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/openaq_archive")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()

    series = []
    for loc_id, (col, sensor_id) in STATIONS.items():
        print(f"\nLocation {loc_id} ({col})")
        pm = read_location(Path(args.raw) / f"location_{loc_id}", loc_id, sensor_id)
        series.append(to_hourly(pm, col))

    start = min(s.index.min() for s in series)
    end = max(s.index.max() for s in series)
    full = pd.date_range(start, end, freq="h", tz="UTC")
    wide = pd.concat([s.reindex(full) for s in series], axis=1)
    wide.index.name = "timestamp_utc"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(out / "hourly_pm25_raw.parquet")

    report = validate(wide)
    report.to_csv(out / "validation_report.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== Validation report (hours, UTC years) ===")
    print(report.to_string(index=False))

    both = wide.dropna()
    print(f"\nHours with both stations present: {len(both):,}")
    if len(both) > 100:
        print(f"Correlation between stations: {both.corr().iloc[0, 1]:.3f}")
        diff = (both.iloc[:, 0] - both.iloc[:, 1])
        print(f"Mean difference (embassy - phora): {diff.mean():.2f} ug/m3, "
              f"std {diff.std():.2f}")

    print(f"\nSaved: {out / 'hourly_pm25_raw.parquet'}")
    print(f"Saved: {out / 'validation_report.csv'}")


if __name__ == "__main__":
    main()