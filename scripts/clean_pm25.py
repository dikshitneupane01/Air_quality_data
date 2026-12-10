"""
clean_pm25.py

Clean the raw hourly PM2.5 table. The raw file is never modified.

Rules, applied in this order (adjust the constants below if needed):
  1. values <= MISSING_CODE_MAX (e.g. -999)       -> NaN   (missing-data code)
  2. values in (MISSING_CODE_MAX, SMALL_NEG_MIN)   -> NaN   (large negatives = fault)
  3. values in [SMALL_NEG_MIN, 0)                  -> 0.0   (small instrument noise)
  4. values >= UPPER_CAP                           -> NaN   (985 looks like a cap/error)
  5. runs of >= STUCK_HOURS identical values       -> NaN   (stuck sensor)

Run from the project root:
  python scripts/clean_pm25.py

Outputs (data/processed/):
  hourly_pm25_clean.parquet   cleaned hourly PM2.5 (NaN = missing, never 0-filled)
  qc_summary.csv              per station and year: what was removed and real coverage
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MISSING_CODE_MAX = -900.0
SMALL_NEG_MIN = -10.0
UPPER_CAP = 900.0
STUCK_HOURS = 12


def mask_stuck_runs(s: pd.Series, min_len: int) -> pd.Series:
    """Return boolean mask of values that belong to a run of >= min_len identical
    consecutive (hourly) values. Missing values break a run."""
    valid = s.notna()
    change = (s != s.shift()) | ~valid
    groups = change.cumsum()
    run_len = valid.groupby(groups).transform("sum")
    return valid & (run_len >= min_len)


def clean_series(raw: pd.Series):
    s = raw.copy()
    stats = {"raw_present": int(s.notna().sum())}

    m1 = s <= MISSING_CODE_MAX
    stats["missing_code"] = int(m1.sum())
    s[m1] = np.nan

    m2 = s < SMALL_NEG_MIN
    stats["large_negative"] = int(m2.sum())
    s[m2] = np.nan

    m3 = s < 0
    stats["small_neg_set_to_0"] = int(m3.sum())
    s[m3] = 0.0

    m4 = s >= UPPER_CAP
    stats["above_cap"] = int(m4.sum())
    s[m4] = np.nan

    m5 = mask_stuck_runs(s, STUCK_HOURS)
    stats["stuck_run"] = int(m5.sum())
    s[m5] = np.nan
    return s, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/processed/hourly_pm25_raw.parquet")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()

    raw = pd.read_parquet(args.inp)
    clean = pd.DataFrame(index=raw.index)
    rows = []

    for col in raw.columns:
        s_clean, _ = clean_series(raw[col])
        clean[col] = s_clean
        first, last = raw[col].first_valid_index(), raw[col].last_valid_index()
        # per-year breakdown inside the station's own span
        for year, g in raw[col].loc[first:last].groupby(raw[col].loc[first:last].index.year):
            gc, st = clean_series(g)
            st.update({
                "station": col,
                "year_utc": year,
                "expected_hours": len(g),
                "usable_hours": int(gc.notna().sum()),
                "pct_usable": round(100 * gc.notna().mean(), 1),
                "clean_mean": round(gc.mean(), 1) if gc.notna().any() else np.nan,
                "clean_median": round(gc.median(), 1) if gc.notna().any() else np.nan,
                "clean_max": round(gc.max(), 1) if gc.notna().any() else np.nan,
            })
            rows.append(st)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(out / "hourly_pm25_clean.parquet")

    cols = ["station", "year_utc", "expected_hours", "raw_present", "missing_code",
            "large_negative", "small_neg_set_to_0", "above_cap", "stuck_run",
            "usable_hours", "pct_usable", "clean_mean", "clean_median", "clean_max"]
    qc = pd.DataFrame(rows)[cols]
    qc.to_csv(out / "qc_summary.csv", index=False)

    pd.set_option("display.width", 250)
    print(qc.to_string(index=False))

    both = clean.dropna()
    print(f"\nHours with BOTH stations usable: {len(both):,}")
    if len(both) > 100:
        print(f"Correlation between stations: {both.corr().iloc[0, 1]:.3f}")
    print(f"\nSaved: {out / 'hourly_pm25_clean.parquet'}")
    print(f"Saved: {out / 'qc_summary.csv'}")


if __name__ == "__main__":
    main()