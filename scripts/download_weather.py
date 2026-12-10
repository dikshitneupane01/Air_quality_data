"""
download_weather.py

Download hourly historical weather for Kathmandu from the Open-Meteo
Historical Weather API (ERA5 reanalysis) and save it as one parquet file.

No API key needed. Run from the project root:
  python scripts/download_weather.py
  python scripts/download_weather.py --model era5_land     # finer grid, fewer variables

Output:
  data/raw/weather/era5_kathmandu_hourly.parquet   (UTC timestamps)

Data: Open-Meteo (open-meteo.com), based on ERA5 / Copernicus / ECMWF data.
Attribution: Open-Meteo.com, CC BY 4.0. Free tier is for non-commercial use.

Requires: pip install requests pandas pyarrow
"""
import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
LAT, LON = 27.7172, 85.3240   # Kathmandu

VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "shortwave_radiation",
    "boundary_layer_height",   # key for winter inversions; dropped automatically if unavailable
]


def fetch_year(start, end, variables, model):
    params = {
        "latitude": LAT, "longitude": LON,
        "start_date": start, "end_date": end,
        "hourly": ",".join(variables),
        "timezone": "UTC",
        "models": model,
    }
    for attempt in range(6):
        r = requests.get(URL, params=params, timeout=90)
        if r.status_code == 429:
            wait = 30 * (attempt + 1)
            print(f"  rate limited, waiting {wait}s")
            time.sleep(wait)
            continue
        return r
    raise RuntimeError("Too many rate-limit retries; try again later.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="era5", choices=["era5", "era5_land"])
    ap.add_argument("--start-year", type=int, default=2017)
    ap.add_argument("--out", default="data/raw/weather")
    args = ap.parse_args()

    # archive data lags real time by a few days
    last_day = date.today() - timedelta(days=7)
    variables = list(VARS)
    frames = []

    for year in range(args.start_year, last_day.year + 1):
        start = f"{year}-01-01"
        end = min(date(year, 12, 31), last_day).isoformat()
        print(f"{year}: {start} -> {end}")

        r = fetch_year(start, end, variables, args.model)
        # if a variable is not available, drop the ones the API rejects and retry
        while r.status_code == 400:
            reason = r.json().get("reason", r.text)
            bad = [v for v in variables if v in reason]
            print(f"  API rejected request: {reason}")
            if not bad:
                raise SystemExit("Could not work out which variable failed; see message above.")
            print(f"  dropping {bad} and retrying")
            variables = [v for v in variables if v not in bad]
            r = fetch_year(start, end, variables, args.model)
        r.raise_for_status()

        df = pd.DataFrame(r.json()["hourly"])
        df["time"] = pd.to_datetime(df["time"], utc=True)
        frames.append(df)
        time.sleep(2)

    out = pd.concat(frames, ignore_index=True)
    out = out.rename(columns={"time": "timestamp_utc"}).set_index("timestamp_utc")

    # earlier years may have been fetched with more variables than later ones
    # only if something was dropped mid-run; make that visible
    all_nan = [c for c in out.columns if out[c].isna().all()]
    if all_nan:
        print(f"WARNING: columns entirely empty: {all_nan}")

    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{args.model}_kathmandu_hourly.parquet" if args.model != "era5" \
        else "era5_kathmandu_hourly.parquet"
    out.to_parquet(folder / name)

    print(f"\nSaved {len(out):,} hourly rows to {folder / name}")
    print(f"Range: {out.index.min()} -> {out.index.max()}")
    print(f"Variables: {list(out.columns)}")
    print("\nMissing values per column:")
    print(out.isna().sum().to_string())
    print("\nQuick look:")
    print(out.describe().round(1).T[["mean", "min", "max"]].to_string())


if __name__ == "__main__":
    main()