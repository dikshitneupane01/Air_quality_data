"""
build_ml_table.py

Merge cleaned Embassy PM2.5 with ERA5 weather and build a supervised ML table:
  - target  y      = Embassy PM2.5 at time t + HORIZON hours
  - features       = information available at time t (PM2.5 lags/rolling stats,
                     weather now and recent weather history, calendar features
                     of the target time)
  - baselines      = persistence and "same hour yesterday", for honest comparison
  - split column   = time-based split on the TARGET timestamp

Run from the project root:
  python scripts/build_ml_table.py                 # 24-hour-ahead forecast
  python scripts/build_ml_table.py --horizon 1     # 1-hour-ahead
  python scripts/build_ml_table.py --horizon 24 --target-weather
      (--target-weather adds weather at the target time, which imitates having a
       weather forecast. Without it the model only sees weather up to time t.)

Outputs (data/processed/):
  ml_table_h{H}.parquet     one row per hour, NaN kept where data is missing
  ml_features_h{H}.txt      list of feature column names

Split (on target time, UTC):
  excluded : before 2018-01-01 (2017 is weak and starts in March)
  dev      : 2018-01-01 .. 2023-12-31   (use blocked CV by `year` for tuning)
  test     : 2024                       (look at it once, at the end)
  holdout  : 2025-01-01 onward          (sparse; extra out-of-time check)
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

PM_COL = "embassy_pm25"
PM_LAGS = [1, 2, 3, 6, 12, 24, 48, 168]
PM_ROLL = [3, 6, 24, 72]
WEATHER_NOW = ["temperature_2m", "relative_humidity_2m", "dew_point_2m",
               "surface_pressure", "precipitation", "wind_speed_10m",
               "wind_gusts_10m", "cloud_cover", "shortwave_radiation",
               "boundary_layer_height"]
WEATHER_TARGET = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                  "precipitation", "cloud_cover", "boundary_layer_height"]


def roll_mean(s, w):
    return s.rolling(w, min_periods=math.ceil(0.75 * w)).mean()


def roll_sum(s, w):
    return s.rolling(w, min_periods=math.ceil(0.75 * w)).sum()


def build(pm_path, wx_path, horizon, use_target_weather):
    pm = pd.read_parquet(pm_path)[PM_COL]
    wx = pd.read_parquet(wx_path)
    idx = wx.index
    pm = pm.reindex(idx)                      # NaN where PM2.5 is missing
    wx = wx[[c for c in WEATHER_NOW + ["wind_direction_10m"] if c in wx.columns]]

    f = pd.DataFrame(index=idx)

    # --- PM2.5 history (all trailing, uses only times <= t) ---
    f["pm25_t"] = pm
    for lag in PM_LAGS:
        f[f"pm25_lag{lag}"] = pm.shift(lag)
    for w in PM_ROLL:
        f[f"pm25_mean{w}h"] = roll_mean(pm, w)
    f["pm25_std24h"] = pm.rolling(24, min_periods=18).std()
    f["pm25_change3h"] = pm - pm.shift(3)

    # --- weather at time t ---
    for c in WEATHER_NOW:
        if c in wx.columns:
            f[c] = wx[c]
    rad = np.deg2rad(wx["wind_direction_10m"])
    f["wind_u"] = -wx["wind_speed_10m"] * np.sin(rad)
    f["wind_v"] = -wx["wind_speed_10m"] * np.cos(rad)
    f["dewpoint_depression"] = wx["temperature_2m"] - wx["dew_point_2m"]

    # --- recent weather history (inversion / stagnation proxies) ---
    t = wx["temperature_2m"]
    f["temp_range_24h"] = t.rolling(24, min_periods=18).max() - t.rolling(24, min_periods=18).min()
    f["temp_change_3h"] = t - t.shift(3)
    f["rh_mean_24h"] = roll_mean(wx["relative_humidity_2m"], 24)
    f["wind_mean_24h"] = roll_mean(wx["wind_speed_10m"], 24)
    f["precip_sum_24h"] = roll_sum(wx["precipitation"], 24)
    f["precip_sum_72h"] = roll_sum(wx["precipitation"], 72)
    f["pressure_change_3h"] = wx["surface_pressure"] - wx["surface_pressure"].shift(3)
    f["pressure_change_24h"] = wx["surface_pressure"] - wx["surface_pressure"].shift(24)
    if "boundary_layer_height" in wx.columns:
        f["blh_mean_24h"] = roll_mean(wx["boundary_layer_height"], 24)

    # --- optional: weather at the target time (imitates a weather forecast) ---
    if use_target_weather:
        for c in WEATHER_TARGET:
            if c in wx.columns:
                f[f"{c}_tgt"] = wx[c].shift(-horizon)

    # --- calendar features of the TARGET time, in Nepal time ---
    tgt_time = (idx + pd.Timedelta(hours=horizon)).tz_convert("Asia/Kathmandu")
    f["hour_local"] = tgt_time.hour
    f["month"] = tgt_time.month
    f["dayofweek"] = tgt_time.dayofweek
    f["is_saturday"] = (tgt_time.dayofweek == 5).astype(int)   # Nepal's weekly holiday
    f["hour_sin"] = np.sin(2 * np.pi * tgt_time.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * tgt_time.hour / 24)
    f["doy_sin"] = np.sin(2 * np.pi * tgt_time.dayofyear / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * tgt_time.dayofyear / 365.25)
    m = tgt_time.month
    f["season"] = np.select([np.isin(m, [12, 1, 2]), np.isin(m, [3, 4, 5]),
                             np.isin(m, [6, 7, 8, 9])], [0, 1, 2], default=3)
    # season codes: 0 winter, 1 pre-monsoon (spring), 2 monsoon, 3 post-monsoon

    feature_cols = list(f.columns)

    # --- target, baselines, split ---
    f["y"] = pm.shift(-horizon)
    f["baseline_persistence"] = pm                      # last observed value
    k = math.ceil(horizon / 24)
    f["baseline_same_hour_yesterday"] = pm.shift(24 * k - horizon)
    f["target_time_utc"] = idx + pd.Timedelta(hours=horizon)
    tt = f["target_time_utc"]
    ts = lambda s: pd.Timestamp(s, tz="UTC")
    f["split"] = np.select([tt < ts("2018-01-01"), tt < ts("2024-01-01"),
                            tt < ts("2025-01-01")],
                           ["excluded", "dev", "test"], default="holdout")
    f["year"] = tt.dt.year

    # keep rows where the target and the current PM2.5 value exist
    f = f[f["y"].notna() & f["pm25_t"].notna() & (f["split"] != "excluded")]
    return f, feature_cols


def metrics(f):
    rows = []
    for split, g in f.groupby("split"):
        for name in ["baseline_persistence", "baseline_same_hour_yesterday"]:
            gg = g.dropna(subset=[name])
            err = gg["y"] - gg[name]
            rows.append({"split": split, "baseline": name, "n": len(gg),
                         "MAE": round(err.abs().mean(), 2),
                         "RMSE": round(float(np.sqrt((err ** 2).mean())), 2)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pm", default="data/processed/hourly_pm25_clean.parquet")
    ap.add_argument("--weather", default="data/raw/weather/era5_kathmandu_hourly.parquet")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--horizon", type=int, default=24, help="hours ahead to predict")
    ap.add_argument("--target-weather", action="store_true")
    args = ap.parse_args()

    f, feats = build(args.pm, args.weather, args.horizon, args.target_weather)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"ml_table_h{args.horizon}.parquet"
    f.to_parquet(path)
    (out / f"ml_features_h{args.horizon}.txt").write_text("\n".join(feats))

    pd.set_option("display.width", 200)
    print(f"Horizon: {args.horizon} h   target weather: {args.target_weather}")
    print(f"Rows: {len(f):,}   Features: {len(feats)}")
    print("\nRows per split and year (target time, UTC):")
    print(f.groupby(["split", "year"]).size().to_string())

    print("\nBaseline errors in ug/m3 (a model must beat these):")
    print(metrics(f).to_string(index=False))

    miss = f[feats].isna().mean().sort_values(ascending=False).head(8)
    print("\nFeatures with most missing values (share of rows):")
    print(miss.round(3).to_string())
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()