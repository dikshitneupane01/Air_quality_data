import pandas as pd
c = pd.read_parquet("data/processed/hourly_pm25_clean.parquet")
for y in [2017, 2019, 2024, 2025]:
    g = c[c.index.year == y]
    print(y, {lag: round(g["embassy_pm25"].corr(g["phora_pm25"].shift(lag)), 3)
              for lag in range(-3, 4)})