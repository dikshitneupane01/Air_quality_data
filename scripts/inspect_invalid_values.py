
import pandas as pd

file_path = "data/processed/hourly_pm25_raw.parquet"

df = pd.read_parquet(file_path)

print("Columns:")
print(df.columns.tolist())

print("\nDataset shape:")
print(df.shape)

# Inspect each station column
station_columns = [
    col for col in df.columns
    if "embassy" in col.lower()
    or "phora" in col.lower()
]

for col in station_columns:

    values = pd.to_numeric(df[col], errors="coerce")

    print(f"\n========== {col} ==========")

    print("Total observations:", values.notna().sum())

    print("Negative observations:", (values < 0).sum())

    print("\nMost frequent negative values:")
    print(
        values[values < 0]
        .value_counts()
        .head(20)
    )

    print("\nMinimum:", values.min())
    print("Maximum:", values.max())

    print("\nDescriptive statistics:")
    print(values.describe())

    print("\nValues above 300:")
    print((values > 300).sum())
