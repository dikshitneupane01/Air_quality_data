
import os
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENAQ_API_KEY")

if not API_KEY:
    raise ValueError("OPENAQ_API_KEY missing from .env")

INPUT = "data/raw/openaq_kathmandu_sensors.csv"
OUTPUT = "data/raw/sensor_coverage_audit.csv"

df = pd.read_csv(INPUT)

# Start with the most important pollution parameters
df = df[df["pollutant"].isin(["pm25", "pm10", "o3"])]

headers = {"X-API-Key": API_KEY}

def get_datetime(value):
    if isinstance(value, dict):
        return value.get("local") or value.get("utc")
    return value

results = []

for _, row in df.iterrows():
    sensor_id = int(row["sensor_id"])

    url = f"https://api.openaq.org/v3/sensors/{sensor_id}"

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=30
        )
        response.raise_for_status()

        data = response.json()["results"][0]

        first = data.get("datetimeFirst", {})
        last = data.get("datetimeLast", {})
        coverage = data.get("coverage") or {}

        results.append({
            "station": row["station"],
            "location_id": row["location_id"],
            "sensor_id": sensor_id,
            "pollutant": row["pollutant"],
            "unit": row["unit"],
            "first_reading": get_datetime(first),
            "last_reading": get_datetime(last),
            "percent_complete": coverage.get("percentComplete"),
            "percent_coverage": coverage.get("percentCoverage")
        })

        print(f"Checked: {row['station']} - {row['pollutant']}")

    except Exception as e:
        print(f"Failed sensor {sensor_id}: {e}")

result_df = pd.DataFrame(results)

os.makedirs("data/raw", exist_ok=True)
result_df.to_csv(OUTPUT, index=False)

print("\nCoverage audit completed!")
print("Total sensors checked:", len(result_df))
print(result_df.to_string(index=False))
print("\nSaved:", OUTPUT)
