import os, time, requests, pandas as pd
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("OPENAQ_API_KEY")
if not API_KEY:
    raise ValueError("OpenAQ API key is missing from .env")

URL = "https://api.openaq.org/v3/locations"
HEADERS = {"X-API-Key": API_KEY}
params = {"coordinates": "27.7172,85.3240", "radius": 25000,
          "limit": 100, "iso": "NP"}

def utc(d):
    return d.get("utc") if isinstance(d, dict) else None

results, page = [], 1
while True:
    r = requests.get(URL, params={**params, "page": page},
                     headers=HEADERS, timeout=30)
    if r.status_code == 429:
        time.sleep(30); continue
    r.raise_for_status()
    batch = r.json().get("results", [])
    results += batch
    if len(batch) < params["limit"]:
        break
    page += 1
    time.sleep(1)

rows = []
for loc in results:
    for s in loc.get("sensors", []):
        p = s.get("parameter", {})
        rows.append({
            "location_id": loc.get("id"),
            "station": loc.get("name"),
            "latitude": (loc.get("coordinates") or {}).get("latitude"),
            "longitude": (loc.get("coordinates") or {}).get("longitude"),
            "is_monitor": loc.get("isMonitor"),
            "provider": (loc.get("provider") or {}).get("name"),
            "timezone": loc.get("timezone"),
            "sensor_id": s.get("id"),
            "pollutant": p.get("name"),
            "unit": p.get("units"),
            "location_first": utc(loc.get("datetimeFirst")),
            "location_last": utc(loc.get("datetimeLast")),
        })

df = pd.DataFrame(rows)
os.makedirs("data/raw", exist_ok=True)
df.to_csv("data/raw/openaq_kathmandu_sensors_v2.csv", index=False)
print(len(df), "sensors,", df.location_id.nunique(), "locations")
print(df.groupby(["is_monitor", "provider"]).location_id.nunique())