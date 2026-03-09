# backend/create_location_coords.py
import pandas as pd
from pathlib import Path
import json
import sys

# Adjust the dataset path if your CSV is stored elsewhere
CANDIDATES = [
    Path("backend/dataset/cleaned_lucknow_dataset.csv"),
    Path("backend/dataset/lucknow_big_traffic_dataset_realistic.csv"),
    Path("backend/dataset/lucknow_traffic_dataset_2024.csv"),
    Path("/mnt/data/lucknow_big_traffic_dataset_realistic.csv"),
    Path("/mnt/data/lucknow_traffic_dataset_2024.csv")
]

DATA = None
for p in CANDIDATES:
    if p.exists():
        DATA = p
        break

if DATA is None:
    print("ERROR: dataset CSV not found. Checked paths:")
    for p in CANDIDATES:
        print(" -", p)
    sys.exit(1)

print("Using dataset:", DATA)
df = pd.read_csv(DATA, parse_dates=["date_time"], low_memory=False)

# normalize location strings
df["location"] = df["location"].astype(str).str.strip()

# find lat/lon columns robustly
lat_col = None
lon_col = None
for c in df.columns:
    lc = c.lower()
    if lc in ("latitude", "lat", "lat_deg") and lat_col is None:
        lat_col = c
    if lc in ("longitude", "lon", "lng", "long", "lon_deg") and lon_col is None:
        lon_col = c

# fallback search if not exact match
if lat_col is None or lon_col is None:
    for c in df.columns:
        lc = c.lower()
        if "lat" in lc and lat_col is None:
            lat_col = c
        if ("lon" in lc or "lng" in lc or "long" in lc) and lon_col is None:
            lon_col = c

if lat_col is None or lon_col is None:
    print("ERROR: could not detect latitude/longitude columns. Available columns:")
    print(df.columns.tolist())
    sys.exit(1)

print("Detected lat/lon columns:", lat_col, lon_col)

mapping = {}
for loc, g in df.groupby("location"):
    lat_vals = pd.to_numeric(g[lat_col], errors="coerce").dropna()
    lon_vals = pd.to_numeric(g[lon_col], errors="coerce").dropna()
    if len(lat_vals) == 0 or len(lon_vals) == 0:
        mapping[loc] = {"lat": None, "lon": None, "count": int(len(g))}
    else:
        mapping[loc] = {"lat": float(lat_vals.median()), "lon": float(lon_vals.median()), "count": int(len(g))}

out_dir = Path("backend/models")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "location_coords.json"

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(mapping, f, indent=2, ensure_ascii=False)

# also write a copy to /mnt/data when available (helps with some setups)
try:
    other = Path("/mnt/data/location_coords.json")
    other.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved both:", out_path, "and", other)
except Exception:
    print("Saved mapping to:", out_path)

# report any problems
missing = [k for k, v in mapping.items() if v["lat"] is None or v["lon"] is None]
if missing:
    print("WARNING: the following locations have no numeric coordinates (need manual fix):")
    for m in missing:
        print(" -", m)
else:
    print("All locations have coords. Mapping created successfully.")
