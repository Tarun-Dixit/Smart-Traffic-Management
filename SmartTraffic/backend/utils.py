# backend/utils.py
import pandas as pd
from pathlib import Path

# Import manual coordinate overrides (same folder)
try:
    from location_overrides import LOCATION_COORD_OVERRIDES
except ImportError:
    LOCATION_COORD_OVERRIDES = {}

# FINAL REALISTIC DATASET
DATA_PATH = Path("backend/dataset/lucknow_big_traffic_dataset_realistic.csv")


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, parse_dates=["date_time"], low_memory=False)

    # Clean categories
    df["holiday_name"] = df["holiday_name"].astype(str).fillna("None")
    df["weather"] = df["weather"].astype(str).fillna("Clear")
    df["road_type"] = df["road_type"].astype(str).fillna("residential")
    # strip spaces so names match overrides
    df["location"] = df["location"].astype(str).str.strip()

    # Apply coordinate overrides for known locations
    # (only if latitude/longitude columns exist)
    if "latitude" in df.columns and "longitude" in df.columns and LOCATION_COORD_OVERRIDES:
        for loc, coords in LOCATION_COORD_OVERRIDES.items():
            mask = df["location"] == loc
            if mask.any():
                df.loc[mask, "latitude"] = coords["latitude"]
                df.loc[mask, "longitude"] = coords["longitude"]

    # Numeric cleanup
    numeric_cols = [
        "temperature_C", "humidity", "visibility_km",
        "traffic_volume", "AQI", "num_lanes", "capacity_per_lane",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["traffic_volume"])

    # normalize holiday names: convert variants of "nan"/"none" to "None"
    df["holiday_name"] = (
        df["holiday_name"]
        .replace({"nan": "None", "None": "None"})
        .fillna("None")
    )

    return df


def get_metadata(df):
    """Return dropdown values for the frontend."""

    locs = df.drop_duplicates(subset=["location"])[
        ["location", "latitude", "longitude", "road_type", "num_lanes", "capacity_per_lane"]
    ]

    # build holiday_date_map: date_iso -> holiday name (take first occurrence)
    hol_map = {}
    if "holiday_name" in df.columns:
        tmp = df[df["holiday_name"].notna() & (df["holiday_name"] != "None")]
        for _, r in tmp.iterrows():
            d = pd.to_datetime(r["date_time"]).date().isoformat()
            if d not in hol_map:
                hol_map[d] = r["holiday_name"]

    # default_date: last date in dataset (helps prefill datepickers)
    default_date = None
    if "date_time" in df.columns:
        default_date = pd.to_datetime(df["date_time"]).dt.date.max().isoformat()

    return {
        "locations": sorted(df["location"].unique().tolist()),
        "weather": sorted(df["weather"].unique().tolist()),
        "holidays": sorted(df["holiday_name"].unique().tolist()),
        "road_types": sorted(df["road_type"].unique().tolist()),
        "hours": sorted(df["date_time"].dt.hour.unique().tolist()),
        "months": sorted(df["date_time"].dt.month.unique().tolist()),
        "temp_min": float(df["temperature_C"].min()),
        "temp_max": float(df["temperature_C"].max()),
        "locations_meta": locs.to_dict(orient="records"),
        "holiday_date_map": hol_map,
        "default_date": default_date
    }
