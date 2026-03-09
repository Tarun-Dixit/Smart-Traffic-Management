# backend/app.py
from flask import Flask, request, jsonify
from utils import load_data, get_metadata
from predictors import load_models, predict_single, predict_all_models
from eda_utils import (
    get_hourly_trend, get_daily_trend, get_weather_impact,
    get_holiday_impact, get_accident_hotspots, get_aqi_correlation,
    get_aqi_trend, get_weekly_trend, get_holiday_vs_regular
)
from routing import build_graph, compute_route_coords

import json, os, numpy as np
from dateutil import parser as dtparser
from zoneinfo import ZoneInfo

app = Flask(__name__)

# Timezone for Lucknow / India
KOLKATA_TZ = ZoneInfo("Asia/Kolkata")

# load data & models & graph (graph build may take time if OSMnx used)
df = load_data()
models = load_models()
# build_graph may fallback to k-NN if OSMnx missing
G = build_graph(df)

@app.route("/meta")
def meta():
    return jsonify(get_metadata(df))

# Debug endpoint: locations summary (normalized key -> count + samples)
@app.route("/debug/locations")
def debug_locations():
    meta = get_metadata(df)
    rows = meta["locations_meta"]
    def norm_key(s):
        if s is None: return None
        return str(s).strip().lower()
    norm_map = {}
    for r in rows:
        k = norm_key(r["location"])
        norm_map.setdefault(k, []).append({
            "original": r["location"],
            "lat": float(r["latitude"]),
            "lon": float(r["longitude"]),
            "num_lanes": r.get("num_lanes")
        })
    summary = []
    for k,v in norm_map.items():
        summary.append({"norm": k, "count": len(v), "samples": v[:5]})
    summary.sort(key=lambda x: x["count"], reverse=True)
    return jsonify({"summary": summary, "total_unique_norm_keys": len(norm_map)})

# EDA endpoints
@app.route("/eda/hourly")
def eda_hourly():
    return jsonify(get_hourly_trend(df))

@app.route("/eda/daily")
def eda_daily():
    return jsonify(get_daily_trend(df))

@app.route("/eda/weekly")
def eda_weekly():
    return jsonify(get_weekly_trend(df))

@app.route("/eda/weather")
def eda_weather():
    return jsonify(get_weather_impact(df))

@app.route("/eda/holiday")
def eda_holiday():
    return jsonify(get_holiday_impact(df))

@app.route("/eda/holiday_vs_regular")
def eda_holiday_vs_regular():
    return jsonify(get_holiday_vs_regular(df))

@app.route("/eda/accidents")
def eda_accidents():
    return jsonify(get_accident_hotspots(df))

@app.route("/eda/aqi_corr")
def eda_corr():
    return jsonify({"correlation": get_aqi_correlation(df)})

@app.route("/eda/aqi")
def eda_aqi():
    return jsonify(get_aqi_trend(df, freq="D"))

# Prediction helpers
def derive_date_flags(data):
    meta = get_metadata(df)
    dt_str = data.get("date_time")
    if dt_str:
        try:
            dt = dtparser.parse(dt_str)
        except Exception:
            return {"error":"invalid date_time format"}, 400

        try:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=KOLKATA_TZ)
            else:
                dt = dt.astimezone(KOLKATA_TZ)
        except Exception:
            pass

        data["hour"] = int(dt.hour)
        data["month"] = int(dt.month)
        data["day_of_week"] = int(dt.weekday())
        day_iso = dt.date().isoformat()
        holiday_name = meta.get("holiday_date_map", {}).get(day_iso, "None")
        data["holiday_name"] = data.get("holiday_name", holiday_name)
        data["is_holiday"] = int(data.get("is_holiday", 1 if data["holiday_name"]!="None" else 0))
    else:
        data["hour"] = int(data.get("hour", 0))
        data["month"] = int(data.get("month", 1))
        data["day_of_week"] = int(data.get("day_of_week", 0))
        data["is_holiday"] = int(data.get("is_holiday", 0))
        data["holiday_name"] = data.get("holiday_name", "None")
    return data

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    model_name = data.get("model")
    if model_name is None:
        return jsonify({"error":"model parameter required"}), 400

    data = derive_date_flags(data)
    if isinstance(data, tuple) and data[1] == 400:
        return jsonify(data[0]), 400

    val = predict_single(models, data, model_name)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return jsonify({"prediction": None})
    return jsonify({"prediction": float(val)})

@app.route("/predict_all", methods=["POST"])
def predict_all():
    data = request.get_json(force=True)
    data = derive_date_flags(data)
    if isinstance(data, tuple) and data[1] == 400:
        return jsonify(data[0]), 400
    preds = predict_all_models(models, data)
    out = {}
    for k,v in preds.items():
        out[k] = None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
    return jsonify(out)

# legacy route endpoint
@app.route("/route", methods=["POST"])
def route():
    data = request.get_json(force=True)
    src = data.get("source"); dst = data.get("destination")
    if src is None or dst is None:
        return jsonify({"path":[]})
    return jsonify({"path":[]})

# Updated /route_coords endpoint (returns debug dict)
@app.route("/route_coords", methods=["POST"])
def route_coords():
    data = request.get_json(force=True)
    src = data.get("source"); dst = data.get("destination")
    if not src or not dst:
        return jsonify({"coords":[], "error":"source/destination required"})

    src_in = str(src).strip()
    dst_in = str(dst).strip()

    # compute route coords (routing returns debug dict)
    debug = compute_route_coords(df, G, src_in, dst_in, max_osm_node_distance_km=1.0)

    resp = {
        "coords": debug.get("coords", []),
        "src_in": debug.get("src_in"),
        "dst_in": debug.get("dst_in"),
        "src_matched": debug.get("src_matched"),
        "dst_matched": debug.get("dst_matched"),
        "used_osm": debug.get("used_osm"),
        "path_nodes": debug.get("path_nodes"),
        "node_distance_km": debug.get("node_distance_km"),
        "error": debug.get("error"),
        "chosen_reason": debug.get("chosen_reason")
    }

    print("[route_coords DEBUG]", resp)
    return jsonify(resp)

@app.route("/coords_for_path", methods=["POST"])
def coords_for_path():
    data = request.get_json(force=True)
    path = data.get("path", [])
    meta = get_metadata(df)
    lookup = {x["location"].strip(): (float(x["latitude"]), float(x["longitude"])) for x in meta["locations_meta"]}
    coords = []
    for p in path:
        v = lookup.get(p.strip())
        if v:
            coords.append([float(v[0]), float(v[1])])
    return jsonify({"coords": coords})

@app.route("/whatif", methods=["POST"])
def whatif():
    data = request.get_json(force=True)
    data = derive_date_flags(data)
    if isinstance(data, tuple) and data[1] == 400:
        return jsonify(data[0]), 400

    preds = predict_all_models(models, data)
    traffic_pred = None
    for key in ["rf","xgb","sarima","naive"]:
        v = preds.get(key)
        if v is not None:
            try:
                traffic_pred = float(v); break
            except:
                continue
    if traffic_pred is None: traffic_pred = 0.0
    season_adj = 20.0
    aqi = float(max(0, traffic_pred*0.5 + season_adj + np.random.normal(0,10)))
    accident_prob = 0.0
    weather = data.get("weather","Clear")
    if weather in ["Rain","Fog"]:
        accident_prob = min(1.0, 0.02 + (traffic_pred/2000.0)*0.5)
    else:
        accident_prob = min(1.0, (traffic_pred/3000.0)*0.1)

    lanes = int(data.get("num_lanes", 1))
    cap_per_lane = float(data.get("capacity_per_lane", 1800))
    congestion_index = 0.0
    if lanes and cap_per_lane:
        congestion_index = traffic_pred / (lanes * cap_per_lane)

    return jsonify({
        "traffic_volume": round(float(traffic_pred),2),
        "AQI": round(float(aqi),2),
        "accident_probability": round(float(accident_prob),4),
        "congestion_index": round(float(congestion_index),4)
    })

@app.route("/models/scores")
def scores():
    p = "backend/models/model_scores.json"
    if os.path.exists(p):
        with open(p) as f: return jsonify(json.load(f))
    return jsonify({})

if __name__ == "__main__":
    app.run(port=5000, debug=True)
