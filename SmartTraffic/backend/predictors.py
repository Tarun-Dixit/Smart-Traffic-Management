# backend/predictors.py
import pandas as pd
import numpy as np
import joblib
import json
import os

MODEL_DIR = "backend/models/"
FEATURE_COLS_PATH = MODEL_DIR + "feature_columns.json"
SARIMA_INDEX_PATH = os.path.join(MODEL_DIR, "sarima_index.json")

def safe_load(path):
    try:
        return joblib.load(path)
    except Exception:
        return None

def load_models():
    # load main models
    models = {
        "naive": safe_load(os.path.join(MODEL_DIR, "naive.pkl")),
        "rf": safe_load(os.path.join(MODEL_DIR, "rf.pkl")),
        "xgb": safe_load(os.path.join(MODEL_DIR, "xgb.pkl"))
    }
    # feature columns
    try:
        with open(FEATURE_COLS_PATH, "r") as f:
            models["_feature_cols"] = json.load(f)["columns"]
    except Exception:
        models["_feature_cols"] = None

    # sarima index: mapping location -> filename
    try:
        with open(SARIMA_INDEX_PATH, "r") as f:
            models["_sarima_index"] = json.load(f)
    except Exception:
        models["_sarima_index"] = {}

    # load sarima models lazily (only when needed) to avoid long startup time
    models["_sarima_cache"] = {}
    return models

def prepare_features(data, feature_cols):
    row = {
        "hour": int(data.get("hour", 0)),
        "day_of_week": int(data.get("day_of_week", 0)),
        "month": int(data.get("month", 1)),
        "temperature_C": float(data.get("temperature_C", 30)),
        "humidity": float(data.get("humidity", 60)) if data.get("humidity") is not None else 60,
        "visibility_km": float(data.get("visibility_km", 5)) if data.get("visibility_km") is not None else 5,
        "is_holiday": int(data.get("is_holiday", 0)),
        "num_lanes": int(data.get("num_lanes", 1)),
        "location": data.get("location", "Unknown"),
        "weather": data.get("weather", "Clear"),
        "road_type": data.get("road_type", "residential")
    }
    df = pd.DataFrame([row])
    df_enc = pd.get_dummies(df, columns=["location", "weather", "road_type"], drop_first=False)
    if feature_cols is None:
        return df_enc
    df_enc = df_enc.reindex(columns=feature_cols, fill_value=0)
    return df_enc

def load_sarima_for_location(models, location):
    idx = models.get("_sarima_index", {})
    if location not in idx or idx[location] is None:
        return None
    if location in models["_sarima_cache"]:
        return models["_sarima_cache"][location]
    fname = idx[location]
    path = os.path.join(MODEL_DIR, fname)
    if not os.path.exists(path):
        models["_sarima_cache"][location] = None
        return None
    try:
        mdl = joblib.load(path)
        models["_sarima_cache"][location] = mdl
        return mdl
    except Exception:
        models["_sarima_cache"][location] = None
        return None

def predict_single(models, data, model_name):
    model_name = model_name.lower()
    if model_name in ["rf", "xgb"]:
        feature_cols = models.get("_feature_cols")
        X = prepare_features(data, feature_cols)
        mdl = models.get(model_name)
        if mdl is None:
            return None
        try:
            pred = mdl.predict(X)[0]
            return float(pred)
        except Exception:
            return None

    elif model_name == "naive":
        naive = models.get("naive")
        if naive is None:
            return None
        try:
            return float(naive["naive_pred"].iloc[-1])
        except Exception:
            return None

    elif model_name == "sarima":
        # Expect location in input
        loc = data.get("location")
        if not loc:
            return None
        sarima_mdl = load_sarima_for_location(models, loc)
        if sarima_mdl is None:
            return None
        try:
            f = sarima_mdl.forecast(steps=1)
            # statsmodels returns array-like
            return float(f[0])
        except Exception:
            return None

    return None

def predict_all_models(models, data):
    return {
        "naive": predict_single(models, data, "naive"),
        "sarima": predict_single(models, data, "sarima"),
        "rf": predict_single(models, data, "rf"),
        "xgb": predict_single(models, data, "xgb")
    }
