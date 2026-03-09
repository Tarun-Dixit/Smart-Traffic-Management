# backend/model_training.py
import pandas as pd
import numpy as np
import json
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
from utils import load_data

MODEL_DIR = "backend/models/"
os.makedirs(MODEL_DIR, exist_ok=True)

def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1))) * 100)
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "mape": mape, "r2": r2}

def safe_name(s):
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")

def train_all():
    print("Loading dataset...")
    df = load_data()

    # Feature engineering for ML models
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek
    df["month"] = df["date_time"].dt.month
    df["is_holiday"] = (df["holiday_name"] != "None").astype(int)

    feature_cols = [
        "hour","day_of_week","month",
        "temperature_C","humidity","visibility_km",
        "is_holiday","num_lanes","location","weather","road_type"
    ]

    df_ml = df[feature_cols + ["traffic_volume"]].dropna()

    # one-hot encode
    df_enc = pd.get_dummies(df_ml, columns=["location","weather","road_type"], drop_first=False)

    X = df_enc.drop("traffic_volume", axis=1)
    y = df_enc["traffic_volume"]

    # Save feature columns for prediction alignment
    with open(MODEL_DIR + "feature_columns.json", "w") as f:
        json.dump({"columns": X.columns.tolist()}, f)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

    scores = {}

    # ===== NAIVE =====
    df_sorted = df.sort_values("date_time")
    df_sorted["naive_pred"] = df_sorted["traffic_volume"].shift(24)
    naive_df = df_sorted.dropna(subset=["naive_pred"])
    scores["naive"] = metrics(naive_df["traffic_volume"], naive_df["naive_pred"])
    joblib.dump(naive_df[["date_time","naive_pred"]].tail(500), MODEL_DIR + "naive.pkl")
    print("Naive saved.")

    # ===== RANDOM FOREST =====
    print("Training RandomForest...")
    rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    scores["rf"] = metrics(y_test, rf_pred)
    joblib.dump(rf, MODEL_DIR + "rf.pkl")
    print("RandomForest saved.")

    # ===== XGBOOST =====
    print("Training XGBoost...")
    xgb = XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=6,
        subsample=0.9, colsample_bytree=0.8, objective="reg:squarederror",
        random_state=42, n_jobs=-1
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)
    scores["xgb"] = metrics(y_test, xgb_pred)
    joblib.dump(xgb, MODEL_DIR + "xgb.pkl")
    print("XGBoost saved.")

    # ===== SARIMA per location =====
    sarima_index = {}
    locations = df["location"].unique().tolist()
    print(f"Training SARIMA for {len(locations)} locations (this can take time)...")

    for loc in locations:
        try:
            print(f"  SARIMA -> {loc}")
            ts = df[df["location"] == loc].set_index("date_time").sort_index()["traffic_volume"]
            # ensure continuous hourly index
            ts = ts.asfreq("H").fillna(method="ffill")
            # Fit SARIMA (full series) - this may be slow per location
            model = SARIMAX(ts, order=(1,1,1), seasonal_order=(1,1,1,24))
            res = model.fit(disp=False)
            safe = safe_name(loc)
            fname = f"sarima_{safe}.pkl"
            joblib.dump(res, os.path.join(MODEL_DIR, fname))
            sarima_index[loc] = fname
            print(f"    saved {fname}")
        except Exception as e:
            print(f"    SARIMA failed for {loc}: {e}")
            sarima_index[loc] = None

    # Save SARIMA index
    with open(os.path.join(MODEL_DIR, "sarima_index.json"), "w") as f:
        json.dump(sarima_index, f, indent=2)

    # Save scores summary
    with open(os.path.join(MODEL_DIR, "model_scores.json"), "w") as f:
        json.dump(scores, f, indent=2)

    print("All training complete. Models saved in backend/models/")

if __name__ == "__main__":
    train_all()
