# backend/eda_utils.py
import pandas as pd
import numpy as np

def get_hourly_trend(df):
    # returns dict with hours -> avg traffic and peak hours list
    grp = df.groupby(df["date_time"].dt.hour)["traffic_volume"].mean().round(2)
    res = {"hours": grp.index.astype(int).tolist(), "values": grp.values.round(2).tolist()}
    # compute top 2 peak hours
    peak_hours = grp.sort_values(ascending=False).head(2).index.astype(int).tolist()
    res["peak_hours"] = peak_hours
    return res

def get_daily_trend(df):
    # returns day-of-week (Mon=0) averages
    grp = df.groupby(df["date_time"].dt.weekday)["traffic_volume"].mean().round(2)
    res = {"days": grp.index.astype(int).tolist(), "values": grp.values.round(2).tolist()}
    return res

def get_weekly_trend(df):
    # returns aggregated traffic by week number
    ts = df.set_index("date_time").resample("W")["traffic_volume"].mean().round(2)
    return {"weeks": ts.index.strftime("%Y-%m-%d").tolist(), "values": ts.values.tolist()}

def get_weather_impact(df):
    g = df.groupby("weather").agg(
        avg_traffic=("traffic_volume","mean"),
        avg_accidents=("accident_count","mean") if "accident_count" in df.columns else ("traffic_volume","count"),
        avg_aqi=("AQI","mean") if "AQI" in df.columns else ("traffic_volume","mean")
    ).round(2)
    return g.reset_index().to_dict(orient="records")

def get_holiday_impact(df):
    g = df.groupby("holiday_name")["traffic_volume"].mean().round(2)
    return g.to_dict()

def get_holiday_vs_regular(df):
    # compare traffic on holiday days vs non-holidays (global and top-locations)
    df2 = df.copy()
    df2["is_holiday"] = (df2["holiday_name"] != "None").astype(int)
    overall = df2.groupby("is_holiday")["traffic_volume"].mean().round(2).to_dict()  # {0: val, 1: val}
    # top 5 locations difference
    locs = df2.groupby("location").agg(h_avg=("traffic_volume", lambda x: x[df2.loc[x.index,"is_holiday"]==1].mean()),
                                       r_avg=("traffic_volume", lambda x: x[df2.loc[x.index,"is_holiday"]==0].mean()))
    # clean NaN
    locs = locs.fillna(0)
    locs["diff"] = (locs["h_avg"] - locs["r_avg"]).round(2)
    top = locs.sort_values("diff", ascending=False).head(8).reset_index()[["location","h_avg","r_avg","diff"]].to_dict(orient="records")
    return {"overall": overall, "top_locations": top}

def get_accident_hotspots(df):
    g = df.groupby("location")["accident_count"].sum().sort_values(ascending=False)
    return {"top": g.head(10).to_dict(), "all": g.to_dict()}

def get_aqi_correlation(df):
    if "AQI" not in df.columns:
        return None
    corr = df["AQI"].corr(df["traffic_volume"])
    return float(corr) if not pd.isna(corr) else None

def get_aqi_trend(df, freq="D"):
    # returns timeseries of AQI aggregated by freq (D=day, H=hour)
    if "AQI" not in df.columns:
        return {"timestamps": [], "values": []}
    ts = df.set_index("date_time")["AQI"].resample(freq).mean().round(2)
    return {"timestamps": ts.index.strftime("%Y-%m-%d %H:%M").tolist(), "values": ts.values.tolist()}
