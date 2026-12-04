
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

EXCLUDED = {"order_id", "customer_id", "city", "delivery_time_min", "cancelled",
            "refund_issued", "order_ts", "is_value_outlier"}
def build_features(df, freq_counts):
    x = df.copy()
    restaurants = pd.read_csv("data/restaurants.csv")
    x = x.merge(restaurants[["restaurant_id", "cuisine", "rating", "price_tier"]],
                on="restaurant_id", how="left", validate="many_to_one")
    ts = pd.to_datetime(x["order_ts"], errors="coerce")
    hour = ts.dt.hour.fillna(12)
    x["hour"] = hour
    x["peak_hour"] = hour.between(19, 21).astype(int)
    x["hour_sin"] = np.sin(2*np.pi*hour/24)
    x["hour_cos"] = np.cos(2*np.pi*hour/24)
    x["restaurant_frequency"] = x.restaurant_id.map(freq_counts).fillna(0)
    x["distance_rain_interaction"] = x.distance_km * x.weather.isin(["rain","heavy_rain"]).astype(int)
    x["distance_band"] = pd.cut(x.distance_km, [-np.inf, 3, 7, np.inf], labels=["short","medium","long"]).astype("object")
    x["order_value_log"] = np.log1p(x.order_value_inr.clip(lower=0))
    x = x.drop(columns=[c for c in EXCLUDED if c in x.columns], errors="ignore")
    return x.drop(columns=["customer_id", "restaurant_id"], errors="ignore")

def get_feature_columns(df):
    return [c for c in df.columns if c not in
            {"order_id","customer_id","restaurant_id","city","order_ts","delivery_time_min",
             "cancelled","refund_issued","is_value_outlier"}]
