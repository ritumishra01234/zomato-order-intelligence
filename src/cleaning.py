
from __future__ import annotations
import numpy as np
import pandas as pd

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]

def _missing_count(df):
    return int(df[MISSING_COLS].isna().sum().sum())

def clean_orders(df: pd.DataFrame, log=None) -> pd.DataFrame:
    out = df.copy()
    if log is not None: log.append(("Raw", len(out), _missing_count(out)))
    out = out.drop_duplicates(keep="first").copy()
    if log is not None: log.append(("1. Exact duplicates", len(out), _missing_count(out)))
    for col in ["city", "weather"]:
        out[col] = out[col].astype("string").str.strip()
    out["city"] = out["city"].str.title().replace({"Bangalore": "Bengaluru"})
    out["weather"] = out["weather"].replace({"NA": pd.NA, "": pd.NA})
    if log is not None: log.append(("2. String standardisation", len(out), _missing_count(out)))
    out["order_value_inr"] = (out["order_value_inr"].astype(str)
                              .str.replace(r"(?i)^INR\s*", "", regex=True)
                              .str.replace(",", "", regex=False))
    out["order_value_inr"] = pd.to_numeric(out["order_value_inr"], errors="coerce")
    raw_ts = out["order_ts"].astype(str).str.strip()
    year_first = raw_ts.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    parsed = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    parsed.loc[year_first] = pd.to_datetime(raw_ts.loc[year_first], format="%Y-%m-%d %H:%M", errors="coerce")
    parsed.loc[~year_first] = pd.to_datetime(raw_ts.loc[~year_first], format="%d/%m/%Y %H:%M", errors="coerce")
    out["order_ts"] = parsed
    for c in ["items", "distance_km", "prep_time_min", "rider_load", "promo_used",
              "delivery_time_min", "cancelled", "refund_issued"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if log is not None: log.append(("3. Type correction", len(out), _missing_count(out)))
    out = out.loc[(out["items"] != 0) & (out["distance_km"].isna() | (out["distance_km"] >= 0))].copy()
    out = out.loc[out["distance_km"].isna() | (out["distance_km"] > 0)].copy()
    if log is not None: log.append(("4. Impossible values", len(out), _missing_count(out)))
    return out.reset_index(drop=True)

def flag_outliers(train, test):
    q1, q3 = train["order_value_inr"].quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    a, b = train.copy(), test.copy()
    a["is_value_outlier"] = ((a.order_value_inr < lo) | (a.order_value_inr > hi)).astype(int)
    b["is_value_outlier"] = ((b.order_value_inr < lo) | (b.order_value_inr > hi)).astype(int)
    return a, b, (float(lo), float(hi))

def impute_train_test(train, test):
    a, b = train.copy(), test.copy()
    numeric = [c for c in ["distance_km", "prep_time_min", "rider_load"] if c in a]
    medians = {c: float(a[c].median()) for c in numeric}
    for c, v in medians.items():
        a[c] = a[c].fillna(v); b[c] = b[c].fillna(v)
    if "weather" in a:
        mode = a.weather.mode(dropna=True).iloc[0]
        a["weather"] = a.weather.fillna(mode); b["weather"] = b.weather.fillna(mode)
    return a, b, medians
