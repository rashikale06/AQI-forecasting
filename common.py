"""Shared helpers for the AQI forecasting project (used by train.py and app.py)."""
import numpy as np
import pandas as pd

POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]
FEATURE_POLLUTANTS = ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3"]
HORIZONS = list(range(1, 8))  # forecast 1..7 days ahead

# CPCB AQI categories
CATEGORY_BINS = [50, 100, 200, 300, 400]
CATEGORY_LABELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
CATEGORY_COLORS = ["#00B050", "#92D050", "#E6B800", "#FF9800", "#E53935", "#7B1E1E"]
CATEGORY_ADVICE = [
    "Air is clean. Enjoy outdoor activities.",
    "Acceptable. Very sensitive people may notice minor breathing discomfort.",
    "People with lung or heart disease, children and older adults should limit prolonged outdoor exertion.",
    "Most people may feel discomfort on prolonged exposure. Avoid heavy outdoor exercise; consider a mask.",
    "Respiratory illness on prolonged exposure. Avoid outdoor activity; use a mask (N95) if you must go out.",
    "Serious health impact even for healthy people. Stay indoors and keep windows closed.",
]


def aqi_category_index(values):
    """Return category index (0..5) for AQI value(s)."""
    return np.digitize(np.asarray(values, dtype=float), CATEGORY_BINS, right=True)


def safe_name(city):
    return str(city).strip().replace(" ", "_").replace("/", "-")


def clean_city(g):
    """Make one city's data a continuous daily series and fill short gaps."""
    g = g.drop_duplicates("Date").set_index("Date").sort_index()
    g = g.asfreq("D")
    cols = [c for c in POLLUTANTS + ["AQI"] if c in g.columns]
    g[cols] = g[cols].interpolate(limit=5, limit_direction="both")
    first, last = g["AQI"].first_valid_index(), g["AQI"].last_valid_index()
    if first is None:
        return None
    return g.loc[first:last, cols]


def make_features(g):
    """Build features using ONLY information available up to day t (no leakage)."""
    f = pd.DataFrame(index=g.index)
    a = g["AQI"]
    f["aqi_t"] = a
    for lag in (1, 2, 3, 7):
        f[f"aqi_lag{lag}"] = a.shift(lag)
    f["aqi_roll3"] = a.rolling(3, min_periods=2).mean()
    f["aqi_roll7"] = a.rolling(7, min_periods=4).mean()
    f["aqi_std7"] = a.rolling(7, min_periods=4).std()
    f["aqi_diff1"] = a - a.shift(1)
    for p in FEATURE_POLLUTANTS:
        if p in g.columns:
            f[p.replace(".", "")] = g[p]
    idx = g.index
    f["month"] = idx.month
    f["dow"] = idx.dayofweek
    doy = idx.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return f
