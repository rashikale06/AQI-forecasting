"""Train AQI forecasting models (1-7 days ahead) for every city in the CPCB dataset.

Usage:  python train.py
Needs:  data/city_day.csv  (Kaggle: "Air Quality Data in India (2015 - 2020)")
Output: models/<City>.joblib, models/metrics.csv, data/processed.csv
"""
import os
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from common import HORIZONS, aqi_category_index, clean_city, make_features, safe_name

DATA_PATH = "data/city_day.csv"
MIN_ROWS = 700   
CITIES = ["Ahmedabad", "Amritsar", "Bengaluru", "Chennai", "Delhi", "Hyderabad",
          "Jaipur", "Kolkata", "Lucknow", "Mumbai", "Patna"]    # skip cities with too little history
TEST_FRACTION = 0.2     # last 20% of each city's timeline = test set (time-based split)


def new_model():
    return lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        importance_type="gain", random_state=42, verbose=-1,
    )


def main():
    if not os.path.exists(DATA_PATH):
        sys.exit(f"Missing {DATA_PATH}. Download city_day.csv from Kaggle and put it in the data/ folder.")
    os.makedirs("models", exist_ok=True)

    raw = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    raw = raw[raw["City"].isin(CITIES)]
    frames = []
    for city, g in raw.groupby("City"):
        c = clean_city(g)
        if c is None or c["AQI"].notna().sum() < MIN_ROWS:
            print(f"Skipping {city}: not enough data")
            continue
        c["City"] = city
        frames.append(c.reset_index())
    processed = pd.concat(frames, ignore_index=True)
    processed.to_csv("data/processed.csv", index=False)
    print(f"Cleaned data saved for {processed['City'].nunique()} cities.\n")

    all_metrics = []
    for city, g in processed.groupby("City"):
        g = g.set_index("Date")
        X_all = make_features(g)
        features = list(X_all.columns)
        models, resid_std, importance = {}, {}, {}

        for h in HORIZONS:
            y = g["AQI"].shift(-h)
            mask = y.notna() & X_all["aqi_t"].notna()
            X, y = X_all[mask], y[mask]
            n_test = int(len(X) * TEST_FRACTION)
            X_tr, X_te, y_tr, y_te = X.iloc[:-n_test], X.iloc[-n_test:], y.iloc[:-n_test], y.iloc[-n_test:]

            model = new_model().fit(X_tr, y_tr)
            pred = np.clip(model.predict(X_te), 0, None)
            base = X_te["aqi_t"].values  # persistence baseline: tomorrow = today

            all_metrics.append({
                "City": city, "Horizon": h, "Test_rows": len(y_te),
                "Model_MAE": np.mean(np.abs(y_te - pred)),
                "Model_RMSE": np.sqrt(np.mean((y_te - pred) ** 2)),
                "Baseline_MAE": np.mean(np.abs(y_te - base)),
                "Baseline_RMSE": np.sqrt(np.mean((y_te - base) ** 2)),
                "Model_CategoryAcc": np.mean(aqi_category_index(y_te) == aqi_category_index(pred)),
                "Baseline_CategoryAcc": np.mean(aqi_category_index(y_te) == aqi_category_index(base)),
            })
            resid_std[h] = float(np.std(y_te - pred))

            # refit on all data for the final saved model
            final = new_model().fit(X, y)
            models[h] = final
            if h == 1:
                imp = pd.Series(final.feature_importances_, index=features)
                importance = (100 * imp / imp.sum()).sort_values(ascending=False).to_dict()

        joblib.dump({"models": models, "features": features, "resid_std": resid_std,
                     "importance": importance}, f"models/{safe_name(city)}.joblib")
        m1 = [m for m in all_metrics if m["City"] == city and m["Horizon"] == 1][0]
        print(f"{city:<22} 1-day MAE: model {m1['Model_MAE']:.1f} vs baseline {m1['Baseline_MAE']:.1f}")

    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv("models/metrics.csv", index=False)
    print("\nDone. Now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
