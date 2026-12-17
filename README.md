# AQI Forecasting for Indian Cities (CPCB data)

Predicts the AQI 1-7 days ahead for each city using LightGBM, compared against a
"tomorrow = today" baseline, and serves it in a Streamlit app.

## Files
- `common.py`  : data cleaning, feature engineering, AQI categories
- `train.py`   : trains one model per city per forecast day, saves metrics
- `app.py`     : Streamlit dashboard (forecast, city comparison, performance, feature importance)
- `requirements.txt`

## Run (3 steps)
1. Install: `pip install -r requirements.txt`
2. Get data: download **"Air Quality Data in India (2015 - 2020)"** from Kaggle
   (https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india),
   unzip, and place `city_day.csv` inside a folder named `data/` next to these files.
3. Train, then launch:
   ```
   python train.py
   streamlit run app.py
   ```

## Method
- Clean: continuous daily series per city; gaps up to 5 days interpolated
- Features: today's AQI, lags (1, 2, 3, 7), rolling mean/std, pollutants, seasonality
  (all from data up to day t only, so no leakage)
- Models: one LightGBM regressor per horizon (direct multi-step forecasting)
- Evaluation: time-based split (last 20% = test); MAE, RMSE, AQI-category accuracy vs persistence baseline
- Uncertainty: 80% interval from test residual spread per horizon

## Ideas to extend (for extra marks)
- Add weather features (Open-Meteo), SHAP explanations, LSTM/Prophet comparison
- Diwali / stubble-burning season analysis
- Deploy on Streamlit Community Cloud
