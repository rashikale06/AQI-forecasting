"""Streamlit app: AQI forecasting for Indian cities (CPCB data).  Run: streamlit run app.py"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (CATEGORY_ADVICE, CATEGORY_COLORS, CATEGORY_LABELS, HORIZONS,
                    aqi_category_index, make_features, safe_name)

st.set_page_config(page_title="AQI Forecast India", page_icon="🌫️", layout="wide")
ROOT = Path(__file__).resolve().parent


def locate(folder, name):
    nested = ROOT / folder / name
    return nested if nested.is_file() else ROOT / name


def accuracy_summary(metrics):
    columns = ["Test_rows", "Model_CategoryAcc", "Baseline_CategoryAcc"]
    valid = metrics.dropna(subset=columns)
    valid = valid[valid["Test_rows"] > 0]
    result = []
    for label, group in [("All horizons", valid), ("1 day ahead", valid[valid["Horizon"] == 1])]:
        if group.empty:
            continue
        weights = group["Test_rows"]
        row = {"Forecast": label, "Cities": group["City"].nunique()}
        for method in ("Model", "Baseline"):
            score = np.average(group[method + "_CategoryAcc"], weights=weights)
            row[method] = f"{score:.2%}"
        row["Predictions"] = f"{int(weights.sum()):,}"
        result.append(row)
    return pd.DataFrame(result)


if not locate("models", "metrics.csv").is_file():
    st.error("Missing metrics.csv in the project root or models folder.")
    st.stop()


@st.cache_data
def load_processed():
    return pd.read_csv(locate("data", "processed.csv"), parse_dates=["Date"])


@st.cache_data
def load_metrics():
    return pd.read_csv(locate("models", "metrics.csv"))


@st.cache_resource
def load_bundle(city):
    return joblib.load(locate("models", f"{safe_name(city)}.joblib"))


metrics = load_metrics()
st.title("AQI category accuracy across all cities")
summary = accuracy_summary(metrics)
if summary.empty:
    st.warning("No paired test results available.")
else:
    st.table(summary.set_index("Forecast"))
    st.caption("Each test prediction counts equally. The city and day filters below only affect the forecasts.")
if not locate("data", "processed.csv").is_file():
    st.error("Missing processed.csv in the project root or data folder.")
    st.stop()
proc = load_processed()
cities = sorted(proc["City"].unique())


def forecast(city, days):
    bundle = load_bundle(city)
    g = proc[proc["City"] == city].set_index("Date")
    last = make_features(g).iloc[[-1]]
    X = last.reindex(columns=bundle["features"])
    rows = []
    for h in range(1, days + 1):
        p = float(np.clip(bundle["models"][h].predict(X)[0], 0, 500))
        s = bundle["resid_std"][h]
        rows.append({"Date": last.index[0] + pd.Timedelta(days=h), "Forecast": round(p),
                     "Low (80%)": round(max(p - 1.28 * s, 0)), "High (80%)": round(p + 1.28 * s)})
    return pd.DataFrame(rows), last.index[0]


# ---------------- Sidebar ----------------
st.sidebar.title("🌫️ AQI Forecast")
city = st.sidebar.selectbox("City", cities, index=cities.index("Delhi") if "Delhi" in cities else 0)
days = st.sidebar.slider("Forecast days", 1, max(HORIZONS), 3)
history_days = st.sidebar.slider("History to show (days)", 30, 365, 90)
st.sidebar.caption("Data: CPCB (via Kaggle city_day dataset). Model: LightGBM, one model per forecast day.")

st.title(f"Air Quality Forecast: {city}")
tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "City comparison", "Model performance", "What drives AQI?"])

# ---------------- Tab 1: Forecast ----------------
with tab1:
    fc, last_date = forecast(city, days)
    hist = proc[proc["City"] == city].set_index("Date")["AQI"].iloc[-history_days:]

    first = fc.iloc[0]
    cat = int(aqi_category_index(first["Forecast"]))
    c1, c2, c3 = st.columns([1, 1, 2])
    c1.metric("Last observed AQI", f"{hist.iloc[-1]:.0f}", help=f"On {last_date.date()}")
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=float(first["Forecast"]),))
    gauge.update_layout(height=260, margin=dict(t=40, b=0, l=20, r=20))
    c2.plotly_chart(gauge, use_container_width=True)

    c3.markdown(
        f"""
        <div style="background:{CATEGORY_COLORS[cat]}; border-radius:12px;
                    padding:18px; text-align:center; color:white; margin-top:8px;">
            <div style="font-size:0.9rem; opacity:0.9;">Predicted AQI category (Day 1)</div>
            <div style="font-size:1.6rem; font-weight:700;">{CATEGORY_LABELS[cat]}</div>
            <div style="font-size:0.9rem;">Forecast AQI: {first["Forecast"]:.0f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Observed", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=fc["Date"], y=fc["High (80%)"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc["Date"], y=fc["Low (80%)"], fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(255,127,14,0.25)", name="80% interval"))
    fig.add_trace(go.Scatter(x=fc["Date"], y=fc["Forecast"], name="Forecast", mode="lines+markers",
                             line=dict(color="#ff7f0e", dash="dash")))
    fig.update_layout(height=430, yaxis_title="AQI", hovermode="x unified", margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    cols = st.columns(len(fc))
    for col, (_, r) in zip(cols, fc.iterrows()):
        k = int(aqi_category_index(r["Forecast"]))
        html = f"<div style='background:{CATEGORY_COLORS[k]};border-radius:12px;padding:14px;text-align:center;color:white;'>"
        html += f"<div style='font-size:0.8rem;opacity:.9'>{r['Date']:%a %d %b}</div>"
        html += f"<div style='font-size:2rem;font-weight:700'>{r['Forecast']:.0f}</div>"
        html += f"<div style='font-size:0.8rem'>{CATEGORY_LABELS[k]}</div></div>"
        col.markdown(html, unsafe_allow_html=True)

with tab2:
    avg = proc.groupby("City")["AQI"].mean().sort_values(ascending=False).reset_index()
    st.plotly_chart(px.bar(avg, x="City", y="AQI", title="Average AQI by city", color="AQI",
                           color_continuous_scale="OrRd"), use_container_width=True)

    p = proc.copy()
    p["Month"] = p["Date"].dt.month
    seasonal = p.groupby(["City", "Month"])["AQI"].mean().reset_index()
    sel = st.multiselect("Compare seasonal pattern", cities, default=cities[:4])
    st.plotly_chart(px.line(seasonal[seasonal["City"].isin(sel)], x="Month", y="AQI", color="City",
                            markers=True, title="Average AQI by month (winter peaks are visible)"),
                    use_container_width=True)

    pc = p[p["City"] == city].copy()
    pc["Year"] = pc["Date"].dt.year
    heat = pc.pivot_table(index="Year", columns="Month", values="AQI", aggfunc="mean")
    st.plotly_chart(px.imshow(heat, color_continuous_scale="OrRd", aspect="auto",
                              title=f"{city}: monthly average AQI by year"), use_container_width=True)

# ---------------- Tab 3: Model performance ----------------
with tab3:
    m = metrics[metrics["City"] == city]
    st.write("Test set = the last 20% of the timeline (never seen in training). Baseline = 'tomorrow equals today'.")
    long = m.melt(id_vars="Horizon", value_vars=["Model_MAE", "Baseline_MAE"], var_name="Method", value_name="MAE")
    st.plotly_chart(px.line(long, x="Horizon", y="MAE", color="Method", markers=True,
                            title="Mean absolute error by forecast horizon (days ahead)"), use_container_width=True)
    st.dataframe(m.round(3), use_container_width=True, hide_index=True)
    st.subheader("All cities: 1-day-ahead comparison")
    one = metrics[metrics["Horizon"] == 1][["City", "Model_MAE", "Baseline_MAE", "Model_RMSE",
                                            "Model_CategoryAcc", "Baseline_CategoryAcc"]].round(3)
    st.dataframe(one, use_container_width=True, hide_index=True)

# ---------------- Tab 4: Feature importance ----------------
with tab4:
    imp = pd.Series(load_bundle(city)["importance"]).head(12).iloc[::-1]
    st.plotly_chart(px.bar(imp, orientation="h", labels={"value": "Importance (%)", "index": "Feature"},
                           title=f"Top drivers of the 1-day-ahead forecast ({city})"), use_container_width=True)
    st.caption("aqi_* = recent AQI history, PM25/PM10/NO2/CO/SO2/O3 = pollutant levels, "
               "doy_sin/doy_cos/month = seasonality.")
