"""Streamlit app: forecast next month's dengue cases for a Sri Lankan district.

Run from the project root:  streamlit run app.py
"""

from __future__ import annotations

import calendar
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

from src.features import WEATHER, predict_cases

MODELS = Path("models")
MONTHS = list(calendar.month_name)[1:]
WEATHER_LABELS = {
    "temp_mean": ("Mean temperature (°C)", 0.1),
    "temp_min": ("Min temperature (°C)", 0.1),
    "temp_max": ("Max temperature (°C)", 0.1),
    "rainfall_mm": ("Total rainfall (mm)", 1.0),
    "rain_days": ("Rain days (≥ 1 mm)", 1.0),
}


@st.cache_resource
def load_model():
    info = json.loads((MODELS / "model_info.json").read_text())
    model = CatBoostRegressor()
    model.load_model(str(MODELS / "catboost_dengue.cbm"))
    typical = pd.read_csv(MODELS / "typical_weather.csv")
    return model, info, typical


def months_before(month: int, k: int) -> int:
    """Calendar month k months before `month` (1-12)."""
    return (month - 1 - k) % 12 + 1


def check_inputs(cases: list[int], weather: dict[str, float]) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    if any(c < 0 for c in cases):
        errors.append("Case counts cannot be negative.")
    for k in (1, 2, 3):
        t_min, t_mean, t_max = (weather[f"{w}_lag{k}"] for w in ("temp_min", "temp_mean", "temp_max"))
        if not t_min <= t_mean <= t_max:
            errors.append(f"{k} month(s) ago: temperatures must satisfy min ≤ mean ≤ max.")
        if not -5 <= t_mean <= 45:
            errors.append(f"{k} month(s) ago: mean temperature {t_mean} °C is not realistic for Sri Lanka.")
        rain, days = weather[f"rainfall_mm_lag{k}"], weather[f"rain_days_lag{k}"]
        if rain < 0:
            errors.append(f"{k} month(s) ago: rainfall cannot be negative.")
        if not 0 <= days <= 31:
            errors.append(f"{k} month(s) ago: rain days must be between 0 and 31.")
        elif days > 0 and rain < days:
            errors.append(f"{k} month(s) ago: {days:.0f} rain days need at least {days:.0f} mm of rain.")
    if max(cases) > 5000:
        warnings.append("These case counts are higher than any month in the training data "
                        "(maximum 4,217), so the forecast is less reliable.")
    return errors, warnings


st.set_page_config(page_title="Dengue forecast - Sri Lanka", page_icon="🦟")
model, info, typical = load_model()

st.title("Dengue case forecast for Sri Lankan districts")
st.caption("Predicts next month's reported dengue cases from the last three months' "
           "cases and weather, using a CatBoost model trained on 2019–2020 data.")
st.warning("**Student project.** This is a learning exercise, not a validated tool. "
           "Do not use it for medical or public health decisions.")

col1, col2 = st.columns(2)
district = col1.selectbox("District", info["districts"], index=info["districts"].index("Colombo"))
month_name = col2.selectbox("Month to predict", MONTHS)
month = MONTHS.index(month_name) + 1
prev_names = [MONTHS[months_before(month, k) - 1] for k in (1, 2, 3)]

st.subheader("Reported cases in the last 3 months")
cols = st.columns(3)
cases = [
    cols[i].number_input(f"{prev_names[i]} ({k} month{'s' if k > 1 else ''} ago)",
                         min_value=0, max_value=100_000, value=100, step=1,
                         key=f"cases_{k}")
    for i, k in enumerate((1, 2, 3))
]

weather = {}
with st.expander("Weather in the last 3 months (prefilled with typical values)"):
    st.caption(f"Defaults are {district}'s average for each month in the 2019–2020 "
               "training data. Change them if you know the actual weather.")
    wcols = st.columns(3)
    for i, k in enumerate((1, 2, 3)):
        cal_month = months_before(month, k)
        row = typical[(typical["district"] == district) & (typical["month"] == cal_month)].iloc[0]
        wcols[i].markdown(f"**{prev_names[i]}**")
        for w in WEATHER:
            label, step = WEATHER_LABELS[w]
            # Key includes district and month so defaults refresh when they change.
            weather[f"{w}_lag{k}"] = wcols[i].number_input(
                label, value=float(row[w]), step=step, format="%.1f",
                key=f"{w}_{k}_{district}_{month}",
            )

errors, warnings = check_inputs(cases, weather)
for message in errors:
    st.error(message)
for message in warnings:
    st.warning(message)

if not errors:
    inputs = pd.DataFrame([{
        "district": district, "month": month,
        "cases_lag1": cases[0], "cases_lag2": cases[1], "cases_lag3": cases[2],
        "cases_mean_last3": sum(cases) / 3, **weather,
    }])
    predicted = float(predict_cases(model, inputs, info["params"]["offset"])[0])
    change = predicted - cases[0]

    st.subheader(f"Forecast for {district}, {month_name}")
    m1, m2 = st.columns(2)
    m1.metric("Predicted cases", f"{predicted:,.0f}")
    m2.metric(f"Change from {prev_names[0]}", f"{change:+,.0f}",
              f"{change / cases[0]:+.0%}" if cases[0] else None, delta_color="inverse")

    chart = pd.DataFrame({
        "Month": [f"{prev_names[2]}", f"{prev_names[1]}", f"{prev_names[0]}", f"{month_name} (forecast)"],
        "Cases": [cases[2], cases[1], cases[0], round(predicted)],
    })
    chart["Month"] = pd.Categorical(chart["Month"], categories=chart["Month"], ordered=True)
    st.bar_chart(chart, x="Month", y="Cases", color="#2a6f97")

    mae = info["test_results"]["CatBoost"]["MAE"]
    st.caption(f"On 2021 test data this model was off by about {mae:.0f} cases per "
               "district-month on average, similar to simply repeating last month's "
               "count. Treat the forecast as a rough guide.")
