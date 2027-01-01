"""Feature definitions shared by src/train.py and app.py.

Keeping them in one place guarantees the app feeds the model exactly the
columns it was trained on, in the same order and with the same transforms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["district"]
WEATHER = ["temp_mean", "temp_min", "temp_max", "rainfall_mm", "rain_days"]
WEATHER_LAGS = [f"{w}_lag{k}" for w in WEATHER for k in (1, 2, 3)]
CASE_LAGS = ["cases_lag1", "cases_lag2", "cases_lag3", "cases_mean_last3"]
LOG_CASE_LAGS = [f"log_{c}" for c in CASE_LAGS]
NUMERIC = ["month_sin", "month_cos"] + LOG_CASE_LAGS + WEATHER_LAGS
FEATURES = CATEGORICAL + NUMERIC


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn rows with district, month, case lags and weather lags into the
    model's input table.

    - Month becomes a point on a circle (sin, cos), so December and January
      are treated as neighbours rather than 11 apart.
    - Past case counts are log-transformed, matching the log target and
      taming the very large 2019 outbreak values.
    """
    out = pd.DataFrame(index=df.index)
    out["district"] = df["district"].astype(str)
    angle = 2 * np.pi * (df["month"] - 1) / 12
    out["month_sin"] = np.sin(angle)
    out["month_cos"] = np.cos(angle)
    for col in CASE_LAGS:
        out[f"log_{col}"] = np.log1p(df[col])
    for col in WEATHER_LAGS:
        out[col] = df[col]
    return out[FEATURES]


def to_cases(log_prediction) -> np.ndarray:
    """Model output (log1p scale) back to a case count, never below zero."""
    return np.clip(np.expm1(np.asarray(log_prediction, dtype=float)), 0, None)


def start_point(df: pd.DataFrame) -> np.ndarray:
    """Last month's cases on the log scale. With offset=True, CatBoost starts
    every prediction here and only learns the change from last month."""
    return np.log1p(df["cases_lag1"].to_numpy(dtype=float))


def predict_cases(model, df: pd.DataFrame, offset: bool) -> np.ndarray:
    """Predicted case counts for rows of the processed dataset (or the app's
    inputs), adding last month back if the model was trained with an offset."""
    raw = model.predict(make_features(df), prediction_type="RawFormulaVal")
    if offset:
        raw = raw + start_point(df)
    return to_cases(raw)
