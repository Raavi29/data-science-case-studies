"""
Sales forecasting case study  (Data Science assignment 6, Module 26)
====================================================================

Pipeline: load daily sales -> parse dates -> engineer time features (year,
month, day, day-of-week, day index) -> train/test split (last 20% of days as the
test period) -> Linear Regression -> evaluate with RMSE, MAE, R2.

Runs on a synthetic daily-sales series with trend + weekly/yearly seasonality.
To use a real Kaggle sales dataset, replace `sales()` with your `read_csv` and
point `date`/`sales` at the right columns.

Run:  python data-science/case_studies/sales_forecasting.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _synthetic import sales  # noqa: E402


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["t"] = np.arange(len(df))              # day index captures the trend
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    # Seasonality is cyclical, so plain month/weekday numbers don't model it
    # well (December 12 and January 1 look far apart but are close in time).
    # The standard fix for a *linear* model is sine/cosine (Fourier) terms:
    # one pair for the weekly cycle, one pair for the yearly cycle.
    doy = df["date"].dt.dayofyear
    df["weekly_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["weekly_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["yearly_sin"] = np.sin(2 * np.pi * doy / 365)
    df["yearly_cos"] = np.cos(2 * np.pi * doy / 365)
    return df


def train_and_eval(seed: int = 42):
    df = make_features(sales(seed=seed))
    features = ["t", "weekly_sin", "weekly_cos", "yearly_sin", "yearly_cos"]
    X = df[features]
    y = df["sales"]

    # Forecasting is about the future, so the test set is the LAST days, not a
    # random slice -- otherwise the model would "peek" at future dates.
    split = int(len(df) * 0.8)
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y.iloc[:split], y.iloc[split:]

    model = LinearRegression().fit(X_tr, y_tr)
    preds = model.predict(X_te)

    rmse = math.sqrt(mean_squared_error(y_te, preds))
    mae = mean_absolute_error(y_te, preds)
    r2 = r2_score(y_te, preds)
    return rmse, mae, r2


def main() -> None:
    rmse, mae, r2 = train_and_eval()
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE : {mae:.2f}")
    print(f"R^2 : {r2:.3f}")
    print("Analysis: a plain linear model captures the long-term trend and the "
          "month/weekday effects. For the finer weekly wave, a model with "
          "seasonal terms (e.g. ARIMA or Prophet) would do better -- that is a "
          "good next experiment.")


if __name__ == "__main__":
    main()
