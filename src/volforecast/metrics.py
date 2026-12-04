"""Forecast evaluation metrics for variance forecasts."""

import numpy as np
import pandas as pd


def mse(realized: pd.Series, forecast: pd.Series) -> float:
    """Mean squared error."""
    return float(np.mean((np.asarray(realized) - np.asarray(forecast)) ** 2))


def r2(realized: pd.Series, forecast: pd.Series) -> float:
    """Out-of-sample R^2: 1 - MSE / variance of the realized values."""
    return 1 - mse(realized, forecast) / float(np.var(np.asarray(realized)))


def qlike(realized: pd.Series, forecast: pd.Series) -> float:
    """QLIKE loss: mean of s/h - ln(s/h) - 1. Zero for a perfect forecast.

    Penalizes under-prediction more than over-prediction. Requires strictly
    positive forecasts.
    """
    s = np.asarray(realized, dtype=float)
    h = np.asarray(forecast, dtype=float)
    if np.any(~np.isfinite(h)) or np.any(h <= 0):
        raise ValueError("QLIKE needs finite, strictly positive forecasts.")
    ratio = s / h
    return float(np.mean(ratio - np.log(ratio) - 1))
