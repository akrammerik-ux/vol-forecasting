"""Forecast evaluation metrics for variance forecasts."""

import numpy as np
import pandas as pd
from scipy.stats import norm


# Mean squared error (secondary metric)
def mse(realized: pd.Series, forecast: pd.Series) -> float:
    """Mean squared error."""
    return float(np.mean((np.asarray(realized) - np.asarray(forecast)) ** 2))


# Out-of-sample R^2: share of the target's variance explained by the forecast
def r2(realized: pd.Series, forecast: pd.Series) -> float:
    """Out-of-sample R^2: 1 - MSE / variance of the realized values."""
    return 1 - mse(realized, forecast) / float(np.var(np.asarray(realized)))


# QLIKE (main metric): relative error, penalizes under-prediction more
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


# QLIKE for every row, needed for the Diebold-Mariano test
def qlike_losses(realized: pd.Series, forecast: pd.Series) -> pd.Series:
    """QLIKE loss for each row (not averaged), indexed like `realized`."""
    h = np.asarray(forecast, dtype=float)
    if np.any(~np.isfinite(h)) or np.any(h <= 0):
        raise ValueError("QLIKE needs finite, strictly positive forecasts.")
    ratio = np.asarray(realized, dtype=float) / h
    return pd.Series(ratio - np.log(ratio) - 1, index=realized.index)


# Is model A significantly better than model B? (Newey-West for overlapping targets)
def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int = 4) -> tuple[float, float]:
    """Diebold-Mariano test of equal predictive accuracy.

    d_t = loss_a - loss_b. A negative statistic means model A has lower losses.
    The variance of mean(d) uses Newey-West with `lags` lags, because 5-day-ahead
    targets overlap and make consecutive losses autocorrelated (lags = horizon - 1).
    Returns (statistic, two-sided p-value).
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    d_centered = d - d.mean()

    long_run_var = np.mean(d_centered**2)
    for k in range(1, lags + 1):
        gamma_k = np.mean(d_centered[k:] * d_centered[:-k])
        long_run_var += 2 * (1 - k / (lags + 1)) * gamma_k

    if long_run_var <= 0:  # identical losses: no evidence either way
        return 0.0, 1.0
    statistic = d.mean() / np.sqrt(long_run_var / n)
    p_value = 2 * (1 - norm.cdf(abs(statistic)))
    return float(statistic), float(p_value)
