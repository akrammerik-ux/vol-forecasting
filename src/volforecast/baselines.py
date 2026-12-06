"""Baseline forecasters: naive moving average, EWMA (RiskMetrics) and HAR."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# The three HAR inputs: daily, weekly (5 days) and monthly (22 days) variance
HAR_FEATURES = ["var_d", "var_w", "var_m"]


# Naive baseline: plain average of the last `window` days
def naive(series: pd.Series, window: int) -> pd.Series:
    """Mean of the last `window` observations, day t included (single ticker)."""
    return series.rolling(window).mean()


# EWMA baseline (RiskMetrics): recent days weigh more, old days fade out geometrically
def ewma(series: pd.Series, lam: float = 0.94) -> pd.Series:
    """Exponentially weighted moving average: h_t = lam * h_{t-1} + (1 - lam) * v_t.

    Started at the first observation. Equivalent to `series.ewm(alpha=1 - lam,
    adjust=False).mean()`; the explicit loop is kept for readability.
    """
    values = series.to_numpy()
    out = [values[0]]
    for v in values[1:]:
        out.append(lam * out[-1] + (1 - lam) * v)
    return pd.Series(out, index=series.index)


# Build every baseline input once, on the full history, ticker by ticker
def add_baseline_features(df: pd.DataFrame, lam: float = 0.94) -> pd.DataFrame:
    """Add naive, EWMA and HAR inputs ticker by ticker (needs `parkinson_var`, `target`).

    HAR inputs: daily variance (var_d), 5-day mean (var_w), 22-day mean (var_m),
    plus their logs and log(target). Days with high == low give log(0) = -inf,
    which is replaced by NaN.
    """
    df = df.sort_values(["ticker", "date"]).copy()
    by_ticker = df.groupby("ticker")["parkinson_var"]
    df["var_d"] = df["parkinson_var"]
    df["var_w"] = by_ticker.transform(lambda s: naive(s, 5))
    df["var_m"] = by_ticker.transform(lambda s: naive(s, 22))
    df["naive_22"] = df["var_m"]
    df["ewma"] = by_ticker.transform(lambda s: ewma(s, lam))
    for col in [*HAR_FEATURES, "target"]:
        df[f"log_{col}"] = np.log(df[col])
    return df.replace([np.inf, -np.inf], np.nan)


# Estimate HAR by OLS on the training window (levels or logs)
def har_fit(train: pd.DataFrame, log: bool = False) -> tuple[LinearRegression, float]:
    """Fit HAR by OLS on `train` (no splitting here).

    With `log=True` the regression is run on logs; the returned factor
    mean(exp(residuals)) corrects the downward bias of exp() when mapping back
    to variance. For the level model the factor is 1.
    """
    prefix = "log_" if log else ""
    X = train[[prefix + c for c in HAR_FEATURES]]
    y = train[prefix + "target"]
    model = LinearRegression().fit(X, y)
    factor = float(np.mean(np.exp(y - model.predict(X)))) if log else 1.0
    return model, factor


# Apply a fitted HAR to new days and return a variance forecast
def har_predict(
    model: LinearRegression, factor: float, test: pd.DataFrame, log: bool = False
) -> pd.Series:
    """Forecast on `test`. Always returns a variance, indexed like `test`."""
    prefix = "log_" if log else ""
    forecast = model.predict(test[[prefix + c for c in HAR_FEATURES]])
    if log:
        forecast = np.exp(forecast) * factor
    return pd.Series(forecast, index=test.index)
