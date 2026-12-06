"""Parkinson variance and the 5-day-ahead forecasting target."""

import numpy as np
import pandas as pd


# Daily variance from the high-low range (Parkinson, 1980)
def parkinson_variance(high: pd.Series, low: pd.Series) -> pd.Series:
    """Daily Parkinson variance: ln(high / low)^2 / (4 ln 2). Equals 0 when high == low."""
    return np.log(high / low) ** 2 / (4 * np.log(2))


# Target of day t: mean variance of days t+1 to t+5 (never uses day t or before)
def forward_target(variance: pd.Series, horizon: int = 5) -> pd.Series:
    """Mean variance over days t+1 .. t+horizon, stored on row t (single ticker).

    Row t never uses day t or earlier. The last `horizon` rows are NaN.
    """
    return variance.rolling(horizon).mean().shift(-horizon)


# Add the daily variance and the 5-day-ahead target to the price table
def add_target(prices: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Add `parkinson_var` and `target` columns, computed ticker by ticker."""
    df = prices.sort_values(["ticker", "date"]).copy()
    df["parkinson_var"] = parkinson_variance(df["high"], df["low"])
    df["target"] = df.groupby("ticker")["parkinson_var"].transform(
        lambda s: forward_target(s, horizon)
    )
    return df
