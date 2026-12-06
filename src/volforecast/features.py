"""Input features for machine-learning models. Every feature uses data up to day t only."""

import numpy as np
import pandas as pd

# Inputs of the XGBoost model (all scale-free, comparable across tickers)
ML_FEATURES = [
    "log_var_d",
    "log_var_w",
    "log_var_m",
    "ret",
    "abs_ret",
    "neg_ret",
    "overnight",
    "abs_overnight",
    "close_position",
    "log_volume_ratio",
]


# Build the XGBoost features from prices, using data up to day t only
def add_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add scale-free features, ticker by ticker, using data up to day t only.

    Expects the columns created by add_baseline_features (log_var_d, log_var_w, log_var_m).
    """
    df = df.sort_values(["ticker", "date"]).copy()
    by_ticker = df.groupby("ticker")

    # Daily return (adjusted prices) and leverage effect
    df["ret"] = np.log(df["adj_close"] / by_ticker["adj_close"].shift(1))
    df["abs_ret"] = df["ret"].abs()
    df["neg_ret"] = df["ret"].clip(upper=0)

    # Overnight jump: open vs previous close (both unadjusted for dividends)
    df["overnight"] = np.log(df["open"] / by_ticker["close"].shift(1))
    df["abs_overnight"] = df["overnight"].abs()

    # Where the close sits in the day's range (0 = low, 1 = high); 0.5 if high == low
    day_range = df["high"] - df["low"]
    df["close_position"] = ((df["close"] - df["low"]) / day_range).where(day_range > 0, 0.5)

    # Volume relative to its own 22-day average
    volume_mean_22 = by_ticker["volume"].transform(lambda s: s.rolling(22).mean())
    df["log_volume_ratio"] = np.log(df["volume"] / volume_mean_22)

    return df.replace([np.inf, -np.inf], np.nan)


# Inputs of the LSTM: log-variance of each of the last 22 days
LAG_FEATURES = [f"log_var_lag{k}" for k in range(22)]  # lag0 = day t, lag21 = day t-21


# Build the 22 lagged log-variances, ticker by ticker
def add_lag_features(df: pd.DataFrame, n_lags: int = 22) -> pd.DataFrame:
    """Add log(variance) of days t, t-1, ..., t-(n_lags-1), ticker by ticker."""
    df = df.sort_values(["ticker", "date"]).copy()
    by_ticker = df.groupby("ticker")["log_var_d"]
    for k in range(n_lags):
        df[f"log_var_lag{k}"] = by_ticker.shift(k)
    return df
