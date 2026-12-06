import numpy as np
import pandas as pd

from volforecast.features import add_ml_features

NEW_FEATURES = [
    "ret",
    "abs_ret",
    "neg_ret",
    "overnight",
    "abs_overnight",
    "close_position",
    "log_volume_ratio",
]


def fake_prices(n: int = 60, ticker: str = "A", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-01", periods=n),
            "ticker": ticker,
            "open": close * (1 + rng.normal(0, 0.005, n)),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close,
            "volume": rng.uniform(1e6, 2e6, n),
        }
    )


def test_features_use_no_future_data():
    """Perturb day k: features of days before k must not change."""
    base = fake_prices()
    shocked = base.copy()
    k = 40
    shocked.loc[k, ["open", "high", "low", "close", "adj_close", "volume"]] *= 1.5
    a, b = add_ml_features(base), add_ml_features(shocked)
    for col in NEW_FEATURES:
        assert np.allclose(a[col].iloc[:k], b[col].iloc[:k], equal_nan=True), col


def test_features_do_not_mix_tickers():
    df = pd.concat([fake_prices(ticker="A"), fake_prices(ticker="B", seed=1)])
    out = add_ml_features(df)
    first_b = out[out["ticker"] == "B"].iloc[0]
    assert np.isnan(first_b["ret"]) and np.isnan(first_b["overnight"])


def test_close_position_is_between_zero_and_one():
    out = add_ml_features(fake_prices())
    assert out["close_position"].between(0, 1).all()


def test_lag_features_are_past_values_of_the_same_ticker():
    from volforecast.features import add_lag_features

    df = pd.concat([fake_prices(ticker="A"), fake_prices(ticker="B", seed=1)])
    df["log_var_d"] = np.log((df["high"] / df["low"]) ** 2)
    out = add_lag_features(df, n_lags=3)
    a = out[out["ticker"] == "A"].reset_index(drop=True)
    assert np.allclose(a["log_var_lag2"].iloc[2:], a["log_var_d"].iloc[:-2])
    first_b = out[out["ticker"] == "B"].iloc[0]
    assert np.isnan(first_b["log_var_lag1"])
