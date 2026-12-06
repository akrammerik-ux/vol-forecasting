import numpy as np
import pandas as pd

from volforecast.deep_learning import LSTM_PARAMS, lstm_fit, lstm_predict
from volforecast.features import LAG_FEATURES

FAST = {**LSTM_PARAMS, "epochs": 2, "patience": 1}


def synthetic_sequences(n_days: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(-8, 0.5, size=(n_days, len(LAG_FEATURES))), columns=LAG_FEATURES)
    df["date"] = pd.bdate_range("2015-01-01", periods=n_days)
    df["log_target"] = df[LAG_FEATURES].mean(axis=1) + rng.normal(0, 0.1, n_days)
    return df


def test_lstm_forecasts_are_positive_and_aligned():
    df = synthetic_sequences()
    forecast = lstm_predict(lstm_fit(df, FAST), df)
    assert (forecast > 0).all()
    assert forecast.index.equals(df.index)


def test_lstm_is_reproducible_with_a_fixed_seed():
    df = synthetic_sequences()
    first = lstm_predict(lstm_fit(df, FAST), df)
    second = lstm_predict(lstm_fit(df, FAST), df)
    np.testing.assert_allclose(first, second, rtol=1e-5)
