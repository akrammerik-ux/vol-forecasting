import numpy as np
import pandas as pd

from volforecast.baselines import ewma, har_fit, har_predict, naive


def test_naive_is_trailing_mean():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert naive(s, 2).tolist()[1:] == [1.5, 2.5, 3.5]


def test_ewma_loop_matches_pandas():
    s = pd.Series(np.random.default_rng(0).uniform(1e-4, 1e-3, 200))
    expected = s.ewm(alpha=0.06, adjust=False).mean()
    np.testing.assert_allclose(ewma(s, lam=0.94), expected)


def synthetic_har_data(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.uniform(1e-4, 1e-3, size=(n, 3)), columns=["var_d", "var_w", "var_m"])
    df["target"] = 1e-5 + 0.2 * df["var_d"] + 0.3 * df["var_w"] + 0.4 * df["var_m"]
    for col in ["var_d", "var_w", "var_m", "target"]:
        df[f"log_{col}"] = np.log(df[col])
    return df


def test_har_recovers_known_coefficients():
    model, factor = har_fit(synthetic_har_data())
    np.testing.assert_allclose(model.coef_, [0.2, 0.3, 0.4], atol=1e-8)
    assert factor == 1.0


def test_log_har_forecasts_positive_variances():
    df = synthetic_har_data()
    model, factor = har_fit(df, log=True)
    forecast = har_predict(model, factor, df, log=True)
    assert (forecast > 0).all()
    assert factor >= 1.0  # mean(exp(residuals)) >= 1 when residuals have zero mean
