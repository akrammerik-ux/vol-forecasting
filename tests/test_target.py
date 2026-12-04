import numpy as np
import pandas as pd
import pytest

from volforecast.target import add_target, forward_target, parkinson_variance


def test_parkinson_known_value():
    var = parkinson_variance(pd.Series([110.0]), pd.Series([90.0]))
    expected = np.log(110 / 90) ** 2 / (4 * np.log(2))
    assert var.iloc[0] == pytest.approx(expected)


def test_parkinson_is_zero_when_high_equals_low():
    assert parkinson_variance(pd.Series([100.0]), pd.Series([100.0])).iloc[0] == 0


def test_forward_target_is_mean_of_next_five_days():
    v = pd.Series(np.arange(1.0, 11.0))  # 1, 2, ..., 10
    target = forward_target(v, horizon=5)
    assert target.iloc[0] == pytest.approx(np.mean([2, 3, 4, 5, 6]))
    assert target.iloc[-5:].isna().all()


def test_target_uses_no_data_from_day_t_or_before():
    """Perturb a single day k: only the targets of days k-5 .. k-1 may change."""
    rng = np.random.default_rng(0)
    v = pd.Series(rng.uniform(1e-4, 1e-3, 60))
    k = 30
    shocked = v.copy()
    shocked.iloc[k] *= 10
    changed = ~np.isclose(forward_target(v), forward_target(shocked), equal_nan=True)
    assert set(np.flatnonzero(changed)) == set(range(k - 5, k))


def test_add_target_does_not_mix_tickers():
    dates = pd.bdate_range("2020-01-01", periods=10)
    prices = pd.DataFrame(
        {
            "date": list(dates) * 2,
            "ticker": ["A"] * 10 + ["B"] * 10,
            "high": [101.0] * 10 + [150.0] * 10,
            "low": [100.0] * 10 + [100.0] * 10,
        }
    )
    df = add_target(prices)
    last_a = df[df["ticker"] == "A"].tail(5)
    assert last_a["target"].isna().all()
