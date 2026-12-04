import numpy as np
import pandas as pd
import pytest

from volforecast.metrics import mse, qlike, r2


def test_qlike_is_zero_for_perfect_forecast():
    s = pd.Series([1e-4, 2e-4, 5e-4])
    assert qlike(s, s) == pytest.approx(0.0)


def test_qlike_penalizes_under_prediction_more():
    s = pd.Series([1.0])
    too_low = qlike(s, pd.Series([0.5]))
    too_high = qlike(s, pd.Series([2.0]))
    assert too_low == pytest.approx(1 - np.log(2))
    assert too_low > too_high


@pytest.mark.parametrize("bad", [0.0, -1e-4, np.nan])
def test_qlike_rejects_non_positive_forecasts(bad):
    with pytest.raises(ValueError):
        qlike(pd.Series([1e-4]), pd.Series([bad]))


def test_mse_and_r2():
    s = pd.Series([1.0, 2.0, 3.0])
    assert mse(s, s) == 0
    assert r2(s, s) == 1
    assert r2(s, pd.Series([2.0, 2.0, 2.0])) == pytest.approx(0.0)
