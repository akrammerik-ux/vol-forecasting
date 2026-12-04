import numpy as np
import pandas as pd
import pytest

from volforecast.download import save_raw, to_long


def fake_yfinance_frame() -> pd.DataFrame:
    """Mimic yf.download output: columns indexed by (Price, Ticker)."""
    dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
    columns = pd.MultiIndex.from_product(
        [["Adj Close", "Close", "High", "Low", "Open", "Volume"], ["AAPL", "MSFT"]],
        names=["Price", "Ticker"],
    )
    data = np.arange(len(dates) * len(columns), dtype=float).reshape(len(dates), -1)
    return pd.DataFrame(data, index=pd.Index(dates, name="Date"), columns=columns)


def test_to_long_has_one_row_per_date_and_ticker():
    long = to_long(fake_yfinance_frame())
    assert len(long) == 4
    assert not long.duplicated(subset=["date", "ticker"]).any()
    assert list(long.columns) == [
        "date",
        "ticker",
        "adj_close",
        "close",
        "high",
        "low",
        "open",
        "volume",
    ]


def test_save_raw_round_trip(tmp_path):
    df = to_long(fake_yfinance_frame())
    path = save_raw(df, tmp_path / "raw" / "prices.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(path), df)


def test_save_raw_never_overwrites(tmp_path):
    df = to_long(fake_yfinance_frame())
    path = tmp_path / "prices.parquet"
    save_raw(df, path)
    with pytest.raises(FileExistsError):
        save_raw(df, path)
