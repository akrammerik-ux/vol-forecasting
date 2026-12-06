"""Expanding-window, year-by-year validation with an embargo."""

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd

from volforecast.metrics import qlike

# A forecaster receives (train, test) and returns a variance forecast indexed like test.
Forecaster = Callable[[pd.DataFrame, pd.DataFrame], pd.Series]


# Expanding-window splits: train on all years before, test on one year, 5-day embargo
def yearly_splits(
    dates: pd.Series, first_test_year: int, last_test_year: int, embargo: int = 5
) -> Iterator[tuple[int, pd.Series, pd.Series]]:
    """Yield (year, train_mask, test_mask) for each test year.

    Train = all dates before the test year, minus the last `embargo` trading
    dates: their 5-day-ahead target overlaps the test year.
    """
    for year in range(first_test_year, last_test_year + 1):
        start = pd.Timestamp(f"{year}-01-01")
        test_mask = dates.dt.year == year
        past_dates = np.sort(dates[dates < start].unique())
        cutoff = past_dates[-embargo] if embargo > 0 else start
        train_mask = dates < cutoff
        yield year, train_mask, test_mask


# Score every model on every test year (QLIKE by default) plus a mean row
def evaluate_by_year(
    df: pd.DataFrame,
    forecasters: dict[str, Forecaster],
    first_test_year: int = 2015,
    last_test_year: int = 2024,
    embargo: int = 5,
    metric: Callable[[pd.Series, pd.Series], float] = qlike,
) -> pd.DataFrame:
    """Score every forecaster on every test year. Returns years x models, plus a mean row."""
    rows = []
    for year, train_mask, test_mask in yearly_splits(
        df["date"], first_test_year, last_test_year, embargo
    ):
        train, test = df[train_mask], df[test_mask]
        row = {"year": year}
        for name, forecaster in forecasters.items():
            row[name] = metric(test["target"], forecaster(train, test))
        rows.append(row)
    table = pd.DataFrame(rows).set_index("year")
    table.loc["mean"] = table.mean()
    return table


# Keep every out-of-sample forecast, day by day, for statistical tests
def forecasts_by_year(
    df: pd.DataFrame,
    forecasters: dict[str, Forecaster],
    first_test_year: int = 2015,
    last_test_year: int = 2024,
    embargo: int = 5,
) -> pd.DataFrame:
    """Out-of-sample forecasts of every model, stacked over all test years.

    Returns one row per (date, ticker) of the test years, with the target and
    one column per model.
    """
    blocks = []
    for _year, train_mask, test_mask in yearly_splits(
        df["date"], first_test_year, last_test_year, embargo
    ):
        train, test = df[train_mask], df[test_mask]
        block = test[["date", "ticker", "target"]].copy()
        for name, forecaster in forecasters.items():
            block[name] = forecaster(train, test)
        blocks.append(block)
    return pd.concat(blocks)
