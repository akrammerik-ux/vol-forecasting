import pandas as pd

from volforecast.validation import yearly_splits


def test_yearly_splits_are_expanding_with_embargo():
    dates = pd.Series(pd.bdate_range("2013-01-01", "2016-12-31"))
    splits = list(yearly_splits(dates, 2015, 2016, embargo=5))
    assert [year for year, _, _ in splits] == [2015, 2016]

    for year, train_mask, test_mask in splits:
        train, test = dates[train_mask], dates[test_mask]
        assert (test.dt.year == year).all()
        assert train.max() < test.min()
        gap = dates[(dates > train.max()) & (dates < test.min())]
        assert len(gap) == 5  # embargo: the last 5 pre-test dates are left out

    assert splits[1][1].sum() > splits[0][1].sum()  # the training window grows
