# volforecast

Forecasting the 5-day-ahead volatility of US equities from daily OHLC prices.

- **Target**: mean Parkinson variance over the next 5 trading days, forecast at the close of day t.
- **Baselines**: naive 22-day mean, EWMA (RiskMetrics, λ = 0.94), HAR in levels and in logs.
- **Validation**: expanding window by year (test years 2015–2024) with a 5-day embargo.
- **Metrics**: QLIKE (main), MSE (secondary).

## Setup

```bash
uv sync                 # create .venv from uv.lock
uv run pre-commit install
uv run pytest           # run the test suite
```

## Data

Daily prices for AAPL, MSFT, NVDA, TSLA, GOOGL, META, JPM, XOM, KO and GE, 2010-01-01 to
2024-12-31, from Yahoo Finance (`auto_adjust=False`).

The raw snapshot `data/raw/prices_20261124.parquet` was downloaded on 2026-11-24 and is never
modified. Adjusted prices are recomputed retroactively by Yahoo after every split or dividend,
so re-downloading would not reproduce it. `data/` is not versioned.

## Layout

```
src/volforecast/
├── download.py     download, save and load raw prices
├── audit.py        data-quality check summaries
├── target.py       Parkinson variance and 5-day-ahead target
├── baselines.py    naive, EWMA, HAR (levels and logs)
├── metrics.py      QLIKE, MSE, R²
└── validation.py   yearly expanding-window evaluation with embargo
notebooks/
├── 01_data_audit.ipynb
└── 02_baselines.ipynb
tests/              one test file per module
```
