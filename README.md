# volforecast

Forecasting the 5-day-ahead volatility of US equities from daily OHLC prices.

- **Target**: mean Parkinson variance over the next 5 trading days, forecast at the close of day t.
- **Baselines**: naive 22-day mean, EWMA (RiskMetrics, λ = 0.94), HAR in levels and in logs.
- **Machine learning**: a global XGBoost model with scale-free engineered features, and an LSTM
  reading the last 22 daily log-variances.
- **Validation**: expanding window by year (test years 2015–2024) with a 5-day embargo.
- **Metrics**: QLIKE (main), MSE (secondary); Diebold-Mariano tests with Newey-West errors.

## Results (10 stocks, test years 2015–2024)

| Model | Mean QLIKE |
|---|---|
| Naive 22-day mean | 0.2438 |
| EWMA | 0.2286 |
| HAR (levels) | 0.2300 |
| HAR (logs) | 0.2053 |
| **XGBoost (10 features)** | **0.2024** |

XGBoost has the lowest mean QLIKE, stable across 5 random seeds (std 0.00005), but the
Diebold-Mariano test against HAR log is not significant (statistic −1.32, p = 0.19): the simple
HAR in logs remains statistically as good. LSTM results: see `notebooks/04_lstm.ipynb`.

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
├── features.py     engineered features (XGBoost) and 22-day lags (LSTM)
├── models.py       XGBoost forecaster
├── deep_learning.py  LSTM forecaster (PyTorch)
├── metrics.py      QLIKE, MSE, R², Diebold-Mariano
└── validation.py   yearly expanding-window evaluation with embargo
notebooks/
├── 01_data_audit.ipynb
├── 02_baselines.ipynb
├── 03_xgboost.ipynb   XGBoost, feature ablation, seed robustness, Diebold-Mariano
└── 04_lstm.ipynb      LSTM vs HAR log and XGBoost
tests/              one test file per module
```
