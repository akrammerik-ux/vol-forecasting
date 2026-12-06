"""Download daily OHLCV prices from Yahoo Finance and store them untouched."""

from pathlib import Path

import pandas as pd
import yfinance as yf


# Turn yfinance's wide table (one column per ticker) into one row per (date, ticker)
def to_long(raw: pd.DataFrame) -> pd.DataFrame:
    """Reshape the wide yfinance output into long format: one row per (date, ticker)."""
    long = raw.stack(level="Ticker", future_stack=True).reset_index()
    long.columns.name = None
    long.columns = long.columns.str.lower().str.replace(" ", "_")
    return long.sort_values(["ticker", "date"]).reset_index(drop=True)


# Download daily prices from Yahoo Finance in long format
def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download daily prices in long format.

    `end` is exclusive. `auto_adjust=False` keeps both `close` and `adj_close`;
    note that Yahoo's `close` (and `volume`) are already split-adjusted.
    """
    raw = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)
    if raw.empty:
        raise ValueError(f"No data returned for {tickers}")
    return to_long(raw)


# Save the raw snapshot to Parquet; refuses to overwrite an existing file
def save_raw(df: pd.DataFrame, path: str | Path) -> Path:
    """Write raw data to Parquet. Raw data is immutable: never overwrite a file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists: raw data must not be overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


# Read the raw snapshot and drop empty rows before each IPO
def load_prices(path: str | Path) -> pd.DataFrame:
    """Read a raw snapshot, sort it and drop empty rows (dates before a ticker's IPO)."""
    prices = pd.read_parquet(path).sort_values(["ticker", "date"])
    return prices.dropna(subset=["close"]).reset_index(drop=True)
