"""Helpers for the data-quality audit."""

import pandas as pd


# One row of the audit table: how many rows break a check, which tickers, which dates
def summarize_check(name: str, cases: pd.DataFrame, interpretation: str = "") -> dict:
    """One row of the audit table: number of cases, tickers and date range concerned."""
    found = len(cases) > 0
    return {
        "check": name,
        "n_cases": len(cases),
        "tickers": ", ".join(sorted(cases["ticker"].unique())) if found else "",
        "dates": (
            f"{cases['date'].min():%Y-%m-%d} -> {cases['date'].max():%Y-%m-%d}" if found else ""
        ),
        "interpretation": interpretation,
    }
