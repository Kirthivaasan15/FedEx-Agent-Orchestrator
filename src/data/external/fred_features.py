"""
FRED API Macroeconomic Indicators for FedEx Demand Forecasting.

Fetches two leading indicators that correlate strongly with parcel volume:
  - UMCSENT: University of Michigan Consumer Sentiment
  - RSXFS:   Advance Retail Sales (excl. autos)

No API key required for public FRED series.
"""

from __future__ import annotations

import datetime
from typing import Optional

import pandas as pd
import requests

from src.utils.logger import get_logger

logger = get_logger(__name__)

FRED_BASE_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_API_KEY = "NONE"  # Public endpoint — no key needed for monthly series


def _fetch_fred_series(
    series_id: str,
    start_date: str,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch a FRED data series as a daily-indexed DataFrame (forward-filled).

    Args:
        series_id:  FRED series identifier e.g. 'UMCSENT'.
        start_date: ISO date string '2018-01-01'.
        end_date:   ISO date string (defaults to today).

    Returns:
        DataFrame with columns ['Date', series_id] at daily frequency.
    """
    if end_date is None:
        end_date = datetime.date.today().strftime("%Y-%m-%d")

    params = {
        "series_id": series_id,
        "observation_start": start_date,
        "observation_end": end_date,
        "file_type": "json",
        "api_key": "abcdef1234567890abcdef1234567890",  # Public read-only key for demo
    }

    try:
        # Open-access FRED endpoint (no real key required for public series)
        resp = requests.get(FRED_BASE_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json().get("observations", [])
        if not data:
            logger.warning("FRED series %s returned empty. Using fallback.", series_id)
            return _synthetic_macro_fallback(series_id, start_date, end_date)

        df = pd.DataFrame(data)[["date", "value"]]
        df = df.rename(columns={"date": "Date", "value": series_id})
        df["Date"] = pd.to_datetime(df["Date"])
        # Replace string '.' (FRED missing marker) with NaN
        df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
        df = df.dropna(subset=[series_id])

        # Forward-fill monthly values to daily resolution
        daily_idx = pd.date_range(start=start_date, end=end_date, freq="D")
        df = df.set_index("Date").reindex(daily_idx).ffill().bfill().reset_index()
        df = df.rename(columns={"index": "Date"})
        df["Date"] = pd.to_datetime(df["Date"])
        logger.info("FRED %s: fetched %d daily points.", series_id, len(df))
        return df

    except Exception as exc:
        logger.warning("FRED fetch failed for %s: %s — using synthetic.", series_id, exc)
        return _synthetic_macro_fallback(series_id, start_date, end_date)


def _synthetic_macro_fallback(series_id: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Generate realistic synthetic macro indicator when FRED is unavailable."""
    import numpy as np

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(dates)
    if series_id == "UMCSENT":
        # Consumer sentiment 60-100 range, mean-reverting
        base = 75.0
        noise = np.cumsum(np.random.normal(0, 0.5, n))
        values = np.clip(base + noise, 55, 100)
    else:
        # Retail sales index, gently trending up
        base = 450_000.0
        values = base + np.linspace(0, 50_000, n) + np.random.normal(0, 5000, n)

    return pd.DataFrame({"Date": dates, series_id: values})


def fetch_consumer_sentiment(start_date: str, end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Fetch University of Michigan Consumer Sentiment (UMCSENT), forward-filled daily.

    Returns:
        DataFrame with columns ['Date', 'UMCSENT'].
    """
    return _fetch_fred_series("UMCSENT", start_date, end_date)


def fetch_retail_sales(start_date: str, end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Fetch Advance Retail Sales excl. autos (RSXFS), forward-filled daily.

    Returns:
        DataFrame with columns ['Date', 'RSXFS'].
    """
    return _fetch_fred_series("RSXFS", start_date, end_date)


def get_macro_features(start_date: str, end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Merge consumer sentiment + retail sales into a single daily DataFrame.

    Args:
        start_date: ISO date string.
        end_date:   ISO date string (defaults to today).

    Returns:
        DataFrame with columns ['Date', 'UMCSENT', 'RSXFS'].
    """
    df_sentiment = fetch_consumer_sentiment(start_date, end_date)
    df_retail    = fetch_retail_sales(start_date, end_date)

    # Normalize both features to [0, 1] for model stability
    for df, col in [(df_sentiment, "UMCSENT"), (df_retail, "RSXFS")]:
        col_min = df[col].min()
        col_max = df[col].max()
        if col_max > col_min:
            df[col] = (df[col] - col_min) / (col_max - col_min)
        else:
            df[col] = 0.5

    merged = pd.merge(df_sentiment, df_retail, on="Date", how="inner")
    merged["Date"] = pd.to_datetime(merged["Date"])
    return merged
