"""
Data generation: fetches live FDX volume from Yahoo Finance with synthetic fallback.
Enriches the base volume series with external features:
  - FRED macroeconomic indicators (Consumer Sentiment, Retail Sales)
  - Holiday proximity encoding (Black Friday, Christmas, etc.)
  - Memphis hub weather disruption scores (Open-Meteo)
"""

from __future__ import annotations

import datetime
import os
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.config_loader import config
from src.utils.logger import get_logger

config.load()
logger = get_logger(__name__)


def _fetch_from_yfinance(start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    """
    Attempt to fetch FDX volume from Yahoo Finance.

    Returns:
        DataFrame with 'Date' and 'Volume' columns, or None on failure.
    """
    try:
        import yfinance as yf  # noqa: PLC0415

        ticker = config.get("data.source.ticker", "FDX")
        fdx = yf.Ticker(ticker)
        df = fdx.history(start=start_date, end=end_date, auto_adjust=True)
        if df.empty:
            return None
        df = df.reset_index()[["Date", "Volume"]]
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        return df
    except Exception as exc:
        logger.warning("yfinance fetch failed: %s", exc)
        return None


def _generate_synthetic_fallback(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Generate realistic synthetic FDX-like daily volume data.

    Returns:
        DataFrame with 'Date' and synthetic 'Volume' columns.
    """
    logger.info("Using synthetic data as fallback for FDX volume …")
    dates  = pd.date_range(start=start_date, end=end_date)
    n      = len(dates)
    base   = 18_000_000
    trend  = np.linspace(0, 4_000_000, n)

    dow    = dates.dayofweek.to_numpy()
    weekly = np.array([1.10, 1.15, 1.10, 1.05, 1.00, 0.4, 0.3])[dow]

    doy    = dates.dayofyear.to_numpy()
    yearly = 1.0 + 0.3 * np.sin((doy / 365.25) * 2 * np.pi - 2.5)
    yearly[dates.month == 11] += 0.4
    yearly[(dates.month == 12) & (dates.day <= 20)] += 0.2

    noise  = np.random.normal(1.0, 0.06, n)
    shocks = np.random.choice([1.0, 0.75, 1.25], n, p=[0.97, 0.015, 0.015])

    vol = np.round((base + trend) * weekly * yearly * noise * shocks).astype(int)
    return pd.DataFrame({"Date": dates, "Volume": vol})


def _fill_calendar_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand market-day data to a full daily calendar, filling weekends by carrying
    forward the last known value and applying a weekend discount factor.
    """
    all_dates = pd.date_range(start=df["Date"].min(), end=df["Date"].max(), freq="D")
    df = df.set_index("Date").reindex(all_dates)
    df["Volume"] = df["Volume"].ffill()
    is_weekend = df.index.dayofweek >= 5
    df.loc[is_weekend, "Volume"] = (df.loc[is_weekend, "Volume"] * 0.6).round()
    df["Volume"] = df["Volume"].round().astype(int)
    return df.reset_index().rename(columns={"index": "Date"})


def enrich_with_external_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach macroeconomic, holiday, and weather features to the base volume DataFrame.

    All features normalised to [0, 1] or proximity scores for LSTM stability.

    Args:
        df: DataFrame with at minimum ['Date', 'Volume'].

    Returns:
        Enriched DataFrame with additional feature columns.
    """
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    start = df["Date"].min().strftime("%Y-%m-%d")
    end   = df["Date"].max().strftime("%Y-%m-%d")

    # ── 1. Holiday Proximity ─────────────────────────────────────────────────
    try:
        from src.data.external.holiday_features import add_holiday_proximity
        df = add_holiday_proximity(df, date_col="Date")
        logger.info("Holiday proximity features attached.")
    except Exception as exc:
        logger.warning("Holiday feature enrichment failed: %s", exc)

    # ── 2. FRED Macroeconomic ────────────────────────────────────────────────
    try:
        from src.data.external.fred_features import get_macro_features
        df_macro = get_macro_features(start, end)
        df_macro["Date"] = pd.to_datetime(df_macro["Date"])
        df = pd.merge(df, df_macro, on="Date", how="left")
        df[["UMCSENT", "RSXFS"]] = df[["UMCSENT", "RSXFS"]].ffill().fillna(0.5)
        logger.info("FRED macro features attached: UMCSENT, RSXFS.")
    except Exception as exc:
        logger.warning("FRED enrichment failed: %s — skipping.", exc)
        df["UMCSENT"] = 0.5
        df["RSXFS"]   = 0.5

    # ── 3. Weather Disruption ────────────────────────────────────────────────
    try:
        from src.data.external.weather_features import fetch_memphis_weather
        df_weather = fetch_memphis_weather(start, end)
        df_weather["Date"] = pd.to_datetime(df_weather["Date"])
        weather_cols = ["Date", "snowfall_cm", "precipitation_mm",
                        "windspeed_max_kmh", "weather_disruption_score"]
        df = pd.merge(df, df_weather[weather_cols], on="Date", how="left")
        fill_cols = ["snowfall_cm", "precipitation_mm",
                     "windspeed_max_kmh", "weather_disruption_score"]
        df[fill_cols] = df[fill_cols].ffill().fillna(0.0)
        logger.info("Weather disruption features attached.")
    except Exception as exc:
        logger.warning("Weather enrichment failed: %s — skipping.", exc)
        df["weather_disruption_score"] = 0.0

    # Sort by date and drop any exact-duplicate rows
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)
    logger.info(
        "External enrichment complete: %d rows × %d columns.",
        len(df), len(df.columns)
    )
    return df


def generate_fedex_volume_data(
    start_date: str = "2018-01-01",
    end_date: Optional[str] = None,
    save_path: str = "results/fedex_live_data.csv",
    enrich: bool = True,
) -> pd.DataFrame:
    """
    Fetch live FDX trading volume from Yahoo Finance and write to CSV.
    Falls back to realistic synthetic data when the network is unavailable.
    Optionally enriches with external features (holiday, macro, weather).

    Args:
        start_date: ISO date string for the beginning of the data range.
        end_date:   ISO date string (defaults to today).
        save_path:  Destination CSV path.
        enrich:     Whether to attach external features (default True).

    Returns:
        DataFrame with 'Date', 'Volume', and all enriched feature columns.
    """
    if end_date is None:
        end_date = datetime.date.today().strftime("%Y-%m-%d")

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    logger.info("Fetching FDX data  %s → %s …", start_date, end_date)

    df = _fetch_from_yfinance(start_date, end_date)

    if df is None or df.empty:
        df = _generate_synthetic_fallback(start_date, end_date)
    else:
        df = _fill_calendar_gaps(df)

    # Enrich with external signal features
    if enrich:
        df = enrich_with_external_features(df)

    df.to_csv(save_path, index=False)
    logger.info("Dataset ready: %d rows × %d cols → %s", len(df), len(df.columns), save_path)
    return df


if __name__ == "__main__":
    generate_fedex_volume_data()
