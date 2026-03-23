"""
Open-Meteo Weather Disruption Signals for FedEx Demand Forecasting.

Fetches historical weather for Memphis, TN (FedEx Global SuperHub: 35.1°N, -90.0°W).
Severe weather disrupts hub operations and defers delivery demand to adjacent days.

Open-Meteo API: free, no key required, commercial use allowed.
"""

from __future__ import annotations

import datetime
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Memphis, TN — FedEx World Air Hub coordinates
MEMPHIS_LAT = 35.1
MEMPHIS_LON = -90.0

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_memphis_weather(
    start_date: str,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch daily weather data for Memphis, TN from Open-Meteo historical archive.

    Args:
        start_date: ISO date string '2018-01-01'.
        end_date:   ISO date string (defaults to yesterday — archive lag).

    Returns:
        DataFrame with columns:
          ['Date', 'snowfall_cm', 'precipitation_mm', 'windspeed_max_kmh',
           'weather_disruption_score']
    """
    import requests

    if end_date is None:
        # Open-Meteo archive has ~5 day lag; use yesterday as safe ceiling
        end_date = (datetime.date.today() - datetime.timedelta(days=5)).strftime("%Y-%m-%d")

    params = {
        "latitude":   MEMPHIS_LAT,
        "longitude":  MEMPHIS_LON,
        "start_date": start_date,
        "end_date":   end_date,
        "daily": "snowfall_sum,precipitation_sum,windspeed_10m_max",
        "timezone": "America/Chicago",
    }

    try:
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()

        daily = payload.get("daily", {})
        df = pd.DataFrame({
            "Date":              pd.to_datetime(daily.get("time", [])),
            "snowfall_cm":       daily.get("snowfall_sum", []),
            "precipitation_mm":  daily.get("precipitation_sum", []),
            "windspeed_max_kmh": daily.get("windspeed_10m_max", []),
        })
        df = df.fillna(0.0)
        df = _compute_disruption_score(df)
        logger.info("Weather: fetched %d days for Memphis hub.", len(df))
        return df

    except Exception as exc:
        logger.warning("Open-Meteo fetch failed: %s — using synthetic weather.", exc)
        return _synthetic_weather_fallback(start_date, end_date)


def _compute_disruption_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute normalized disruption score from raw weather columns.

    Formula:
        raw_score = 0.5 * snowfall_norm + 0.3 * rain_norm + 0.2 * wind_norm
    
    All components normalized to [0, 1] relative to their 99th percentile.
    """
    def _normalize(series: pd.Series, cap_pct: float = 99.0) -> pd.Series:
        cap = max(np.percentile(series.values, cap_pct), 1e-6)
        return (series / cap).clip(0, 1)

    snow_norm  = _normalize(df["snowfall_cm"])
    rain_norm  = _normalize(df["precipitation_mm"])
    wind_norm  = _normalize(df["windspeed_max_kmh"])

    df["weather_disruption_score"] = (
        0.5 * snow_norm + 0.3 * rain_norm + 0.2 * wind_norm
    ).clip(0.0, 1.0)

    return df


def _synthetic_weather_fallback(start_date: str, end_date: str) -> pd.DataFrame:
    """Return realistic synthetic Memphis weather when API is unreachable."""
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(dates)
    rng = np.random.default_rng(seed=42)

    # Memphis averages: mild winters, hot summers, occasional ice/snow
    snow = np.where(
        (dates.month >= 12) | (dates.month <= 2),
        rng.exponential(0.3, n),
        0.0
    )
    rain = rng.exponential(3.0, n)
    wind = rng.normal(20.0, 8.0, n).clip(0)

    df = pd.DataFrame({
        "Date":              dates,
        "snowfall_cm":       snow,
        "precipitation_mm":  rain,
        "windspeed_max_kmh": wind,
    })
    return _compute_disruption_score(df)
