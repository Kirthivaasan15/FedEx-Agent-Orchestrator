"""
Holiday Proximity Encoding for FedEx Demand Forecasting.

Generates "days until major holiday" features that allow the LSTM to learn
volume surge patterns in the lead-up to peak shipping periods.

No external API — uses rule-based computation. 100% offline and reliable.
"""

from __future__ import annotations

from typing import List, Tuple
import datetime

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def _get_black_friday(year: int) -> datetime.date:
    """4th Thursday of November + 1 day."""
    nov_1 = datetime.date(year, 11, 1)
    # Find first Thursday
    days_until_thu = (3 - nov_1.weekday()) % 7
    first_thu = nov_1 + datetime.timedelta(days=days_until_thu)
    thanksgiving = first_thu + datetime.timedelta(weeks=3)
    return thanksgiving + datetime.timedelta(days=1)


def _get_cyber_monday(year: int) -> datetime.date:
    """Monday after Thanksgiving (4th Thursday of November)."""
    black_friday = _get_black_friday(year)
    # Go back to Friday, then +3 for Monday
    return black_friday + datetime.timedelta(days=3)


def _get_peak_holidays(year: int) -> List[Tuple[str, datetime.date]]:
    """Return list of (name, date) tuples for high-volume shipping holidays."""
    holidays = [
        ("black_friday",   _get_black_friday(year)),
        ("cyber_monday",   _get_cyber_monday(year)),
        ("christmas_eve",  datetime.date(year, 12, 24)),
        ("new_year_eve",   datetime.date(year, 12, 31)),
        ("valentines_day", datetime.date(year, 2, 14)),
        # Prime Day approximated to July 16 (historically mid-July)
        ("prime_day",      datetime.date(year, 7, 16)),
    ]
    return holidays


def add_holiday_proximity(
    df: pd.DataFrame,
    date_col: str = "Date",
    window: int = 30,
) -> pd.DataFrame:
    """
    For each major shipping holiday, add a 'days_until_{holiday}' column.

    Values are clamped to [0, window]. At window+ days away = window (low urgency).
    On the holiday itself = 0 (peak urgency). Creates a smooth approach ramp.

    Args:
        df:       DataFrame with a Date column.
        date_col: Name of the date column.
        window:   Maximum look-ahead horizon in days. Default 30.

    Returns:
        DataFrame with new proximity columns appended.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    dates = df[date_col].dt.date.values

    years = sorted({d.year for d in dates})
    # Build a full map from date → proximity score for each holiday
    holiday_maps: dict[str, dict[datetime.date, float]] = {}

    for year in years:
        for name, h_date in _get_peak_holidays(year):
            if name not in holiday_maps:
                holiday_maps[name] = {}
            for i in range(-window, window + 1):
                d = h_date + datetime.timedelta(days=i)
                days_until = max(0, i)  # i < 0 means already passed
                # Normalize: window away = 1.0, day-of = 0.0
                normalized = 1.0 - (max(0, days_until) / window)
                # Keep max proximity if date already set (e.g., two years overlap)
                holiday_maps[name][d] = max(
                    holiday_maps[name].get(d, 0.0), normalized
                )

    for name, date_map in holiday_maps.items():
        col = f"holiday_{name}"
        df[col] = [date_map.get(d, 0.0) for d in dates]
        logger.debug("Holiday feature created: %s", col)

    # Also add a single composite "peak_score" (max across all holidays)
    holiday_cols = [f"holiday_{name}" for name in holiday_maps]
    df["holiday_peak_score"] = df[holiday_cols].max(axis=1)

    logger.info("Holiday proximity: %d features + peak_score added.", len(holiday_cols))
    return df
