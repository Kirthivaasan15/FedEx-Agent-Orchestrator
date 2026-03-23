"""Evaluation metrics for the FedEx demand forecasting models."""

from __future__ import annotations

from typing import Dict

import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Compute a suite of regression metrics for demand forecasting.

    Args:
        y_true: Ground-truth volume array (1-D).
        y_pred: Predicted volume array (1-D, same shape as y_true).

    Returns:
        Dictionary with keys: mae, max_ae, mape, rmse,
        over_forecast_error, under_forecast_error.
    """
    errors      = y_pred - y_true
    abs_errors  = np.abs(errors)
    pct_errors  = abs_errors / (np.abs(y_true) + 1e-8)

    mae              = float(np.mean(abs_errors))
    max_ae           = float(np.max(abs_errors))
    mape             = float(np.mean(pct_errors) * 100)
    rmse             = float(np.sqrt(np.mean(errors ** 2)))
    
    # Explicitly calculate over and under forecast magnitudes to prove asymmetric loss efficiency
    over_mask = errors > 0
    under_mask = errors < 0
    
    over_fcst_err  = float(np.mean(errors[over_mask])) if np.any(over_mask) else 0.0
    under_fcst_err = float(np.abs(np.mean(errors[under_mask]))) if np.any(under_mask) else 0.0

    return {
        "mae":                  mae,
        "max_ae":               max_ae,
        "mape":                 mape,
        "rmse":                 rmse,
        "over_forecast_error":  over_fcst_err,
        "under_forecast_error": under_fcst_err,
    }


def print_metrics_comparison(
    models: Dict[str, Dict[str, float]],
) -> None:
    """
    Log a formatted comparison table of metrics across multiple models.

    Args:
        models: Mapping of model-name → metric-dict from :func:`calculate_metrics`.
    """
    header = f"{'Metric':<28}" + "".join(f"{name:>18}" for name in models)
    logger.info(header)
    logger.info("-" * len(header))

    metric_keys = [
        "mae", "max_ae", "mape", "rmse",
        "over_forecast_error", "under_forecast_error",
    ]
    for key in metric_keys:
        row = f"{key:<28}" + "".join(
            f"{m.get(key, float('nan')):>18.2f}" for m in models.values()
        )
        logger.info(row)
