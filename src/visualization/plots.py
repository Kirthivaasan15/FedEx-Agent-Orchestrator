"""Visualization utilities for FedEx demand forecasting results."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


def plot_predictions(
    y_true: np.ndarray,
    y_pred_baseline: np.ndarray,
    y_pred_advanced: np.ndarray,
    title: str = "Demand Forecast",
    save_path: Optional[str] = None,
) -> None:
    """
    Plot actual vs. baseline vs. advanced model predictions.

    Args:
        y_true:           Ground-truth volume values.
        y_pred_baseline:  Baseline model predictions.
        y_pred_advanced:  Advanced LSTM predictions.
        title:            Chart title.
        save_path:        If provided, save the figure to this path.
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(y_true,          label="Actual",             color="black", linewidth=1.5)
    ax.plot(y_pred_baseline, label="Baseline (LightGBM)", color="blue",  linestyle="--", alpha=0.75)
    ax.plot(y_pred_advanced, label="Advanced (LSTM)",     color="red",   linestyle="--", alpha=0.75)
    ax.set_title(title)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Volume")
    ax.legend()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=120)
        logger.info("Prediction plot saved → %s", save_path)

    plt.close(fig)


def plot_error_distribution(
    y_true: np.ndarray,
    y_pred_baseline: np.ndarray,
    y_pred_advanced: np.ndarray,
    title: str = "Error Distribution",
    save_path: Optional[str] = None,
) -> None:
    """
    Plot histogram of prediction errors for baseline and advanced models.

    Args:
        y_true:           Ground-truth volume values.
        y_pred_baseline:  Baseline model predictions.
        y_pred_advanced:  Advanced LSTM predictions.
        title:            Chart title.
        save_path:        If provided, save the figure to this path.
    """
    base_errors = y_pred_baseline - y_true
    adv_errors  = y_pred_advanced  - y_true

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    axes[0].hist(base_errors, bins=40, color="blue",  alpha=0.7, edgecolor="black")
    axes[0].axvline(0, color="red", linewidth=1.5, linestyle="--")
    axes[0].set_title("Baseline Errors")
    axes[0].set_xlabel("Prediction Error")
    axes[0].set_ylabel("Frequency")

    axes[1].hist(adv_errors, bins=40, color="red",  alpha=0.7, edgecolor="black")
    axes[1].axvline(0, color="blue", linewidth=1.5, linestyle="--")
    axes[1].set_title("Advanced LSTM Errors")
    axes[1].set_xlabel("Prediction Error")

    fig.suptitle(title)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=120)
        logger.info("Error distribution plot saved → %s", save_path)

    plt.close(fig)
