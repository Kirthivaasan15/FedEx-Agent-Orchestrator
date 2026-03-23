"""
Main training pipeline orchestrator.
Reads all hyperparameters from config/config.yaml — zero hardcoded values.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

from src.utils.config_loader import config
from src.utils.logger import get_logger

config.load()
logger = get_logger(__name__)


def run_evaluation_horizon(
    data_path: str,
    horizon_name: str,
    horizon_days: int,
    seq_length: int,
    batch_size: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """
    Run the full training + evaluation cycle for a single forecast horizon.

    Args:
        data_path: Path to the prepared volume CSV.
        horizon_name: Human-readable name (short_term / medium_term / long_term).
        horizon_days: Number of days ahead to forecast.
        seq_length: Historical window length (days).
        batch_size: Training mini-batch size.

    Returns:
        Tuple of (baseline_metrics, advanced_metrics).
    """
    from src.data.data_module import FedExDataModule
    from src.evaluation.metrics import calculate_metrics, print_metrics_comparison
    from src.training.train import train_advanced_model, train_baseline
    from src.visualization.plots import plot_error_distribution, plot_predictions

    logger.info("=" * 55)
    logger.info("Pipeline — %s (%d days)", horizon_name.upper(), horizon_days)
    logger.info("=" * 55)

    # ── 1. Data ----------------------------------------------------------
    logger.info("Setting up data module …")
    data_module = FedExDataModule(
        data_path,
        seq_length=seq_length,
        horizon=horizon_days,
        batch_size=batch_size,
        train_split=config.get("data.preprocessing.train_split", 0.8),
    )
    data_module.setup()
    train_loader, test_loader = data_module.get_dataloaders()

    X_train = data_module.X_train
    y_train = data_module.y_train
    X_test  = data_module.X_test
    y_test  = data_module.y_test

    # ── 2. Baseline ------------------------------------------------------
    baseline_model = train_baseline(X_train, y_train, horizon=horizon_days)
    base_preds_scaled = baseline_model.predict(X_test)

    # ── 3. Advanced LSTM -------------------------------------------------
    # Use dynamically discovered input_dim (accounts for all enriched features)
    input_dim = data_module.input_dim if data_module.input_dim > 0 else int(X_train.shape[2])
    adv_model = train_advanced_model(
        train_loader,
        test_loader,
        input_dim=input_dim,
        hidden_dim=config.get("model.architecture.hidden_dim", 128),
        num_layers=config.get("model.architecture.num_layers", 3),
        output_horizon=horizon_days,
        alpha=config.get("model.loss.alpha", 1.0),
        beta=config.get("model.loss.beta", 2.0),
        gamma=config.get("model.loss.gamma", 1.5),
        epochs=config.get("model.training.epochs", 60),
        lr=config.get("model.training.learning_rate", 0.001),
        patience=config.get("model.training.early_stopping_patience", 12),
        lstm_dropout=config.get("model.architecture.lstm_dropout", 0.2),
        fc_dropout=config.get("model.architecture.fc_dropout", 0.2),
    )

    adv_model.eval()
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    adv_preds_scaled_parts: list[np.ndarray] = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            preds = adv_model(X_batch.to(device)).cpu().numpy()
            adv_preds_scaled_parts.append(preds)
    adv_preds_scaled = np.vstack(adv_preds_scaled_parts)

    # ── 4. Inverse transform --------------------------------------------
    y_true_real      = data_module.inverse_transform_target(y_test[:, 0])
    base_preds_real  = data_module.inverse_transform_target(base_preds_scaled[:, 0])
    adv_preds_real   = data_module.inverse_transform_target(adv_preds_scaled[:, 0])

    # ── 5. Persist model + scaler ----------------------------------------
    models_dir = config.get("data.paths.models", "results/models/")
    os.makedirs(models_dir, exist_ok=True)
    model_path = f"{models_dir}adv_model_{horizon_name}.pth"
    torch.save(adv_model.state_dict(), model_path)
    data_module.save_scaler(f"{models_dir}scaler.pkl")
    logger.info("Saved model → %s", model_path)

    # ── 6. Metrics -------------------------------------------------------
    logger.info("Metrics — First-Step Prediction (%s):", horizon_name)
    metrics_base = calculate_metrics(y_true_real, base_preds_real)
    metrics_adv  = calculate_metrics(y_true_real, adv_preds_real)
    print_metrics_comparison({"baseline": metrics_base, "advanced": metrics_adv})

    # ── 7. Plots ---------------------------------------------------------
    plots_dir = config.get("data.paths.plots", "results/plots/")
    os.makedirs(plots_dir, exist_ok=True)
    plot_predictions(
        y_true_real, base_preds_real, adv_preds_real,
        title=f"FedEx Volume Forecast ({horizon_name.capitalize()})",
        save_path=f"{plots_dir}{horizon_name}_predictions.png",
    )
    plot_error_distribution(
        y_true_real, base_preds_real, adv_preds_real,
        title=f"FedEx Volume Error Distribution ({horizon_name.capitalize()})",
        save_path=f"{plots_dir}{horizon_name}_errors.png",
    )

    return metrics_base, metrics_adv


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.data.generate_dataset import generate_fedex_volume_data

    data_path  = config.get("data.paths.raw", "results/fedex_live_data.csv")
    seq_length = config.get("data.preprocessing.seq_length", 30)
    batch_size = config.get("model.training.batch_size", 64)
    horizons   = config.get("data.preprocessing.horizons", {
        "short_term": 1, "medium_term": 7, "long_term": 30,
    })

    logger.info("Fetching latest live FedEx (FDX) data from Yahoo Finance …")
    generate_fedex_volume_data(
        start_date=config.get("data.source.start_date", "2018-01-01"),
        save_path=data_path,
    )

    all_results: dict[str, dict[str, dict[str, float]]] = {}
    for name, days in horizons.items():
        base_res, adv_res = run_evaluation_horizon(
            data_path,
            horizon_name=name,
            horizon_days=int(days),
            seq_length=seq_length,
            batch_size=batch_size,
        )
        all_results[name] = {"baseline": base_res, "advanced": adv_res}

    logger.info("=" * 55)
    logger.info("ALL HORIZONS COMPLETED SUCCESSFULLY.")
    logger.info("Visualisations saved to %s", config.get("data.paths.plots", "results/plots/"))
    logger.info("=" * 55)
